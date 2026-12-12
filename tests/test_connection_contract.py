"""Connection contract on a stubbed protocol: transaction tracking, invalidation, transaction()."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

import dqliteclient
from dqliteclient import (
    AmbiguousCommitError,
    DqliteConnection,
    DqliteConnectionError,
    InterfaceError,
    OperationalError,
    ProtocolError,
)
from dqlitewire import LEADER_ERROR_CODES, SQLITE_IOERR_LEADERSHIP_LOST
from dqlitewire.constants import TX_AUTO_ROLLBACK_PRIMARY_CODES


@pytest.mark.parametrize(
    ("statements", "expected"),
    [
        (["BEGIN"], True),
        (["BEGIN", "COMMIT"], False),
        (["BEGIN", "END"], False),
        (["begin immediate", "rollback"], False),
        (["SAVEPOINT a"], True),
        (["SAVEPOINT a", "RELEASE a"], True),
        (["SAVEPOINT a", "ROLLBACK TO a"], True),
        (["SAVEPOINT a", "ROLLBACK TRANSACTION TO SAVEPOINT a"], True),
        (["SAVEPOINT a", "ROLLBACK"], False),
        (["/* c */ BEGIN; INSERT INTO t VALUES (1); COMMIT"], False),
        (["BEGIN; INSERT INTO t VALUES (1)"], True),
        (["INSERT INTO t VALUES (1)"], False),
        (["/* c */ \ufeffBEGIN"], True),
        (["  \ufeffBEGIN"], True),
        (["-- c\n\ufeff /* d */ BEGIN"], True),
        (["BEGIN", "SAVEPOINT a", "ROLLBACK /* c */ TO a"], True),
        (["SAVEPOINT a", "ROLLBACK -- c\nTO a"], True),
        (["BEGIN", "SAVEPOINT a", "ROLLBACK TRANSACTION /* c */ TO SAVEPOINT a"], True),
        (["BEGIN", "SAVEPOINT a", "ROLLBACK\ufeff TO a"], True),
        (["BEGIN", "ROLLBACK /* c */"], False),
        (["BEGIN", "ROLLBACK TRANSACTION"], False),
        (["BEGIN", "COMMIT TRANSACTION"], False),
        (["BEGIN", "SAVEPOINT a", "RELEASE a"], True),
        (["BEGIN", "SAVEPOINT a", "RELEASE a", "COMMIT"], False),
        (["BEGIN; SAVEPOINT a; ROLLBACK /* c */ TO a"], True),
    ],
)
async def test_transaction_flag_follows_the_tracking_table(
    connected: Any, statements: list[str], expected: bool
) -> None:
    conn, _ = connected()
    for sql in statements:
        await conn.execute(sql)
    assert conn.in_transaction is expected


@pytest.mark.parametrize(
    "method", ["query_raw", "query_raw_typed", "fetch", "fetchall", "fetchone", "fetchval"]
)
async def test_query_methods_track_transaction_control(connected: Any, method: str) -> None:
    conn, _ = connected()
    await getattr(conn, method)("BEGIN")
    assert conn.in_transaction is True
    await getattr(conn, method)("COMMIT")
    assert conn.in_transaction is False
    await getattr(conn, method)("SAVEPOINT a")
    assert conn.in_transaction is True
    await getattr(conn, method)("ROLLBACK")
    assert conn.in_transaction is False


async def test_no_transaction_reply_clears_flag_without_invalidating(connected: Any) -> None:
    conn, proto = connected()
    await conn.execute("SAVEPOINT a")
    await conn.execute("RELEASE a")
    proto.fail_with["ROLLBACK"] = OperationalError(
        "cannot rollback - no transaction is active", code=1
    )
    with pytest.raises(OperationalError):
        await conn.execute("ROLLBACK")
    assert conn.in_transaction is False
    assert conn.is_connected


@pytest.mark.parametrize("code", sorted(TX_AUTO_ROLLBACK_PRIMARY_CODES))
async def test_auto_rollback_code_keeps_the_flag_until_the_server_settles_it(
    connected: Any, code: int
) -> None:
    """The code alone does not prove SQLite rolled back, e.g. code 10 "leader exec failed"."""
    conn, proto = connected()
    await conn.execute("BEGIN")
    proto.fail_with["INSERT"] = OperationalError("failed", code=code)
    with pytest.raises(OperationalError):
        await conn.execute("INSERT INTO t VALUES (1)")
    assert conn.in_transaction is True
    assert conn.is_connected
    proto.fail_with["ROLLBACK"] = OperationalError(
        "cannot rollback - no transaction is active", code=1
    )
    with pytest.raises(OperationalError):
        await conn.execute("ROLLBACK")
    assert conn.in_transaction is False


async def test_auto_rollback_code_outside_a_transaction_reports_none(connected: Any) -> None:
    conn, proto = connected()
    proto.fail_with["INSERT"] = OperationalError("disk I/O error", code=10)
    with pytest.raises(OperationalError):
        await conn.execute("INSERT INTO t VALUES (1)")
    assert conn.in_transaction is False


async def test_failed_statement_leaves_flag_alone(connected: Any) -> None:
    conn, proto = connected()
    await conn.execute("BEGIN")
    proto.fail_with["INSERT"] = OperationalError("constraint", code=19)
    with pytest.raises(OperationalError):
        await conn.execute("INSERT INTO t VALUES (1)")
    assert conn.in_transaction is True


CONSTRAINT = OperationalError("UNIQUE constraint failed", code=1555)


@pytest.mark.parametrize(
    ("batch", "expected"),
    [
        ("BEGIN; INSERT INTO t VALUES (1); INSERT INTO t VALUES (1)", True),
        ("SAVEPOINT a; INSERT INTO t VALUES (1); INSERT INTO t VALUES (1)", True),
        ("/* c */ \ufeffBEGIN; INSERT INTO t VALUES (1); INSERT INTO t VALUES (1)", True),
        # conservative: the batch may have failed before BEGIN or after COMMIT
        ("INSERT INTO t VALUES (1); BEGIN", True),
        ("BEGIN; COMMIT; INSERT INTO t VALUES (1)", True),
        ("INSERT INTO t VALUES (1); SAVEPOINT a; RELEASE a", True),
        ("INSERT INTO t VALUES (1); INSERT INTO t VALUES (1)", False),
    ],
)
async def test_failed_batch_reports_a_transaction_it_may_have_opened(
    connected: Any, batch: str, expected: bool
) -> None:
    conn, proto = connected()
    proto.fail_with[batch.split()[0].upper()] = CONSTRAINT
    with pytest.raises(OperationalError):
        await conn.execute(batch)
    assert conn.in_transaction is expected
    assert conn.is_connected


async def test_failed_batch_with_auto_rollback_code_still_reports_a_transaction(
    connected: Any,
) -> None:
    conn, proto = connected()
    proto.fail_with["BEGIN;"] = OperationalError("disk I/O error", code=10)
    with pytest.raises(OperationalError):
        await conn.execute("BEGIN; INSERT INTO t VALUES (1)")
    assert conn.in_transaction is True


async def test_failed_batch_answered_no_transaction_reports_none(connected: Any) -> None:
    conn, proto = connected()
    await conn.execute("BEGIN")
    proto.fail_with["COMMIT;"] = OperationalError(
        "cannot commit - no transaction is active", code=1
    )
    with pytest.raises(OperationalError):
        await conn.execute("COMMIT; COMMIT")
    assert conn.in_transaction is False


@pytest.mark.parametrize("method", ["query_raw", "query_raw_typed"])
async def test_failed_multi_statement_query_leaves_flag_alone(connected: Any, method: str) -> None:
    """The server rejects a multi-statement query before running any of it."""
    conn, proto = connected()
    proto.fail_with["BEGIN;"] = OperationalError("nonempty statement tail", code=1)
    with pytest.raises(OperationalError):
        await getattr(conn, method)("BEGIN; SELECT 1")
    assert conn.in_transaction is False
    assert conn.is_connected


async def test_failed_single_begin_leaves_flag_alone(connected: Any) -> None:
    conn, proto = connected()
    proto.fail_with["BEGIN"] = OperationalError("database is locked", code=5)
    with pytest.raises(OperationalError):
        await conn.execute("BEGIN IMMEDIATE")
    assert conn.in_transaction is False


async def test_failed_batch_that_loses_the_session_reports_no_transaction(connected: Any) -> None:
    conn, proto = connected()
    proto.fail_with["BEGIN;"] = OperationalError("not leader", code=next(iter(LEADER_ERROR_CODES)))
    with pytest.raises(OperationalError):
        await conn.execute("BEGIN; INSERT INTO t VALUES (1)")
    assert not conn.is_connected
    assert conn.in_transaction is False


async def test_transaction_after_failed_batch_lets_the_server_answer(connected: Any) -> None:
    conn, proto = connected()
    proto.fail_with["INSERT"] = CONSTRAINT
    with pytest.raises(OperationalError):
        await conn.execute("INSERT INTO t VALUES (1); BEGIN")
    del proto.fail_with["INSERT"]
    assert conn.in_transaction is True
    async with conn.transaction():
        await conn.execute("INSERT INTO t VALUES (2)")
    assert conn.in_transaction is False


async def test_transaction_after_failed_batch_surfaces_the_server_refusal(connected: Any) -> None:
    conn, proto = connected()
    proto.fail_with["BEGIN;"] = CONSTRAINT
    with pytest.raises(OperationalError):
        await conn.execute("BEGIN; INSERT INTO t VALUES (1); INSERT INTO t VALUES (1)")
    refusal = OperationalError("cannot start a transaction within a transaction", code=1)
    proto.fail_with["BEGIN"] = refusal
    with pytest.raises(OperationalError) as info:
        async with conn.transaction():
            pass
    assert info.value is refusal
    assert conn.in_transaction is True
    assert conn.is_connected


async def test_transaction_after_released_savepoint_lets_the_server_answer(connected: Any) -> None:
    conn, proto = connected()
    await conn.execute("SAVEPOINT a")
    with pytest.raises(InterfaceError, match="Nested"):
        async with conn.transaction():
            pass
    await conn.execute("RELEASE a")
    async with conn.transaction():
        pass
    assert proto.sent[-2:] == ["BEGIN", "COMMIT"]
    assert conn.in_transaction is False


async def test_request_on_a_dead_transport_is_refused_before_sending(connected: Any) -> None:
    conn, proto = connected()
    await conn.execute("BEGIN")
    proto.is_alive = False
    with pytest.raises(DqliteConnectionError, match="^Not connected") as info:
        await conn.execute("INSERT INTO t VALUES (1)")
    assert not isinstance(info.value, AmbiguousCommitError)
    assert proto.sent == ["BEGIN"]
    assert conn.in_transaction is False
    assert not conn.is_connected and not conn.closed


@pytest.mark.parametrize(
    "exc",
    [
        OperationalError("not leader", code=next(iter(LEADER_ERROR_CODES))),
        DqliteConnectionError("Connection closed by server"),
        ProtocolError("bad frame"),
        asyncio.CancelledError(),
    ],
)
async def test_lost_session_invalidates_the_connection(connected: Any, exc: BaseException) -> None:
    conn, proto = connected()
    await conn.execute("BEGIN")
    proto.fail_with["INSERT"] = exc
    with pytest.raises(type(exc)):
        await conn.execute("INSERT INTO t VALUES (1)")
    assert not conn.is_connected
    assert conn.in_transaction is False
    assert not conn.closed
    with pytest.raises(DqliteConnectionError, match="Not connected"):
        await conn.execute("SELECT 1")


async def test_transaction_context_manager_commits_and_rolls_back(connected: Any) -> None:
    conn, proto = connected()
    async with conn.transaction():
        await conn.execute("INSERT INTO t VALUES (1)")
    assert proto.sent == ["BEGIN", "INSERT INTO t VALUES (1)", "COMMIT"]
    assert conn.in_transaction is False
    with pytest.raises(ValueError, match="body"):
        async with conn.transaction():
            raise ValueError("body")
    assert proto.sent[-2:] == ["BEGIN", "ROLLBACK"]
    assert conn.in_transaction is False


async def test_transaction_rejects_nesting(connected: Any) -> None:
    conn, _ = connected()
    await conn.execute("BEGIN")
    with pytest.raises(InterfaceError, match="Nested transactions"):
        async with conn.transaction():
            pass


async def test_commit_during_leadership_loss_is_ambiguous(connected: Any) -> None:
    conn, proto = connected()
    proto.fail_with["COMMIT"] = OperationalError(
        "leadership lost", code=SQLITE_IOERR_LEADERSHIP_LOST
    )
    with pytest.raises(AmbiguousCommitError):
        async with conn.transaction():
            pass


async def test_concurrent_use_is_rejected(connected: Any, fake_protocol: Any) -> None:
    started = asyncio.Event()

    class SlowProtocol(fake_protocol):  # type: ignore[misc]
        async def exec_sql(self, db_id: int, sql: str, params: Any) -> tuple[int, int]:
            started.set()
            await asyncio.sleep(0.05)
            return (0, 0)

    conn, _ = connected(SlowProtocol())
    task = asyncio.create_task(conn.execute("SELECT 1"))
    await started.wait()
    with pytest.raises(InterfaceError, match="another operation is in progress"):
        await conn.execute("SELECT 2")
    await task


async def test_close_is_idempotent_and_final(connected: Any) -> None:
    conn, proto = connected()
    await conn.close()
    await conn.close()
    assert conn.closed and not conn.is_connected and not proto.is_alive
    with pytest.raises(InterfaceError, match="closed"):
        await conn.connect()


async def test_module_connect_terminates_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[DqliteConnection] = []
    original_init = DqliteConnection.__init__

    def tracking_init(self: DqliteConnection, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        created.append(self)

    async def failing_connect(self: DqliteConnection) -> None:
        raise OSError("boom")

    monkeypatch.setattr(DqliteConnection, "__init__", tracking_init)
    monkeypatch.setattr(DqliteConnection, "connect", failing_connect)
    with pytest.raises(OSError, match="boom"):
        await dqliteclient.connect("localhost:9001")
    assert len(created) == 1 and created[0].closed

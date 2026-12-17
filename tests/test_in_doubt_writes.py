"""A write whose outcome is in doubt raises AmbiguousCommitError; everything else stays plain."""

from __future__ import annotations

import asyncio
import pickle
from typing import Any

import pytest

from dqliteclient import (
    AmbiguousCommitError,
    AmbiguousConnectionError,
    ConnectionPool,
    DataError,
    DqliteConnectionError,
    OperationalError,
    ProtocolError,
    retry_with_backoff,
)
from dqliteclient.connection import _is_leader_change, is_no_transaction_error
from dqlitewire import (
    SQLITE_IOERR_LEADERSHIP_LOST,
    SQLITE_IOERR_LEADERSHIP_LOST_LEGACY,
    SQLITE_IOERR_NOT_LEADER,
    EncodeError,
)

LEADERSHIP_LOST = [SQLITE_IOERR_LEADERSHIP_LOST, SQLITE_IOERR_LEADERSHIP_LOST_LEGACY]


def lost_reply() -> DqliteConnectionError:
    return DqliteConnectionError("Server read from localhost:9001 timed out after 4.0s")


SQL_METHODS = ["execute", "query_raw", "query_raw_typed", "fetch", "fetchall", "fetchval"]

COMMITTING = [
    "INSERT INTO t VALUES (1)",
    "UPDATE t SET v = 2",
    "DELETE FROM t",
    "REPLACE INTO t VALUES (1)",
    "CREATE TABLE u (v)",
    "DROP TABLE u",
    "/* note */ insert into t values (1)",
    "﻿/* c */ ﻿INSERT INTO t VALUES (1)",
    "WITH s AS (SELECT 1) INSERT INTO t SELECT * FROM s",
    "PRAGMA user_version = 42",
    'PRAGMA "main".user_version = 5',
    "PRAGMA [main].user_version=5",
    "PRAGMA main.user_version(5)",
    "INSERT INTO t VALUES (1); INSERT INTO t VALUES (2)",
    "BEGIN; INSERT INTO t VALUES (1); COMMIT",
    "SELECT 1; INSERT INTO t VALUES (1)",
    "SAVEPOINT a; INSERT INTO t VALUES (1)",
    "COMMIT",
    "END",
    "RELEASE a",
    # unrecognised leading text counts as a write
    '"t"',
    "FROBNICATE t",
]

NOT_COMMITTING = [
    "SELECT 1",
    "select * from t where v = 'INSERT'",
    "VALUES (1)",
    "EXPLAIN INSERT INTO t VALUES (1)",
    "WITH s AS (SELECT 1) SELECT * FROM s",
    "PRAGMA user_version",
    "PRAGMA query_only = 1",
    "PRAGMA foreign_keys = ON",
    "PRAGMA table_info(t)",
    "SELECT 1; SELECT 2",
    "BEGIN; INSERT INTO t VALUES (1)",
    "BEGIN",
    "SAVEPOINT a",
    "ROLLBACK",
    "ROLLBACK TO a",
    "",
    "-- only a comment",
    "﻿ /* only a comment */",
]

LOST_SESSION = {
    "read-timeout": lost_reply,
    "closed": lambda: DqliteConnectionError("Connection closed by server"),
    "write-failed": lambda: DqliteConnectionError("Write failed: [Errno 32] Broken pipe"),
    "protocol": lambda: ProtocolError("wire decode failed: bad frame"),
}


@pytest.mark.parametrize("sql", COMMITTING)
@pytest.mark.parametrize("lost_name", LOST_SESSION)
async def test_autocommit_write_with_a_lost_session_is_ambiguous(
    connected: Any, sql: str, lost_name: str
) -> None:
    conn, proto = connected()
    lost = proto.fail_next = LOST_SESSION[lost_name]()
    with pytest.raises(AmbiguousConnectionError) as info:
        await conn.execute(sql)
    assert info.value.__cause__ is lost
    assert str(lost) in str(info.value)
    assert not conn.is_connected
    assert conn.in_transaction is False


async def test_ambiguous_lost_session_is_still_a_connection_error(connected: Any) -> None:
    """Handlers written for a lost connection still match."""
    conn, proto = connected()
    proto.fail_next = lost_reply()
    with pytest.raises(DqliteConnectionError) as info:
        await conn.execute("INSERT INTO t VALUES (1)")
    assert isinstance(info.value, AmbiguousCommitError)
    assert isinstance(info.value, OperationalError)
    assert info.value.code is None
    clone = pickle.loads(pickle.dumps(info.value))
    assert type(clone) is type(info.value) and str(clone) == str(info.value)
    assert clone.code is None


async def test_protocol_error_on_a_committing_statement_is_the_cause(connected: Any) -> None:
    conn, proto = connected()
    original = proto.fail_next = ProtocolError("wire decode failed: bad frame")
    with pytest.raises(AmbiguousConnectionError) as info:
        await conn.execute("INSERT INTO t VALUES (1)")
    assert not isinstance(info.value, ProtocolError)
    assert info.value.__cause__ is original
    assert "wire decode failed" in str(info.value)


def test_ambiguous_error_without_a_code_is_safe_for_code_readers() -> None:
    for exc in (AmbiguousConnectionError("x"), AmbiguousCommitError("x")):
        assert exc.code is None
        assert is_no_transaction_error(exc) is False
        assert _is_leader_change(exc) is False
        assert "x" in repr(exc)
    assert AmbiguousCommitError("x", 10506).code == 10506


@pytest.mark.parametrize("method", SQL_METHODS)
async def test_returning_write_through_any_sql_method_is_ambiguous(
    connected: Any, method: str
) -> None:
    conn, proto = connected()
    proto.fail_next = lost_reply()
    with pytest.raises(AmbiguousCommitError):
        await getattr(conn, method)("INSERT INTO t VALUES (1) RETURNING v")


@pytest.mark.parametrize("code", LEADERSHIP_LOST)
async def test_autocommit_write_losing_leadership_is_ambiguous(connected: Any, code: int) -> None:
    conn, proto = connected()
    original = proto.fail_next = OperationalError("leadership lost", code)
    with pytest.raises(AmbiguousCommitError) as info:
        await conn.execute("INSERT INTO t VALUES (1)")
    assert info.value.code == code
    assert info.value.__cause__ is original
    assert not isinstance(info.value, DqliteConnectionError)
    assert not conn.is_connected


@pytest.mark.parametrize("sql", ["COMMIT", "END", "RELEASE s"])
async def test_commit_or_release_with_a_lost_session_is_ambiguous(connected: Any, sql: str) -> None:
    conn, proto = connected()
    await conn.execute("BEGIN")
    await conn.execute("SAVEPOINT s")
    proto.fail_next = lost_reply()
    with pytest.raises(AmbiguousCommitError):
        await conn.execute(sql)
    assert conn.in_transaction is False


@pytest.mark.parametrize("sql", ["COMMIT", "END", "RELEASE s"])
@pytest.mark.parametrize("code", LEADERSHIP_LOST)
async def test_commit_or_release_losing_leadership_is_ambiguous(
    connected: Any, sql: str, code: int
) -> None:
    conn, proto = connected()
    await conn.execute("BEGIN")
    await conn.execute("SAVEPOINT s")
    proto.fail_next = OperationalError("leadership lost", code)
    with pytest.raises(AmbiguousCommitError) as info:
        await conn.execute(sql)
    assert info.value.code == code


@pytest.mark.parametrize("lost_name", LOST_SESSION)
async def test_transaction_commit_with_a_lost_session_is_ambiguous(
    connected: Any, lost_name: str
) -> None:
    conn, proto = connected()
    with pytest.raises(AmbiguousCommitError) as info:
        async with conn.transaction():
            await conn.execute("INSERT INTO t VALUES (1)")
            lost = proto.fail_next = LOST_SESSION[lost_name]()
    assert info.value.__cause__ is lost
    assert proto.sent == ["BEGIN", "INSERT INTO t VALUES (1)", "COMMIT"]


def lose(proto: Any, failure: str) -> None:
    proto.fail_next = (
        lost_reply()
        if failure == "lost-reply"
        else OperationalError("leadership lost", SQLITE_IOERR_LEADERSHIP_LOST)
    )


@pytest.mark.parametrize("failure", ["lost-reply", "leadership-lost"])
@pytest.mark.parametrize(
    "before",
    [
        ["SAVEPOINT a", "RELEASE a"],
        ["SAVEPOINT a"],
        ["SAVEPOINT a", "SAVEPOINT b", "RELEASE b"],
        ["BEGIN", "COMMIT"],
        ["BEGIN", "ROLLBACK"],
        ["BEGIN", "COMMIT TRANSACTION done"],
        ["BEGIN", "ROLLBACK TRANSACTION done"],
    ],
)
async def test_write_not_definitely_inside_a_begin_is_ambiguous(
    connected: Any, before: list[str], failure: str
) -> None:
    conn, proto = connected()
    for sql in before:
        await conn.execute(sql)
    lose(proto, failure)
    with pytest.raises(AmbiguousCommitError):
        await conn.execute("INSERT INTO t VALUES (1)")


@pytest.mark.parametrize("failure", ["lost-reply", "leadership-lost"])
@pytest.mark.parametrize(
    ("batch", "code"),
    [
        ("INSERT INTO nosuch VALUES (1); BEGIN", 1),
        ("BEGIN; INSERT INTO t VALUES (1); COMMIT; INSERT INTO t VALUES (1)", 1555),
    ],
)
async def test_write_after_a_failed_batch_is_ambiguous(
    connected: Any, batch: str, code: int, failure: str
) -> None:
    conn, proto = connected()
    proto.fail_next = OperationalError("failed", code)
    with pytest.raises(OperationalError):
        await conn.execute(batch)
    assert conn.in_transaction is True
    lose(proto, failure)
    with pytest.raises(AmbiguousCommitError):
        await conn.execute("INSERT INTO t VALUES (1)")


@pytest.mark.parametrize("failure", ["lost-reply", "leadership-lost"])
async def test_write_after_a_possible_auto_rollback_is_ambiguous(
    connected: Any, failure: str
) -> None:
    conn, proto = connected()
    await conn.execute("BEGIN")
    proto.fail_next = OperationalError("leader exec failed", 10)
    with pytest.raises(OperationalError):
        await conn.execute("INSERT INTO t VALUES (1)")
    lose(proto, failure)
    with pytest.raises(AmbiguousCommitError):
        await conn.execute("INSERT INTO t VALUES (2)")


async def test_pool_execute_with_a_lost_reply_is_ambiguous(
    connected: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = ConnectionPool(["localhost:9001"], min_size=0, max_size=1)
    created: list[Any] = []

    async def create() -> Any:
        conn, proto = connected()
        if not created:
            proto.fail_next = lost_reply()
        created.append(proto)
        return conn

    monkeypatch.setattr(pool, "_create_connection", create)
    with pytest.raises(AmbiguousCommitError):
        await pool.execute("INSERT INTO t VALUES (1)")
    await pool.execute("INSERT INTO t VALUES (2)")
    assert len(created) == 2
    await pool.close()


async def test_retry_with_backoff_does_not_retry_an_ambiguous_write(connected: Any) -> None:
    conn, proto = connected()
    calls = 0

    async def write() -> tuple[int, int]:
        nonlocal calls
        calls += 1
        proto.fail_next = lost_reply()
        result: tuple[int, int] = await conn.execute("INSERT INTO t VALUES (1)")
        return result

    with pytest.raises(AmbiguousCommitError):
        await retry_with_backoff(write, max_attempts=3, base_delay=0)
    assert calls == 1


# -- what stays a plain failure -------------------------------------------------------


@pytest.mark.parametrize("sql", NOT_COMMITTING)
@pytest.mark.parametrize("method", ["execute", "query_raw"])
async def test_statement_that_cannot_commit_keeps_the_plain_error(
    connected: Any, sql: str, method: str
) -> None:
    conn, proto = connected()
    lost = proto.fail_next = lost_reply()
    with pytest.raises(DqliteConnectionError) as info:
        await getattr(conn, method)(sql)
    assert info.value is lost


@pytest.mark.parametrize("code", LEADERSHIP_LOST)
async def test_read_losing_leadership_keeps_the_plain_error(connected: Any, code: int) -> None:
    conn, proto = connected()
    error = proto.fail_next = OperationalError("leadership lost", code)
    with pytest.raises(OperationalError) as info:
        await conn.fetchall("SELECT 1")
    assert info.value is error


@pytest.mark.parametrize("lost_name", LOST_SESSION)
@pytest.mark.parametrize(
    "inside", [[], ["SAVEPOINT a"], ["SAVEPOINT a", "ROLLBACK /* c */ TO a"], ["SELECT 1"]]
)
async def test_write_inside_a_transaction_keeps_the_plain_error(
    connected: Any, inside: list[str], lost_name: str
) -> None:
    """The server's transaction dies with the session, so nothing was applied."""
    conn, proto = connected()
    await conn.execute("BEGIN")
    for sql in inside:
        await conn.execute(sql)
    lost = proto.fail_next = LOST_SESSION[lost_name]()
    with pytest.raises(type(lost)) as info:
        await conn.execute("INSERT INTO t VALUES (1)")
    assert info.value is lost


@pytest.mark.parametrize("code", LEADERSHIP_LOST)
async def test_write_inside_a_transaction_losing_leadership_keeps_the_plain_error(
    connected: Any, code: int
) -> None:
    conn, proto = connected()
    await conn.execute("BEGIN")
    error = proto.fail_next = OperationalError("leadership lost", code)
    with pytest.raises(OperationalError) as info:
        await conn.execute("INSERT INTO t VALUES (1)")
    assert info.value is error


async def test_write_in_a_transaction_body_keeps_the_plain_error(connected: Any) -> None:
    conn, proto = connected()
    with pytest.raises(DqliteConnectionError) as info:
        async with conn.transaction():
            lost = proto.fail_next = lost_reply()
            await conn.execute("INSERT INTO t VALUES (1)")
    assert info.value is lost


async def test_not_leader_is_a_clean_rejection(connected: Any) -> None:
    conn, proto = connected()
    error = proto.fail_next = OperationalError("not leader", SQLITE_IOERR_NOT_LEADER)
    with pytest.raises(OperationalError) as info:
        await conn.execute("INSERT INTO t VALUES (1)")
    assert info.value is error


async def test_plain_ioerr_is_not_ambiguous(connected: Any) -> None:
    """Known limit: code 10 "leader exec failed" may hide a replicated write."""
    conn, proto = connected()
    error = proto.fail_next = OperationalError("leader exec failed", 10)
    with pytest.raises(OperationalError) as info:
        await conn.execute("INSERT INTO t VALUES (1)")
    assert info.value is error
    assert conn.is_connected


async def test_encode_failure_stays_a_data_error(connected: Any) -> None:
    conn, proto = connected()
    proto.fail_next = EncodeError("cannot encode")
    with pytest.raises(DataError):
        await conn.execute("INSERT INTO t VALUES (?)", [object()])
    assert conn.is_connected


async def test_write_on_a_disconnected_connection_is_not_ambiguous(connected: Any) -> None:
    conn, proto = connected()
    proto.fail_next = lost_reply()
    with pytest.raises(DqliteConnectionError):
        await conn.execute("SELECT 1")
    with pytest.raises(DqliteConnectionError, match="Not connected") as info:
        await conn.execute("INSERT INTO t VALUES (1)")
    assert not isinstance(info.value, AmbiguousCommitError)


@pytest.mark.parametrize("method", SQL_METHODS)
async def test_write_on_a_session_already_closed_is_plain_and_never_sent(
    connected: Any, method: str
) -> None:
    conn, proto = connected()
    proto.is_alive = False
    with pytest.raises(DqliteConnectionError, match="^Not connected") as info:
        await getattr(conn, method)("INSERT INTO t VALUES (1) RETURNING v")
    assert not isinstance(info.value, AmbiguousCommitError)
    assert proto.sent == []
    assert not conn.is_connected


async def test_retry_with_backoff_retries_a_write_on_a_session_already_closed(
    connected: Any,
) -> None:
    connections = [connected(), connected()]
    connections[0][1].is_alive = False
    calls = 0

    async def write() -> tuple[int, int]:
        nonlocal calls
        conn, _ = connections[calls]
        calls += 1
        result: tuple[int, int] = await conn.execute("INSERT INTO t VALUES (1)")
        return result

    await retry_with_backoff(write, max_attempts=3, base_delay=0)
    assert calls == 2
    assert connections[0][1].sent == []


async def test_cancelled_write_stays_a_cancellation(connected: Any) -> None:
    conn, proto = connected()
    proto.fail_next = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await conn.execute("INSERT INTO t VALUES (1)")
    assert not conn.is_connected


async def test_retry_with_backoff_still_retries_a_plain_lost_session(connected: Any) -> None:
    conn, _ = connected()
    calls = 0

    async def read() -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise lost_reply()
        return await conn.fetchval("SELECT 1")

    assert await retry_with_backoff(read, max_attempts=3, base_delay=0) == 1
    assert calls == 2

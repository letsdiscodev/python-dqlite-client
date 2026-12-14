"""Live: a write whose reply is lost raises AmbiguousCommitError when it may have been applied.

The loss is simulated for one client connection by the testlib's fault proxy, which sits
between the client and the leader; the cluster itself is not disturbed. Each test uses its
own database.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

import pytest

from dqliteclient import (
    AmbiguousCommitError,
    AmbiguousConnectionError,
    ClusterClient,
    ConnectionPool,
    DqliteConnection,
    DqliteConnectionError,
    DqliteError,
)

if TYPE_CHECKING:
    from dqlitetestlib import FaultProxy  # type: ignore[import-not-found]

pytestmark = pytest.mark.integration

LEADERSHIP_LOST = 10506  # SQLITE_IOERR_LEADERSHIP_LOST


class Scene:
    def __init__(self, proxy: FaultProxy, conn: DqliteConnection, observer: ConnectionPool) -> None:
        self.proxy = proxy
        self.conn = conn
        self._observer = observer

    async def rows(self) -> list[int]:
        """Ids in ``t``, read directly; waits out the lock an abandoned transaction holds."""
        last: DqliteError | None = None
        for _ in range(40):
            try:
                return [row[0] for row in await self._observer.fetchall("SELECT id FROM t")]
            except DqliteError as exc:
                last = exc
                await asyncio.sleep(0.5)
        raise AssertionError(f"could not read the table back: {last!r}")


@pytest.fixture
async def scene(cluster_node_addresses: list[str], fault_proxy: FaultProxy) -> AsyncIterator[Scene]:
    database = "in_doubt_" + uuid.uuid4().hex
    leader = await ClusterClient.from_addresses(cluster_node_addresses).find_leader()
    observer = ConnectionPool(cluster_node_addresses, database=database, min_size=0, max_size=1)
    conn = DqliteConnection(leader, database=database, timeout=1.5, dial_func=fault_proxy.dial)
    try:
        await conn.connect()
        await conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        yield Scene(fault_proxy, conn, observer)
    finally:
        with contextlib.suppress(DqliteError):
            await observer.execute("DROP TABLE IF EXISTS t")
        await conn.close()
        await observer.close()


async def test_autocommit_write_whose_reply_is_lost_is_ambiguous_and_applied(scene: Scene) -> None:
    scene.proxy.drop_replies = True
    with pytest.raises(AmbiguousConnectionError) as info:
        await scene.conn.execute("INSERT INTO t VALUES (42)")
    assert isinstance(info.value.__cause__, DqliteConnectionError)
    assert not scene.conn.is_connected
    assert await scene.rows() == [42]


async def test_write_answered_by_a_connection_reset_is_ambiguous_and_applied(scene: Scene) -> None:
    scene.proxy.reset_on_next_reply()
    with pytest.raises(AmbiguousConnectionError):
        await scene.conn.execute("INSERT INTO t VALUES (43)")
    assert not scene.conn.is_connected
    assert await scene.rows() == [43]


async def test_write_whose_reply_is_cut_short_is_ambiguous_and_applied(scene: Scene) -> None:
    scene.proxy.truncate_next_reply(5)
    with pytest.raises(AmbiguousConnectionError):
        await scene.conn.execute("INSERT INTO t VALUES (44)")
    assert not scene.conn.is_connected
    assert await scene.rows() == [44]


async def test_write_answered_with_leadership_lost_is_ambiguous_and_applied(scene: Scene) -> None:
    """The proxy swaps the leader's success reply for the failure a leader sends when it
    steps down after replicating the write. ``test_leadership_lost_live`` gets that failure
    from a real step-down."""
    scene.proxy.fail_next_reply(LEADERSHIP_LOST, "leadership lost")
    with pytest.raises(AmbiguousCommitError) as info:
        await scene.conn.execute("INSERT INTO t VALUES (45)")
    assert not isinstance(info.value, AmbiguousConnectionError)
    assert info.value.code == LEADERSHIP_LOST
    assert await scene.rows() == [45]


async def test_transaction_commit_whose_reply_is_lost_is_ambiguous_and_applied(
    scene: Scene,
) -> None:
    with pytest.raises(AmbiguousConnectionError):
        async with scene.conn.transaction():
            await scene.conn.execute("INSERT INTO t VALUES (7)")
            scene.proxy.drop_replies = True
    assert await scene.rows() == [7]


async def test_write_after_a_released_savepoint_whose_reply_is_lost_is_ambiguous(
    scene: Scene,
) -> None:
    await scene.conn.execute("SAVEPOINT a")
    await scene.conn.execute("RELEASE a")
    scene.proxy.drop_replies = True
    with pytest.raises(AmbiguousConnectionError):
        await scene.conn.execute("INSERT INTO t VALUES (9)")
    assert await scene.rows() == [9]


async def test_write_inside_a_transaction_whose_reply_is_lost_is_plain_and_not_applied(
    scene: Scene,
) -> None:
    """The server's transaction ends with the session."""
    with pytest.raises(DqliteConnectionError) as info:
        async with scene.conn.transaction():
            scene.proxy.drop_replies = True
            await scene.conn.execute("INSERT INTO t VALUES (3)")
    assert not isinstance(info.value, AmbiguousCommitError)
    await scene.conn.close()
    assert await scene.rows() == []


async def test_read_whose_reply_is_lost_is_plain(scene: Scene) -> None:
    scene.proxy.drop_replies = True
    with pytest.raises(DqliteConnectionError) as info:
        await scene.conn.fetchall("SELECT id FROM t")
    assert not isinstance(info.value, AmbiguousCommitError)


async def test_write_on_a_session_the_peer_already_closed_is_plain_and_not_applied(
    scene: Scene,
) -> None:
    scene.proxy.close_sessions()
    for _ in range(50):
        if not scene.conn.is_connected:
            break
        await asyncio.sleep(0.05)
    assert not scene.conn.is_connected
    with pytest.raises(DqliteConnectionError, match="^Not connected") as info:
        await scene.conn.execute("INSERT INTO t VALUES (1)")
    assert not isinstance(info.value, AmbiguousCommitError)
    assert await scene.rows() == []

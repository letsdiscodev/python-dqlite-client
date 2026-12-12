"""Live: a write whose reply is lost raises AmbiguousCommitError when it may have been applied.

The loss is simulated for one client connection by a local TCP proxy in front of the
leader that discards the leader's replies; the cluster itself is not disturbed. Each test
uses its own database.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import AsyncIterator

import pytest

from dqliteclient import (
    AmbiguousCommitError,
    AmbiguousConnectionError,
    ClusterClient,
    ConnectionPool,
    DqliteConnection,
    DqliteConnectionError,
    DqliteError,
    parse_address,
)

pytestmark = pytest.mark.integration


class ReplyDroppingProxy:
    def __init__(self, upstream: str) -> None:
        self._upstream = parse_address(upstream)
        self.drop_replies = False
        self._writers: list[asyncio.StreamWriter] = []
        self._server: asyncio.Server | None = None
        self.address = ""

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.address = f"127.0.0.1:{self._server.sockets[0].getsockname()[1]}"

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        up_reader, up_writer = await asyncio.open_connection(*self._upstream)
        self._writers += [writer, up_writer]
        await asyncio.gather(
            self._pump(reader, up_writer, replies=False),
            self._pump(up_reader, writer, replies=True),
        )

    async def _pump(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, *, replies: bool
    ) -> None:
        try:
            while data := await reader.read(65536):
                if replies and self.drop_replies:
                    continue
                writer.write(data)
                await writer.drain()
        except OSError:
            pass
        finally:
            writer.close()

    def close_sessions(self) -> None:
        for writer in self._writers:
            writer.close()

    async def stop(self) -> None:
        self.close_sessions()
        if self._server is not None:
            self._server.close()


class Scene:
    def __init__(
        self, proxy: ReplyDroppingProxy, conn: DqliteConnection, observer: ConnectionPool
    ) -> None:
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
async def scene(cluster_node_addresses: list[str]) -> AsyncIterator[Scene]:
    database = "in_doubt_" + uuid.uuid4().hex
    leader = await ClusterClient.from_addresses(cluster_node_addresses).find_leader()
    proxy = ReplyDroppingProxy(leader)
    await proxy.start()
    observer = ConnectionPool(cluster_node_addresses, database=database, min_size=0, max_size=1)
    conn = DqliteConnection(proxy.address, database=database, timeout=1.5)
    try:
        await conn.connect()
        await conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        yield Scene(proxy, conn, observer)
    finally:
        with contextlib.suppress(DqliteError):
            await observer.execute("DROP TABLE IF EXISTS t")
        await conn.close()
        await observer.close()
        await proxy.stop()


async def test_autocommit_write_whose_reply_is_lost_is_ambiguous_and_applied(scene: Scene) -> None:
    scene.proxy.drop_replies = True
    with pytest.raises(AmbiguousConnectionError) as info:
        await scene.conn.execute("INSERT INTO t VALUES (42)")
    assert isinstance(info.value.__cause__, DqliteConnectionError)
    assert not scene.conn.is_connected
    assert await scene.rows() == [42]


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

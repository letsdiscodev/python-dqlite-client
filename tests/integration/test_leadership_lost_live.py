"""Live, opt-in: a write is replicated, then its leader steps down before confirming it.

Runs on the testlib's netfault cluster, where the leader can be made deaf to its followers.
Skipped unless ``DQLITE_NETFAULT=1``.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING

import pytest

from dqliteclient import (
    AmbiguousCommitError,
    AmbiguousConnectionError,
    ConnectionPool,
    DqliteConnection,
    DqliteError,
)

if TYPE_CHECKING:
    from dqlitetestlib import NetfaultCluster  # type: ignore[import-not-found]

pytestmark = pytest.mark.integration

LEADERSHIP_LOST = 10506  # SQLITE_IOERR_LEADERSHIP_LOST


async def test_write_when_the_leader_steps_down_is_ambiguous_and_applied(
    netfault_cluster: NetfaultCluster,
) -> None:
    database = "leadership_lost_" + uuid.uuid4().hex
    leader = await netfault_cluster.control.find_leader()
    # Stepping down takes about two election timeouts; the read timeout must not fire first.
    conn = DqliteConnection(leader, database=database, timeout=60)
    await conn.connect()
    try:
        await conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        async with netfault_cluster.isolate_from_followers(leader):
            with pytest.raises(AmbiguousCommitError) as info:
                await conn.execute("INSERT INTO t VALUES (42)")
    finally:
        await conn.close()
    assert not isinstance(info.value, AmbiguousConnectionError)
    assert info.value.code == LEADERSHIP_LOST

    # The followers received the entry, so whichever is elected commits it.
    assert await _rows(netfault_cluster.addresses, database) == [42]


async def _rows(addresses: list[str], database: str) -> list[int]:
    pool = ConnectionPool(addresses, database=database, min_size=0, max_size=1)
    last: Exception | None = None
    try:
        for _ in range(120):  # until a new leader is elected
            try:
                return [row[0] for row in await pool.fetchall("SELECT id FROM t")]
            except (DqliteError, OSError) as exc:
                last = exc
                await asyncio.sleep(0.5)
    finally:
        await pool.close()
    raise AssertionError(f"could not read the table back: {last!r}")

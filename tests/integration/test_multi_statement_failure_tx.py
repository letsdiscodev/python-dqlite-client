"""A transaction the client does not report is never rolled back by the pool.

The pool then returns the connection to idle with the transaction open: the next
autocommit write on it is acknowledged, and lost when the connection closes. Each case
here once left such a transaction behind; the server runs the pieces of
``"BEGIN; INSERT ...; INSERT ..."`` one by one and keeps those before the failing one.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable

import pytest

from dqliteclient import ConnectionPool, DqliteConnection
from dqliteclient.exceptions import OperationalError

SQLITE_CONSTRAINT = 19

FAILING_BATCH = "BEGIN; INSERT INTO {t} VALUES (1); INSERT INTO {t} VALUES (1)"


@pytest.fixture
async def table(cluster_node_addresses: list[str]) -> AsyncIterator[str]:
    name = f"test_mstx_{uuid.uuid4().hex[:12]}"
    pool = ConnectionPool(cluster_node_addresses, min_size=0, max_size=1)
    try:
        await pool.execute(f"CREATE TABLE {name} (id INTEGER PRIMARY KEY)")
        yield name
        await pool.execute(f"DROP TABLE IF EXISTS {name}")
    finally:
        await pool.close()


async def _rows(addresses: list[str], table: str) -> list[int]:
    observer = ConnectionPool(addresses, min_size=0, max_size=1)
    try:
        return [r[0] for r in await observer.fetchall(f"SELECT id FROM {table} ORDER BY id")]
    finally:
        await observer.close()


@pytest.mark.integration
async def test_failed_batch_that_ran_begin_reports_a_transaction(
    cluster_node_addresses: list[str], table: str
) -> None:
    pool = ConnectionPool(cluster_node_addresses, min_size=0, max_size=1)
    try:
        async with pool.acquire() as conn:
            with pytest.raises(OperationalError) as info:
                await conn.execute(FAILING_BATCH.format(t=table))
            assert info.value.code & 0xFF == SQLITE_CONSTRAINT
            assert conn.in_transaction is True
            await conn.execute("ROLLBACK")
            assert conn.in_transaction is False
    finally:
        await pool.close()


@pytest.mark.integration
async def test_failed_multi_statement_query_runs_nothing(
    cluster_node_addresses: list[str], table: str
) -> None:
    pool = ConnectionPool(cluster_node_addresses, min_size=0, max_size=1)
    try:
        async with pool.acquire() as conn:
            with pytest.raises(OperationalError):
                await conn.query_raw(f"BEGIN; INSERT INTO {table} VALUES (1)")
            assert conn.in_transaction is False
            # A BEGIN that succeeds proves the failed query had not opened a transaction.
            await conn.execute("BEGIN")
            await conn.execute("ROLLBACK")
    finally:
        await pool.close()


async def _failed_batch(conn: DqliteConnection, table: str) -> None:
    with pytest.raises(OperationalError) as info:
        await conn.execute(FAILING_BATCH.format(t=table))
    assert info.value.code & 0xFF == SQLITE_CONSTRAINT


async def _failed_batch_before_begin(conn: DqliteConnection, table: str) -> None:
    with pytest.raises(OperationalError):
        await conn.execute(f"INSERT INTO nosuch_{table} VALUES (1); BEGIN")


async def _one_by_one(conn: DqliteConnection, table: str) -> None:
    await conn.execute("BEGIN")
    await conn.execute(f"INSERT INTO {table} VALUES (1)")
    with pytest.raises(OperationalError):
        await conn.execute(f"INSERT INTO {table} VALUES (1)")


def _statements(*statements: str) -> Callable[[DqliteConnection, str], Awaitable[None]]:
    async def run(conn: DqliteConnection, table: str) -> None:
        for sql in statements:
            await conn.execute(sql)

    return run


async def _begin_through_a_query(conn: DqliteConnection, table: str) -> None:
    await conn.query_raw("BEGIN")


LEFT_OPEN: dict[str, Callable[[DqliteConnection, str], Awaitable[None]]] = {
    "control-one-by-one": _one_by_one,
    "failed-batch": _failed_batch,
    "failed-batch-before-begin": _failed_batch_before_begin,
    "begin-through-a-query": _begin_through_a_query,
    "bom-after-comment": _statements("/* note */ ﻿BEGIN"),
    "rollback-comment-to": _statements("BEGIN", "SAVEPOINT a", "ROLLBACK /* c */ TO a"),
    "rollback-line-comment-to": _statements("SAVEPOINT a", "ROLLBACK -- c\nTO a"),
    "rollback-transaction-comment-to": _statements(
        "BEGIN", "SAVEPOINT a", "ROLLBACK TRANSACTION /* c */ TO SAVEPOINT a"
    ),
    "released-savepoint": _statements("SAVEPOINT a", "RELEASE a"),
}


@pytest.mark.integration
@pytest.mark.parametrize("left_open", LEFT_OPEN)
async def test_pooled_write_after_a_possibly_open_transaction_is_durable(
    cluster_node_addresses: list[str], table: str, left_open: str
) -> None:
    pool = ConnectionPool(cluster_node_addresses, min_size=0, max_size=1)
    try:
        async with pool.acquire() as conn:
            await LEFT_OPEN[left_open](conn, table)
        _, affected = await pool.execute(f"INSERT INTO {table} VALUES (2)")
        assert affected == 1
    finally:
        await pool.close()
    assert 2 in await _rows(cluster_node_addresses, table)

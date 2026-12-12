"""The transaction tracker reads SQL the way the server's SQLite does."""

from __future__ import annotations

import uuid

import pytest

from dqliteclient import DqliteConnection, OperationalError
from dqliteclient.connection import is_no_transaction_error


def throwaway_database() -> str:
    return f"sql_lexer_{uuid.uuid4().hex[:12]}"


async def assert_server_has_no_transaction(conn: DqliteConnection) -> None:
    with pytest.raises(OperationalError) as info:
        await conn.execute("ROLLBACK")
    assert is_no_transaction_error(info.value)


@pytest.mark.integration
async def test_unterminated_comment_runs_to_the_end_of_the_statement(cluster_address: str) -> None:
    async with DqliteConnection(cluster_address, database=throwaway_database()) as conn:
        await conn.execute("BEGIN")
        await conn.execute("SAVEPOINT a")
        await conn.execute("ROLLBACK /* unterminated TO a")
        assert conn.in_transaction is False
        await assert_server_has_no_transaction(conn)

        await conn.execute("BEGIN")
        await conn.execute("END /* unterminated")
        assert conn.in_transaction is False
        await assert_server_has_no_transaction(conn)


@pytest.mark.integration
async def test_byte_order_mark_is_white_space_only_before_a_token(cluster_address: str) -> None:
    async with DqliteConnection(cluster_address, database=throwaway_database()) as conn:
        await conn.execute("\ufeffBEGIN")
        await conn.execute("SAVEPOINT a")
        await conn.execute("ROLLBACK \ufeffTO a")
        assert conn.in_transaction is True
        for glued in ("COMMIT\ufeff", "ROLLBACK\ufeffTO a"):
            with pytest.raises(OperationalError, match="syntax error"):
                await conn.execute(glued)
            assert conn.in_transaction is True
        await conn.execute("\ufeffCOMMIT \ufeff")
        assert conn.in_transaction is False
        await assert_server_has_no_transaction(conn)


@pytest.mark.integration
async def test_trigger_body_using_end_as_a_column_does_not_end_the_transaction(
    cluster_address: str,
) -> None:
    async with DqliteConnection(cluster_address, database=throwaway_database()) as conn:
        await conn.execute('CREATE TABLE lexer_t (v, "begin", "end")')
        await conn.execute(
            "BEGIN; "
            "CREATE TRIGGER lexer_r AFTER INSERT ON lexer_t BEGIN "
            "UPDATE lexer_t SET v = end; "
            "END"
        )
        assert conn.in_transaction is True
        await conn.execute("COMMIT")
        assert conn.in_transaction is False
        await conn.execute("INSERT INTO lexer_t VALUES (1, 1, 5)")
        assert await conn.fetchall("SELECT v FROM lexer_t") == [[5]]


@pytest.mark.integration
async def test_trigger_body_using_begin_as_a_column_does_not_swallow_the_commit(
    cluster_address: str,
) -> None:
    async with DqliteConnection(cluster_address, database=throwaway_database()) as conn:
        await conn.execute('CREATE TABLE lexer_t (v, "begin", "end")')
        await conn.execute(
            "BEGIN; "
            "CREATE TRIGGER lexer_r AFTER INSERT ON lexer_t BEGIN "
            "UPDATE lexer_t SET v = 7 WHERE begin; "
            "END; "
            "COMMIT"
        )
        assert conn.in_transaction is False
        await assert_server_has_no_transaction(conn)
        await conn.execute("INSERT INTO lexer_t VALUES (1, 1, 5)")
        assert await conn.fetchall("SELECT v FROM lexer_t") == [[7]]

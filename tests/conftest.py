"""Pytest configuration for dqlite-client tests."""

import asyncio
import contextlib
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from dqliteclient.connection import DqliteConnection
from dqlitewire.constants import ValueType
from dqlitewire.messages import (
    DbResponse,
    LeaderResponse,
    ResultResponse,
    RowsResponse,
    WelcomeResponse,
)

# The sibling python-dqlite-dev checkout provides dqlitetestlib (cluster fixtures).
_TESTLIB = Path(__file__).resolve().parent.parent.parent / "python-dqlite-dev" / "testlib"
if _TESTLIB.exists() and str(_TESTLIB) not in sys.path:
    sys.path.insert(0, str(_TESTLIB))
if _TESTLIB.exists():
    pytest_plugins = ["dqlitetestlib.fixtures"]


@pytest.fixture
def mock_reader() -> AsyncMock:
    reader = AsyncMock()
    return reader


@pytest.fixture
def mock_writer() -> MagicMock:
    writer = MagicMock()
    writer.write = MagicMock()
    writer.drain = AsyncMock()
    writer.close = MagicMock()
    writer.wait_closed = AsyncMock()
    return writer


@pytest.fixture
def welcome_response() -> bytes:
    return WelcomeResponse(heartbeat_timeout=15000).encode()


@pytest.fixture
def leader_response() -> bytes:
    return LeaderResponse(node_id=1, address="localhost:9001").encode()


@pytest.fixture
def db_response() -> bytes:
    # Upstream always assigns id=0 to the first database on a fresh connection; mocks
    # MUST use db_id=0 to match (the client guards on it in open_database).
    return DbResponse(db_id=0).encode()


@pytest.fixture
def result_response() -> bytes:
    return ResultResponse(last_insert_id=1, rows_affected=1).encode()


@pytest.fixture
def rows_response() -> bytes:
    return RowsResponse(
        column_names=["id", "name"],
        column_types=[ValueType.INTEGER, ValueType.TEXT],
        rows=[[1, "test"]],
        has_more=False,
    ).encode()


@pytest.fixture
async def connected_connection(
    mock_reader: AsyncMock,
    mock_writer: MagicMock,
    welcome_response: bytes,
    db_response: bytes,
) -> AsyncIterator[tuple[DqliteConnection, AsyncMock, MagicMock]]:
    """Connected DqliteConnection with mocked transport; yields (conn, reader, writer)."""
    mock_reader.read.side_effect = [welcome_response, db_response]
    conn = DqliteConnection("localhost:9001")
    with patch("asyncio.open_connection", return_value=(mock_reader, mock_writer)):
        await conn.connect()
    try:
        yield conn, mock_reader, mock_writer
    finally:
        with contextlib.suppress(Exception):
            await conn.close()


class FakeProtocol:
    """Stands in for ``DqliteProtocol``: records statements, fails or hangs on request.

    ``fail_with`` and ``hang`` are keyed by the statement's first word; ``fail_next`` fails
    the next request whatever it is.
    """

    def __init__(self) -> None:
        self.is_alive = True
        self.sent: list[str] = []
        self.fail_with: dict[str, BaseException] = {}
        self.fail_next: BaseException | None = None
        self.hang: set[str] = set()

    async def _request(self, sql: str) -> None:
        self.sent.append(sql)
        exc, self.fail_next = self.fail_next, None
        if exc is not None:
            raise exc
        keyword = sql.split()[0].upper() if sql.split() else ""
        if keyword in self.fail_with:
            raise self.fail_with[keyword]
        if keyword in self.hang:
            await asyncio.Event().wait()

    async def exec_sql(self, db_id: int, sql: str, params: Any) -> tuple[int, int]:
        await self._request(sql)
        return (0, 0)

    async def query_sql(
        self, db_id: int, sql: str, params: Any
    ) -> tuple[list[str], list[list[Any]]]:
        await self._request(sql)
        return (["x"], [[1]])

    async def query_sql_typed(
        self, db_id: int, sql: str, params: Any
    ) -> tuple[list[str], list[int], list[list[int]], list[list[Any]]]:
        await self._request(sql)
        return (["x"], [1], [[1]], [[1]])

    def close(self) -> None:
        self.is_alive = False

    async def wait_closed(self) -> None:
        pass


def stub_connected(proto: FakeProtocol | None = None) -> tuple[DqliteConnection, FakeProtocol]:
    """A ``DqliteConnection`` that believes it is connected to ``proto``."""
    proto = proto or FakeProtocol()
    conn = DqliteConnection("localhost:9001")
    conn._protocol = proto  # type: ignore[assignment]
    conn._db_id = 1
    conn._state.connected = True
    return conn, proto


@pytest.fixture
def connected() -> Any:
    return stub_connected


@pytest.fixture
def fake_protocol() -> type[FakeProtocol]:
    return FakeProtocol

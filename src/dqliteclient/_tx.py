"""Transaction state of one session, inferred from the SQL sent and the replies received.

The wire protocol does not report whether a transaction is open. The state returns to
``NONE`` only on positive evidence; anything unrecognised leaves it alone or makes it
``UNKNOWN``.
"""

import enum
from collections.abc import Sequence
from typing import Final

from dqliteclient.sql import keyword, leading_keyword, main_verb, statements, tokens

__all__ = ["Kind", "TxState", "after_failure", "after_success", "classify", "may_commit"]


class TxState(enum.Enum):
    NONE = enum.auto()
    OPEN_BEGIN = enum.auto()
    OPEN_SAVEPOINT = enum.auto()  # opened by SAVEPOINT outside BEGIN, so a RELEASE may end it
    UNKNOWN = enum.auto()


class Kind(enum.Enum):
    BEGIN = enum.auto()
    SAVEPOINT = enum.auto()
    RELEASE = enum.auto()
    COMMIT = enum.auto()
    ROLLBACK = enum.auto()
    ROLLBACK_TO = enum.auto()
    UNCLEAR_END = enum.auto()  # starts with COMMIT, END or ROLLBACK; none of the forms above
    WRITE = enum.auto()
    READ = enum.auto()


_TX_CONTROL: Final[frozenset[Kind]] = frozenset(Kind) - {Kind.WRITE, Kind.READ}
_READ_KEYWORDS: Final[frozenset[str]] = frozenset({"SELECT", "VALUES", "EXPLAIN"})
# Pragmas that write nothing to the database whatever their argument: they change a
# setting of the session or report on the schema. A pragma that is not listed counts as a
# write when it has an argument.
_NEVER_WRITING_PRAGMAS: Final[frozenset[str]] = frozenset(
    {
        "BUSY_TIMEOUT",
        "CACHE_SIZE",
        "DEFER_FOREIGN_KEYS",
        "FOREIGN_KEYS",
        "IGNORE_CHECK_CONSTRAINTS",
        "QUERY_ONLY",
        "RECURSIVE_TRIGGERS",
        "FOREIGN_KEY_LIST",
        "INDEX_INFO",
        "INDEX_LIST",
        "INDEX_XINFO",
        "TABLE_INFO",
        "TABLE_LIST",
        "TABLE_XINFO",
    }
)
_NEEDS_ALL_TOKENS: Final[frozenset[str]] = frozenset(
    {"", "COMMIT", "END", "ROLLBACK", "PRAGMA", "WITH"}
)


def classify(sql: str) -> tuple[Kind, ...]:
    """The kind of each statement in ``sql``, in order."""
    if ";" in sql:
        return tuple(
            _classify_statement(keyword(statement[0]), statement) for statement in statements(sql)
        )
    first = leading_keyword(sql)
    return (_classify_statement(first, tokens(sql) if first in _NEEDS_ALL_TOKENS else ()),)


def may_commit(state: TxState, kinds: Sequence[Kind]) -> bool:
    """True if running ``kinds`` from ``state`` can make a write durable on its own."""
    for kind in kinds:
        if kind in (Kind.COMMIT, Kind.UNCLEAR_END, Kind.RELEASE):
            return True
        if kind is Kind.WRITE and state is not TxState.OPEN_BEGIN:
            return True
        state = _advance(state, kind)
    return False


def after_success(state: TxState, kinds: Sequence[Kind]) -> TxState:
    for kind in kinds:
        state = _advance(state, kind)
    return state


def after_failure(
    state: TxState,
    kinds: Sequence[Kind],
    *,
    is_exec: bool,
    no_transaction: bool,
    may_have_rolled_back: bool,
) -> TxState:
    """State after a server error reply that left the session usable.

    ``no_transaction`` is the server's "no transaction is active" reply;
    ``may_have_rolled_back`` is a result code after which SQLite may have rolled back.
    """
    if no_transaction:
        return TxState.NONE
    # Exec only: the server runs an exec's statements one by one and keeps the ones before
    # the failing one, but rejects a multi-statement query before running anything.
    if is_exec and len(kinds) > 1 and not _TX_CONTROL.isdisjoint(kinds):
        return TxState.UNKNOWN
    if may_have_rolled_back and state is not TxState.NONE:
        return TxState.UNKNOWN
    return state


def _advance(state: TxState, kind: Kind) -> TxState:
    match kind:
        case Kind.BEGIN:
            return TxState.OPEN_BEGIN
        case Kind.SAVEPOINT if state is TxState.NONE:
            return TxState.OPEN_SAVEPOINT
        case Kind.RELEASE if state is TxState.OPEN_SAVEPOINT:
            return TxState.UNKNOWN
        case Kind.COMMIT | Kind.ROLLBACK:
            return TxState.NONE
        case Kind.UNCLEAR_END if state is not TxState.NONE:
            return TxState.UNKNOWN
    return state


def _classify_statement(first: str, statement: Sequence[str]) -> Kind:
    if first in _READ_KEYWORDS:
        return Kind.READ
    match first:
        case "BEGIN":
            return Kind.BEGIN
        case "SAVEPOINT":
            return Kind.SAVEPOINT
        case "RELEASE":
            return Kind.RELEASE
        case "COMMIT" | "END":
            return Kind.COMMIT if not _after_transaction(statement) else Kind.UNCLEAR_END
        case "ROLLBACK":
            rest = _after_transaction(statement)
            if not rest:
                return Kind.ROLLBACK
            return Kind.ROLLBACK_TO if keyword(rest[0]) == "TO" else Kind.UNCLEAR_END
        case "PRAGMA":
            if "=" not in statement and "(" not in statement:
                return Kind.READ
            return Kind.READ if _pragma_name(statement) in _NEVER_WRITING_PRAGMAS else Kind.WRITE
        case "WITH":
            return Kind.READ if main_verb(statement) in ("SELECT", "VALUES") else Kind.WRITE
        case "":
            return Kind.WRITE if statement else Kind.READ
    return Kind.WRITE


def _pragma_name(statement: Sequence[str]) -> str:
    """The unquoted name in ``PRAGMA [schema.]name``, upper-cased, else ``""``."""
    name = statement[3:4] if statement[2:3] == ["."] else statement[1:2]
    return keyword(name[0]) if name else ""


def _after_transaction(statement: Sequence[str]) -> Sequence[str]:
    """The tokens after the leading keyword and an optional ``TRANSACTION``."""
    rest = statement[1:]
    return rest[1:] if rest and keyword(rest[0]) == "TRANSACTION" else rest

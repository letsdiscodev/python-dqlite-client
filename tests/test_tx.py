"""The transaction-state tracker: classification, transitions, and "may this request commit?"."""

from __future__ import annotations

import itertools
import sqlite3
from pathlib import Path

import pytest

from dqliteclient import _tx
from dqliteclient._tx import Kind, TxState, after_failure, after_success, classify, may_commit

NONE, BEGUN, SAVEPOINT, UNKNOWN = (
    TxState.NONE,
    TxState.OPEN_BEGIN,
    TxState.OPEN_SAVEPOINT,
    TxState.UNKNOWN,
)
STATES = [NONE, BEGUN, SAVEPOINT, UNKNOWN]


@pytest.mark.parametrize(
    ("sql", "kinds"),
    [
        ("BEGIN", [Kind.BEGIN]),
        ("begin immediate", [Kind.BEGIN]),
        ("BEGIN EXCLUSIVE TRANSACTION", [Kind.BEGIN]),
        ("/* c */ \ufeffBEGIN", [Kind.BEGIN]),
        ("-- c\n\ufeff /* d */ BEGIN", [Kind.BEGIN]),
        ("SAVEPOINT a", [Kind.SAVEPOINT]),
        ("RELEASE a", [Kind.RELEASE]),
        ("RELEASE SAVEPOINT a", [Kind.RELEASE]),
        ("COMMIT", [Kind.COMMIT]),
        ("commit transaction", [Kind.COMMIT]),
        ("END", [Kind.COMMIT]),
        ("END TRANSACTION -- done", [Kind.COMMIT]),
        ("\ufeffCOMMIT \ufeff", [Kind.COMMIT]),
        ("COMMIT;", [Kind.COMMIT]),
        ("COMMIT TRANSACTION name", [Kind.UNCLEAR_END]),
        ("END /* unterminated", [Kind.COMMIT]),
        ("END /*", [Kind.UNCLEAR_END]),
        ("ROLLBACK", [Kind.ROLLBACK]),
        ("rollback transaction", [Kind.ROLLBACK]),
        ("ROLLBACK /* c */", [Kind.ROLLBACK]),
        ("ROLLBACK -- TO a", [Kind.ROLLBACK]),
        ("ROLLBACK;", [Kind.ROLLBACK]),
        ("ROLLBACK TO a", [Kind.ROLLBACK_TO]),
        ("ROLLBACK TO SAVEPOINT a", [Kind.ROLLBACK_TO]),
        ('rollback to "a"', [Kind.ROLLBACK_TO]),
        ("ROLLBACK /* c */ TO a", [Kind.ROLLBACK_TO]),
        ("ROLLBACK -- c\nTO a", [Kind.ROLLBACK_TO]),
        ("ROLLBACK \ufeffTO a", [Kind.ROLLBACK_TO]),
        ("ROLLBACK/**/TO a", [Kind.ROLLBACK_TO]),
        ("ROLLBACK TRANSACTION TO SAVEPOINT a", [Kind.ROLLBACK_TO]),
        ("ROLLBACK TRANSACTION /* c */ TO SAVEPOINT a", [Kind.ROLLBACK_TO]),
        ("ROLLBACK TRANSACTION name", [Kind.UNCLEAR_END]),
        ("ROLLBACK /* unterminated TO a", [Kind.ROLLBACK]),
        ("ROLLBACK /*", [Kind.UNCLEAR_END]),
        ("SELECT 1", [Kind.READ]),
        ("select * from t where v = 'INSERT'", [Kind.READ]),
        ("VALUES (1)", [Kind.READ]),
        ("EXPLAIN INSERT INTO t VALUES (1)", [Kind.READ]),
        ("WITH s AS (SELECT 1) SELECT * FROM s", [Kind.READ]),
        ("WITH s AS (SELECT 'delete') SELECT * FROM s", [Kind.READ]),
        ("WITH s AS (SELECT replace('a', 'a', 'b')) SELECT * FROM s", [Kind.READ]),
        ("WITH s\nAS (SELECT 1) SELECT * FROM s", [Kind.READ]),
        ("WITH replace AS (SELECT 1) SELECT * FROM replace", [Kind.READ]),
        ("WITH s AS (SELECT 1) VALUES (1)", [Kind.READ]),
        ("PRAGMA user_version", [Kind.READ]),
        ("PRAGMA main.user_version", [Kind.READ]),
        # pragmas that never write, with an argument
        ("PRAGMA query_only = 1", [Kind.READ]),
        ("pragma Query_Only=0", [Kind.READ]),
        ("PRAGMA query_only(1)", [Kind.READ]),
        ("PRAGMA foreign_keys = ON", [Kind.READ]),
        ("PRAGMA main.foreign_keys = OFF", [Kind.READ]),
        ('PRAGMA "main".defer_foreign_keys = 1', [Kind.READ]),
        ("PRAGMA /* c */ busy_timeout = 5000", [Kind.READ]),
        ("PRAGMA table_info(t)", [Kind.READ]),
        ('PRAGMA main.table_xinfo("t")', [Kind.READ]),
        ("PRAGMA index_list(t)", [Kind.READ]),
        ("PRAGMA foreign_key_list(t)", [Kind.READ]),
        ("", [Kind.READ]),
        ("  \ufeff -- only a comment", [Kind.READ]),
        ("/* only a comment */", [Kind.READ]),
        (";", []),
        ("INSERT INTO t VALUES (1)", [Kind.WRITE]),
        ("/* note */ insert into t values (1)", [Kind.WRITE]),
        ("\ufeff/* c */ \ufeffINSERT INTO t VALUES (1)", [Kind.WRITE]),
        ("UPDATE t SET v = 2", [Kind.WRITE]),
        ("DELETE FROM t", [Kind.WRITE]),
        ("REPLACE INTO t VALUES (1)", [Kind.WRITE]),
        ("CREATE TABLE u (v)", [Kind.WRITE]),
        ("DROP TABLE u", [Kind.WRITE]),
        ("VACUUM", [Kind.WRITE]),
        ("WITH s AS (SELECT 1) INSERT INTO t SELECT * FROM s", [Kind.WRITE]),
        ("WITH s(x)AS(SELECT 1)DELETE FROM t", [Kind.WRITE]),
        ('WITH "s" AS (SELECT 1) UPDATE t SET v = 1', [Kind.WRITE]),
        ("PRAGMA user_version = 42", [Kind.WRITE]),
        ('PRAGMA "main".user_version = 5', [Kind.WRITE]),
        ("PRAGMA [main].user_version=5", [Kind.WRITE]),
        ("PRAGMA `main`.user_version = 5", [Kind.WRITE]),
        ("PRAGMA main.user_version(5)", [Kind.WRITE]),
        # a pragma with an argument counts as a write unless it is listed as never
        # writing; a quoted name is not looked up
        ("PRAGMA journal_mode = WAL", [Kind.WRITE]),
        ("PRAGMA query_only.user_version = 5", [Kind.WRITE]),
        ('PRAGMA "query_only" = 1', [Kind.WRITE]),
        ("PRAGMA = 1", [Kind.WRITE]),
        ("PRAGMA main. = 1", [Kind.WRITE]),
        # over-reports: a pragma that only reads but is not listed (integrity_check), and
        # a WITH whose main statement cannot be found
        ("PRAGMA integrity_check(10)", [Kind.WRITE]),
        ("WITH s AS (SELECT 1", [Kind.WRITE]),
        ("WITH s AS (SELECT 1) FROBNICATE", [Kind.WRITE]),
        # unrecognised leading text counts as a write
        ('"t"', [Kind.WRITE]),
        ("?", [Kind.WRITE]),
        ("(SELECT 1)", [Kind.WRITE]),
        ("FROBNICATE", [Kind.WRITE]),
        # SQLite reads a byte order mark glued to a word as part of the word
        ("\ufeffCOMMIT\ufeff", [Kind.WRITE]),
        ("ROLLBACK\ufeffTO a", [Kind.WRITE]),
        ("BEGIN; INSERT INTO t VALUES (1); COMMIT", [Kind.BEGIN, Kind.WRITE, Kind.COMMIT]),
        ("SELECT ';'; SELECT 2;", [Kind.READ, Kind.READ]),
        (
            "CREATE TRIGGER r AFTER INSERT ON t BEGIN DELETE FROM u; END; COMMIT",
            [Kind.WRITE, Kind.COMMIT],
        ),
    ],
)
def test_classify(sql: str, kinds: list[Kind]) -> None:
    assert list(classify(sql)) == kinds


SUCCESS = {
    #                    NONE       OPEN_BEGIN  OPEN_SAVEPOINT  UNKNOWN
    Kind.BEGIN: [BEGUN, BEGUN, BEGUN, BEGUN],
    Kind.SAVEPOINT: [SAVEPOINT, BEGUN, SAVEPOINT, UNKNOWN],
    Kind.RELEASE: [NONE, BEGUN, UNKNOWN, UNKNOWN],
    Kind.COMMIT: [NONE, NONE, NONE, NONE],
    Kind.ROLLBACK: [NONE, NONE, NONE, NONE],
    Kind.ROLLBACK_TO: [NONE, BEGUN, SAVEPOINT, UNKNOWN],
    Kind.UNCLEAR_END: [NONE, UNKNOWN, UNKNOWN, UNKNOWN],
    Kind.WRITE: [NONE, BEGUN, SAVEPOINT, UNKNOWN],
    Kind.READ: [NONE, BEGUN, SAVEPOINT, UNKNOWN],
}


@pytest.mark.parametrize("kind", list(Kind))
def test_successful_statement_transitions(kind: Kind) -> None:
    assert [after_success(state, [kind]) for state in STATES] == SUCCESS[kind]


def test_only_an_exact_commit_or_rollback_returns_to_none() -> None:
    for kind, state in itertools.product(Kind, [BEGUN, SAVEPOINT, UNKNOWN]):
        if after_success(state, [kind]) is NONE:
            assert kind in (Kind.COMMIT, Kind.ROLLBACK)


@pytest.mark.parametrize(
    ("state", "kinds", "expected"),
    [
        (NONE, [Kind.BEGIN, Kind.WRITE, Kind.COMMIT], NONE),
        (NONE, [Kind.BEGIN, Kind.WRITE], BEGUN),
        (NONE, [Kind.SAVEPOINT, Kind.RELEASE], UNKNOWN),
        (NONE, [Kind.SAVEPOINT, Kind.SAVEPOINT, Kind.RELEASE, Kind.ROLLBACK_TO], UNKNOWN),
        (NONE, [Kind.BEGIN, Kind.SAVEPOINT, Kind.RELEASE], BEGUN),
        (UNKNOWN, [Kind.ROLLBACK, Kind.BEGIN], BEGUN),
        (BEGUN, [Kind.COMMIT, Kind.SAVEPOINT], SAVEPOINT),
        (BEGUN, [], BEGUN),
    ],
)
def test_successful_batch_folds_its_statements(
    state: TxState, kinds: list[Kind], expected: TxState
) -> None:
    assert after_success(state, kinds) is expected


def failed(
    state: TxState,
    kinds: list[Kind],
    *,
    is_exec: bool = True,
    no_transaction: bool = False,
    may_have_rolled_back: bool = False,
) -> TxState:
    return after_failure(
        state,
        kinds,
        is_exec=is_exec,
        no_transaction=no_transaction,
        may_have_rolled_back=may_have_rolled_back,
    )


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("kind", list(Kind))
@pytest.mark.parametrize("is_exec", [True, False])
def test_failed_single_statement_leaves_the_state(
    state: TxState, kind: Kind, is_exec: bool
) -> None:
    assert failed(state, [kind], is_exec=is_exec) is state


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("control", sorted(set(Kind) - {Kind.WRITE, Kind.READ}, key=str))
def test_failed_exec_batch_with_transaction_control_is_unknown(
    state: TxState, control: Kind
) -> None:
    assert failed(state, [Kind.WRITE, control]) is UNKNOWN
    assert failed(state, [control, Kind.READ]) is UNKNOWN
    assert failed(state, [control, Kind.READ], may_have_rolled_back=True) is UNKNOWN


@pytest.mark.parametrize("state", STATES)
def test_failed_exec_batch_without_transaction_control_leaves_the_state(state: TxState) -> None:
    assert failed(state, [Kind.WRITE, Kind.READ, Kind.WRITE]) is state


@pytest.mark.parametrize("state", STATES)
def test_failed_multi_statement_query_leaves_the_state(state: TxState) -> None:
    assert failed(state, [Kind.BEGIN, Kind.READ], is_exec=False) is state


@pytest.mark.parametrize("kinds", [[Kind.WRITE], [Kind.COMMIT], [Kind.BEGIN, Kind.WRITE]])
def test_result_code_that_may_have_rolled_back_never_proves_none(kinds: list[Kind]) -> None:
    results = [failed(state, kinds, may_have_rolled_back=True) for state in STATES]
    assert results[1:] == [UNKNOWN, UNKNOWN, UNKNOWN]
    assert results[0] is (NONE if len(kinds) == 1 else UNKNOWN)


@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("kinds", [[Kind.ROLLBACK], [Kind.COMMIT, Kind.BEGIN, Kind.WRITE]])
def test_no_transaction_reply_proves_none(state: TxState, kinds: list[Kind]) -> None:
    assert failed(state, kinds, no_transaction=True) is NONE
    assert failed(state, kinds, no_transaction=True, may_have_rolled_back=True) is NONE


MAY_COMMIT = {
    #                    NONE   OPEN_BEGIN  OPEN_SAVEPOINT  UNKNOWN
    Kind.BEGIN: [False, False, False, False],
    Kind.SAVEPOINT: [False, False, False, False],
    Kind.RELEASE: [True, True, True, True],
    Kind.COMMIT: [True, True, True, True],
    Kind.ROLLBACK: [False, False, False, False],
    Kind.ROLLBACK_TO: [False, False, False, False],
    Kind.UNCLEAR_END: [True, True, True, True],
    Kind.WRITE: [True, False, True, True],
    Kind.READ: [False, False, False, False],
}


@pytest.mark.parametrize("kind", list(Kind))
def test_may_commit_single_statement(kind: Kind) -> None:
    assert [may_commit(state, [kind]) for state in STATES] == MAY_COMMIT[kind]


@pytest.mark.parametrize(
    ("state", "kinds", "expected"),
    [
        (NONE, [Kind.BEGIN, Kind.WRITE], False),
        (NONE, [Kind.BEGIN, Kind.WRITE, Kind.COMMIT], True),
        (NONE, [Kind.READ, Kind.WRITE], True),
        (NONE, [Kind.READ, Kind.READ], False),
        (NONE, [Kind.SAVEPOINT, Kind.WRITE], True),
        (BEGUN, [Kind.WRITE, Kind.WRITE], False),
        (BEGUN, [Kind.ROLLBACK, Kind.WRITE], True),
        (BEGUN, [Kind.ROLLBACK_TO, Kind.WRITE], False),
        (BEGUN, [Kind.UNCLEAR_END], True),
        (UNKNOWN, [Kind.BEGIN, Kind.WRITE], False),
        (SAVEPOINT, [Kind.ROLLBACK, Kind.BEGIN, Kind.WRITE], False),
        (NONE, [], False),
    ],
)
def test_may_commit_walks_the_batch_with_the_same_transitions(
    state: TxState, kinds: list[Kind], expected: bool
) -> None:
    assert may_commit(state, kinds) is expected


@pytest.mark.parametrize("name", sorted(_tx._NEVER_WRITING_PRAGMAS))
@pytest.mark.parametrize("argument", ["= 1", "= 0", "(t)", "(i)", "= 5000"])
def test_never_writing_pragma_leaves_the_database_file_unchanged(
    tmp_path: Path, name: str, argument: str
) -> None:
    path = tmp_path / "x.db"
    setup = sqlite3.connect(path, isolation_level=None)
    setup.executescript(
        "CREATE TABLE p (id INTEGER PRIMARY KEY);"
        "CREATE TABLE t (a, b REFERENCES p (id));"
        "CREATE INDEX i ON t (a);"
        "INSERT INTO t VALUES (1, NULL);"
    )
    setup.close()
    before = path.read_bytes()

    connection = sqlite3.connect(path, isolation_level=None)
    connection.execute(f"PRAGMA {name.lower()} {argument}").fetchall()
    assert connection.total_changes == 0
    connection.close()

    assert path.read_bytes() == before
    assert _tx.classify(f"PRAGMA {name.lower()} {argument}") == (Kind.READ,)

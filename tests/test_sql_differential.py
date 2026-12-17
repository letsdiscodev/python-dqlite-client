"""The SQL lexer checked against SQLite itself, through the standard library's ``sqlite3``.

For each statement SQLite is asked: does it prepare, does it use named variables, what does
it do (through the authorizer), and where does it end. The answers must match what
``dqliteclient.sql`` and the transaction tracker derive from the text alone.
"""

from __future__ import annotations

import random
import re
import sqlite3
import warnings
from dataclasses import dataclass

import pytest

from dqliteclient._tx import _NEVER_WRITING_PRAGMAS, Kind, TxState, after_success, classify
from dqliteclient.sql import split_statements, statements, tokens, variables

SCHEMA = """
CREATE TABLE t (v, "begin", "end", "case");
CREATE TABLE u (x, y, "begin", "end", "case");
CREATE TABLE "begin" (a, "end");
CREATE TABLE "end" (a);
CREATE TABLE log (msg);
CREATE VIEW w AS SELECT v FROM t;
"""

READ_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}
TX_ACTIONS: dict[tuple[int, str | None], Kind] = {
    (sqlite3.SQLITE_TRANSACTION, "BEGIN"): Kind.BEGIN,
    (sqlite3.SQLITE_TRANSACTION, "COMMIT"): Kind.COMMIT,
    (sqlite3.SQLITE_TRANSACTION, "ROLLBACK"): Kind.ROLLBACK,
    (sqlite3.SQLITE_SAVEPOINT, "BEGIN"): Kind.SAVEPOINT,
    (sqlite3.SQLITE_SAVEPOINT, "RELEASE"): Kind.RELEASE,
    (sqlite3.SQLITE_SAVEPOINT, "ROLLBACK"): Kind.ROLLBACK_TO,
}


def database() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:", isolation_level=None)
    db.executescript(SCHEMA)
    return db


def prepare(db: sqlite3.Connection, sql: str, params: tuple[None, ...] = ()) -> None:
    """Prepare ``sql`` without running it: EXPLAIN it, unless it is itself an EXPLAIN."""
    try:
        db.execute("EXPLAIN " + sql, params)
    except sqlite3.OperationalError as exc:
        if 'near "EXPLAIN"' not in str(exc):
            raise
        db.execute(sql, params)


@dataclass
class Facts:
    parameters: int
    named: bool
    actions: set[tuple[int, str | None, str | None]]


def sqlite_facts(sql: str) -> Facts | None:
    """What SQLite makes of ``sql``; ``None`` if it does not prepare as one statement."""
    db = database()
    actions: set[tuple[int, str | None, str | None]] = set()

    def authorizer(action: int, arg1: str | None, arg2: str | None, *_: object) -> int:
        actions.add((action, arg1, arg2))
        return sqlite3.SQLITE_OK

    db.set_authorizer(authorizer)
    parameters = 0
    named = False
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        try:
            prepare(db, sql)
        except sqlite3.ProgrammingError as exc:
            uses = re.search(r"uses (\d+)", str(exc))
            if uses is None:
                return None
            parameters = int(uses[1])
            try:
                prepare(db, sql, (None,) * parameters)
            except (DeprecationWarning, sqlite3.ProgrammingError):
                named = True  # a named variable bound from a sequence
        except sqlite3.Error:
            return None
    return Facts(parameters, named, actions)


# Each of these prepares in SQLite against SCHEMA.
STATEMENTS = [
    # transaction control
    "BEGIN",
    "begin immediate",
    "BEGIN EXCLUSIVE TRANSACTION",
    "/* c */ \ufeffBEGIN",
    "-- c\n\ufeff /* d */ BEGIN",
    "SAVEPOINT a",
    "RELEASE a",
    "RELEASE SAVEPOINT a",
    "COMMIT",
    "commit transaction",
    "END",
    "END TRANSACTION -- done",
    "\ufeffCOMMIT \ufeff",
    "COMMIT;",
    "END /* unterminated",
    "ROLLBACK",
    "rollback transaction",
    "ROLLBACK /* c */",
    "ROLLBACK -- TO a",
    "ROLLBACK;",
    "ROLLBACK TO a",
    "ROLLBACK TO SAVEPOINT a",
    'rollback to "a"',
    "ROLLBACK /* c */ TO a",
    "ROLLBACK -- c\nTO a",
    "ROLLBACK \ufeffTO a",
    "ROLLBACK/**/TO a",
    "ROLLBACK TRANSACTION TO SAVEPOINT a",
    "ROLLBACK TRANSACTION /* c */ TO SAVEPOINT a",
    "ROLLBACK /* unterminated TO a",
    # reads
    "SELECT 1",
    "select * from t where v = 'INSERT'",
    "VALUES (1)",
    "EXPLAIN INSERT INTO t (v) VALUES (1)",
    "EXPLAIN QUERY PLAN SELECT 1",
    "WITH s AS (SELECT 1) SELECT * FROM s",
    "WITH s AS (SELECT 'delete') SELECT * FROM s",
    "WITH s AS (SELECT replace('a', 'a', 'b')) SELECT * FROM s",
    "WITH s\nAS (SELECT 1) SELECT * FROM s",
    "WITH replace AS (SELECT 1) SELECT * FROM replace",
    "WITH s AS (SELECT 1) VALUES (1)",
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT x FROM c LIMIT 2",
    "PRAGMA user_version",
    "PRAGMA main.user_version",
    "PRAGMA table_info(t)",
    # writes
    "INSERT INTO t (v) VALUES (1)",
    "/* note */ insert into t (v) values (1)",
    "\ufeff/* c */ \ufeffINSERT INTO t (v) VALUES (1)",
    "UPDATE t SET v = 2",
    "DELETE FROM t",
    "REPLACE INTO t (v) VALUES (1)",
    "CREATE TABLE z (v)",
    "DROP TABLE t",
    "VACUUM",
    "WITH s AS (SELECT 1) INSERT INTO t (v) SELECT * FROM s",
    "WITH s(x)AS(SELECT 1)DELETE FROM t",
    'WITH "s" AS (SELECT 1) UPDATE t SET v = 1',
    "WITH c AS MATERIALIZED (SELECT 1) INSERT INTO t (v) SELECT * FROM c",
    "WITH c AS (WITH e AS (SELECT 1) SELECT * FROM e) INSERT INTO t (v) SELECT * FROM c",
    "INSERT INTO t (v) VALUES (1) RETURNING v",
    "PRAGMA user_version = 42",
    'PRAGMA "main".user_version = 5',
    "PRAGMA [main].user_version=5",
    "PRAGMA `main`.user_version = 5",
    "PRAGMA main.user_version(5)",
    "CREATE TRIGGER r AFTER INSERT ON t BEGIN DELETE FROM u; UPDATE u SET x = end; END",
    # variables
    "SELECT ?",
    "SELECT ?3",
    "SELECT ?1, ?1",
    "SELECT ?, ?1",
    "SELECT ?2, ?",
    "SELECT ?1, ?, ?5, ?",
    "SELECT :x",
    "SELECT @x",
    "SELECT $x",
    "SELECT :x, ?",
    "SELECT :1",
    "SELECT $1",
    "SELECT @1",
    "SELECT #x",
    "SELECT $a::b, $c(d), :\u00e9",
    "SELECT x=:a FROM u",
    "INSERT INTO t (v) VALUES (:x)",
    "SELECT ?1a",
    "SELECT ?+?",
    "SELECT a$b FROM (SELECT 1 AS a$b)",
    'SELECT \':x\', "@y" FROM (SELECT 1 AS "@y")',
    "SELECT '?', [?], `?`, x'3F' FROM (SELECT 1 AS [?], 2 AS `?`) -- ?",
    "SELECT 1 /* ? :x */ + ? /* unterminated ? :x",
    "SELECT '$a' || ? -> '$.b' FROM (SELECT '{}' AS j)",
    "SELECT 1 AS a\ufeff$b",
    "SELECT 1 AS a\u00a0$b",
    "SELECT 0x1F + .5 + 1.e3 + 1e+5 + ?",
    "SELECT \x0b\t\x0b1 \x0b",
]

# SQLite refuses each of these; the lexer must not read them as something that runs.
REJECTED = [
    "COMMIT\ufeff",
    "ROLLBACK\ufeffTO a",
    "SELECT\ufeff1",
    "SELECT 1\ufeff",
    "COMMIT /*",
    "SELECT 1\x0b",
    "SELECT\x0b1",
    "SELECT\u00a01",
    "\u017fELECT 1",
    "(SELECT 1)",
    "SELECT #1",
    "SELECT $",
    "SELECT 1e+?",
    "SELECT $a(b c)",
    "SELECT $a(b",
    "SELECT $::",
    "SELECT :::",
    "SELECT 'unterminated",
    'SELECT "unterminated',
    "SELECT [unterminated",
    "SELECT x'zz'",
    "CREATE TRIGGER r AFTER INSERT ON t BEGIN BEGIN DELETE FROM u; END; END",
    "CREATE TRIGGER r AFTER INSERT ON t DELETE FROM u",
]


@pytest.mark.parametrize("sql", STATEMENTS)
def test_statement_agrees_with_sqlite(sql: str) -> None:
    facts = sqlite_facts(sql)
    assert facts is not None, "SQLite does not prepare this statement"

    assert len(statements(sql)) == 1
    found = variables(tokens(sql))
    assert any(variable[0] != "?" for variable in found) == facts.named
    assert bool(found) == bool(facts.parameters)

    (kind,) = classify(sql)
    transaction_control = {
        TX_ACTIONS[action, arg] for action, arg, _ in facts.actions if (action, arg) in TX_ACTIONS
    }
    if transaction_control:
        assert {kind} == transaction_control
        return
    # A PRAGMA counts as a write when it has an argument, unless listed as never writing.
    writes = any(
        action not in READ_ACTIONS
        and (
            action != sqlite3.SQLITE_PRAGMA
            or (value is not None and str(name).upper() not in _NEVER_WRITING_PRAGMAS)
        )
        for action, name, value in facts.actions
    )
    if tokens(sql)[0].upper() == "EXPLAIN":
        writes = False
    elif not facts.actions:
        writes = True  # VACUUM: nothing is reported to the authorizer
    assert kind is (Kind.WRITE if writes else Kind.READ)


@pytest.mark.parametrize("sql", REJECTED)
def test_statement_sqlite_refuses_is_not_taken_for_a_commit_or_rollback(sql: str) -> None:
    assert sqlite_facts(sql) is None
    assert set(classify(sql)).isdisjoint({Kind.COMMIT, Kind.ROLLBACK, Kind.BEGIN})


@pytest.mark.parametrize(
    "script",
    [
        ["BEGIN", "INSERT INTO t (v) VALUES (1)", "COMMIT"],
        ["BEGIN IMMEDIATE", "ROLLBACK"],
        ["BEGIN", "END TRANSACTION -- done"],
        ["BEGIN", "\ufeffCOMMIT \ufeff"],
        ["BEGIN", "END /* unterminated"],
        ["BEGIN", "SAVEPOINT a", "ROLLBACK TO a", "RELEASE a", "END"],
        ["BEGIN", "SAVEPOINT a", "ROLLBACK /* c */ TO a"],
        ["BEGIN", "SAVEPOINT a", "ROLLBACK \ufeffTO a"],
        ["BEGIN", "SAVEPOINT a", "ROLLBACK TRANSACTION /* c */ TO SAVEPOINT a"],
        ["BEGIN", "SAVEPOINT a", "ROLLBACK -- c\nTO a", "ROLLBACK -- TO a"],
        ["BEGIN", "SAVEPOINT a", "ROLLBACK /* unterminated TO a"],
        ["SAVEPOINT a", "INSERT INTO t (v) VALUES (1)", "ROLLBACK TO a"],
        ["SAVEPOINT a", "ROLLBACK"],
        ["SAVEPOINT a", "RELEASE a"],
        ["SAVEPOINT a", "SAVEPOINT b", "RELEASE b"],
        ["BEGIN; INSERT INTO t (v) VALUES (1); COMMIT"],
        ["BEGIN; INSERT INTO t (v) VALUES (1)", "SELECT ';'; ROLLBACK;"],
        ["BEGIN", "CREATE TRIGGER r AFTER INSERT ON t BEGIN UPDATE u SET x = end; END; COMMIT"],
        ["BEGIN", "CREATE TRIGGER r AFTER INSERT ON t BEGIN UPDATE u SET x = begin; END; COMMIT"],
        ["BEGIN; CREATE TRIGGER r AFTER INSERT ON t BEGIN SELECT CASE WHEN 1 THEN 2 END; END"],
    ],
)
def test_tracked_transaction_state_agrees_with_sqlite(script: list[str]) -> None:
    db = database()
    state = TxState.NONE
    for request in script:
        for statement in split_statements(request):
            db.execute(statement)
        state = after_success(state, classify(request))
        if state is not TxState.UNKNOWN:
            assert (state is not TxState.NONE) == db.in_transaction, request


# -- statement splitting -----------------------------------------------------------------


def what_ends_at(db: sqlite3.Connection, prefix: str) -> str:
    """What the text before a ``;`` is to SQLite's parser: a ``statement``, ``empty``,
    ``open`` (the ``;`` is inside a comment) or ``incomplete``."""
    try:
        db.execute("EXPLAIN " + prefix + ";SELECT 1")
    except sqlite3.ProgrammingError:
        return "statement"  # "You can only execute one statement at a time."
    except sqlite3.OperationalError as exc:
        if 'near "EXPLAIN"' in str(exc):
            try:
                db.execute(prefix + ";SELECT 1")
            except sqlite3.ProgrammingError:
                return "statement"
            except sqlite3.OperationalError:
                return "incomplete"
            return "open"
        try:
            rows = db.execute(prefix + ";SELECT 1").fetchall()
        except sqlite3.Error:
            return "incomplete"
        return "empty" if rows else "open"
    return "open"


def has_statement(db: sqlite3.Connection, text: str) -> bool:
    try:
        db.execute("EXPLAIN " + text)
    except sqlite3.OperationalError as exc:
        if "incomplete input" not in str(exc):
            return True
        db.execute(text)  # raises unless there is nothing but comments
        return False
    return True


def sqlite_split(script: str) -> list[str]:
    """The statements of ``script`` as SQLite's parser cuts them, running each."""
    db = database()
    pieces = []
    rest = script
    while True:
        cut = None
        what = ""
        for index, char in enumerate(rest):
            if char == ";" and (what := what_ends_at(db, rest[:index])) in ("statement", "empty"):
                cut = index
                break
        piece = rest if cut is None else rest[:cut]
        if cut is None:
            what = "statement" if has_statement(db, piece) else "empty"
        if what == "statement":
            db.execute(piece)
            pieces.append(piece.strip())
        if cut is None:
            return pieces
        rest = rest[cut + 1 :]


def is_statement(piece: str) -> bool:
    return bool(tokens(piece))


SCRIPTS = [
    "SELECT 1",
    "SELECT 1;",
    "SELECT 1; SELECT 2",
    "SELECT ';'; SELECT 2;",
    'SELECT 1 AS ";"; SELECT [;], `;` FROM (SELECT 1 AS [;], 2 AS `;`)',
    "SELECT 1 -- ; SELECT 2\n; SELECT 3",
    "SELECT 1 /* ; */; SELECT 2",
    "SELECT 1; /* unterminated ; SELECT 2",
    "SELECT 1 /* unterminated; SELECT 2",
    "SELECT 1; SELECT 2 -- ; SELECT 3",
    "BEGIN; INSERT INTO log VALUES (1); COMMIT;",
    "BEGIN TRANSACTION; SELECT 1; END TRANSACTION",
    "BEGIN IMMEDIATE; INSERT INTO log VALUES (1); ROLLBACK;",
    "SAVEPOINT a; RELEASE a",
    "SELECT CASE WHEN 1 THEN 2 END; SELECT 3",
    "SELECT end FROM u; SELECT begin FROM u",
    "INSERT INTO begin VALUES (1, 2); SELECT end FROM begin; DELETE FROM end",
    "BEGIN; INSERT INTO begin VALUES (1, 2); END; SELECT end FROM begin",
    "CREATE TABLE c1 (a INT); CREATE INDEX i1 ON c1(a); SELECT 1",
    "CREATE TABLE c2 (begin, end); INSERT INTO c2 VALUES (1, 2)",
    "CREATE VIEW w2 AS SELECT CASE WHEN v THEN 1 END AS e FROM t; SELECT * FROM w2",
    "CREATE TABLE trigger_log (a); SELECT 1",
    "INSERT INTO log VALUES ('CREATE TRIGGER a AFTER INSERT ON t BEGIN'); SELECT 1",
    "/* CREATE TRIGGER a AFTER INSERT ON t BEGIN */ SELECT 1; SELECT 2",
    "CREATE TRIGGER r AFTER INSERT ON t BEGIN UPDATE u SET x = 1; END; SELECT 1",
    "CREATE TRIGGER r AFTER INSERT ON t BEGIN SELECT 1;END;SELECT 3",
    "create trigger r after insert on t begin select 1; select 2; end; select 3",
    "CREATE TRIGGER r AFTER INSERT ON t BEGIN SELECT 1; END",
    "BEGIN; CREATE TRIGGER r AFTER INSERT ON t BEGIN UPDATE u SET end = 1; END; COMMIT",
    "BEGIN; CREATE TRIGGER r AFTER INSERT ON t BEGIN UPDATE u SET x = 1 WHERE end; END; COMMIT",
    "BEGIN; CREATE TRIGGER r AFTER INSERT ON t BEGIN UPDATE u SET x = 1 WHERE begin; END; COMMIT",
    "BEGIN; CREATE TRIGGER r AFTER INSERT ON begin BEGIN SELECT 1; END; COMMIT",
    "BEGIN; CREATE TRIGGER r AFTER INSERT ON t WHEN NEW.v = NEW.begin BEGIN SELECT 1; END; COMMIT",
    "BEGIN; CREATE TRIGGER begin AFTER INSERT ON t BEGIN SELECT 1; END; COMMIT",
    "BEGIN; CREATE TRIGGER begin INSERT ON t BEGIN SELECT 1; END; COMMIT",
    "CREATE TRIGGER a1 AFTER INSERT ON t BEGIN SELECT 1; END; "
    "CREATE TRIGGER a2 AFTER INSERT ON t BEGIN SELECT end FROM u; END; SELECT 2",
    "EXPLAIN CREATE TRIGGER r AFTER INSERT ON t BEGIN SELECT 1; SELECT 2; END; SELECT 3",
    "EXPLAIN QUERY PLAN SELECT 1; SELECT 2",
    "CREATE TEMP TRIGGER r AFTER INSERT ON t BEGIN SELECT 1; END; SELECT 2",
    "CREATE TRIGGER r INSTEAD OF INSERT ON w BEGIN INSERT INTO log VALUES (NEW.v); END; SELECT 2",
]


@pytest.mark.parametrize("script", SCRIPTS)
def test_split_agrees_with_sqlite(script: str) -> None:
    assert [piece for piece in split_statements(script) if is_statement(piece)] == sqlite_split(
        script
    )
    assert len(statements(script)) == len(sqlite_split(script))


TRIGGER_HEADS = [
    "CREATE TRIGGER {name}",
    "create trigger {name}",
    "CREATE TEMP TRIGGER {name}",
    "CREATE TEMPORARY TRIGGER {name}",
    "CREATE TRIGGER IF NOT EXISTS {name}",
    "CREATE/* c */TRIGGER {name}",
    "CREATE -- c\nTRIGGER {name}",
    "CREATE TEMP /* ; BEGIN */ TRIGGER {name}",
    "EXPLAIN CREATE TRIGGER {name}",
    "\ufeffCREATE\tTRIGGER\n{name}",
]
TRIGGER_NAMES = ["r", '"my trigger"', "begin", '"begin"', "[end]", "`case`", "r_end", "begin_r"]
TRIGGER_EVENTS = [
    "AFTER INSERT ON t",
    "BEFORE DELETE ON t",
    "AFTER UPDATE ON t",
    "AFTER UPDATE OF v, begin ON t",
    "INSERT ON t",
    "DELETE ON t",
    "UPDATE OF begin ON t",
    "AFTER UPDATE OF begin, end ON t",
    "AFTER INSERT ON begin",
    "AFTER DELETE ON end",
    "INSTEAD OF INSERT ON w",
    'AFTER INSERT ON "t"',
    "AFTER INSERT ON [begin]",
    'BEFORE UPDATE OF "end" ON t',
]
TRIGGER_WHENS = [
    "",
    "",
    "FOR EACH ROW",
    "WHEN NEW.v > 0",
    "FOR EACH ROW WHEN (NEW.v > 0)",
    "WHEN NEW.v = 'BEGIN; END;'",
    "WHEN NEW.begin > 0",
    "WHEN NEW.begin",
    "WHEN NEW.v = NEW.begin",
    "WHEN NEW.end IS NOT NULL",
    "WHEN (NEW.v IN (SELECT a FROM begin))",
    "WHEN CASE WHEN NEW.v THEN 1 ELSE 0 END",
    "WHEN NEW.v /* BEGIN */ > 0 -- BEGIN\n",
    'WHEN NEW."begin" = 1',
    "WHEN NEW.v IN begin",
    "WHEN NEW.v NOT IN end",
    "WHEN (SELECT end FROM begin) > NEW.v",
]
TRIGGER_BODY = [
    "INSERT INTO log VALUES ('x')",
    "UPDATE u SET x = 1 WHERE y = 2",
    "DELETE FROM u WHERE x = 1",
    "SELECT 1",
    "REPLACE INTO log VALUES ('r')",
    "INSERT INTO log VALUES ('a; END; b')",
    "INSERT INTO log VALUES ('it''s; END')",
    'UPDATE u SET "end" = 1',
    "UPDATE u SET end = 1",
    "UPDATE u SET begin = end",
    "UPDATE u SET end = begin + 1 WHERE begin < end",
    "UPDATE u SET x = 1 WHERE\nend",
    "UPDATE u SET x = 1 WHERE\nbegin",
    "SELECT end FROM u",
    "SELECT begin, end FROM u ORDER BY end",
    "SELECT * FROM begin",
    "SELECT * FROM end",
    "DELETE FROM end",
    "INSERT INTO begin (a, end) VALUES (1, 2)",
    "INSERT INTO u (begin, end) SELECT begin, end FROM u",
    "UPDATE u SET x = CASE WHEN y > 0 THEN 1 ELSE 2 END",
    "UPDATE u SET x = CASE WHEN y > 0 THEN (CASE WHEN x THEN 'a' ELSE 'b' END) ELSE 'c' END",
    "UPDATE u SET x = CASE end WHEN 1 THEN begin ELSE end END",
    "UPDATE u SET end = CASE WHEN begin THEN end END",
    "SELECT CASE WHEN 1 THEN 2 END, CASE 1 WHEN 1 THEN 2 END",
    'UPDATE u SET "case" = 1 WHERE "case" = 2',
    'SELECT "case", [end], `begin` FROM u',
    "SELECT RAISE(ABORT, 'no; END; COMMIT')",
    "SELECT RAISE(ROLLBACK, 'x')",
    "INSERT INTO log SELECT 1 -- ; END\n",
    "INSERT INTO log /* ; END; */ VALUES (1)",
    "INSERT OR ROLLBACK INTO log VALUES (1)",
    "UPDATE u SET x = (SELECT max(end) FROM u)",
    "INSERT INTO log VALUES (CASE WHEN (SELECT count(*) FROM end) THEN 'e' ELSE 'n' END)",
    "WITH c AS (SELECT 1 AS end) SELECT end FROM c",
    "SELECT u.end, u.begin FROM u",
    "UPDATE u SET x = 1 WHERE y IN (SELECT end\nFROM u)",
    "VALUES (1)",
]
TRIGGER_ENDS = ["END", "end", "END -- done\n", "/* x */ END", "End"]
AROUND = [
    ("", ""),
    ("", "SELECT 1"),
    ("", "INSERT INTO log VALUES ('after')"),
    ("", "SELECT end FROM u"),
    ("", "SELECT CASE WHEN 1 THEN 2 END"),
    ("", "CREATE TABLE z (a)"),
    ("", "-- trailing comment"),
    ("BEGIN", "COMMIT"),
    ("BEGIN", "END"),
    ("BEGIN", "ROLLBACK"),
    ("SAVEPOINT s", "RELEASE s"),
    ("INSERT INTO log VALUES (';')", ""),
]


def random_trigger_script(rng: random.Random) -> str:
    event = rng.choice(TRIGGER_EVENTS)
    when = rng.choice(TRIGGER_WHENS)
    if "DELETE" in event:
        when = when.replace("NEW.", "OLD.")
    separator = rng.choice(["; ", ";\n  ", ";", " ;\n", "; -- c\n", "; /* ; */ "])
    body = separator.join(rng.choice(TRIGGER_BODY) for _ in range(rng.randint(1, 4)))
    trigger = (
        f"{rng.choice(TRIGGER_HEADS).format(name=rng.choice(TRIGGER_NAMES))} {event} {when} "
        f"BEGIN{rng.choice([' ', '\n', '/**/', ' -- b\n'])}{body}{separator}"
        f"{rng.choice(TRIGGER_ENDS)}"
    )
    before, after = rng.choice(AROUND)
    joiner = rng.choice(["; ", ";\n", ";"])
    script = joiner.join(part for part in (before, trigger, after) if part)
    return script + rng.choice(["", ";", ";\n", "\n; -- end"])


def test_split_of_generated_trigger_scripts_agrees_with_sqlite() -> None:
    rng = random.Random(20261212)
    for _ in range(400):
        script = random_trigger_script(rng)
        ours = [piece for piece in split_statements(script) if is_statement(piece)]
        assert ours == sqlite_split(script), script

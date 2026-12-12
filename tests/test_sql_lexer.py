"""The SQL lexer: token boundaries, keywords, variables, the verb after a CTE prefix."""

from __future__ import annotations

import time

import pytest

from dqliteclient.sql import (
    keyword,
    leading_keyword,
    main_verb,
    split_statements,
    statements,
    tokens,
    variables,
)


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("", []),
        (" \t\r\n\f", []),
        ("SELECT 1", ["SELECT", "1"]),
        ("select*from t", ["select", "*", "from", "t"]),
        ("a.b", ["a", ".", "b"]),
        ("a$b _c d1", ["a$b", "_c", "d1"]),
        # numbers
        (".5 1. 1.5e+3 0x1F 1_000", [".5", "1.", "1.5e+3", "0x1F", "1_000"]),
        ("1e+?", ["1e", "+", "?"]),
        ("5.?", ["5.", "?"]),
        ("1abc 1$a", ["1abc", "1$a"]),
        # literals and quoted names keep their delimiters
        ("'it''s' x'ab' X'' 'a;b'", ["'it''s'", "x'ab'", "X''", "'a;b'"]),
        ("x 'ab'", ["x", "'ab'"]),
        ('"a""b" `a``b` [a b]', ['"a""b"', "`a``b`", "[a b]"]),
        ("[a]b]", ["[a]", "b", "]"]),
        ("'--' \"/*\" [--]", ["'--'", '"/*"', "[--]"]),
        # variables
        ("? ?1 ?12a", ["?", "?1", "?12", "a"]),
        (":a @b $c #d :1 $1 @_", [":a", "@b", "$c", "#d", ":1", "$1", "@_"]),
        ("x=:a", ["x", "=", ":a"]),
        (":a:b", [":a", ":b"]),
        ("$a::b $::c $a(b) $a::b(c d)", ["$a::b", "$::c", "$a(b)", "$a::b(c", "d", ")"]),
        ("$ @ : # :: ::: $:: :$", ["$", "@", ":", "#", ":", ":", ":::", "$::", ":$"]),
        # punctuation
        ("a->>b->c||d", ["a", "->>", "b", "->", "c", "||", "d"]),
        (
            "a<>b<=c>=d==e!=f<<g>>h",
            list("a")
            + ["<>", "b", "<=", "c", ">=", "d", "==", "e"]
            + ["!=", "f", "<<", "g", ">>", "h"],
        ),
        ("(a,b);", ["(", "a", ",", "b", ")", ";"]),
        ("a-b - -1", ["a", "-", "b", "-", "-", "1"]),
        ("! ^ \\", ["!", "^", "\\"]),
        # comments
        ("a-- c\nb", ["a", "b"]),
        ("a -- c", ["a"]),
        ("a/* c */b", ["a", "b"]),
        ("a/**/b/***/c", ["a", "b", "c"]),
        ("a /* unterminated ? ; b", ["a"]),
        ("a /*/ b", ["a"]),
        ("a /*", ["a", "/", "*"]),
        ("/* c */ -- d\n /* e */ a", ["a"]),
        ("-- only\n", []),
        # unterminated quotes run to the end
        ("a 'b; c", ["a", "'b; c"]),
        ('a "b; c', ["a", '"b; c']),
        ("a [b; c", ["a", "[b; c"]),
        ("a `b; c", ["a", "`b; c"]),
    ],
)
def test_tokens(sql: str, expected: list[str]) -> None:
    assert tokens(sql) == expected


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        # a byte order mark is white space where a token would start, else part of the word
        ("\ufeffa \ufeff\ufeffb\n\ufeff", ["a", "b"]),
        ("/* c */\ufeffa", ["a"]),
        ("a\ufeffb", ["a\ufeffb"]),
        ("a\ufeff b", ["a\ufeff", "b"]),
        ("1\ufeff", ["1\ufeff"]),
        ("?\ufeff1", ["?", "1"]),
        # any other non-ASCII character is an identifier character, as is a no-break space
        ("\u00e9t\u00e9 a\u20acb \u4e2d\u6587", ["\u00e9t\u00e9", "a\u20acb", "\u4e2d\u6587"]),
        ("a\u00a0b", ["a\u00a0b"]),
        (":\u00e9", [":\u00e9"]),
        # a vertical tab is white space to SQLite only after other white space
        ("a\x0bb", ["a", "\x0b", "b"]),
        ("a \x0b\x0bb\n\x0b", ["a", "b"]),
    ],
)
def test_tokens_outside_ascii(sql: str, expected: list[str]) -> None:
    assert tokens(sql) == expected


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("select", "SELECT"),
        ("Begin", "BEGIN"),
        ("a_1", "A_1"),
        ('"select"', ""),
        ("'select'", ""),
        ("[select]", ""),
        ("`select`", ""),
        ("x'ab'", ""),
        ("a$b", ""),
        ("1", ""),
        ("(", ""),
        ("?", ""),
        (":select", ""),
        # str.upper() alone would make these SELECT and BEGIN
        ("\u017felect", ""),
        ("beg\u0131n", ""),
        ("COMMIT\ufeff", ""),
    ],
)
def test_keyword(token: str, expected: str) -> None:
    assert keyword(token) == expected


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT 1", "SELECT"),
        ("  -- c\n /* d */ \ufeffinsert into t values (1)", "INSERT"),
        ("WITH c AS (SELECT 1) SELECT 1", "WITH"),
        ("", ""),
        ("-- only a comment", ""),
        ('"select" 1', ""),
        ("(SELECT 1)", ""),
        ("?", ""),
        ("select" + ", ?" * 5000, "SELECT"),
    ],
)
def test_leading_keyword(sql: str, expected: str) -> None:
    assert leading_keyword(sql) == expected


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT ?, ?1, :a, @b, $c, #d", ["?", "?1", ":a", "@b", "$c", "#d"]),
        ("SELECT '?', \"?\", [?], `?`, x'3F' -- ?\n /* ? */", []),
        ("SELECT a$b, 1$a, $, @, :, #, $::, :::", []),
        ("SELECT :$, $::a, $a(b", [":$", "$::a", "$a(b"]),
        ("SELECT :a, :a", [":a", ":a"]),
    ],
)
def test_variables(sql: str, expected: list[str]) -> None:
    assert variables(tokens(sql)) == expected


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("", ""),
        ("SELECT 1", "SELECT"),
        ("insert into t values (1)", "INSERT"),
        ('"t"', ""),
        ("WITH c AS (SELECT 1) SELECT * FROM c", "SELECT"),
        ("with c as (select 1) insert into t select * from c", "INSERT"),
        ("WITH c(x)AS(SELECT 1)UPDATE t SET v = 1", "UPDATE"),
        ("WITH c AS (SELECT 1), d(a, b) AS (VALUES (1, 2)) DELETE FROM t", "DELETE"),
        ("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) VALUES (1)", "VALUES"),
        ("WITH c AS MATERIALIZED (SELECT 1) REPLACE INTO t SELECT * FROM c", "REPLACE"),
        ("WITH c AS NOT MATERIALIZED (SELECT 1) SELECT * FROM c", "SELECT"),
        (
            "WITH c AS (WITH e AS (SELECT 1) SELECT * FROM e) INSERT INTO t SELECT * FROM c",
            "INSERT",
        ),
        ("WITH c AS (SELECT ') INSERT (' AS x) SELECT * FROM c", "SELECT"),
        ("WITH replace AS (SELECT 1) SELECT * FROM replace", "SELECT"),
        ('WITH insert_ AS (SELECT 1), "delete" AS (SELECT 2) SELECT 1', "SELECT"),
        ('WITH "a b" AS (SELECT 1), [c)d] AS (SELECT 2), `e(f` AS (SELECT 3) SELECT 1', "SELECT"),
        ("WITH c AS (SELECT (1), ((2))) /* INSERT */ SELECT 1", "SELECT"),
        # the verb cannot be found
        ("WITH", "WITH"),
        ("WITH c AS (SELECT 1)", "WITH"),
        ("WITH c AS (SELECT 1", "WITH"),
        ("WITH c AS (SELECT 1)) INSERT INTO t VALUES (1)", "WITH"),
        ("WITH c AS SELECT 1 INSERT INTO t VALUES (1)", "WITH"),
        ("WITH c AS (SELECT 1) FROBNICATE", "WITH"),
        ('WITH c AS (SELECT 1) "insert" INTO t VALUES (1)', "WITH"),
    ],
)
def test_main_verb(sql: str, expected: str) -> None:
    assert main_verb(tokens(sql)) == expected


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("", []),
        (";", []),
        (" ; -- c\n ; /* d */", []),
        ("SELECT 1", [["SELECT", "1"]]),
        ("SELECT 1;", [["SELECT", "1"]]),
        ("SELECT 1; -- done", [["SELECT", "1"]]),
        ("SELECT ';'", [["SELECT", "';'"]]),
        ("BEGIN;;COMMIT", [["BEGIN"], ["COMMIT"]]),
        (
            "CREATE TRIGGER r AFTER INSERT ON t BEGIN DELETE FROM u; END; COMMIT",
            [
                ["CREATE", "TRIGGER", "r", "AFTER", "INSERT", "ON", "t", "BEGIN"]
                + ["DELETE", "FROM", "u", ";", "END"],
                ["COMMIT"],
            ],
        ),
    ],
)
def test_statements(sql: str, expected: list[list[str]]) -> None:
    assert statements(sql) == expected


def test_work_grows_linearly_with_the_text() -> None:
    size = 100_000
    hostile = [
        ":" * size,
        "$" + "::" * size,
        "$a(" * size,
        "'" + "a''" * size,
        '"' * size + "x",
        "/*" + "*" * size,
        "/*/" * size,
        "-" * size,
        "[" * size,
        "x'" * size,
        "1e+" * size,
        " \x0b" * size,
        "\ufeff" * size + "a" + "\ufeff" * size,
        "WITH " + "(" * size + ")" * size,
        "CREATE TRIGGER t " + "BEGIN " * size + "; SELECT 1",
        "CREATE TRIGGER t ON u BEGIN SELECT 1; " + "x; " * size,
    ]
    started = time.monotonic()
    for sql in hostile:
        found = tokens(sql)
        variables(found)
        main_verb(found)
        statements(sql)
        split_statements(sql)
    assert time.monotonic() - started < 30, "quadratic work would take minutes"

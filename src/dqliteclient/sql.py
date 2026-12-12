"""The one SQL lexer shared by the client's transaction tracker and the dbapi.

Lexical only (no grammar). Token boundaries follow SQLite's ``tokenize.c``; a token is
its exact source text, so a quoted name or a string never compares equal to a keyword.
"""

import re
from collections.abc import Iterable, Iterator, Sequence
from itertools import islice
from typing import Final

__all__ = [
    "keyword",
    "leading_keyword",
    "main_verb",
    "split_statements",
    "statements",
    "tokens",
    "variables",
]

_ID: Final = r"[0-9A-Za-z_$\u0080-\U0010ffff]"
# A byte order mark is white space only where a token would start (inside a word it is part
# of the word), and a vertical tab only directly after other white space.
_SPACE: Final = r"[ \t\n\f\r\ufeff]*+"
_TRIVIA: Final = rf"""
    {_SPACE} (?: (?: (?<=[ \t\n\f\r])\x0b+ | --[^\n]* | /\*(?!\Z).*?(?:\*/|\Z) ) {_SPACE} )*+
"""
# The most frequent tokens come first: this runs on every statement.
_TOKEN: Final = rf"""
    (
        [(),;*+%&~/]                                        # punctuation, one character
      | \?[0-9]*                                            # variable: ? and ?NNN
      | [xX]'[^']*'?                                        # blob literal
      | [A-Za-z_\u0080-\U0010ffff] {_ID}*                   # identifier or keyword
      | (?: 0[xX][0-9A-Fa-f][0-9A-Fa-f_]*                   # number, with any trailing junk
          | (?: [0-9][0-9_]*\.? | \.(?=[0-9]) ) [0-9_]* (?: [eE][+-]?[0-9][0-9_]* )?
        ) {_ID}*
      | [:@$\#] (?: ::)*+ {_ID} (?: {_ID} | :: )*+          # variable: :name @name $name #name
        (?: \( [^ \t\n\x0b\f\r)]*+ \)? )?
      | [:@$\#] (?: ::)*+                                   # ... without a name: not a variable
      | '[^']*(?:''[^']*)*'                                 # string literal
      | "[^"]*(?:""[^"]*)*" | `[^`]*(?:``[^`]*)*` | \[[^\]]*\]  # quoted identifier
      | ->>? | \|\| | <[=<>] | >[=>] | [=!]= | [-=<>|.]     # other punctuation
      | ['"`\[].* | .                                       # unterminated quote, stray character
    )
"""
_FLAGS: Final = re.VERBOSE | re.DOTALL
_LEADING_TRIVIA_RE: Final = re.compile(_TRIVIA, _FLAGS)
_FIRST_TOKEN_RE: Final = re.compile(_TRIVIA + _TOKEN, _FLAGS)
_TOKEN_RE: Final = re.compile(_TOKEN + _TRIVIA, _FLAGS)

_MAIN_VERBS: Final = frozenset({"SELECT", "VALUES", "INSERT", "UPDATE", "DELETE", "REPLACE"})
_TRIGGER_BODY_STARTS: Final = _MAIN_VERBS | {"WITH"}


def _first_token_offset(sql: str) -> int:
    leading = _LEADING_TRIVIA_RE.match(sql)
    return leading.end() if leading else 0


def tokens(sql: str) -> list[str]:
    """The tokens of ``sql`` as SQLite would cut them, without whitespace and comments."""
    return _TOKEN_RE.findall(sql, _first_token_offset(sql))


def keyword(token: str) -> str:
    """``token`` upper-cased if it is an unquoted ASCII word, else ``""``."""
    return token.upper() if token.isascii() and token.isidentifier() else ""


def leading_keyword(sql: str) -> str:
    """:func:`keyword` of the first token, without tokenizing the rest."""
    first = _FIRST_TOKEN_RE.match(sql)
    return keyword(first[1]) if first else ""


def variables(statement: Iterable[str]) -> list[str]:
    """The bind-variable tokens: ``?``, ``?NNN``, ``:name``, ``@name``, ``$name``, ``#name``."""
    return [t for t in statement if t[0] == "?" or (t[0] in ":@$#" and t[1:].strip(":"))]


def main_verb(statement: Sequence[str]) -> str:
    """The keyword that says what a statement does: its first word, or the verb that follows
    the CTEs of a ``WITH``. ``"WITH"`` if that verb cannot be found, ``""`` if there is no
    leading word."""
    verb = keyword(statement[0]) if statement else ""
    if verb != "WITH":
        return verb
    # Column lists and CTE bodies are parenthesised, so what follows a top-level ")" is a
    # ",", the AS of a column list, or the main statement.
    depth = 0
    previous = ""
    for token in islice(statement, 1, None):
        if depth == 0 and previous == ")" and token != "," and keyword(token) != "AS":
            verb = keyword(token)
            return verb if verb in _MAIN_VERBS else "WITH"
        depth += (token == "(") - (token == ")")
        previous = token
    return "WITH"


def statements(sql: str) -> list[list[str]]:
    """The tokens of each non-empty statement in ``sql``, without the separating ``;``."""
    found = tokens(sql)
    if ";" not in found:
        return [found] if found else []
    out = []
    start = 0
    for end in (*_statement_ends(found), len(found)):
        if end > start:
            out.append(found[start:end])
        start = end + 1
    return out


def split_statements(sql: str) -> list[str]:
    """Split on the ``;`` that end a statement, returning stripped non-empty pieces.

    A ``CREATE TRIGGER ... BEGIN ... END`` is one statement.
    """
    matches = list(_TOKEN_RE.finditer(sql, _first_token_offset(sql)))
    pieces = []
    start = 0
    for index in _statement_ends([match[1] for match in matches]):
        end = matches[index].start()
        pieces.append(sql[start:end].strip())
        start = end + 1
    pieces.append(sql[start:].strip())
    return [piece for piece in pieces if piece]


def _statement_ends(found: Sequence[str]) -> Iterator[int]:
    """Indices in ``found`` of each ``;`` that ends a statement."""
    statement_start = 0
    piece_start = 0
    open_blocks = 0  # BEGIN ... END blocks of a trigger body still open
    for index, token in enumerate(found):
        if token != ";":
            continue
        if open_blocks:
            # Only the END that starts a body statement closes a block: a column named
            # "end" and the END of a CASE are never in that position.
            first = keyword(found[piece_start]) if piece_start < index else ""
            open_blocks += (first == "BEGIN") - (first == "END")
        else:
            open_blocks = _trigger_blocks_opened(found[statement_start:index])
        piece_start = index + 1
        if not open_blocks:
            yield index
            statement_start = piece_start


def _trigger_blocks_opened(piece: Sequence[str]) -> int:
    """How many ``BEGIN`` blocks the text up to a statement's first ``;`` leaves open:
    0 unless it is ``[EXPLAIN] CREATE [TEMP] TRIGGER ... BEGIN <statement>``."""
    leading = map(keyword, piece)
    word = next(leading, "")
    while word in ("EXPLAIN", "QUERY", "PLAN"):
        word = next(leading, "")
    if word != "CREATE":
        return 0
    word = next(leading, "")
    if word in ("TEMP", "TEMPORARY"):
        word = next(leading, "")
    if word != "TRIGGER":
        return 0
    words = [keyword(token) or token for token in piece]
    depth = 0
    index = 0
    while index < len(words):
        word = words[index]
        depth += (word == "(") - (word == ")")
        body = index + 1
        if word == "BEGIN" and not depth:
            while words[body : body + 1] == ["BEGIN"]:
                body += 1
            if body < len(words) and words[body] in _TRIGGER_BODY_STARTS:
                blocks = body - index
                # SQLite has no block inside a block, so of two BEGINs the first is normally
                # a name (the table, or the last operand of WHEN). Scripts that do nest
                # blocks are still kept in one piece when the first BEGIN cannot be a name.
                is_name = words[index - 1] not in (")", "ROW") and words[index - 2] != "ON"
                return blocks - 1 if blocks > 1 and is_name else blocks
        index = body
    return 0

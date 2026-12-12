# Architecture

This page records the design decisions behind `dqlite-client`. User-facing
behaviour is documented in the README and the other pages under `docs/`.

## Layering

```
ConnectionPool      idle queue + size cap, ROLLBACK on return
    │
ClusterClient       leader discovery, admin RPCs, connect-with-retry
    │
DqliteConnection    one wire session: execute / query, transaction tracking
    │
DqliteProtocol      request/response framing, deadlines, continuation caps
    │
dqlitewire          codec
```

| Module | Responsibility |
| --- | --- |
| `protocol.py` | `DqliteProtocol`: handshake, one RPC at a time, read deadlines, row and frame caps |
| `connection.py` | `DqliteConnection`: lifecycle, the `execute` / `fetch` family, `transaction()` |
| `_tx.py` | transaction state and statement classification, as pure functions |
| `cluster.py` | `ClusterClient`: `find_leader`, `connect`, admin RPCs, redirect policies |
| `pool.py` | `ConnectionPool` |
| `node_store.py` | `NodeInfo`, `NodeStore`, `MemoryNodeStore`, `YamlNodeStore` |
| `sql.py` | lexical SQL helpers shared with the dbapi layer |
| `_validate.py` | `parse_address`, `validate_timeout`, defaults |
| `_dial.py` | TCP dialing with keepalive; the `DialFunc` hook |
| `retry.py` | `retry_with_backoff` |

## Connection lifecycle

- Constructing a `DqliteConnection` validates its arguments and does no I/O.
  `connect()` dials, handshakes and opens the database under `attempt_timeout`
  (with `dial_timeout` nested for the TCP phase).
- **A connection that loses its session is dead.** A transport error, a wire
  decode failure, a leader-change result code, or a cancellation or interrupt
  delivered while a round-trip is in flight all invalidate the connection: the
  transport is closed, `is_connected` becomes `False`, and every further
  operation raises `DqliteConnectionError("Not connected")`. There is no
  reconnect on the same object; open a new one (the pool and the dbapi layer
  do this for you). Server-side SQL errors leave the connection usable.
- The transport is checked before each request. If the peer already closed
  it, nothing is sent and the request fails with a `DqliteConnectionError`
  whose message starts with `Not connected`, so this common disconnect is
  never mistaken for a lost reply (see "Writes in doubt").
- `close()` is idempotent. It closes the transport and waits for it, bounded
  by `close_timeout`. `terminate()` is the synchronous variant for paths that
  cannot await; it never raises.
- One operation at a time: a second coroutine calling while another is
  mid-round-trip gets `InterfaceError`. Use one connection per task, or a
  pool.
- A connection binds to the event loop it first runs on and rejects use from
  another loop or after `os.fork()` with `InterfaceError`.
- A connection garbage-collected while still open emits a `ResourceWarning`.

## Transaction tracking

The wire protocol does not say whether a transaction is open, so the
connection infers it from the statements it sends, through `execute` and the
query methods alike, and from the replies. It keeps one of four states:

| State | Meaning |
| --- | --- |
| `NONE` | no transaction, known |
| `OPEN_BEGIN` | opened by `BEGIN`, known |
| `OPEN_SAVEPOINT` | opened by `SAVEPOINT` outside a `BEGIN`, known |
| `UNKNOWN` | cannot tell |

The state returns to `NONE` only on positive evidence. Anything the tracker
does not recognise leaves the state alone or makes it `UNKNOWN`.

| Event | `NONE` | `OPEN_BEGIN` | `OPEN_SAVEPOINT` | `UNKNOWN` |
| --- | --- | --- | --- | --- |
| `BEGIN` succeeds | `OPEN_BEGIN` | `OPEN_BEGIN` | `OPEN_BEGIN` | `OPEN_BEGIN` |
| `SAVEPOINT` succeeds | `OPEN_SAVEPOINT` | unchanged | unchanged | unchanged |
| `RELEASE` succeeds | unchanged | unchanged | `UNKNOWN` | unchanged |
| `COMMIT` / `END` / `ROLLBACK`, each alone or followed only by `TRANSACTION`, succeeds | `NONE` | `NONE` | `NONE` | `NONE` |
| `ROLLBACK [TRANSACTION] TO ...` succeeds | unchanged | unchanged | unchanged | unchanged |
| any other statement starting with `COMMIT`, `END` or `ROLLBACK` succeeds | unchanged | `UNKNOWN` | `UNKNOWN` | unchanged |
| any other statement succeeds | unchanged | unchanged | unchanged | unchanged |
| a single statement fails | unchanged | unchanged | unchanged | unchanged |
| a multi-statement `execute` containing any of the keywords above fails | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` | `UNKNOWN` |
| a statement fails with a result code after which SQLite may have rolled back (primary code 4, 7, 9, 10, 11 or 13) | unchanged | `UNKNOWN` | `UNKNOWN` | unchanged |
| the server replies "no transaction is active", whatever the request | `NONE` | `NONE` | `NONE` | `NONE` |
| the session is lost or closed | `NONE` | `NONE` | `NONE` | `NONE` |

Comments and byte order marks are ignored wherever they appear, so
`ROLLBACK /* note */ TO a` is a rollback to a savepoint. A successful
multi-statement request applies the rows above to each statement in order.
A failed one may have run some of its statements: the server stops at the
first failing statement of an `execute` and keeps the ones before it, without
saying which ran. A multi-statement query is different: the server rejects it
before running anything, so it follows the single-statement row.

Each reader takes the state in its own safe direction:

- `in_transaction` is `True` for every state but `NONE`: a transaction may be
  open. The pool sends `ROLLBACK` on return when it is `True`; if nothing was
  open the server answers "no transaction is active", which the pool treats as
  clean and which settles the state.
- A write counts as inside a transaction, and so as unable to commit on its
  own, only in `OPEN_BEGIN` (see "Writes in doubt").
- `transaction()` refuses to start ("Nested transactions are not supported")
  in the two `OPEN_` states. In `UNKNOWN` it sends `BEGIN` and lets the server
  answer.

Known limits. The split into statements is lexical, and `BEGIN` and `END` are
also legal identifiers, so a trigger body that uses them as column names can
be split in the wrong place. `INSERT OR ROLLBACK`, an `ON CONFLICT ROLLBACK`
clause and `RAISE(ROLLBACK, ...)` end the transaction with a constraint error
that the tracker treats like any failed statement: `in_transaction` stays
`True` until the next `COMMIT` or `ROLLBACK`.

## Writes in doubt

A write can be applied even though the caller gets an error: the leader
reports leadership lost (result code 10506, or 8458 from older servers), or
the session breaks after the request may have left (read timeout, reset,
server close, a write or decode failure). When the request can commit on its
own, every SQL method (`execute`, `query_raw`, `query_raw_typed` and the
`fetch` family, so `RETURNING` too) raises `AmbiguousCommitError` instead,
chained `from` the original error. `DqliteConnection` decides this for every
layer above it; the pool, `transaction()` and the dbapi only pass it on.

A request can commit when, starting from the state above and walking its
statements, it reaches `COMMIT`, `END` or `RELEASE`, or a write while not in
`OPEN_BEGIN`. A write is anything but `SELECT`, `VALUES`, `EXPLAIN`, a
`PRAGMA` without a value (no `=` and no `(`), a `WITH` that names no
`INSERT`, `UPDATE`, `DELETE` or `REPLACE`, or text that is empty once
comments are removed. A statement the classifier does not recognise counts
as a write.

| Request | Failure | Raised |
| --- | --- | --- |
| can commit | leadership lost | `AmbiguousCommitError` with the server's `code` |
| can commit | session lost after the request may have been sent | `AmbiguousConnectionError`: an `AmbiguousCommitError` and a `DqliteConnectionError`, with `code` `None` |
| cannot commit (a read, or a write in `OPEN_BEGIN`) | either | the original error |
| any | not-leader code, unencodable parameter, cancellation, transport already closed before sending | the original error |

A write in `OPEN_BEGIN` stays a plain failure because the server's
transaction ends with the session, and a not-leader rejection because the
server refuses before running anything.

`AmbiguousConnectionError` is a `DqliteConnectionError`, so handlers for a
lost connection still see it. It is not a `ProtocolError`: an
`except ProtocolError` handler no longer sees a decode failure on a request
that can commit; the `ProtocolError` is the `__cause__`, and its text stays in
the message. `retry_with_backoff` never retries either form, whatever
exception tuples it is given, unless called with `retry_ambiguous=True`.

The rule over-reports in these cases, where nothing can have been applied:

- a `PRAGMA` that takes an argument but only reads (`PRAGMA table_info(t)`)
  or only changes the session (`PRAGMA foreign_keys = ON`); there is no list
  of read-only pragmas;
- a read-only `WITH` that mentions one of the four words outside a string,
  such as a call to `replace()`;
- a `RELEASE` of an inner savepoint, and any write in `OPEN_SAVEPOINT` or
  `UNKNOWN` while the server does have a transaction open;
- a failure while sending, when no complete request reached the server.

Known limits, where an applied write can still surface as a plain error:

- Result code 10 with the text "leader exec failed" is the server's catch-all
  for Raft failures. Some can happen after the entry was sent to the
  followers, others before anything ran, and the code does not say which. It
  stays a plain `OperationalError`.
- A caller-side timeout or cancellation around a write surfaces as
  `TimeoutError` or `CancelledError`.
- A write the tracker wrongly places in `OPEN_BEGIN` (the limits under
  "Transaction tracking").

## Leader discovery

Discovery and redirect verification mirror go-dqlite's connector. One difference:
`ClusterClient.connect` retries a bounded number of attempts (3 by default, jittered
backoff capped at 1 s) instead of retrying until the caller's deadline as go-dqlite does;
pass `max_attempts` / `max_elapsed_seconds` to widen it.

`find_leader` is single-flight per `(trust_server_heartbeat, policy)`: concurrent
callers await the same sweep. A sweep probes the cached leader first, then
every node from the store, shuffled and ordered voters first, with at most
`concurrent_leader_conns` probes in flight. The first probe that yields a
leader wins and the rest are cancelled. A redirect to another node is verified
by asking that node before it is trusted, and every address a peer hands back
is checked against the redirect policy; a rejection raises
`ClusterPolicyError` and is never retried. Probes use a version-only handshake
so they do not consume a server client slot.

`connect()` runs discovery plus `DqliteConnection.connect()` under
`retry_with_backoff`, retrying transport and cluster failures only.

## Pool

`acquire()` hands out an idle connection, opens a new one if the pool is
below `max_size`, or waits, all under one `timeout`. `min_size` is a warm-up
count opened by `initialize()`, not a floor the pool maintains. On return the
connection is rolled back if `in_transaction` says a transaction may be open,
and dropped if its transport died. `close()` closes idle connections; connections
still checked out close when they are returned.

## Errors

| Situation | Exception |
| --- | --- |
| dial, handshake, read or write failure; server closed; deadline exceeded | `DqliteConnectionError` (with `code` when a leader-change result code caused it) |
| server `FAILURE` reply to an RPC | `OperationalError(message, code)`; `AmbiguousCommitError` when leadership is lost on a request that can commit (see "Writes in doubt") |
| session lost on a request that can commit | `AmbiguousConnectionError`, both a `DqliteConnectionError` and an `AmbiguousCommitError` |
| malformed or unexpected frame | `ProtocolError` (a `DqliteError` and a `dqlitewire.ProtocolError`) |
| no leader found | `ClusterError`, whose message lists each node's failure |
| redirect rejected by policy | `ClusterPolicyError` |
| bind value not encodable | `DataError`; the connection stays usable |
| misuse: closed, wrong loop, after fork, concurrent use | `InterfaceError` |

Wordings the dbapi and SQLAlchemy layers match on and that must stay stable:
`Failed to connect to`, `timed out`, `Not connected`, `Connection closed by
server`, `Could not find leader`, the `wire decode failed` prefix from
`dqlitewire`, and `used after fork`.

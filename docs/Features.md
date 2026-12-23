# Features

How `graphbuff-server` behaves over HTTP/JSON: transactions, timeouts, values, errors,
security, where it keeps data and logs, and how it stops. Settings are named as
`section.setting` in `settings.toml` (see [Configuration](Configuration.md)).

- [Transactions](#transactions)
- [Timeouts](#timeouts)
- [Memory](#memory)
- [Values](#values)
- [Errors](#errors)
- [Security](#security)
- [Metrics](#metrics)
- [Implementation](#implementation)
- [Data directory and logs](#data-directory-and-logs)
- [Stopping](#stopping)

## Transactions

Each query request runs as its own transaction. Database commands (`CREATE DATABASE`,
`SHOW DATABASES`, `USE x MATCH ...`) work through either query endpoint.

An explicit transaction (`POST /db/{name}/tx`) works like this:

- Its statements may come in separate requests, on any connection, and see each other's
  changes. Other clients see none of them until the commit.
- While it is open, other writers on its database wait (including `begin`); readers do not.
- A statement that fails rolls the whole transaction back; its error carries
  `"rolledBack": true`.
- A statement that does not parse, a database command, or `USE` of another database is
  rejected, and the transaction stays open.
- A transaction with no request for `queries.transaction_timeout_seconds` (default 60) is
  rolled back. Requests to a transaction that has ended answer `404 TransactionNotFound`.
- Shutting the server down rolls back open transactions.

### Listing and stopping transactions

`SHOW TRANSACTIONS` lists the transactions open on the server, over HTTP or Bolt: every
query running on its own, and every explicit transaction from its begin to its end, with
the statement it is running.

```cypher
SHOW TRANSACTIONS
SHOW TRANSACTIONS 'graphbuff-transaction-12', $ids
SHOW TRANSACTIONS WHERE username = 'ann'
SHOW TRANSACTIONS YIELD transactionId, currentQuery, elapsedTime
  WHERE elapsedTime.milliseconds > 10000 RETURN transactionId, currentQuery
TERMINATE TRANSACTIONS 'graphbuff-transaction-12'
```

| Column | |
|--------|---|
| `database` | the database it runs on |
| `transactionId` | `DATABASE-transaction-N` |
| `currentQueryId`, `currentQuery` | the statement it runs (`query-N` and its text), or `""` |
| `connectionId` | `bolt-N` for a Bolt connection (as `SHOW CONNECTIONS` lists it), `http` for HTTP |
| `clientAddress`, `username` | who runs it (`token` for the server token) |
| `startTime`, `elapsedTime` | when it began (a string), and for how long (a duration) |
| `status` | `Running` while it runs a statement, `Idle` between statements |
| `protocol`, `currentQueryStartTime`, `currentQueryElapsedTime` | with `YIELD` only |

Without `YIELD`, the first ten columns are returned; `YIELD` (with `ORDER BY`, `SKIP`,
`LIMIT`, `WHERE`) and `RETURN` shape the result like a query. The ids are strings, or
parameters holding a string or a list of strings.

`TERMINATE TRANSACTIONS id, …` stops them: a query running on its own is cancelled and
answers `409 Cancelled` (Bolt: `Neo.ClientError.Transaction.Terminated`); an explicit
transaction is rolled back at once, releasing its database for other writers, and its
next request answers `404 TransactionNotFound` (Bolt: its next message fails with
`Neo.ClientError.Transaction.Terminated`). It returns `transactionId`, `username` and
`message` (`Transaction terminated.` or `Transaction not found.`) per id. Terminations are
logged.

Administrators see and terminate every transaction; other users only their own. Neither
command runs inside an explicit transaction. Not listed: the `SHOW` or `TERMINATE` command
itself, and `system`-database transactions over Bolt. Unlike Neo4j, an idle explicit
transaction shows `Idle`.

### Connections and their history

`SHOW CONNECTIONS` lists the client connections open on the server (HTTP, Bolt and MCP),
from when each is accepted until it closes, and `TERMINATE CONNECTIONS` closes them.
`SHOW CONNECTION HISTORY` lists the connections that have closed.

```cypher
SHOW CONNECTIONS
SHOW CONNECTIONS WHERE username = 'ann'
SHOW CONNECTIONS YIELD connectionId, username, idleTime, transactionIds
  WHERE idleTime.milliseconds > 600000 RETURN connectionId, username
TERMINATE CONNECTIONS 'bolt-17', $ids
SHOW CONNECTION HISTORY YIELD * WHERE terminatedBy IS NOT NULL
```

| `SHOW CONNECTIONS` column | |
|--------|---|
| `connectionId` | `PROTOCOL-N`, such as `bolt-17` (the `connection_id` a Bolt driver gets from `HELLO`) |
| `connectTime` | when it was accepted (a string) |
| `connector` | `http`, `bolt` or `mcp` |
| `username` | who logged in on it last (`token` for the server token; `""` before a login) |
| `userAgent` | what the client calls itself: Bolt `user_agent`, HTTP `User-Agent` |
| `clientAddress` | the client's address and port |
| `serverAddress`, `elapsedTime`, `idleTime`, `statements`, `transactionIds` | with `YIELD` only: the address it connected to, how long it has been open and idle (a duration), the statements it ran, and the transactions it runs (as `SHOW TRANSACTIONS` lists them) |

`TERMINATE CONNECTIONS id, …` closes them at once: the statement a connection runs is
cancelled, and its transactions (a Bolt transaction, and the HTTP transactions begun on
it) are rolled back, releasing their databases for other writers. It returns
`connectionId`, `username` and `message` (`Connection terminated.`, `Connection not
found.`, or `Cannot terminate the connection this command runs on.`) per id.
Terminations are logged.

`SHOW CONNECTION HISTORY [ids]` lists the closed connections on which someone logged in,
oldest first: `connectionId`, `connector`, `username`, `userAgent`, `clientAddress`,
`connectTime`, `disconnectTime` and `duration`; with `YIELD`, also `serverAddress`,
`statements`, `terminatedBy` (the user who terminated it, or null) and `seq` (numbers the
records). The newest `server.connection_history` records are kept (default 10000; 0 keeps
none), in the system database: they survive restarts, and the oldest are dropped as new
ones come.

Administrators see and terminate every connection, and see the whole history; other users
only their own.

### Locks

A database has one write lock: a query that writes, or an explicit transaction, holds it
until it ends, and other writers wait (readers never do). The nodes and relationships the
holder has created, deleted or changed so far stay invisible to others until it commits:
they are the ones it locks. `SHOW LOCKS` (administrators) lists the databases whose lock is
held or waited for, or the databases named, locked or not.

```cypher
SHOW LOCKS
SHOW LOCKS 'movies' YIELD database, transactionId, lockedNodes, waitingTransactionIds
SHOW LOCKS YIELD * WHERE heldTime.milliseconds > 30000
```

| Column | |
|--------|---|
| `database` | the database (`system` for the system database) |
| `transactionId`, `username` | the transaction that holds it (as `SHOW TRANSACTIONS` lists it), or null |
| `lockedSince`, `heldTime` | when it took the lock (a string), and for how long it has held it (a duration) |
| `lockedNodes`, `lockedRelationships` | the ids (`id(n)`) of what the transaction's finished statements created, deleted or changed, at most 1000 each; empty for a query run on its own (it is atomic); null if the store cannot tell |
| `waiting` | how many writers wait for the lock |
| `connectionId`, `holder`, `statements`, `lockedNodeCount`, `lockedRelationshipCount`, `waitingTransactionIds`, `longestWait` | with `YIELD` only: the holder's connection, `transaction` or `query`, its finished statements, the counts of what it locks, the waiting transactions, and the longest wait (a duration) |

To free a database, terminate the transaction (`TERMINATE TRANSACTIONS`) or its
connection (`TERMINATE CONNECTIONS`). The embedded engine reports the same with
`Database::lock_status`.

## Timeouts

- `queries.query_timeout_ms` stops a query that runs longer (default: no limit). A request
  may ask for less with `"timeoutMs"`.
- The limit also covers waiting for another writer and waiting to begin a transaction.
- A query that runs out of time is rolled back and answers `408 Timeout`. Inside an explicit
  transaction, the whole transaction rolls back.
- Rolling back a transaction, or shutting down, cancels the statement it is running, which
  then answers `409 Cancelled`.

## Memory

- `queries.max_memory_mb` stops a query that holds more memory than this. The default is a
  quarter of the machine's memory (or of the container's memory limit, on Linux), at least
  256 MiB; `0` turns the limit off. The start-up log names the limit in use.
- The memory counted is what the query's thread took since the query started: its rows,
  sort buffers and aggregation groups, collected lists, the result, and the changes of a
  writing query. The result of an auto-commit read-only query streams to the client
  (Bolt `PULL`, chunked HTTP), so only the rows not yet sent count. Caches shared by all queries (the persistent store's page cache, the graph kernel
  and vector index caches) are not counted, even when the query fills them.
- A query over its limit is rolled back and answers `413 MemoryLimit`. Inside an explicit
  transaction, the whole transaction rolls back (the limit applies to each statement). With
  `CALL { … } IN TRANSACTIONS`, batches committed before stay committed.
- Over Bolt the error is `Neo.TransientError.General.MemoryPoolOutOfMemoryError`, as Neo4j
  reports it.
- Embedded servers get the same with `ServerConfig::query_max_memory` (and
  `QueryOptions::with_max_memory` for queries), when the program uses
  `graphbuff::accounting::CountingAllocator` as its global allocator.

## Values

| Cypher | JSON |
|--------|------|
| INTEGER | integer |
| FLOAT | number with a fraction or exponent (always written with `.0` or an exponent) |
| NaN, ±Infinity | the strings `"NaN"`, `"Infinity"`, `"-Infinity"` |
| node | `{"$type":"node","id":0,"labels":["Person"],"properties":{...}}` |
| relationship | `{"$type":"relationship","id":0,"type":"KNOWS","start":0,"end":1,"properties":{...}}` |
| path | `{"$type":"path","nodes":[...],"relationships":[...]}` |
| time series | `{"$type":"series","zone":"Europe/Prague","times":[...],"columns":{"close":[...]}}`: times in UTC, gaps as `null`, no `zone` if it has none ([Time series](TimeSeries.md#over-http-and-bolt)) |

Numbers convert the same way in both directions.

## Errors

Errors have the form:

```json
{"error": {"code": "SyntaxError", "message": "...", "offset": 9}}
```

| Status | Codes |
|--------|-------|
| 400 | `SyntaxError`, `SemanticError`, `TypeError`, `RuntimeError`, `Unsupported`, `BadRequest` |
| 401 | missing or wrong credentials |
| 403 | `Forbidden`: the user's roles do not allow the statement |
| 404 | `DatabaseNotFound`, `TransactionNotFound` |
| 408 | `Timeout` |
| 409 | `ConstraintError`, `Cancelled` |
| 413 | body over `server.max_request_mb` (16 MiB by default), `TransactionTooLarge` (transaction past its database's size cap; rolled back), or `MemoryLimit` (query past its memory limit; rolled back) |
| 429 | `TooManyRequests`: too many failed logins from this client; `Retry-After` says when to try again |
| 500 | `StorageError` |

## Security

- The server listens on localhost by default.
- Every request except `GET /health` needs a login: a user name and password, or
  `Authorization: Bearer <token>` with a user's [API token](Users.md), or with
  `security.token` (or env `GRAPHBUFF_TOKEN`) when it is set.
- HTTPS and Bolt over TLS are enabled with `security.tls_cert` and `security.tls_key`.
- `LOAD CSV` is off unless `storage.import_dir` is set, and then reads only files inside
  that folder.
- Failed logins lock the client out for a while: `security.max_failed_logins` (default 10)
  and `security.login_lockout_seconds` (default 60); see [Users and TLS](Users.md).
- Passwords are hashed with Argon2. Query parameters are never logged.

## Metrics

`GET /metrics` returns metrics in the Prometheus text format (`text/plain; version=0.0.4`),
for administrators and the `security.token` (Prometheus can send it as a bearer token).
Counters start at zero when the server starts.

| Metric | Type | What |
|--------|------|------|
| `graphbuff_info{version}` | gauge | always 1; the server's version |
| `graphbuff_uptime_seconds` | gauge | seconds since the server started |
| `graphbuff_queries_total{protocol, outcome}` | counter | queries run over `http`, `bolt` or `mcp`; `outcome` is `ok`, `error`, `timeout`, `cancelled` or `memory_limit` |
| `graphbuff_query_duration_seconds{protocol}` | histogram | how long queries ran (buckets from 1 ms to 10 s) |
| `graphbuff_transactions{protocol, status}` | gauge | open transactions and queries run on their own, `running` or `idle` (as `SHOW TRANSACTIONS` lists them) |
| `graphbuff_connections{protocol}` | gauge | connections open now |
| `graphbuff_connections_accepted_total{protocol}` | counter | connections accepted |
| `graphbuff_connections_refused_total` | counter | connections refused because `server.max_connections` were open |
| `graphbuff_failed_logins_total{protocol}` | counter | requests and Bolt logons with wrong or missing credentials |
| `graphbuff_login_lockouts_total` | counter | clients locked out by `security.max_failed_logins` |
| `graphbuff_mcp_tool_calls_total{tool, outcome}` | counter | [MCP](MCP.md) tool calls; `outcome` is `ok`, `error` (a result the agent is told is an error) or `limited` (refused by `mcp.calls_per_minute` or `mcp.max_concurrent_per_user`) |
| `graphbuff_mcp_tool_call_duration_seconds{tool}` | histogram | how long MCP tool calls took |
| `graphbuff_database_nodes{database}` | gauge | nodes |
| `graphbuff_database_relationships{database}` | gauge | relationships |
| `graphbuff_database_store_bytes{database}` | gauge | size of a durable database's files (not for in-memory databases) |
| `graphbuff_database_cached_indexes{database}` | gauge | vector, full-text, point and text indexes whose contents are held in memory |
| `graphbuff_memory_bytes` | gauge | memory the server process has allocated |

A scrape configuration:

```yaml
scrape_configs:
  - job_name: graphbuff
    authorization:
      credentials: change-me      # security.token
    static_configs:
      - targets: ["localhost:7475"]
```

## Implementation

- Lives in `crates/server`: the standard library plus `argon2`, `sha2`, `hmac`, `base64`,
  `subtle`, `getrandom` and `httparse`, and rustls behind a TLS feature.
- One thread per connection (`server.max_connections`, default 256), HTTP/1.1 keep-alive,
  `Content-Length` or chunked bodies, `Expect: 100-continue`.
- `Server::start` embeds the server in a Rust program.

## Data directory and logs

Without `storage.data`, databases are kept in:

| Platform | Data directory |
|----------|----------------|
| Linux | `$XDG_DATA_HOME/graphbuff`, usually `~/.local/share/graphbuff`; `/var/lib/graphbuff` as root |
| macOS | `~/Library/Application Support/graphbuff` |
| Windows | `%LOCALAPPDATA%\graphbuff` |
| Docker image | `/data` (a volume) |

- The shipped config file sets it to the `data` folder next to the program. The start-up
  line names the directory in use.
- `DATA/system/` holds the user accounts (the system database).
- Only one process uses a data directory at a time. A second server, or an offline
  `users` / `admin` command, is refused while it is locked.
- `storage.mode`: how new databases keep their data: `persistent` (default; disk-resident,
  for graphs larger than RAM), `hybrid` (in-memory graph with a write-ahead log and
  snapshots) or `memory` (nothing written). An existing database keeps its storage;
  `ALTER DATABASE name SET OPTION storage 'persistent'` converts it
  ([Databases](Databases.md#changing-the-storage)).

Logs go to `DATA/logs` (`logs.dir`; `"-"` for standard error, the default with
`mode = "memory"` and in the Docker image):

| File | Contents |
|------|----------|
| `graphbuff.log` | start-up and settings (with the config file read), failed logins (client address and user name) and lockouts, refused connections, storage errors; every connection at `level = "debug"` |
| `query.log` | with `logs.slow_query_ms`: each query that took at least that long, with duration, protocol, database and user |
| `security.log` | at every level: who (user, `user[gbt_id]` for an API token, or `token`), from which address and protocol, changed users, roles or databases (`CREATE`/`ALTER`/`RENAME`/`DROP USER`, `GRANT`/`REVOKE ROLE`, `CREATE`/`ALTER`/`DROP DATABASE`, alias commands, `CREATE`/`DROP TOKEN`), terminated transactions, backed up or restored, and whether it worked (refused attempts too); failed logins and lockouts. Never passwords or token secrets |

Levels: `error`, `warn`, `info` (default), `debug`. Each file rotates to `.1`, `.2`, … at
10 MiB, and five old files are kept. An embedded server gets the same log via
`graphbuff_server::Log` and `ServerConfig::log`.

```text
2026-11-15T18:00:00.123Z INFO  graphbuff-server 0.7.1 listening on http://127.0.0.1:7475 and bolt://127.0.0.1:7687 (data in /home/ann/.local/share/graphbuff)
2026-11-15T18:00:05.004Z WARN  failed login (bolt) from 10.0.0.7:51234 as `admin`
2026-11-15T18:00:09.871Z SLOW  1532 ms bolt movies alice MATCH (a)-[*..6]->(b) RETURN count(b)
2026-11-15T18:01:00.000Z AUDIT bolt 10.0.0.7:51234 admin GRANT ROLE editor ON DATABASE movies TO alice: ok
```

## Stopping

SIGTERM or SIGINT (`docker stop`, `systemctl stop`, `kill`, Ctrl-C), or on Windows Ctrl-C,
Ctrl-Break or closing the console, stops the server cleanly:

1. stops accepting connections;
2. rolls back open explicit transactions;
3. gives running queries `server.shutdown_timeout_seconds` (default 5) to finish, then
   cancels and rolls back the rest;
4. checkpoints every durable database, so the next start has no log to replay;
5. exits with 0, or with 1 if a checkpoint failed (that database's log is kept and replayed
   on the next start).

A second signal ends the server at once. Committed data is safe either way, since every
commit is in the log. An embedded server gets the same steps from `Server::shutdown` (or
by dropping it) with `ServerConfig::shutdown_grace`, followed by
`DatabaseManager::checkpoint_all`.

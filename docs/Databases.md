# Multiple databases

A `DatabaseManager` holds several named databases, each with its own storage. Clients
use it through a `Session`, which has a current database and runs the database commands:

```cypher
CREATE DATABASE movies;                                   // default storage of the manager
CREATE DATABASE scratch IF NOT EXISTS OPTIONS {storage: 'memory'};
CREATE OR REPLACE DATABASE events
  OPTIONS {storage: 'hybrid', sync: 'os', checkpointAfterBytes: 16777216};
SHOW DATABASES;   // name, storage, default, current, nodes, relationships, access, aliases
SHOW DATABASE movies;
SHOW DEFAULT DATABASE;
USE movies;                               // switch the session's current database
USE scratch MATCH (n) RETURN count(n);    // run one query elsewhere, without switching
DROP DATABASE scratch IF EXISTS;
DROP DATABASE events DUMP DATA;           // back it up to data/dumps/ first

ALTER DATABASE movies SET ACCESS READ ONLY;
ALTER DATABASE movies SET ACCESS READ WRITE;
ALTER DATABASE movies SET OPTION storage 'persistent';  // convert it (see below)
ALTER DATABASE movies SET OPTION cacheBytes 268435456;  // other settings of its storage

CREATE ALIAS films FOR DATABASE movies;   // another name for it
ALTER ALIAS films SET DATABASE TARGET events;
SHOW ALIASES FOR DATABASES;               // name, database
DROP ALIAS films FOR DATABASE;
```

```rust
use graphbuff::DatabaseManager;

let mgr = DatabaseManager::open("data")?;   // or DatabaseManager::in_memory()
let mut s = mgr.session();                  // starts on the default database, `graphbuff`
s.execute("CREATE OR REPLACE DATABASE movies")?;
s.execute("USE movies")?;
s.execute("CREATE (:Movie {title: 'Heat'})")?;
```

* **`CREATE OR REPLACE DATABASE`** drops an existing database with all its data and
  creates it again empty, with the given options; if it doesn't exist it is just created.
  It cannot be combined with `IF NOT EXISTS`. Plain `CREATE DATABASE` fails if the name is
  taken; `IF NOT EXISTS` leaves the existing database alone.
* **Options:** `storage` is `'memory'`, `'hybrid'` or `'persistent'`.
  `sync` (`'commit'` or `'os'`) and `checkpointAfterBytes` apply to hybrid and persistent
  storage, `cacheBytes` and `maxTransactionBytes` (the transaction size cap) to persistent
  storage. Without `OPTIONS`, `graphbuff-server` creates persistent databases (as set by
  `mode` in its config file, `persistent` by default), `DatabaseManager::open` hybrid
  ones (`DatabaseManager::open_with(dir, StorageKind::persistent())` persistent ones), and
  an in-memory manager memory ones. `OPTIONS $map` works too, as does `$name`
  for the database name. `WAIT`/`NOWAIT` and `DESTROY DATA` are accepted and ignored.
* **`DUMP DATA`** writes a backup of the database to `data/dumps/<name>-<unix seconds>/`
  before dropping it; restore it like any backup ([Backup](Backup.md)). It needs a manager
  with a data directory.
* **Read-only databases** (`ALTER DATABASE name [IF EXISTS] SET ACCESS READ ONLY`) refuse
  every query that writes, data or schema, with a `Forbidden` error; reads go on. `READ
  WRITE` lifts it. The access is kept in the catalog across restarts, and through a
  restore over the database, or a change of its storage. Other `ALTER DATABASE` settings
  (`TOPOLOGY`, `REMOVE OPTION`) are `Unsupported`.
* **Aliases** are other names for a database, usable wherever a database name is: `USE`,
  `USE … <query>` and the database a driver asks for. `USE alias` makes the alias's
  database the current one. An alias names a database, not another alias, and shares the
  names of databases (`CREATE DATABASE films` fails while `films` is an alias). A database
  with aliases cannot be dropped until they are. `CREATE OR REPLACE ALIAS` re-targets an
  existing alias; `IF NOT EXISTS` and `IF EXISTS` work as for databases. Remote aliases
  (`AT 'url'`, `USER`, `PASSWORD`, `PROPERTIES`) are `Unsupported`. Roles are granted on
  databases; an alias carries the roles of its database.
* **Names** are case-insensitive, 1–63 characters (letters, digits, `.`, `-`, `_`),
  start with a letter, and need backticks if they contain `-`. Windows device names such
  as `con` are rejected because names are also folder names.
* **The default database** (`graphbuff`) cannot be dropped, but it can be replaced.
  Dropping a session's current database moves that session back to the default one.
* **On disk**, `data/catalog` lists the databases, their storage settings and access, and
  the aliases, and each
  hybrid or persistent database lives in `data/databases/<name>/`. Memory databases stay in the catalog
  across restarts but come back empty. A `LOCK` file keeps a second process out.
* A plain `Database` has no other databases, so it rejects `USE` and database commands
  with an `Unsupported` error.

## Changing the storage

`ALTER DATABASE name [IF EXISTS] SET OPTION key value [SET OPTION key value …]` takes the
options of `CREATE DATABASE … OPTIONS` (administrators only, on the server). Settings it
leaves out stay as they are.

```cypher
ALTER DATABASE movies SET OPTION storage 'persistent';
ALTER DATABASE events SET OPTION storage 'hybrid' SET OPTION sync 'os';
ALTER DATABASE movies SET OPTION cacheBytes 268435456 SET OPTION maxTransactionBytes $cap;
```

* **Another storage kind converts the database** (hybrid ↔ persistent, or memory to
  either): its last committed state, with its indexes and constraints, is copied into a
  new store in `data/databases/.convert-<name>/`, which then replaces the old one as a
  restore does ([Backup](Backup.md)). A database cannot be converted to memory storage.
  From Rust: `DatabaseManager::set_database_storage`.
* **While it is copied, the database is read-only**: queries that write fail with
  `Forbidden`, reads go on. A transaction open when the command starts is waited for
  (30 seconds at most, then the command fails and nothing changes); at the swap, queries
  still running are waited for (10 seconds at most). The database keeps its access.
* **Node and relationship ids are given out anew**, in their old order: they change where
  nodes or relationships were deleted before. Element ids change with them.
* **Other settings of the same kind** (`sync`, `checkpointAfterBytes`, `cacheBytes`,
  `maxTransactionBytes`) take effect by closing and reopening the database; nothing is
  copied.
* The command reports one system update, or none when the database already has that
  storage. It needs a manager with a data directory.

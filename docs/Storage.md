# Storage modes

Each database chooses its storage when it is opened:

```rust
use graphbuff::{Database, HybridOptions, PersistentOptions, StorageMode, SyncPolicy};

let mem = Database::open(StorageMode::InMemory)?;              // volatile
let dur = Database::open(StorageMode::hybrid("data/movies"))?; // durable, fits in RAM
let fast = Database::open(StorageMode::Hybrid(
    HybridOptions::new("data/events")
        .sync(SyncPolicy::OsBuffered)          // no fsync per commit
        .checkpoint_after_bytes(16 << 20),     // snapshot once the log passes 16 MiB
))?;
let big = Database::open(StorageMode::Persistent(
    PersistentOptions::new("data/web")
        .cache_bytes(1 << 30),                 // 1 GiB page cache; the graph can be larger
))?;
```

| Mode | Where data lives | Survives restart | Status |
|------|------------------|------------------|--------|
| `InMemory` | RAM | no | done |
| `Hybrid` | RAM, plus a write-ahead log and snapshots in a directory | yes | done |
| `Persistent` | paged files on disk, with a bounded page cache (graphs larger than RAM) | yes | done |

`Database::open` returns a `Database<BoxedStore>`. When the mode is known at compile time,
`Database::with_store(HybridGraph::open(opts)?)` avoids the dynamic dispatch.

| | `Hybrid` | `Persistent` |
|---|---|---|
| Memory use | the whole graph | the page cache (`cache_bytes`, default 64 MiB) plus small metadata |
| Open time | load snapshot + replay log | read metadata (+ replay log after a crash) |
| Reads | `MemoryGraph` speed | cached pages at memory speed, misses read 8 KiB pages from disk |
| Log record per commit | logical operations (small) | full images of the changed pages (larger) |

**Hybrid storage** (`crates/core/src/hybrid.rs`) keeps a `MemoryGraph` and logs every
committed transaction as one checksummed record of logical operations. With
`SyncPolicy::EveryCommit` (the default) a query that returned is durable. A
checkpoint (`db.checkpoint()`, or automatically once the log
passes `checkpoint_after_bytes`) writes a snapshot by temp-file + rename and empties the
log. On open, the snapshot is loaded and the log replayed. A torn last record from a crash
is cut off, and records already covered by the snapshot are skipped. A `LOCK` file keeps a
second process from opening the same directory. Stores written before the log had a record for
points added to a series (format 9) are opened and get a new log, in format 10, at once; from then
on, older versions refuse them. If a log write fails and cannot be undone,
the store refuses further writes until it is reopened.

**Persistent storage** (`crates/core/src/persistent.rs`) keeps the graph in paged files:

```
<dir>/nodes.db   fixed 64-byte node records at id * 64: blob pointer, heads/tails of the
                 outgoing and incoming relationship lists, degrees
<dir>/rels.db    fixed 64-byte relationship records: type, endpoints, prev/next in both
                 endpoints' lists (doubly linked, creation order), blob pointer
<dir>/blobs.db   labels and properties, in chains of 128-byte blocks with a free list
<dir>/index.db   B+tree pages: the label index, every property index, and the page lists of
                 series with many pages
<dir>/groups.db  fixed 64-byte relationship groups of dense nodes: type, next group,
                 heads/tails of that type's two lists, degrees, self-loop count
<dir>/series.db  the points of long time series, in pages of their own, with a free list
<dir>/meta       id counters, counts, token tables, free lists, index roots (+ CRC)
<dir>/graph.wal  redo log
```

Directories of hybrid and persistent stores also hold the saved graphs of HNSW vector
indexes, `hnsw-<hash>.graph` ([Vector search](Vectors.md#approximate-indexes-hnsw)), and
the saved centroids of compressed multi-vector indexes, `plaid-<hash>.cells`
([Compressed multi-vector indexes](Vectors.md#compressed-multi-vector-indexes-plaid)), which
the stores themselves do not use.

All page access goes through an LRU **page cache** (`persistent/pager.rs`). Pages changed
by the open transaction are pinned and their before-images kept, so rollback is exact and
uncommitted data never reaches a data file. Read queries run on a **snapshot** that shares
the cache: it reads a pinned page's before-image, and the cache keeps the images that
later commits replaced for as long as a snapshot old enough to need them lives. A commit appends the metadata plus the
after-image of every changed page to the redo log as one checksummed record (fsynced per
`SyncPolicy`); afterwards those pages may be evicted and written back at any time, but
never before their log record is on disk. A checkpoint (explicit, after
`checkpoint_after_bytes` of log, and on close) writes back all dirty pages, fsyncs, replaces
`meta` and empties the log. A transaction may change at most `max_transaction_bytes` of
pages (default 1 GiB; it keeps each changed page and its before-image in memory until it
ends). Changing one page more fails the statement with `Error::TransactionTooLarge` and
rolls the transaction back, instead of growing the cache without bound; `0` leaves only
the limit of one log record (about 4 GiB). On open, log records newer than `meta` are re-applied, which also
repairs data pages torn by a crash; a torn last record is ignored.

A node with more than `dense_threshold` relationships (`PersistentOptions::dense_threshold`,
default 50) becomes **dense**: its relationships are regrouped by type and the node record
points to its chain of group records instead. A typed expansion then walks only the
matching groups, and every degree is read from the group records. Stores written by an
earlier version (format v1) open unchanged; their nodes become dense on their next new
relationship, and the next checkpoint writes the v2 metadata.

Property indexes use the same normalization as `MemoryGraph` (`1` and `1.0` share an
entry). Index keys start with a part that sorts like the value: numbers as `f64`, strings
by their first 128 bytes. That is what range and `STARTS WITH` seeks scan. The exact
value follows; values whose encoding exceeds 256 bytes are indexed by a prefix plus
checksum, and seeks re-check those candidates. The metadata keeps each index's entry
and distinct-value counts (format v4), which the planner's estimates use. Stores from
before format v4 (unsorted keys, or no counts) rebuild their indexes once when opened, in
a single transaction.

Stores of version 0.7.1 (format 12) are converted when they are opened: their log is applied, and
`meta` replaced by one in format 13, in one step. A crash before that step leaves the old store, one
after it the new one. Long time series stay where they are,
with the properties of their node or relationship, until these are next written, and then move to
`series.db`. From the first opening on, older versions refuse the store (their message says that an
*older* version wrote it), and there is no way back but a backup made before. Stores of other formats
are refused.

## Time series

Both durable modes store a series property in the same compressed form, in chunks of at
most 1,024 points. Each chunk decodes without the others.

* **Times:** the change from one step to the next, counted in the chunk's largest common
  unit. Regular times take about one bit per point.
* **Values:** column by column, each as its XOR with the value before or with one of the
  last 128, whichever makes the chunk's column shorter. Repeated values and decimals with
  few digits compress well; measurements in full precision hardly do.
* Times or a column that would not get shorter are stored as they are, plus 3 bytes.

Reading back gives the same bits, NaN payloads and `-0.0` included. Series that a
development build stored uncompressed are still read, and are written compressed when
their node or relationship is next written.

**Persistent storage** keeps a series of up to 4 KB (compressed) with the other properties of its node or
relationship. A longer one goes to pages of its own in `series.db`, and the properties hold only its
columns, zone, number of points, first time, and where its pages are:

* **Other properties** of the node are read without the points.
* **Its pages** are full except for the last, and each has a checksum and its first and last time in a
  list. With more than nine pages, the list becomes a B+tree in `index.db`.
* **Space** of a series that is replaced, removed or deleted with its node is used again by later ones.
  Queries that still run on an older snapshot keep reading it.
* **More than 256 columns:** such a series stays with the other properties, whatever its length.

`SET` writes all of a series to the log. These change or read a part, at a cost that does not grow with the
series:

* **`ts.append`** in Cypher, `GraphStore::append_series` in Rust: adds points to the series in a property.
  Points later than the last one share all full chunks with the series before. Late points and points
  at times that the series has already are put in their place, and a new value replaces the old one.
* **`ts.deleteRange`** in Cypher, `GraphStore::delete_series_range` in Rust: removes the points between two
  times.
* **`ts.range`** in Cypher, `GraphStore::series_range` in Rust: gives the points between two times. Persistent
  storage reads only the pages that have some of them. `ts.slice` of a property does the same.

| From Rust, two columns, no wait for the disk | 1,000 points | 100,000 | 1,000,000 |
|---|---:|---:|---:|
| Add 1 point, hybrid: time (log) | 0.01 ms (120 B) | 0.01 ms (120 B) | 0.03 ms (120 B) |
| Add 100 points, hybrid | 0.02 ms (650 B) | 0.03 ms (650 B) | 0.05 ms (670 B) |
| Add 1 point, persistent | 0.13 ms (8 KB) | 0.1 ms (17 KB) | 0.2 ms (17 KB) |
| Add 100 points, persistent | 0.1 ms (17 KB) | 0.13 ms (17 KB) | 0.1 ms (17 KB) |
| Read 100 points from the middle, persistent | 0.03 ms | 0.06 ms | 0.07 ms |

An append in hybrid storage logs the new points only. In persistent storage it changes the last page
of the series and the page with the properties of its node, now and then also a new page and its entry
in the list. The log has whole pages of 8 KB. Late points change the pages that they fall into, and
points with a new column all pages.

A removal logs its two times in hybrid storage (60 bytes). In persistent storage, pages wholly inside the
range are freed, and only their headers are read. What the pages at its two ends keep is put together.
The log has the freed pages too, as each gets a note of the next free one.

Measured with [`tsbench`](TimeSeries.md#size-and-speed).

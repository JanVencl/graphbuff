//! Persistent storage: the graph lives in paged files on disk, with a bounded page cache in
//! memory, so graphs larger than RAM work.
//!
//! ## Layout
//!
//! ```text
//! <dir>/LOCK       held for as long as the store is open (one process at a time)
//! <dir>/nodes.db   fixed 64-byte node records, at offset id * 64
//! <dir>/rels.db    fixed 64-byte relationship records, at offset id * 64
//! <dir>/blobs.db   128-byte blocks holding labels and properties, chained per entity
//! <dir>/index.db   B+tree pages: the label index, the property indexes, page lists of long series
//! <dir>/groups.db  fixed 64-byte relationship group records of dense nodes, at id * 64
//! <dir>/series.db  pages with the chunks of long series ([`series`])
//! <dir>/meta       "GBMETA13", metadata (see below), CRC-32
//! <dir>/graph.wal  "GBPWAL13", then records: len u32 | crc u32 | metadata, page images
//! ```
//!
//! * The metadata is small and held in memory: id counters, entity counts, token tables
//!   (labels, relationship types, property keys), per-label and per-type counts, free-space
//!   lists, index definitions with their B+tree roots, constraint definitions.
//! * Format version 13 (`GBMETA13`, `GBPWAL13`) is written. Version 12 had no `series.db`: long
//!   series were in the blobs.
//! * A store in version 12 becomes one in version 13 on open: its log is applied, `meta`
//!   replaced, and the log emptied. Until `meta` is replaced, it stays a store in version 12,
//!   and after that a log in version 12 holds nothing new. A long series moves to `series.db`
//!   when its node or relationship is next written.
//! * Stores in other versions are rejected on open.
//!
//! ## Records
//!
//! * A node record points to its blob (labels and properties) and holds the heads and tails
//!   of its outgoing and incoming relationship lists.
//! * The lists are doubly linked through the relationship records, in creation order.
//! * A relationship record holds its type, endpoints, previous and next relationship in
//!   both lists, and its property blob.
//! * Deleting a relationship unlinks it in O(1).
//!
//! ## Dense nodes
//!
//! * A node with more than [`PersistentOptions::dense_threshold`] relationships becomes
//!   dense, and never sparse again.
//! * Its relationships are regrouped by type: the node record points to a chain of group
//!   records in type order.
//! * Each group holds the two lists of one type (linked as a sparse node's are) and their
//!   degrees, including self-loops.
//! * A typed expansion walks only the matching groups, and degrees are read from group
//!   records.
//!
//! ## Index keys
//!
//! * Single-property entry: the value's sort key, its exact encoding (or a lossy prefix and
//!   checksum for long values), then the entity id. Equality seeks scan a prefix; range
//!   seeks scan between sort keys.
//! * Composite entry: the exact (or lossy) encoding of each value in turn, then the id. It
//!   answers only equality seeks on all its properties.
//!
//! ## Durability
//!
//! * Writes go through the page cache ([`pager`]).
//! * A commit appends the metadata and the after-image of each changed page to the redo log
//!   as one checksummed record. With [`SyncPolicy::EveryCommit`] the log is fsynced before
//!   `commit` returns.
//! * A checkpoint (explicit, automatic past `checkpoint_after_bytes`, and on close) writes
//!   dirty pages to the data files, fsyncs them, replaces `meta` and empties the log.
//! * On open, log records newer than `meta` are re-applied; a torn last record is ignored.
//! * [`BulkLoader`] fills a new store without the log; see [`bulk`].

mod btree;
mod bulk;
mod graph_store;
mod maintain;
mod meta;
mod pager;
mod read;
mod records;
mod scan;
mod series;
#[cfg(test)]
mod tests;
mod write;

pub use bulk::BulkLoader;

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard, TryLockError};

use btree::{MAX_KEY, PageAlloc};
use pager::{
    DataFile, MAX_LOGGED_PAGES, PAGE_SIZE, PageKey, PageRead, Pager, WAL_MAGIC, WAL_MAGIC_12,
};

use crate::codec::{Decoder, Encoder, Records, crc32};
use crate::hybrid::SyncPolicy;
use crate::memory::{
    Interner, Token, check_storable, index_key, is_indexed, missing_node, missing_rel,
};
use crate::store::{
    Adjacency, ConstraintDef, Direction, Entity, Expansion, GraphStore, IndexDef, IndexEntity,
    IndexStats, Scan, Snapshot, ValueRange,
};
use crate::{Error, NodeId, RelId, Result, Series, Value};

use meta::*;
use read::*;
use records::*;
use scan::*;
use series::*;
use write::*;

const NODES: u8 = 0;
const RELS: u8 = 1;
const BLOBS: u8 = 2;
const GROUPS: u8 = 4;
const SERIES: u8 = 5;
const FILE_NAMES: [&str; 6] = [
    "nodes.db",
    "rels.db",
    "blobs.db",
    "index.db",
    "groups.db",
    "series.db",
];
const META_FILE: &str = "meta";
const META_TMP: &str = "meta.tmp";
const META_MAGIC: &[u8; 8] = b"GBMETA13";
/// Version 12, which is only read.
const META_MAGIC_12: &[u8; 8] = b"GBMETA12";
/// Key layout of the property indexes (sorted keys, see [`value_key`], plus entry and
/// distinct-value counts), recorded in the metadata; any other layout is rejected.
const INDEX_FORMAT: u8 = 3;
const WAL_FILE: &str = "graph.wal";
const LOCK_FILE: &str = "LOCK";

const NODE_REC: usize = 64;
const REL_REC: usize = 64;
const GROUP_REC: usize = 64;
const BLOCK: usize = 128;
const BLOCK_PAYLOAD: usize = BLOCK - 8;
/// Encoded property values longer than this are indexed by a lossy prefix + checksum.
const MAX_INLINE_VALUE: usize = 256;

/// Default [`PersistentOptions::max_transaction_bytes`]: 1 GiB.
pub const DEFAULT_MAX_TRANSACTION_BYTES: u64 = 1 << 30;

/// Settings for a [`PersistentGraph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersistentOptions {
    /// Directory holding the data files and the log. Created if missing.
    pub dir: PathBuf,
    pub sync: SyncPolicy,
    /// Size of the page cache. The cache grows past it only while a transaction that
    /// changes more pages than fit is open.
    pub cache_bytes: u64,
    /// Take a checkpoint automatically once the log grows beyond this many bytes.
    /// `0` disables automatic checkpoints (they still happen on close).
    pub checkpoint_after_bytes: u64,
    /// A node with more relationships than this becomes dense: its relationships are
    /// grouped by type (see the module docs). Default 50.
    pub dense_threshold: u32,
    /// The most a transaction may change, in bytes of pages (rounded down to whole
    /// 8 KiB pages, at least one). A transaction keeps every page it changes in memory,
    /// plus its before-image, until it ends; changing one page more fails the statement
    /// with [`Error::TransactionTooLarge`] and rolls the transaction back. Default 1 GiB.
    /// `0` means only the hard limit of one log record (about 4 GiB).
    pub max_transaction_bytes: u64,
}

impl PersistentOptions {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        PersistentOptions {
            dir: dir.into(),
            sync: SyncPolicy::default(),
            cache_bytes: 64 << 20,
            checkpoint_after_bytes: 64 << 20,
            dense_threshold: 50,
            max_transaction_bytes: DEFAULT_MAX_TRANSACTION_BYTES,
        }
    }

    pub fn max_transaction_bytes(mut self, bytes: u64) -> Self {
        self.max_transaction_bytes = bytes;
        self
    }

    /// [`max_transaction_bytes`](Self::max_transaction_bytes) in pages.
    fn max_tx_pages(&self) -> usize {
        match self.max_transaction_bytes {
            0 => MAX_LOGGED_PAGES,
            b => usize::try_from(b / PAGE_SIZE as u64).unwrap_or(usize::MAX).clamp(1, MAX_LOGGED_PAGES),
        }
    }

    pub fn dense_threshold(mut self, relationships: u32) -> Self {
        self.dense_threshold = relationships;
        self
    }

    pub fn sync(mut self, sync: SyncPolicy) -> Self {
        self.sync = sync;
        self
    }

    pub fn cache_bytes(mut self, bytes: u64) -> Self {
        self.cache_bytes = bytes;
        self
    }

    pub fn checkpoint_after_bytes(mut self, bytes: u64) -> Self {
        self.checkpoint_after_bytes = bytes;
        self
    }
}

// ---- the store ----------------------------------------------------------------------------

/// A disk-resident graph with a bounded page cache.
/// See the [module docs](self) for the on-disk format and recovery rules.
pub struct PersistentGraph {
    opts: PersistentOptions,
    meta: Meta,
    /// Metadata at `begin`; `Some` while a transaction is open.
    saved: Option<Meta>,
    /// Shared with the store's snapshots.
    pager: Arc<Shared>,
    /// Set by [`PersistentGraph::abandon`]: drop without a checkpoint.
    abandoned: bool,
    /// The entities written since [`GraphStore::take_changes`].
    changes: crate::store::ChangeLog,
    _lock: File,
}

impl std::fmt::Debug for PersistentGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PersistentGraph")
            .field("dir", &self.opts.dir)
            .field("nodes", &self.meta.node_count)
            .field("relationships", &self.meta.rel_count)
            .finish_non_exhaustive()
    }
}

fn io(path: &Path, what: &str) -> impl FnOnce(std::io::Error) -> Error {
    let ctx = format!("{what} {}", path.display());
    move |e| Error::io(ctx, e)
}

fn open_rw(path: &Path) -> Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(io(path, "opening"))
}

/// Flushes directory `dir` itself to disk, which makes a file created, renamed or removed
/// in it durable.
pub fn sync_dir(dir: &Path) -> Result<()> {
    // Makes a rename durable. Windows has no directory handles to sync; NTFS journals
    // the metadata change itself.
    #[cfg(unix)]
    File::open(dir)
        .and_then(|d| d.sync_all())
        .map_err(io(dir, "syncing directory"))?;
    let _ = dir;
    Ok(())
}

/// The error for a file written in an older, unsupported storage format.
fn older_format(what: &str) -> Error {
    Error::Storage(format!(
        "{what} was written by an older graphbuff version; its storage format is no longer supported"
    ))
}

/// The error for a file whose first bytes are `magic`, neither in the format `current` nor in
/// one that is still read. All magics of its kind start with `prefix`, then the version.
pub(crate) fn other_format(
    magic: &[u8],
    prefix: &[u8],
    current: &[u8; 2],
    path: &Path,
    kind: &str,
) -> Error {
    let what = path.display().to_string();
    match magic.strip_prefix(prefix) {
        None => Error::Storage(format!("{what} is not a graphbuff {kind}")),
        Some(version) if version.iter().all(u8::is_ascii_digit) && version > current => {
            newer_format(&what)
        }
        Some(_) => older_format(&what),
    }
}

/// The error for a file written in a newer storage format.
fn newer_format(what: &str) -> Error {
    Error::Storage(format!(
        "{what} was written by a newer graphbuff version; this version cannot open it"
    ))
}

impl PersistentGraph {
    /// Opens (or creates) the store in `opts.dir` and recovers its committed state.
    pub fn open(opts: PersistentOptions) -> Result<PersistentGraph> {
        let dir = opts.dir.clone();
        fs::create_dir_all(&dir).map_err(io(&dir, "creating"))?;

        let lock_path = dir.join(LOCK_FILE);
        let lock = open_rw(&lock_path)?;
        match lock.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => {
                return Err(Error::Storage(format!(
                    "database directory {} is already open in another process",
                    dir.display()
                )));
            }
            Err(fs::TryLockError::Error(e)) => return Err(io(&lock_path, "locking")(e)),
        }

        crate::maintenance::refuse_incomplete_backup(&dir)?;
        if dir.join(bulk::IMPORT_MARKER).exists() {
            return Err(Error::Storage(format!(
                "{} holds a bulk import that did not finish; delete the directory and import again",
                dir.display()
            )));
        }

        // A leftover temporary metadata file is from a checkpoint that never finished.
        let tmp = dir.join(META_TMP);
        if tmp.exists() {
            fs::remove_file(&tmp).map_err(io(&tmp, "removing"))?;
        }
        let (mut meta, mut current) = load_meta(&dir.join(META_FILE))?;

        let files = FILE_NAMES
            .iter()
            .map(|name| {
                let path = dir.join(name);
                Ok(DataFile {
                    file: open_rw(&path)?,
                    path,
                    unsynced: false,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let wal_path = dir.join(WAL_FILE);
        let mut wal = open_rw(&wal_path)?;
        let mut bytes = Vec::new();
        wal.read_to_end(&mut bytes)
            .map_err(io(&wal_path, "reading"))?;
        match bytes.get(..8) {
            None => {} // empty (or shorter than a header): a fresh log
            Some(m) if m == WAL_MAGIC => {}
            Some(m) if m == WAL_MAGIC_12 => current = false,
            Some(m) => return Err(other_format(m, b"GBPWAL", b"13", &wal_path, "redo log")),
        }

        let mut pager = Pager::new(files, wal, wal_path, 0, opts.cache_bytes, opts.max_tx_pages());
        if bytes.len() > WAL_MAGIC.len() || !current {
            replay(&bytes, &mut pager, &mut meta)?;
            pager.sync_files()?;
            write_meta(&dir, &meta)?;
        }
        if bytes.len() != WAL_MAGIC.len() || !current {
            pager.reset_wal()?;
        } else {
            pager.set_wal_len(bytes.len() as u64);
        }

        let g = PersistentGraph {
            opts,
            meta,
            saved: None,
            pager: Arc::new(Shared::new(pager)),
            abandoned: false,
            changes: Default::default(),
            _lock: lock,
        };
        Ok(g)
    }

    /// A snapshot of the last committed state.
    fn persistent_snapshot(&self) -> PersistentSnapshot {
        // Inside a transaction the committed state is the one saved at `begin`.
        let meta = self.saved.clone().unwrap_or_else(|| self.meta.clone());
        let at = self.pager.shared().register();
        PersistentSnapshot {
            pager: self.pager.clone(),
            meta,
            at,
            description: self.describe(),
        }
    }

    /// The directory this store lives in.
    pub fn dir(&self) -> &Path {
        &self.opts.dir
    }

    /// Current size of the redo log in bytes.
    pub fn wal_size(&self) -> u64 {
        self.lock_pager().wal_len()
    }

    /// Sequence number of the last committed transaction.
    pub fn last_sequence(&self) -> u64 {
        self.meta.seq
    }

    /// Number of pages currently held in the cache.
    pub fn cached_pages(&self) -> usize {
        self.lock_pager().cached_pages()
    }

    /// Number of pages the cache holds before it starts evicting.
    pub fn cache_capacity(&self) -> usize {
        self.lock_pager().capacity()
    }

    /// Closes the store the way a crash would: cached pages are dropped without a
    /// checkpoint, and the next open recovers from the redo log. For tests.
    #[doc(hidden)]
    pub fn abandon(mut self) {
        self.abandoned = true;
    }

    fn lock_pager(&self) -> ExclusiveGuard<'_> {
        self.pager.exclusive()
    }

    fn pager_mut(&mut self) -> ExclusiveGuard<'_> {
        self.lock_pager()
    }

    /// The snapshot version reads are made at: none, the store reads its current state.
    fn at(&self) -> Option<u64> {
        None
    }

    fn writable(&mut self) -> Result<()> {
        match &self.pager_mut().poisoned {
            None => Ok(()),
            Some(why) => Err(Error::Storage(format!(
                "store is read-only after an earlier write failure ({why}); reopen the database"
            ))),
        }
    }

    /// Resolves an expansion's type filter: `Some(None)` = any type, `None` = none of the
    /// requested types exist, so nothing can match.
    fn type_filter(&self, types: &[String]) -> Option<Option<Vec<Token>>> {
        if types.is_empty() {
            return Some(None);
        }
        let t: Vec<Token> = types.iter().filter_map(|t| self.meta.rel_types.get(t)).collect();
        (!t.is_empty()).then_some(Some(t))
    }

    /// Runs a read with the page cache held shared.
    fn reader<T>(&self, f: impl FnOnce(&mut Rd<PageReader>) -> Result<T>) -> Result<T> {
        let mut p = PageReader::new(&self.pager, self.at());
        f(&mut Rd {
            p: &mut p,
            m: &self.meta,
        })
    }

    /// Runs one write. Inside a transaction it simply joins it; outside one (direct use
    /// of the store) the write is committed on its own.
    fn writer<T>(&mut self, f: impl FnOnce(&mut Tx) -> Result<T>) -> Result<T> {
        let auto = self.saved.is_none();
        if auto {
            self.begin()?;
        }
        let result = {
            let mut p = self.pager.lock_for_write();
            f(&mut Tx {
                p: &mut p,
                m: &mut self.meta,
                dense_threshold: self.opts.dense_threshold,
            })
        };
        match result {
            Ok(v) => {
                if auto {
                    self.commit()?;
                }
                Ok(v)
            }
            Err(e) => {
                if auto {
                    self.rollback();
                }
                Err(e)
            }
        }
    }
}

impl Drop for PersistentGraph {
    fn drop(&mut self) {
        if self.abandoned {
            return;
        }
        if self.saved.is_some() {
            self.rollback();
        }
        // A checkpoint makes the next open fast; if it fails, the log still has everything.
        if self.checkpoint().is_err() {
            let _ = self.pager_mut().sync_wal();
        }
    }
}

/// A read-only view of a [`PersistentGraph`] as of one commit ([`GraphStore::snapshot`]).
/// It shares the store's page cache, reading the pages that later commits changed from
/// images the cache keeps while the snapshot lives.
pub struct PersistentSnapshot {
    pager: Arc<Shared>,
    meta: Meta,
    /// The version this snapshot reads (see [`PageReader`]).
    at: u64,
    description: String,
}

impl Drop for PersistentSnapshot {
    fn drop(&mut self) {
        if self.pager.shared().unregister(self.at) {
            self.pager.exclusive().prune_history();
        }
    }
}

#[cfg(feature = "fuzzing")]
pub(crate) use series::fuzz_series;

/// Metadata (see [`crate::fuzzing`]).
#[cfg(feature = "fuzzing")]
pub(crate) fn fuzz_meta(bytes: &[u8]) {
    for version in [Version::V12, Version::V13] {
        let _ = Meta::decode(&mut Decoder::new(bytes, "meta"), version);
    }
}

/// A node, relationship or group record (zero-padded to its size, as the pager hands it
/// over), or a B-tree page (see [`crate::fuzzing`]).
#[cfg(feature = "fuzzing")]
pub(crate) fn fuzz_page(bytes: &[u8]) {
    let Some((&kind, rest)) = bytes.split_first() else { return };
    let record = |size: usize| {
        let mut b = vec![0; size];
        let n = rest.len().min(size);
        b[..n].copy_from_slice(&rest[..n]);
        b
    };
    match kind % 4 {
        0 => drop(NodeRec::decode(&record(NODE_REC))),
        1 => drop(RelRec::decode(&record(REL_REC))),
        2 => drop(GroupRec::decode(&record(GROUP_REC))),
        _ => btree::fuzz_decode(rest),
    }
}

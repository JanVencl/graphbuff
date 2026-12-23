//! Page cache and redo log for persistent storage.
//!
//! Every data file is an array of [`PAGE_SIZE`] pages. The [`Pager`] keeps a bounded set in
//! memory and evicts the least recently used page that is clean or committed.
//!
//! ## Concurrent reads
//!
//! * The pager sits behind a striped reader-writer lock (see `scan::Shared`).
//! * A cache hit ([`Pager::cached`]) takes only a shared lock and records the use in the
//!   frame's atomic `used` stamp instead of moving it in the LRU list.
//! * Before choosing a victim, eviction moves frames whose stamp is newer than their list
//!   position, so the victim is still the least recently used.
//! * Misses ([`Pager::load`]), eviction, writes, commits and checkpoints take the lock
//!   exclusively.
//!
//! ## Transactions
//!
//! * The first write to a page in a transaction saves its before-image and pins the page,
//!   so uncommitted changes never reach a data file (no steal).
//! * Rollback copies the before-images back.
//! * Commit appends the after-image of every changed page to the redo log as one
//!   checksummed record, then unpins the pages.
//! * A transaction may grow the cache past its capacity up to [`Pager::max_tx_pages`]; one
//!   page more fails with [`Error::TransactionTooLarge`], and the caller rolls back.
//! * A dirty page is written to its data file only after its log record is on stable
//!   storage, so recovery (re-applying every page image logged since the last checkpoint)
//!   also repairs data pages torn by a crash.
//!
//! ## Versions
//!
//! * Every commit makes a new version.
//! * A snapshot reader registers its version ([`Pager::register`]) and passes it to
//!   [`Pager::cached`].
//! * It reads each page as of that version: the before-image if the open transaction
//!   changed the page, or the image in `history` if a later commit did.
//! * While any snapshot is registered, commit moves its before-images into `history`; they
//!   are dropped once no registered snapshot needs them.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::codec::{FRAME_HEADER, frame_in_place};
use crate::idhash::IdMap;
use crate::{Error, Result};

pub(crate) const PAGE_SIZE: usize = 8192;
/// The most pages one log record can hold: its length is a `u32`, and each page takes
/// its image plus a 9-byte key. 1 MiB is left for the record's metadata header.
pub(crate) const MAX_LOGGED_PAGES: usize = ((u32::MAX as usize) - (1 << 20)) / (PAGE_SIZE + 9);
pub(crate) const WAL_MAGIC: &[u8; 8] = b"GBPWAL13";
/// Version 12, which is only read.
pub(crate) const WAL_MAGIC_12: &[u8; 8] = b"GBPWAL12";

/// A page of one data file.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct PageKey {
    pub file: u8,
    pub page: u64,
}

pub(crate) type Page = Box<[u8]>;

struct Frame {
    data: Page,
    /// Differs from the data file.
    dirty: bool,
    /// Changed by the open transaction; pinned frames are not in the LRU list.
    pinned: bool,
    /// The frame's key in the LRU list (`0` = not in it). At most `used`: a frame used
    /// under the shared lock is moved in the list later, by [`Pager::evict_to`].
    lru_key: u64,
    /// The tick of the frame's last use (unique to it: ticks are never handed out twice).
    used: AtomicU64,
}

/// Something pages can be read from: the pager itself (for the writer, which holds it
/// exclusively and reads the current state), or a reader sharing it (`scan::PageReader`).
pub(crate) trait PageRead {
    /// Runs `f` on the contents of a page.
    fn read<R>(&mut self, key: PageKey, f: impl FnOnce(&[u8]) -> R) -> Result<R>;
}

impl PageRead for Pager {
    fn read<R>(&mut self, key: PageKey, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
        Pager::read(self, key, f)
    }
}

pub(crate) struct DataFile {
    pub file: File,
    pub path: PathBuf,
    /// Written since the last fsync.
    pub unsynced: bool,
}

pub(crate) struct Pager {
    files: Vec<DataFile>,
    frames: IdMap<PageKey, Frame>,
    /// Unpinned frames by their `lru_key`. The first entry whose frame was not used
    /// since it was put in the list is the next eviction victim.
    lru: BTreeMap<u64, PageKey>,
    /// The last tick handed out; advanced under the shared lock too.
    clock: AtomicU64,
    capacity: usize,
    /// The most pages one transaction may change (at most [`MAX_LOGGED_PAGES`]).
    pub max_tx_pages: usize,
    /// Before-images (and dirty flags) of the pages the open transaction changed.
    undo: Option<IdMap<PageKey, (Page, bool)>>,
    /// Commits so far (in this process).
    version: u64,
    /// Older images of pages: `(until, image)` is the page as of every version below
    /// `until`, back to the previous entry's `until`. Entries are in `until` order.
    history: IdMap<PageKey, Vec<(u64, Page)>>,
    /// Registered snapshot versions, with the number of snapshots at each. Behind its own
    /// lock, so that snapshots begin and end holding the pager shared.
    snapshots: Mutex<BTreeMap<u64, usize>>,
    wal: File,
    wal_path: PathBuf,
    wal_len: u64,
    /// The log holds records that were not fsynced yet (`SyncPolicy::OsBuffered`).
    wal_unsynced: bool,
    /// Set when a failed log write could not be undone; the store then refuses writes.
    pub poisoned: Option<String>,
    /// Pages written to data files so far: a page read from one while this was unchanged
    /// is still its current image (see [`Pager::load_read`]).
    disk_writes: u64,
}

/// The error for a transaction that wants to change more than `pages` pages.
fn too_large(pages: usize) -> Error {
    let mib = pages as f64 * PAGE_SIZE as f64 / (1 << 20) as f64;
    Error::TransactionTooLarge(format!(
        "the transaction would change more than {pages} pages ({mib:.1} MiB) of persistent \
         storage, its size cap; split the work into smaller transactions, or raise the \
         database's maxTransactionBytes"
    ))
}

/// Records a use of `f` on the cache's `clock`. A page used among the last eighth of the
/// cache's accesses is recent enough: taking a new tick again would cost more than the
/// order is worth.
fn touch(clock: &AtomicU64, capacity: usize, f: &Frame) {
    let now = clock.load(Ordering::Relaxed);
    let used = f.used.load(Ordering::Relaxed);
    if used == 0 || now.saturating_sub(used) >= (capacity / 8) as u64 {
        f.used.fetch_max(clock.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
    }
}

/// Writes page `key` to its data file `df`.
fn write_page(df: &mut DataFile, key: PageKey, data: &[u8]) -> Result<()> {
    df.file
        .seek(SeekFrom::Start(key.page * PAGE_SIZE as u64))
        .and_then(|_| df.file.write_all(data))
        .map_err(io(&df.path, "writing"))?;
    df.unsynced = true;
    Ok(())
}

/// Reads from `file` at `offset`, without using (or moving, on Unix) its position, so
/// that threads can read the same file at once.
#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, offset)
}

#[cfg(windows)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, buf, offset)
}

#[cfg(not(any(unix, windows)))]
fn read_at(mut file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    // No positional reads here: platforms without them have no threads to race.
    file.seek(SeekFrom::Start(offset))?;
    std::io::Read::read(&mut file, buf)
}

fn io(path: &std::path::Path, what: &str) -> impl FnOnce(std::io::Error) -> Error {
    let ctx = format!("{what} {}", path.display());
    move |e| Error::io(ctx, e)
}

impl Pager {
    pub fn new(
        files: Vec<DataFile>,
        wal: File,
        wal_path: PathBuf,
        wal_len: u64,
        cache_bytes: u64,
        max_tx_pages: usize,
    ) -> Pager {
        Pager {
            files,
            frames: IdMap::default(),
            lru: BTreeMap::new(),
            clock: AtomicU64::new(0),
            capacity: ((cache_bytes / PAGE_SIZE as u64) as usize).max(16),
            max_tx_pages: max_tx_pages.clamp(1, MAX_LOGGED_PAGES),
            undo: None,
            version: 0,
            history: IdMap::default(),
            snapshots: Mutex::new(BTreeMap::new()),
            wal,
            wal_path,
            wal_len,
            wal_unsynced: false,
            poisoned: None,
            disk_writes: 0,
        }
    }

    pub fn wal_len(&self) -> u64 {
        self.wal_len
    }

    pub fn cached_pages(&self) -> usize {
        self.frames.len()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    // ---- disk -----------------------------------------------------------------------

    /// Reads page `key` from its data file. The read is positional, so readers holding
    /// the cache shared can make it (see [`Pager::load_read`]).
    pub fn read_disk(&self, key: PageKey) -> Result<Page> {
        let df = &self.files[key.file as usize];
        let start = key.page.checked_mul(PAGE_SIZE as u64).ok_or_else(|| {
            // From a damaged link.
            Error::Storage(format!(
                "page {} of {} cannot be",
                key.page,
                df.path.display()
            ))
        })?;
        let mut buf = vec![0u8; PAGE_SIZE].into_boxed_slice();
        let mut filled = 0;
        while filled < PAGE_SIZE {
            match read_at(&df.file, &mut buf[filled..], start + filled as u64) {
                Ok(0) => break, // past the end of the file: the rest reads as zeros
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(io(&df.path, "reading")(e)),
            }
        }
        Ok(buf)
    }

    /// Pages written to data files so far.
    pub fn disk_writes(&self) -> u64 {
        self.disk_writes
    }

    /// Writes a page straight to its data file. The log must already hold it.
    pub fn write_disk(&mut self, key: PageKey, data: &[u8]) -> Result<()> {
        self.before_disk_write()?;
        write_page(&mut self.files[key.file as usize], key, data)
    }

    /// Makes the log durable before a page reaches a data file, and counts the write.
    fn before_disk_write(&mut self) -> Result<()> {
        self.disk_writes += 1;
        if self.wal_unsynced {
            self.wal
                .sync_data()
                .map_err(io(&self.wal_path, "syncing"))?;
            self.wal_unsynced = false;
        }
        Ok(())
    }

    pub fn sync_files(&mut self) -> Result<()> {
        for df in &mut self.files {
            if df.unsynced {
                df.file.sync_all().map_err(io(&df.path, "syncing"))?;
                df.unsynced = false;
            }
        }
        Ok(())
    }

    // ---- cache ----------------------------------------------------------------------

    /// A new tick, later than every tick handed out before.
    fn next_tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Records a use of `f`.
    fn touch(&self, f: &Frame) {
        touch(&self.clock, self.capacity, f);
    }

    /// Evicts least recently used unpinned frames until at most `limit` remain.
    fn evict_to(&mut self, limit: usize) -> Result<()> {
        while self.frames.len() > limit {
            // Only unpinned frames are in the LRU list; with none left, the cache grows.
            let Some((&tick, &victim)) = self.lru.iter().next() else {
                break;
            };
            let frame = self.frames.get_mut(&victim).expect("frames in the LRU list are cached");
            let used = *frame.used.get_mut();
            if used != tick {
                // Used under the shared lock since it was put in the list: move it to
                // its place. Every other entry's tick is later than `tick`, so an entry
                // that has not moved is the least recently used frame.
                self.lru.remove(&tick);
                frame.lru_key = used;
                self.lru.insert(used, victim);
                continue;
            }
            if frame.dirty {
                self.before_disk_write()?;
                let frame = &self.frames[&victim];
                write_page(&mut self.files[victim.file as usize], victim, &frame.data)?;
            }
            self.lru.remove(&tick);
            self.frames.remove(&victim);
        }
        Ok(())
    }

    /// Brings page `key` into the cache (if it is not there) and records the use.
    pub fn load(&mut self, key: PageKey) -> Result<()> {
        self.load_read(key, None)
    }

    /// [`load`](Self::load), given the page as read from its data file while
    /// [`disk_writes`](Self::disk_writes) was `.1`, which is used unless a page has been
    /// written to a data file since. Allocate the image with memory accounting exempted
    /// (see [`crate::accounting::exempt`]), as the cache's pages are.
    pub fn load_read(&mut self, key: PageKey, read: Option<(Page, u64)>) -> Result<()> {
        self.load_frame(key, read).map(|_| ())
    }

    /// [`load_read`](Self::load_read), returning the page's frame.
    fn load_frame(&mut self, key: PageKey, read: Option<(Page, u64)>) -> Result<&Frame> {
        // The cache is shared by every query: not the memory of the one that fills it.
        let read = crate::accounting::exempt(|| {
            read.filter(|(_, writes)| *writes == self.disk_writes && !self.frames.contains_key(&key))
                .map(|(page, _)| page)
        });
        if !self.frames.contains_key(&key) {
            crate::accounting::exempt(|| -> Result<()> {
                self.evict_to(self.capacity - 1)?;
                let data = match read {
                    Some(page) => page,
                    None => self.read_disk(key)?,
                };
                self.frames.insert(
                    key,
                    Frame {
                        data,
                        dirty: false,
                        pinned: false,
                        lru_key: 0,
                        used: AtomicU64::new(0),
                    },
                );
                Ok(())
            })?;
        }
        let f = self.frames.get_mut(&key).expect("loaded above");
        touch(&self.clock, self.capacity, f);
        let used = *f.used.get_mut();
        if !f.pinned && used != f.lru_key {
            if f.lru_key != 0 {
                self.lru.remove(&f.lru_key);
            }
            f.lru_key = used;
            self.lru.insert(used, key);
        }
        Ok(f)
    }

    /// Runs `f` on the current contents of a page (including the open transaction's
    /// changes).
    pub fn read<R>(&mut self, key: PageKey, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
        Ok(f(&self.load_frame(key, None)?.data))
    }

    /// The image of page `key` as of version `at` that differs from the cached page: the
    /// one in `history`, or the open transaction's before-image.
    fn image_at(&self, key: PageKey, at: u64) -> Option<&[u8]> {
        self.history
            .get(&key)
            .and_then(|h| h.iter().find(|(until, _)| *until > at))
            .map(|(_, img)| &img[..])
            .or_else(|| self.undo.as_ref()?.get(&key).map(|(img, _)| &img[..]))
    }

    /// The contents of page `key` as of version `at` (`None` = the current contents), if
    /// they can be read without loading the page: for a cache hit, under the shared lock.
    pub fn cached(&self, key: PageKey, at: Option<u64>) -> Option<&[u8]> {
        if let Some(img) = at.and_then(|at| self.image_at(key, at)) {
            return Some(img);
        }
        let f = self.frames.get(&key)?;
        self.touch(f);
        Some(&f.data)
    }

    /// Pages in data file `file`, counting pages so far only in the cache or history.
    pub fn file_pages(&self, file: u8) -> Result<u64> {
        let df = &self.files[file as usize];
        let len = df.file.metadata().map_err(io(&df.path, "reading the size of"))?.len();
        let cached = self
            .frames
            .keys()
            .chain(self.history.keys())
            .filter(|k| k.file == file)
            .map(|k| k.page + 1)
            .max()
            .unwrap_or(0);
        Ok(len.div_ceil(PAGE_SIZE as u64).max(cached))
    }

    /// Copies page `key` as of version `at` (a registered snapshot) into `out`, without
    /// bringing it into the cache, so a backup does not push out the working set.
    pub fn copy_page_at(&mut self, key: PageKey, at: u64, out: &mut [u8]) -> Result<()> {
        let img = self
            .image_at(key, at)
            .or_else(|| self.frames.get(&key).map(|f| &f.data[..]));
        match img {
            Some(img) => out.copy_from_slice(img),
            None => out.copy_from_slice(&self.read_disk(key)?),
        }
        Ok(())
    }

    // ---- versions ---------------------------------------------------------------------

    /// Registers a snapshot of the last committed state; returns its version. Holding
    /// the pager shared is enough: commits, which make versions, hold it exclusively.
    pub fn register(&self) -> u64 {
        *self.snapshots().entry(self.version).or_default() += 1;
        self.version
    }

    /// Ends a snapshot taken with [`register`](Self::register). Returns whether page
    /// images may now be dropped, with [`prune_history`](Self::prune_history): only when
    /// the oldest snapshot ended, as images are dropped once it no longer needs them.
    pub fn unregister(&self, version: u64) -> bool {
        let mut snapshots = self.snapshots();
        let before = snapshots.keys().next().copied();
        if let Some(n) = snapshots.get_mut(&version) {
            *n -= 1;
            if *n == 0 {
                snapshots.remove(&version);
            }
        }
        snapshots.keys().next().copied() != before && !self.history.is_empty()
    }

    /// Drops the page images no registered snapshot needs.
    pub fn prune_history(&mut self) {
        let oldest = self.snapshots().keys().next().copied();
        match oldest {
            None => self.history.clear(),
            // A snapshot at `oldest` needs the entries with `until > oldest`.
            Some(oldest) => self.history.retain(|_, h| {
                h.retain(|(until, _)| *until > oldest);
                !h.is_empty()
            }),
        }
    }

    fn snapshots(&self) -> std::sync::MutexGuard<'_, BTreeMap<u64, usize>> {
        self.snapshots.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Page images kept for snapshots.
    #[cfg(test)]
    pub fn history_pages(&self) -> usize {
        self.history.values().map(Vec::len).sum()
    }

    /// The page, for writing. Inside a transaction the page is pinned and its
    /// before-image saved on first write; a page beyond the transaction's size cap fails
    /// with [`Error::TransactionTooLarge`] and changes nothing.
    pub fn write(&mut self, key: PageKey) -> Result<&mut [u8]> {
        if let Some(undo) = &self.undo
            && undo.len() >= self.max_tx_pages
            && !undo.contains_key(&key)
        {
            return Err(too_large(self.max_tx_pages));
        }
        self.load(key)?;
        let f = self.frames.get_mut(&key).expect("loaded above");
        if let Some(undo) = &mut self.undo
            && !f.pinned
        {
            undo.insert(key, (f.data.clone(), f.dirty));
            f.pinned = true;
            self.lru.remove(&f.lru_key);
            f.lru_key = 0;
        }
        f.dirty = true;
        Ok(&mut f.data)
    }

    fn unpin(&mut self, key: PageKey) {
        let tick = self.next_tick();
        if let Some(f) = self.frames.get_mut(&key) {
            f.pinned = false;
            *f.used.get_mut() = tick;
            f.lru_key = tick;
            self.lru.insert(tick, key);
        }
    }

    // ---- transactions -----------------------------------------------------------------

    pub fn begin(&mut self) {
        self.undo = Some(IdMap::default());
    }

    pub fn rollback(&mut self) {
        let Some(undo) = self.undo.take() else { return };
        for (key, (img, dirty)) in undo {
            if let Some(f) = self.frames.get_mut(&key) {
                f.data = img;
                f.dirty = dirty;
            }
            self.unpin(key);
        }
        self.shrink();
    }

    /// After a transaction larger than the cache, gives the extra memory back. A failed
    /// write-back keeps the page cached, so it is retried on a later eviction.
    fn shrink(&mut self) {
        let _ = self.evict_to(self.capacity);
    }

    /// Whether the open transaction changed any page.
    pub fn changed(&self) -> bool {
        self.undo.as_ref().is_some_and(|u| !u.is_empty())
    }

    /// Appends one log record — `header` (supplied by the store) followed by the
    /// after-image of every page the transaction changed — and ends the transaction.
    /// On error the pages are rolled back.
    pub fn commit(&mut self, header: &[u8], sync: bool) -> Result<()> {
        let mut keys: Vec<PageKey> = self
            .undo
            .as_ref()
            .map(|u| u.keys().copied().collect())
            .unwrap_or_default();
        keys.sort_unstable();

        // The record is built behind room for its header, which is filled in last.
        let mut frame = Vec::with_capacity(FRAME_HEADER + header.len() + 8 + keys.len() * (9 + PAGE_SIZE));
        frame.resize(FRAME_HEADER, 0);
        frame.extend_from_slice(header);
        frame.extend_from_slice(&(keys.len() as u64).to_le_bytes());
        for k in &keys {
            frame.push(k.file);
            frame.extend_from_slice(&k.page.to_le_bytes());
            frame.extend_from_slice(&self.frames[k].data);
        }
        if !frame_in_place(&mut frame) {
            self.rollback();
            return Err(Error::TransactionTooLarge(
                "the transaction is too large for one log record; split the work into smaller transactions".into(),
            ));
        }

        let start = self.wal_len;
        let written = self
            .wal
            .seek(SeekFrom::Start(start))
            .and_then(|_| self.wal.write_all(&frame))
            .and_then(|_| if sync { self.wal.sync_data() } else { Ok(()) });
        match written {
            Ok(()) => {
                self.wal_len += frame.len() as u64;
                self.wal_unsynced |= !sync;
                self.version += 1;
                let undo = self.undo.take().unwrap_or_default();
                if !self.snapshots().is_empty() {
                    // Registered snapshots still read the replaced images.
                    for (k, (img, _)) in undo {
                        self.history.entry(k).or_default().push((self.version, img));
                    }
                }
                for k in keys {
                    self.unpin(k);
                }
                self.shrink();
                Ok(())
            }
            Err(err) => {
                let undone = self.wal.set_len(start).and_then(|_| self.wal.sync_data());
                if let Err(undo_err) = undone {
                    self.poisoned = Some(format!("{err}; then {undo_err}"));
                }
                self.rollback();
                Err(Error::io("writing the redo log", err))
            }
        }
    }

    // ---- checkpoints ------------------------------------------------------------------

    /// Writes every dirty page to its data file and fsyncs the files. Must not be called
    /// while a transaction is open.
    pub fn flush_all(&mut self) -> Result<()> {
        let mut dirty: Vec<PageKey> = self
            .frames
            .iter()
            .filter(|(_, f)| f.dirty && !f.pinned)
            .map(|(k, _)| *k)
            .collect();
        dirty.sort_unstable();
        for k in dirty {
            self.before_disk_write()?;
            let f = self.frames.get_mut(&k).expect("listed above");
            write_page(&mut self.files[k.file as usize], k, &f.data)?;
            f.dirty = false;
        }
        self.sync_files()
    }

    /// Empties the log down to a fresh header. A crash in between leaves an empty or
    /// header-only log, which opens as an empty log.
    pub fn reset_wal(&mut self) -> Result<()> {
        self.wal
            .set_len(0)
            .and_then(|_| self.wal.seek(SeekFrom::Start(0)))
            .and_then(|_| self.wal.write_all(WAL_MAGIC))
            .and_then(|_| self.wal.sync_all())
            .map_err(io(&self.wal_path, "resetting"))?;
        self.wal_len = WAL_MAGIC.len() as u64;
        self.wal_unsynced = false;
        Ok(())
    }

    pub fn set_wal_len(&mut self, len: u64) {
        self.wal_len = len;
    }

    /// Makes buffered log records durable (used on close with `SyncPolicy::OsBuffered`).
    pub fn sync_wal(&mut self) -> Result<()> {
        if self.wal_unsynced {
            self.wal
                .sync_data()
                .map_err(io(&self.wal_path, "syncing"))?;
            self.wal_unsynced = false;
        }
        Ok(())
    }
}

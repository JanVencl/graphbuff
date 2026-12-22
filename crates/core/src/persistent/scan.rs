//! Batched scans, the shared page cache and its locking, and adjacency walks.

use std::cell::UnsafeCell;
use std::sync::Mutex;

use pager::Page;

use super::*;

/// Keys read from an index per lock of the page cache during a scan.
pub(super) const SCAN_BATCH: usize = 512;

/// A scan that reads in batches. Each batch holds the page cache (shared, see
/// [`PageReader`]) only while `fill` runs, so the caller may make other reads between
/// items.
pub(super) struct Batched<'a, T, F> {
    pub(super) pager: &'a Shared,
    /// The snapshot version read, if any (see [`PageReader`]).
    pub(super) at: Option<u64>,
    /// Appends the next batch to the buffer; returns whether more batches may follow.
    pub(super) fill: F,
    pub(super) buf: Vec<T>,
    pub(super) pos: usize,
    pub(super) more: bool,
}

impl<'a, T, F> Batched<'a, T, F> {
    pub(super) fn new(pager: &'a Shared, at: Option<u64>, fill: F) -> Self {
        Batched {
            pager,
            at,
            fill,
            buf: Vec::new(),
            pos: 0,
            more: true,
        }
    }
}

impl<T: Copy, F: FnMut(&mut PageReader, &mut Vec<T>) -> Result<bool>> Iterator for Batched<'_, T, F> {
    type Item = Result<T>;

    fn next(&mut self) -> Option<Result<T>> {
        loop {
            if let Some(&id) = self.buf.get(self.pos) {
                self.pos += 1;
                return Some(Ok(id));
            }
            if !self.more {
                return None;
            }
            self.buf.clear();
            self.pos = 0;
            let mut p = PageReader::new(self.pager, self.at);
            match (self.fill)(&mut p, &mut self.buf) {
                Ok(more) => self.more = more,
                Err(e) => {
                    self.more = false;
                    return Some(Err(e));
                }
            }
        }
    }
}

/// Reader lock stripes of a [`Shared`] cache.
const STRIPES: usize = 16;

/// One stripe of the lock, on a cache line of its own so readers on different stripes do
/// not contend.
#[repr(align(128))]
struct Stripe(RwLock<()>);

thread_local! {
    /// The stripe this thread's readers lock.
    static STRIPE: usize = {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        NEXT.fetch_add(1, Ordering::Relaxed) % STRIPES
    };
}

/// The page cache of a store, shared with its snapshots.
///
/// The pager is guarded by a striped reader-writer lock: a reader holds one stripe
/// shared ([`Shared::shared`], used by [`PageReader`]), so cache hits of concurrent
/// queries proceed in parallel without contending on one lock word; exclusive access
/// ([`Shared::exclusive`]) holds every stripe. It is taken to load a missing page (which
/// may evict another), by the writer, and for commits, checkpoints and backups.
pub(super) struct Shared {
    stripes: [Stripe; STRIPES],
    pager: UnsafeCell<Pager>,
    /// Snapshot readers waiting for the lock.
    pub(super) waiting: AtomicUsize,
    /// Pages readers read from their data files on a miss, to be cached together: each
    /// with the pager's [`Pager::disk_writes`] when it was read.
    pub(super) missed: Mutex<Vec<(PageKey, Page, u64)>>,
}

// SAFETY: the pager is only reached through `SharedGuard` (with a stripe held shared,
// so no `ExclusiveGuard` exists) or `ExclusiveGuard` (with every stripe held
// exclusively, so no other guard exists); `Pager` is `Send + Sync`.
unsafe impl Sync for Shared {}
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<Pager>();
};

impl Shared {
    pub(super) fn new(pager: Pager) -> Shared {
        Shared {
            stripes: std::array::from_fn(|_| Stripe(RwLock::new(()))),
            pager: UnsafeCell::new(pager),
            waiting: AtomicUsize::new(0),
            missed: Mutex::new(Vec::new()),
        }
    }

    /// The pager, held exclusively.
    pub(super) fn exclusive(&self) -> ExclusiveGuard<'_> {
        // Stripes are always locked in order, so two exclusive lockers cannot deadlock.
        let guards = self.stripes.each_ref().map(|s| s.0.write().unwrap_or_else(|e| e.into_inner()));
        ExclusiveGuard { shared: self, guards }
    }

    /// The pager, held shared.
    pub(super) fn shared(&self) -> SharedGuard<'_> {
        let s = &self.stripes[STRIPE.with(|s| *s)].0;
        SharedGuard {
            shared: self,
            _guard: s.read().unwrap_or_else(|e| e.into_inner()),
        }
    }

    /// Locks for the writer, first yielding once if snapshot readers are waiting: the
    /// lock is not fair, and a writer that locks once per change would otherwise keep it
    /// from them for a whole transaction.
    pub(super) fn lock_for_write(&self) -> ExclusiveGuard<'_> {
        if self.waiting.load(Ordering::Relaxed) > 0 {
            std::thread::yield_now();
        }
        self.exclusive()
    }

    /// The pager held shared for a reader at `at`, counted while it waits if it reads a
    /// snapshot (only then: the count is shared by every reader).
    fn shared_for(&self, at: Option<u64>) -> SharedGuard<'_> {
        let s = &self.stripes[STRIPE.with(|s| *s)].0;
        let guard = match s.try_read() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => self.waited(at, || s.read().unwrap_or_else(|e| e.into_inner())),
        };
        SharedGuard { shared: self, _guard: guard }
    }

    /// Keeps `page`, read from its data file after `writes` disk writes, to be cached;
    /// returns whether enough pages wait to cache them now. A batch is an eighth of the
    /// cache, at most 256 pages (2 MiB): the pages wait beside the cache, and each batch
    /// costs every reader one wait for the exclusive lock.
    fn missed(&self, key: PageKey, page: Page, writes: u64, capacity: usize) -> bool {
        let mut missed = self.missed.lock().unwrap_or_else(|e| e.into_inner());
        crate::accounting::exempt(|| missed.push((key, page, writes)));
        missed.len() >= (capacity / 8).clamp(1, 256)
    }

    /// Caches the pages readers read on a miss, but not those a write to a data file may
    /// have made out of date.
    pub(super) fn cache_missed(&self, p: &mut Pager) -> Result<()> {
        let missed = std::mem::take(&mut *self.missed.lock().unwrap_or_else(|e| e.into_inner()));
        crate::accounting::exempt(|| {
            for (key, page, writes) in missed {
                p.load_read(key, Some((page, writes)))?;
            }
            Ok(())
        })
    }

    /// Runs `lock` counted as a waiting snapshot reader if `at` is set.
    fn waited<G>(&self, at: Option<u64>, lock: impl FnOnce() -> G) -> G {
        if at.is_none() {
            return lock();
        }
        self.waiting.fetch_add(1, Ordering::Relaxed);
        let g = lock();
        self.waiting.fetch_sub(1, Ordering::Relaxed);
        g
    }
}

/// The pager of a [`Shared`] cache, held shared.
pub(super) struct SharedGuard<'a> {
    shared: &'a Shared,
    _guard: RwLockReadGuard<'a, ()>,
}

impl std::ops::Deref for SharedGuard<'_> {
    type Target = Pager;

    fn deref(&self) -> &Pager {
        // SAFETY: a stripe is held shared, so nothing holds the pager exclusively.
        unsafe { &*self.shared.pager.get() }
    }
}

/// The pager of a [`Shared`] cache, held exclusively.
pub(super) struct ExclusiveGuard<'a> {
    shared: &'a Shared,
    guards: [RwLockWriteGuard<'a, ()>; STRIPES],
}

impl<'a> ExclusiveGuard<'a> {
    /// Goes back to holding the pager shared, with no moment in between in which another
    /// thread could hold it exclusively.
    pub(super) fn downgrade(self) -> SharedGuard<'a> {
        let i = STRIPE.with(|s| *s);
        let ExclusiveGuard { shared, guards } = self;
        let mut own = None;
        for (j, g) in guards.into_iter().enumerate() {
            if j == i {
                own = Some(RwLockWriteGuard::downgrade(g));
            }
        }
        SharedGuard {
            shared,
            _guard: own.expect("every stripe is held"),
        }
    }
}

impl std::ops::Deref for ExclusiveGuard<'_> {
    type Target = Pager;

    fn deref(&self) -> &Pager {
        // SAFETY: every stripe is held exclusively, so no other guard exists.
        unsafe { &*self.shared.pager.get() }
    }
}

impl std::ops::DerefMut for ExclusiveGuard<'_> {
    fn deref_mut(&mut self) -> &mut Pager {
        // SAFETY: as for `deref`; `&mut self` keeps this the only reference.
        unsafe { &mut *self.shared.pager.get() }
    }
}

/// Reads pages of a [`Shared`] cache as of version `at` (`None` = the current state,
/// including the open transaction's changes), holding the cache shared until dropped.
///
/// A cache hit is read under the shared lock. So is a miss: the page's data file holds
/// its current image (a change not yet written to it keeps the page cached), and while
/// the lock is held shared, nothing can cache the page or write to a data file. The page
/// is read from the file and kept to be cached later, with other misses: caching needs
/// the lock exclusively, which stalls every reader, so it is taken once per batch of
/// misses rather than once per miss. Reads made at a version stay consistent across the
/// release: a page a commit changes in between keeps its old image for registered
/// snapshots, and the current state only changes under the store's writer, which is not
/// reading at the same time.
pub(super) struct PageReader<'a> {
    shared: &'a Shared,
    at: Option<u64>,
    guard: Option<SharedGuard<'a>>,
}

impl<'a> PageReader<'a> {
    pub(super) fn new(shared: &'a Shared, at: Option<u64>) -> PageReader<'a> {
        PageReader { shared, at, guard: None }
    }
}

impl PageRead for PageReader<'_> {
    fn read<R>(&mut self, key: PageKey, f: impl FnOnce(&[u8]) -> R) -> Result<R> {
        let (shared, at) = (self.shared, self.at);
        let guard = self
            .guard
            .take()
            .unwrap_or_else(|| shared.shared_for(at));
        if let Some(b) = guard.cached(key, at) {
            let r = f(b);
            self.guard = Some(guard);
            return Ok(r);
        }
        let writes = guard.disk_writes();
        let page = crate::accounting::exempt(|| guard.read_disk(key))?;
        let r = f(&page);
        if !shared.missed(key, page, writes, guard.capacity()) {
            self.guard = Some(guard);
            return Ok(r);
        }
        drop(guard);
        let mut w = shared.waited(at, || shared.exclusive());
        shared.cache_missed(&mut w)?;
        self.guard = Some(w.downgrade());
        Ok(r)
    }
}

/// Live record ids of a record file, one page per batch.
pub(super) fn record_scan(file: u8, size: usize, count: u64) -> impl FnMut(&mut PageReader, &mut Vec<u64>) -> Result<bool> {
    let per = (PAGE_SIZE / size) as u64;
    let mut page = 0u64;
    move |p, out| {
        if page * per >= count {
            return Ok(false);
        }
        p.read(PageKey { file, page }, |b| {
            for slot in 0..per {
                let id = page * per + slot;
                if id >= count {
                    break;
                }
                if b[slot as usize * size] & 1 == 1 {
                    out.push(id);
                }
            }
        })?;
        page += 1;
        Ok(page * per < count)
    }
}

/// Relationship record pages read per lock of the page cache by [`rel_record_scan`].
const REL_PAGES_PER_BATCH: u64 = 16;

/// Live relationships with their ends and type token, in id order, a few pages per batch.
pub(super) fn rel_record_scan(count: u64) -> impl FnMut(&mut PageReader, &mut Vec<crate::RelRecord>) -> Result<bool> {
    let per = (PAGE_SIZE / REL_REC) as u64;
    let mut page = 0u64;
    move |p, out| {
        for _ in 0..REL_PAGES_PER_BATCH {
            if page * per >= count {
                return Ok(false);
            }
            p.read(PageKey { file: RELS, page }, |b| {
                for slot in 0..per {
                    let id = page * per + slot;
                    if id >= count {
                        break;
                    }
                    let at = slot as usize * REL_REC;
                    if let Some(rec) = RelRec::decode(&b[at..at + REL_REC]) {
                        out.push(crate::RelRecord {
                            rel: RelId(id),
                            start: NodeId(rec.start),
                            end: NodeId(rec.end),
                            rel_type: rec.rel_type,
                        });
                    }
                }
            })?;
            page += 1;
        }
        Ok(page * per < count)
    }
}

/// Nodes carrying a label, in id order, from the label index.
pub(super) fn label_scan(root: u64, label: Token) -> impl FnMut(&mut PageReader, &mut Vec<u64>) -> Result<bool> {
    let mut cursor = btree::Cursor::new(root, &label.to_be_bytes());
    move |p, out| {
        cursor.next_batch(p, SCAN_BATCH, |k| out.push(label_key_node(k)))?;
        Ok(!cursor.done())
    }
}

/// Relationship records read per lock of the page cache during an expansion.
pub(super) const EXPAND_BATCH: usize = 256;

/// The relationships of `node` in `dir` whose type is in `wanted` (`None` = any), read by
/// walking its adjacency lists a batch at a time: all outgoing lists (one per matching
/// group of a dense node), then the incoming ones. With [`Direction::Both`] a self-loop
/// is reported once, as outgoing.
pub(super) fn adjacency_walk(
    m: &Meta,
    node: NodeId,
    dir: Direction,
    wanted: Option<Vec<Token>>,
) -> impl FnMut(&mut PageReader, &mut Vec<Expansion>) -> Result<bool> + '_ {
    let want_out = matches!(dir, Direction::Outgoing | Direction::Both);
    let mut lists: Option<std::vec::IntoIter<(u64, bool)>> = None;
    let mut outgoing = true;
    let mut link = 0u64;
    // Links followed on the current list, to detect a cycle in a corrupt file.
    let mut walked = 0u64;
    move |p, out| {
        let mut r = Rd { p, m };
        if lists.is_none() {
            let Some(n) = r.node(node)? else {
                return Ok(false);
            };
            lists = Some(r.lists(&n, dir, &wanted)?.into_iter());
        }
        let mut steps = 0;
        loop {
            if link == 0 {
                match lists.as_mut().and_then(Iterator::next) {
                    Some((head, o)) => {
                        (link, outgoing, walked) = (head, o, 0);
                        continue;
                    }
                    None => return Ok(false),
                }
            }
            if steps == EXPAND_BATCH {
                return Ok(true);
            }
            walked += 1;
            if walked > m.rel_count {
                return Err(corrupt("adjacency list has a cycle"));
            }
            steps += 1;
            let rec = r.live_rel(link)?;
            let rel = RelId(link - 1);
            link = if outgoing { rec.next_out } else { rec.next_in };
            if !outgoing && want_out && rec.start == rec.end {
                continue; // self-loop already reported as outgoing
            }
            if wanted.as_ref().is_none_or(|t| t.contains(&rec.rel_type)) {
                let other = if outgoing { rec.end } else { rec.start };
                out.push(Expansion {
                    rel,
                    other: NodeId(other),
                });
            }
        }
    }
}

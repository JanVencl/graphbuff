//! Batched scans, the shared page cache and its locking, and adjacency walks.

use super::*;

/// Keys read from an index per lock of the page cache during a scan.
pub(super) const SCAN_BATCH: usize = 512;

/// A scan that reads in batches. Each batch locks the page cache only while `fill` runs,
/// so the caller may make other reads (which lock it too) between items.
pub(super) struct Batched<'a, T, F> {
    pub(super) pager: &'a Shared,
    /// The snapshot version read, if any (see [`Pager::read_at`]).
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

impl<T: Copy, F: FnMut(&mut Pager, &mut Vec<T>) -> Result<bool>> Iterator for Batched<'_, T, F> {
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
            let mut p = lock_at(self.pager, self.at);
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

/// The page cache of a store, shared with its snapshots.
pub(super) struct Shared {
    pub(super) pager: Mutex<Pager>,
    /// Snapshot readers waiting for the lock.
    pub(super) waiting: AtomicUsize,
}

impl Shared {
    pub(super) fn lock(&self) -> LockResult<MutexGuard<'_, Pager>> {
        self.pager.lock()
    }

    /// Locks for the writer, first yielding once if snapshot readers are waiting: the
    /// lock is not fair, and a writer that locks once per change would otherwise keep it
    /// from them for a whole transaction.
    pub(super) fn lock_for_write(&self) -> MutexGuard<'_, Pager> {
        if self.waiting.load(Ordering::Relaxed) > 0 {
            std::thread::yield_now();
        }
        self.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The pager, locked, reading at version `at` (see [`Pager::read_at`]) until unlocked.
pub(super) struct AtGuard<'a>(MutexGuard<'a, Pager>);

pub(super) fn lock_at(pager: &Shared, at: Option<u64>) -> AtGuard<'_> {
    let mut g = if at.is_some() {
        pager.waiting.fetch_add(1, Ordering::Relaxed);
        let g = pager.lock();
        pager.waiting.fetch_sub(1, Ordering::Relaxed);
        g
    } else {
        pager.lock()
    }
    .unwrap_or_else(|e| e.into_inner());
    g.read_at = at;
    AtGuard(g)
}

impl Drop for AtGuard<'_> {
    fn drop(&mut self) {
        self.0.read_at = None;
    }
}

impl std::ops::Deref for AtGuard<'_> {
    type Target = Pager;

    fn deref(&self) -> &Pager {
        &self.0
    }
}

impl std::ops::DerefMut for AtGuard<'_> {
    fn deref_mut(&mut self) -> &mut Pager {
        &mut self.0
    }
}

/// Live record ids of a record file, one page per batch.
pub(super) fn record_scan(file: u8, size: usize, count: u64) -> impl FnMut(&mut Pager, &mut Vec<u64>) -> Result<bool> {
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

/// Nodes carrying a label, in id order, from the label index.
pub(super) fn label_scan(root: u64, label: Token) -> impl FnMut(&mut Pager, &mut Vec<u64>) -> Result<bool> {
    let mut cursor = btree::Cursor::new(root, &label.to_be_bytes());
    let mut keys = Vec::new();
    move |p, out| {
        keys.clear();
        cursor.next_batch(p, SCAN_BATCH, &mut keys)?;
        out.extend(keys.iter().map(|k| label_key_node(k)));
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
) -> impl FnMut(&mut Pager, &mut Vec<Expansion>) -> Result<bool> + '_ {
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

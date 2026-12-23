//! A disk B+tree of unique byte-string keys (a sorted set), stored in pages of the index
//! file.
//!
//! * Holds the label index and the property indexes; the entity id is part of the key.
//! * Leaves are linked left to right for prefix scans.
//! * Deletion does not rebalance, so leaves may become sparse or empty. Scans skip empty
//!   leaves; the space is reused by later inserts into the same range and released when the
//!   index is dropped.
//! * Lookups, scans, insertions and removals work on page bytes in place ([`NodeRef`]): one
//!   pass over the entry lengths finds the entries, then keys are binary-searched and
//!   returned as page slices. Only page splits and the consistency check decode a page into
//!   an owned [`Node`].
//!
//! ## Page layout
//!
//! ```text
//! leaf:     1 u8 | count u16 | next leaf u64 | (key len u16, key)*
//! internal: 2 u8 | count u16 | child0 u64    | (key len u16, key, child u64)*
//! ```
//!
//! In an internal node, key `i` is the smallest key reachable through child `i + 1`.

use std::cell::Cell;

use super::pager::{PAGE_SIZE, PageKey, PageRead, Pager};
use crate::{Error, Result};

pub(crate) const INDEX_FILE: u8 = 3;
/// Longest key the tree accepts. Callers shorten longer keys (see `value_key`).
pub(crate) const MAX_KEY: usize = 1024;
const HEADER: usize = 11;
/// The most entries a page can hold: each takes at least the two bytes of its key length.
/// More in a page's count is corruption.
const MAX_ENTRIES: usize = (PAGE_SIZE - HEADER) / 2;

/// No tree is as deep, with at least two children per node.
const MAX_DEPTH: usize = 64;

/// Page allocator of the index file, or of the file of the series. Page 0 is never used, so `0` means "no page".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PageAlloc {
    pub next: u64,
    /// Head of the list of free pages, linked through their first 8 bytes.
    pub free: u64,
}

impl Default for PageAlloc {
    fn default() -> Self {
        PageAlloc { next: 1, free: 0 }
    }
}

fn pk(page: u64) -> PageKey {
    PageKey {
        file: INDEX_FILE,
        page,
    }
}

fn corrupt(page: u64, what: &str) -> Error {
    Error::Storage(format!("index page {page} is corrupt: {what}"))
}

struct Node {
    leaf: bool,
    /// Next leaf (leaves only).
    next: u64,
    keys: Vec<Vec<u8>>,
    /// `keys.len() + 1` children (internal nodes only).
    children: Vec<u64>,
}

impl Node {
    fn leaf(keys: Vec<Vec<u8>>) -> Node {
        Node {
            leaf: true,
            next: 0,
            keys,
            children: Vec::new(),
        }
    }

    fn entry_size(&self, key: &[u8]) -> usize {
        2 + key.len() + if self.leaf { 0 } else { 8 }
    }

    fn size(&self) -> usize {
        HEADER + self.keys.iter().map(|k| self.entry_size(k)).sum::<usize>()
    }

    fn encode(&self, b: &mut [u8]) {
        debug_assert!(self.size() <= PAGE_SIZE);
        b.fill(0);
        b[0] = if self.leaf { 1 } else { 2 };
        b[1..3].copy_from_slice(&(self.keys.len() as u16).to_le_bytes());
        let first = if self.leaf {
            self.next
        } else {
            self.children[0]
        };
        b[3..11].copy_from_slice(&first.to_le_bytes());
        let mut pos = HEADER;
        for (i, k) in self.keys.iter().enumerate() {
            b[pos..pos + 2].copy_from_slice(&(k.len() as u16).to_le_bytes());
            pos += 2;
            b[pos..pos + k.len()].copy_from_slice(k);
            pos += k.len();
            if !self.leaf {
                b[pos..pos + 8].copy_from_slice(&self.children[i + 1].to_le_bytes());
                pos += 8;
            }
        }
    }

    /// Splits an overfull node by bytes. Returns the separator and the right half.
    fn split(&mut self) -> (Vec<u8>, Node) {
        let total: usize = self.keys.iter().map(|k| self.entry_size(k)).sum();
        let mut acc = 0;
        let mut m = 0;
        for (i, k) in self.keys.iter().enumerate() {
            acc += self.entry_size(k);
            if acc >= total / 2 {
                m = i;
                break;
            }
        }
        if self.leaf {
            let m = m.clamp(1, self.keys.len() - 1);
            let right_keys = self.keys.split_off(m);
            let sep = right_keys[0].clone();
            let mut right = Node::leaf(right_keys);
            right.next = self.next;
            (sep, right)
        } else {
            let m = m.clamp(1, self.keys.len() - 2);
            let right_keys = self.keys.split_off(m + 1);
            let sep = self.keys.pop().expect("m >= 1");
            let right_children = self.children.split_off(m + 1);
            (
                sep,
                Node {
                    leaf: false,
                    next: 0,
                    keys: right_keys,
                    children: right_children,
                },
            )
        }
    }
}

/// A tree page read in place: its header and where each of its entries starts.
struct NodeRef<'a> {
    b: &'a [u8],
    leaf: bool,
    /// The next leaf (leaves) or the first child (internal nodes).
    first: u64,
    /// The offset of each entry in `b`, then the end of the last entry.
    offs: &'a [u16],
}

impl<'a> NodeRef<'a> {
    /// Checks the layout of page `page` (contents `b`) and finds its entries, keeping
    /// their offsets in `offs`.
    fn parse(page: u64, b: &'a [u8], offs: &'a mut Vec<u16>) -> Result<NodeRef<'a>> {
        debug_assert!(b.len() <= u16::MAX as usize);
        let leaf = match b.first() {
            Some(1) => true,
            Some(2) => false,
            _ => return Err(corrupt(page, "unknown node kind")),
        };
        if b.len() < HEADER {
            return Err(corrupt(page, "entry past the end"));
        }
        let count = u16::from_le_bytes([b[1], b[2]]) as usize;
        let first = u64::from_le_bytes(b[3..HEADER].try_into().unwrap());
        if count > MAX_ENTRIES {
            return Err(corrupt(page, "entry past the end"));
        }
        let child = if leaf { 0 } else { 8 };
        let mut pos = HEADER;
        offs.clear();
        offs.reserve(count + 1);
        for _ in 0..count {
            let klen = b
                .get(pos..pos + 2)
                .map(|s| u16::from_le_bytes([s[0], s[1]]) as usize)
                .ok_or_else(|| corrupt(page, "entry past the end"))?;
            offs.push(pos as u16);
            pos += 2 + klen;
            if pos > b.len() {
                return Err(corrupt(page, "key past the end"));
            }
            pos += child;
            if pos > b.len() {
                return Err(corrupt(page, "child past the end"));
            }
        }
        offs.push(pos as u16);
        Ok(NodeRef { b, leaf, first, offs })
    }

    fn count(&self) -> usize {
        self.offs.len() - 1
    }

    /// The bytes the header and the entries take.
    fn used(&self) -> usize {
        self.offs[self.count()] as usize
    }

    /// The offset of entry `i` (`count()`: the end of the entries).
    fn offset(&self, i: usize) -> usize {
        self.offs[i] as usize
    }

    /// The key of the entry at offset `off`.
    fn key_at(&self, off: u16) -> &'a [u8] {
        let o = off as usize;
        let len = u16::from_le_bytes([self.b[o], self.b[o + 1]]) as usize;
        &self.b[o + 2..o + 2 + len]
    }

    fn key(&self, i: usize) -> &'a [u8] {
        self.key_at(self.offs[i])
    }

    /// Child `i` (`0..=count()`) of an internal node: the first, or the one after key
    /// `i - 1`, whose entry ends where entry `i` starts.
    fn child(&self, i: usize) -> u64 {
        if i == 0 {
            return self.first;
        }
        let end = self.offset(i);
        u64::from_le_bytes(self.b[end - 8..end].try_into().unwrap())
    }

    /// The number of keys `< key`: where `key` is or would go.
    fn lower_bound(&self, key: &[u8]) -> usize {
        self.offs[..self.count()].partition_point(|&o| self.key_at(o) < key)
    }

    /// The number of keys `<= key`: the child to descend into.
    fn upper_bound(&self, key: &[u8]) -> usize {
        self.offs[..self.count()].partition_point(|&o| self.key_at(o) <= key)
    }

    /// The position of `key`, or where it would go.
    fn search(&self, key: &[u8]) -> std::result::Result<usize, usize> {
        self.offs[..self.count()].binary_search_by(|&o| self.key_at(o).cmp(key))
    }

    fn to_node(&self) -> Node {
        let count = self.count();
        Node {
            leaf: self.leaf,
            next: if self.leaf { self.first } else { 0 },
            keys: (0..count).map(|i| self.key(i).to_vec()).collect(),
            children: if self.leaf {
                Vec::new()
            } else {
                (0..=count).map(|i| self.child(i)).collect()
            },
        }
    }
}

thread_local! {
    /// Kept between reads for the entry offsets of the page read (see [`read_node`]).
    static OFFSETS: Cell<Vec<u16>> = const { Cell::new(Vec::new()) };
}

/// Runs `f` on page `page`, read in place.
fn read_node<R>(p: &mut impl PageRead, page: u64, f: impl FnOnce(&NodeRef) -> R) -> Result<R> {
    // A read made by `f` finds the buffer taken and uses a new one.
    let mut offs = OFFSETS.take();
    let r = p.read(pk(page), |b| NodeRef::parse(page, b, &mut offs).map(|n| f(&n)));
    OFFSETS.set(offs);
    r?
}

/// Inserts an entry (`key`, followed by `child` in an internal node) at byte `at` of
/// page `b`, which holds `count` entries ending at byte `used`. The entry must fit.
fn put_entry(b: &mut [u8], at: usize, used: usize, count: usize, key: &[u8], child: Option<u64>) {
    let len = 2 + key.len() + if child.is_some() { 8 } else { 0 };
    debug_assert!(used + len <= PAGE_SIZE);
    b.copy_within(at..used, at + len);
    b[at..at + 2].copy_from_slice(&(key.len() as u16).to_le_bytes());
    b[at + 2..at + 2 + key.len()].copy_from_slice(key);
    if let Some(c) = child {
        b[at + 2 + key.len()..at + len].copy_from_slice(&c.to_le_bytes());
    }
    b[1..3].copy_from_slice(&((count + 1) as u16).to_le_bytes());
}

/// Removes the entry at bytes `start..end` of page `b`, which holds `count` entries
/// ending at byte `used`; the bytes freed at the end are zeroed.
fn cut_entry(b: &mut [u8], start: usize, end: usize, used: usize, count: usize) {
    b.copy_within(end..used, start);
    b[used - (end - start)..used].fill(0);
    b[1..3].copy_from_slice(&((count - 1) as u16).to_le_bytes());
}

fn read(p: &mut impl PageRead, page: u64) -> Result<Node> {
    read_node(p, page, |n| n.to_node())
}

fn write(p: &mut Pager, page: u64, n: &Node) -> Result<()> {
    n.encode(p.write(pk(page))?);
    Ok(())
}

fn alloc(p: &mut Pager, a: &mut PageAlloc) -> Result<u64> {
    alloc_in(INDEX_FILE, p, a)
}

fn release(p: &mut Pager, a: &mut PageAlloc, page: u64) -> Result<()> {
    release_in(INDEX_FILE, p, a, page)
}

/// A page of `file` that is not in use, by its allocator `a`.
pub(crate) fn alloc_in(file: u8, p: &mut Pager, a: &mut PageAlloc) -> Result<u64> {
    if a.free != 0 {
        let page = a.free;
        let next = free_next_in(file, p, page)?;
        if next >= a.next {
            return Err(Error::Storage(format!(
                "persistent store is corrupt: free page {page} of file {file} links to page {next}"
            )));
        }
        a.free = next;
        Ok(page)
    } else {
        let page = a.next;
        a.next += 1;
        Ok(page)
    }
}

/// Gives `page` of `file` back to its allocator `a`.
pub(crate) fn release_in(file: u8, p: &mut Pager, a: &mut PageAlloc, page: u64) -> Result<()> {
    let b = p.write(PageKey { file, page })?;
    b.fill(0);
    b[0..8].copy_from_slice(&a.free.to_le_bytes());
    a.free = page;
    Ok(())
}

/// What an insertion or a removal did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Change {
    /// The key was inserted (it was not in the tree), or removed (it was).
    pub changed: bool,
    /// Only if `changed`: another key in the tree starts with the prefix asked about.
    pub shared: bool,
}

/// What is known of the keys on one side of a key being inserted or removed: whether
/// the nearest one starts with the prefix asked about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    No,
    Yes,
    Unknown,
}

/// The prefix asked about on the way down to a leaf, and what the separators passed tell
/// of the keys before and after the subtree reached. Keys starting with the prefix are
/// contiguous, and the key changed is among them, so another one exists exactly when one
/// of its two neighbours starts with it.
struct Ask<'k> {
    prefix: &'k [u8],
    below: Side,
    above: Side,
    /// Found at the leaf; `None` when the neighbours do not tell.
    answer: Option<bool>,
}

impl<'k> Ask<'k> {
    fn new(prefix: &'k [u8]) -> Ask<'k> {
        // Nothing lies outside the root.
        Ask {
            prefix,
            below: Side::No,
            above: Side::No,
            answer: None,
        }
    }

    /// Narrows to child `i` of internal node `n`.
    fn descend(&mut self, n: &NodeRef, i: usize) {
        if i > 0 {
            // Every key before the child is below separator `i - 1`, which is at most the
            // key changed, so at least the prefix unless it is below it.
            self.below = if n.key(i - 1) < self.prefix {
                Side::No
            } else {
                Side::Unknown
            };
        }
        if i < n.count() {
            // Every key after the child is at least separator `i`, which is above the key
            // changed: past every key with the prefix unless it starts with it.
            self.above = if n.key(i).starts_with(self.prefix) {
                Side::Unknown
            } else {
                Side::No
            };
        }
    }

    /// Answers from the neighbours of the key in its leaf (`None` past the leaf's ends).
    fn at_leaf(&mut self, before: Option<&[u8]>, after: Option<&[u8]>) {
        let side = |k: Option<&[u8]>, outside: Side| match k {
            Some(k) if k.starts_with(self.prefix) => Side::Yes,
            Some(_) => Side::No,
            None => outside,
        };
        self.answer = match (side(before, self.below), side(after, self.above)) {
            (Side::Yes, _) | (_, Side::Yes) => Some(true),
            (Side::No, Side::No) => Some(false),
            _ => None,
        };
    }
}

/// Whether a key other than `except` starts with `prefix`.
fn has_other(p: &mut impl PageRead, root: u64, prefix: &[u8], except: &[u8]) -> Result<bool> {
    let mut cursor = Cursor::new(root, prefix);
    let mut found = false;
    // Keys are unique: of any two, one is not `except`.
    while !found && !cursor.done() {
        cursor.next_batch(p, 2, |k| found |= k != except)?;
    }
    Ok(found)
}

/// The answer to `ask` for `key` once it was inserted or removed.
fn answer(p: &mut Pager, root: u64, key: &[u8], ask: Option<Ask>) -> Result<bool> {
    match ask {
        None => Ok(false),
        Some(Ask { answer: Some(a), .. }) => Ok(a),
        Some(ask) => has_other(p, root, ask.prefix, key),
    }
}

/// Inserts `key`. Returns `false` if it was already present.
pub(crate) fn insert(p: &mut Pager, a: &mut PageAlloc, root: &mut u64, key: &[u8]) -> Result<bool> {
    Ok(insert_asking(p, a, root, key, None)?.changed)
}

/// Inserts `key`, and tells whether another key starts with its first `prefix` bytes.
pub(crate) fn insert_sharing(p: &mut Pager, a: &mut PageAlloc, root: &mut u64, key: &[u8], prefix: usize) -> Result<Change> {
    insert_asking(p, a, root, key, Some(&key[..prefix]))
}

fn insert_asking(p: &mut Pager, a: &mut PageAlloc, root: &mut u64, key: &[u8], prefix: Option<&[u8]>) -> Result<Change> {
    assert!(key.len() <= MAX_KEY, "index key too long");
    if *root == 0 {
        let page = alloc(p, a)?;
        write(p, page, &Node::leaf(vec![key.to_vec()]))?;
        *root = page;
        return Ok(Change {
            changed: true,
            shared: false,
        });
    }
    let mut ask = prefix.map(Ask::new);
    let (inserted, split) = insert_into(p, a, *root, key, &mut ask)?;
    if let Some((sep, right)) = split {
        let page = alloc(p, a)?;
        let new_root = Node {
            leaf: false,
            next: 0,
            keys: vec![sep],
            children: vec![*root, right],
        };
        write(p, page, &new_root)?;
        *root = page;
    }
    if !inserted {
        return Ok(Change {
            changed: false,
            shared: false,
        });
    }
    Ok(Change {
        changed: true,
        shared: answer(p, *root, key, ask)?,
    })
}

type Split = Option<(Vec<u8>, u64)>;

/// Where an insertion or removal goes on in a page.
enum Step {
    /// Into child `.1`, child number `.0` of an internal node.
    Child(usize, u64),
    /// In this leaf: whether the key is there, and the bytes `start..end` of its entry
    /// (`start == end` where it would go). The page holds `count` entries ending at byte
    /// `used`.
    Leaf {
        found: bool,
        start: usize,
        end: usize,
        used: usize,
        count: usize,
    },
}

/// Finds where `key` is or would go in page `page`, narrowing `ask` on the way.
fn step(p: &mut impl PageRead, page: u64, key: &[u8], ask: &mut Option<Ask>, removing: bool) -> Result<Step> {
    read_node(p, page, |n| {
        if !n.leaf {
            let i = n.upper_bound(key);
            if let Some(ask) = ask {
                ask.descend(n, i);
            }
            return Step::Child(i, n.child(i));
        }
        let (found, i) = match n.search(key) {
            Ok(i) => (true, i),
            Err(i) => (false, i),
        };
        // The key's neighbours once it is inserted, or once it is removed.
        if let Some(ask) = ask
            && found == removing
        {
            let after = if found { i + 1 } else { i };
            ask.at_leaf(i.checked_sub(1).map(|j| n.key(j)), (after < n.count()).then(|| n.key(after)));
        }
        Step::Leaf {
            found,
            start: n.offset(i),
            end: if found { n.offset(i + 1) } else { n.offset(i) },
            used: n.used(),
            count: n.count(),
        }
    })
}

fn insert_into(p: &mut Pager, a: &mut PageAlloc, page: u64, key: &[u8], ask: &mut Option<Ask>) -> Result<(bool, Split)> {
    let mut n = match step(p, page, key, ask, false)? {
        Step::Leaf { found: true, .. } => return Ok((false, None)),
        Step::Leaf {
            start, used, count, ..
        } => {
            if used + 2 + key.len() <= PAGE_SIZE {
                put_entry(p.write(pk(page))?, start, used, count, key, None);
                return Ok((true, None));
            }
            let mut n = read(p, page)?;
            let i = n.keys.partition_point(|k| k.as_slice() < key);
            n.keys.insert(i, key.to_vec());
            n
        }
        Step::Child(i, child) => {
            let (inserted, split) = insert_into(p, a, child, key, ask)?;
            let Some((sep, right)) = split else {
                return Ok((inserted, None));
            };
            let (at, used, count) = read_node(p, page, |n| (n.offset(i), n.used(), n.count()))?;
            if used + 2 + sep.len() + 8 <= PAGE_SIZE {
                put_entry(p.write(pk(page))?, at, used, count, &sep, Some(right));
                return Ok((true, None));
            }
            let mut n = read(p, page)?;
            n.keys.insert(i, sep);
            n.children.insert(i + 1, right);
            n
        }
    };
    let (sep, mut right) = n.split();
    let right_page = alloc(p, a)?;
    if n.leaf {
        right.next = n.next;
        n.next = right_page;
    }
    write(p, page, &n)?;
    write(p, right_page, &right)?;
    Ok((true, Some((sep, right_page))))
}

/// Builds a new tree from `keys`, which must be strictly ascending, filling pages left
/// to right (bulk import). Returns the root, `0` for no keys.
pub(crate) fn build(p: &mut Pager, a: &mut PageAlloc, keys: impl IntoIterator<Item = Vec<u8>>) -> Result<u64> {
    // Leaves: each is written once the next one's page is known, for the link.
    let mut level: Vec<(Vec<u8>, u64)> = Vec::new();
    let mut leaf = Node::leaf(Vec::new());
    let mut size = HEADER;
    let mut page = 0;
    for key in keys {
        assert!(key.len() <= MAX_KEY, "index key too long");
        debug_assert!(leaf.keys.last().is_none_or(|k| *k < key), "keys out of order");
        if page == 0 {
            page = alloc(p, a)?;
        } else if size + 2 + key.len() > PAGE_SIZE {
            let next = alloc(p, a)?;
            leaf.next = next;
            write(p, page, &leaf)?;
            level.push((std::mem::take(&mut leaf.keys)[0].clone(), page));
            leaf.next = 0;
            size = HEADER;
            page = next;
        }
        size += 2 + key.len();
        leaf.keys.push(key);
    }
    if page == 0 {
        return Ok(0);
    }
    write(p, page, &leaf)?;
    level.push((leaf.keys.swap_remove(0), page));

    // Internal levels, until one node is left. A node's first child adds no key.
    while level.len() > 1 {
        let mut groups: Vec<Vec<(Vec<u8>, u64)>> = Vec::new();
        let mut cur: Vec<(Vec<u8>, u64)> = Vec::new();
        let mut size = HEADER;
        for child in level {
            let entry = 2 + child.0.len() + 8;
            if !cur.is_empty() && size + entry > PAGE_SIZE {
                groups.push(std::mem::take(&mut cur));
                size = HEADER;
            }
            if !cur.is_empty() {
                size += entry;
            }
            cur.push(child);
        }
        groups.push(cur);
        // A last node with a single child has no key: give it one from its neighbour.
        if groups.len() > 1 && groups[groups.len() - 1].len() == 1 {
            let n = groups.len();
            let moved = groups[n - 2].pop().expect("a full node has children");
            groups[n - 1].insert(0, moved);
        }
        let mut next = Vec::with_capacity(groups.len());
        for g in groups {
            let mut it = g.into_iter();
            let (first_key, first_child) = it.next().expect("groups are not empty");
            let mut node = Node {
                leaf: false,
                next: 0,
                keys: Vec::new(),
                children: vec![first_child],
            };
            for (k, c) in it {
                node.keys.push(k);
                node.children.push(c);
            }
            let page = alloc(p, a)?;
            write(p, page, &node)?;
            next.push((first_key, page));
        }
        level = next;
    }
    Ok(level[0].1)
}

/// Removes `key`. Returns `false` if it was not present.
pub(crate) fn remove(p: &mut Pager, root: u64, key: &[u8]) -> Result<bool> {
    Ok(remove_asking(p, root, key, None)?.changed)
}

/// Removes `key`, and tells whether another key starts with its first `prefix` bytes.
pub(crate) fn remove_sharing(p: &mut Pager, root: u64, key: &[u8], prefix: usize) -> Result<Change> {
    remove_asking(p, root, key, Some(&key[..prefix]))
}

fn remove_asking(p: &mut Pager, root: u64, key: &[u8], prefix: Option<&[u8]>) -> Result<Change> {
    let unchanged = Change {
        changed: false,
        shared: false,
    };
    let mut page = root;
    if page == 0 {
        return Ok(unchanged);
    }
    let mut ask = prefix.map(Ask::new);
    loop {
        match step(p, page, key, &mut ask, true)? {
            Step::Child(_, child) => page = child,
            Step::Leaf { found: false, .. } => return Ok(unchanged),
            Step::Leaf {
                start,
                end,
                used,
                count,
                ..
            } => {
                cut_entry(p.write(pk(page))?, start, end, used, count);
                return Ok(Change {
                    changed: true,
                    shared: answer(p, root, key, ask)?,
                });
            }
        }
    }
}

/// The largest key.
pub(crate) fn last(p: &mut impl PageRead, root: u64) -> Result<Option<Vec<u8>>> {
    last_below(p, root, 0)
}

fn last_below(p: &mut impl PageRead, page: u64, depth: usize) -> Result<Option<Vec<u8>>> {
    if depth > MAX_DEPTH {
        return Err(corrupt(page, "the tree is too deep"));
    }
    let below = read_node(p, page, |n| match n.leaf {
        true => Err(n.count().checked_sub(1).map(|i| n.key(i).to_vec())),
        false => Ok((0..=n.count()).map(|i| n.child(i)).collect::<Vec<_>>()),
    })?;
    let children = match below {
        Ok(children) => children,
        Err(key) => return Ok(key),
    };
    // Leaves can be empty.
    for child in children.into_iter().rev() {
        if let Some(key) = last_below(p, child, depth + 1)? {
            return Ok(Some(key));
        }
    }
    Ok(None)
}

/// The smallest byte string greater than every string starting with `prefix`, or `None`
/// if there is none (the prefix is empty or all `0xFF`).
pub(crate) fn successor(prefix: &[u8]) -> Option<Vec<u8>> {
    let mut v = prefix.to_vec();
    while let Some(last) = v.last_mut() {
        if *last == 0xFF {
            v.pop();
        } else {
            *last += 1;
            return Some(v);
        }
    }
    None
}

/// A resumable scan of the keys in `start..end`, in ascending order.
///
/// The cursor holds no borrow of the pager, so a caller can read a batch, release the
/// page cache, and continue later. The tree must not be modified while a cursor is
/// in use (stores guarantee this: scans borrow the store immutably).
pub(crate) struct Cursor {
    root: u64,
    start: Vec<u8>,
    /// Exclusive upper end; `None` = to the last key.
    end: Option<Vec<u8>>,
    /// Current leaf (`0` before the first batch).
    leaf: u64,
    /// Next position in `leaf`.
    idx: usize,
    done: bool,
}

impl Cursor {
    /// The keys starting with `prefix`.
    pub fn new(root: u64, prefix: &[u8]) -> Cursor {
        Cursor::range(root, prefix.to_vec(), successor(prefix))
    }

    /// The keys `k` with `start <= k < end`.
    pub fn range(root: u64, start: Vec<u8>, end: Option<Vec<u8>>) -> Cursor {
        Cursor {
            root,
            start,
            end,
            leaf: 0,
            idx: 0,
            done: root == 0,
        }
    }

    /// Whether every matching key has been returned.
    pub fn done(&self) -> bool {
        self.done
    }

    /// Calls `f` on up to `max` further matching keys.
    pub fn next_batch(&mut self, p: &mut impl PageRead, max: usize, mut f: impl FnMut(&[u8])) -> Result<()> {
        if self.done || max == 0 {
            return Ok(());
        }
        if self.leaf == 0 {
            let mut page = self.root;
            let start = self.start.as_slice();
            loop {
                let down = read_node(p, page, |n| {
                    if n.leaf {
                        Err(n.lower_bound(start))
                    } else {
                        Ok(n.child(n.upper_bound(start)))
                    }
                })?;
                match down {
                    Ok(child) => page = child,
                    Err(idx) => {
                        self.idx = idx;
                        break;
                    }
                }
            }
            self.leaf = page;
        }
        let mut taken = 0;
        loop {
            let (leaf, start, end) = (self.leaf, self.start.as_slice(), self.end.as_deref());
            let idx = &mut self.idx;
            let read = read_node(p, leaf, |n| {
                if !n.leaf {
                    return Err(corrupt(leaf, "a leaf link leads to an internal node"));
                }
                while *idx < n.count() {
                    let k = n.key(*idx);
                    if end.is_some_and(|e| k >= e) {
                        return Ok(Batch::End);
                    }
                    *idx += 1;
                    if k >= start {
                        f(k);
                        taken += 1;
                        if taken == max {
                            return Ok(Batch::Full);
                        }
                    }
                }
                Ok(Batch::Next(n.first))
            })??;
            match read {
                Batch::Full => return Ok(()),
                Batch::End | Batch::Next(0) => {
                    self.done = true;
                    return Ok(());
                }
                Batch::Next(next) => {
                    self.leaf = next;
                    self.idx = 0;
                }
            }
        }
    }
}

/// How a batch of [`Cursor::next_batch`] stopped in a leaf.
enum Batch {
    /// At a key past the end of the range.
    End,
    /// With as many keys as asked for.
    Full,
    /// At the end of the leaf; the next leaf follows (`0`: none).
    Next(u64),
}

/// Calls `f` for every key starting with `prefix`, in ascending order.
pub(crate) fn scan_prefix(p: &mut impl PageRead, root: u64, prefix: &[u8], f: impl FnMut(&[u8])) -> Result<()> {
    scan_range(p, root, prefix, successor(prefix).as_deref(), f)
}

/// Calls `f` for every key `k` with `start <= k < end` (`end` `None` = no upper end).
pub(crate) fn scan_range(
    p: &mut impl PageRead,
    root: u64,
    start: &[u8],
    end: Option<&[u8]>,
    mut f: impl FnMut(&[u8]),
) -> Result<()> {
    let mut cursor = Cursor::range(root, start.to_vec(), end.map(<[u8]>::to_vec));
    while !cursor.done() {
        cursor.next_batch(p, usize::MAX, &mut f)?;
    }
    Ok(())
}

/// The decoded contents of one tree page, for the consistency check.
pub(crate) struct PageView {
    pub leaf: bool,
    /// Next leaf (leaves only).
    pub next: u64,
    pub keys: Vec<Vec<u8>>,
    /// `keys.len() + 1` children (internal nodes only).
    pub children: Vec<u64>,
}

/// Reads and decodes tree page `page`.
pub(crate) fn view(p: &mut impl PageRead, page: u64) -> Result<PageView> {
    let n = read(p, page)?;
    Ok(PageView {
        leaf: n.leaf,
        next: n.next,
        keys: n.keys,
        children: n.children,
    })
}

/// The next page on the free list of `file` after free page `page`.
pub(crate) fn free_next_in(file: u8, p: &mut impl PageRead, page: u64) -> Result<u64> {
    p.read(PageKey { file, page }, |b| {
        u64::from_le_bytes(b[0..8].try_into().unwrap())
    })
}

/// Releases every page of the tree.
pub(crate) fn destroy(p: &mut Pager, a: &mut PageAlloc, root: u64) -> Result<()> {
    if root == 0 {
        return Ok(());
    }
    destroy_below(p, a, root, 0)
}

fn destroy_below(p: &mut Pager, a: &mut PageAlloc, root: u64, depth: usize) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(corrupt(root, "the tree has a cycle"));
    }
    let children: Vec<u64> = read_node(p, root, |n| {
        if n.leaf {
            Vec::new()
        } else {
            (0..=n.count()).map(|i| n.child(i)).collect()
        }
    })?;
    for c in children {
        destroy_below(p, a, c, depth + 1)?;
    }
    release(p, a, root)
}

/// A B-tree page: `bytes`, zero-padded to a page as the pager reads it (see
/// [`crate::fuzzing`]).
#[cfg(feature = "fuzzing")]
pub(crate) fn fuzz_decode(bytes: &[u8]) {
    let mut page = vec![0; PAGE_SIZE];
    let n = bytes.len().min(PAGE_SIZE);
    page[..n].copy_from_slice(&bytes[..n]);
    let mut offs = Vec::new();
    let Ok(node) = NodeRef::parse(1, &page, &mut offs) else { return };
    let owned = node.to_node();
    let probes = owned.keys.iter().map(Vec::as_slice).chain([&[][..], &[0xFF; 4][..]]);
    for k in probes {
        let _ = (node.lower_bound(k), node.upper_bound(k), node.search(k));
    }
    if !node.leaf {
        for i in 0..=node.count() {
            node.child(i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::pager::DataFile;
    use super::*;
    use std::collections::BTreeSet;
    use std::fs::{self, OpenOptions};
    use std::path::PathBuf;

    struct Dir(PathBuf);

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A pager over empty files in a fresh directory, with room for every page.
    fn pager(name: &str) -> (Dir, Pager) {
        let d = std::env::temp_dir().join(format!("graphbuff-btree-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        let open = |path: PathBuf| {
            OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(path)
                .unwrap()
        };
        let files = (0..=INDEX_FILE)
            .map(|i| {
                let path = d.join(format!("data{i}"));
                DataFile {
                    file: open(path.clone()),
                    path,
                    unsynced: false,
                }
            })
            .collect();
        let wal_path = d.join("wal");
        let wal = open(wal_path.clone());
        (Dir(d), Pager::new(files, wal, wal_path, 0, 1 << 30, 1 << 20))
    }

    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    /// A value part: short ones from a few bytes (so that some are prefixes of others,
    /// and many are shared), now and then a long one, which splits pages sooner.
    fn value(r: &mut Rng) -> Vec<u8> {
        if r.below(8) == 0 {
            let mut v = vec![b'L'; 300 + r.below((MAX_KEY - 300 - 8) as u64) as usize];
            let last = v.len() - 1;
            v[last] = r.below(4) as u8;
            return v;
        }
        let len = r.below(4) as usize;
        (0..len).map(|_| [0x00, 0x01, b'a', 0xFF][r.below(4) as usize]).collect()
    }

    fn entry(r: &mut Rng) -> Vec<u8> {
        let mut k = value(r);
        k.extend_from_slice(&r.below(40).to_be_bytes());
        k
    }

    /// Whether `model` holds a key other than `key` starting with `prefix`.
    fn shared(model: &BTreeSet<Vec<u8>>, prefix: &[u8], key: &[u8]) -> bool {
        model
            .range(prefix.to_vec()..)
            .take_while(|k| k.starts_with(prefix))
            .any(|k| k != key)
    }

    /// Checks the tree's structure against its rules, and its keys against `model`.
    /// Returns the pages it uses.
    fn check(p: &mut Pager, root: u64, model: &BTreeSet<Vec<u8>>) -> Vec<u64> {
        fn walk(
            p: &mut Pager,
            page: u64,
            lo: Option<&[u8]>,
            hi: Option<&[u8]>,
            depth: usize,
            leaves: &mut Vec<(u64, usize)>,
            pages: &mut Vec<u64>,
        ) {
            pages.push(page);
            let v = view(p, page).unwrap();
            assert!(v.keys.windows(2).all(|w| w[0] < w[1]), "page {page}: keys out of order");
            for k in &v.keys {
                assert!(lo.is_none_or(|lo| k.as_slice() >= lo), "page {page}: key below its range");
                assert!(hi.is_none_or(|hi| k.as_slice() < hi), "page {page}: key above its range");
            }
            if v.leaf {
                leaves.push((page, depth));
                return;
            }
            assert_eq!(v.children.len(), v.keys.len() + 1);
            for (i, &c) in v.children.iter().enumerate() {
                let lo = if i == 0 { lo } else { Some(v.keys[i - 1].as_slice()) };
                let hi = v.keys.get(i).map(Vec::as_slice).or(hi);
                walk(p, c, lo, hi, depth + 1, leaves, pages);
            }
        }
        let mut keys = Vec::new();
        scan_prefix(p, root, &[], |k| keys.push(k.to_vec())).unwrap();
        assert!(keys.iter().eq(model.iter()), "the tree's keys differ from the model's");
        let mut pages = Vec::new();
        if root == 0 {
            return pages;
        }
        let mut leaves = Vec::new();
        walk(p, root, None, None, 0, &mut leaves, &mut pages);
        assert!(leaves.iter().all(|l| l.1 == leaves[0].1), "leaves at different depths");
        let mut linked = vec![leaves[0].0];
        loop {
            let next = view(p, *linked.last().unwrap()).unwrap().next;
            if next == 0 {
                break;
            }
            linked.push(next);
        }
        assert!(linked.iter().eq(leaves.iter().map(|l| &l.0)), "the leaf links skip or repeat a leaf");
        pages
    }

    /// Scans `start..end` with a cursor, in batches of random sizes.
    fn cursor_scan(p: &mut Pager, r: &mut Rng, root: u64, start: &[u8], end: Option<&[u8]>) -> Vec<Vec<u8>> {
        let mut c = Cursor::range(root, start.to_vec(), end.map(<[u8]>::to_vec));
        let mut out = Vec::new();
        while !c.done() {
            let max = 1 + r.below(7) as usize;
            let before = out.len();
            c.next_batch(p, max, |k| out.push(k.to_vec())).unwrap();
            assert!(out.len() - before == max || c.done(), "a short batch before the end");
        }
        out
    }

    /// Random insertions, removals and scans, against a `BTreeSet`.
    fn run(name: &str, seed: u64, built: usize, ops: usize) {
        let (_dir, mut p) = pager(name);
        let mut r = Rng(seed);
        let mut a = PageAlloc::default();
        let mut model = BTreeSet::new();
        while model.len() < built {
            model.insert(entry(&mut r));
        }
        let mut root = build(&mut p, &mut a, model.iter().cloned()).unwrap();
        check(&mut p, root, &model);
        for op in 0..ops {
            // Removals win now and then, so that leaves empty out and the tree shrinks.
            let removing = r.below(100) < if (op / 2000) % 2 == 0 { 35 } else { 65 };
            let key = if removing && !model.is_empty() && r.below(3) > 0 {
                let i = r.below(model.len() as u64) as usize;
                model.iter().nth(i).unwrap().clone()
            } else {
                entry(&mut r)
            };
            let prefix = key.len() - 8;
            if removing {
                let c = remove_sharing(&mut p, root, &key, prefix).unwrap();
                assert_eq!(c.changed, model.remove(&key), "removing {key:?}");
                if c.changed {
                    assert_eq!(c.shared, shared(&model, &key[..prefix], &key), "removing {key:?}");
                }
            } else {
                let c = insert_sharing(&mut p, &mut a, &mut root, &key, prefix).unwrap();
                assert_eq!(c.changed, model.insert(key.clone()), "inserting {key:?}");
                if c.changed {
                    assert_eq!(c.shared, shared(&model, &key[..prefix], &key), "inserting {key:?}");
                }
            }
            if op % 97 == 0 {
                let prefix = value(&mut r);
                let want: Vec<_> = model.iter().filter(|k| k.starts_with(&prefix)).cloned().collect();
                let end = successor(&prefix);
                assert_eq!(cursor_scan(&mut p, &mut r, root, &prefix, end.as_deref()), want);
                let mut got = Vec::new();
                scan_prefix(&mut p, root, &prefix, |k| got.push(k.to_vec())).unwrap();
                assert_eq!(got, want);
                let (x, y) = (entry(&mut r), entry(&mut r));
                let (lo, hi) = if x <= y { (x, y) } else { (y, x) };
                let want: Vec<_> = model.range(lo.clone()..hi.clone()).cloned().collect();
                let mut got = Vec::new();
                scan_range(&mut p, root, &lo, Some(&hi), |k| got.push(k.to_vec())).unwrap();
                assert_eq!(got, want);
                assert_eq!(cursor_scan(&mut p, &mut r, root, &lo, Some(&hi)), want);
            }
            if op % 1000 == 999 {
                check(&mut p, root, &model);
            }
        }
        let pages = check(&mut p, root, &model);

        // Dropping the tree frees every page it used, and only those.
        let mut free = Vec::new();
        destroy(&mut p, &mut a, root).unwrap();
        let mut page = a.free;
        while page != 0 {
            free.push(page);
            page = free_next_in(INDEX_FILE, &mut p, page).unwrap();
        }
        free.sort_unstable();
        let mut used = pages;
        used.sort_unstable();
        assert_eq!(free, used);
    }

    #[test]
    fn matches_a_model() {
        run("model", 0x9E37_79B9_7F4A_7C15, 0, 12_000);
    }

    #[test]
    fn matches_a_model_after_a_bulk_build() {
        run("built", 0x2545_F491_4F6C_DD1D, 3_000, 8_000);
    }

    #[test]
    fn plain_insert_and_remove() {
        let (_dir, mut p) = pager("plain");
        let mut a = PageAlloc::default();
        let mut root = 0;
        assert!(!remove(&mut p, root, b"a").unwrap());
        // Ascending fixed-size keys, as the label index has: many full leaves.
        let key = |i: u64| [7u32.to_be_bytes().as_slice(), &i.to_be_bytes()].concat();
        for i in 0..20_000 {
            assert!(insert(&mut p, &mut a, &mut root, &key(i)).unwrap());
        }
        assert!(!insert(&mut p, &mut a, &mut root, &key(5)).unwrap());
        for i in (0..20_000).step_by(3) {
            assert!(remove(&mut p, root, &key(i)).unwrap());
        }
        assert!(!remove(&mut p, root, &key(3)).unwrap());
        let model: BTreeSet<_> = (0..20_000).filter(|i| i % 3 != 0).map(key).collect();
        check(&mut p, root, &model);
    }

    #[test]
    fn rejects_corrupt_pages() {
        let parse = |b: &[u8]| {
            let mut page = vec![0; PAGE_SIZE];
            page[..b.len()].copy_from_slice(b);
            let mut offs = Vec::new();
            NodeRef::parse(9, &page, &mut offs).map(|n| n.to_node().keys).map_err(|e| e.to_string())
        };
        assert!(parse(&[3]).unwrap_err().contains("unknown node kind"));
        // A leaf of two keys, "ab" and "c".
        let leaf = [&[1u8, 2, 0][..], &[0; 8], &[2, 0, b'a', b'b', 1, 0, b'c']].concat();
        assert_eq!(parse(&leaf).unwrap(), vec![b"ab".to_vec(), b"c".to_vec()]);
        let mut long = leaf.clone();
        long[HEADER] = 0xFF;
        long[HEADER + 1] = 0xFF;
        assert!(parse(&long).unwrap_err().contains("key past the end"));
        let mut many = leaf.clone();
        many[1] = 0xFF;
        many[2] = 0xFF;
        assert!(parse(&many).unwrap_err().contains("entry past the end"));
        // An internal node whose last key runs to the end leaves no room for its child.
        let mut internal = vec![2u8, 1, 0];
        internal.extend_from_slice(&[0; 8]);
        let klen = PAGE_SIZE - HEADER - 2;
        internal.extend_from_slice(&(klen as u16).to_le_bytes());
        internal.resize(PAGE_SIZE, 0);
        assert!(parse(&internal).unwrap_err().contains("child past the end"));
    }
}

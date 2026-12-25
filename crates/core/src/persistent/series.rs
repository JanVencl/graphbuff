//! Long series, kept outside the blob of their node or relationship, in `series.db`.
//!
//! * A series that takes more than [`INLINE_BYTES`] is cut into chunks, which fill pages of
//!   its own. The blob holds a [`LongSeries`] in the place of the value: what the series is,
//!   and where its pages are.
//! * All pages but the last (the *tail*) are *closed*: full, or nearly so. The blob lists up
//!   to [`LISTED`] of them; more are the keys of a B+tree in `index.db`, in time order.
//! * Later points go to the tail, so adding some changes the page of the blob, the tail and
//!   any new page. A closed page is entered in the list or tree once, when it is full.
//! * Late points change the pages that they fall into. A closed page that overflows is split
//!   into two halves.
//! * A range of times is read from the pages that overlap it.
//! * Removing a range frees the pages wholly inside it. What the two at its ends keep is put
//!   together.
//!
//! ## Page layout
//!
//! ```text
//! crc u32 | length u16 | chunks u16 | points u32 | the chunks, as in a series stored inline
//! ```
//!
//! The checksum covers all that follows it, up to the end of the chunks. A free page holds the
//! number of the next one in its first 8 bytes.

use std::ops::Range;

use super::*;
use crate::interrupt;
use crate::series::append::{appended, cut};
use crate::series::merge::Points;
use crate::series::{CHUNK_POINTS, Chunk};
use crate::store::{Appended, Outline, SeriesOutline};
use crate::tz::Tz;
use crate::{Entity, Series};

#[cfg(test)]
mod tests;

/// Series that take more bytes than this are kept in pages of their own: half a page, so that
/// the first page of each is at least half full.
pub(super) const INLINE_BYTES: usize = 4096;
/// Series with more columns stay in the blob: in a page, one point of them must fit.
const MAX_COLUMNS: usize = 256;
/// The most closed pages that the blob lists.
const LISTED: usize = 8;
const HEADER: usize = 12;
const ROOM: usize = PAGE_SIZE - HEADER;
/// Fewer points than this are not worth another chunk at the end of a page.
const MIN_CHUNK: usize = 32;
/// The tag of a [`LongSeries`] among the values of a blob (see [`Encoder::value`]).
const TAG: u8 = 14;

/// A property as a blob holds it.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Stored {
    Value(Value),
    Long(Box<LongSeries>),
}

impl Stored {
    /// The value, but for a long series.
    pub(super) fn value(&self) -> Option<&Value> {
        match self {
            Stored::Value(v) => Some(v),
            Stored::Long(_) => None,
        }
    }

    /// What [`GraphStore::outlines`] gives.
    pub(super) fn outline(self) -> Outline {
        match self {
            Stored::Value(v) => v.into(),
            Stored::Long(s) => Outline::Series(SeriesOutline {
                names: s.names,
                zone: s.zone,
                points: s.points as usize,
                ends: Some((s.first, s.tail.last)),
            }),
        }
    }

    /// The number of points, if it is a series.
    fn points(&self) -> usize {
        match self {
            Stored::Value(v) => v.points(),
            Stored::Long(s) => s.points as usize,
        }
    }

    pub(super) fn encode(&self, e: &mut Encoder) -> Result<()> {
        match self {
            Stored::Value(v) => e.checked_value(v),
            Stored::Long(s) => {
                e.u8(TAG);
                let start = e.buf.len();
                e.u32(0);
                s.encode(e);
                let len = (e.buf.len() - start - 4) as u32;
                e.buf[start..start + 4].copy_from_slice(&len.to_le_bytes());
                Ok(())
            }
        }
    }

    pub(super) fn decode(d: &mut Decoder) -> Result<Stored> {
        if !d.skip_tag(TAG) {
            return Ok(Stored::Value(d.value()?));
        }
        d.u32()?;
        Ok(Stored::Long(Box::new(LongSeries::decode(d)?)))
    }

    /// Reads past a stored property.
    pub(super) fn skip(d: &mut Decoder) -> Result<()> {
        if !d.skip_tag(TAG) {
            return d.skip_value();
        }
        let len = d.u32()?;
        d.bytes(len as usize).map(drop)
    }
}

/// A page of a series, and the times of its first and last point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PageRef {
    last: i64,
    first: i64,
    pub(super) page: u64,
}

/// Bytes that sort like the time.
fn time_key(t: i64) -> [u8; 8] {
    (t as u64 ^ (1 << 63)).to_be_bytes()
}

impl PageRef {
    /// The key of a closed page in the tree. Pages do not overlap, so it sorts by time, and
    /// the first page at or after a time is the first key from its [`time_key`].
    fn key(&self) -> Vec<u8> {
        [
            time_key(self.last),
            time_key(self.first),
            self.page.to_be_bytes(),
        ]
        .concat()
    }

    pub(super) fn of_key(key: &[u8]) -> Result<PageRef> {
        let key: &[u8; 24] = key
            .try_into()
            .map_err(|_| corrupt("a series has a page entry of another length"))?;
        let word = |i: usize| u64::from_be_bytes(key[i..i + 8].try_into().unwrap());
        let time = |i: usize| (word(i) ^ (1 << 63)) as i64;
        PageRef {
            last: time(0),
            first: time(8),
            page: word(16),
        }
        .checked()
    }

    fn checked(self) -> Result<PageRef> {
        match self.first <= self.last && self.page != 0 {
            true => Ok(self),
            false => Err(corrupt("a series has a page entry that cannot be")),
        }
    }

    fn encode(&self, e: &mut Encoder) {
        e.u64(self.last as u64);
        e.u64(self.first as u64);
        e.u64(self.page);
    }

    fn decode(d: &mut Decoder) -> Result<PageRef> {
        let (last, first, page) = (d.u64()? as i64, d.u64()? as i64, d.u64()?);
        PageRef { last, first, page }.checked()
    }
}

/// The pages of a series before the tail, in time order.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Closed {
    Listed(Vec<PageRef>),
    /// The root of a tree of their [keys](PageRef::key).
    Tree(u64),
}

/// A series in pages of its own.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct LongSeries {
    names: Arc<[Arc<str>]>,
    zone: Option<Tz>,
    points: u64,
    first: i64,
    /// The last page, which gets the points after all others.
    tail: PageRef,
    pub(super) closed: Closed,
}

impl LongSeries {
    fn encode(&self, e: &mut Encoder) {
        e.series_head(&self.names, self.zone);
        e.u64(self.points);
        e.u64(self.first as u64);
        self.tail.encode(e);
        match &self.closed {
            Closed::Listed(pages) => {
                e.u8(pages.len() as u8);
                pages.iter().for_each(|p| p.encode(e));
            }
            Closed::Tree(root) => {
                e.u8(u8::MAX);
                e.u64(*root);
            }
        }
    }

    fn decode(d: &mut Decoder) -> Result<LongSeries> {
        let (names, zone) = d.series_head()?;
        let (points, first) = (d.u64()?, d.u64()? as i64);
        let tail = PageRef::decode(d)?;
        let closed = match d.u8()? {
            u8::MAX => Closed::Tree(d.u64()?),
            n if usize::from(n) <= LISTED => {
                Closed::Listed((0..n).map(|_| PageRef::decode(d)).collect::<Result<_>>()?)
            }
            n => return Err(d.corrupt(format!("a series lists {n} pages"))),
        };
        if names.len() > MAX_COLUMNS
            || points == 0
            || first > tail.first
            || closed == Closed::Tree(0)
        {
            return Err(d.corrupt("a series in pages that cannot be"));
        }
        Ok(LongSeries {
            names,
            zone,
            points,
            first,
            tail,
            closed,
        })
    }

    fn has_columns_of(&self, points: &Series) -> bool {
        points.names().iter().all(|n| self.names.contains(n))
    }
}

/// Whether `s` goes to pages of its own.
fn is_long(s: &Series) -> bool {
    let columns = s.names().len();
    if columns > MAX_COLUMNS || s.len().saturating_mul((columns + 1) * 8) <= INLINE_BYTES {
        return false;
    }
    let mut e = Encoder::new();
    s.chunks().iter().any(|chunk| {
        e.chunk(chunk, columns);
        e.buf.len() > INLINE_BYTES
    })
}

/// The contents of a page.
#[derive(Clone, Debug, Default)]
struct Packed {
    /// The encoded chunks.
    bytes: Vec<u8>,
    chunks: u16,
    points: u32,
    first: i64,
    last: i64,
}

impl Packed {
    fn push(&mut self, chunk: &Chunk, encoded: &[u8]) {
        if self.chunks == 0 {
            self.first = chunk.first_time();
        }
        self.last = chunk.last_time();
        self.bytes.extend_from_slice(encoded);
        self.chunks += 1;
        self.points += chunk.len() as u32;
    }

    fn at(&self, page: u64) -> PageRef {
        PageRef {
            last: self.last,
            first: self.first,
            page,
        }
    }

    fn write(&self, page: &mut [u8]) {
        let end = HEADER + self.bytes.len();
        page.fill(0);
        page[4..6].copy_from_slice(&(self.bytes.len() as u16).to_le_bytes());
        page[6..8].copy_from_slice(&self.chunks.to_le_bytes());
        page[8..12].copy_from_slice(&self.points.to_le_bytes());
        page[HEADER..end].copy_from_slice(&self.bytes);
        let crc = crc32(&page[4..end]);
        page[..4].copy_from_slice(&crc.to_le_bytes());
    }
}

/// The points of `series` in pages, of which the first begins with what `start` holds.
fn pack(start: Packed, series: &Series) -> Result<Vec<Packed>> {
    let columns = series.names().len();
    let mut pages = Vec::new();
    let mut page = start;
    let mut at = 0;
    let mut e = Encoder::new();
    // The points of the last chunk that was encoded, and its bytes.
    let mut last: Option<(usize, usize)> = None;
    while at < series.len() {
        interrupt::check()?;
        let room = ROOM - page.bytes.len();
        let mut len = CHUNK_POINTS.min(series.len() - at);
        // A chunk that does not fit is tried again with fewer points, as many as should.
        loop {
            if let Some((points, bytes)) = last {
                let fits = points * room / bytes;
                if fits < len {
                    if page.chunks > 0 && fits < MIN_CHUNK {
                        pages.push(std::mem::take(&mut page));
                        break;
                    }
                    len = (fits * 15 / 16).max(1);
                }
            }
            let chunk = joined(series, at..at + len);
            e.buf.clear();
            e.chunk(&chunk, columns);
            last = Some((len, e.buf.len()));
            if e.buf.len() <= room {
                page.push(&chunk, &e.buf);
                at += len;
                break;
            }
        }
    }
    pages.push(page);
    Ok(pages)
}

/// Up to [`CHUNK_POINTS`] points of `series` as one chunk.
fn joined(series: &Series, range: Range<usize>) -> Arc<Chunk> {
    let part = series.slice(range);
    if let [chunk] = part.chunks() {
        return chunk.clone();
    }
    let same: Vec<usize> = (0..series.names().len()).collect();
    let mut points = Points::new(same.len());
    part.chunks()
        .iter()
        .for_each(|c| points.copy(c, 0..c.len(), &same));
    points.finish().remove(0)
}

/// A page as read: its chunks, and where in `bytes` each ends.
struct Unpacked {
    bytes: Vec<u8>,
    chunks: Vec<(Arc<Chunk>, usize)>,
}

/// Decodes the contents of page `number`, whose checksum matches its first `HEADER` bytes and
/// all of `bytes`, the chunks.
fn unpack(
    number: u64,
    header: &[u8],
    bytes: &[u8],
    columns: usize,
) -> Result<Vec<(Arc<Chunk>, usize)>> {
    let mut d = Decoder::numbered(bytes, "series page", number);
    let mut points = 0;
    let mut chunks: Vec<(Arc<Chunk>, usize)> = Vec::new();
    for _ in 0..u16::from_le_bytes([header[6], header[7]]) {
        let chunk = d.chunk(columns)?;
        if chunks
            .last()
            .is_some_and(|(c, _)| c.last_time() >= chunk.first_time())
        {
            return Err(d.corrupt("series times are not ascending"));
        }
        points += chunk.len();
        chunks.push((Arc::new(chunk), d.position()));
    }
    if chunks.is_empty() || !d.is_empty() || points != get32(header, 8) as usize {
        return Err(d.corrupt("it holds another number of points than it says"));
    }
    Ok(chunks)
}

impl<P: PageRead> Rd<'_, P> {
    /// The value of a stored property. Reads all of a long series.
    pub(super) fn load(&mut self, stored: Stored) -> Result<Value> {
        match stored {
            Stored::Value(v) => Ok(v),
            Stored::Long(s) => Ok(Value::from(self.series_between(&s, None, None)?)),
        }
    }

    /// The points of `s` from `from` (inclusive) up to `to` (exclusive), read from the pages
    /// that have some of them.
    pub(super) fn series_between(
        &mut self,
        s: &LongSeries,
        from: Option<i64>,
        to: Option<i64>,
    ) -> Result<Series> {
        let same: Vec<usize> = (0..s.names.len()).collect();
        let mut points = Points::new(same.len());
        for page in self.series_pages(s, from, to)? {
            interrupt::check()?;
            for (chunk, _) in &self.series_page(page, same.len())?.chunks {
                points.run(chunk, 0..chunk.len(), &same);
            }
        }
        let series = Series::from_chunks(s.names.clone(), s.zone, points.finish());
        if from.is_some() || to.is_some() {
            return Ok(series.slice(series.range(from, to)));
        }
        if series.len() as u64 != s.points || series.first_time() != Some(s.first) {
            return Err(corrupt(format!(
                "a series of {} points has {} in its pages",
                s.points,
                series.len()
            )));
        }
        Ok(series)
    }

    /// The points in the tail of `s`, or those in its first page if they are more (see
    /// [`GraphStore::series_excerpt`]).
    pub(super) fn series_excerpt(&mut self, s: &LongSeries) -> Result<Series> {
        let mut chunks = Vec::new();
        for page in [Some(s.tail), self.closed_page_for(s, s.first)?] {
            let Some(page) = page else { continue };
            let more = self.series_page(page, s.names.len())?.chunks;
            let points = |chunks: &[(Arc<Chunk>, usize)]| -> usize {
                chunks.iter().map(|(c, _)| c.len()).sum()
            };
            if points(&more) > points(&chunks) {
                chunks = more;
            }
        }
        let chunks = chunks.into_iter().map(|(c, _)| c).collect();
        Ok(Series::from_chunks(s.names.clone(), s.zone, chunks))
    }

    /// The pages of `s` with points from `from` (inclusive) up to `to` (exclusive), in order.
    pub(super) fn series_pages(
        &mut self,
        s: &LongSeries,
        from: Option<i64>,
        to: Option<i64>,
    ) -> Result<Vec<PageRef>> {
        const BATCH: usize = 256;
        let before_end = |p: &PageRef| to.is_none_or(|to| p.first < to);
        let mut pages: Vec<PageRef> = Vec::new();
        // The tail alone may do, without a look at the others.
        if from.is_none_or(|from| from < s.tail.first) {
            match &s.closed {
                Closed::Listed(listed) => {
                    let wanted = listed
                        .iter()
                        .filter(|p| from.is_none_or(|from| p.last >= from) && before_end(p));
                    pages.extend(wanted);
                }
                Closed::Tree(root) => {
                    // Leaves before the first point can be empty, and are passed over.
                    let start = time_key(from.map_or(s.first, |from| from.max(s.first))).to_vec();
                    let mut cursor = btree::Cursor::range(*root, start, None);
                    while !cursor.done() && pages.last().is_none_or(before_end) {
                        interrupt::check()?;
                        let mut batch = Vec::new();
                        cursor.next_batch(self.p, BATCH, |key| batch.push(PageRef::of_key(key)))?;
                        for page in batch {
                            pages.push(page?);
                            // Also ends the walk of a damaged tree with a cycle.
                            check_order(&pages[pages.len().saturating_sub(2)..])?;
                        }
                    }
                    while pages.last().is_some_and(|p| !before_end(p)) {
                        pages.pop();
                    }
                }
            }
        }
        if from.is_none_or(|from| s.tail.last >= from) && before_end(&s.tail) {
            pages.push(s.tail);
        }
        check_order(&pages)?;
        Ok(pages)
    }

    /// The closed page that a point at `time` belongs to: the first that ends at it or later.
    /// `None` for the tail.
    fn closed_page_for(&mut self, s: &LongSeries, time: i64) -> Result<Option<PageRef>> {
        if time >= s.tail.first {
            return Ok(None);
        }
        match &s.closed {
            Closed::Listed(pages) => Ok(pages.iter().find(|p| p.last >= time).copied()),
            Closed::Tree(root) => {
                let mut found = None;
                let mut cursor = btree::Cursor::range(*root, time_key(time).to_vec(), None);
                cursor.next_batch(self.p, 1, |key| found = Some(PageRef::of_key(key)))?;
                found.transpose()
            }
        }
    }

    fn series_page(&mut self, at: PageRef, columns: usize) -> Result<Unpacked> {
        let page = at.page;
        let (header, bytes) = self.page_contents(page)?;
        let chunks = unpack(page, &header, &bytes, columns)?;
        let times = (
            chunks[0].0.first_time(),
            chunks[chunks.len() - 1].0.last_time(),
        );
        if times != (at.first, at.last) {
            return Err(corrupt(format!(
                "series page {page} holds other points than its entry says"
            )));
        }
        Ok(Unpacked { bytes, chunks })
    }

    /// The header of a page and its chunks, as they are but for the checksum, which is right.
    fn page_contents(&mut self, page: u64) -> Result<([u8; HEADER], Vec<u8>)> {
        if page >= self.m.series.next {
            return Err(corrupt(format!("series page {page} is out of range")));
        }
        self.p
            .read(PageKey { file: SERIES, page }, |b| {
                let end = HEADER + usize::from(u16::from_le_bytes([b[4], b[5]]));
                (end <= PAGE_SIZE && crc32(&b[4..end]) == get32(b, 0)).then(|| {
                    (
                        <[u8; HEADER]>::try_from(&b[..HEADER]).unwrap(),
                        b[HEADER..end].to_vec(),
                    )
                })
            })?
            .ok_or_else(|| {
                corrupt(format!(
                    "series page {page} is missing or damaged: its checksum is wrong"
                ))
            })
    }

    /// The number of points in a page of `s`, all of which is decoded (for the consistency
    /// check).
    pub(super) fn check_series_page(&mut self, s: &LongSeries, page: PageRef) -> Result<u64> {
        let chunks = self.series_page(page, s.names.len())?.chunks;
        Ok(chunks.iter().map(|(c, _)| c.len() as u64).sum())
    }
}

fn check_order(pages: &[PageRef]) -> Result<()> {
    match pages.windows(2).all(|p| p[0].last < p[1].first) {
        true => Ok(()),
        false => Err(corrupt("the pages of a series are not in time order")),
    }
}

impl LongSeries {
    /// What is wrong with a series that has `points` points in pages that begin with `first`.
    pub(super) fn check_totals(&self, points: u64, first: Option<&PageRef>) -> Option<String> {
        let start = first.map(|p| p.first);
        (points != self.points || start != Some(self.first)).then(|| {
            format!(
                "its pages hold {points} points from {start:?}, but it has {} from {}",
                self.points, self.first
            )
        })
    }
}

impl Tx<'_> {
    /// Moves the long series among `props` to pages of their own.
    pub(super) fn move_out(&mut self, props: &mut Props) -> Result<()> {
        for stored in props.values_mut() {
            if let Stored::Value(Value::Series(s)) = stored
                && is_long(s)
            {
                *stored = Stored::Long(Box::new(self.store_series(s)?));
            }
        }
        Ok(())
    }

    /// Frees the pages of the long series among `props`.
    pub(super) fn free_series<'p>(
        &mut self,
        props: impl IntoIterator<Item = &'p Stored>,
    ) -> Result<()> {
        for stored in props {
            let Stored::Long(s) = stored else { continue };
            for p in self.rd().series_pages(s, None, None)? {
                interrupt::check()?;
                if p.page >= self.m.series.next {
                    return Err(corrupt(format!("series page {} is out of range", p.page)));
                }
                btree::release_in(SERIES, self.p, &mut self.m.series, p.page)?;
            }
            if let Closed::Tree(root) = s.closed {
                btree::destroy(self.p, &mut self.m.index_pages, root)?;
            }
        }
        Ok(())
    }

    /// What a property that holds `old` holds once `points` are added to it (see
    /// [`GraphStore::append_series`]).
    pub(super) fn append_series(
        &mut self,
        old: Option<&Stored>,
        points: &Arc<Series>,
        what: impl Fn() -> String,
    ) -> Result<Stored> {
        let s = match old {
            Some(Stored::Long(s)) => s,
            old => {
                let new = appended(old.and_then(Stored::value), points, what)?;
                return Ok(Stored::Value(Value::Series(new)));
            }
        };
        let zone = crate::series::append::common_zone(s.zone, points.zone())?;
        if !s.has_columns_of(points) {
            // Every page changes.
            let all = self.rd().series_between(s, None, None)?;
            let new = all.append(points, &interrupt::check)?;
            self.free_series(old)?;
            return Ok(Stored::Value(Value::from(new)));
        }
        let mut s = s.clone();
        s.zone = zone;
        let mut at = 0;
        while at < points.len() {
            interrupt::check()?;
            let time = points.get(at).expect("before the end").time();
            let page = self.rd().closed_page_for(&s, time)?;
            let end = page.map_or(points.len(), |p| {
                points.position(p.last).map_or_else(|i| i, |i| i + 1)
            });
            self.add_to_page(&mut s, page, &points.slice(at..end))?;
            at = end;
        }
        Ok(Stored::Long(s))
    }

    /// Adds `points` to the closed page `target` of `s`, or to the tail.
    fn add_to_page(
        &mut self,
        s: &mut LongSeries,
        target: Option<PageRef>,
        points: &Series,
    ) -> Result<()> {
        let old = target.unwrap_or(s.tail);
        let Unpacked { bytes, chunks } = self.rd().series_page(old, s.names.len())?;
        let count =
            |chunks: &[(Arc<Chunk>, usize)]| chunks.iter().map(|(c, _)| c.len()).sum::<usize>();
        let series = |chunks: Vec<Arc<Chunk>>| Series::from_chunks(s.names.clone(), None, chunks);
        let from = points.first_time().expect("points to add");
        // The chunks before the points stay as they are, but for a last one with room.
        let mut kept = chunks.partition_point(|(c, _)| c.last_time() < from);
        if kept == chunks.len() && chunks[kept - 1].0.len() < CHUNK_POINTS {
            kept -= 1;
        }
        let mut start = Packed::default();
        if let Some(&(ref last, end)) = chunks[..kept].last() {
            start = Packed {
                bytes: bytes[..end].to_vec(),
                chunks: kept as u16,
                points: count(&chunks[..kept]) as u32,
                first: old.first,
                last: last.last_time(),
            };
        }
        let rest = series(chunks[kept..].iter().map(|(c, _)| c.clone()).collect());
        let rest = rest.append(points, &interrupt::check)?;
        let mut pages = pack(start, &rest)?;
        if target.is_some() && pages.len() == 2 {
            // Halves have room for more late points. A nearly empty page would stay one.
            let all = chunks[..kept]
                .iter()
                .map(|(c, _)| c)
                .chain(rest.chunks())
                .cloned();
            let all = series(all.collect());
            let half = all.len() / 2;
            let halves =
                [0..half, half..all.len()].map(|part| pack(Packed::default(), &all.slice(part)));
            let [left, right] = halves;
            let halves = [left?, right?].concat();
            if halves.len() == 2 {
                pages = halves;
            }
        }

        let new: u64 = pages.iter().map(|p| u64::from(p.points)).sum();
        s.points = s.points + new - count(&chunks) as u64;
        s.first = s.first.min(from);
        let mut refs = Vec::with_capacity(pages.len());
        for (i, contents) in pages.iter().enumerate() {
            let page = if i == 0 {
                old.page
            } else {
                self.alloc_series_page()?
            };
            contents.write(self.p.write(PageKey { file: SERIES, page })?);
            refs.push(contents.at(page));
        }
        match target {
            None => s.tail = refs.pop().expect("at least one page"),
            Some(old) if refs == [old] => return Ok(()),
            Some(old) => self.remove_closed(&mut s.closed, old)?,
        }
        refs.into_iter()
            .try_for_each(|page| self.add_closed(&mut s.closed, page))
    }

    /// What a property that holds `old` holds without the points from `from` (inclusive) up to
    /// `to` (exclusive), and how many these are; `None` if there are none (see
    /// [`GraphStore::delete_series_range`]).
    fn delete_range(
        &mut self,
        old: &Stored,
        from: Option<i64>,
        to: Option<i64>,
        what: impl Fn() -> String,
    ) -> Result<Option<(Stored, usize)>> {
        let s = match old {
            Stored::Value(v) => {
                let new = cut(v, from, to, what)?;
                return Ok(new.map(|(s, removed)| (Stored::Value(Value::from(s)), removed)));
            }
            Stored::Long(s) => s,
        };
        if from.zip(to).is_some_and(|(from, to)| from >= to) {
            return Ok(None);
        }
        let pages = self.rd().series_pages(s, from, to)?;
        let (Some(&start), Some(&end)) = (pages.first(), pages.last()) else {
            return Ok(None);
        };

        // What the pages at the ends keep. Those between go whole.
        let mut points = 0;
        for page in pages.iter().skip(1).rev().skip(1) {
            interrupt::check()?;
            points += get32(&self.rd().page_contents(page.page)?.0, 8) as usize;
        }
        let first = self.page_points(s, start)?;
        points += first.len();
        let mut last = first.clone();
        if end != start {
            last = self.page_points(s, end)?;
            points += last.len();
        }
        let before = from.map_or(0, |from| first.range(Some(from), None).start);
        let after = to.map_or(last.len(), |to| last.range(Some(to), None).start);
        let (before, after) = (first.slice(0..before), last.slice(after..last.len()));
        let removed = points - before.len() - after.len();
        if removed == 0 {
            return Ok(None);
        }
        if removed as u64 == s.points {
            self.free_series([old])?;
            let none = Series::from_chunks(s.names.clone(), s.zone, Vec::new());
            return Ok(Some((Stored::Value(Value::from(none)), removed)));
        }
        let kept = before
            .chunks()
            .iter()
            .chain(after.chunks())
            .cloned()
            .collect();
        let kept = Series::from_chunks(s.names.clone(), None, kept);
        let contents = match kept.is_empty() {
            true => Vec::new(),
            false => pack(Packed::default(), &kept)?,
        };

        let mut s = s.clone();
        for page in pages.iter().filter(|p| **p != s.tail) {
            interrupt::check()?;
            self.remove_closed(&mut s.closed, *page)?;
        }
        let mut old_pages = pages.iter().map(|p| p.page);
        let mut refs = Vec::with_capacity(contents.len());
        for contents in &contents {
            let page = match old_pages.next() {
                Some(page) => page,
                None => self.alloc_series_page()?,
            };
            contents.write(self.p.write(PageKey { file: SERIES, page })?);
            refs.push(contents.at(page));
        }
        for page in old_pages {
            interrupt::check()?;
            btree::release_in(SERIES, self.p, &mut self.m.series, page)?;
        }
        if end == s.tail {
            s.tail = match refs.pop() {
                Some(page) => page,
                None => self.take_last(&mut s.closed)?,
            };
        }
        for page in refs {
            self.add_closed(&mut s.closed, page)?;
        }
        self.shorten_list(&mut s)?;
        let points = s.points.checked_sub(removed as u64);
        s.points = points.ok_or_else(|| corrupt("a series has more points than it counts"))?;
        Ok(Some((Stored::Long(s), removed)))
    }

    /// The points of a page of `s`.
    fn page_points(&mut self, s: &LongSeries, page: PageRef) -> Result<Series> {
        let chunks = self.rd().series_page(page, s.names.len())?.chunks;
        let chunks = chunks.into_iter().map(|(c, _)| c).collect();
        Ok(Series::from_chunks(s.names.clone(), None, chunks))
    }

    /// Takes the last page out of `closed`.
    fn take_last(&mut self, closed: &mut Closed) -> Result<PageRef> {
        let last = match closed {
            Closed::Listed(pages) => pages.pop(),
            Closed::Tree(root) => match btree::last(&mut *self.p, *root)? {
                Some(key) => {
                    btree::remove(self.p, *root, &key)?;
                    Some(PageRef::of_key(&key)?)
                }
                None => None,
            },
        };
        last.ok_or_else(|| corrupt("a series has fewer pages than it needs for its points"))
    }

    /// Sets the first time of `s` anew after points were removed, and replaces a tree by a
    /// list if that is long enough now.
    fn shorten_list(&mut self, s: &mut LongSeries) -> Result<()> {
        let mut pages = Vec::new();
        match &s.closed {
            Closed::Listed(listed) => pages.extend(listed.first().copied().map(Ok)),
            Closed::Tree(root) => {
                let mut cursor = btree::Cursor::range(*root, time_key(s.first).to_vec(), None);
                cursor.next_batch(self.p, LISTED + 1, |key| pages.push(PageRef::of_key(key)))?;
            }
        }
        let pages = pages.into_iter().collect::<Result<Vec<_>>>()?;
        s.first = pages.first().map_or(s.tail.first, |p| p.first);
        if let Closed::Tree(root) = s.closed
            && pages.len() <= LISTED
        {
            btree::destroy(self.p, &mut self.m.index_pages, root)?;
            s.closed = Closed::Listed(pages);
        }
        Ok(())
    }

    fn add_closed(&mut self, closed: &mut Closed, page: PageRef) -> Result<()> {
        match closed {
            Closed::Listed(pages) => {
                let at = pages.partition_point(|p| p.last < page.last);
                pages.insert(at, page);
                if pages.len() > LISTED {
                    let keys = pages.iter().map(PageRef::key);
                    *closed = Closed::Tree(btree::build(self.p, &mut self.m.index_pages, keys)?);
                }
            }
            Closed::Tree(root) => {
                btree::insert(self.p, &mut self.m.index_pages, root, &page.key())?;
            }
        }
        Ok(())
    }

    fn remove_closed(&mut self, closed: &mut Closed, page: PageRef) -> Result<()> {
        match closed {
            Closed::Listed(pages) => pages.retain(|p| *p != page),
            Closed::Tree(root) => {
                btree::remove(self.p, *root, &page.key())?;
            }
        }
        Ok(())
    }

    fn alloc_series_page(&mut self) -> Result<u64> {
        btree::alloc_in(SERIES, self.p, &mut self.m.series)
    }

    /// Writes `series`, which has points, to pages of its own.
    fn store_series(&mut self, series: &Series) -> Result<LongSeries> {
        let mut pages = Vec::new();
        for contents in pack(Packed::default(), series)? {
            let page = self.alloc_series_page()?;
            contents.write(self.p.write(PageKey { file: SERIES, page })?);
            pages.push(contents.at(page));
        }
        let first = pages[0].first;
        let tail = pages.pop().expect("at least one page");
        let closed = match pages.len() {
            ..=LISTED => Closed::Listed(pages),
            _ => Closed::Tree(btree::build(
                self.p,
                &mut self.m.index_pages,
                pages.iter().map(PageRef::key),
            )?),
        };
        Ok(LongSeries {
            names: series.names().into(),
            zone: series.zone(),
            points: series.len() as u64,
            first,
            tail,
            closed,
        })
    }

    /// [`GraphStore::append_series`].
    pub(super) fn append_to(
        &mut self,
        entity: Entity,
        key: &str,
        points: &Arc<Series>,
    ) -> Result<Appended> {
        let k = self.m.keys.intern(key);
        self.change_property(entity, k, |t, old| {
            let new = t.append_series(old, points, || entity.property(key))?;
            let done = Appended::of(points.len(), old.map_or(0, Stored::points), new.points());
            Ok((Some(new), done))
        })
    }

    /// [`GraphStore::delete_series_range`].
    pub(super) fn delete_from(
        &mut self,
        entity: Entity,
        key: &str,
        from: Option<i64>,
        to: Option<i64>,
    ) -> Result<usize> {
        let exists = match entity {
            Entity::Node(id) => self.rd().node(id)?.is_some(),
            Entity::Relationship(id) => self.rd().rel(id)?.is_some(),
        };
        let Some(k) = self.m.keys.get(key).filter(|_| exists) else {
            return Ok(0);
        };
        self.change_property(entity, k, |t, old| {
            let new = match old {
                None => None,
                Some(old) => t.delete_range(old, from, to, || entity.property(key))?,
            };
            Ok(new.map_or((None, 0), |(new, removed)| (Some(new), removed)))
        })
    }

    /// Sets property `k` of `entity` to what `change` makes of what it holds; `None` leaves it.
    fn change_property<T>(
        &mut self,
        entity: Entity,
        k: Token,
        change: impl FnOnce(&mut Self, Option<&Stored>) -> Result<(Option<Stored>, T)>,
    ) -> Result<T> {
        match entity {
            Entity::Node(id) => {
                let mut rec = self.rd().node(id)?.ok_or_else(|| missing_node(id))?;
                let old = self.rd().node_data(&rec)?;
                let (value, done) = change(self, old.props.get(&k))?;
                if let Some(value) = value {
                    let mut new = old.clone();
                    new.props.insert(k, value);
                    if new != old {
                        self.update_node(id.0, &mut rec, &old, new)?;
                    }
                }
                Ok(done)
            }
            Entity::Relationship(id) => {
                let rec = self.rd().rel(id)?.ok_or_else(|| missing_rel(id))?;
                let old = self.rd().rel_props(&rec)?;
                let (value, done) = change(self, old.get(&k))?;
                if let Some(value) = value {
                    let mut new = old.clone();
                    new.insert(k, value);
                    self.update_rel(id.0, rec, &old, new)?;
                }
                Ok(done)
            }
        }
    }
}

/// What a blob holds for a long series, or a page of one (see [`crate::fuzzing`]).
#[cfg(feature = "fuzzing")]
pub(crate) fn fuzz_series(bytes: &[u8]) {
    let Some((&columns, rest)) = bytes.split_first() else {
        return;
    };
    if columns == 0 {
        let mut d = Decoder::new(rest, "series");
        let Ok(s) = LongSeries::decode(&mut d) else {
            return;
        };
        let mut e = Encoder::new();
        s.encode(&mut e);
        assert!(e.buf == rest[..d.position()]);
        return;
    }
    if rest.len() < HEADER || rest.len() > PAGE_SIZE {
        return;
    }
    let (header, bytes) = rest.split_at(HEADER);
    let _ = unpack(1, header, bytes, columns.into());
}

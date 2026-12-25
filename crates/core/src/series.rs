//! Time series: points in time order with named columns of floats.
//!
//! * [`Series`]: an immutable series. Times are nanoseconds since the epoch (UTC, years
//!   1677 to 2262), strictly ascending. A missing value (a gap) is NaN.
//! * [`SeriesBuilder`]: makes one from points in any order, and settles points at the same
//!   time ([`Duplicates`]).
//! * [`Chunk`]: up to [`CHUNK_POINTS`] points, column by column. Series share chunks, so
//!   cloning or slicing one copies few points, and chunks share times and columns. A slice may leave short chunks anywhere in
//!   a series; how points are split into chunks never shows in equality or hashing.

use std::collections::HashSet;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

use crate::interrupt::{CHECK_EVERY, Check, room};
use crate::value::canonical_float_bits;
use crate::{Error, Result, Temporal, Tz};

mod aggregate;
pub(crate) mod append;
mod arithmetic;
mod asof;
mod changes;
pub(crate) mod compress;
mod gaps;
mod gather;
mod grid;
mod join;
pub(crate) mod merge;
mod resample;
mod reshape;
mod periods;
mod rolling;

pub use aggregate::{Aggregate, percentile_cont, stdev};
pub use asof::{Asof, Seek};
pub use changes::Total;
pub use gaps::{Fill, between};
pub use gather::{Gather, Gathering, Missing};
pub use join::Join;
pub use merge::Overlap;
pub use resample::Borders;
pub use rolling::Window;

/// The most points in one [`Chunk`].
pub const CHUNK_POINTS: usize = 1024;

/// A run of consecutive points of a [`Series`]: 1 to [`CHUNK_POINTS`] of them.
#[derive(Clone, Debug)]
pub struct Chunk {
    times: Arc<Vec<i64>>,
    /// One vector per column, each as long as `times`.
    columns: Vec<Arc<Vec<f64>>>,
}

impl Chunk {
    /// A chunk of `times` (1 to [`CHUNK_POINTS`], strictly ascending) and columns of the
    /// same length.
    pub(crate) fn new(times: Vec<i64>, columns: Vec<Vec<f64>>) -> Chunk {
        debug_assert!(
            (1..=CHUNK_POINTS).contains(&times.len()) && times.is_sorted_by(|a, b| a < b)
        );
        debug_assert!(columns.iter().all(|c| c.len() == times.len()));
        Chunk {
            times: Arc::new(times),
            columns: columns.into_iter().map(Arc::new).collect(),
        }
    }

    /// The number of points, at least 1.
    #[allow(clippy::len_without_is_empty)] // never empty
    pub fn len(&self) -> usize {
        self.times.len()
    }

    pub fn times(&self) -> &[i64] {
        &self.times
    }

    /// The values of column `column`, one per point.
    pub fn column(&self, column: usize) -> &[f64] {
        &self.columns[column]
    }

    pub(crate) fn first_time(&self) -> i64 {
        self.times[0]
    }

    pub(crate) fn last_time(&self) -> i64 {
        self.times[self.times.len() - 1]
    }

    fn part(&self, range: Range<usize>) -> Chunk {
        Chunk::new(
            self.times[range.clone()].to_vec(),
            self.columns
                .iter()
                .map(|c| c[range.clone()].to_vec())
                .collect(),
        )
    }
}

/// A time series (see the [module docs](self)).
///
/// Two series are equal if they have the same column names in the same order, the same
/// time zone and the same points; gaps equal gaps.
#[derive(Clone, Debug)]
pub struct Series {
    names: Arc<[Arc<str>]>,
    zone: Option<Tz>,
    chunks: Vec<Arc<Chunk>>,
    /// Per chunk, the number of points up to its end.
    ends: Vec<usize>,
}

impl Series {
    /// A series of `chunks`, each with a column per name and starting after the one before
    /// ends. The names are valid ([`check_names`]).
    pub(crate) fn from_chunks(
        names: Arc<[Arc<str>]>,
        zone: Option<Tz>,
        chunks: Vec<Arc<Chunk>>,
    ) -> Series {
        let ends = chunks
            .iter()
            .scan(0, |end, c| {
                *end += c.len();
                Some(*end)
            })
            .collect();
        Series {
            names,
            zone,
            chunks,
            ends,
        }
    }

    /// The number of points.
    pub fn len(&self) -> usize {
        self.ends.last().copied().unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    /// The column names, at least one, without repeats.
    pub fn names(&self) -> &[Arc<str>] {
        &self.names
    }

    /// The position of the column called `name` (exactly).
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| **n == *name)
    }

    /// The time zone whose calendar the series follows, if it has one. Times are UTC
    /// either way.
    pub fn zone(&self) -> Option<Tz> {
        self.zone
    }

    /// The chunks in time order, for work over whole columns.
    pub fn chunks(&self) -> &[Arc<Chunk>] {
        &self.chunks
    }

    pub fn first_time(&self) -> Option<i64> {
        self.chunks.first().map(|c| c.first_time())
    }

    pub fn last_time(&self) -> Option<i64> {
        self.chunks.last().map(|c| c.last_time())
    }

    /// Point `index`, counted from 0.
    pub fn get(&self, index: usize) -> Option<SeriesPoint<'_>> {
        let c = self.ends.partition_point(|&end| end <= index);
        let chunk = self.chunks.get(c)?;
        Some(SeriesPoint {
            chunk,
            at: index - self.start(c),
        })
    }

    /// The times, ascending.
    pub fn times(&self) -> impl DoubleEndedIterator<Item = i64> + '_ {
        self.chunks.iter().flat_map(|c| c.times.iter().copied())
    }

    /// The values of column `column`, in time order. Panics if there is no such column.
    pub fn values(&self, column: usize) -> impl DoubleEndedIterator<Item = f64> + '_ {
        assert!(
            column < self.names.len(),
            "column {column} of {}",
            self.names.len()
        );
        self.chunks
            .iter()
            .flat_map(move |c| c.columns[column].iter().copied())
    }

    /// The points, in time order.
    pub fn points(&self) -> impl DoubleEndedIterator<Item = SeriesPoint<'_>> + '_ {
        self.chunks
            .iter()
            .flat_map(|chunk| (0..chunk.len()).map(move |at| SeriesPoint { chunk, at }))
    }

    /// The index of the point at `time`, or (`Err`) the index of the first point after it,
    /// as [`slice::binary_search`] gives it.
    pub fn position(&self, time: i64) -> Result<usize, usize> {
        let c = self.chunks.partition_point(|c| c.last_time() < time);
        let start = self.start(c);
        match self.chunks.get(c) {
            Some(chunk) => chunk
                .times
                .binary_search(&time)
                .map(|i| start + i)
                .map_err(|i| start + i),
            None => Err(start),
        }
    }

    /// The indexes of the points from `from` (inclusive) up to `to` (exclusive); `None`
    /// leaves that side open. Empty if `to` is not after `from`.
    pub fn range(&self, from: Option<i64>, to: Option<i64>) -> Range<usize> {
        let index = |t| self.position(t).unwrap_or_else(|i| i);
        let start = from.map_or(0, index);
        let end = to.map_or(self.len(), index);
        start..end.max(start)
    }

    /// The points at `range`, cut to the points there are. Chunks wholly inside it are
    /// shared; at most the two at its ends are copied.
    pub fn slice(&self, range: Range<usize>) -> Series {
        let end = range.end.min(self.len());
        let mut chunks = Vec::new();
        if range.start < end {
            let first = self.ends.partition_point(|&e| e <= range.start);
            for c in first..self.chunks.len() {
                let start = self.start(c);
                if start >= end {
                    break;
                }
                let chunk = &self.chunks[c];
                let part = range.start.saturating_sub(start)..(end - start).min(chunk.len());
                chunks.push(match part.len() == chunk.len() {
                    true => chunk.clone(),
                    false => Arc::new(chunk.part(part)),
                });
            }
        }
        Series::from_chunks(self.names.clone(), self.zone, chunks)
    }

    /// The number of points before chunk `c`.
    fn start(&self, c: usize) -> usize {
        match c {
            0 => 0,
            _ => self.ends[c - 1],
        }
    }
}

/// Refuses column names a series cannot have: none at all, an empty one, or one twice.
pub(crate) fn check_names(names: &[Arc<str>]) -> Result<()> {
    if names.is_empty() {
        return Err(Error::Runtime("a series needs at least one column".into()));
    }
    let mut seen = HashSet::with_capacity(names.len());
    for name in names {
        if name.is_empty() {
            return Err(Error::Runtime("a series column needs a name".into()));
        }
        if !seen.insert(name) {
            return Err(Error::Runtime(format!(
                "a series cannot have two columns `{name}`"
            )));
        }
    }
    Ok(())
}

impl PartialEq for Series {
    fn eq(&self, other: &Self) -> bool {
        let same = |a: &[f64], b: &[f64]| {
            // Without a branch per value, so that it runs on many at once.
            a.iter().zip(b).fold(true, |same, (x, y)| {
                same & ((x == y) | (x.is_nan() & y.is_nan()))
            })
        };
        self.len() == other.len()
            && self.names == other.names
            && self.zone == other.zone
            && same_parts(self, other, Chunk::times, |a, b| a == b)
            && (0..self.names.len()).all(|c| same_parts(self, other, |x| x.column(c), same))
    }
}

impl Eq for Series {}

/// Whether `same` holds for the times or a column (`part`) of `a` and `b`, which have as
/// many points, slice by slice: as far as both have them in one chunk.
fn same_parts<'a, T: 'a>(
    a: &'a Series,
    b: &'a Series,
    part: impl Fn(&'a Chunk) -> &'a [T],
    same: impl Fn(&[T], &[T]) -> bool,
) -> bool {
    let (mut xs, mut ys) = (a.chunks.iter(), b.chunks.iter());
    let (mut x, mut y): (&[T], &[T]) = (&[], &[]);
    loop {
        if x.is_empty() {
            x = xs.next().map_or(&[], |c| part(c));
        }
        if y.is_empty() {
            y = ys.next().map_or(&[], |c| part(c));
        }
        let len = x.len().min(y.len());
        if len == 0 {
            return true;
        }
        if !same(&x[..len], &y[..len]) {
            return false;
        }
        (x, y) = (&x[len..], &y[len..]);
    }
}

impl Hash for Series {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.names.hash(state);
        self.zone.hash(state);
        self.len().hash(state);
        // The values tell series apart well enough without the times between these.
        self.first_time().hash(state);
        self.last_time().hash(state);
        for c in 0..self.names.len() {
            for v in self.values(c) {
                canonical_float_bits(v).hash(state);
            }
        }
    }
}

/// A summary, not the points: `series(open, close: 250 points, <first time> to <last time>)`.
impl fmt::Display for Series {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let points = if self.len() == 1 { "point" } else { "points" };
        write!(
            f,
            "series({}: {} {points}",
            self.names.join(", "),
            self.len()
        )?;
        if let (Some(first), Some(last)) = (self.first_time(), self.last_time()) {
            // Every `i64` of nanoseconds is a date-time.
            let time = |t: i64| Temporal::from_epoch_nanos(t.into()).map_err(|_| fmt::Error);
            write!(f, ", {}", time(first)?)?;
            if last != first {
                write!(f, " to {}", time(last)?)?;
            }
        }
        write!(f, ")")
    }
}

/// One point of a [`Series`].
#[derive(Clone, Copy, Debug)]
pub struct SeriesPoint<'a> {
    chunk: &'a Chunk,
    at: usize,
}

impl<'a> SeriesPoint<'a> {
    /// Nanoseconds since the epoch.
    pub fn time(self) -> i64 {
        self.chunk.times[self.at]
    }

    /// The value in column `column`; NaN for a gap.
    pub fn value(self, column: usize) -> f64 {
        self.chunk.columns[column][self.at]
    }

    /// The value in each column.
    pub fn values(self) -> impl Iterator<Item = f64> + 'a {
        self.chunk.columns.iter().map(move |c| c[self.at])
    }
}

/// Which of several points at the same time a [`SeriesBuilder`] keeps. Points are kept or
/// dropped whole, gaps included.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Duplicates {
    /// The one added last.
    #[default]
    Last,
    /// The one added first.
    First,
    /// None: [`SeriesBuilder::finish`] fails.
    Error,
}

/// Collects points in any order into a [`Series`].
///
/// ```
/// use graphbuff_core::SeriesBuilder;
///
/// let mut b = SeriesBuilder::new(["close"])?;
/// b.push(2_000, &[10.5])?;
/// b.push(1_000, &[10.0])?;
/// let s = b.finish()?;
/// assert_eq!(s.times().collect::<Vec<_>>(), [1_000, 2_000]);
/// # Ok::<(), graphbuff_core::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct SeriesBuilder {
    names: Arc<[Arc<str>]>,
    zone: Option<Tz>,
    duplicates: Duplicates,
    times: Vec<i64>,
    columns: Vec<Vec<f64>>,
    /// Whether `times` is strictly ascending so far.
    ascending: bool,
}

impl SeriesBuilder {
    /// A builder of series with columns `names`: at least one, none empty or repeated.
    pub fn new<I>(names: I) -> Result<SeriesBuilder>
    where
        I: IntoIterator,
        I::Item: Into<Arc<str>>,
    {
        let names: Arc<[Arc<str>]> = names.into_iter().map(Into::into).collect();
        check_names(&names)?;
        let columns = vec![Vec::new(); names.len()];
        Ok(SeriesBuilder {
            names,
            zone: None,
            duplicates: Duplicates::default(),
            times: Vec::new(),
            columns,
            ascending: true,
        })
    }

    /// A builder that has the points of `times` already, with `columns` of values in the
    /// order of `names`, each as long as `times`.
    pub fn from_columns<I>(
        names: I,
        times: Vec<i64>,
        columns: Vec<Vec<f64>>,
    ) -> Result<SeriesBuilder>
    where
        I: IntoIterator,
        I::Item: Into<Arc<str>>,
    {
        let builder = SeriesBuilder::new(names)?;
        if columns.len() != builder.names.len() || columns.iter().any(|c| c.len() != times.len()) {
            return Err(Error::Runtime(
                "a series needs a value per time in every column".into(),
            ));
        }
        let ascending = times.is_sorted_by(|a, b| a < b);
        Ok(SeriesBuilder {
            times,
            columns,
            ascending,
            ..builder
        })
    }

    /// Sets the series' time zone ([`Series::zone`]).
    pub fn zone(mut self, zone: Option<Tz>) -> Self {
        self.zone = zone;
        self
    }

    /// Sets which of several points at the same time is kept.
    pub fn duplicates(mut self, rule: Duplicates) -> Self {
        self.duplicates = rule;
        self
    }

    /// Makes room for `points` more. Fails, before taking the memory, if `check` does.
    pub fn reserve(&mut self, points: usize, check: Check<'_>) -> Result<()> {
        room::<f64>(points.saturating_mul(1 + self.columns.len()), check)?;
        self.times.reserve_exact(points);
        self.columns
            .iter_mut()
            .for_each(|c| c.reserve_exact(points));
        Ok(())
    }

    /// Adds a point at `time` (nanoseconds since the epoch) with one value per column, NaN
    /// for a gap.
    pub fn push(&mut self, time: i64, values: &[f64]) -> Result<()> {
        if values.len() != self.columns.len() {
            return Err(Error::Runtime(format!(
                "a point of a series with {} column(s) has {} value(s)",
                self.columns.len(),
                values.len()
            )));
        }
        self.ascending &= self.times.last().is_none_or(|&last| last < time);
        self.times.push(time);
        for (column, &v) in self.columns.iter_mut().zip(values) {
            column.push(v);
        }
        Ok(())
    }

    /// The series of the points added.
    pub fn finish(self) -> Result<Series> {
        self.finish_with(&|| Ok(()))
    }

    /// [`Self::finish`], which stops with the error of `check` when that fails. It is called
    /// between parts of the work, and before memory is taken.
    pub fn finish_with(self, check: Check<'_>) -> Result<Series> {
        // The points to keep, in time order; `None` for all of them as they are.
        let order = match self.ascending {
            true => None,
            false => Some(self.order(check)?),
        };
        let len = order.as_ref().map_or(self.times.len(), Vec::len);
        let mut chunks = Vec::with_capacity(len.div_ceil(CHUNK_POINTS));
        for start in (0..len).step_by(CHUNK_POINTS) {
            if start > 0 {
                check()?;
            }
            let range = start..(start + CHUNK_POINTS).min(len);
            let chunk = match &order {
                None => Chunk::new(
                    self.times[range.clone()].to_vec(),
                    self.columns
                        .iter()
                        .map(|c| c[range.clone()].to_vec())
                        .collect(),
                ),
                Some(order) => {
                    let order = &order[range];
                    Chunk::new(
                        order.iter().map(|&(time, _)| time).collect(),
                        self.columns
                            .iter()
                            .map(|c| order.iter().map(|&(_, i)| c[i]).collect())
                            .collect(),
                    )
                }
            };
            chunks.push(Arc::new(chunk));
        }
        Ok(Series::from_chunks(self.names, self.zone, chunks))
    }

    /// The times and indexes of the points to keep, by time.
    fn order(&self, check: Check<'_>) -> Result<Vec<(i64, usize)>> {
        room::<(i64, usize)>(self.times.len(), check)?;
        let mut order: Vec<_> = self.times.iter().copied().zip(0..).collect();
        if self.times.is_sorted_by(|a, b| a > b) {
            // Newest first, as some feeds send them.
            order.reverse();
            return Ok(order);
        }
        // By index too, so points at the same time stay in the order they were added.
        sort(&mut order, check)?;
        let mut kept = 0;
        for next in 0..order.len() {
            if next > 0 && next.is_multiple_of(CHECK_EVERY) {
                check()?;
            }
            let (time, i) = order[next];
            if kept > 0 && order[kept - 1].0 == time {
                match self.duplicates {
                    Duplicates::Last => order[kept - 1].1 = i,
                    Duplicates::First => {}
                    Duplicates::Error => {
                        let time = Temporal::from_epoch_nanos(time.into())?;
                        return Err(Error::Runtime(format!("a series has two points at {time}")));
                    }
                }
            } else {
                order[kept] = (time, i);
                kept += 1;
            }
        }
        order.truncate(kept);
        Ok(order)
    }
}

/// How many items [`sort`] sorts at once.
const SORT_RUN: usize = 16 * CHECK_EVERY;

/// Sorts `items`, with calls of `check` between parts.
fn sort<T: Ord + Copy>(items: &mut Vec<T>, check: Check<'_>) -> Result<()> {
    if items.len() <= SORT_RUN {
        items.sort_unstable();
        return Ok(());
    }
    for run in items.chunks_mut(SORT_RUN) {
        check()?;
        run.sort_unstable();
    }
    // Merges neighbouring runs into runs twice as long until there is one.
    room::<T>(items.len(), check)?;
    let mut merged = Vec::with_capacity(items.len());
    let mut run = SORT_RUN;
    while run < items.len() {
        for pair in items.chunks(2 * run) {
            let (a, b) = pair.split_at(run.min(pair.len()));
            merge(a, b, &mut merged, check)?;
        }
        std::mem::swap(items, &mut merged);
        merged.clear();
        run *= 2;
    }
    Ok(())
}

/// Appends the items of `a` and `b`, both sorted, to `out` in order.
fn merge<T: Ord + Copy>(
    mut a: &[T],
    mut b: &[T],
    out: &mut Vec<T>,
    check: Check<'_>,
) -> Result<()> {
    if b.first() < a.last() {
        while !a.is_empty() && !b.is_empty() {
            check()?;
            // Neither runs out within this many.
            for _ in 0..CHECK_EVERY.min(a.len()).min(b.len()) {
                let (x, y) = (a[0], b[0]);
                let first = x <= y;
                out.push(if first { x } else { y });
                a = &a[usize::from(first)..];
                b = &b[usize::from(!first)..];
            }
        }
    }
    for rest in [a, b] {
        for part in rest.chunks(SORT_RUN) {
            check()?;
            out.extend_from_slice(part);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::hash::DefaultHasher;

    use super::*;

    /// A series with times `0, 10, 20, …` and values `0, 1, 2, …`.
    fn ramp(len: usize) -> Series {
        let mut b = SeriesBuilder::new(["v"]).unwrap();
        for i in 0..len {
            b.push(i as i64 * 10, &[i as f64]).unwrap();
        }
        b.finish().unwrap()
    }

    #[test]
    fn whole_columns_make_the_same_series() {
        let gap = f64::NAN;
        let columns = || vec![vec![1.0, 2.0, 3.0], vec![gap, 5.0, 6.0]];
        for times in [vec![1, 2, 3], vec![2, 1, 2]] {
            let mut pushed = SeriesBuilder::new(["a", "b"]).unwrap();
            for (i, t) in times.iter().enumerate() {
                pushed
                    .push(*t, &[columns()[0][i], columns()[1][i]])
                    .unwrap();
            }
            let whole = SeriesBuilder::from_columns(["a", "b"], times, columns()).unwrap();
            assert_eq!(whole.finish().unwrap(), pushed.finish().unwrap());
        }
        assert!(SeriesBuilder::from_columns(["a"], vec![1, 2, 3], columns()).is_err());
        assert!(SeriesBuilder::from_columns(["a", "b"], vec![1, 2], columns()).is_err());
        assert!(SeriesBuilder::from_columns(["a", "a"], vec![1, 2, 3], columns()).is_err());
    }

    fn build(points: &[(i64, f64)], rule: Duplicates) -> Result<Series> {
        let mut b = SeriesBuilder::new(["v"])?.duplicates(rule);
        for &(t, v) in points {
            b.push(t, &[v])?;
        }
        b.finish()
    }

    fn pairs(s: &Series) -> Vec<(i64, f64)> {
        s.points().map(|p| (p.time(), p.value(0))).collect()
    }

    fn hash(s: &Series) -> u64 {
        let mut h = DefaultHasher::new();
        s.hash(&mut h);
        h.finish()
    }

    #[test]
    fn empty() {
        let s = ramp(0);
        assert!(s.is_empty());
        assert_eq!((s.len(), s.first_time(), s.last_time()), (0, None, None));
        assert!(s.get(0).is_none());
        assert_eq!(s.position(5), Err(0));
        assert_eq!(s.range(None, None), 0..0);
        assert_eq!(s.range(Some(1), Some(9)), 0..0);
        assert!(s.slice(0..10).is_empty());
        assert_eq!(s.names().len(), 1);
    }

    #[test]
    fn one_point() {
        let s = build(&[(i64::MIN, 1.5)], Duplicates::Last).unwrap();
        assert_eq!(
            (s.len(), s.first_time(), s.last_time()),
            (1, Some(i64::MIN), Some(i64::MIN))
        );
        assert_eq!(s.position(i64::MIN), Ok(0));
        assert_eq!(s.position(i64::MAX), Err(1));
        assert_eq!(pairs(&s), [(i64::MIN, 1.5)]);
    }

    #[test]
    fn chunk_borders() {
        for len in [
            CHUNK_POINTS - 1,
            CHUNK_POINTS,
            CHUNK_POINTS + 1,
            2 * CHUNK_POINTS,
            2 * CHUNK_POINTS + 1,
        ] {
            let s = ramp(len);
            assert_eq!(s.len(), len);
            assert_eq!(s.chunks().len(), len.div_ceil(CHUNK_POINTS));
            assert_eq!(s.times().count(), len);
            assert!(s.values(0).rev().eq((0..len).rev().map(|i| i as f64)));
            for i in 0..len {
                let t = i as i64 * 10;
                assert_eq!(
                    s.get(i).map(|p| (p.time(), p.value(0))),
                    Some((t, i as f64))
                );
                assert_eq!(s.position(t), Ok(i));
                assert_eq!(s.position(t - 1), Err(i));
            }
            assert!(s.get(len).is_none());
            assert_eq!(s.position(len as i64 * 10), Err(len));
        }
    }

    #[test]
    fn unsorted_input_is_sorted() {
        let len = CHUNK_POINTS + 100;
        let mut b = SeriesBuilder::new(["v"]).unwrap();
        for i in (0..len).rev() {
            b.push(i as i64 * 10, &[i as f64]).unwrap();
        }
        assert_eq!(b.finish().unwrap(), ramp(len));
    }

    #[test]
    fn duplicate_times() {
        let sorted = [(1, 1.0), (2, 2.0), (2, f64::NAN), (2, 4.0), (3, 5.0)];
        let unsorted = [(3, 5.0), (2, 2.0), (1, 1.0), (2, f64::NAN), (2, 4.0)];
        for points in [sorted, unsorted] {
            let last = build(&points, Duplicates::Last).unwrap();
            assert_eq!(pairs(&last), [(1, 1.0), (2, 4.0), (3, 5.0)]);
            let first = build(&points, Duplicates::First).unwrap();
            assert_eq!(pairs(&first), [(1, 1.0), (2, 2.0), (3, 5.0)]);
            let e = build(&points, Duplicates::Error).unwrap_err().to_string();
            assert!(
                e.contains("two points at 1970-01-01T00:00:00.000000002Z"),
                "{e}"
            );
        }
        assert!(build(&[(2, 0.0), (1, 0.0)], Duplicates::Error).is_ok());

        // Newest first, with two points at one time.
        let newest_first = [(3, 5.0), (2, 2.0), (2, 4.0), (1, 1.0)];
        let last = build(&newest_first, Duplicates::Last).unwrap();
        assert_eq!(pairs(&last), [(1, 1.0), (2, 4.0), (3, 5.0)]);
        let first = build(&newest_first, Duplicates::First).unwrap();
        assert_eq!(pairs(&first), [(1, 1.0), (2, 2.0), (3, 5.0)]);
        assert!(build(&newest_first, Duplicates::Error).is_err());
    }

    /// `len` numbers in no order, with repeats.
    fn mixed(len: usize) -> Vec<i64> {
        let mut x = 1u64;
        std::iter::repeat_with(|| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % len as u64) as i64
        })
        .take(len)
        .collect()
    }

    #[test]
    fn long_input_is_sorted_as_std_does() {
        for len in [
            SORT_RUN,
            SORT_RUN + 1,
            2 * SORT_RUN,
            3 * SORT_RUN + 7,
            5 * SORT_RUN - 1,
        ] {
            let mixed = mixed(len);
            let ascending: Vec<i64> = (0..len as i64).collect();
            // Two sorted halves, the later one first.
            let halves = [&ascending[len / 2..], &ascending[..len / 2]].concat();
            for times in [mixed, halves] {
                let mut want: Vec<_> = times.iter().copied().zip(0..len).collect();
                want.sort();
                let mut got: Vec<_> = times.into_iter().zip(0..len).collect();
                sort(&mut got, &|| Ok(())).unwrap();
                assert!(got == want, "{len}");
            }
        }
    }

    #[test]
    fn long_input_keeps_the_rule_for_duplicates() {
        let times = mixed(2 * SORT_RUN + 5);
        let points: Vec<_> = times
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, i as f64))
            .collect();
        let (mut first, mut last) = (
            std::collections::BTreeMap::new(),
            std::collections::BTreeMap::new(),
        );
        for &(t, v) in &points {
            first.entry(t).or_insert(v);
            last.insert(t, v);
        }
        for (rule, want) in [(Duplicates::First, first), (Duplicates::Last, last)] {
            assert!(pairs(&build(&points, rule).unwrap()).into_iter().eq(want));
        }
        assert!(build(&points, Duplicates::Error).is_err());
    }

    /// Whichever call of the check fails, building ends with its error, and there is one at
    /// least every [`SORT_RUN`] points of each pass.
    #[test]
    fn building_can_be_stopped() {
        const LEN: usize = 2 * SORT_RUN + 5;
        let mut newest_first: Vec<i64> = (0..LEN as i64).collect();
        newest_first.reverse();
        for (times, least) in [(mixed(LEN), 3 + 2 * 3), (newest_first, LEN / CHUNK_POINTS)] {
            let build = |at: usize| {
                let calls = std::cell::Cell::new(0);
                let r = SeriesBuilder::from_columns(["v"], times.clone(), vec![vec![0.0; LEN]])
                    .unwrap()
                    .finish_with(&|| {
                        calls.set(calls.get() + 1);
                        match calls.get() == at {
                            true => Err(Error::Cancelled("stop".into())),
                            false => Ok(()),
                        }
                    });
                (r, calls.get())
            };
            let (whole, calls) = build(0);
            assert!(whole.is_ok() && calls >= least, "{calls}");
            for at in [1, 2, 3, calls / 2, calls - 1, calls] {
                let (stopped, made) = build(at);
                assert!(
                    matches!(stopped, Err(Error::Cancelled(_))) && made == at,
                    "{at}"
                );
            }
        }
    }

    #[test]
    fn ranges_include_the_start_and_not_the_end() {
        let s = ramp(5); // 0, 10, 20, 30, 40
        assert_eq!(s.range(None, None), 0..5);
        assert_eq!(s.range(Some(10), Some(30)), 1..3);
        assert_eq!(s.range(Some(11), Some(31)), 2..4);
        assert_eq!(s.range(Some(41), None), 5..5);
        assert_eq!(s.range(None, Some(0)), 0..0);
        assert_eq!(s.range(Some(30), Some(10)), 3..3);
    }

    #[test]
    fn slices_share_whole_chunks() {
        let s = ramp(3 * CHUNK_POINTS);
        let cut = s.slice(10..3 * CHUNK_POINTS - 10);
        assert_eq!(cut.chunks().len(), 3);
        assert!(Arc::ptr_eq(&cut.chunks()[1], &s.chunks()[1]));
        assert!(pairs(&cut).iter().eq(&pairs(&s)[10..3 * CHUNK_POINTS - 10]));

        // Lookups in a series with a short first chunk, and slices of it.
        for i in 0..cut.len() {
            assert_eq!(cut.position((i as i64 + 10) * 10), Ok(i));
            assert_eq!(cut.get(i).unwrap().value(0), (i + 10) as f64);
        }
        for range in [
            0..1,
            5..CHUNK_POINTS + 5,
            CHUNK_POINTS - 10..CHUNK_POINTS,
            CHUNK_POINTS..CHUNK_POINTS,
        ] {
            assert_eq!(
                cut.slice(range.clone()),
                s.slice(range.start + 10..range.end + 10),
                "{range:?}"
            );
        }
        assert_eq!(s.slice(0..usize::MAX), s);
        assert!(s.slice(s.len()..usize::MAX).is_empty());
    }

    #[test]
    fn equality_ignores_the_chunks() {
        let cut = ramp(CHUNK_POINTS + 10).slice(5..CHUNK_POINTS + 10);
        let mut b = SeriesBuilder::new(["v"]).unwrap();
        for p in cut.points() {
            b.push(p.time(), &[p.value(0)]).unwrap();
        }
        let packed = b.finish().unwrap();
        assert_ne!(cut.chunks()[0].len(), packed.chunks()[0].len());
        assert_eq!(cut, packed);
        assert_eq!(hash(&cut), hash(&packed));

        // Cut elsewhere, but the last point or a time between differs.
        for (i, time, value) in [(cut.len() - 1, 0, 1.0), (600, 1, 0.0)] {
            let mut b = SeriesBuilder::new(["v"]).unwrap();
            for (j, p) in cut.points().enumerate() {
                let (time, value) = if i == j { (time, value) } else { (0, 0.0) };
                b.push(p.time() + time, &[p.value(0) + value]).unwrap();
            }
            assert_ne!(cut, b.finish().unwrap());
        }

        let gap = |v: f64| build(&[(1, v)], Duplicates::Last).unwrap();
        assert_eq!(gap(f64::NAN), gap(-f64::NAN));
        assert_eq!(hash(&gap(0.0)), hash(&gap(-0.0)));
        assert_ne!(gap(f64::NAN), gap(0.0));
        assert_ne!(ramp(3), ramp(4));

        let zoned = |name| {
            SeriesBuilder::new(["v"])
                .unwrap()
                .zone(Tz::find(name))
                .finish()
                .unwrap()
        };
        assert_eq!(zoned("Europe/Prague").zone(), Tz::find("Europe/Prague"));
        assert_ne!(zoned("Europe/Prague"), zoned("America/New_York"));
    }

    #[test]
    fn display_is_a_summary() {
        assert_eq!(ramp(0).to_string(), "series(v: 0 points)");
        assert_eq!(ramp(1).to_string(), "series(v: 1 point, 1970-01-01T00:00Z)");
        let mut b = SeriesBuilder::new(["open", "close"]).unwrap();
        b.push(i64::MIN, &[1.0, 2.0]).unwrap();
        b.push(i64::MAX, &[1.0, 2.0]).unwrap();
        assert_eq!(
            b.finish().unwrap().to_string(),
            "series(open, close: 2 points, 1677-09-21T00:12:43.145224192Z to 2262-04-11T23:47:16.854775807Z)"
        );
    }

    #[test]
    fn columns() {
        let mut b = SeriesBuilder::new(["open", "close"]).unwrap();
        b.push(1, &[1.0, 2.0]).unwrap();
        assert!(b.push(2, &[1.0]).is_err());
        b.push(2, &[3.0, 4.0]).unwrap(); // the refused point left nothing behind
        let s = b.finish().unwrap();
        assert_eq!(
            (s.column_index("close"), s.column_index("Close")),
            (Some(1), None)
        );
        assert!(s.values(1).eq([2.0, 4.0]));
        assert!(s.get(1).unwrap().values().eq([3.0, 4.0]));

        assert!(SeriesBuilder::new(Vec::<String>::new()).is_err());
        assert!(SeriesBuilder::new([""]).is_err());
        assert!(SeriesBuilder::new(["a", "b", "a"]).is_err());
    }
}

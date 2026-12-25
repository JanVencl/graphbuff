//! Aggregates over a window that ends at each point.
//!
//! * [`Parts`] keeps aggregates of parts of the window that can be joined.
//! * [`Middle`] keeps the values in order for the median.
//!
//! Neither takes a value that leaves the window out of a result. Sums made that way lose digits
//! over time, and all of them after a very large value; here such a value leaves no trace.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

use super::aggregate::{Aggregate, between_ranks};
use super::changes::Sum;
use super::{Chunk, Series, check_names};
use crate::Result;
use crate::interrupt::{CHECK_EVERY, Check, room};
use crate::period::Before;
use crate::temporal::Duration;
use crate::tz::Tz;

/// Which points a window has. It ends with the point that it is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    /// This many, at least 1.
    Points(usize),
    /// Those later than the time so long before, by the calendar of the series' zone. The
    /// duration is longer than zero. One of only months goes from the last day of a month to a
    /// last day.
    Time(Duration),
    /// All before too.
    All,
}

/// Where the window of each point starts. Never before that of an earlier point.
pub(super) enum Starts {
    Points(usize),
    At(Vec<usize>),
}

impl Starts {
    fn of(&self, point: usize) -> usize {
        match self {
            Starts::Points(n) => (point + 1).saturating_sub(*n),
            Starts::At(starts) => starts[point],
        }
    }
}

impl Series {
    /// Aggregates over the window of every point. `columns` are the columns to make: the one
    /// that each is made of, the aggregate and the name. A window with fewer than `min` values
    /// gives a gap, except for [`Aggregate::Count`]. Shares the times.
    pub fn rolling(
        &self,
        window: Window,
        columns: Vec<(usize, Aggregate, Arc<str>)>,
        min: usize,
        check: Check<'_>,
    ) -> Result<Series> {
        let starts = match window {
            Window::Points(n) => Starts::Points(n),
            Window::All => Starts::Points(usize::MAX),
            Window::Time(step) => Starts::At(self.starts(step, check)?),
        };
        self.windows(&starts, columns, min, self.zone, check)
    }

    /// As [`Series::rolling`], with windows that start at `starts`. `zone` is that of the new
    /// series.
    pub(super) fn windows(
        &self,
        starts: &Starts,
        columns: Vec<(usize, Aggregate, Arc<str>)>,
        min: usize,
        zone: Option<Tz>,
        check: Check<'_>,
    ) -> Result<Series> {
        let names: Arc<[Arc<str>]> = columns.iter().map(|(.., name)| name.clone()).collect();
        check_names(&names)?;
        let mut made: Vec<_> = columns.iter().map(|_| Vec::new().into_iter()).collect();
        // Column by column, so that the values of only one are copied at a time.
        for c in 0..self.names.len() {
            let mut values = None;
            for (made, &(of, aggregate, _)) in made.iter_mut().zip(&columns) {
                if of != c {
                    continue;
                }
                let values = match &values {
                    Some(values) => values,
                    None => values.insert(self.in_one(c, check)?),
                };
                let min = min.max(1);
                let new = match aggregate {
                    Aggregate::First => {
                        self.roll(values, starts, min, Parts::<First>::new(), check)
                    }
                    Aggregate::Last => self.roll(values, starts, min, Parts::<Last>::new(), check),
                    Aggregate::Min => self.roll(values, starts, min, Parts::<Min>::new(), check),
                    Aggregate::Max => self.roll(values, starts, min, Parts::<Max>::new(), check),
                    Aggregate::Sum => self.roll(values, starts, min, Parts::<Sum>::new(), check),
                    Aggregate::Avg => self.roll(values, starts, min, Parts::<Avg>::new(), check),
                    Aggregate::Stdev => {
                        self.roll(values, starts, min, Parts::<Spread>::new(), check)
                    }
                    Aggregate::Median => self.roll(values, starts, min, Middle::default(), check),
                    Aggregate::Count => self.roll(values, starts, 0, Count, check),
                };
                *made = new?.into_iter();
            }
        }
        let chunks = self.chunks.iter().map(|chunk| {
            let columns = made.iter_mut().filter_map(Iterator::next).collect();
            Arc::new(Chunk {
                times: chunk.times.clone(),
                columns,
            })
        });
        Ok(Series::from_chunks(names, zone, chunks.collect()))
    }

    /// The first point of the window of each point that goes back by `step`.
    fn starts(&self, step: Duration, check: Check<'_>) -> Result<Vec<usize>> {
        room::<usize>(self.len(), check)?;
        let mut starts = Vec::with_capacity(self.len());
        let mut before = Before::window(step, self.zone);
        let mut times = self.times().zip(0..).peekable();
        for chunk in &self.chunks {
            check()?;
            for &time in chunk.times.iter() {
                let from = before.of(time);
                let point = starts.len();
                // Only goes on: when clocks change, `from` may be earlier than the last one.
                while times
                    .next_if(|&(t, i)| i < point && i128::from(t) <= from)
                    .is_some()
                {}
                starts.push(times.peek().map_or(point, |&(_, i)| i));
            }
        }
        Ok(starts)
    }

    /// The values of column `c`, one after the other.
    fn in_one(&self, c: usize, check: Check<'_>) -> Result<Cow<'_, [f64]>> {
        if let [chunk] = &self.chunks[..] {
            return Ok(Cow::Borrowed(chunk.column(c)));
        }
        room::<f64>(self.len(), check)?;
        let mut values = Vec::with_capacity(self.len());
        for chunk in &self.chunks {
            values.extend_from_slice(chunk.column(c));
        }
        Ok(Cow::Owned(values))
    }

    /// The result of `rolling` for each of `values`, in chunks as those of the series.
    fn roll<R: Rolling>(
        &self,
        values: &[f64],
        starts: &Starts,
        min: usize,
        mut rolling: R,
        check: Check<'_>,
    ) -> Result<Vec<Arc<Vec<f64>>>> {
        let (mut start, mut end, mut count) = (0, 0, 0);
        let mut made = Vec::with_capacity(self.chunks.len());
        for chunk in &self.chunks {
            check()?;
            let mut new = Vec::with_capacity(chunk.len());
            for _ in 0..chunk.len() {
                let v = values[end];
                if !v.is_nan() {
                    rolling.enter(end, v);
                    count += 1;
                }
                let from = starts.of(end);
                end += 1;
                while start < from {
                    let v = values[start];
                    if !v.is_nan() {
                        rolling.leave(start, v);
                        count -= 1;
                    }
                    start += 1;
                }
                new.push(match count >= min {
                    true => rolling.value(&values[..end], start, count, check)?,
                    false => f64::NAN,
                });
            }
            made.push(Arc::new(new));
        }
        Ok(made)
    }
}

/// An aggregate over a window that moves on.
trait Rolling {
    /// Adds the value `v` of point `i`, the last of the window. Not called for gaps.
    fn enter(&mut self, i: usize, v: f64);

    /// Takes out the value `v` of point `i`, the first of the window. Not called for gaps.
    fn leave(&mut self, _i: usize, _v: f64) {}

    /// The aggregate of `values[start..]`, of which `count` are not gaps.
    fn value(
        &mut self,
        values: &[f64],
        start: usize,
        count: usize,
        check: Check<'_>,
    ) -> Result<f64>;
}

struct Count;

impl Rolling for Count {
    fn enter(&mut self, _: usize, _: f64) {}

    fn value(&mut self, _: &[f64], _: usize, count: usize, _: Check<'_>) -> Result<f64> {
        Ok(count as f64)
    }
}

/// The aggregate of some values next to each other. The default is that of none.
trait Part: Copy + Default {
    fn of(v: f64) -> Self;

    /// The aggregate of these values and `later` ones.
    fn then(self, later: Self) -> Self;

    /// The result for `count` values, at least one.
    fn value(self, count: usize) -> f64;
}

/// A window in two parts, cut at `cut`. Of the front one, it has the aggregate from every point
/// to the cut; of the back one, that of all.
///
/// Each result joins two aggregates. When the front part is used up, the cut moves to the end
/// of the window, and the aggregates up to it are made anew. As every point is gone over once
/// for that, the cost per point does not grow with the window. Windows that never leave a
/// point behind need no front part.
struct Parts<P> {
    /// From the last point before the cut to the first.
    front: Vec<P>,
    cut: usize,
    back: P,
}

impl<P: Part> Parts<P> {
    fn new() -> Parts<P> {
        Parts {
            front: Vec::new(),
            cut: 0,
            back: P::default(),
        }
    }
}

impl<P: Part> Rolling for Parts<P> {
    fn enter(&mut self, _: usize, v: f64) {
        self.back = self.back.then(P::of(v));
    }

    fn value(
        &mut self,
        values: &[f64],
        start: usize,
        count: usize,
        check: Check<'_>,
    ) -> Result<f64> {
        if start > self.cut {
            let window = &values[start..];
            self.front.clear();
            room::<P>(window.len(), check)?;
            self.front.reserve(window.len());
            let mut part = P::default();
            for some in window.rchunks(CHECK_EVERY) {
                check()?;
                self.front.extend(some.iter().rev().map(|&v| {
                    if !v.is_nan() {
                        part = P::of(v).then(part);
                    }
                    part
                }));
            }
            self.cut = values.len();
            self.back = P::default();
        }
        let part = match self.cut - start {
            0 => self.back,
            points => self.front_part(points).then(self.back),
        };
        Ok(part.value(count))
    }
}

impl<P: Part> Parts<P> {
    /// The aggregate of the last `points` before the cut.
    fn front_part(&self, points: usize) -> P {
        self.front[points - 1]
    }
}

/// Aggregates that are one of the values. NaN stands for none.
macro_rules! one_of {
    ($name:ident, $then:expr) => {
        #[derive(Clone, Copy)]
        struct $name(f64);

        impl Default for $name {
            fn default() -> Self {
                $name(f64::NAN)
            }
        }

        impl Part for $name {
            fn of(v: f64) -> Self {
                $name(v)
            }

            fn then(self, later: Self) -> Self {
                let then: fn(f64, f64) -> f64 = $then;
                $name(then(self.0, later.0))
            }

            fn value(self, _: usize) -> f64 {
                self.0
            }
        }
    };
}

one_of!(First, |a, b| if a.is_nan() { b } else { a });
one_of!(Last, |a, b| if b.is_nan() { a } else { b });
one_of!(Min, f64::min);
one_of!(Max, f64::max);

impl Part for Sum {
    fn of(v: f64) -> Self {
        Sum { sum: v, lost: 0.0 }
    }

    fn then(mut self, later: Self) -> Self {
        self.add(later.sum);
        self.lost += later.lost;
        self
    }

    fn value(self, _: usize) -> f64 {
        self.total()
    }
}

#[derive(Clone, Copy, Default)]
struct Avg(Sum);

impl Part for Avg {
    fn of(v: f64) -> Self {
        Avg(Sum::of(v))
    }

    fn then(self, later: Self) -> Self {
        Avg(self.0.then(later.0))
    }

    fn value(self, count: usize) -> f64 {
        self.0.total() / count as f64
    }
}

/// The mean and the sum of the squared distances from it (Welford; joined as by Chan et al.).
///
/// The mean is kept as the distance from one of the values. So values that are large but close
/// to each other keep their digits, and equal ones give exactly 0.
#[derive(Clone, Copy, Default)]
struct Spread {
    count: f64,
    /// The first of the values.
    base: f64,
    /// The mean minus `base`.
    mean: f64,
    squares: f64,
}

impl Part for Spread {
    fn of(v: f64) -> Self {
        // An infinite value has no distance from others, so there is no result.
        let squares = if v.is_finite() { 0.0 } else { f64::NAN };
        Spread {
            count: 1.0,
            base: v,
            mean: 0.0,
            squares,
        }
    }

    fn then(self, later: Self) -> Self {
        if self.count == 0.0 {
            return later;
        }
        if later.count == 0.0 {
            return self;
        }
        let count = self.count + later.count;
        let step = (later.base - self.base) + (later.mean - self.mean);
        let share = later.count / count;
        Spread {
            count,
            base: self.base,
            mean: self.mean + step * share,
            squares: self.squares + later.squares + step * step * (self.count * share),
        }
    }

    fn value(self, count: usize) -> f64 {
        match count {
            1 => 0.0,
            _ => (self.squares / (count - 1) as f64).sqrt(),
        }
    }
}

/// A value and its point, in the order of [`f64::total_cmp`].
type Ranked = (i64, usize);

/// Turns the bits of a value into its rank, and back.
fn rank(bits: i64) -> i64 {
    bits ^ (((bits >> 63) as u64) >> 1) as i64
}

/// The values of a window in two halves: the lower one has as many as the upper one, or one
/// more. Values that have left stay until they come to the top or are too many.
#[derive(Default)]
struct Middle {
    low: BinaryHeap<Ranked>,
    high: BinaryHeap<Reverse<Ranked>>,
    /// How many of each are in the window.
    lows: usize,
    highs: usize,
    /// The first point that has not left.
    start: usize,
}

impl Middle {
    /// Makes the halves equal, with values of the window at the top of both.
    fn settle(&mut self) {
        self.drop_left();
        if self.lows > self.highs + 1 {
            self.high.extend(self.low.pop().map(Reverse));
            (self.lows, self.highs) = (self.lows - 1, self.highs + 1);
            self.drop_left();
        } else if self.lows < self.highs {
            self.low.extend(self.high.pop().map(|Reverse(v)| v));
            (self.lows, self.highs) = (self.lows + 1, self.highs - 1);
            self.drop_left();
        }
    }

    fn drop_left(&mut self) {
        while self.low.peek().is_some_and(|v| v.1 < self.start) {
            self.low.pop();
        }
        while self.high.peek().is_some_and(|v| v.0.1 < self.start) {
            self.high.pop();
        }
    }
}

impl Rolling for Middle {
    fn enter(&mut self, i: usize, v: f64) {
        let v = (rank(v.to_bits() as i64), i);
        if self.low.peek().is_none_or(|top| v < *top) {
            self.low.push(v);
            self.lows += 1;
        } else {
            self.high.push(Reverse(v));
            self.highs += 1;
        }
        self.settle();
    }

    fn leave(&mut self, i: usize, v: f64) {
        // The top of the lower half is in the window, so it tells the halves apart.
        let v = (rank(v.to_bits() as i64), i);
        match self.low.peek().is_some_and(|top| v <= *top) {
            true => self.lows -= 1,
            false => self.highs -= 1,
        }
        self.start = i + 1;
        let here = self.lows + self.highs;
        if self.low.len() + self.high.len() > 2 * here + CHECK_EVERY {
            self.low.retain(|v| v.1 > i);
            self.high.retain(|v| v.0.1 > i);
        }
        self.settle();
    }

    fn value(&mut self, _: &[f64], _: usize, count: usize, _: Check<'_>) -> Result<f64> {
        let value = |v: Option<&Ranked>| v.map_or(f64::NAN, |v| f64::from_bits(rank(v.0) as u64));
        let low = value(self.low.peek());
        Ok(match count % 2 {
            1 => between_ranks(low, low, 0.0),
            _ => between_ranks(low, value(self.high.peek().map(|v| &v.0)), 0.5),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::CHUNK_POINTS;
    use super::super::aggregate::Aggregator;
    use super::super::merge::tests::{random, sample};
    use super::*;
    use crate::{Error, SeriesBuilder, Temporal, Tz};

    const GO: Check<'_> = &|| Ok(());
    const HOUR: i64 = 3_600_000_000_000;
    const ALL: [Aggregate; 9] = [
        Aggregate::First,
        Aggregate::Last,
        Aggregate::Min,
        Aggregate::Max,
        Aggregate::Median,
        Aggregate::Count,
        Aggregate::Sum,
        Aggregate::Avg,
        Aggregate::Stdev,
    ];

    fn all() -> Vec<(usize, Aggregate, Arc<str>)> {
        ALL.map(|a| (0, a, format!("{a:?}").into())).to_vec()
    }

    fn series(times: Vec<i64>, values: Vec<f64>, zone: Option<Tz>) -> Series {
        let b = SeriesBuilder::from_columns(["a"], times, vec![values]).unwrap();
        b.zone(zone).finish().unwrap()
    }

    /// The results are those of [`Aggregator`] over the values of each window, which starts at
    /// `start(i)`: the same, or for sums and all made of them, within `off` of the value.
    #[track_caller]
    fn agrees(s: &Series, window: Window, min: usize, off: f64, start: impl Fn(usize) -> usize) {
        let new = s.rolling(window, all(), min, GO).unwrap();
        assert_eq!((new.len(), new.zone()), (s.len(), s.zone()));
        for (a, b) in new.chunks.iter().zip(&s.chunks) {
            assert!(Arc::ptr_eq(&a.times, &b.times));
        }
        let values: Vec<f64> = s.values(0).collect();
        for (c, aggregate) in ALL.into_iter().enumerate() {
            let mut slow = Aggregator::new(aggregate);
            for (i, got) in new.values(c).enumerate() {
                let window_values = &values[start(i)..=i];
                let there = window_values.iter().filter(|v| !v.is_nan()).count();
                slow.add(window_values);
                let mut want = slow.take();
                // Away from 0, the plain formula loses digits. Distances from a value do not.
                if aggregate == Aggregate::Stdev && there > 1 && want.is_finite() {
                    let first = window_values.iter().find(|v| !v.is_nan());
                    let distances: Vec<f64> =
                        window_values.iter().map(|v| v - first.unwrap()).collect();
                    slow.add(&distances);
                    want = slow.take();
                }
                if aggregate != Aggregate::Count && there < min {
                    want = f64::NAN;
                }
                let close = match c < 6 {
                    true => false,
                    false => (got - want).abs() <= off * want.abs().max(f64::MIN_POSITIVE),
                };
                assert!(
                    got == want || got.is_nan() && want.is_nan() || close,
                    "{aggregate:?} of {window:?} at {i}: {got}, not {want}"
                );
            }
        }
    }

    #[test]
    fn windows_of_points() {
        let state = &mut 3;
        let c = CHUNK_POINTS;
        for (n, points) in [
            (1, 3000),
            (2, 3000),
            (3, 40),
            (10, 3000),
            (c - 1, 2 * c + 9),
            (c, 2 * c + 9),
            (c + 1, 2 * c + 9),
            (5000, 1500),
            (usize::MAX, 1500),
            (7, 1),
            (7, 0),
        ] {
            let s = sample(state, &["a"], points);
            let start = |i: usize| (i + 1).saturating_sub(n);
            agrees(&s, Window::Points(n), n.min(3), 1e-13, start);
            agrees(&s, Window::Points(n), 1, 1e-13, start);
        }
        let s = sample(state, &["a"], 1500);
        agrees(&s, Window::All, 1, 1e-13, |_| 0);
        let gaps = series((0..3000).collect(), vec![f64::NAN; 3000], None);
        agrees(&gaps, Window::Points(5), 1, 0.0, |i| {
            (i + 1).saturating_sub(5)
        });
    }

    /// Windows of time start after the time that the calendar gives, and never go back.
    #[test]
    fn windows_of_time() {
        let state = &mut 4;
        let (spring, autumn, january) = (1_711_756_800, 1_729_900_800, 1_706_486_400);
        for (step, first, apart) in [
            ("PT1H", spring, HOUR / 12),
            ("PT90M", autumn, HOUR / 12),
            ("P1D", spring, HOUR / 12),
            ("P1D", autumn, HOUR / 12),
            ("P1M", january, HOUR / 12),
            ("P1M", january, 5 * HOUR),
            ("P3M", january, 5 * HOUR),
            ("P1Y", january, 9 * HOUR),
            ("P1M2DT3H", autumn, HOUR / 12),
            ("P1M2DT3H", autumn, 5 * HOUR),
            ("P20D", spring, HOUR / 12),
            ("P9000Y", spring, HOUR / 12),
        ] {
            let step = Duration::parse(step).unwrap();
            for name in ["Europe/Prague", "America/Havana", "Australia/Lord_Howe"] {
                for zone in [None, Tz::find(name)] {
                    let mut time = first * 1_000_000_000;
                    let times: Vec<i64> = (0..800)
                        .map(|_| {
                            time += (1 + random(state, 9) as i64) * apart;
                            time
                        })
                        .collect();
                    let value = |_: &i64| match random(state, 5) {
                        0 => f64::NAN,
                        v => v as f64,
                    };
                    let values = times.iter().map(value).collect();
                    let s = series(times.clone(), values, zone);
                    let back = step.negate().unwrap();
                    let mut starts: Vec<usize> = Vec::new();
                    for (i, &t) in times.iter().enumerate() {
                        let t = match zone {
                            Some(zone) => Temporal::at_instant_in(t.into(), zone),
                            None => Temporal::from_epoch_nanos(t.into()),
                        };
                        let t = t.unwrap();
                        // From the last day of a month, months go to a day before the first of one.
                        let day = |days| Duration::from_nanos(0, days, 0).unwrap();
                        let next = t.plus(&day(1)).unwrap();
                        let only_months = step.days == 0 && step.seconds == 0 && step.months > 0;
                        let from = match next.field("day") {
                            Some(crate::Value::Int(1)) if only_months => {
                                next.plus(&back).unwrap().plus(&day(-1)).unwrap()
                            }
                            _ => t.plus(&back).unwrap(),
                        };
                        let last = starts.last().copied().unwrap_or(0);
                        let earlier = |&&t: &&i64| {
                            let t = Temporal::from_epoch_nanos(t.into()).unwrap();
                            t.cypher_cmp(&from) != Some(std::cmp::Ordering::Greater)
                        };
                        let more = times[last..i].iter().take_while(earlier).count();
                        starts.push(last + more);
                    }
                    for min in [1, 4] {
                        agrees(&s, Window::Time(step), min, 1e-13, |i| starts[i]);
                    }
                }
            }
        }
    }

    /// Values that are close to each other but far from 0, and long series, lose no digits.
    #[test]
    fn large_values_keep_their_digits() {
        let state = &mut 6;
        let mut price = 1e9;
        let prices: Vec<f64> = (0..6000)
            .map(|_| {
                price += random(state, 201) as f64 / 1e4 - 0.01;
                price
            })
            .collect();
        let s = series((0..6000).collect(), prices, None);
        for n in [2, 20, 1500] {
            agrees(&s, Window::Points(n), 1, 1e-12, |i| {
                (i + 1).saturating_sub(n)
            });
        }
    }

    #[test]
    fn what_has_left_leaves_no_trace() {
        for huge in [1e300, -1e300, f64::INFINITY, f64::NEG_INFINITY] {
            let mut values: Vec<f64> = (0..3000).map(|i| f64::from(i % 7) * 0.1).collect();
            values[1000] = huge;
            values[1010] = -huge;
            let s = series((0..3000).collect(), values.clone(), None);
            for n in [1, 5, 50] {
                agrees(&s, Window::Points(n), 1, 1e-13, |i| {
                    (i + 1).saturating_sub(n)
                });
            }
        }
    }

    #[test]
    fn equal_values_have_no_deviation() {
        for v in [0.1, 1e9 + 0.1, 1e-300, 1e300] {
            let s = series((0..5000).collect(), vec![v; 5000], None);
            let stdev = vec![(0, Aggregate::Stdev, "a".into())];
            for window in [Window::Points(3), Window::Points(700), Window::All] {
                let new = s.rolling(window, stdev.clone(), 1, GO).unwrap();
                assert!(new.values(0).all(|v| v == 0.0));
            }
        }
    }

    /// The median also when values only fall or rise, so that those that have left stay deep in
    /// one half.
    #[test]
    fn medians_of_trends() {
        for sign in [1.0, -1.0] {
            let values = (0..6000).map(|i| sign * f64::from(i)).collect();
            let s = series((0..6000).collect(), values, None);
            let median = vec![(0, Aggregate::Median, "a".into())];
            let new = s.rolling(Window::Points(100), median, 100, GO).unwrap();
            let want = (0..6000).map(|i| match i {
                0..99 => f64::NAN,
                _ => sign * (f64::from(i) - 49.5),
            });
            assert!(
                new.values(0)
                    .zip(want)
                    .all(|(a, b)| a == b || a.is_nan() && b.is_nan())
            );
        }
        assert!([1.5, -1.5, 0.0, -0.0, f64::INFINITY].iter().all(|v| {
            f64::from_bits(rank(rank(v.to_bits() as i64)) as u64).to_bits() == v.to_bits()
        }));
    }

    #[test]
    fn long_work_can_be_stopped() {
        let s = series((0..5000).collect(), vec![1.0; 5000], None);
        let calls = std::cell::Cell::new(0);
        for (window, least) in [
            (Window::All, 6),
            (Window::Points(4000), 10),
            (Window::Time(Duration::parse("P1D").unwrap()), 11),
        ] {
            for aggregate in [Aggregate::Sum, Aggregate::Median] {
                let stop_at = |at| {
                    calls.set(0);
                    s.rolling(window, vec![(0, aggregate, "a".into())], 1, &|| {
                        calls.set(calls.get() + 1);
                        match calls.get() == at {
                            true => Err(Error::Cancelled("stop".into())),
                            false => Ok(()),
                        }
                    })
                };
                assert!(stop_at(0).is_ok());
                let all = calls.get();
                assert!(
                    all >= least || aggregate == Aggregate::Median && all >= 6,
                    "{all}"
                );
                assert!((1..=all).all(|at| stop_at(at).is_err()));
            }
        }
    }
}

//! One series with the points of several.
//!
//! * [`walk`] goes over the points of all series in time order.
//! * [`Points`] collects them into chunks, and shares those that come whole.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::ops::Range;
use std::sync::Arc;

use super::{CHUNK_POINTS, Chunk, Series, SeriesPoint};
use crate::interrupt::{CHECK_EVERY, Check};
use crate::temporal::Temporal;
use crate::tz::Tz;
use crate::{Error, Result};

/// What [`Series::merge`] gives for a column in which several series have a value at one time.
/// Gaps do not count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Overlap {
    /// The value of the last of the series.
    #[default]
    Last,
    /// The value of the first.
    First,
    Sum,
    Avg,
    Min,
    Max,
    /// None: the merge fails.
    Error,
}

impl Series {
    /// The points of all `series`, with every column that one of them has, in the order in
    /// which they first come. A column that a series does not have is a gap at its points.
    /// `zone` is that of the new series. Chunks without points of other series between
    /// theirs are shared, unless they are short. Panics if there are no series.
    pub fn merge(
        series: &[&Series],
        overlap: Overlap,
        zone: Option<Tz>,
        check: Check<'_>,
    ) -> Result<Series> {
        assert!(!series.is_empty(), "a series to merge");
        let mut names: Vec<Arc<str>> = Vec::new();
        let mut places: HashMap<Arc<str>, usize> = HashMap::new();
        // For each series, the new places of its columns.
        let mut columns: Vec<Vec<usize>> = Vec::with_capacity(series.len());
        for s in series {
            let place = |name: &Arc<str>| {
                *places.entry(name.clone()).or_insert_with(|| {
                    names.push(name.clone());
                    names.len() - 1
                })
            };
            columns.push(s.names.iter().map(place).collect());
        }

        let mut points = Points::new(names.len());
        let mut values = vec![f64::NAN; names.len()];
        let mut counts = vec![0u32; names.len()];
        walk(series, check, |step| {
            let (time, together) = match step {
                Step::Run(s, chunk, range) => {
                    points.run(chunk, range, &columns[s]);
                    return Ok(());
                }
                Step::Together(time, together) => (time, together),
            };
            values.fill(f64::NAN);
            counts.fill(0);
            for &(s, point) in together {
                for (&to, v) in columns[s].iter().zip(point.values()) {
                    if v.is_nan() {
                        continue;
                    }
                    let so_far = &mut values[to];
                    counts[to] += 1;
                    *so_far = match overlap {
                        _ if counts[to] == 1 => v,
                        Overlap::Last => v,
                        Overlap::First => *so_far,
                        Overlap::Sum | Overlap::Avg => *so_far + v,
                        Overlap::Min => so_far.min(v),
                        Overlap::Max => so_far.max(v),
                        Overlap::Error => {
                            let time = Temporal::from_epoch_nanos(time.into())?;
                            return Err(Error::Runtime(format!(
                                "two series have a value of `{}` at {time}",
                                names[to]
                            )));
                        }
                    };
                }
            }
            if overlap == Overlap::Avg {
                for (v, &count) in values.iter_mut().zip(&counts) {
                    *v /= f64::from(count.max(1));
                }
            }
            points.push(time, &values);
            Ok(())
        })?;
        Ok(Series::from_chunks(names.into(), zone, points.finish()))
    }
}

/// A step of [`walk`].
pub(super) enum Step<'a, 'w> {
    /// Points of a chunk of the series with this index, at times that no other series has.
    Run(usize, &'a Arc<Chunk>, Range<usize>),
    /// The points of two or more series at one time, with the indexes of the series, ascending.
    Together(i64, &'w [(usize, SeriesPoint<'a>)]),
}

/// Goes over the points of all `series` in time order, a chunk or less at a time.
pub(super) fn walk<'a>(
    series: &[&'a Series],
    check: Check<'_>,
    mut step: impl FnMut(Step<'a, '_>) -> Result<()>,
) -> Result<()> {
    // Of each series, the chunk and the place in it of the next point.
    let mut next = vec![(0, 0); series.len()];
    // The times of those points.
    let mut queue: BinaryHeap<Reverse<(i64, usize)>> = (series.iter().enumerate())
        .filter_map(|(i, s)| Some(Reverse((s.first_time()?, i))))
        .collect();
    let mut together: Vec<(usize, SeriesPoint<'a>)> = Vec::new();
    let mut unchecked = CHECK_EVERY;
    while let Some(Reverse((time, i))) = queue.pop() {
        let other = queue.peek().map(|&Reverse((time, _))| time);
        if other == Some(time) {
            together.clear();
            let mut of = Some(i);
            while let Some(i) = of {
                let (c, at) = &mut next[i];
                let chunk = &series[i].chunks[*c];
                together.push((i, SeriesPoint { chunk, at: *at }));
                *at += 1;
                if *at == chunk.len() {
                    (*c, *at) = (*c + 1, 0);
                }
                of = match queue.peek() {
                    Some(&Reverse((t, i))) if t == time => {
                        queue.pop();
                        Some(i)
                    }
                    _ => None,
                };
            }
            unchecked += together.len();
            if unchecked >= CHECK_EVERY {
                check()?;
                unchecked = 0;
            }
            step(Step::Together(time, &together))?;
            for &(i, _) in &together {
                let (c, at) = next[i];
                if let Some(chunk) = series[i].chunks.get(c) {
                    queue.push(Reverse((chunk.times[at], i)));
                }
            }
            continue;
        }
        // All points of the series up to the next one of another.
        let (mut c, mut at) = next[i];
        while let Some(chunk) = series[i].chunks.get(c) {
            let end = match other {
                Some(t) if chunk.last_time() >= t => at + points_before(&chunk.times[at..], t),
                _ => chunk.len(),
            };
            if end > at {
                unchecked += end - at;
                if unchecked >= CHECK_EVERY {
                    check()?;
                    unchecked = 0;
                }
                step(Step::Run(i, chunk, at..end))?;
            }
            if end < chunk.len() {
                queue.push(Reverse((chunk.times[end], i)));
                at = end;
                break;
            }
            (c, at) = (c + 1, 0);
        }
        next[i] = (c, at);
    }
    Ok(())
}

/// How many of the ascending `times` are before `time`. Fast when there are few.
pub(super) fn points_before(times: &[i64], time: i64) -> usize {
    let mut step = 1;
    while step < times.len() && times[step] < time {
        step *= 2;
    }
    let from = step / 2;
    let to = times.len().min(step + 1);
    from + times[from..to].partition_point(|&t| t < time)
}

/// Collects points in time order into chunks.
pub(crate) struct Points {
    chunks: Vec<Arc<Chunk>>,
    /// Points that do not fill a chunk yet.
    times: Vec<i64>,
    columns: Vec<Vec<f64>>,
}

impl Points {
    pub fn new(columns: usize) -> Points {
        Points {
            chunks: Vec::new(),
            times: Vec::new(),
            columns: vec![Vec::new(); columns],
        }
    }

    pub fn push(&mut self, time: i64, values: &[f64]) {
        self.times.push(time);
        for (column, &v) in self.columns.iter_mut().zip(values) {
            column.push(v);
        }
        if self.times.len() == CHUNK_POINTS {
            self.flush();
        }
    }

    /// Adds the points `range` of `chunk`. Its first columns go to the places `columns`, the
    /// others are gaps.
    pub fn run(&mut self, chunk: &Arc<Chunk>, range: Range<usize>, columns: &[usize]) {
        // Short chunks are copied, so that many of them do not stay as many.
        if range.len() == chunk.len() && chunk.len() >= CHUNK_POINTS / 2 {
            self.flush();
            self.chunks.push(self.whole(chunk, columns));
            return;
        }
        self.copy(chunk, range, columns);
    }

    /// [`Self::run`], which copies the points in any case, so that chunks become full.
    pub fn copy(&mut self, chunk: &Chunk, mut range: Range<usize>, columns: &[usize]) {
        while !range.is_empty() {
            let len = range.len().min(CHUNK_POINTS - self.times.len());
            let part = range.start..range.start + len;
            self.times.extend_from_slice(&chunk.times[part.clone()]);
            for (&to, values) in columns.iter().zip(&chunk.columns) {
                self.columns[to].extend_from_slice(&values[part.clone()]);
            }
            if columns.len() < self.columns.len() {
                let points = self.times.len();
                self.columns
                    .iter_mut()
                    .for_each(|c| c.resize(points, f64::NAN));
            }
            if self.times.len() == CHUNK_POINTS {
                self.flush();
            }
            range.start += len;
        }
    }

    /// `chunk` with its columns at the places `columns`. Shares what it can.
    fn whole(&self, chunk: &Arc<Chunk>, columns: &[usize]) -> Arc<Chunk> {
        let width = self.columns.len();
        if chunk.columns.len() == width && columns.iter().copied().eq(0..width) {
            return chunk.clone();
        }
        let mut new = vec![None; width];
        for (&to, values) in columns.iter().zip(&chunk.columns) {
            new[to] = Some(values.clone());
        }
        let mut gaps = None;
        let mut gaps = || {
            gaps.get_or_insert_with(|| Arc::new(vec![f64::NAN; chunk.len()]))
                .clone()
        };
        let columns = new.into_iter().map(|c| c.unwrap_or_else(&mut gaps));
        Arc::new(Chunk {
            times: chunk.times.clone(),
            columns: columns.collect(),
        })
    }

    fn flush(&mut self) {
        if self.times.is_empty() {
            return;
        }
        let columns = self.columns.iter().map(|c| c.to_vec()).collect();
        let chunk = Chunk::new(self.times.to_vec(), columns);
        self.chunks.push(Arc::new(chunk));
        self.times.clear();
        self.columns.iter_mut().for_each(Vec::clear);
    }

    pub fn finish(mut self) -> Vec<Arc<Chunk>> {
        self.flush();
        self.chunks
    }
}

#[cfg(test)]
pub(super) mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::SeriesBuilder;

    const GO: Check<'_> = &|| Ok(());
    const RULES: [Overlap; 6] = [
        Overlap::Last,
        Overlap::First,
        Overlap::Sum,
        Overlap::Avg,
        Overlap::Min,
        Overlap::Max,
    ];

    /// Pseudo-random numbers below `n`.
    pub(in crate::series) fn random(state: &mut u64, n: u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 33) % n
    }

    /// A series of up to `points` points with small whole numbers as values, of which some
    /// are gaps, at times that series made with another state often have too. It may start
    /// and end within a chunk.
    pub(in crate::series) fn sample(state: &mut u64, names: &[&str], points: usize) -> Series {
        let mut b = SeriesBuilder::new(names.iter().copied()).unwrap();
        let mut time = random(state, 3000) as i64;
        // Dense in some series, sparse in others.
        let step = 1 + random(state, 4) * random(state, 4);
        for _ in 0..points {
            time += 1 + random(state, step) as i64;
            let value = |_| match random(state, 5) {
                0 => f64::NAN,
                v => v as f64,
            };
            let values: Vec<f64> = names.iter().map(value).collect();
            b.push(time, &values).unwrap();
        }
        let s = b.finish().unwrap();
        let cut = random(state, 1 + points as u64 / 2) as usize;
        s.slice(cut..points - cut / 3)
    }

    /// The points by time, with a value or none for each column.
    pub(in crate::series) fn table(s: &Series) -> Vec<(i64, Vec<Option<f64>>)> {
        assert!(s.times().is_sorted_by(|a, b| a < b));
        s.points()
            .map(|p| {
                let values = p.values().map(|v| (!v.is_nan()).then_some(v));
                (p.time(), values.collect())
            })
            .collect()
    }

    /// Every rule gives what a map from times to the values there does.
    #[test]
    fn merges_as_a_plain_map_does() {
        let state = &mut 7;
        for round in 0..60 {
            let columns: [&[&str]; 4] = [&["a", "b"], &["b"], &["c", "a"], &["a", "b"]];
            let points = [0, 1, 30, 1500, 4000];
            let series: Vec<Series> = (0..1 + round % 5)
                .map(|_| {
                    let columns = columns[random(state, 4) as usize];
                    let points = points[random(state, 5) as usize];
                    sample(state, columns, points)
                })
                .collect();
            let mut names: Vec<Arc<str>> = Vec::new();
            for name in series.iter().flat_map(Series::names) {
                if !names.contains(name) {
                    names.push(name.clone());
                }
            }
            let mut all: BTreeMap<i64, Vec<Vec<f64>>> = BTreeMap::new();
            for s in &series {
                for p in s.points() {
                    let at = all
                        .entry(p.time())
                        .or_insert_with(|| vec![Vec::new(); names.len()]);
                    for (name, v) in s.names().iter().zip(p.values()) {
                        if !v.is_nan() {
                            at[names.iter().position(|n| n == name).unwrap()].push(v);
                        }
                    }
                }
            }
            let refs: Vec<&Series> = series.iter().collect();
            for rule in RULES {
                let settle = |v: &Vec<f64>| {
                    let sum: f64 = v.iter().sum();
                    let first = *v.first()?;
                    Some(match rule {
                        Overlap::Last => *v.last()?,
                        Overlap::First => first,
                        Overlap::Sum => sum,
                        Overlap::Avg => sum / v.len() as f64,
                        Overlap::Min => v.iter().copied().fold(first, f64::min),
                        Overlap::Max => v.iter().copied().fold(first, f64::max),
                        Overlap::Error => unreachable!(),
                    })
                };
                let want: Vec<_> = all
                    .iter()
                    .map(|(&t, v)| (t, v.iter().map(settle).collect::<Vec<_>>()))
                    .collect();
                let merged = Series::merge(&refs, rule, None, GO).unwrap();
                assert_eq!(merged.names(), names);
                assert!(table(&merged) == want, "round {round}, {rule:?}");
            }
            let clash = all.values().flatten().any(|v| v.len() > 1);
            let merged = Series::merge(&refs, Overlap::Error, None, GO);
            assert_eq!(merged.is_err(), clash, "round {round}");
        }
    }

    /// Points at `times`, all of value 1.
    fn ones(names: &[&str], times: Range<i64>) -> Series {
        let len = times.clone().count();
        let columns = vec![vec![1.0; len]; names.len()];
        SeriesBuilder::from_columns(names.iter().copied(), times.collect(), columns)
            .unwrap()
            .finish()
            .unwrap()
    }

    #[test]
    fn chunks_with_no_other_points_between_are_shared() {
        const C: i64 = CHUNK_POINTS as i64;
        let merge = |s: &[&Series]| Series::merge(s, Overlap::Error, None, GO).unwrap();
        let shared = |new: &Series, old: &Series| {
            let same = |c: &&Arc<Chunk>| new.chunks.iter().any(|n| Arc::ptr_eq(n, c));
            old.chunks.iter().filter(same).count()
        };
        // One after the other, in any order, and one in a pause of the other.
        let (a, b) = (ones(&["a"], 0..3 * C), ones(&["a"], 4 * C..6 * C));
        let merged = merge(&[&b, &a]);
        assert_eq!((shared(&merged, &a), shared(&merged, &b)), (3, 2));
        assert_eq!(merged.chunks.len(), 5);
        let pause = merge(&[&merged, &ones(&["a"], 3 * C + 5..3 * C + 10)]);
        assert_eq!((shared(&pause, &merged), pause.chunks.len()), (5, 6));
        // Only the chunk with a point of another series in it is copied.
        let a = ones(&["a"], 0..3 * C).filter(0, |_| true, GO).unwrap();
        let b = ones(&["a"], 5 * C / 2..5 * C / 2 + 1);
        let merged = Series::merge(&[&a, &b], Overlap::Last, None, GO).unwrap();
        assert_eq!((shared(&merged, &a), merged.len()), (2, a.len()));
        // With other columns, the times and values are shared, and one column of gaps.
        let (a, b) = (ones(&["a"], 0..C), ones(&["b", "c", "a"], C..2 * C));
        let merged = merge(&[&a, &b]);
        assert_eq!(shared(&merged, &a), 0);
        let [first, second] = &merged.chunks[..] else {
            panic!("two chunks")
        };
        assert!(Arc::ptr_eq(&first.times, &a.chunks[0].times));
        assert!(Arc::ptr_eq(&first.columns[0], &a.chunks[0].columns[0]));
        assert!(Arc::ptr_eq(&first.columns[1], &first.columns[2]));
        assert!(Arc::ptr_eq(&second.columns[0], &b.chunks[0].columns[2]));
    }

    #[test]
    fn many_short_series_make_full_chunks() {
        let series: Vec<Series> = (0..1000)
            .map(|i| ones(&["a"], i * 10..i * 10 + 10))
            .collect();
        let refs: Vec<&Series> = series.iter().collect();
        let merged = Series::merge(&refs, Overlap::Error, None, GO).unwrap();
        assert_eq!((merged.len(), merged.chunks.len()), (10_000, 10));
        // The same times in all.
        let refs = vec![&series[0]; 1000];
        let merged = Series::merge(&refs, Overlap::Sum, None, GO).unwrap();
        assert_eq!(merged.len(), 10);
        assert!(merged.values(0).all(|v| v == 1000.0));
    }

    #[test]
    fn counts_points_before_a_time() {
        let times: Vec<i64> = (0..40).map(|i| i * 2).collect();
        for len in 0..times.len() {
            for t in -1..80 {
                let want = times[..len].iter().filter(|&&x| x < t).count();
                assert_eq!(points_before(&times[..len], t), want, "{len} {t}");
            }
        }
    }

    #[test]
    fn long_work_can_be_stopped() {
        let a = ones(&["a"], 0..5000);
        for b in [ones(&["a"], 0..5000), ones(&["a"], 5000..9000)] {
            let calls = std::cell::Cell::new(0);
            let stop_at = |at| {
                calls.set(0);
                Series::merge(&[&a, &b], Overlap::Sum, None, &|| {
                    calls.set(calls.get() + 1);
                    match calls.get() == at {
                        true => Err(Error::Cancelled("stop".into())),
                        false => Ok(()),
                    }
                })
            };
            assert!(stop_at(0).is_ok());
            let all = calls.get();
            assert!(all >= 7, "{all}");
            assert!((1..=all).all(|at| stop_at(at).is_err()));
        }
    }
}

//! One series with the columns of several, side by side.

use std::sync::Arc;

use super::merge::{Points, Step, points_before, walk};
use super::{Chunk, Fill, Series, between, check_names, same_parts};
use crate::Result;
use crate::interrupt::Check;
use crate::tz::Tz;

/// The times that [`Series::join`] keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Join {
    /// Those of any of the series.
    #[default]
    Outer,
    /// Those that all of them have.
    Inner,
    /// Those of the first series.
    Left,
}

impl Series {
    /// The columns of all `series` in their order, called `names`, at the times that `how`
    /// tells. Where a series has no point at a time, its columns are gaps, or what `fill`
    /// makes of its points before and after, as far as there are any; gaps in those count as
    /// values. Its own gaps stay.
    ///
    /// Times and values are shared where the chunks have the same points. `zone` is that of
    /// the new series. Panics if there are no series, or not a name for each column.
    pub fn join(
        series: &[&Series],
        names: Vec<Arc<str>>,
        how: Join,
        fill: Option<Fill>,
        zone: Option<Tz>,
        check: Check<'_>,
    ) -> Result<Series> {
        let width = series.iter().map(|s| s.names.len()).sum();
        assert_eq!(names.len(), width, "a name per column");
        check_names(&names)?;

        let times = joined_times(series, how, check)?;
        let mut columns: Vec<Vec<Arc<Vec<f64>>>> =
            times.iter().map(|_| Vec::with_capacity(width)).collect();
        for s in series {
            let mut next = Next::new(s);
            for (times, columns) in times.iter().zip(&mut columns) {
                check()?;
                next.columns(times, fill, columns);
            }
        }
        let chunks = times.into_iter().zip(columns);
        let chunks = chunks.map(|(times, columns)| Arc::new(Chunk { times, columns }));
        Ok(Series::from_chunks(names.into(), zone, chunks.collect()))
    }
}

/// The times of the join of `series`, in chunks.
pub(super) fn joined_times(
    series: &[&Series],
    how: Join,
    check: Check<'_>,
) -> Result<Vec<Arc<Vec<i64>>>> {
    let first = series[0];
    let mut same = true;
    if how != Join::Left {
        for s in &series[1..] {
            check()?;
            same = same && first.len() == s.len() && same_parts(first, s, Chunk::times, equal);
        }
    }
    let chunks = if same {
        &first.chunks
    } else {
        let mut points = Points::new(0);
        walk(series, check, |step| {
            match step {
                Step::Run(_, chunk, range) if how == Join::Outer => points.run(chunk, range, &[]),
                Step::Together(time, together)
                    if how == Join::Outer || together.len() == series.len() =>
                {
                    points.push(time, &[]);
                }
                _ => {}
            }
            Ok(())
        })?;
        &points.finish()
    };
    Ok(chunks.iter().map(|c| c.times.clone()).collect())
}

/// Whether two slices are equal, at once if they are the same memory.
fn equal(a: &[i64], b: &[i64]) -> bool {
    std::ptr::eq(a, b) || a == b
}

/// Goes over a series along ascending times.
pub(super) struct Next<'a> {
    series: &'a Series,
    /// The first point that is not before the last time asked for: its chunk, and the place in
    /// it. After the last point, the number of chunks, and 0.
    pub chunk: usize,
    pub at: usize,
    /// A place per time of the last chunk of times.
    places: Vec<Place>,
}

/// Where a time is in a series.
struct Place {
    time: i64,
    /// As in [`Next`].
    chunk: usize,
    at: usize,
    /// Whether the point there is at the time, and not after it.
    exact: bool,
}

impl<'a> Next<'a> {
    pub fn new(series: &'a Series) -> Next<'a> {
        Next {
            series,
            chunk: 0,
            at: 0,
            places: Vec::new(),
        }
    }

    /// Goes on to the first point at `time` or after it.
    pub fn seek(&mut self, time: i64) {
        let chunks = &self.series.chunks;
        let ahead = chunks[self.chunk..].iter();
        let skip = ahead.take_while(|c| c.last_time() < time).count();
        if skip > 0 {
            (self.chunk, self.at) = (self.chunk + skip, 0);
        }
        if let Some(chunk) = chunks.get(self.chunk) {
            self.at += points_before(&chunk.times[self.at..], time);
        }
    }

    /// Adds the values at `times` to `columns`, one after the other.
    pub fn columns(&mut self, times: &[i64], fill: Option<Fill>, columns: &mut Vec<Arc<Vec<f64>>>) {
        let (s, width) = (self.series, self.series.names.len());
        self.seek(times[0]);
        if self.starts_with(times) {
            self.run(times.len(), columns);
            return;
        }
        self.places.clear();
        for &time in times {
            self.seek(time);
            let (chunk, at) = (self.chunk, self.at);
            let exact = s.chunks.get(chunk).is_some_and(|c| c.times[at] == time);
            self.places.push(Place {
                time,
                chunk,
                at,
                exact,
            });
        }
        if fill.is_none() && !self.places.iter().any(|p| p.exact) {
            let gaps = Arc::new(vec![f64::NAN; times.len()]);
            columns.extend(std::iter::repeat_n(gaps, width));
            return;
        }
        for c in 0..width {
            let value = |p: &Place| match (p.exact, fill) {
                (true, _) => s.chunks[p.chunk].columns[c][p.at],
                (false, None) => f64::NAN,
                (false, Some(fill)) => p.filled(s, c, fill).unwrap_or(f64::NAN),
            };
            columns.push(Arc::new(self.places.iter().map(value).collect()));
        }
    }

    /// Adds the values of the next `len` points to `columns`, shared if they are a chunk.
    pub fn run(&self, len: usize, columns: &mut Vec<Arc<Vec<f64>>>) {
        let from = (self.series.start(self.chunk) + self.at) as i128;
        let width = self.series.names.len();
        columns.extend((0..width).map(|c| self.series.window(c, from, len)));
    }

    /// Whether the next points are at `times`, without others between.
    pub fn starts_with(&self, mut times: &[i64]) -> bool {
        let mut at = self.at;
        for chunk in &self.series.chunks[self.chunk..] {
            let len = times.len().min(chunk.len() - at);
            if !equal(&chunk.times[at..at + len], &times[..len]) {
                return false;
            }
            times = &times[len..];
            if times.is_empty() {
                return true;
            }
            at = 0;
        }
        false
    }
}

impl Place {
    /// What `fill` gives here for column `c` of `s`, which has no point at the time.
    fn filled(&self, s: &Series, c: usize, fill: Fill) -> Option<f64> {
        let point = |chunk: &Chunk, at: usize| (chunk.times[at], chunk.columns[c][at]);
        let before = || match self.at {
            0 => {
                let chunk = &s.chunks[self.chunk.checked_sub(1)?];
                Some(point(chunk, chunk.len() - 1))
            }
            at => Some(point(&s.chunks[self.chunk], at - 1)),
        };
        let after = || Some(point(s.chunks.get(self.chunk)?, self.at));
        match fill {
            Fill::Value(v) => Some(v),
            Fill::Previous => Some(before()?.1),
            Fill::Next => Some(after()?.1),
            Fill::Linear => {
                let ((from, a), (to, b)) = (before()?, after()?);
                let since = |t: i64| (i128::from(t) - i128::from(from)) as f64;
                Some(between(a, b, since(self.time) / since(to)))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::super::CHUNK_POINTS;
    use super::super::merge::tests::{random, sample, table};
    use super::*;
    use crate::{Error, SeriesBuilder};

    const GO: Check<'_> = &|| Ok(());
    const HOW: [Join; 3] = [Join::Outer, Join::Inner, Join::Left];

    fn names(n: usize) -> Vec<Arc<str>> {
        (0..n).map(|i| format!("c{i}").into()).collect()
    }

    fn join(series: &[&Series], how: Join, fill: Option<Fill>) -> Series {
        let width = series.iter().map(|s| s.names().len()).sum();
        Series::join(series, names(width), how, fill, None, GO).unwrap()
    }

    /// Every way to join and to fill gives what looking up each time in maps does.
    #[test]
    fn joins_as_plain_maps_do() {
        let state = &mut 11;
        for round in 0..60 {
            let mut series: Vec<Series> = (0..1 + round % 4)
                .map(|_| {
                    let columns: [&[&str]; 2] = [&["a", "b"], &["a"]];
                    let columns = columns[random(state, 2) as usize];
                    let points = [0, 1, 30, 1500, 4000][random(state, 5) as usize];
                    sample(state, columns, points)
                })
                .collect();
            // Often one with the times of another, also with chunks cut in other places.
            if round % 3 > 0 {
                let same = series[0].shift_values(1, GO).unwrap();
                series.push(match round % 3 {
                    1 => same,
                    _ => {
                        let mut b = SeriesBuilder::new(same.names().iter().cloned()).unwrap();
                        b.push(i64::MIN, &vec![0.0; same.names().len()]).unwrap();
                        for p in same.points() {
                            b.push(p.time(), &p.values().collect::<Vec<_>>()).unwrap();
                        }
                        b.finish().unwrap().slice(1..same.len() + 1)
                    }
                });
            }
            let maps: Vec<BTreeMap<i64, Vec<f64>>> = series
                .iter()
                .map(|s| {
                    s.points()
                        .map(|p| (p.time(), p.values().collect()))
                        .collect()
                })
                .collect();
            let refs: Vec<&Series> = series.iter().collect();
            for how in HOW {
                let all: BTreeSet<i64> = maps.iter().flat_map(|m| m.keys().copied()).collect();
                let times: Vec<i64> = all
                    .into_iter()
                    .filter(|t| match how {
                        Join::Outer => true,
                        Join::Inner => maps.iter().all(|m| m.contains_key(t)),
                        Join::Left => maps[0].contains_key(t),
                    })
                    .collect();
                for fill in [
                    None,
                    Some(Fill::Previous),
                    Some(Fill::Next),
                    Some(Fill::Linear),
                    Some(Fill::Value(-1.0)),
                ] {
                    let value = |s: usize, c: usize, t: i64| {
                        if let Some(point) = maps[s].get(&t) {
                            return point[c];
                        }
                        let before = maps[s].range(..t).next_back().map(|(&t, v)| (t, v[c]));
                        let after = maps[s].range(t..).next().map(|(&t, v)| (t, v[c]));
                        match (fill, before, after) {
                            (Some(Fill::Previous), Some((_, v)), _) => v,
                            (Some(Fill::Next), _, Some((_, v))) => v,
                            (Some(Fill::Value(v)), ..) => v,
                            (Some(Fill::Linear), Some((from, a)), Some((to, b))) => {
                                a + (b - a) * ((t - from) as f64 / (to - from) as f64)
                            }
                            _ => f64::NAN,
                        }
                    };
                    let row = |&t: &i64| {
                        let columns = (0..series.len())
                            .flat_map(|s| (0..series[s].names().len()).map(move |c| (s, c)));
                        let values = columns.map(|(s, c)| value(s, c, t));
                        (t, values.map(|v| (!v.is_nan()).then_some(v)).collect())
                    };
                    let want: Vec<(i64, Vec<Option<f64>>)> = times.iter().map(row).collect();
                    let joined = join(&refs, how, fill);
                    assert!(table(&joined) == want, "round {round}, {how:?}, {fill:?}");
                }
            }
        }
    }

    fn up_to(len: usize) -> Series {
        let mut b = SeriesBuilder::new(["a", "b"]).unwrap();
        for i in 0..len {
            b.push(i as i64, &[i as f64, 1.0]).unwrap();
        }
        b.finish().unwrap()
    }

    /// Whether the times of `new` are those of `old`, and its columns from `at` on.
    fn shares(new: &Chunk, old: &Chunk, at: usize) -> bool {
        Arc::ptr_eq(&new.times, &old.times)
            && (old.columns.iter().zip(&new.columns[at..])).all(|(a, b)| Arc::ptr_eq(a, b))
    }

    #[test]
    fn equal_times_copy_nothing() {
        let a = up_to(3 * CHUNK_POINTS + 7);
        let b = a.shift_values(1, GO).unwrap();
        for how in HOW {
            let joined = join(&[&a, &b, &a], how, None);
            assert_eq!(joined.chunks.len(), 4);
            for (c, new) in joined.chunks.iter().enumerate() {
                assert!(shares(new, &a.chunks[c], 0) && shares(new, &b.chunks[c], 2));
                assert!(shares(new, &a.chunks[c], 4));
            }
        }
        // With chunks cut in other places, the first series is shared.
        let cut = up_to(3 * CHUNK_POINTS + 10).slice(3..usize::MAX);
        let cut = cut
            .move_times(|t| Ok(t - 3), Default::default(), GO)
            .unwrap();
        for how in HOW {
            let joined = join(&[&a, &cut], how, None);
            assert!((joined.chunks.iter().zip(&a.chunks)).all(|(new, old)| shares(new, old, 0)));
            assert!(joined.values(2).eq(cut.values(0)));
        }
    }

    #[test]
    fn equal_stretches_are_shared() {
        // The same history, and later points in one of them.
        let (a, longer) = (up_to(2 * CHUNK_POINTS), up_to(3 * CHUNK_POINTS));
        let joined = join(&[&a, &longer], Join::Left, None);
        assert!((0..2).all(|c| shares(&joined.chunks[c], &a.chunks[c], 0)));
        assert!((0..2).all(|c| {
            let new = &joined.chunks[c].columns[2..];
            (new.iter().zip(&longer.chunks[c].columns)).all(|(a, b)| Arc::ptr_eq(a, b))
        }));
        let joined = join(&[&a, &longer], Join::Outer, None);
        assert!(shares(&joined.chunks[2], &longer.chunks[2], 2));
        assert!(joined.chunks[2].columns[0].iter().all(|v| v.is_nan()));
    }

    #[test]
    fn names_must_differ() {
        let a = up_to(1);
        let names = ["a", "b", "b", "a"].map(Arc::from).to_vec();
        assert!(Series::join(&[&a, &a], names, Join::Outer, None, None, GO).is_err());
    }

    #[test]
    fn long_work_can_be_stopped() {
        let (a, b) = (up_to(5000), up_to(4000));
        let calls = std::cell::Cell::new(0);
        let stop_at = |at| {
            calls.set(0);
            Series::join(&[&a, &b], names(4), Join::Outer, None, None, &|| {
                calls.set(calls.get() + 1);
                match calls.get() == at {
                    true => Err(Error::Cancelled("stop".into())),
                    false => Ok(()),
                }
            })
        };
        assert!(stop_at(0).is_ok());
        let all = calls.get();
        // Five chunks of each series, after their times.
        assert!(all >= 15, "{all}");
        assert!((1..=all).all(|at| stop_at(at).is_err()));
    }
}

//! Filling gaps, and dropping points that have some.

use std::ops::Range;
use std::sync::Arc;

use super::{Chunk, Series};
use crate::Result;
use crate::interrupt::Check;

/// What [`Series::fill`] puts into a gap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fill {
    /// The value before the gap.
    Previous,
    /// The value after the gap.
    Next,
    /// Values on the line between the two, by time.
    Linear,
    /// This value.
    Value(f64),
}

/// The time and value of a point next to a gap.
type End = (i64, f64);

/// The value at `share` (0 to 1) of the way from `a` to `b`.
pub fn between(a: f64, b: f64, share: f64) -> f64 {
    let step = b - a;
    // The difference of two very large numbers may not be one.
    if step.is_finite() {
        a + step * share
    } else {
        a * (1.0 - share) + b * share
    }
}

impl Series {
    /// Fills the gaps in the columns at `columns`, at most `limit` points of each: those
    /// next to the value they get, for [`Fill::Linear`] and [`Fill::Value`] the first ones.
    /// Without the value it needs before or after it, a gap stays. Shares the times, and the
    /// values of a chunk's column if none of them was filled.
    pub fn fill(
        &self,
        columns: &[usize],
        fill: Fill,
        limit: usize,
        check: Check<'_>,
    ) -> Result<Series> {
        let mut filled: Vec<Vec<Arc<Vec<f64>>>> = (0..self.names.len())
            .map(|c| self.chunks.iter().map(|x| x.columns[c].clone()).collect())
            .collect();
        for &c in columns {
            let mut before = None;
            // The first point of the gap that has no end yet.
            let mut gap = None;
            for (i, chunk) in self.chunks.iter().enumerate() {
                check()?;
                let (start, values) = (self.start(i), chunk.column(c));
                let last = values.len() - 1;
                if gap.is_none() && !values.iter().fold(false, |any, v| any | v.is_nan()) {
                    before = Some((chunk.times[last], values[last]));
                    continue;
                }
                for (at, (&time, &v)) in chunk.times.iter().zip(values).enumerate() {
                    if v.is_nan() {
                        gap.get_or_insert(start + at);
                        continue;
                    }
                    let after = Some((time, v));
                    if let Some(first) = gap.take() {
                        let gap = first..start + at;
                        self.fill_gap(&mut filled[c], gap, (before, after), fill, limit, check)?;
                    }
                    before = after;
                }
            }
            if let Some(first) = gap {
                let gap = first..self.len();
                self.fill_gap(&mut filled[c], gap, (before, None), fill, limit, check)?;
            }
        }
        Ok(self.with_columns(filled))
    }

    /// Fills the points `gap` of a column in `values`. `ends` are the points before and
    /// after it.
    fn fill_gap(
        &self,
        values: &mut [Arc<Vec<f64>>],
        gap: Range<usize>,
        ends: (Option<End>, Option<End>),
        fill: Fill,
        limit: usize,
        check: Check<'_>,
    ) -> Result<()> {
        let first = gap.start..gap.end.min(gap.start.saturating_add(limit));
        let (points, from, to) = match (fill, ends) {
            (Fill::Value(v), _) => (first, (0, v), None),
            (Fill::Previous, (Some(before), _)) => (first, before, None),
            (Fill::Next, (_, Some(after))) => (
                gap.start.max(gap.end.saturating_sub(limit))..gap.end,
                after,
                None,
            ),
            (Fill::Linear, (Some(before), Some(after))) => (first, before, Some(after)),
            _ => return Ok(()),
        };
        let first = self.ends.partition_point(|&e| e <= points.start);
        for c in first..self.chunks.len() {
            let start = self.start(c);
            if start >= points.end {
                break;
            }
            check()?;
            let times = &self.chunks[c].times;
            let part = points.start.saturating_sub(start)..(points.end - start).min(times.len());
            // Copied when the first of its gaps is filled.
            let values = &mut Arc::make_mut(&mut values[c])[part.clone()];
            match to {
                None => values.fill(from.1),
                Some(to) => {
                    let span = i128::from(to.0) - i128::from(from.0);
                    for (v, &time) in values.iter_mut().zip(&times[part]) {
                        let share = (i128::from(time) - i128::from(from.0)) as f64 / span as f64;
                        *v = between(from.1, to.1, share);
                    }
                }
            }
        }
        Ok(())
    }

    /// The series with other values: those of each column, chunk by chunk. Chunks whose
    /// columns are all the same are shared.
    pub(super) fn with_columns(&self, columns: Vec<Vec<Arc<Vec<f64>>>>) -> Series {
        let mut parts: Vec<_> = columns.into_iter().map(Vec::into_iter).collect();
        let chunks = self.chunks.iter().map(|old| {
            let columns: Vec<_> = parts.iter_mut().filter_map(Iterator::next).collect();
            match columns
                .iter()
                .zip(&old.columns)
                .all(|(a, b)| Arc::ptr_eq(a, b))
            {
                true => old.clone(),
                false => Arc::new(Chunk {
                    times: old.times.clone(),
                    columns,
                }),
            }
        });
        Series::from_chunks(self.names.clone(), self.zone, chunks.collect())
    }

    /// Drops the points with a gap in any of the columns at `columns`, or only those with a
    /// gap in `all` of them. Shares chunks as [`Series::filter`] does.
    pub fn drop_gaps(&self, columns: &[usize], all: bool, check: Check<'_>) -> Result<Series> {
        let gap = |chunk: &Chunk, i: usize| {
            let mut gaps = columns.iter().map(|&c| chunk.columns[c][i].is_nan());
            match all {
                true => gaps.all(|gap| gap),
                false => gaps.any(|gap| gap),
            }
        };
        self.keep(|chunk, i| columns.is_empty() || !gap(chunk, i), check)
    }
}

#[cfg(test)]
mod tests {
    use super::super::CHUNK_POINTS;
    use super::*;
    use crate::{Error, SeriesBuilder, Tz};

    const GO: Check<'_> = &|| Ok(());
    const NO_LIMIT: usize = usize::MAX;
    const NAN: f64 = f64::NAN;

    /// A series of the columns `a` and `b`, with times that are not evenly spaced.
    fn series(a: &[f64], b: &[f64]) -> Series {
        let times = (0..a.len() as i64).map(|i| i * i).collect();
        SeriesBuilder::from_columns(["a", "b"], times, vec![a.to_vec(), b.to_vec()])
            .unwrap()
            .zone(Tz::find("Europe/Prague"))
            .finish()
            .unwrap()
    }

    fn values(s: &Series, column: usize) -> Vec<Option<f64>> {
        let values = s.values(column);
        values.map(|v| (!v.is_nan()).then_some(v)).collect()
    }

    /// Every way to fill gives what a plain walk over the points does, for gaps of all
    /// places and lengths, over chunk borders too, and in a series with short chunks.
    #[test]
    fn fills_as_a_plain_walk_does() {
        let len = 3 * CHUNK_POINTS + 50;
        let mut a: Vec<f64> = (0..len).map(|i| (i * 31 % 101) as f64).collect();
        let c = CHUNK_POINTS;
        for gap in [
            0..3,
            10..11,
            20..27,
            c - 2..c + 3,
            c + 100..3 * c + 5,
            len - 4..len,
        ] {
            a[gap].fill(NAN);
        }
        let whole = series(&a, &vec![1.0; len]);
        for s in [whole.slice(2..len - 1), whole.slice(5..c + 1), whole] {
            let (times, a): (Vec<i64>, Vec<f64>) = s.times().zip(s.values(0)).unzip();
            for limit in [1, 2, 5, c, NO_LIMIT] {
                for fill in [Fill::Previous, Fill::Next, Fill::Linear, Fill::Value(-1.0)] {
                    let want = (0..a.len()).map(|i| {
                        if !a[i].is_nan() {
                            return Some(a[i]);
                        }
                        let before = (0..i).rev().find(|&j| !a[j].is_nan());
                        let after = (i..a.len()).find(|&j| !a[j].is_nan());
                        let from_before = i - before.map_or(0, |j| j + 1);
                        let near = match fill {
                            Fill::Next => after.is_some_and(|j| j - i <= limit),
                            _ => from_before < limit,
                        };
                        near.then_some(())?;
                        Some(match fill {
                            Fill::Previous => a[before?],
                            Fill::Next => a[after?],
                            Fill::Value(v) => v,
                            Fill::Linear => {
                                let (x, y) = (before?, after?);
                                let share =
                                    (times[i] - times[x]) as f64 / (times[y] - times[x]) as f64;
                                a[x] + (a[y] - a[x]) * share
                            }
                        })
                    });
                    let filled = s.fill(&[0, 1], fill, limit, GO).unwrap();
                    assert!(values(&filled, 0).into_iter().eq(want), "{fill:?} {limit}");
                    assert!(filled.times().eq(s.times()) && filled.zone() == s.zone());
                    assert!(filled.values(1).eq(s.values(1)));
                }
            }
        }
    }

    #[test]
    fn what_is_not_filled_is_shared() {
        let mut a = vec![1.0; 3 * CHUNK_POINTS];
        a[CHUNK_POINTS + 5] = NAN;
        let s = series(&a, &a);
        let filled = s.fill(&[0], Fill::Linear, NO_LIMIT, GO).unwrap();
        let shared = |i: usize| Arc::ptr_eq(&filled.chunks[i], &s.chunks[i]);
        assert_eq!([0, 1, 2].map(shared), [true, false, true]);
        let (new, old) = (&filled.chunks[1], &s.chunks[1]);
        assert!(
            Arc::ptr_eq(&new.times, &old.times) && Arc::ptr_eq(&new.columns[1], &old.columns[1])
        );
        assert_eq!((new.columns[0][5], new.columns[1][5].is_nan()), (1.0, true));
        // The series given stays as it was.
        assert!(s.get(CHUNK_POINTS + 5).unwrap().value(0).is_nan());
    }

    #[test]
    fn only_gaps_one_point_and_none() {
        for s in [
            series(&[NAN; 3], &[NAN; 3]),
            series(&[NAN], &[NAN]),
            series(&[], &[]),
        ] {
            for fill in [Fill::Previous, Fill::Next, Fill::Linear] {
                assert_eq!(s.fill(&[0, 1], fill, NO_LIMIT, GO).unwrap(), s);
            }
            let zeros = s.fill(&[0], Fill::Value(0.0), NO_LIMIT, GO).unwrap();
            assert!(zeros.values(0).all(|v| v == 0.0) && zeros.values(1).all(f64::is_nan));
            assert!(s.drop_gaps(&[0, 1], true, GO).unwrap().is_empty());
        }
        let one = series(&[2.0], &[NAN]);
        assert_eq!(one.fill(&[0, 1], Fill::Previous, 1, GO).unwrap(), one);
    }

    #[test]
    fn lines_between_extreme_values() {
        let s = series(
            &[f64::MAX, NAN, f64::MIN],
            &[f64::INFINITY, NAN, f64::INFINITY],
        );
        let filled = s.fill(&[0, 1], Fill::Linear, NO_LIMIT, GO).unwrap();
        assert_eq!(
            filled.get(1).unwrap().value(0),
            f64::MAX * 0.75 + f64::MIN * 0.25
        );
        assert_eq!(filled.get(1).unwrap().value(1), f64::INFINITY);
    }

    #[test]
    fn points_with_gaps_are_dropped() {
        let s = series(&[1.0, NAN, 3.0, NAN], &[1.0, 2.0, NAN, NAN]);
        let kept = |columns: &[usize], all| {
            let s = s.drop_gaps(columns, all, GO).unwrap();
            s.times().collect::<Vec<_>>()
        };
        assert_eq!(kept(&[0, 1], false), [0]);
        assert_eq!(kept(&[0, 1], true), [0, 1, 4]);
        assert_eq!(kept(&[1], false), [0, 1]);
        assert_eq!(kept(&[], true), [0, 1, 4, 9]);

        let mut a = vec![1.0; 3 * CHUNK_POINTS];
        a[CHUNK_POINTS - 1] = NAN;
        let s = series(&a, &vec![1.0; a.len()]);
        let kept = s.drop_gaps(&[0, 1], false, GO).unwrap();
        assert_eq!(kept.len(), a.len() - 1);
        assert!(
            Arc::ptr_eq(&kept.chunks[1], &s.chunks[1])
                && Arc::ptr_eq(&kept.chunks[2], &s.chunks[2])
        );
    }

    #[test]
    fn long_work_can_be_stopped() {
        let s = series(&[NAN; 3 * CHUNK_POINTS], &[1.0; 3 * CHUNK_POINTS]);
        // Three chunks are looked at, then three filled.
        for at in 1..=7 {
            let calls = std::cell::Cell::new(0);
            let filled = s.fill(&[0], Fill::Value(1.0), NO_LIMIT, &|| {
                calls.set(calls.get() + 1);
                match calls.get() == at {
                    true => Err(Error::Cancelled("stop".into())),
                    false => Ok(()),
                }
            });
            assert_eq!(filled.is_ok(), at == 7, "{at}");
        }
        let stop: Check<'_> = &|| Err(Error::Cancelled("stop".into()));
        assert!(s.drop_gaps(&[0], false, stop).is_err());
    }
}

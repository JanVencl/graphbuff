//! Values made of others in their column: changes from one point to a later one, and totals so
//! far.

use std::sync::Arc;

use super::Series;
use crate::Result;
use crate::interrupt::Check;

/// What [`Series::cumulate`] gives at each point, of all values up to there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Total {
    Sum,
    Product,
    Max,
    Min,
}

impl Series {
    /// `change(before, now)` at every point, of its values and those `points` points before.
    /// The first `points` points are gaps, and so is where `change` gives NaN, as it must for
    /// a NaN. Shares the times.
    pub fn changes(
        &self,
        points: usize,
        change: impl Fn(f64, f64) -> f64,
        check: Check<'_>,
    ) -> Result<Series> {
        self.map_columns(
            |c, chunk, ()| {
                let now = self.chunks[chunk].column(c);
                let from = self.start(chunk) as i128 - points as i128;
                let before = self.window(c, from, now.len());
                before
                    .iter()
                    .zip(now)
                    .map(|(&b, &n)| change(b, n))
                    .collect()
            },
            check,
        )
    }

    /// The total so far at every point, for each column. A gap stays one, and the total goes
    /// on after it. Shares the times, and the values where they are their own totals.
    ///
    /// Sums carry the rounding error along (Neumaier), so they do not drift.
    pub fn cumulate(&self, total: Total, check: Check<'_>) -> Result<Series> {
        match total {
            Total::Sum => self.totals(Sum::default(), Sum::add, check),
            Total::Product => self.totals(
                1.0,
                |t, v| {
                    *t *= v;
                    *t
                },
                check,
            ),
            Total::Max => self.totals(
                f64::NEG_INFINITY,
                |t, v| {
                    *t = t.max(v);
                    *t
                },
                check,
            ),
            Total::Min => self.totals(
                f64::INFINITY,
                |t, v| {
                    *t = t.min(v);
                    *t
                },
                check,
            ),
        }
    }

    /// Goes over each column from `start`, with what `add` gives for each value.
    fn totals<T: Clone>(
        &self,
        start: T,
        add: impl Fn(&mut T, f64) -> f64,
        check: Check<'_>,
    ) -> Result<Series> {
        self.map_columns(
            |c, chunk, total: &mut Option<T>| {
                let total = total.get_or_insert_with(|| start.clone());
                let values = self.chunks[chunk].column(c).iter();
                values
                    .map(|&v| if v.is_nan() { v } else { add(total, v) })
                    .collect()
            },
            check,
        )
    }

    /// The series with the values that `values` gives for each column and chunk. It is called
    /// for the chunks of a column in order, with a state that is new for each column.
    pub(super) fn map_columns<S: Default>(
        &self,
        values: impl Fn(usize, usize, &mut S) -> Vec<f64>,
        check: Check<'_>,
    ) -> Result<Series> {
        let mut columns = Vec::with_capacity(self.names.len());
        for c in 0..self.names.len() {
            let mut state = S::default();
            let mut column = Vec::with_capacity(self.chunks.len());
            for (i, chunk) in self.chunks.iter().enumerate() {
                check()?;
                let old = &chunk.columns[c];
                let new = values(c, i, &mut state);
                let same =
                    |(a, b): (&f64, &f64)| a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan();
                column.push(match new.iter().zip(old.iter()).all(same) {
                    true => old.clone(),
                    false => Arc::new(new),
                });
            }
            columns.push(column);
        }
        Ok(self.with_columns(columns))
    }
}

/// A sum with the rounding errors made so far.
#[derive(Clone, Copy, Default)]
pub(super) struct Sum {
    pub sum: f64,
    pub lost: f64,
}

impl Sum {
    pub fn add(&mut self, v: f64) -> f64 {
        let sum = self.sum + v;
        self.lost += if self.sum.abs() >= v.abs() {
            (self.sum - sum) + v
        } else {
            (v - sum) + self.sum
        };
        self.sum = sum;
        self.total()
    }

    pub fn total(&self) -> f64 {
        // An infinite sum has no error to correct.
        if self.sum.is_finite() {
            self.sum + self.lost
        } else {
            self.sum
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::CHUNK_POINTS;
    use super::*;
    use crate::{Error, SeriesBuilder, Tz};

    const GO: Check<'_> = &|| Ok(());
    const NAN: f64 = f64::NAN;
    const ALL: [Total; 4] = [Total::Sum, Total::Product, Total::Max, Total::Min];

    fn series(a: &[f64], b: &[f64]) -> Series {
        let times = (0..a.len() as i64).collect();
        SeriesBuilder::from_columns(["a", "b"], times, vec![a.to_vec(), b.to_vec()])
            .unwrap()
            .zone(Tz::find("Europe/Prague"))
            .finish()
            .unwrap()
    }

    /// The bits of the values of `column`, with one NaN.
    fn bits(values: impl Iterator<Item = f64>) -> Vec<u64> {
        values
            .map(|v| if v.is_nan() { NAN } else { v }.to_bits())
            .collect()
    }

    fn shares_times(a: &Series, b: &Series) -> bool {
        a.chunks.len() == b.chunks.len()
            && a.zone() == b.zone()
            && (a.chunks.iter().zip(&b.chunks)).all(|(a, b)| Arc::ptr_eq(&a.times, &b.times))
    }

    /// Two columns with gaps at the start, at the end and over the borders of chunks, whole
    /// and cut so that the first chunk is short.
    fn with_gaps() -> [Series; 2] {
        let len = 3 * CHUNK_POINTS + 50;
        let mut a: Vec<f64> = (0..len).map(|i| (i * 31 % 101) as f64 - 40.0).collect();
        let b = a.iter().rev().copied().collect::<Vec<_>>();
        for gap in [
            0..3,
            10..11,
            CHUNK_POINTS - 2..2 * CHUNK_POINTS + 3,
            len - 4..len,
        ] {
            a[gap].fill(NAN);
        }
        let whole = series(&a, &b);
        [whole.slice(7..len - 1), whole]
    }

    #[test]
    fn changes_are_against_the_point_that_many_before() {
        for s in with_gaps() {
            for points in [1, 2, 700, CHUNK_POINTS, 2500, s.len(), usize::MAX] {
                let changed = s.changes(points, |before, now| now - before, GO).unwrap();
                assert!(shares_times(&changed, &s));
                for c in 0..2 {
                    let v: Vec<f64> = s.values(c).collect();
                    let want = (0..v.len()).map(|i| match i.checked_sub(points) {
                        Some(before) => v[i] - v[before],
                        None => NAN,
                    });
                    assert_eq!(bits(changed.values(c)), bits(want), "{points}");
                }
            }
        }
    }

    #[test]
    fn totals_go_on_after_gaps() {
        for s in with_gaps() {
            for total in ALL {
                let totals = s.cumulate(total, GO).unwrap();
                assert!(shares_times(&totals, &s));
                for c in 0..2 {
                    let mut so_far: Option<f64> = None;
                    let want = s.values(c).map(|v| {
                        if v.is_nan() {
                            return v;
                        }
                        let new = so_far.map_or(v, |t| match total {
                            Total::Sum => t + v,
                            Total::Product => t * v,
                            Total::Max => t.max(v),
                            Total::Min => t.min(v),
                        });
                        so_far = Some(new);
                        new
                    });
                    // Whole numbers: exact as sums, and the products end at 0.
                    let want: Vec<f64> = want.map(|v| v + 0.0).collect();
                    let got = totals.values(c).map(|v| v + 0.0);
                    assert_eq!(bits(got), bits(want.into_iter()), "{total:?}");
                }
            }
        }
    }

    #[test]
    fn only_gaps_one_point_and_none() {
        for s in [
            series(&[NAN; 3], &[NAN; 3]),
            series(&[NAN], &[NAN]),
            series(&[], &[]),
        ] {
            assert_eq!(s.changes(1, |b, n| n - b, GO).unwrap(), s);
            for total in ALL {
                assert_eq!(s.cumulate(total, GO).unwrap(), s);
            }
        }
        let one = series(&[5.0], &[-5.0]);
        assert_eq!(
            one.changes(1, |b, n| n - b, GO).unwrap(),
            series(&[NAN], &[NAN])
        );
        for total in ALL {
            assert_eq!(one.cumulate(total, GO).unwrap(), one);
        }
    }

    #[test]
    fn values_that_stay_are_shared() {
        let up: Vec<f64> = (0..2 * CHUNK_POINTS).map(|i| i as f64).collect();
        let down: Vec<f64> = up.iter().map(|v| -v).collect();
        let s = series(&up, &down);
        let max = s.cumulate(Total::Max, GO).unwrap();
        for (new, old) in max.chunks.iter().zip(&s.chunks) {
            assert!(Arc::ptr_eq(&new.columns[0], &old.columns[0]));
            assert!(!Arc::ptr_eq(&new.columns[1], &old.columns[1]));
        }
        let max = s.select(&[0]).unwrap().cumulate(Total::Max, GO).unwrap();
        assert_eq!(max, s.select(&[0]).unwrap());
    }

    #[test]
    fn sums_do_not_drift() {
        let tenths = series(&vec![0.1; 1_000_000], &vec![0.0; 1_000_000]);
        let sums = tenths.cumulate(Total::Sum, GO).unwrap();
        assert_eq!(sums.values(0).last(), Some(100_000.0));
        let s = series(&[1e16, 1.0, -1e16, 1.0], &[f64::INFINITY, 1.0, 2.0, 3.0]);
        let sums = s.cumulate(Total::Sum, GO).unwrap();
        assert_eq!(sums.values(0).skip(2).collect::<Vec<_>>(), [1.0, 2.0]);
        assert!(sums.values(1).all(|v| v == f64::INFINITY));
    }

    #[test]
    fn long_work_can_be_stopped() {
        let [_, s] = with_gaps();
        // Two columns of four chunks.
        for at in 1..=9 {
            let calls = std::cell::Cell::new(0);
            let check = || {
                calls.set(calls.get() + 1);
                match calls.get() == at {
                    true => Err(Error::Cancelled("stop".into())),
                    false => Ok(()),
                }
            };
            assert_eq!(s.cumulate(Total::Sum, &check).is_ok(), at == 9);
            calls.set(0);
            assert_eq!(s.changes(1, |b, n| n - b, &check).is_ok(), at == 9);
        }
    }
}

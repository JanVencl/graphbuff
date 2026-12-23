//! Computing with values: each by itself, or those of two series at the same time.

use std::sync::Arc;

use super::join::{Next, joined_times};
use super::{Chunk, Join, Series};
use crate::interrupt::Check;
use crate::tz::Tz;
use crate::{Error, Result};

impl Series {
    /// `f` of every value. Gaps stay, and there is one where `f` gives NaN. Shares the times,
    /// and the values of a chunk's column if none of them changes.
    pub fn map(&self, f: impl Fn(f64) -> f64, check: Check<'_>) -> Result<Series> {
        self.map_columns(
            |c, chunk, ()| {
                let values = self.chunks[chunk].column(c).iter();
                values.map(|&v| if v.is_nan() { v } else { f(v) }).collect()
            },
            check,
        )
    }

    /// `f(a, b)` of the values of this series and of `other`, at the times that both have. A
    /// gap in either gives one, and so does NaN from `f`. `zone` is that of the new series.
    ///
    /// * Columns of the same name go together, in the order of this series.
    /// * A series with one column goes with every column of the other, whatever its name. If
    ///   both have one, the new series has the name in this one.
    /// * Any other column without its counterpart is an error.
    ///
    /// Shares the times where both have the same.
    pub fn combine(
        &self,
        other: &Series,
        f: impl Fn(f64, f64) -> f64,
        zone: Option<Tz>,
        check: Check<'_>,
    ) -> Result<Series> {
        let pairs = self.pair_columns(other)?;
        let names = match self.names.len() < other.names.len() {
            true => &other.names,
            false => &self.names,
        };
        let times = joined_times(&[self, other], Join::Inner, check)?;
        let (mut left, mut right) = (Next::new(self), Next::new(other));
        let mut chunks = Vec::with_capacity(times.len());
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for times in times {
            check()?;
            a.clear();
            b.clear();
            left.columns(&times, None, &mut a);
            right.columns(&times, None, &mut b);
            let column = |&(x, y): &(usize, usize)| {
                let values = a[x].iter().zip(b[y].iter());
                let value = |(&x, &y): (&f64, &f64)| match x.is_nan() | y.is_nan() {
                    true => f64::NAN,
                    false => f(x, y),
                };
                Arc::new(values.map(value).collect::<Vec<f64>>())
            };
            let columns = pairs.iter().map(column).collect();
            chunks.push(Arc::new(Chunk { times, columns }));
        }
        Ok(Series::from_chunks(names.clone(), zone, chunks))
    }

    /// The columns of this series and of `other` that go together.
    fn pair_columns(&self, other: &Series) -> Result<Vec<(usize, usize)>> {
        match (self.names.len(), other.names.len()) {
            (n, 1) => return Ok((0..n).map(|c| (c, 0)).collect()),
            (1, n) => return Ok((0..n).map(|c| (0, c)).collect()),
            _ => {}
        }
        let lacks = |name: &str, side: &str| {
            Error::Runtime(format!(
                "the series on the {side} has no column `{name}`: both need the same columns, or \
                 one of them a single column"
            ))
        };
        if let Some(name) = other.names.iter().find(|n| !self.names.contains(n)) {
            return Err(lacks(name, "left"));
        }
        let pair = |(c, name): (usize, &Arc<str>)| match other.column_index(name) {
            Some(d) => Ok((c, d)),
            None => Err(lacks(name, "right")),
        };
        self.names.iter().enumerate().map(pair).collect()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::super::merge::tests::{random, sample, table};
    use super::*;

    const GO: Check<'_> = &|| Ok(());

    fn names(s: &Series) -> Vec<&str> {
        s.names().iter().map(|n| &**n).collect()
    }

    /// Series of every shape, against looking up each time in maps.
    #[test]
    fn combines_as_plain_maps_do() {
        let state = &mut 5;
        for round in 0..200 {
            let columns: [&[&str]; 4] = [&["a", "b"], &["b", "a"], &["a"], &["c"]];
            let mut series = || {
                let columns = columns[random(state, 4) as usize];
                let points = [0, 1, 30, 1500, 4000][random(state, 5) as usize];
                sample(state, columns, points)
            };
            let (a, mut b) = (series(), series());
            if round % 3 == 0 {
                b = a.map(|v| v * 3.0 + 1.0, GO).unwrap();
            }
            let c = a.combine(&b, |x, y| x - 2.0 * y, None, GO).unwrap();
            let wide = if a.names().len() >= b.names().len() {
                &a
            } else {
                &b
            };
            assert_eq!(c.names(), wide.names());
            let get = |s: &Series, point: &[f64], name: &str| match s.names().len() {
                1 => point[0],
                _ => point[s.column_index(name).unwrap()],
            };
            let points = |s: &Series| -> BTreeMap<i64, Vec<f64>> {
                let points = s.points();
                points.map(|p| (p.time(), p.values().collect())).collect()
            };
            let other = points(&b);
            let want: Vec<(i64, Vec<Option<f64>>)> = points(&a)
                .iter()
                .filter_map(|(t, x)| Some((t, x, other.get(t)?)))
                .map(|(&t, x, y)| {
                    let value = |n: &Arc<str>| get(&a, x, n) - 2.0 * get(&b, y, n);
                    let values = c.names().iter().map(value);
                    (t, values.map(|v| (!v.is_nan()).then_some(v)).collect())
                })
                .collect();
            assert!(table(&c) == want, "round {round}");
        }
    }

    #[test]
    fn times_and_unchanged_values_are_shared() {
        let a = sample(&mut 3, &["a", "b"], 4000);
        let b = a.map(|v| v + 1.0, GO).unwrap();
        for s in [&b, &a.combine(&b, |x, y| x * y, None, GO).unwrap()] {
            assert_eq!(s.chunks.len(), a.chunks.len());
            let mut chunks = s.chunks.iter().zip(&a.chunks);
            assert!(chunks.all(|(x, y)| Arc::ptr_eq(&x.times, &y.times)));
        }
        let same = a.map(|v| v, GO).unwrap();
        let mut chunks = same.chunks.iter().zip(&a.chunks);
        assert!(chunks.all(|(x, y)| Arc::ptr_eq(x, y)));
    }

    #[test]
    fn gaps_win_over_what_the_function_makes_of_them() {
        let one = |v: f64| {
            let mut b = crate::SeriesBuilder::new(["a"]).unwrap();
            b.push(1, &[v]).unwrap();
            b.finish().unwrap()
        };
        let (gap, number) = (one(f64::NAN), one(1.0));
        assert!(gap.map(|_| 7.0, GO).unwrap().values(0).all(f64::is_nan));
        for (a, b) in [(&gap, &number), (&number, &gap)] {
            let c = a.combine(b, |_, _| 7.0, None, GO).unwrap();
            assert!(c.values(0).all(f64::is_nan));
        }
    }

    #[test]
    fn columns_without_a_counterpart_are_errors() {
        let series = |columns: &[&str]| sample(&mut 3, columns, 30);
        let combine =
            |a: &[&str], b: &[&str]| series(a).combine(&series(b), |x, y| x + y, None, GO);
        for (a, b, message) in [
            (
                ["a", "b"],
                ["a", "c"],
                "the series on the left has no column `c`",
            ),
            (
                ["a", "b"],
                ["c", "a"],
                "the series on the left has no column `c`",
            ),
        ] {
            let e = combine(&a, &b).unwrap_err().to_string();
            assert!(e.contains(message), "{e}");
        }
        let e = combine(&["a", "b", "c"], &["a", "b"])
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("the series on the right has no column `c`"),
            "{e}"
        );
        assert_eq!(names(&combine(&["a"], &["b"]).unwrap()), ["a"]);
        assert_eq!(names(&combine(&["x"], &["b", "a"]).unwrap()), ["b", "a"]);
    }

    #[test]
    fn a_stopped_query_stops_them() {
        let a = sample(&mut 3, &["a"], 4000);
        let stop: Check<'_> = &|| Err(Error::Cancelled("stop".into()));
        assert!(a.map(|v| v + 1.0, stop).is_err());
        assert!(a.combine(&a, |x, y| x + y, None, stop).is_err());
    }
}

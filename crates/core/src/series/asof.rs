//! A series beside the points of another that are nearest in time.

use std::sync::Arc;

use super::join::Next;
use super::{Chunk, Series, check_names};
use crate::Result;
use crate::interrupt::Check;
use crate::period::Before;
use crate::temporal::{Duration, NANOS_PER_SECOND};
use crate::tz::Tz;

/// Where [`Series::asof`] looks for the point that matches a time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Seek {
    /// The last one at the time or before it.
    #[default]
    Backward,
    /// The first one at the time or after it.
    Forward,
    /// The closer of the two. The one before if both are as close.
    Nearest,
}

/// How [`Series::asof`] matches points.
#[derive(Clone, Copy, Debug)]
pub struct Asof {
    pub direction: Seek,
    /// How far apart the two points may be, this included. Counted back from the later one, by
    /// the calendar of the new series. Has no negative part.
    pub tolerance: Option<Duration>,
    /// Whether a point at the very time matches.
    pub exact: bool,
    /// Adds a column that tells how many seconds the time is after the point that matches.
    pub age: bool,
}

impl Default for Asof {
    fn default() -> Asof {
        Asof {
            direction: Seek::default(),
            tolerance: None,
            exact: true,
            age: false,
        }
    }
}

/// A point of a series: its chunk, and the place in it.
type At = (usize, usize);

impl Series {
    /// The points of the series, with the values of the points of `other` that match their
    /// times as `how` tells. Without a match, those are gaps. A gap in a point that matches
    /// stays one.
    ///
    /// Shares the times and columns of the series, and those of `other` where it has the same
    /// times. `names` are those of all columns, `zone` is that of the new series. Panics if
    /// there is not a name for each column.
    pub fn asof(
        &self,
        other: &Series,
        names: Vec<Arc<str>>,
        how: &Asof,
        zone: Option<Tz>,
        check: Check<'_>,
    ) -> Result<Series> {
        let width = self.names.len() + other.names.len() + usize::from(how.age);
        assert_eq!(names.len(), width, "a name per column");
        check_names(&names)?;

        let mut next = Next::new(other);
        let mut before = how.tolerance.map(|step| Before::new(step, zone));
        let mut chunks = Vec::with_capacity(self.chunks.len());
        let mut found: Vec<Option<At>> = Vec::new();
        for chunk in &self.chunks {
            check()?;
            let times = chunk.times();
            let mut columns = Vec::with_capacity(width);
            columns.extend(chunk.columns.iter().cloned());
            next.seek(times[0]);
            if how.exact && next.starts_with(times) {
                next.run(times.len(), &mut columns);
                if how.age {
                    columns.push(Arc::new(vec![0.0; times.len()]));
                }
            } else {
                found.clear();
                found.extend(times.iter().map(|&time| {
                    next.seek(time);
                    let at = other.closest((next.chunk, next.at), time, how)?;
                    let near = before.as_mut().is_none_or(|before| {
                        let point = other.time_at(at);
                        before.of(time.max(point)) <= time.min(point).into()
                    });
                    near.then_some(at)
                }));
                other.values_at(&found, &mut columns);
                if how.age {
                    let age = |(&time, at): (&i64, &Option<At>)| {
                        at.map_or(f64::NAN, |at| seconds(other.time_at(at), time))
                    };
                    columns.push(Arc::new(times.iter().zip(&found).map(age).collect()));
                }
            }
            chunks.push(Arc::new(Chunk {
                times: chunk.times.clone(),
                columns,
            }));
        }
        Ok(Series::from_chunks(names.into(), zone, chunks))
    }

    /// The point that matches `time`, without a look at how far away it is. `next` is the
    /// first one at the time or after it, or the place after the last one.
    fn closest(&self, next: At, time: i64, how: &Asof) -> Option<At> {
        let (chunk, at) = next;
        let mut after = self.chunks.get(chunk).map(|_| next);
        if after.is_some_and(|at| self.time_at(at) == time) {
            if how.exact {
                return after;
            }
            after = match at + 1 < self.chunks[chunk].len() {
                true => Some((chunk, at + 1)),
                false => (chunk + 1 < self.chunks.len()).then_some((chunk + 1, 0)),
            };
        }
        let before = match at {
            0 => chunk.checked_sub(1).map(|c| (c, self.chunks[c].len() - 1)),
            at => Some((chunk, at - 1)),
        };
        match (how.direction, before, after) {
            (Seek::Backward, before, _) => before,
            (Seek::Forward, _, after) => after,
            (Seek::Nearest, Some(a), Some(b)) => {
                let to = |at| self.time_at(at).abs_diff(time);
                Some(if to(a) <= to(b) { a } else { b })
            }
            (Seek::Nearest, before, after) => before.or(after),
        }
    }

    fn time_at(&self, (chunk, at): At) -> i64 {
        self.chunks[chunk].times[at]
    }

    /// Adds the values at `places` to `columns`, one after the other, and gaps for `None`.
    pub(super) fn values_at(&self, places: &[Option<At>], columns: &mut Vec<Arc<Vec<f64>>>) {
        let width = self.names.len();
        if places.iter().all(Option::is_none) {
            let gaps = Arc::new(vec![f64::NAN; places.len()]);
            columns.extend(std::iter::repeat_n(gaps, width));
            return;
        }
        columns.extend((0..width).map(|c| {
            let value = |at: &Option<At>| {
                at.map_or(f64::NAN, |(chunk, at)| self.chunks[chunk].columns[c][at])
            };
            Arc::new(places.iter().map(value).collect())
        }));
    }
}

/// The seconds from `from` to `to`.
fn seconds(from: i64, to: i64) -> f64 {
    (i128::from(to) - i128::from(from)) as f64 / NANOS_PER_SECOND as f64
}

#[cfg(test)]
mod tests {
    use super::super::merge::tests::{random, sample, table};
    use super::super::{Fill, Join};
    use super::*;

    const GO: Check<'_> = &|| Ok(());
    const DIRECTIONS: [Seek; 3] = [Seek::Backward, Seek::Forward, Seek::Nearest];

    fn names(n: usize) -> Vec<Arc<str>> {
        (0..n).map(|i| format!("c{i}").into()).collect()
    }

    fn asof(a: &Series, b: &Series, how: &Asof) -> Series {
        let width = a.names().len() + b.names().len() + usize::from(how.age);
        a.asof(b, names(width), how, None, GO).unwrap()
    }

    fn pair(state: &mut u64) -> (Series, Series) {
        let mut one = |columns: &[&str]| {
            let points = [0, 1, 30, 1500, 4000][random(state, 5) as usize];
            sample(state, columns, points)
        };
        (one(&["a", "b"]), one(&["x", "y", "z"]))
    }

    fn nanos(n: u64) -> Duration {
        Duration::from_nanos(0, 0, n.into()).unwrap()
    }

    /// Gives what comparing each time with all points of the other series does.
    #[test]
    fn matches_as_a_plain_search_does() {
        let state = &mut 5;
        for round in 0..80 {
            let (a, mut b) = pair(state);
            if round % 8 == 0 {
                b = a.slice(random(state, 5) as usize..a.len());
            }
            let points = table(&b);
            for direction in DIRECTIONS {
                let limit = (round % 3 > 0).then(|| 1 + random(state, 12));
                let how = Asof {
                    direction,
                    tolerance: limit.map(nanos),
                    exact: round % 2 == 0,
                    age: round % 5 > 0,
                };
                let mut want = table(&a);
                for (time, row) in &mut want {
                    let time = *time;
                    // The window that can match, found by halving, and then all in it.
                    let around = points.partition_point(|p| p.0 < time);
                    let near = around.saturating_sub(2)..(around + 3).min(points.len());
                    let found = points[near]
                        .iter()
                        .filter(|(t, _)| match direction {
                            Seek::Backward => *t <= time,
                            Seek::Forward => *t >= time,
                            Seek::Nearest => true,
                        })
                        .filter(|(t, _)| how.exact || *t != time)
                        .min_by_key(|(t, _)| (t.abs_diff(time), *t))
                        .filter(|(t, _)| limit.is_none_or(|l| t.abs_diff(time) <= l));
                    match found {
                        Some((_, values)) => row.extend(values),
                        None => row.extend(vec![None; b.names().len()]),
                    }
                    if how.age {
                        row.push(found.map(|(t, _)| (time - t) as f64 / 1e9));
                    }
                }
                assert!(table(&asof(&a, &b, &how)) == want, "round {round}, {how:?}");
            }
        }
    }

    #[test]
    fn is_a_left_join_filled_from_before() {
        let state = &mut 9;
        for _ in 0..30 {
            let (a, b) = pair(state);
            let join = Series::join(
                &[&a, &b],
                names(5),
                Join::Left,
                Some(Fill::Previous),
                None,
                GO,
            );
            assert_eq!(asof(&a, &b, &Asof::default()), join.unwrap());
        }
    }

    #[test]
    fn later_points_do_not_change_a_match() {
        let state = &mut 13;
        for round in 0..200 {
            let (a, b) = pair(state);
            if a.is_empty() {
                continue;
            }
            let i = random(state, a.len() as u64) as usize;
            let time = a.get(i).unwrap().time();
            let known = b.slice(b.range(None, Some(time + 1)));
            for exact in [true, false] {
                let how = Asof {
                    exact,
                    age: true,
                    tolerance: (round % 2 == 0).then(|| nanos(1 + random(state, 20))),
                    ..Asof::default()
                };
                let here = |b: &Series| asof(&a, b, &how).slice(i..i + 1);
                assert_eq!(here(&b), here(&known), "round {round}");
            }
        }
    }

    #[test]
    fn shares_what_stays() {
        let (a, b) = (sample(&mut 3, &["a"], 3000), sample(&mut 4, &["b"], 3000));
        let joined = asof(&a, &b, &Asof::default());
        for (old, new) in a.chunks().iter().zip(joined.chunks()) {
            assert!(Arc::ptr_eq(&old.times, &new.times));
            assert!(Arc::ptr_eq(&old.columns[0], &new.columns[0]));
        }
        let same = asof(&a, &a, &Asof::default());
        for (old, new) in a.chunks().iter().zip(same.chunks()) {
            assert!(Arc::ptr_eq(&old.columns[0], &new.columns[1]));
        }
    }

    #[test]
    fn stops_with_the_check() {
        let a = sample(&mut 3, &["a"], 3000);
        let stop = || Err(crate::Error::Cancelled("stop".into()));
        let result = a.asof(&a, names(2), &Asof::default(), None, &stop);
        assert!(matches!(result, Err(crate::Error::Cancelled(_))));
    }
}

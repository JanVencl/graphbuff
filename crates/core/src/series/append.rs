//! Adding points to a series, and removing some.

use std::ops::Range;
use std::sync::Arc;

use super::merge::Points;
use super::{CHUNK_POINTS, Overlap, Series};
use crate::interrupt::Check;
use crate::tz::Tz;
use crate::{Error, Result};

impl Series {
    /// This series with `points` added, as [`Series::merge`] gives it for the two with
    /// [`Overlap::Last`]: at a time that both have, a value of `points` replaces the one here,
    /// and a gap does not. A column that one of them does not have is a gap at its points.
    ///
    /// Chunks that end before the first of `points` are shared, but for a last one with room
    /// in it. Fails if both have a time zone, and not the same.
    pub fn append(&self, points: &Series, check: Check<'_>) -> Result<Series> {
        let zone = common_zone(self.zone, points.zone)?;
        let places: Option<Vec<usize>> =
            points.names.iter().map(|n| self.column_index(n)).collect();
        let Some(places) = places else {
            // Every chunk gets another column.
            return Series::merge(&[self, points], Overlap::Last, zone, check);
        };
        let mut kept = match points.first_time() {
            Some(first) => self.chunks.partition_point(|c| c.last_time() < first),
            None => self.chunks.len(),
        };
        let mut added = Vec::new();
        if kept < self.chunks.len() {
            let rest = Series::from_chunks(self.names.clone(), zone, self.chunks[kept..].to_vec());
            added = Series::merge(&[&rest, points], Overlap::Last, zone, check)?.chunks;
        } else if !points.is_empty() {
            let mut all = Points::new(self.names.len());
            if let Some(last) = self.chunks.last().filter(|c| c.len() < CHUNK_POINTS) {
                kept -= 1;
                let same: Vec<usize> = (0..self.names.len()).collect();
                all.copy(last, 0..last.len(), &same);
            }
            for chunk in &points.chunks {
                check()?;
                all.copy(chunk, 0..chunk.len(), &places);
            }
            added = all.finish();
        }
        let chunks = self.chunks[..kept].iter().cloned().chain(added).collect();
        Ok(Series::from_chunks(self.names.clone(), zone, chunks))
    }

    /// This series without the points at `range`, cut to the points there are. Shares the
    /// chunks that the range does not touch, and has no more chunks than this series.
    pub fn remove(&self, range: Range<usize>) -> Series {
        let end = range.end.min(self.len());
        if range.start >= end {
            return self.clone();
        }
        let mut chunks = self.slice(0..range.start).chunks;
        let mut rest = self.slice(end..self.len()).chunks;
        // The two at the cut become one if they fit.
        if let (Some(a), Some(b)) = (chunks.last(), rest.first())
            && a.len() + b.len() <= CHUNK_POINTS
        {
            let same: Vec<usize> = (0..self.names.len()).collect();
            let mut both = Points::new(same.len());
            both.copy(a, 0..a.len(), &same);
            both.copy(b, 0..b.len(), &same);
            chunks.pop();
            rest.splice(..1, both.finish());
        }
        chunks.append(&mut rest);
        Series::from_chunks(self.names.clone(), self.zone, chunks)
    }
}

/// The time zone of a series in `zone` once points in `added` are in it.
pub(crate) fn common_zone(zone: Option<Tz>, added: Option<Tz>) -> Result<Option<Tz>> {
    match (zone, added) {
        (Some(a), Some(b)) if a != b => Err(Error::Runtime(format!(
            "points in time zone {} cannot be added to a series in {}",
            b.name(),
            a.name()
        ))),
        (a, b) => Ok(a.or(b)),
    }
}

/// What a property `what` that holds `old` holds once `points` are added to it.
pub(crate) fn appended(
    old: Option<&crate::Value>,
    points: &Arc<Series>,
    what: impl Fn() -> String,
) -> Result<Arc<Series>> {
    match old {
        None | Some(crate::Value::Null) => Ok(points.clone()),
        Some(crate::Value::Series(s)) => Ok(Arc::new(s.append(points, &crate::interrupt::check)?)),
        Some(other) => Err(not_a_series(what(), other)),
    }
}

/// The points of the series `value`, held by property `what`, from `from` (inclusive) up to `to`
/// (exclusive).
pub(crate) fn part(
    value: crate::Value,
    from: Option<i64>,
    to: Option<i64>,
    what: impl Fn() -> String,
) -> Result<Arc<Series>> {
    match value {
        crate::Value::Series(s) if from.is_none() && to.is_none() => Ok(s),
        crate::Value::Series(s) => Ok(Arc::new(s.slice(s.range(from, to)))),
        other => Err(not_a_series(what(), &other)),
    }
}

/// The series `value`, held by property `what`, without its points from `from` (inclusive) up to
/// `to` (exclusive), and how many these were. `None` if there are none.
pub(crate) fn cut(
    value: &crate::Value,
    from: Option<i64>,
    to: Option<i64>,
    what: impl Fn() -> String,
) -> Result<Option<(Series, usize)>> {
    let crate::Value::Series(s) = value else {
        return Err(not_a_series(what(), value));
    };
    let range = s.range(from, to);
    let removed = range.len();
    Ok((removed > 0).then(|| (s.remove(range), removed)))
}

/// The error for points added to, removed from or read from property `what` that holds `value`.
fn not_a_series(what: String, value: &crate::Value) -> Error {
    Error::Type(format!("{what} is not a SERIES but {}", value.type_name()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SeriesBuilder;

    const NO_CHECK: Check<'static> = &|| Ok(());

    fn series(names: &[&str], times: impl IntoIterator<Item = i64>, value: f64) -> Series {
        let mut b = SeriesBuilder::new(names.iter().copied()).unwrap();
        for t in times {
            b.push(t, &vec![value; names.len()]).unwrap();
        }
        b.finish().unwrap()
    }

    fn shared(a: &Series, b: &Series) -> usize {
        a.chunks
            .iter()
            .zip(&b.chunks)
            .take_while(|(a, b)| Arc::ptr_eq(a, b))
            .count()
    }

    #[test]
    fn removing_points_shares_the_others() {
        let s = series(&["a", "b"], 0..5000, 1.0);
        let chunks = s.chunks().len();
        for (range, kept) in [
            (0..0, chunks),
            (0..10, 0),
            (1500..1600, 1),
            (1024..2048, 1),
            (1500..4000, 1),
            (4999..5000, chunks - 1),
            (0..usize::MAX, 0),
        ] {
            let end = range.end.min(5000);
            let cut = s.remove(range.clone());
            let want = (0..5000).filter(|t| !(range.start as i64..end as i64).contains(t));
            assert_eq!(cut, series(&["a", "b"], want, 1.0), "{range:?}");
            assert_eq!(shared(&s, &cut), kept, "{range:?}");
        }
        // Many small cuts do not leave many small chunks.
        let mut thin = s;
        for at in 0..2500 {
            thin = thin.remove(at..at + 1);
        }
        assert_eq!(thin, series(&["a", "b"], (0..2500).map(|t| 2 * t + 1), 1.0));
        assert!(thin.chunks().len() <= chunks);
    }

    #[test]
    fn later_points_share_all_chunks_but_the_last() {
        let s = series(&["a", "b"], 0..2500, 1.0);
        let grown = s
            .append(&series(&["b"], [2500, 2600], 2.0), NO_CHECK)
            .unwrap();
        assert_eq!((grown.len(), shared(&s, &grown)), (2502, 2));
        assert_eq!(s.len(), 2500);
        let last = grown.get(2501).unwrap();
        assert!(last.value(0).is_nan() && last.value(1) == 2.0);
        // Point by point, chunks become full.
        let mut one = series(&["a"], [0], 0.0);
        for t in 1..3000 {
            one = one
                .append(&series(&["a"], [t], t as f64), NO_CHECK)
                .unwrap();
        }
        assert_eq!(
            one.chunks.iter().map(|c| c.len()).collect::<Vec<_>>(),
            [1024, 1024, 952]
        );
        assert!(one.values(0).eq((0..3000).map(f64::from)));
        // A full last chunk is shared too.
        let full = series(&["a"], 0..2048, 1.0);
        assert_eq!(
            shared(
                &full,
                &full.append(&series(&["a"], [5000], 1.0), NO_CHECK).unwrap()
            ),
            2
        );
    }

    #[test]
    fn late_points_share_the_chunks_before_them() {
        let s = series(&["a"], (0..5000).map(|t| t * 2), 1.0);
        let grown = s
            .append(&series(&["a"], [4097, 4098], 2.0), NO_CHECK)
            .unwrap();
        assert_eq!((grown.len(), shared(&s, &grown)), (5001, 2));
        assert_eq!(grown.get(2049).unwrap().value(0), 2.0);
        assert_eq!(grown.get(2050).unwrap().value(0), 2.0);
        // A gap hides no value.
        let gap = s
            .append(&series(&["a"], [4098], f64::NAN), NO_CHECK)
            .unwrap();
        assert_eq!(gap, s);
    }

    #[test]
    fn is_what_merge_gives() {
        let mut state = 7u64;
        let mut below = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let names: [&[&str]; 4] = [&["a"], &["b"], &["b", "a"], &["c", "a"]];
        for _ in 0..200 {
            let mut s = series(&["a", "b"], 0..below(3000) as i64, 1.0);
            for _ in 0..5 {
                let from = below(4000) as i64;
                let step = 1 + below(3) as usize;
                let value = if below(4) == 0 {
                    f64::NAN
                } else {
                    below(100) as f64
                };
                let times = (from..from + below(300) as i64).step_by(step);
                let points = series(names[below(4) as usize], times, value);
                let merged = Series::merge(&[&s, &points], Overlap::Last, None, NO_CHECK).unwrap();
                s = s.append(&points, NO_CHECK).unwrap();
                assert_eq!(s, merged);
            }
        }
    }

    #[test]
    fn zones() {
        let zoned = |zone| {
            let mut b = SeriesBuilder::new(["a"]).unwrap().zone(Tz::find(zone));
            b.push(1, &[1.0]).unwrap();
            b.finish().unwrap()
        };
        let (prague, utc, none) = (
            zoned("Europe/Prague"),
            zoned("UTC"),
            series(&["a"], [2], 1.0),
        );
        assert_eq!(
            prague.append(&none, NO_CHECK).unwrap().zone(),
            prague.zone()
        );
        assert_eq!(
            none.append(&prague, NO_CHECK).unwrap().zone(),
            prague.zone()
        );
        assert!(prague.append(&utc, NO_CHECK).is_err());
    }
}

//! One point per bucket of time.

use std::ops::Range;
use std::sync::Arc;

use super::aggregate::{Aggregate, Aggregator};
use super::merge::{Points, points_before};
use super::{Series, check_names};
use crate::interrupt::{CHECK_EVERY, Check};
use crate::period::Buckets;
use crate::tz::Tz;
use crate::{Error, Result};

/// How [`Series::resample`] uses the borders of buckets.
#[derive(Clone, Copy, Debug, Default)]
pub struct Borders {
    /// Points are at the ends of their buckets, not at the starts.
    pub label_end: bool,
    /// A point on a border is in the bucket that ends there, not in the one that starts.
    pub closed_end: bool,
    /// Leaves out the first bucket if it starts before the first point, and the last one if it
    /// ends after the last point.
    pub whole: bool,
}

impl Series {
    /// One point for each of `buckets` that has points. `columns` are the columns to make: the
    /// one that each is made of, the aggregate and the name. `zone` is that of the new series.
    pub fn resample(
        &self,
        mut buckets: Buckets,
        columns: Vec<(usize, Aggregate, Arc<str>)>,
        borders: Borders,
        zone: Option<Tz>,
        check: Check<'_>,
    ) -> Result<Series> {
        let names: Arc<[Arc<str>]> = columns.iter().map(|(.., name)| name.clone()).collect();
        check_names(&names)?;
        let mut aggregators: Vec<(usize, Aggregator)> = columns
            .iter()
            .map(|&(column, aggregate, _)| (column, Aggregator::new(aggregate)))
            .collect();
        let mut values = vec![f64::NAN; aggregators.len()];
        let mut points = Points::new(aggregators.len());
        let (Some(first), Some(last)) = (self.first_time(), self.last_time()) else {
            return Ok(Series::from_chunks(names, zone, Vec::new()));
        };
        // Times until the end of a bucket are in it; if that is closed, one nanosecond more.
        let after = i128::from(borders.closed_end);
        let mut finish = |bucket: &Range<i128>, aggregators: &mut [(usize, Aggregator)]| {
            for (value, (_, aggregator)) in values.iter_mut().zip(aggregators) {
                *value = aggregator.take();
            }
            let covered = i128::from(first) <= bucket.start && bucket.end <= i128::from(last);
            if borders.whole && !covered {
                return Ok(());
            }
            let (time, side) = match borders.label_end {
                true => (bucket.end, "ends"),
                false => (bucket.start, "starts"),
            };
            let time = i64::try_from(time).map_err(|_| {
                Error::Runtime(format!(
                    "a bucket {side} outside the times of a series (years 1677 to 2262)"
                ))
            })?;
            points.push(time, &values);
            Ok(())
        };

        let mut bucket = buckets.around(i128::from(first) - after);
        let mut unchecked = CHECK_EVERY;
        for chunk in &self.chunks {
            let mut at = 0;
            while at < chunk.len() {
                let time = i128::from(chunk.times[at]) - after;
                if time >= bucket.end {
                    finish(&bucket, &mut aggregators)?;
                    bucket = buckets.around(time);
                }
                let len = match i64::try_from(bucket.end + after) {
                    Ok(end) => points_before(&chunk.times[at..], end),
                    Err(_) => chunk.len() - at,
                };
                // A bucket takes longer than a point.
                unchecked += len + 16;
                if unchecked >= CHECK_EVERY {
                    check()?;
                    unchecked = 0;
                }
                for (column, aggregator) in &mut aggregators {
                    aggregator.add(&chunk.columns[*column][at..at + len]);
                }
                at += len;
            }
        }
        finish(&bucket, &mut aggregators)?;
        Ok(Series::from_chunks(names, zone, points.finish()))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::super::CHUNK_POINTS;
    use super::super::aggregate::{percentile_cont, stdev};
    use super::super::merge::tests::{random, table};
    use super::*;
    use crate::SeriesBuilder;
    use crate::period::Period;

    const GO: Check<'_> = &|| Ok(());
    const HOUR: i64 = 3_600_000_000_000;
    const ALL: [Aggregate; 9] = [
        Aggregate::First,
        Aggregate::Last,
        Aggregate::Min,
        Aggregate::Max,
        Aggregate::Sum,
        Aggregate::Avg,
        Aggregate::Median,
        Aggregate::Count,
        Aggregate::Stdev,
    ];

    fn all(columns: usize) -> Vec<(usize, Aggregate, Arc<str>)> {
        (0..columns)
            .flat_map(|c| ALL.map(|a| (c, a, format!("{c}{a:?}").into())))
            .collect()
    }

    fn buckets(period: &str, zone: Option<Tz>) -> Buckets {
        Buckets::new(Period::parse(period).unwrap(), zone.into())
    }

    /// Points `1 + up to spread` minutes apart from `first` on, with whole numbers and gaps.
    fn minutes(state: &mut u64, first: i64, points: usize, spread: u64) -> Series {
        let mut b = SeriesBuilder::new(["a", "b"]).unwrap();
        let mut time = first;
        for _ in 0..points {
            time += (1 + random(state, spread) as i64) * HOUR / 60;
            let mut value = || match random(state, 4) {
                0 => f64::NAN,
                _ => random(state, 1000) as f64 - 500.0,
            };
            b.push(time, &[value(), value()]).unwrap();
        }
        let s = b.finish().unwrap();
        // So that chunks are not cut at round places.
        let cut = random(state, 1 + points as u64 / 3) as usize;
        s.slice(cut..points)
    }

    /// Every aggregate, border and period gives what sorting the points into a map by the
    /// bucket of each one does.
    #[test]
    fn resamples_as_a_plain_map_does() {
        let state = &mut 5;
        let (spring, autumn) = (1_711_756_800, 1_729_900_800);
        for round in 0..40 {
            let zone = ["Europe/Prague", "Australia/Lord_Howe", "UTC"][round % 3];
            let zone = Tz::find(zone);
            let period = ["5m", "1h", "4h", "7h", "1d", "1w", "1mo"][round % 7];
            let first = if round % 2 == 0 { spring } else { autumn } * 1_000_000_000;
            let points = [1, 40, 1024, 4000][random(state, 4) as usize];
            let spread = [1, 5, 300][random(state, 3) as usize];
            let s = minutes(state, first, points, spread);
            let columns = all(2);
            for (label_end, closed_end, whole) in [
                (false, false, false),
                (true, false, true),
                (false, true, true),
                (true, true, false),
            ] {
                let mut groups: BTreeMap<(i128, i128), Vec<Vec<f64>>> = BTreeMap::new();
                for p in s.points() {
                    let time = i128::from(p.time()) - i128::from(closed_end);
                    // Without what the walk before it may have left behind.
                    let bucket = buckets(period, zone).around(time);
                    let group = groups
                        .entry((bucket.start, bucket.end))
                        .or_insert_with(|| vec![Vec::new(); 2]);
                    for (group, v) in group.iter_mut().zip(p.values()) {
                        group.extend((!v.is_nan()).then_some(v));
                    }
                }
                let ends = [s.first_time(), s.last_time()].map(|t| i128::from(t.unwrap()));
                groups.retain(|&(start, end), _| !whole || start >= ends[0] && end <= ends[1]);
                let want: Vec<(i64, Vec<Option<f64>>)> = groups
                    .iter_mut()
                    .map(|(&(start, end), group)| {
                        let values = columns.iter().map(|&(c, aggregate, _)| {
                            let v = &mut group[c].clone();
                            let sum: f64 = v.iter().sum();
                            match aggregate {
                                Aggregate::Count => Some(v.len() as f64),
                                _ if v.is_empty() => None,
                                Aggregate::First => v.first().copied(),
                                Aggregate::Last => v.last().copied(),
                                Aggregate::Min => v.iter().copied().reduce(f64::min),
                                Aggregate::Max => v.iter().copied().reduce(f64::max),
                                Aggregate::Sum => Some(sum),
                                Aggregate::Avg => Some(sum / v.len() as f64),
                                Aggregate::Median => percentile_cont(v, 0.5),
                                Aggregate::Stdev => Some(stdev(v, true)),
                            }
                        });
                        let time = if label_end { end } else { start };
                        (time as i64, values.collect())
                    })
                    .collect();
                let borders = Borders {
                    label_end,
                    closed_end,
                    whole,
                };
                let new = s
                    .resample(buckets(period, zone), columns.clone(), borders, zone, GO)
                    .unwrap();
                assert!(table(&new) == want, "round {round}, {period}, {borders:?}");
                assert_eq!(new.zone(), zone);
            }
        }
    }

    #[test]
    fn long_sums_do_not_drift() {
        let points = 200_000;
        let times = (0..points).map(|i| i * 1000).collect();
        let s = SeriesBuilder::from_columns(["a"], times, vec![vec![0.1; points as usize]]);
        let s = s.unwrap().finish().unwrap();
        let columns = [Aggregate::Sum, Aggregate::Avg].map(|a| (0, a, format!("{a:?}").into()));
        let new = s.resample(
            buckets("1d", None),
            columns.to_vec(),
            Borders::default(),
            None,
            GO,
        );
        assert_eq!(table(&new.unwrap()), [(0, vec![Some(20_000.0), Some(0.1)])]);
    }

    /// The first and the last bucket may start before or end after all times of series.
    #[test]
    fn ends_of_the_range() {
        let mut b = SeriesBuilder::new(["a"]).unwrap();
        for t in [i64::MIN, 0, i64::MAX] {
            b.push(t, &[1.0]).unwrap();
        }
        let s = b.finish().unwrap();
        let count = |period: &str, label_end, closed_end, whole| {
            let columns = vec![(0, Aggregate::Count, "n".into())];
            let borders = Borders {
                label_end,
                closed_end,
                whole,
            };
            s.resample(buckets(period, None), columns, borders, None, GO)
                .map(|s| s.len())
        };
        assert_eq!(count("1ns", false, false, false).unwrap(), 3);
        for period in ["1s", "1h", "1d", "1y"] {
            assert!(count(period, false, false, false).is_err());
            assert!(count(period, true, true, false).is_err());
            assert_eq!(count(period, false, false, true).unwrap(), 1, "{period}");
            assert_eq!(count(period, true, true, true).unwrap(), 1, "{period}");
        }
    }

    #[test]
    fn long_work_can_be_stopped() {
        let s = minutes(&mut 1, 0, 4 * CHUNK_POINTS, 1);
        for period in ["1m", "1y"] {
            let calls = std::cell::Cell::new(0);
            let stop_at = |at| {
                calls.set(0);
                s.resample(
                    buckets(period, None),
                    all(1),
                    Borders::default(),
                    None,
                    &|| {
                        calls.set(calls.get() + 1);
                        match calls.get() == at {
                            true => Err(Error::Cancelled("stop".into())),
                            false => Ok(()),
                        }
                    },
                )
            };
            assert!(stop_at(0).is_ok());
            let calls = calls.get();
            assert!(calls >= 3, "{calls}");
            assert!((1..=calls).all(|at| stop_at(at).is_err()));
        }
    }
}

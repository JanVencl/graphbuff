//! Series beside their own periods: aggregates since the start of each period, and the values
//! one period earlier.

use std::sync::Arc;

use super::aggregate::Aggregate;
use super::rolling::Starts;
use super::{Chunk, Series};
use crate::Result;
use crate::interrupt::{Check, room};
use crate::period::{Before, Buckets};
use crate::temporal::Duration;
use crate::tz::Tz;

impl Series {
    /// Aggregates at every point over the points of its bucket up to it. So the last point of
    /// a bucket has what [`Series::resample`] makes of it. `columns` are as there, and so is
    /// `closed_end`: a point on a border is in the bucket that ends there. `zone` is that of
    /// the new series, which shares the times.
    pub fn period_to_date(
        &self,
        mut buckets: Buckets,
        columns: Vec<(usize, Aggregate, Arc<str>)>,
        closed_end: bool,
        zone: Option<Tz>,
        check: Check<'_>,
    ) -> Result<Series> {
        room::<usize>(self.len(), check)?;
        let mut starts = Vec::with_capacity(self.len());
        // The start of the last bucket, as a point, and its end.
        let mut bucket: Option<(usize, i128)> = None;
        for chunk in &self.chunks {
            check()?;
            for &time in chunk.times.iter() {
                let time = i128::from(time) - i128::from(closed_end);
                let (start, _) = match bucket {
                    Some(b) if time < b.1 => b,
                    _ => *bucket.insert((starts.len(), buckets.around(time).end)),
                };
                starts.push(start);
            }
        }
        self.windows(&Starts::At(starts), columns, 1, zone, check)
    }

    /// At every point, the values of the point one `step` earlier, by the calendar of `zone`,
    /// which is that of the new series. Months and days go back as in
    /// [`Temporal::plus`](crate::Temporal::plus): a month before 31 March is the last day of
    /// February. Without a point at that time, the last one before counts if it is no more than
    /// `tolerance` older; else the values are gaps. No step has a negative part. Shares the
    /// times.
    pub fn same_period(
        &self,
        step: Duration,
        tolerance: Option<Duration>,
        zone: Option<Tz>,
        check: Check<'_>,
    ) -> Result<Series> {
        let mut earlier = Before::new(step, zone);
        let mut oldest = tolerance.map(|t| Before::new(t, zone));
        let mut places: Vec<Option<(usize, usize)>> = Vec::new();
        let mut last = (0, 0);
        let mut chunks = Vec::with_capacity(self.chunks.len());
        for chunk in &self.chunks {
            check()?;
            places.clear();
            places.extend(chunk.times.iter().map(|&time| {
                // No point is before the times of series.
                let time = i64::try_from(earlier.of(time)).ok()?;
                last = self.last_until(time, last)?;
                let found = self.chunks[last.0].times[last.1];
                let near = match &mut oldest {
                    None => found == time,
                    Some(oldest) => oldest.of(time) <= found.into(),
                };
                near.then_some(last)
            }));
            let mut columns = Vec::with_capacity(self.names.len());
            self.values_at(&places, &mut columns);
            chunks.push(Arc::new(Chunk {
                times: chunk.times.clone(),
                columns,
            }));
        }
        Ok(Series::from_chunks(self.names.clone(), zone, chunks))
    }

    /// The last point at `time` or before it, as its chunk and the place in it. Fast if it is
    /// `near` or the next one.
    fn last_until(&self, time: i64, near: (usize, usize)) -> Option<(usize, usize)> {
        let (c, at) = near;
        let is_last = |times: &[i64], at: usize| {
            times.get(at).is_some_and(|&t| t <= time)
                && times.get(at + 1).is_some_and(|&t| t > time)
        };
        let times = self.chunks.get(c)?.times();
        if let Some(at) = [at, at + 1].into_iter().find(|&at| is_last(times, at)) {
            return Some((c, at));
        }
        let c = self
            .chunks
            .partition_point(|chunk| chunk.first_time() <= time)
            .checked_sub(1)?;
        let after = self.chunks[c].times.partition_point(|&t| t <= time);
        Some((c, after - 1))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::super::merge::tests::{random, table};
    use super::super::resample::Borders;
    use super::*;
    use crate::period::{Period, parse_step};
    use crate::{Error, SeriesBuilder, Temporal};

    const GO: Check<'_> = &|| Ok(());
    const HOUR: i64 = 3_600_000_000_000;
    const ZONES: [&str; 3] = ["Europe/Prague", "Australia/Lord_Howe", "UTC"];

    /// Points a whole number of half hours apart, with gaps, from late 2023 on.
    fn sample(state: &mut u64, points: usize, spread: u64) -> Series {
        let mut b = SeriesBuilder::new(["a", "b"]).unwrap();
        let mut time = 1_700_000_000 / 3600 * HOUR;
        for _ in 0..points {
            time += (1 + random(state, spread) as i64) * HOUR / 2;
            let mut value = || match random(state, 4) {
                0 => f64::NAN,
                _ => random(state, 1000) as f64 - 500.0,
            };
            b.push(time, &[value(), value()]).unwrap();
        }
        b.finish().unwrap()
    }

    /// At each point, the series up to there resampled has that as its last point.
    #[test]
    fn period_to_date_is_the_last_bucket_so_far() {
        let state = &mut 3;
        let columns: Vec<_> = [
            Aggregate::First,
            Aggregate::Last,
            Aggregate::Min,
            Aggregate::Max,
            Aggregate::Median,
            Aggregate::Count,
            Aggregate::Sum,
        ]
        .into_iter()
        .flat_map(|a| [0, 1].map(|c| (c, a, format!("{a:?}{c}").into())))
        .collect();
        for round in 0..18 {
            let s = sample(state, 1500, [1, 5, 60][round % 3]);
            let zone = Tz::find(ZONES[round / 3 % 3]);
            let period = ["1d", "7h", "1mo", "1w", "1q", "1y"][round % 6];
            let buckets = Buckets::new(Period::parse(period).unwrap(), zone.into());
            let closed_end = round % 2 == 0;
            let new = s
                .period_to_date(buckets.clone(), columns.clone(), closed_end, zone, GO)
                .unwrap();
            assert_eq!((new.len(), new.zone()), (s.len(), zone));
            let rows = table(&new);
            let borders = Borders {
                closed_end,
                ..Borders::default()
            };
            for i in (0..s.len()).step_by(7) {
                let so_far = s.slice(0..i + 1);
                let so_far = so_far.resample(buckets.clone(), columns.clone(), borders, zone, GO);
                let want = table(&so_far.unwrap()).pop().unwrap().1;
                assert_eq!(rows[i].1, want, "{period} {zone:?} {i}");
            }
        }
    }

    /// Gives what looking up `time - duration` among all points does.
    #[test]
    fn same_period_is_a_duration_earlier() {
        let state = &mut 9;
        for round in 0..36 {
            let s = sample(
                state,
                [0, 1, 1500, 3000][round % 4],
                [1, 3, 40][round / 4 % 3],
            );
            let zone = Tz::find(ZONES[round % 3]);
            let steps = ["1d", "1mo", "1y", "1h", "1q", "2w"];
            let step = parse_step(steps[round % 6]).unwrap();
            let tolerance = (round % 5 > 1).then(|| parse_step("3h").unwrap());
            let new = s.same_period(step, tolerance, zone, GO).unwrap();
            assert_eq!(new.zone(), zone);
            let points: BTreeMap<_, _> = table(&s).into_iter().collect();
            let back = |time: i64, d: &Duration| {
                let time = Temporal::at_instant_in(time.into(), zone.unwrap()).unwrap();
                match time.plus(&d.negate().unwrap()).unwrap().canonical() {
                    Temporal::DateTime { days, nanos, .. } => {
                        i128::from(days) * i128::from(24 * HOUR) + i128::from(nanos)
                    }
                    t => panic!("{t:?}"),
                }
            };
            for (time, row) in table(&new) {
                let from = i64::try_from(back(time, &step)).unwrap();
                let oldest = tolerance.map_or(from.into(), |t| back(from, &t));
                let found = points.range(..=from).next_back();
                let found = found.filter(|(t, _)| i128::from(**t) >= oldest);
                let want = found.map_or(vec![None; 2], |(_, row)| row.clone());
                assert_eq!(row, want, "round {round}, {time}");
            }
        }
    }

    #[test]
    fn long_work_can_be_stopped() {
        let s = sample(&mut 1, 5000, 1);
        let stop: Check<'_> = &|| Err(Error::Cancelled("stop".into()));
        let buckets = Buckets::new(Period::parse("1d").unwrap(), None.into());
        let columns = vec![(0, Aggregate::Sum, "a".into())];
        assert!(
            s.period_to_date(buckets, columns, false, None, stop)
                .is_err()
        );
        let day = parse_step("1d").unwrap();
        assert!(s.same_period(day, None, None, stop).is_err());
    }
}

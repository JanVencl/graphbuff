//! Series with a point at every step of a period.
//!
//! * The steps are the starts of [`Buckets`].
//! * [`Series::steps`] finds the buckets at whose starts all points are.
//! * [`Series::as_freq`] adds the steps without a point.
//! * [`Series::period`] finds the period of a series.

use std::ops::Range;
use std::sync::Arc;

use super::{CHUNK_POINTS, Chunk, Fill, Series, between};
use crate::interrupt::{Check, room};
use crate::period::{Buckets, Period, Zone};
use crate::temporal::{NANOS_PER_DAY, NANOS_PER_SECOND, Temporal};
use crate::tz::Tz;
use crate::{Error, Result};

/// The most points that [`Series::as_freq`] makes.
const MAX_STEPS: i128 = 100_000_000;

impl Series {
    /// The buckets of `period` at whose starts all points are: the usual ones, or those with
    /// an offset, such as days from 16:00, or months from their last day. `None` if there are
    /// none.
    pub fn steps(&self, period: Period, zone: Zone, check: Check<'_>) -> Result<Option<Buckets>> {
        let time = self.first_time().unwrap_or(0);
        for buckets in Buckets::starting_at(period, zone, time) {
            if self.on_steps(buckets.clone(), check)?.is_some() {
                return Ok(Some(buckets));
            }
        }
        Ok(None)
    }

    /// How many points are one step after the one before, if all are at starts of `buckets`.
    fn on_steps(&self, mut buckets: Buckets, check: Check<'_>) -> Result<Option<usize>> {
        let (mut next, mut steps) = (None, 0);
        for chunk in &self.chunks {
            check()?;
            for &time in chunk.times() {
                let time = i128::from(time);
                let bucket = buckets.around(time);
                if bucket.start != time {
                    return Ok(None);
                }
                steps += usize::from(next == Some(time));
                next = Some(bucket.end);
            }
        }
        Ok(Some(steps))
    }

    /// The series with a point at the start of each of `buckets` from the first point to the
    /// last. With `from`, also at those from there on, and with `to` at those before it.
    ///
    /// The new points have gaps, or what `fill` makes of the points before and after, as far
    /// as there are any; gaps in those count as values. At most `limit` new points in a row are
    /// filled, those next to the value they get, and for [`Fill::Linear`] and [`Fill::Value`]
    /// the first ones. The gaps of the series stay.
    ///
    /// Fails if a point is not at the start of a bucket. `zone` is that of the new series.
    /// Shares all points if there are no new ones.
    pub fn as_freq(
        &self,
        mut buckets: Buckets,
        (from, to): (Option<i64>, Option<i64>),
        fill: Option<(Fill, usize)>,
        zone: Option<Tz>,
        check: Check<'_>,
    ) -> Result<Series> {
        let shared = |chunks| Series::from_chunks(self.names.clone(), zone, chunks);
        if let Some(first) = self.first_time()
            && buckets.around(first.into()).start != first.into()
        {
            return Err(off_steps(first, zone));
        }
        let from = from.map(|from| {
            let bucket = buckets.around(from.into());
            match bucket.start == from.into() {
                true => bucket.start,
                false => bucket.end,
            }
        });
        // Until the end of time if there are no points.
        let first = from.into_iter().chain(self.first_time().map(i128::from));
        let until = to.map(i128::from);
        let until = until
            .into_iter()
            .chain(self.last_time().map(|t| i128::from(t) + 1));
        let (Some(first), Some(until)) = (first.min(), until.max()) else {
            return Ok(shared(Vec::new()));
        };
        if first >= until {
            return Ok(shared(Vec::new()));
        }
        let steps = (until - first) / buckets.length();
        if steps > MAX_STEPS {
            return Err(Error::Runtime(format!(
                "a point per period would be about {steps} points, more than the {MAX_STEPS} that \
                 are allowed: take a longer period, or a part of the series"
            )));
        }
        let steps = steps as usize + 1;
        room::<f64>(steps.saturating_mul(1 + self.names.len()), check)?;

        // The times in chunks, and the place among them of each point.
        let mut chunks: Vec<Arc<Vec<i64>>> = Vec::with_capacity(steps.div_ceil(CHUNK_POINTS));
        let mut places: Vec<usize> = Vec::with_capacity(self.len());
        let mut points = self.times().peekable();
        let mut time = first;
        let mut total = 0;
        while time < until {
            check()?;
            let mut times = Vec::with_capacity(CHUNK_POINTS);
            while time < until && times.len() < CHUNK_POINTS {
                let at = i64::try_from(time).expect("between two times of a series");
                if points.peek().is_some_and(|&t| t <= at) {
                    let point = points.next().expect("peeked");
                    if point != at {
                        return Err(off_steps(point, zone));
                    }
                    places.push(total + times.len());
                }
                times.push(at);
                time = buckets.around(time).end;
            }
            total += times.len();
            times.shrink_to_fit();
            chunks.push(Arc::new(times));
        }
        if let Some(point) = points.next() {
            return Err(off_steps(point, zone));
        }
        if total == self.len() {
            return Ok(shared(self.chunks.clone()));
        }

        let filler = Filler {
            series: self,
            places,
            total,
            fill,
        };
        let mut gaps: Option<Arc<Vec<f64>>> = None;
        let (mut start, mut point) = (0, 0);
        let mut made = Vec::with_capacity(chunks.len());
        for times in chunks {
            check()?;
            let steps = start..start + times.len();
            let after = &filler.places[point..];
            let points = point..point + after.partition_point(|&place| place < steps.end);
            (start, point) = (steps.end, points.end);
            let columns = 0..self.names.len();
            let columns = if points.len() == times.len() {
                columns
                    .map(|c| self.window(c, points.start as i128, points.len()))
                    .collect()
            } else if points.is_empty() && fill.is_none() {
                let gaps = match &gaps {
                    Some(gaps) if gaps.len() == times.len() => gaps.clone(),
                    _ => gaps.insert(Arc::new(vec![f64::NAN; times.len()])).clone(),
                };
                columns.map(|_| gaps.clone()).collect()
            } else {
                columns
                    .map(|c| Arc::new(filler.column(c, &times, &steps, &points)))
                    .collect()
            };
            made.push(Arc::new(Chunk { times, columns }));
        }
        Ok(shared(made))
    }

    /// The period at whose starts all points are ([`Self::steps`], by the calendar of the
    /// series), and which more than half of the points are after the one before. The longest
    /// unit is tried first. `None` if there is none, or for fewer than three points.
    pub fn period(&self, check: Check<'_>) -> Result<Option<Period>> {
        const DAY: i64 = NANOS_PER_DAY;
        if self.len() < 3 {
            return Ok(None);
        }
        // If most points are one step apart, the middle distance is a step, as others are longer.
        room::<i64>(self.len(), check)?;
        let mut apart = Vec::with_capacity(self.len());
        for (chunk, next) in self.chunks.iter().zip(1..) {
            check()?;
            let times = chunk.times();
            apart.extend(times.windows(2).map(|t| t[1].saturating_sub(t[0])));
            if let Some(next) = self.chunks.get(next) {
                apart.push(next.first_time().saturating_sub(chunk.last_time()));
            }
        }
        let middle = (apart.len() - 1) / 2;
        let step = *apart.select_nth_unstable(middle).1;
        drop(apart);

        let rounded = |unit: i64| step / unit + i64::from(step % unit >= unit / 2);
        // A month is 28 to 31 days, and a day with a change of the clocks is a bit off 24 hours.
        let months = rounded(DAY * 487 / 16);
        let days = rounded(DAY);
        let off = step.abs_diff(days.saturating_mul(DAY));
        let near = off <= 3 * 3600 * NANOS_PER_SECOND as u64;
        let periods = [
            (months > 0).then_some(Period::Months(months)),
            (days > 0 && near).then_some(Period::Days(days)),
            (step < DAY).then_some(Period::Clock(step)),
        ];
        for period in periods.into_iter().flatten() {
            for buckets in Buckets::starting_at(period, self.zone.into(), self.chunks[0].times[0]) {
                let steps = self.on_steps(buckets, check)?;
                if steps.is_some_and(|steps| 2 * steps > self.len() - 1) {
                    return Ok(Some(period));
                }
            }
        }
        Ok(None)
    }
}

/// The error for a point at `time`, which is not at the start of a bucket.
fn off_steps(time: i64, zone: Option<Tz>) -> Error {
    let time = match zone {
        Some(zone) => Temporal::at_instant_in(time.into(), zone),
        None => Temporal::from_epoch_nanos(time.into()),
    };
    match time {
        Ok(time) => Error::Runtime(format!(
            "the point at {time} is not where a period starts: ts.resample() makes one point per \
             period, and the option `offset` moves the starts"
        )),
        Err(e) => e,
    }
}

/// Makes the columns of [`Series::as_freq`].
struct Filler<'a> {
    series: &'a Series,
    /// The step at which each point is.
    places: Vec<usize>,
    /// The number of steps.
    total: usize,
    fill: Option<(Fill, usize)>,
}

impl Filler<'_> {
    /// The values of column `c` at `steps`, which are at `times` and have the points `points`.
    fn column(
        &self,
        c: usize,
        times: &[i64],
        steps: &Range<usize>,
        points: &Range<usize>,
    ) -> Vec<f64> {
        // With the point before and the one after; a gap if there is none.
        let known = self
            .series
            .window(c, points.start as i128 - 1, points.len() + 2);
        let mut values = vec![f64::NAN; steps.len()];
        for (&place, &v) in self.places[points.clone()].iter().zip(&known[1..]) {
            values[place - steps.start] = v;
        }
        let Some((fill, limit)) = self.fill else {
            return values;
        };
        // The new points before each point, and those after the last one.
        for (next, ends) in (points.start..=points.end).zip(known.windows(2)) {
            let start = next.checked_sub(1).map_or(0, |last| self.places[last] + 1);
            let end = self.places.get(next).copied().unwrap_or(self.total);
            let new = match fill {
                Fill::Next => start.max(end.saturating_sub(limit))..end,
                _ => start..end.min(start.saturating_add(limit)),
            };
            let new = new.start.max(steps.start)..new.end.min(steps.end);
            if new.is_empty() {
                continue;
            }
            let new = new.start - steps.start..new.end - steps.start;
            let into = &mut values[new.clone()];
            match fill {
                Fill::Value(v) => into.fill(v),
                Fill::Previous => into.fill(ends[0]),
                Fill::Next => into.fill(ends[1]),
                Fill::Linear => {
                    let time = |point: usize| self.series.get(point).map(|p| p.time());
                    let (Some(from), Some(to)) = (next.checked_sub(1).and_then(time), time(next))
                    else {
                        continue;
                    };
                    let since = |t: i64| (i128::from(t) - i128::from(from)) as f64;
                    for (v, &time) in into.iter_mut().zip(&times[new]) {
                        *v = between(ends[0], ends[1], since(time) / since(to));
                    }
                }
            }
        }
        values
    }
}

#[cfg(test)]
mod tests {
    use super::super::merge::tests::{random, table};
    use super::super::{Aggregate, Borders};
    use super::*;
    use crate::SeriesBuilder;
    use crate::temporal::Duration;

    const GO: Check<'_> = &|| Ok(());
    const HOUR: i64 = 3600 * NANOS_PER_SECOND;
    const FILLS: [Option<Fill>; 5] = [
        None,
        Some(Fill::Previous),
        Some(Fill::Next),
        Some(Fill::Linear),
        Some(Fill::Value(-1.0)),
    ];

    fn zones() -> [Option<Tz>; 5] {
        [
            None,
            Tz::find("Europe/Prague"),
            Tz::find("America/Havana"),
            Tz::find("Australia/Lord_Howe"),
            Tz::find("America/Sao_Paulo"),
        ]
    }

    fn buckets(period: &str, zone: Option<Tz>) -> Buckets {
        Buckets::new(Period::parse(period).unwrap(), zone.into())
    }

    /// `count` steps of `buckets` from the one around `time`.
    fn steps(buckets: &mut Buckets, time: i64, count: usize) -> Vec<i64> {
        let mut at = buckets.around(time.into()).start;
        let mut next = || {
            let time = at as i64;
            at = buckets.around(at).end;
            time
        };
        (0..count).map(|_| next()).collect()
    }

    /// A series of two columns with gaps at some of `times`, each with a chance of one in `rare`
    /// not to be there.
    fn some(state: &mut u64, times: &[i64], rare: u64, zone: Option<Tz>) -> Series {
        let mut b = SeriesBuilder::new(["a", "b"]).unwrap().zone(zone);
        for &time in times {
            if random(state, rare) > 0 {
                let mut value = || match random(state, 6) {
                    0 => f64::NAN,
                    v => v as f64 + 0.1,
                };
                let values = [value(), value()];
                b.push(time, &values).unwrap();
            }
        }
        b.finish().unwrap()
    }

    const PERIODS: [&str; 12] = [
        "1s", "5m", "30m", "1h", "4h", "7h", "1d", "3d", "1w", "1mo", "1q", "1y",
    ];

    /// Gives what a look at each step does, with all fills and limits.
    #[test]
    fn fills_steps_as_a_plain_search_does() {
        let state = &mut 21;
        for round in 0..240 {
            let zone = zones()[random(state, 5) as usize];
            let mut b = buckets(PERIODS[round % 12], zone);
            // March, before most clocks change, of some year.
            let time = (1_709_000_000 + random(state, 9) as i64 * 86_400 * 41) * NANOS_PER_SECOND;
            let all = steps(
                &mut b,
                time,
                [3, 60, 200, 2600][random(state, if round % 12 < 8 { 4 } else { 3 }) as usize]
                    .min(if round % 12 == 11 { 60 } else { 2600 }),
            );
            let rare = [2, 5, 1000][random(state, 3) as usize];
            let full = some(state, &all, rare, zone);
            let cut = random(state, 1 + full.len() as u64 / 3) as usize;
            let s = full.slice(cut..full.len() - cut);
            let pick = |state: &mut u64| {
                let near = all[random(state, all.len() as u64) as usize];
                (random(state, 2) > 0).then_some(near + random(state, 2) as i64)
            };
            let (from, to) = (pick(state), pick(state));
            for fill in FILLS {
                let limit = [1, 3, usize::MAX][random(state, 3) as usize];
                let made = s
                    .as_freq(b.clone(), (from, to), fill.map(|f| (f, limit)), zone, GO)
                    .unwrap();
                let points: Vec<_> = s
                    .points()
                    .map(|p| (p.time(), p.values().collect::<Vec<_>>()))
                    .collect();
                let first = from.into_iter().chain(s.first_time()).min();
                let until = to.into_iter().chain(s.last_time().map(|t| t + 1)).max();
                let mut want = Vec::new();
                if let (Some(first), Some(until)) = (first, until) {
                    let times: Vec<i64> = all
                        .iter()
                        .copied()
                        .filter(|t| (first..until).contains(t))
                        .collect();
                    for (i, &t) in times.iter().enumerate() {
                        let after = points.partition_point(|p| p.0 < t);
                        let row = match points.get(after) {
                            Some((time, values)) if *time == t => values.clone(),
                            next => {
                                let last = after.checked_sub(1).map(|i| &points[i]);
                                let place = |time: i64| times.partition_point(|&t| t < time);
                                let since = last.map_or(i + 1, |p| i - place(p.0));
                                let ahead = next.map(|p| place(p.0) - i);
                                (0..2)
                                    .map(|c| match (fill, last, next) {
                                        (Some(Fill::Next), _, Some(b))
                                            if ahead.unwrap() <= limit =>
                                        {
                                            b.1[c]
                                        }
                                        (Some(Fill::Next) | None, ..) => f64::NAN,
                                        _ if since > limit => f64::NAN,
                                        (Some(Fill::Value(v)), ..) => v,
                                        (Some(Fill::Previous), Some(a), _) => a.1[c],
                                        (Some(Fill::Linear), Some(a), Some(b)) => {
                                            let share = (t - a.0) as f64 / (b.0 - a.0) as f64;
                                            a.1[c] + (b.1[c] - a.1[c]) * share
                                        }
                                        _ => f64::NAN,
                                    })
                                    .collect()
                            }
                        };
                        want.push((
                            t,
                            row.into_iter()
                                .map(|v| (!v.is_nan()).then_some(v))
                                .collect::<Vec<_>>(),
                        ));
                    }
                }
                assert!(
                    table(&made) == want,
                    "round {round}, {fill:?}, {limit}, {from:?}, {to:?}"
                );
            }
        }
    }

    /// Up to shorter periods and back.
    #[test]
    fn resampling_gives_back_the_values() {
        use Aggregate::*;
        let state = &mut 33;
        for round in 0..120 {
            let zone = zones()[round % 5];
            let (long, short) = [
                ("1d", "1h"),
                ("1d", "7h"),
                ("1h", "5m"),
                ("1mo", "1d"),
                ("1w", "1d"),
                ("1y", "1mo"),
                ("1q", "1d"),
            ][round % 7];
            let mut b = buckets(long, zone);
            let all = steps(&mut b, 1_709_000_000 * NANOS_PER_SECOND, 40);
            let s = some(state, &all, 5, zone);
            let whole = |fill| s.as_freq(b.clone(), (None, None), fill, zone, GO).unwrap();
            for fill in FILLS {
                let fill = fill.map(|f| (f, usize::MAX));
                let up = s
                    .as_freq(buckets(short, zone), (None, None), fill, zone, GO)
                    .unwrap();
                let down = |how| {
                    let columns = s.names().iter().enumerate();
                    let columns = columns.map(|(c, name)| (c, how, name.clone())).collect();
                    up.resample(b.clone(), columns, Borders::default(), zone, GO)
                        .unwrap()
                };
                let same: &[Aggregate] = match fill {
                    None => &[First, Last, Min, Max, Sum, Avg, Median],
                    Some((Fill::Previous, _)) => &[First, Last, Min, Max, Median],
                    Some((Fill::Linear, _)) => &[First],
                    // Others put values after a gap at the start of a period.
                    _ if s.points().all(|p| p.values().all(|v| !v.is_nan())) => &[First],
                    _ => &[],
                };
                for &how in same {
                    assert_eq!(down(how), whole(fill), "round {round}, {fill:?}, {how:?}");
                }
            }
        }
    }

    #[test]
    fn finds_the_period() {
        let state = &mut 4;
        let texts = [
            "1ns", "250ms", "1s", "15s", "1m", "5m", "90s", "1h", "4h", "12h", "1d", "2d", "1w",
            "2w", "1mo", "2mo", "1q", "2q", "1y", "5y",
        ];
        for text in texts {
            let period = Period::parse(text).unwrap();
            for zone in zones() {
                let offsets: &[&str] = match period {
                    Period::Clock(_) => &["PT0S", "PT37S"],
                    Period::Days(_) => &["PT0S", "PT16H"],
                    // From the 15th, and from the last day of the month before.
                    Period::Months(_) => &["PT0S", "P14D", "-P1D", "-P1DT8H"],
                };
                for offset in offsets {
                    let offset = Duration::parse(offset).unwrap();
                    let mut b = Buckets::new(period, zone.into()).offset(&offset).unwrap();
                    let first = 1_700_000_000 + random(state, 400) as i64 * 86_400;
                    let count = match period {
                        Period::Months(12..) => 12,
                        Period::Months(_) => 100,
                        _ => 800,
                    };
                    let all = steps(&mut b, first * NANOS_PER_SECOND, count);
                    let s = some(state, &all, u64::MAX, zone);
                    let found = s.period(GO).unwrap().expect(text);
                    assert_eq!(found, period, "{text} {zone:?} {offset:?}");
                    let steps = s.steps(found, zone.into(), GO).unwrap().unwrap();
                    let same = s.as_freq(steps, (None, None), None, zone, GO).unwrap();
                    assert_eq!(same, s);
                    assert!(Arc::ptr_eq(&same.chunks[0], &s.chunks[0]));
                    // Also if every fifth point or so is missing.
                    let s = some(state, &all[..count / 2], 6, zone);
                    if count > 12 {
                        assert_eq!(s.period(GO).unwrap(), Some(period), "{text} {zone:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn no_period() {
        let period = |times: &[i64]| {
            let mut b = SeriesBuilder::new(["a"]).unwrap();
            times.iter().for_each(|&t| b.push(t, &[1.0]).unwrap());
            b.finish()
                .unwrap()
                .period(GO)
                .unwrap()
                .map(|p| p.to_string())
        };
        assert_eq!(period(&[]), None);
        assert_eq!(period(&[5]), None);
        assert_eq!(period(&[0, 24 * HOUR]), None);
        assert_eq!(period(&[0, 24 * HOUR, 48 * HOUR]).as_deref(), Some("1d"));
        // Mondays, Wednesdays and Fridays, times without a pattern, and all of time.
        let days = [4, 6, 8, 11, 13, 15, 18].map(|d| d * 24 * HOUR);
        assert_eq!(period(&days), None);
        assert_eq!(period(&[3, 17, 18, 40, 41, 77, 1000]), None);
        assert_eq!(period(&[i64::MIN, 0, i64::MAX]), None);
        // Working days.
        let days: Vec<i64> = (0..60)
            .filter(|d| d % 7 < 5)
            .map(|d| (d + 4) * 24 * HOUR)
            .collect();
        assert_eq!(period(&days).as_deref(), Some("1d"));
    }

    #[test]
    fn refuses_what_does_not_fit() {
        let mut b = SeriesBuilder::new(["a"]).unwrap();
        for time in [0, HOUR / 2, 9 * 365 * 24 * HOUR] {
            b.push(time, &[1.0]).unwrap();
        }
        let s = b.finish().unwrap();
        let freq = |period: &str, check: Check<'_>| {
            let e = s.as_freq(buckets(period, None), (None, None), None, None, check);
            e.unwrap_err().to_string()
        };
        assert!(
            freq("1ns", GO).contains("about 283824000000000001 points"),
            "{}",
            freq("1ns", GO)
        );
        assert!(
            freq("1h", GO).contains("the point at 1970-01-01T00:30Z is not"),
            "{}",
            freq("1h", GO)
        );
        let stop = || Err(Error::Cancelled("stop".into()));
        assert!(freq("30m", &stop).contains("stop"));
        assert!(
            s.steps(Period::parse("1h").unwrap(), Zone::Fixed(0), GO)
                .unwrap()
                .is_none()
        );
    }
}

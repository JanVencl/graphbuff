//! Periods such as `'5m'` or `'1mo'`, and the buckets that they cut time into.
//!
//! * [`parse_step`] reads a period as a [`Duration`].
//! * [`Period`] is one that makes sensible buckets, and [`Buckets`] finds the bucket of a time.
//! * [`Before`] finds the time one step before another.
//!
//! # Buckets
//!
//! They follow the clocks of a time zone, and leave out or share no instant:
//!
//! * Months count from January 1970, and days from Monday, 5 January 1970, so that seven of
//!   them are a week. A bucket starts at the first instant that has its first date.
//! * Shorter periods count from midnight, and start again at the next one.
//! * When the clocks go back by less than such a period, the bucket that they are still in
//!   goes on. Otherwise a new one starts, so that no hour is mixed with the one that repeats it.
//! * When they go forward over the start of a bucket, it starts there; one skipped as a whole
//!   does not exist.

use std::fmt;
use std::ops::Range;

use crate::temporal::{
    Duration, NANOS_PER_DAY, NANOS_PER_SECOND, Temporal, add_months, civil_from_days,
    days_from_civil,
};
use crate::tz::{Stretch, Tz};
use crate::{Error, Result};

const SECOND: i128 = NANOS_PER_SECOND as i128;
const DAY: i128 = NANOS_PER_DAY as i128;

/// The day from which days are counted: 1970-01-05, a Monday.
const FIRST_MONDAY: i64 = 4;

/// The longest period, in months and in days: 10,000 years.
const MAX_MONTHS: i64 = 12 * 10_000;
const MAX_DAYS: i64 = 366 * 10_000;

fn error<T>(message: impl Into<String>) -> Result<T> {
    Err(Error::Runtime(message.into()))
}

/// What a unit in a period stands for.
#[derive(Clone, Copy)]
enum Unit {
    Nanos(i64),
    Days(i64),
    Months(i64),
}

const UNITS: &[(&str, Unit)] = &[
    ("ns", Unit::Nanos(1)),
    ("us", Unit::Nanos(1_000)),
    ("ms", Unit::Nanos(1_000_000)),
    ("s", Unit::Nanos(NANOS_PER_SECOND)),
    ("m", Unit::Nanos(60 * NANOS_PER_SECOND)),
    ("h", Unit::Nanos(3600 * NANOS_PER_SECOND)),
    ("d", Unit::Days(1)),
    ("w", Unit::Days(7)),
    ("mo", Unit::Months(1)),
    ("q", Unit::Months(3)),
    ("y", Unit::Months(12)),
];

/// Reads a whole number above zero and a unit, such as `'30s'`, as a duration.
pub fn parse_step(text: &str) -> Result<Duration> {
    let digits = text.bytes().take_while(u8::is_ascii_digit).count();
    let (count, unit) = text.split_at(digits);
    if count.is_empty() || unit.is_empty() {
        return error(format!(
            "a period must be a whole number above zero and a unit, such as '5m' or '1mo', not '{text}'"
        ));
    }
    let Some((_, unit)) = UNITS.iter().find(|(name, _)| *name == unit) else {
        return error(format!(
            "the period '{text}' has an unknown unit: use ns, us, ms, s, m (minutes), h, d, w, mo \
             (months), q (quarters) or y"
        ));
    };
    let count = count.parse::<i64>().unwrap_or(i64::MAX);
    if count == 0 {
        return error(format!("the period '{text}' must be longer than zero"));
    }
    let too_long = || Error::Runtime(format!("the period '{text}' is too long"));
    let times = |unit: i64| count.checked_mul(unit).ok_or_else(too_long);
    match *unit {
        Unit::Nanos(n) => {
            let nanos = i128::from(count) * i128::from(n);
            Duration::from_nanos(0, 0, nanos).map_err(|_| too_long())
        }
        Unit::Days(n) => Duration::from_nanos(0, times(n)?, 0),
        Unit::Months(n) => Duration::from_nanos(times(n)?, 0, 0),
    }
}

fn clock_nanos(d: &Duration) -> i128 {
    i128::from(d.seconds) * SECOND + i128::from(d.nanos)
}

/// A period that cuts time into buckets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Period {
    /// Nanoseconds on the clock, less than a day of them.
    Clock(i64),
    Days(i64),
    Months(i64),
}

impl Period {
    /// Reads a period such as `'5m'`.
    pub fn parse(text: &str) -> Result<Period> {
        Period::of(&parse_step(text)?)
    }

    /// The period of a duration of only months, only days or only a time of up to 24 hours.
    pub fn of(d: &Duration) -> Result<Period> {
        let clock = clock_nanos(d);
        if d.months < 0 || d.days < 0 || clock < 0 {
            return error("a period must not have a negative part");
        }
        match (d.months, d.days, clock) {
            (0, 0, 0) => error("a period must be longer than zero"),
            (0, 0, DAY) => Ok(Period::Days(1)),
            (0, 0, n) if n < DAY => Ok(Period::Clock(n as i64)),
            (0, 0, _) => error(
                "a period of hours, minutes or seconds must not be longer than 24 hours: use whole \
                 days, such as '2d'",
            ),
            (months, 0, 0) if months <= MAX_MONTHS => Ok(Period::Months(months)),
            (0, days, 0) if days <= MAX_DAYS => Ok(Period::Days(days)),
            (_, 0, 0) | (0, _, 0) => error("a period must not be longer than 10,000 years"),
            _ => error(
                "a period must be only months, only days or only a time, not a mix of them, as \
                 those have no fixed length",
            ),
        }
    }
}

impl fmt::Display for Period {
    /// As [`Period::parse`] reads it, in the largest unit that fits.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let units = UNITS.iter().rev().filter_map(|&(name, unit)| {
            let (count, one) = match (self, unit) {
                (&Period::Clock(n), Unit::Nanos(one)) => (n, one),
                (&Period::Days(n), Unit::Days(one)) => (n, one),
                (&Period::Months(n), Unit::Months(one)) => (n, one),
                _ => return None,
            };
            (count % one == 0).then_some((count / one, name))
        });
        let (count, name) = units
            .into_iter()
            .next()
            .expect("each kind has a unit of one");
        write!(f, "{count}{name}")
    }
}

/// How far the starts of buckets are moved from where they would be, on the clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Offset {
    months: i64,
    nanos: i128,
}

/// Finds the buckets of times. Fast when the times are close to each other.
#[derive(Clone, Debug)]
pub struct Buckets {
    period: Period,
    zone: Zone,
    offset: Offset,
    /// The stretch of the zone that was used last; an empty one at first.
    last: Stretch,
}

/// Whose clock the buckets follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Zone {
    /// This many seconds ahead of UTC.
    Fixed(i32),
    Named(Tz),
}

impl From<Option<Tz>> for Zone {
    /// UTC for `None`.
    fn from(zone: Option<Tz>) -> Zone {
        zone.map_or(Zone::Fixed(0), Zone::Named)
    }
}

impl Zone {
    /// The stretch of time around the second `utc` in which the offset stays the same.
    fn stretch(self, utc: i64) -> Stretch {
        match self {
            Zone::Fixed(offset) => Stretch {
                offset,
                from: i64::MIN,
                until: i64::MAX,
            },
            Zone::Named(zone) => zone.stretch(utc),
        }
    }
}

impl Buckets {
    pub fn new(period: Period, zone: Zone) -> Buckets {
        Buckets {
            period,
            zone,
            offset: Offset::default(),
            last: NOWHERE,
        }
    }

    /// Moves the start of every bucket by `d`, on the clock: a day may start at 17:00. For
    /// periods shorter than a day, that is where counting starts instead of midnight.
    pub fn offset(mut self, d: &Duration) -> Result<Buckets> {
        let nanos = i128::from(d.days) * DAY + clock_nanos(d);
        let (months, days) = match self.period {
            Period::Clock(_) => (0, 1),
            Period::Days(n) => (0, n),
            Period::Months(n) => (n, 28 * n),
        };
        if d.months != 0 && months == 0 {
            return error("an offset with months needs a period of months");
        }
        if d.months.unsigned_abs() >= months.max(1) as u64 || nanos.abs() >= i128::from(days) * DAY
        {
            return error(match self.period {
                Period::Clock(_) => "the offset must be shorter than a day",
                _ => "the offset must be shorter than the period",
            });
        }
        self.offset = Offset {
            months: d.months,
            nanos,
        };
        Ok(self)
    }

    /// The buckets of `period` as [`Self::new`] makes them, and then those with an offset that
    /// may start at `time`: as far after the start of its bucket, and for months also as far
    /// before the next month, so that ends of months stay such.
    pub fn starting_at(period: Period, zone: Zone, time: i64) -> impl Iterator<Item = Buckets> {
        let plain = Buckets::new(period, zone);
        let time = i128::from(time);
        let clock = time + plain.ahead(&plain.clone().stretch(time));
        let (day, nanos) = (clock.div_euclid(DAY) as i64, clock.rem_euclid(DAY));
        let offsets = match period {
            Period::Clock(n) => [Some((0, 0, nanos % i128::from(n))), None],
            Period::Days(n) => [Some((0, (day - FIRST_MONDAY).rem_euclid(n), nanos)), None],
            Period::Months(n) => {
                let (year, month, _) = civil_from_days(day);
                let month = (year - 1970) * 12 + i64::from(month) - 1;
                let first = |month: i64| {
                    days_from_civil(
                        1970 + month.div_euclid(12),
                        month.rem_euclid(12) as u32 + 1,
                        1,
                    )
                };
                [month, month + 1].map(|m| Some((m.rem_euclid(n), day - first(m), nanos)))
            }
        };
        let moved = offsets
            .into_iter()
            .flatten()
            .filter_map(move |(months, days, nanos)| {
                let offset = Duration::from_nanos(months, days, nanos).ok()?;
                Buckets::new(period, zone).offset(&offset).ok()
            });
        std::iter::once(plain).chain(moved)
    }

    /// The least number of nanoseconds in most buckets. Only when clocks change, or where
    /// counting starts again at midnight, there are shorter ones.
    pub fn length(&self) -> i128 {
        match self.period {
            Period::Clock(nanos) => nanos.into(),
            Period::Days(days) => i128::from(days) * DAY,
            Period::Months(months) => i128::from(months) * 28 * DAY,
        }
    }

    /// The bucket that the instant `time` is in: its start, and the start of the next one.
    /// Instants are nanoseconds since the epoch.
    pub fn around(&mut self, time: i128) -> Range<i128> {
        match self.period {
            Period::Clock(nanos) => self.clock_bucket(time, nanos.into()),
            Period::Days(days) => {
                let day = self.day(time) - FIRST_MONDAY;
                let first = |i: i64| i * days + FIRST_MONDAY;
                self.calendar_bucket(time, day.div_euclid(days), first)
            }
            Period::Months(months) => {
                let (year, month, _) = civil_from_days(self.day(time));
                let shift = self.offset.months;
                let month = (year - 1970) * 12 + i64::from(month) - 1 - shift;
                let first = |i: i64| {
                    let month = i * months + shift;
                    let year = 1970 + month.div_euclid(12);
                    days_from_civil(year, month.rem_euclid(12) as u32 + 1, 1)
                };
                self.calendar_bucket(time, month.div_euclid(months), first)
            }
        }
    }

    /// The date at `time`, on a clock that shows midnight where the offset puts it.
    fn day(&mut self, time: i128) -> i64 {
        let stretch = self.stretch(time);
        (time + self.ahead(&stretch)).div_euclid(DAY) as i64
    }

    /// The bucket of `time`, or one before it if the clocks went back to an earlier date.
    /// `first` gives the first day of each bucket, and `index` is that of the date.
    fn calendar_bucket(
        &mut self,
        time: i128,
        mut index: i64,
        first: impl Fn(i64) -> i64,
    ) -> Range<i128> {
        let mut start = self.first_instant(first(index));
        loop {
            index += 1;
            let end = self.first_instant(first(index));
            if time < end {
                return start..end;
            }
            start = end;
        }
    }

    /// The first instant at which the clock has reached the start of `day`.
    fn first_instant(&mut self, day: i64) -> i128 {
        // No zone is as far from UTC, so that the clock is before the day here.
        const FAR: i128 = 16 * 3600 * SECOND;
        let local = i128::from(day) * DAY;
        let mut stretch = self.stretch(local + self.offset.nanos - FAR);
        loop {
            let at = (local - self.ahead(&stretch)).max(from(&stretch));
            if at < until(&stretch) {
                return at;
            }
            stretch = self.stretch(until(&stretch));
        }
    }

    fn clock_bucket(&mut self, time: i128, period: i128) -> Range<i128> {
        let here = self.stretch(time);
        // The day, and the bucket in it.
        let place = |clock: i128| {
            let day = clock.div_euclid(DAY);
            (day, (clock - day * DAY) / period)
        };
        let (day, index) = place(time + self.ahead(&here));
        let start = day * DAY + index * period;
        let end = (start + period).min((day + 1) * DAY);
        // Whether the bucket goes on where the offset changes from that of `a` to that of `b`.
        let goes_on = |this: &Self, a: &Stretch, b: &Stretch| {
            let change = from(b);
            let back = i128::from(a.offset - b.offset) * SECOND;
            back < period && place(change - 1 + this.ahead(a)) == place(change + this.ahead(b))
        };

        let mut stretch = here;
        let start = loop {
            let start = start - self.ahead(&stretch);
            if start > from(&stretch) {
                break start;
            }
            let before = self.stretch(from(&stretch) - 1);
            if !goes_on(self, &before, &stretch) {
                break from(&stretch);
            }
            stretch = before;
        };
        let mut stretch = here;
        let end = loop {
            let end = end - self.ahead(&stretch);
            if end < until(&stretch) {
                break end;
            }
            let after = self.stretch(until(&stretch));
            if !goes_on(self, &stretch, &after) {
                break until(&stretch);
            }
            stretch = after;
        };
        self.last = here;
        start..end
    }

    /// How many nanoseconds the clock that the buckets follow is ahead of UTC.
    fn ahead(&self, stretch: &Stretch) -> i128 {
        i128::from(stretch.offset) * SECOND - self.offset.nanos
    }

    fn stretch(&mut self, time: i128) -> Stretch {
        around(&mut self.last, self.zone, time)
    }
}

/// Finds the times that are a step earlier than others. Fast when the times are close to each
/// other.
///
/// * [`Before::new`] does as [`Temporal::plus`]: a month before 30 April is 30 March.
/// * [`Before::window`] keeps last days of months: a month before 30 April is 31 March.
#[derive(Clone, Debug)]
pub struct Before {
    /// The step back.
    back: Duration,
    /// Whether it goes from the last day of a month to a last day.
    last_days: bool,
    zone: Zone,
    /// The stretches of the zone that were used last, for times and for those earlier ones.
    here: Stretch,
    there: Stretch,
    /// A day, and the one that many months and days before.
    day: Option<(i64, i64)>,
}

impl Before {
    /// `step` has no negative part. Months and days follow the calendar of `zone`, or UTC.
    pub fn new(step: Duration, zone: Option<Tz>) -> Before {
        let back = Duration::from_nanos(-step.months, -step.days, -clock_nanos(&step));
        Before {
            // Only a step as long as all time fails to turn around.
            back: back.unwrap_or(Duration {
                months: i64::MIN,
                ..step
            }),
            last_days: false,
            zone: zone.into(),
            here: NOWHERE,
            there: NOWHERE,
            day: None,
        }
    }

    /// As [`Self::new`], for the start of a window that ends at a time. If `step` has only
    /// months, it goes from the last day of a month to a last day, so that a window of a month
    /// has one end of a month, and at the end of a month all of its days.
    pub fn window(step: Duration, zone: Option<Tz>) -> Before {
        Before {
            last_days: step.months > 0 && step.days == 0 && clock_nanos(&step) == 0,
            ..Before::new(step, zone)
        }
    }

    /// The instant one step before `time`. One before all others if no date is so early.
    pub fn of(&mut self, time: i64) -> i128 {
        let time = i128::from(time);
        if self.back.months == 0 && self.back.days == 0 {
            return time + clock_nanos(&self.back);
        }
        self.by_day(time).unwrap_or(i128::MIN / 2)
    }

    fn by_day(&mut self, time: i128) -> Result<i128> {
        let offset = around(&mut self.here, self.zone, time).offset;
        let clock = time + i128::from(offset) * SECOND;
        let day = clock.div_euclid(DAY) as i64;
        let earlier = match self.day {
            Some((of, earlier)) if of == day => earlier,
            // The next day is the first of a month: a day before that many months before it.
            _ if self.last_days && civil_from_days(day + 1).2 == 1 => {
                add_months(day + 1, self.back.months)? - 1
            }
            _ => add_months(day, self.back.months)?.saturating_add(self.back.days),
        };
        self.day = Some((day, earlier));
        // The same time of that day, if it has the same offset. Otherwise the clocks may have
        // skipped it, or shown it twice.
        let there = time - i128::from(day - earlier) * DAY;
        if around(&mut self.there, self.zone, there).offset == offset {
            return Ok(there + clock_nanos(&self.back));
        }
        let time = match self.zone {
            Zone::Named(zone) => Temporal::at_instant_in(time, zone)?,
            Zone::Fixed(_) => Temporal::from_epoch_nanos(time)?,
        };
        let back = Duration {
            months: 0,
            days: earlier.saturating_sub(day),
            ..self.back
        };
        match time.plus(&back)?.canonical() {
            Temporal::DateTime { days, nanos, .. } => {
                Ok(i128::from(days) * DAY + i128::from(nanos))
            }
            _ => unreachable!("a zoned date-time"),
        }
    }
}

/// A stretch of no time.
const NOWHERE: Stretch = Stretch {
    offset: 0,
    from: 0,
    until: 0,
};

/// The stretch of `zone` around `time`. `last` is the one used before.
fn around(last: &mut Stretch, zone: Zone, time: i128) -> Stretch {
    if !(from(last)..until(last)).contains(&time) {
        let second = time.div_euclid(SECOND);
        *last = zone.stretch(second.clamp(i64::MIN.into(), i64::MAX.into()) as i64);
    }
    *last
}

/// The first instant of `stretch`. If it has no start, one before all others.
fn from(stretch: &Stretch) -> i128 {
    match stretch.from {
        i64::MIN => i128::MIN / 2,
        s => i128::from(s) * SECOND,
    }
}

/// The first instant after `stretch`. If it has no end, one after all others.
fn until(stretch: &Stretch) -> i128 {
    match stretch.until {
        i64::MAX => i128::MAX / 2,
        s => i128::from(s) * SECOND,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINUTE: i128 = 60 * SECOND;

    fn zone(name: &str) -> Zone {
        Zone::Named(Tz::find(name).unwrap())
    }

    fn instant(utc: &str) -> i128 {
        let kind = crate::TemporalKind::DateTime;
        match Temporal::parse(kind, utc).unwrap().canonical() {
            Temporal::DateTime { days, nanos, .. } => i128::from(days) * DAY + i128::from(nanos),
            _ => unreachable!(),
        }
    }

    fn duration(text: &str) -> Duration {
        Duration::parse(text).unwrap()
    }

    /// The bucket starts from that of `from` on, as the clock shows them.
    #[track_caller]
    fn starts(period: &str, name: &str, from: &str, expected: &[&str]) {
        let tz = Tz::find(name).unwrap();
        let mut buckets = Buckets::new(Period::parse(period).unwrap(), Zone::Named(tz));
        let mut at = instant(from);
        let got: Vec<String> = expected
            .iter()
            .map(|_| {
                let bucket = buckets.around(at);
                at = bucket.end;
                let shown = Temporal::at_instant_in(bucket.start, tz)
                    .unwrap()
                    .to_string();
                shown.split('[').next().unwrap().to_string()
            })
            .collect();
        assert_eq!(got, expected, "{period} in {name}");
    }

    #[test]
    fn periods_are_read() {
        for (text, period) in [
            ("250ms", Period::Clock(250_000_000)),
            ("30s", Period::Clock(30_000_000_000)),
            ("5m", Period::Clock(300_000_000_000)),
            ("23h", Period::Clock(23 * 3_600_000_000_000)),
            ("24h", Period::Days(1)),
            ("1d", Period::Days(1)),
            ("2w", Period::Days(14)),
            ("5mo", Period::Months(5)),
            ("1q", Period::Months(3)),
            ("2y", Period::Months(24)),
        ] {
            assert_eq!(Period::parse(text).unwrap(), period, "{text}");
        }
        for (text, message) in [
            ("5", "must be a whole number above zero and a unit"),
            ("d", "must be a whole number above zero and a unit"),
            ("", "must be a whole number above zero and a unit"),
            ("-5m", "must be a whole number above zero and a unit"),
            ("5M", "unknown unit"),
            ("1.5h", "unknown unit"),
            ("5 m", "unknown unit"),
            ("0m", "longer than zero"),
            ("25h", "not be longer than 24 hours"),
            ("99999999999999999999h", "too long"),
            ("99999999999999999999y", "too long"),
            ("10001y", "10,000 years"),
        ] {
            let e = Period::parse(text).expect_err(text).to_string();
            assert!(e.contains(message), "{text}: {e}");
        }
        assert_eq!(Period::of(&duration("P1Y")).unwrap(), Period::Months(12));
        assert_eq!(Period::of(&duration("P1W")).unwrap(), Period::Days(7));
        for (text, message) in [
            ("PT0S", "longer than zero"),
            ("-P1D", "negative"),
            ("P1M-1D", "negative"),
            ("P1M1D", "a mix"),
            ("P1DT1H", "a mix"),
        ] {
            let e = Period::of(&duration(text)).expect_err(text).to_string();
            assert!(e.contains(message), "{text}: {e}");
        }
    }

    #[test]
    fn units_count_from_fixed_places() {
        starts(
            "7h",
            "UTC",
            "2024-02-29T20:00Z",
            &[
                "2024-02-29T14:00Z",
                "2024-02-29T21:00Z",
                "2024-03-01T00:00Z",
                "2024-03-01T07:00Z",
            ],
        );
        // Weeks start on Monday, also over the end of a year; seven days are a week.
        for week in ["1w", "7d"] {
            starts(
                week,
                "UTC",
                "2021-01-01T00:00Z",
                &["2020-12-28T00:00Z", "2021-01-04T00:00Z"],
            );
        }
        starts(
            "2w",
            "UTC",
            "1970-01-01T00:00Z",
            &["1969-12-22T00:00Z", "1970-01-05T00:00Z"],
        );
        starts(
            "3d",
            "UTC",
            "1970-01-04T23:00Z",
            &["1970-01-02T00:00Z", "1970-01-05T00:00Z"],
        );
        starts(
            "1mo",
            "UTC",
            "2024-02-29T12:00Z",
            &["2024-02-01T00:00Z", "2024-03-01T00:00Z"],
        );
        starts(
            "1q",
            "UTC",
            "1969-12-31T12:00Z",
            &["1969-10-01T00:00Z", "1970-01-01T00:00Z"],
        );
        starts(
            "5mo",
            "UTC",
            "1970-05-31T12:00Z",
            &["1970-01-01T00:00Z", "1970-06-01T00:00Z"],
        );
        starts(
            "2y",
            "UTC",
            "2025-06-01T00:00Z",
            &["2024-01-01T00:00Z", "2026-01-01T00:00Z"],
        );
    }

    #[test]
    fn clocks_that_change() {
        // Forward from 02:00 to 03:00, and back from 03:00 to 02:00.
        let (spring, autumn) = ("2024-03-31T00:00Z", "2024-10-27T00:00Z");
        starts(
            "1h",
            "Europe/Prague",
            spring,
            &["2024-03-31T01:00+01:00", "2024-03-31T03:00+02:00"],
        );
        starts(
            "1h",
            "Europe/Prague",
            autumn,
            &[
                "2024-10-27T02:00+02:00",
                "2024-10-27T02:00+01:00",
                "2024-10-27T03:00+01:00",
            ],
        );
        starts(
            "30m",
            "Europe/Prague",
            autumn,
            &[
                "2024-10-27T02:00+02:00",
                "2024-10-27T02:30+02:00",
                "2024-10-27T02:00+01:00",
            ],
        );
        starts(
            "4h",
            "Europe/Prague",
            spring,
            &["2024-03-31T00:00+01:00", "2024-03-31T04:00+02:00"],
        );
        for period in ["2h", "4h"] {
            let start = if period == "2h" {
                "2024-10-27T02:00+02:00"
            } else {
                "2024-10-27T00:00+02:00"
            };
            starts(
                period,
                "Europe/Prague",
                autumn,
                &[start, "2024-10-27T04:00+01:00"],
            );
        }
        starts(
            "1d",
            "Europe/Prague",
            autumn,
            &["2024-10-27T00:00+02:00", "2024-10-28T00:00+01:00"],
        );
        // Midnight is skipped, or comes twice.
        starts(
            "1d",
            "America/Havana",
            "2024-03-10T12:00Z",
            &["2024-03-10T01:00-04:00", "2024-03-11T00:00-04:00"],
        );
        for period in ["1d", "4h"] {
            starts(
                period,
                "America/Havana",
                "2024-11-03T05:30Z",
                &["2024-11-03T00:00-04:00"],
            );
        }
        starts(
            "1h",
            "America/Havana",
            "2024-11-03T04:30Z",
            &[
                "2024-11-03T00:00-04:00",
                "2024-11-03T00:00-05:00",
                "2024-11-03T01:00-05:00",
            ],
        );
        starts(
            "1d",
            "America/Sao_Paulo",
            "2018-11-04T12:00Z",
            &["2018-11-04T01:00-02:00"],
        );
        starts(
            "1d",
            "America/Sao_Paulo",
            "2018-02-18T02:30Z",
            &["2018-02-17T00:00-02:00", "2018-02-18T00:00-03:00"],
        );
        // By half an hour.
        starts(
            "1h",
            "Australia/Lord_Howe",
            "2024-10-05T15:00Z",
            &[
                "2024-10-06T01:00+10:30",
                "2024-10-06T02:30+11:00",
                "2024-10-06T03:00+11:00",
            ],
        );
        starts(
            "1h",
            "Australia/Lord_Howe",
            "2024-04-06T14:00Z",
            &["2024-04-07T01:00+11:00", "2024-04-07T02:00+10:30"],
        );
        starts(
            "1h",
            "Asia/Kolkata",
            "2024-01-01T00:00Z",
            &["2024-01-01T05:00+05:30"],
        );
        // A day that never was.
        starts(
            "1d",
            "Pacific/Apia",
            "2011-12-30T09:00Z",
            &["2011-12-29T00:00-10:00", "2011-12-31T00:00+14:00"],
        );
    }

    /// Goes over instants a quarter of an hour apart, and starts a bucket when the clock says so.
    /// What the clock says is that of each instant, with nothing remembered but the last one.
    #[test]
    fn buckets_are_those_of_a_plain_walk() {
        let step = 15 * MINUTE;
        let walk = |period: &str, name: &str, offset: &str, first: &str, days: i128| {
            let tz = Tz::find(name).unwrap();
            let kind = Period::parse(period).unwrap();
            let d = duration(offset);
            let shift = i128::from(d.days) * DAY + clock_nanos(&d);
            let mut buckets = Buckets::new(kind, Zone::Named(tz)).offset(&d).unwrap();
            let first = instant(first);
            let mut ids: Vec<(i128, usize)> = Vec::new();
            let mut last: Option<(i128, i128, i128)> = None;
            let mut id = 0;
            for i in 0..days * DAY / step {
                let at = first + i * step;
                let ahead = i128::from(tz.offset_at((at / SECOND) as i64)) * SECOND;
                let clock = at + ahead - shift;
                let day = clock.div_euclid(DAY) as i64;
                let place = match kind {
                    Period::Clock(n) => {
                        clock.div_euclid(DAY) * 100_000 + clock.rem_euclid(DAY) / i128::from(n)
                    }
                    Period::Days(n) => i128::from((day - 4).div_euclid(n)),
                    Period::Months(n) => {
                        let (y, m, _) = civil_from_days(day);
                        i128::from(((y - 1970) * 12 + i64::from(m) - 1 - d.months).div_euclid(n))
                    }
                };
                let place = match (kind, last) {
                    // A date that was reached is not left again.
                    (Period::Days(_) | Period::Months(_), Some((_, before, _))) => {
                        place.max(before)
                    }
                    _ => place,
                };
                let repeats = |ahead_before: i128| match kind {
                    Period::Clock(n) => ahead_before - ahead >= i128::from(n),
                    _ => false,
                };
                if last.is_none_or(|(ahead, before, _)| place != before || repeats(ahead)) {
                    id += 1;
                }
                last = Some((ahead, place, at));
                ids.push((at, id));
            }
            // The first and last ones may go on outside.
            let end = id;
            for bucket in ids.chunk_by(|a, b| a.1 == b.1) {
                let (start, next) = (bucket[0].0, bucket[bucket.len() - 1].0 + step);
                if bucket[0].1 == 1 || bucket[0].1 == end {
                    continue;
                }
                for &(at, _) in bucket {
                    let got = buckets.around(at);
                    assert_eq!(got, start..next, "{period} {offset} in {name} at {at}");
                }
            }
        };
        for (name, first) in [
            ("Europe/Prague", "2024-03-29T00:00Z"),
            ("Europe/Prague", "2024-10-25T00:00Z"),
            ("America/New_York", "2024-11-01T00:00Z"),
            ("America/Havana", "2024-03-08T00:00Z"),
            ("America/Havana", "2024-11-01T00:00Z"),
            ("America/Sao_Paulo", "2018-11-02T00:00Z"),
            ("America/Sao_Paulo", "2018-02-15T00:00Z"),
            ("Australia/Lord_Howe", "2024-04-04T00:00Z"),
            ("Australia/Lord_Howe", "2024-10-03T00:00Z"),
            ("Asia/Kolkata", "2023-12-30T00:00Z"),
            ("Pacific/Apia", "2011-12-28T00:00Z"),
            ("Antarctica/Troll", "2024-03-29T00:00Z"),
            ("Antarctica/Troll", "2024-10-25T00:00Z"),
            ("UTC", "1969-12-28T00:00Z"),
        ] {
            for period in [
                "15m", "30m", "45m", "1h", "90m", "2h", "3h", "4h", "5h", "7h", "12h", "1d", "2d",
            ] {
                for offset in ["PT0S", "PT17H", "-PT45M"] {
                    walk(period, name, offset, first, 6);
                }
            }
        }
        for name in ["Europe/Prague", "America/Havana", "UTC"] {
            for (period, offset) in [
                ("1w", "P0D"),
                ("1w", "-P1D"),
                ("3d", "PT17H"),
                ("1mo", "P0D"),
                ("1mo", "P14D"),
                ("5mo", "P0D"),
                ("1q", "P1M"),
                ("1y", "P3M"),
                ("1y", "-P1MT7H"),
            ] {
                walk(period, name, offset, "1968-12-01T00:00Z", 1200);
            }
        }
    }

    /// Buckets follow on each other without holes, also where clocks were set by the second and
    /// at the ends of the times of series and of all dates.
    #[test]
    fn buckets_leave_nothing_out() {
        let ends = [i128::from(i64::MIN), i128::from(i64::MAX)];
        let old = [
            "1890-09-30T00:00Z",
            "1945-04-01T00:00Z",
            "-9999-01-01T00:00Z",
            "9999-12-31T00:00Z",
        ];
        let far = [-900_000_000i128, 900_000_000].map(|years| years * 365 * DAY);
        let times: Vec<i128> = ends
            .into_iter()
            .chain(old.map(instant))
            .chain(far)
            .collect();
        for name in [
            "Europe/Prague",
            "America/New_York",
            "Asia/Manila",
            "Africa/Monrovia",
            "UTC",
        ] {
            for period in ["7m", "1h", "7h", "1d", "1w", "1mo", "1y"] {
                let mut buckets = Buckets::new(Period::parse(period).unwrap(), zone(name));
                for &time in &times {
                    let mut at = time;
                    for _ in 0..400 {
                        let bucket = buckets.around(at);
                        assert!(bucket.contains(&at), "{period} in {name} at {at}");
                        for t in [bucket.start, bucket.end - 1] {
                            assert_eq!(buckets.clone().around(t), bucket, "{period} in {name}");
                        }
                        assert_eq!(buckets.around(bucket.end).start, bucket.end);
                        at = bucket.end;
                    }
                }
            }
        }
    }

    #[test]
    fn offsets_are_shorter_than_the_period() {
        let offset = |period: &str, offset: &str| {
            Buckets::new(Period::parse(period).unwrap(), Zone::Fixed(0)).offset(&duration(offset))
        };
        for (period, d) in [
            ("1h", "PT23H"),
            ("1d", "-PT23H"),
            ("1w", "P6D"),
            ("1y", "P11M27D"),
        ] {
            assert!(offset(period, d).is_ok(), "{period} {d}");
        }
        for (period, d) in [
            ("1h", "P1D"),
            ("1d", "PT24H"),
            ("1w", "-P7D"),
            ("1mo", "P1M"),
            ("1mo", "P28D"),
            ("1d", "P1M"),
        ] {
            assert!(offset(period, d).is_err(), "{period} {d}");
        }
    }

    #[test]
    fn fixed_offsets() {
        let mut days = Buckets::new(Period::Days(1), Zone::Fixed(3600));
        let start = instant("2024-01-01T23:00Z");
        assert_eq!(days.around(start), start..start + DAY);
        assert_eq!(days.around(start - 1).end, start);
    }

    /// Around every change of clocks and end of a month, the same as the calendar gives.
    #[test]
    fn times_before_are_those_of_the_calendar() {
        for name in [
            "Europe/Prague",
            "America/Havana",
            "Australia/Lord_Howe",
            "Pacific/Apia",
        ] {
            let tz = Tz::find(name).unwrap();
            for step in ["P1D", "P20D", "P1M", "P3M1D", "P1DT5H", "P1Y", "P9000Y"] {
                let step = duration(step);
                let mut before = Before::new(step, Some(tz));
                let first = instant("2011-01-30T00:07Z");
                for i in 0..40_000 {
                    let time = first + i * 23 * MINUTE;
                    let by_calendar = Temporal::at_instant_in(time, tz).unwrap();
                    let by_calendar = by_calendar.plus(&step.negate().unwrap()).unwrap();
                    let Temporal::DateTime { days, nanos, .. } = by_calendar.canonical() else {
                        unreachable!()
                    };
                    let want = i128::from(days) * DAY + i128::from(nanos);
                    assert_eq!(before.of(time as i64), want, "{step} in {name} at {time}");
                }
            }
        }
        let mut never = Before::new(
            Duration {
                months: i64::MAX,
                ..Duration::default()
            },
            None,
        );
        assert!(never.of(0) < i128::from(i64::MIN));
    }

    /// Starts of windows are those of the calendar, except on last days of months.
    #[test]
    fn windows_keep_last_days() {
        let start = |step: &str, time: &str| {
            let start = Before::window(duration(step), None).of(instant(time) as i64);
            Temporal::from_epoch_nanos(start).unwrap().to_string()
        };
        for (step, time, want) in [
            ("P1M", "2024-04-30T16:00Z", "2024-03-31T16:00Z"),
            ("P1M", "2024-04-29T16:00Z", "2024-03-29T16:00Z"),
            ("P1M", "2023-02-28T00:00Z", "2023-01-31T00:00Z"),
            ("P1M", "2024-02-28T00:00Z", "2024-01-28T00:00Z"),
            ("P1M", "2024-03-30T00:00Z", "2024-02-29T00:00Z"),
            ("P3M", "2024-06-30T00:00Z", "2024-03-31T00:00Z"),
            ("P1Y", "2025-02-28T00:00Z", "2024-02-29T00:00Z"),
            ("P1M1D", "2024-04-30T00:00Z", "2024-03-29T00:00Z"),
            ("P1MT1H", "2024-04-30T00:00Z", "2024-03-29T23:00Z"),
            ("P30D", "2024-04-30T00:00Z", "2024-03-31T00:00Z"),
        ] {
            assert_eq!(start(step, time), want, "{step} before {time}");
        }
    }

    /// Over five years, windows of months go back in time no further than the calendar does,
    /// where days that a month does not have become its last, or an hour with changed clocks.
    #[test]
    fn windows_go_back_no_further_than_the_calendar() {
        let first = instant("2019-12-01T00:00Z");
        let zones = ["Europe/Prague", "Australia/Lord_Howe"].map(Tz::find);
        for zone in [None].into_iter().chain(zones) {
            for step in ["P1M", "P3M", "P1Y", "P13M"] {
                let mut window = Before::window(duration(step), zone);
                let mut calendar = Before::new(duration(step), zone);
                let (mut last, mut calendar_last) = (0, 0);
                let clocks = if zone.is_some() { 60 * MINUTE } else { 0 };
                for half in 0..5 * 366 * 48 {
                    // Every half an hour, and the last nanosecond before it.
                    let time = first + half * 30 * MINUTE;
                    for time in [time - 1, time] {
                        let start = window.of(time as i64);
                        let plain = calendar.of(time as i64);
                        assert!(start >= plain, "{step} in {zone:?} at {time}");
                        let back = clocks.max(calendar_last - plain);
                        assert!(start >= last - back, "{step} in {zone:?} at {time}");
                        last = last.max(start);
                        calendar_last = calendar_last.max(plain);
                    }
                }
            }
        }
    }
}

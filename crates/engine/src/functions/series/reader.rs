//! The options, times and values that all functions making a series read alike.

use std::sync::Arc;

use graphbuff_core::interrupt::Check;
use graphbuff_core::temporal::{NANOS_PER_DAY, Temporal};
use graphbuff_core::{Duplicates, Entity, Error, GraphStore, Result, SeriesBuilder, Tz, Value};

use super::super::options::Options;

/// The units of integer times, in nanoseconds.
pub(super) const UNITS: &[(&str, i64)] = &[
    ("s", 1_000_000_000),
    ("ms", 1_000_000),
    ("us", 1_000),
    ("ns", 1),
];

/// Reads the times and values of a new series, by the options that all functions making
/// one take.
pub(super) struct Reader {
    /// The function, for errors.
    function: &'static str,
    /// Nanoseconds per unit of integer times.
    pub unit: Option<i64>,
    pub zone: Option<Tz>,
    pub duplicates: Duplicates,
}

/// The choices of the option `duplicates`.
pub(super) const DUPLICATES: &[(&str, Duplicates)] = &[
    ("last", Duplicates::Last),
    ("first", Duplicates::First),
    ("error", Duplicates::Error),
];

/// The option `timezone`.
pub(super) fn zone_option(options: &Options<'_>) -> Result<Option<Tz>> {
    let expected = "a named time zone such as 'Europe/Prague'";
    options.parsed("timezone", expected, Tz::find)
}

impl Reader {
    pub fn new(function: &'static str, options: &Options<'_>) -> Result<Reader> {
        Ok(Reader {
            function,
            unit: options.choice("unit", UNITS)?,
            zone: zone_option(options)?,
            duplicates: options
                .choice("duplicates", DUPLICATES)?
                .unwrap_or_default(),
        })
    }

    /// Reads times to look up in a series of the time zone `zone`, with the option `unit`.
    pub fn for_times(
        function: &'static str,
        options: &Options<'_>,
        zone: Option<Tz>,
    ) -> Result<Reader> {
        let unit = options.choice("unit", UNITS)?;
        Ok(Reader {
            function,
            unit,
            zone,
            duplicates: Duplicates::default(),
        })
    }

    pub fn builder<'a>(&self, names: impl Iterator<Item = &'a str>) -> Result<SeriesBuilder> {
        let builder = SeriesBuilder::new(names.map(Arc::<str>::from)).map_err(|e| self.named(e))?;
        Ok(self.with_options(builder))
    }

    pub fn with_options(&self, builder: SeriesBuilder) -> SeriesBuilder {
        builder.zone(self.zone).duplicates(self.duplicates)
    }

    pub fn finish(&self, builder: SeriesBuilder, interrupt: Check<'_>) -> Result<Value> {
        Ok(Value::Series(Arc::new(
            builder.finish_with(interrupt).map_err(|e| self.named(e))?,
        )))
    }

    /// The time `v` in nanoseconds since the epoch. `place` names it in errors.
    pub fn time(&self, v: &Value, place: impl Fn() -> String) -> Result<i64> {
        self.in_range(self.instant(v, &place)?, place)
    }

    /// [`Self::time`], also outside the times that a series can have.
    pub fn instant(&self, v: &Value, place: impl Fn() -> String) -> Result<i128> {
        Ok(match v {
            Value::Int(n) => i128::from(*n) * self.unit_nanos("an integer", &place)?,
            Value::Temporal(t @ Temporal::DateTime { .. }) => utc_nanos(t),
            Value::Temporal(Temporal::LocalDateTime { days, nanos }) => {
                self.local(*days, *nanos)?
            }
            Value::Temporal(Temporal::Date(days)) => self.local(*days, 0)?,
            Value::String(_) => {
                return Err(Error::Type(format!(
                    "{}(): `{}` is a string; convert it with datetime()",
                    self.function,
                    place()
                )));
            }
            o => {
                let expected = "a date-time, a date or an integer";
                return Err(self.wrong_type(&format!("`{}`", place()), expected, o));
            }
        })
    }

    /// The nanoseconds per unit of the time at `place`, which is `what`.
    pub fn unit_nanos(&self, what: &str, place: impl Fn() -> String) -> Result<i128> {
        self.unit.map(i128::from).ok_or_else(|| {
            self.error(format!(
                "`{}` is {what}: option `unit` must tell its unit ('s', 'ms', 'us' or 'ns')",
                place()
            ))
        })
    }

    /// The time `nanos`, if a series can have it.
    pub fn in_range(&self, nanos: i128, place: impl Fn() -> String) -> Result<i64> {
        i64::try_from(nanos).map_err(|_| {
            self.error(format!(
                "`{}` is outside the times of a series (years 1677 to 2262)",
                place()
            ))
        })
    }

    /// The instant of a local time in the series' time zone, UTC without one. As in
    /// `datetime({…, timezone: …})`, a time that the clocks skip moves on by the gap, and
    /// of one that comes twice it is the earlier.
    pub fn local(&self, days: i64, nanos: i64) -> Result<i128> {
        Ok(match self.zone {
            Some(zone) => utc_nanos(&Temporal::in_zone(days, nanos, zone, None)?),
            None => epoch_nanos(days, nanos),
        })
    }

    /// The number `v`, NaN for null. `place` names it in errors.
    pub fn value(&self, v: &Value, place: impl Fn() -> String) -> Result<f64> {
        match v {
            Value::Null => Ok(f64::NAN),
            Value::Int(n) => Ok(*n as f64),
            Value::Float(f) => Ok(*f),
            o => Err(self.wrong_type(&format!("`{}`", place()), "a number or null", o)),
        }
    }

    /// Fails unless column `name` has a value per time.
    pub fn same_length(&self, name: &str, values: usize, times: usize) -> Result<()> {
        if values == times {
            return Ok(());
        }
        Err(self.error(format!(
            "column `{name}` has {values} value(s) for {times} time(s)"
        )))
    }

    pub fn error(&self, message: String) -> Error {
        Error::Runtime(format!("{}(): {message}", self.function))
    }

    pub fn wrong_type(&self, what: &str, expected: &str, got: &Value) -> Error {
        Error::Type(format!(
            "{}(): {what} must be {expected}, not {}",
            self.function,
            got.type_name()
        ))
    }

    /// `e`, an error of the builder, with the function's name.
    pub fn named(&self, e: Error) -> Error {
        match e {
            Error::Runtime(m) => self.error(m),
            e => e,
        }
    }
}

/// Reads the arguments `from`, `to` and `options` of `function`, which take part of a series:
/// the times from `from` (inclusive) up to `to` (exclusive); null leaves a side open. Any time
/// will do: one that no series can have is before or after all points.
///
/// `zone` gives the time zone of the series, for dates and local times.
pub(super) fn bounds(
    function: &'static str,
    [from, to, options]: [&Value; 3],
    zone: impl FnOnce() -> Result<Option<Tz>>,
) -> Result<(Option<i64>, Option<i64>)> {
    /// No time is in it.
    const NONE: (Option<i64>, Option<i64>) = (Some(i64::MAX), Some(i64::MIN));
    let options = Options::new(function, &["unit"], Some(options))?;
    let is_local = |v: &Value| {
        matches!(
            v,
            Value::Temporal(Temporal::Date(_) | Temporal::LocalDateTime { .. })
        )
    };
    let zone = match is_local(from) || is_local(to) {
        true => zone()?,
        false => None,
    };
    let reader = Reader::for_times(function, &options, zone)?;
    let bound = |v: &Value, name: &str| match v {
        Value::Null => Ok(None),
        v => reader.instant(v, || name.to_string()).map(Some),
    };
    let (from, to) = (bound(from, "from")?, bound(to, "to")?);
    let (least, most) = (i128::from(i64::MIN), i128::from(i64::MAX));
    if from.is_some_and(|t| t > most) || to.is_some_and(|t| t <= least) {
        return Ok(NONE);
    }
    let within = |t: Option<i128>| t.and_then(|t| i64::try_from(t).ok());
    Ok((within(from), within(to)))
}

/// The time zone of the series in property `key` of `entity`, for which no points are read.
pub(super) fn stored_zone(store: &dyn GraphStore, entity: Entity, key: &str) -> Result<Option<Tz>> {
    let none = store.series_range(entity, key, Some(i64::MAX), Some(i64::MIN))?;
    Ok(none.and_then(|s| s.zone()))
}

fn epoch_nanos(days: i64, nanos: i64) -> i128 {
    i128::from(days) * i128::from(NANOS_PER_DAY) + i128::from(nanos)
}

/// The instant of a zoned date-time.
pub(super) fn utc_nanos(t: &Temporal) -> i128 {
    match t.canonical() {
        Temporal::DateTime { days, nanos, .. } => epoch_nanos(days, nanos),
        _ => unreachable!("a zoned date-time"),
    }
}

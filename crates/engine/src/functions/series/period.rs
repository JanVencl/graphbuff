//! Periods as arguments, such as `'5m'`, and `ts.bucket`.

use graphbuff_core::period::{Buckets, Period, Zone, parse_step};
use graphbuff_core::temporal::{Duration, NANOS_PER_SECOND, Temporal};
use graphbuff_core::{Error, Result, Value};

use super::super::arity;
use super::super::options::Options;
use super::reader::{Reader, zone_option};
use super::reshape::{named, wrong_type};

/// What periods and steps may be.
const EXPECTED: &str = "a period such as '5m', or a duration";

/// The step `arg`, which is `what` in errors. `None` for null.
pub(super) fn step_arg(function: &str, what: &str, arg: &Value) -> Result<Option<Duration>> {
    match arg {
        Value::Null => Ok(None),
        Value::String(text) => parse_step(text).map(Some).map_err(|e| named(function, e)),
        Value::Temporal(Temporal::Duration(d)) => Ok(Some(*d)),
        o => Err(wrong_type(function, what, EXPECTED, o)),
    }
}

/// An error unless `step`, which is `what`, goes on.
pub(super) fn positive(function: &str, what: &str, step: &Duration) -> Result<()> {
    let rest = i128::from(step.seconds) * i128::from(NANOS_PER_SECOND) + i128::from(step.nanos);
    let parts = [step.months.into(), step.days.into(), rest];
    if parts.iter().any(|&p| p < 0) || parts == [0; 3] {
        return Err(Error::Runtime(format!(
            "{function}(): {what} must be longer than zero, without a negative part"
        )));
    }
    Ok(())
}

/// The period `arg` with which to make buckets. `None` for null.
pub(super) fn period_arg(function: &str, arg: &Value) -> Result<Option<Period>> {
    let step = step_arg(function, "the period", arg)?;
    let period = step.map(|d| Period::of(&d)).transpose();
    period.map_err(|e| named(function, e))
}

/// Option `key`, a step.
pub(super) fn step_option(
    function: &str,
    options: &Options<'_>,
    key: &str,
) -> Result<Option<Duration>> {
    let step = options.converted(key, EXPECTED, |v| match v {
        Value::String(text) => Some(parse_step(text)),
        Value::Temporal(Temporal::Duration(d)) => Some(Ok(*d)),
        _ => None,
    })?;
    step.transpose().map_err(|e| named(function, e))
}

/// The buckets of `period` in `zone`, moved by the option `offset`.
pub(super) fn buckets(
    function: &str,
    options: &Options<'_>,
    period: Period,
    zone: Zone,
) -> Result<Buckets> {
    let buckets = Buckets::new(period, zone);
    match step_option(function, options, "offset")? {
        None => Ok(buckets),
        Some(d) => buckets.offset(&d).map_err(|e| named(function, e)),
    }
}

/// `ts.bucket(time, period, options)`.
pub(super) fn bucket(args: &[Value]) -> Result<Value> {
    const NAME: &str = "ts.bucket";
    arity(NAME, args, 2, 3)?;
    let options = Options::new(NAME, &["timezone", "unit", "offset"], args.get(2))?;
    let zone = zone_option(&options)?;
    let reader = Reader::for_times(NAME, &options, zone)?;
    let time = match &args[0] {
        Value::Null => None,
        v => Some(reader.instant(v, || "time".to_string())?),
    };
    // As in datetime.truncate(), a date-time with a zone or an offset tells whose days count.
    let zone = match (&args[0], zone) {
        (
            Value::Temporal(Temporal::DateTime {
                zone: None, offset, ..
            }),
            None,
        ) => Zone::Fixed(*offset),
        (Value::Temporal(t), None) => t.zone().into(),
        (_, zone) => zone.into(),
    };
    let period = period_arg(NAME, &args[1])?;
    let Some(period) = period else {
        return Ok(Value::Null);
    };
    let mut buckets = buckets(NAME, &options, period, zone)?;
    let Some(time) = time else {
        return Ok(Value::Null);
    };
    let start = buckets.around(time).start;
    Ok(Value::Temporal(match zone {
        Zone::Named(zone) => Temporal::at_instant_in(start, zone)?,
        Zone::Fixed(offset) => {
            let local = start + i128::from(offset) * i128::from(NANOS_PER_SECOND);
            match Temporal::from_epoch_nanos(local)? {
                Temporal::DateTime {
                    days, nanos, zone, ..
                } => Temporal::DateTime {
                    days,
                    nanos,
                    offset,
                    zone,
                },
                t => t,
            }
        }
    }))
}

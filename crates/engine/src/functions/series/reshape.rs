//! Functions that make a series of another: with fewer points or columns, other names, or
//! moved values or times.
//!
//! * They keep the time zone and share the points that do not change.
//! * A null argument gives null, except for the ends of `ts.slice`.

use std::sync::Arc;

use graphbuff_core::interrupt::Check;
use graphbuff_core::period::Before;
use graphbuff_core::temporal::{Duration, NANOS_PER_DAY, NANOS_PER_SECOND, Temporal};
use graphbuff_core::{Duplicates, Error, Result, Series, Value};

use super::super::arity;
use super::super::options::Options;
use super::read::{column, series_arg};
use super::reader::{DUPLICATES, bounds, utc_nanos};

pub(super) fn made(s: Series) -> Value {
    Value::Series(Arc::new(s))
}

/// `e`, an error of the core, with the function's name.
pub(super) fn named(function: &str, e: Error) -> Error {
    match e {
        Error::Runtime(m) => Error::Runtime(format!("{function}(): {m}")),
        e => e,
    }
}

pub(super) fn wrong_type(function: &str, what: &str, expected: &str, got: &Value) -> Error {
    Error::Type(format!(
        "{function}(): {what} must be {expected}, not {}",
        got.type_name()
    ))
}

/// `ts.slice(series, from, to, options)`.
pub(super) fn slice(args: &[Value]) -> Result<Value> {
    const NAME: &str = "ts.slice";
    arity(NAME, args, 2, 4)?;
    let series = series_arg(NAME, &args[0])?;
    let arg = |i: usize| args.get(i).unwrap_or(&Value::Null);
    let zone = || Ok(series.and_then(|s| s.zone()));
    let (from, to) = bounds(NAME, [arg(1), arg(2), arg(3)], zone)?;
    let Some(s) = series else {
        return Ok(Value::Null);
    };
    let range = s.range(from, to);
    Ok(match range.len() == s.len() {
        true => args[0].clone(),
        false => made(s.slice(range)),
    })
}

/// The number of points of `s` before the instant `time`.
fn points_before(s: &Series, time: i128) -> usize {
    match i64::try_from(time) {
        Ok(t) => s.position(t).unwrap_or_else(|i| i),
        Err(_) if time < 0 => 0,
        Err(_) => s.len(),
    }
}

/// `ts.tail(series, points | duration)`.
pub(super) fn tail(args: &[Value]) -> Result<Value> {
    const NAME: &str = "ts.tail";
    arity(NAME, args, 2, 2)?;
    let series = series_arg(NAME, &args[0])?;
    let negative = || {
        Error::Runtime(format!(
            "{NAME}(): the number of points or the duration must not be negative"
        ))
    };
    // Whether the duration is negative depends on where it starts, if it has months.
    let start = |s: &Series| match &args[1] {
        Value::Int(n) => {
            let n = usize::try_from(*n).map_err(|_| negative())?;
            Ok(s.len().saturating_sub(n))
        }
        Value::Temporal(Temporal::Duration(d)) => {
            let Some(last) = s.last_time() else {
                return Ok(0);
            };
            let start = plus(s, last, &d.negate()?)?;
            if start > last.into() {
                return Err(negative());
            }
            // Back from the last day of a month as the windows of ts.rolling().
            let start = match (d.months, d.days, d.seconds, d.nanos) {
                (1.., 0, 0, 0) => Before::window(*d, s.zone()).of(last),
                _ => start,
            };
            // The point at the start is not within the duration any more.
            Ok(points_before(s, start + 1))
        }
        o => Err(wrong_type(
            NAME,
            "how much to keep",
            "an integer or a duration",
            o,
        )),
    };
    match (series, &args[1]) {
        (None, _) | (_, Value::Null) => Ok(Value::Null),
        (Some(s), _) => Ok(match start(s)? {
            0 => args[0].clone(),
            start => made(s.slice(start..s.len())),
        }),
    }
}

/// `time` in the zone of `s`, or UTC without one.
pub(super) fn zoned(s: &Series, time: i64) -> Result<Temporal> {
    match s.zone() {
        Some(zone) => Temporal::at_instant_in(time.into(), zone),
        None => Temporal::from_epoch_nanos(time.into()),
    }
}

/// The instant `d` after `time`, by the calendar of the zone of `s`, or UTC without one.
pub(super) fn plus(s: &Series, time: i64, d: &Duration) -> Result<i128> {
    Ok(utc_nanos(&zoned(s, time)?.plus(d)?))
}

/// The nanoseconds of `d`, if it is always as long in `s`: months need a calendar, and so do
/// days if there is a zone.
pub(super) fn fixed_nanos(s: &Series, d: &Duration) -> Option<i128> {
    (d.months == 0 && (d.days == 0 || s.zone().is_none())).then(|| {
        i128::from(d.days) * i128::from(NANOS_PER_DAY)
            + i128::from(d.seconds) * i128::from(NANOS_PER_SECOND)
            + i128::from(d.nanos)
    })
}

/// The names in `arg`: a string or a list of them. `None` for null.
fn names_arg<'v>(function: &str, arg: &'v Value) -> Result<Option<Vec<&'v str>>> {
    const EXPECTED: &str = "a string or a list of strings";
    match arg {
        Value::Null => Ok(None),
        Value::String(name) => Ok(Some(vec![name])),
        Value::List(names) => {
            let name = |v: &'v Value| match v {
                Value::String(name) => Ok(&**name),
                o => Err(Error::Type(format!(
                    "{function}(): the columns must be {EXPECTED}, not a list with {}",
                    o.type_name()
                ))),
            };
            names.iter().map(name).collect::<Result<_>>().map(Some)
        }
        o => Err(wrong_type(function, "the columns", EXPECTED, o)),
    }
}

/// `ts.select(series, columns)`.
pub(super) fn select(args: &[Value]) -> Result<Value> {
    const NAME: &str = "ts.select";
    arity(NAME, args, 2, 2)?;
    let (Some(s), Some(names)) = (series_arg(NAME, &args[0])?, names_arg(NAME, &args[1])?) else {
        return Ok(Value::Null);
    };
    let columns: Vec<usize> = names
        .iter()
        .map(|name| column(NAME, s, name))
        .collect::<Result<_>>()?;
    s.select(&columns).map(made).map_err(|e| named(NAME, e))
}

/// `ts.drop(series, columns)`.
pub(super) fn drop_columns(args: &[Value]) -> Result<Value> {
    const NAME: &str = "ts.drop";
    arity(NAME, args, 2, 2)?;
    let (Some(s), Some(names)) = (series_arg(NAME, &args[0])?, names_arg(NAME, &args[1])?) else {
        return Ok(Value::Null);
    };
    let mut keep = vec![true; s.names().len()];
    for name in names {
        keep[column(NAME, s, name)?] = false;
    }
    let columns: Vec<usize> = (0..keep.len()).filter(|&c| keep[c]).collect();
    s.select(&columns).map(made).map_err(|e| named(NAME, e))
}

/// `ts.rename(series, {old: new})`.
pub(super) fn rename(args: &[Value]) -> Result<Value> {
    const NAME: &str = "ts.rename";
    arity(NAME, args, 2, 2)?;
    let series = series_arg(NAME, &args[0])?;
    let new = match &args[1] {
        Value::Null => return Ok(Value::Null),
        Value::Map(new) => new,
        o => return Err(wrong_type(NAME, "the names", "a map of old to new ones", o)),
    };
    let Some(s) = series else {
        return Ok(Value::Null);
    };
    // All at once, so that two columns can swap their names.
    let mut names = s.names().to_vec();
    for (old, new) in new.iter() {
        names[column(NAME, s, old)?] = match new {
            Value::String(new) => new.clone(),
            o => {
                let what = format!("the new name of `{old}`");
                return Err(wrong_type(NAME, &what, "a string", o));
            }
        };
    }
    s.rename(names).map(made).map_err(|e| named(NAME, e))
}

/// `ts.shift(series, points | duration, options)`.
pub(super) fn shift(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.shift";
    arity(NAME, args, 2, 3)?;
    let options = Options::new(NAME, &["duplicates"], args.get(2))?;
    // Unlike in input, points that meet are most likely a mistake.
    let duplicates = options
        .choice("duplicates", DUPLICATES)?
        .unwrap_or(Duplicates::Error);
    let series = series_arg(NAME, &args[0])?;
    let d = match (series, &args[1]) {
        (_, Value::Null) => return Ok(Value::Null),
        (Some(s), Value::Int(points)) => return s.shift_values(*points, interrupt).map(made),
        (None, Value::Int(_)) => return Ok(Value::Null),
        (_, Value::Temporal(Temporal::Duration(d))) => d,
        (_, o) => return Err(wrong_type(NAME, "the step", "an integer or a duration", o)),
    };
    let Some(s) = series else {
        return Ok(Value::Null);
    };
    let fixed = fixed_nanos(s, d);
    let time = |t: i64| {
        let moved = match fixed {
            Some(by) => i128::from(t) + by,
            None => plus(s, t, d)?,
        };
        i64::try_from(moved).map_err(|_| {
            Error::Runtime("a time moves outside those of a series (years 1677 to 2262)".into())
        })
    };
    s.move_times(time, duplicates, interrupt)
        .map(made)
        .map_err(|e| named(NAME, e))
}

/// `ts.filter(series, column, op, value)`.
pub(super) fn filter(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.filter";
    type Op = fn(&f64, &f64) -> bool;
    const OPS: &[(&str, Op)] = &[
        ("=", f64::eq),
        ("<>", f64::ne),
        ("<", f64::lt),
        ("<=", f64::le),
        (">", f64::gt),
        (">=", f64::ge),
    ];
    arity(NAME, args, 4, 4)?;
    let series = series_arg(NAME, &args[0])?;
    let name = match &args[1] {
        Value::Null => None,
        Value::String(name) => Some(name),
        o => return Err(wrong_type(NAME, "the column", "a string", o)),
    };
    let op = match &args[2] {
        Value::Null => None,
        Value::String(op) => {
            let known = OPS.iter().find(|(name, _)| **name == **op);
            Some(known.map(|(_, op)| op).ok_or_else(|| {
                let names: Vec<String> = OPS.iter().map(|(name, _)| format!("'{name}'")).collect();
                let names = names.join(", ");
                Error::Semantic(format!(
                    "{NAME}(): the operator must be one of {names}, not '{op}'"
                ))
            })?)
        }
        o => return Err(wrong_type(NAME, "the operator", "a string", o)),
    };
    let value = match &args[3] {
        Value::Null => None,
        v => Some(
            v.as_float()
                .ok_or_else(|| wrong_type(NAME, "the value", "a number", v))?,
        ),
    };
    let (Some(s), Some(name), Some(op), Some(value)) = (series, name, op, value) else {
        return Ok(Value::Null);
    };
    let passes = |v: f64| !v.is_nan() && op(&v, &value);
    s.filter(column(NAME, s, name)?, passes, interrupt)
        .map(made)
}

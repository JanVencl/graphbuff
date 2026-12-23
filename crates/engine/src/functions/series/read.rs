//! Functions that read a series: its points, times, values and columns, and the point at a
//! time.
//!
//! Times come out as date-times in the series' zone, UTC without one, and gaps as null.

use std::collections::BTreeMap;
use std::sync::Arc;

use graphbuff_core::interrupt::{Check, checked, room};
use graphbuff_core::temporal::Temporal;
use graphbuff_core::{Error, Result, Series, Value};

use super::super::arity;
use super::super::options::Options;
use super::reader::Reader;
use super::TIME_KEY;

/// The series in `v`, the first argument of `function`; `None` for null.
pub(super) fn series_arg<'v>(function: &str, v: &'v Value) -> Result<Option<&'v Arc<Series>>> {
    match v {
        Value::Null => Ok(None),
        Value::Series(s) => Ok(Some(s)),
        o => Err(Error::Type(format!(
            "{function}(): the series must be a SERIES, not {}",
            o.type_name()
        ))),
    }
}

/// The key that a point's time has next to the columns of `s`: `time`, or as the option of
/// that name says.
pub(super) fn time_key<'a>(function: &str, options: &Options<'a>, s: &Series) -> Result<&'a str> {
    let key = options.string("time")?.unwrap_or(TIME_KEY);
    match s.column_index(key) {
        None => Ok(key),
        Some(_) => Err(Error::Runtime(format!(
            "{function}(): the series has a column `{key}`: option `time` must give the times another key"
        ))),
    }
}

/// The time `t` as a date-time.
fn date_time(s: &Series, t: i64) -> Result<Value> {
    Ok(Value::Temporal(match s.zone() {
        Some(zone) => Temporal::at_instant_in(t.into(), zone)?,
        None => Temporal::from_epoch_nanos(t.into())?,
    }))
}

fn number(v: f64) -> Value {
    if v.is_nan() {
        Value::Null
    } else {
        Value::Float(v)
    }
}

/// A point as a map of its time and values.
fn row(s: &Series, time_key: &str, time: i64, values: impl Iterator<Item = f64>) -> Result<Value> {
    let mut row = BTreeMap::from([(time_key.to_string(), date_time(s, time)?)]);
    row.extend(
        s.names()
            .iter()
            .zip(values)
            .map(|(name, v)| (name.to_string(), number(v))),
    );
    Ok(Value::map(row))
}

/// The `len` values of `items` as a list.
fn list(
    len: usize,
    items: impl Iterator<Item = Result<Value>>,
    interrupt: Check<'_>,
) -> Result<Value> {
    room::<Value>(len, interrupt)?;
    // Filled in place: `Value::list` would copy the values from a `Vec`.
    let mut list: Arc<[Value]> = (0..len).map(|_| Value::Null).collect();
    let slots = Arc::get_mut(&mut list).expect("only one owner");
    for (slot, item) in slots.iter_mut().zip(checked(items, interrupt)) {
        *slot = item??;
    }
    Ok(Value::List(list))
}

/// `ts.toRows(series, options)`.
pub(super) fn to_rows(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.toRows";
    arity(NAME, args, 1, 2)?;
    let options = Options::new(NAME, &["time"], args.get(1))?;
    let Some(s) = series_arg(NAME, &args[0])? else {
        return Ok(Value::Null);
    };
    let key = time_key(NAME, &options, s)?;
    let rows = s.points().map(|p| row(s, key, p.time(), p.values()));
    list(s.len(), rows, interrupt)
}

/// `ts.first(series, options)`, or with `last` `ts.last(series, options)`.
pub(super) fn end(args: &[Value], last: bool) -> Result<Value> {
    let name = if last { "ts.last" } else { "ts.first" };
    arity(name, args, 1, 2)?;
    let options = Options::new(name, &["time"], args.get(1))?;
    let Some(s) = series_arg(name, &args[0])? else {
        return Ok(Value::Null);
    };
    let key = time_key(name, &options, s)?;
    let point = if last {
        s.points().next_back()
    } else {
        s.points().next()
    };
    point.map_or(Ok(Value::Null), |p| row(s, key, p.time(), p.values()))
}

/// `ts.times(series)`.
pub(super) fn times(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.times";
    arity(NAME, args, 1, 1)?;
    let Some(s) = series_arg(NAME, &args[0])? else {
        return Ok(Value::Null);
    };
    list(s.len(), s.times().map(|t| date_time(s, t)), interrupt)
}

/// `ts.values(series, column)`.
pub(super) fn values(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.values";
    arity(NAME, args, 1, 2)?;
    let Some(s) = series_arg(NAME, &args[0])? else {
        return Ok(Value::Null);
    };
    let column = column_arg(NAME, s, args.get(1))?;
    list(s.len(), s.values(column).map(|v| Ok(number(v))), interrupt)
}

/// The column of `s` that `arg` names. It may be missing or null if `s` has only one.
fn column_arg(function: &str, s: &Series, arg: Option<&Value>) -> Result<usize> {
    let columns = || {
        let names: Vec<String> = s.names().iter().map(|name| format!("`{name}`")).collect();
        names.join(", ")
    };
    match arg {
        None | Some(Value::Null) if s.names().len() == 1 => Ok(0),
        None | Some(Value::Null) => Err(Error::Runtime(format!(
            "{function}(): a series with several columns needs the name of one: {}",
            columns()
        ))),
        Some(Value::String(name)) => s.column_index(name).ok_or_else(|| {
            Error::Runtime(format!(
                "{function}(): the series has no column `{name}`, only {}",
                columns()
            ))
        }),
        Some(o) => Err(Error::Type(format!(
            "{function}(): the column must be a string, not {}",
            o.type_name()
        ))),
    }
}

/// `ts.columns(series)`.
pub(super) fn columns(args: &[Value]) -> Result<Value> {
    const NAME: &str = "ts.columns";
    arity(NAME, args, 1, 1)?;
    Ok(series_arg(NAME, &args[0])?.map_or(Value::Null, |s| names(s)))
}

fn names(s: &Series) -> Value {
    Value::list(s.names().iter().map(|name| Value::from(&**name)).collect())
}

/// `ts.info(series)`.
pub(super) fn info(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.info";
    arity(NAME, args, 1, 1)?;
    let Some(s) = series_arg(NAME, &args[0])? else {
        return Ok(Value::Null);
    };
    let mut gaps = vec![0; s.names().len()];
    for chunk in checked(s.chunks(), interrupt) {
        let chunk = chunk?;
        for (c, gaps) in gaps.iter_mut().enumerate() {
            *gaps += chunk.column(c).iter().filter(|v| v.is_nan()).count() as i64;
        }
    }
    let gaps = s.names().iter().zip(gaps);
    let time = |t: Option<i64>| t.map_or(Ok(Value::Null), |t| date_time(s, t));
    let entries = [
        ("points", Value::Int(s.len() as i64)),
        ("first", time(s.first_time())?),
        ("last", time(s.last_time())?),
        ("columns", names(s)),
        (
            "zone",
            s.zone().map_or(Value::Null, |z| Value::from(z.name())),
        ),
        (
            "gaps",
            Value::map(
                gaps.map(|(name, n)| (name.to_string(), Value::Int(n)))
                    .collect(),
            ),
        ),
    ];
    Ok(Value::map(entries.map(|(k, v)| (k.to_string(), v)).into()))
}

/// Which point `ts.at` gives for a time without one.
#[derive(Clone, Copy)]
enum Mode {
    Exact,
    Previous,
    Next,
    Nearest,
    Linear,
}

/// `ts.at(series, time, mode, options)`.
pub(super) fn at(args: &[Value]) -> Result<Value> {
    const NAME: &str = "ts.at";
    const MODES: &[(&str, Mode)] = &[
        ("exact", Mode::Exact),
        ("previous", Mode::Previous),
        ("next", Mode::Next),
        ("nearest", Mode::Nearest),
        ("linear", Mode::Linear),
    ];
    arity(NAME, args, 2, 4)?;
    let options = Options::new(NAME, &["unit", "time"], args.get(3))?;
    let mode = match args.get(2) {
        None | Some(Value::Null) => Mode::Previous,
        Some(v) => {
            let mode = MODES
                .iter()
                .find(|(name, _)| matches!(v, Value::String(s) if **s == **name));
            let Some((_, mode)) = mode else {
                let names: Vec<String> =
                    MODES.iter().map(|(name, _)| format!("'{name}'")).collect();
                let expected = format!("{NAME}(): the mode must be one of {}", names.join(", "));
                return Err(match v {
                    Value::String(s) => Error::Semantic(format!("{expected}, not '{s}'")),
                    o => Error::Type(format!("{expected}, not {}", o.type_name())),
                });
            };
            *mode
        }
    };
    let series = series_arg(NAME, &args[0])?;
    let reader = Reader::for_times(NAME, &options, series.and_then(|s| s.zone()))?;
    let time = match &args[1] {
        Value::Null => None,
        // Any time will do: one that no series can have is before or after all points.
        v => Some(reader.instant(v, || "time".to_string())?),
    };
    let (Some(s), Some(time)) = (series, time) else {
        return Ok(Value::Null);
    };
    let key = time_key(NAME, &options, s)?;

    // The point at the time, or the number of points before it.
    let position = match i64::try_from(time) {
        Ok(t) => s.position(t),
        Err(_) if time < 0 => Err(0),
        Err(_) => Err(s.len()),
    };
    let found = match position {
        Ok(i) => Some(i),
        Err(after) => {
            let (previous, next) = (after.checked_sub(1), (after < s.len()).then_some(after));
            match (mode, previous, next) {
                (Mode::Exact, ..) => None,
                (Mode::Previous, previous, _) => previous,
                (Mode::Next, _, next) => next,
                (Mode::Nearest, Some(a), Some(b)) => {
                    let distance =
                        |i: usize| (i128::from(s.get(i).expect("a point").time()) - time).abs();
                    Some(if distance(a) <= distance(b) { a } else { b })
                }
                (Mode::Nearest, previous, next) => previous.or(next),
                (Mode::Linear, Some(a), Some(b)) => return between(s, key, time, a, b),
                (Mode::Linear, ..) => None,
            }
        }
    };
    let point = found.and_then(|i| s.get(i));
    point.map_or(Ok(Value::Null), |p| row(s, key, p.time(), p.values()))
}

/// The values on the lines from point `a` to point `b` at `time`, which is between them. A
/// column with a gap at either end has none.
fn between(s: &Series, key: &str, time: i128, a: usize, b: usize) -> Result<Value> {
    let (a, b) = (s.get(a).expect("a point"), s.get(b).expect("a point"));
    let (from, to) = (i128::from(a.time()), i128::from(b.time()));
    let share = (time - from) as f64 / (to - from) as f64;
    let values = a.values().zip(b.values()).map(|(a, b)| {
        let step = b - a;
        // The difference of two very large numbers may not be one.
        if step.is_finite() {
            a + step * share
        } else {
            a * (1.0 - share) + b * share
        }
    });
    row(s, key, time as i64, values)
}

//! Time series functions, `ts.*`: `ts.create` and `ts.fromRows` make a series.

use std::collections::BTreeSet;
use std::sync::Arc;

use graphbuff_core::temporal::{NANOS_PER_DAY, Temporal};
use graphbuff_core::{Duplicates, Error, Result, SeriesBuilder, Tz, Value};

use super::arity;
use super::options::Options;

/// The column of a series made from a single list of values.
const VALUE_COLUMN: &str = "value";

/// The key of a row's time, unless the `time` option names another.
const TIME_KEY: &str = "time";

/// How many points are read between two calls of `interrupt`.
const INTERRUPT_EVERY: usize = 1024;

/// The `ts.*` functions; `None` if `name` is not one of them. Long inputs call `interrupt`
/// between parts.
pub(super) fn series_function(
    name: &str,
    args: &[Value],
    interrupt: &dyn Fn() -> Result<()>,
) -> Result<Option<Value>> {
    match name {
        "ts.create" => create(args, interrupt).map(Some),
        "ts.fromrows" => from_rows(args, interrupt).map(Some),
        _ => Ok(None),
    }
}

/// `ts.create(times, values | {column: values}, options)`.
fn create(args: &[Value], interrupt: &dyn Fn() -> Result<()>) -> Result<Value> {
    const NAME: &str = "ts.create";
    arity(NAME, args, 2, 3)?;
    let options = Options::new(NAME, &["unit", "timezone", "duplicates"], args.get(2))?;
    let reader = Reader::new(NAME, &options)?;
    let times = match &args[0] {
        Value::Null => None,
        Value::List(times) => Some(times),
        o => return Err(reader.wrong_type("the times", "a list", o)),
    };
    let columns: Vec<(&str, &[Value])> = match &args[1] {
        Value::Null => return Ok(Value::Null),
        Value::List(values) => vec![(VALUE_COLUMN, values)],
        Value::Map(columns) => columns
            .iter()
            .map(|(name, values)| match values {
                Value::List(values) => Ok((name.as_str(), &values[..])),
                o => Err(reader.wrong_type(&format!("column `{name}`"), "a list of numbers", o)),
            })
            .collect::<Result<_>>()?,
        o => {
            return Err(reader.wrong_type(
                "the values",
                "a list of numbers or a map of such lists",
                o,
            ));
        }
    };
    let Some(times) = times else {
        return Ok(Value::Null);
    };
    if let Some((name, values)) = columns
        .iter()
        .find(|(_, values)| values.len() != times.len())
    {
        return Err(reader.error(format!(
            "column `{name}` has {} value(s) for {} time(s)",
            values.len(),
            times.len()
        )));
    }

    let mut builder = reader.builder(columns.iter().map(|(name, _)| *name))?;
    let mut point = vec![0.0; columns.len()];
    for (i, time) in times.iter().enumerate() {
        if i.is_multiple_of(INTERRUPT_EVERY) {
            interrupt()?;
        }
        let time = reader.time(time, || format!("times[{i}]"))?;
        for (out, (name, values)) in point.iter_mut().zip(&columns) {
            *out = reader.value(&values[i], || format!("{name}[{i}]"))?;
        }
        builder.push(time, &point)?;
    }
    interrupt()?;
    reader.finish(builder)
}

/// `ts.fromRows(rows, options)`.
fn from_rows(args: &[Value], interrupt: &dyn Fn() -> Result<()>) -> Result<Value> {
    const NAME: &str = "ts.fromRows";
    arity(NAME, args, 1, 2)?;
    let options = Options::new(
        NAME,
        &["unit", "timezone", "duplicates", "time", "columns"],
        args.get(1),
    )?;
    let reader = Reader::new(NAME, &options)?;
    let time_key = options.string("time")?.unwrap_or(TIME_KEY);
    let columns = options.strings("columns")?;
    if columns.as_ref().is_some_and(|c| c.contains(&time_key)) {
        return Err(reader.error(format!("option `columns` has the time key `{time_key}`")));
    }
    let rows = match &args[0] {
        Value::Null => return Ok(Value::Null),
        Value::List(rows) => rows,
        o => return Err(reader.wrong_type("the rows", "a list of maps", o)),
    };
    let row = |i: usize| match &rows[i] {
        Value::Map(row) => Ok(row),
        o => Err(reader.wrong_type(&format!("`rows[{i}]`"), "a map", o)),
    };

    let columns = match columns {
        Some(columns) => columns,
        // Nothing tells the columns, and a series has at least one.
        None if rows.is_empty() => return Ok(Value::Null),
        None => {
            let mut names = BTreeSet::new();
            for i in 0..rows.len() {
                if i.is_multiple_of(INTERRUPT_EVERY) {
                    interrupt()?;
                }
                names.extend(row(i)?.keys().map(String::as_str));
            }
            names.remove(time_key);
            if names.is_empty() {
                return Err(reader.error(format!(
                    "the rows have no column, only the time key `{time_key}`"
                )));
            }
            names.into_iter().collect()
        }
    };

    let mut builder = reader.builder(columns.iter().copied())?;
    let mut point = vec![0.0; columns.len()];
    for i in 0..rows.len() {
        if i.is_multiple_of(INTERRUPT_EVERY) {
            interrupt()?;
        }
        let row = row(i)?;
        let Some(time) = row.get(time_key) else {
            return Err(reader.error(format!(
                "`rows[{i}]` has no key `{time_key}` (option `time` names the time key)"
            )));
        };
        let time = reader.time(time, || format!("rows[{i}].{time_key}"))?;
        for (out, name) in point.iter_mut().zip(&columns) {
            *out = match row.get(*name) {
                Some(v) => reader.value(v, || format!("rows[{i}].{name}"))?,
                None => f64::NAN,
            };
        }
        builder.push(time, &point)?;
    }
    interrupt()?;
    reader.finish(builder)
}

/// Reads the times and values of a new series, by the options that all functions making
/// one take.
struct Reader {
    /// The function, for errors.
    function: &'static str,
    /// Nanoseconds per unit of integer times.
    unit: Option<i64>,
    zone: Option<Tz>,
    duplicates: Duplicates,
}

impl Reader {
    fn new(function: &'static str, options: &Options<'_>) -> Result<Reader> {
        const UNITS: &[(&str, i64)] = &[
            ("s", 1_000_000_000),
            ("ms", 1_000_000),
            ("us", 1_000),
            ("ns", 1),
        ];
        const DUPLICATES: &[(&str, Duplicates)] = &[
            ("last", Duplicates::Last),
            ("first", Duplicates::First),
            ("error", Duplicates::Error),
        ];
        Ok(Reader {
            function,
            unit: options.choice("unit", UNITS)?,
            zone: options.parsed(
                "timezone",
                "a named time zone such as 'Europe/Prague'",
                Tz::find,
            )?,
            duplicates: options
                .choice("duplicates", DUPLICATES)?
                .unwrap_or_default(),
        })
    }

    fn builder<'a>(&self, names: impl Iterator<Item = &'a str>) -> Result<SeriesBuilder> {
        let builder = SeriesBuilder::new(names.map(Arc::<str>::from)).map_err(|e| self.named(e))?;
        Ok(builder.zone(self.zone).duplicates(self.duplicates))
    }

    fn finish(&self, builder: SeriesBuilder) -> Result<Value> {
        Ok(Value::Series(Arc::new(
            builder.finish().map_err(|e| self.named(e))?,
        )))
    }

    /// The time `v` in nanoseconds since the epoch. `place` names it in errors.
    fn time(&self, v: &Value, place: impl Fn() -> String) -> Result<i64> {
        let nanos = match v {
            Value::Int(n) => match self.unit {
                Some(unit) => i128::from(*n) * i128::from(unit),
                None => {
                    return Err(self.error(format!(
                        "`{}` is an integer: option `unit` must tell its unit ('s', 'ms', 'us' or 'ns')",
                        place()
                    )));
                }
            },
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
        };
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
    fn local(&self, days: i64, nanos: i64) -> Result<i128> {
        Ok(match self.zone {
            Some(zone) => utc_nanos(&Temporal::in_zone(days, nanos, zone, None)?),
            None => epoch_nanos(days, nanos),
        })
    }

    /// The number `v`, NaN for null. `place` names it in errors.
    fn value(&self, v: &Value, place: impl Fn() -> String) -> Result<f64> {
        match v {
            Value::Null => Ok(f64::NAN),
            Value::Int(n) => Ok(*n as f64),
            Value::Float(f) => Ok(*f),
            o => Err(self.wrong_type(&format!("`{}`", place()), "a number or null", o)),
        }
    }

    fn error(&self, message: String) -> Error {
        Error::Runtime(format!("{}(): {message}", self.function))
    }

    fn wrong_type(&self, what: &str, expected: &str, got: &Value) -> Error {
        Error::Type(format!(
            "{}(): {what} must be {expected}, not {}",
            self.function,
            got.type_name()
        ))
    }

    /// `e`, an error of the builder, with the function's name.
    fn named(&self, e: Error) -> Error {
        match e {
            Error::Runtime(m) => self.error(m),
            e => e,
        }
    }
}

fn epoch_nanos(days: i64, nanos: i64) -> i128 {
    i128::from(days) * i128::from(NANOS_PER_DAY) + i128::from(nanos)
}

/// The instant of a zoned date-time.
fn utc_nanos(t: &Temporal) -> i128 {
    match t.canonical() {
        Temporal::DateTime { days, nanos, .. } => epoch_nanos(days, nanos),
        _ => unreachable!("a zoned date-time"),
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    /// Fails at the call `at` (from 1).
    fn interrupted_at(at: usize, name: &str, args: &[Value]) -> Result<Option<Value>> {
        let calls = Cell::new(0);
        series_function(name, args, &|| {
            calls.set(calls.get() + 1);
            if calls.get() == at {
                Err(Error::Cancelled("stop".into()))
            } else {
                Ok(())
            }
        })
    }

    #[test]
    fn long_inputs_can_be_interrupted() {
        const POINTS: usize = 3 * INTERRUPT_EVERY;
        let numbers = Value::list((0..POINTS as i64).map(Value::Int).collect());
        let rows = Value::list(
            (0..POINTS as i64)
                .map(|i| {
                    Value::map(
                        [
                            ("time".to_string(), Value::Int(i)),
                            ("v".to_string(), Value::Int(i)),
                        ]
                        .into(),
                    )
                })
                .collect(),
        );
        let options = Value::map([("unit".to_string(), Value::from("s"))].into());
        // One call per part and one before the points are sorted; twice the parts for rows
        // whose columns must be found first.
        for (name, args, calls) in [
            (
                "ts.create",
                vec![numbers.clone(), numbers, options.clone()],
                4,
            ),
            ("ts.fromrows", vec![rows, options], 7),
        ] {
            for at in 1..=calls {
                assert!(
                    matches!(interrupted_at(at, name, &args), Err(Error::Cancelled(_))),
                    "{name} {at}"
                );
            }
            assert!(interrupted_at(calls + 1, name, &args).is_ok(), "{name}");
        }
    }
}

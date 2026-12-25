//! Time series functions, `ts.*`.
//!
//! * `ts.create` and `ts.fromRows` make a series from Cypher values.
//! * [`edit`]: the procedures `ts.append` and `ts.deleteRange`, which change stored series.
//! * [`collect`]: the aggregate `ts.collect`.
//! * [`arithmetic`]: operators such as `+`, and functions of single values such as `ts.abs`.
//! * [`asof`]: `ts.asof`, which puts the nearest points of another series beside one.
//! * [`changes`]: changes between points and totals so far, such as `ts.diff`.
//! * [`combine`]: the functions that make one series of several, `ts.merge` and `ts.join`.
//! * [`compare`]: `ts.periodToDate` and `ts.samePeriod`, which compare a series with its own periods.
//! * [`gaps`]: the functions about gaps, such as `ts.fill`.
//! * [`gather`]: the aggregates that make one series of many, such as `ts.sumAll`.
//! * [`grid`]: `ts.asFreq` and `ts.inferPeriod`, for series with a point at every step of a period.
//! * [`period`]: periods such as `'5m'`, and `ts.bucket`.
//! * [`json`]: `ts.fromJson` and `ts.toJson`.
//! * [`read`]: the functions that read a series, such as `ts.toRows` and `ts.at`.
//! * [`resample`]: `ts.resample` and `ts.ohlc`, which give one point per period.
//! * [`reshape`]: the functions that make a series of another, such as `ts.slice`.
//! * [`rolling`]: `ts.rolling` and `ts.expanding`, over the points up to each one.
//! * [`rollup`]: resampled series that are kept up to date.
//! * [`reader`]: the options, times and values that all functions making a series read alike.

use std::collections::BTreeSet;

use graphbuff_core::interrupt::{Check, checked};
use graphbuff_core::{Result, Total, Value};

use super::arity;
use super::options::Options;
use reader::Reader;

mod arithmetic;
mod asof;
mod changes;
mod collect;
mod combine;
mod compare;
mod edit;
mod gaps;
mod gather;
mod grid;
mod json;
mod period;
mod range;
mod read;
mod reader;
mod resample;
mod reshape;
mod rolling;
mod rollup;

pub(crate) use arithmetic::{arithmetic, negated};
pub(crate) use collect::Collector;
pub(crate) use edit::{append, delete_range};
pub(crate) use gather::{GatherKind, Gatherer};
#[cfg(feature = "fuzzing")]
pub(crate) use json::fuzz as fuzz_json;
pub(crate) use rollup::{
    Rollups, create as create_rollup, drop as drop_rollup, list as list_rollups,
};

/// The column of a series made from a single list of values.
const VALUE_COLUMN: &str = "value";

/// The key of a row's time, unless the `time` option names another.
const TIME_KEY: &str = "time";

/// The `ts.*` functions; `None` if `name` is not one of them.
///
/// Functions that go over points take `interrupt`, which fails when the query must stop
/// ([`graphbuff_core::interrupt`]): they read input through [`checked`], call [`room`] before
/// they take memory for all of it at once, end series with
/// [`SeriesBuilder::finish_with`](graphbuff_core::SeriesBuilder::finish_with), and make lists
/// with [`list`](graphbuff_core::interrupt::list).
pub(super) fn series_function(
    name: &str,
    args: &[Value],
    interrupt: Check<'_>,
) -> Result<Option<Value>> {
    match name {
        "ts.create" => create(args, interrupt).map(Some),
        "ts.fromrows" => from_rows(args, interrupt).map(Some),
        "ts.fromjson" => json::from_json(args, interrupt).map(Some),
        "ts.tojson" => json::to_json(args, interrupt).map(Some),
        "ts.torows" => read::to_rows(args, interrupt).map(Some),
        "ts.times" => read::times(args, interrupt).map(Some),
        "ts.values" => read::values(args, interrupt).map(Some),
        "ts.columns" => read::columns(args).map(Some),
        "ts.first" => read::end(args, false).map(Some),
        "ts.last" => read::end(args, true).map(Some),
        "ts.info" => read::info(args, interrupt).map(Some),
        "ts.at" => read::at(args).map(Some),
        "ts.slice" => reshape::slice(args).map(Some),
        "ts.tail" => reshape::tail(args).map(Some),
        "ts.select" => reshape::select(args).map(Some),
        "ts.drop" => reshape::drop_columns(args).map(Some),
        "ts.rename" => reshape::rename(args).map(Some),
        "ts.shift" => reshape::shift(args, interrupt).map(Some),
        "ts.filter" => reshape::filter(args, interrupt).map(Some),
        "ts.fill" => gaps::fill(args, interrupt).map(Some),
        "ts.dropgaps" => gaps::drop_gaps(args, interrupt).map(Some),
        "ts.gaps" => gaps::gaps(args, interrupt).map(Some),
        "ts.bucket" => period::bucket(args).map(Some),
        "ts.resample" => resample::resample(args, interrupt).map(Some),
        "ts.asfreq" => grid::as_freq(args, interrupt).map(Some),
        "ts.inferperiod" => grid::infer_period(args, interrupt).map(Some),
        "ts.ohlc" => resample::ohlc(args, interrupt).map(Some),
        "ts.rolling" => rolling::rolling(args, interrupt).map(Some),
        "ts.expanding" => rolling::expanding(args, interrupt).map(Some),
        "ts.periodtodate" => compare::period_to_date(args, interrupt).map(Some),
        "ts.sameperiod" => compare::same_period(args, interrupt).map(Some),
        "ts.merge" => combine::merge(args, interrupt).map(Some),
        "ts.join" => combine::join(args, interrupt).map(Some),
        "ts.asof" => asof::asof(args, interrupt).map(Some),
        "ts.abs" => arithmetic::abs(args, interrupt).map(Some),
        "ts.log" => arithmetic::log(args, interrupt).map(Some),
        "ts.round" => arithmetic::round(args, interrupt).map(Some),
        "ts.clip" => arithmetic::clip(args, interrupt).map(Some),
        "ts.diff" => changes::diff(args, interrupt).map(Some),
        "ts.pctchange" => changes::pct_change(args, interrupt).map(Some),
        "ts.logreturn" => changes::log_return(args, interrupt).map(Some),
        "ts.cumsum" => changes::cumulate("ts.cumSum", Total::Sum, args, interrupt).map(Some),
        "ts.cumprod" => changes::cumulate("ts.cumProd", Total::Product, args, interrupt).map(Some),
        "ts.cummax" => changes::cumulate("ts.cumMax", Total::Max, args, interrupt).map(Some),
        "ts.cummin" => changes::cumulate("ts.cumMin", Total::Min, args, interrupt).map(Some),
        _ => Ok(None),
    }
}

/// `ts.create(times, values | {column: values}, options)`.
fn create(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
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
    match times {
        Some(times) => from_columns(&reader, "times", times, &columns, interrupt),
        None => Ok(Value::Null),
    }
}

/// The series with a value of each of `columns` at each of `times`, which errors call `what`.
fn from_columns(
    reader: &Reader,
    what: &str,
    times: &[Value],
    columns: &[(&str, &[Value])],
    interrupt: Check<'_>,
) -> Result<Value> {
    for (name, values) in columns {
        reader.same_length(name, values.len(), times.len())?;
    }

    let mut builder = reader.builder(columns.iter().map(|(name, _)| *name))?;
    builder.reserve(times.len(), interrupt)?;
    let mut point = vec![0.0; columns.len()];
    for (i, time) in checked(times.iter(), interrupt).enumerate() {
        let time = reader.time(time?, || format!("{what}[{i}]"))?;
        for (out, (name, values)) in point.iter_mut().zip(columns) {
            *out = reader.value(&values[i], || format!("{name}[{i}]"))?;
        }
        builder.push(time, &point)?;
    }
    reader.finish(builder, interrupt)
}

/// `ts.fromRows(rows, options)`.
fn from_rows(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.fromRows";
    arity(NAME, args, 1, 2)?;
    let options = Options::new(NAME, ROW_OPTIONS, args.get(1))?;
    let reader = Reader::new(NAME, &options)?;
    let (time_key, columns) = row_options(&reader, &options)?;
    match &args[0] {
        Value::Null => Ok(Value::Null),
        Value::List(rows) => rows_to_series(&reader, time_key, columns, rows, interrupt),
        o => Err(reader.wrong_type("the rows", "a list of maps", o)),
    }
}

/// The options for a series made of rows.
const ROW_OPTIONS: &[&str] = &["unit", "timezone", "duplicates", "time", "columns"];

/// The options `time` and `columns`.
fn row_options<'a>(
    reader: &Reader,
    options: &Options<'a>,
) -> Result<(&'a str, Option<Vec<&'a str>>)> {
    let time_key = options.string("time")?.unwrap_or(TIME_KEY);
    let columns = options.strings("columns")?;
    if columns.as_ref().is_some_and(|c| c.contains(&time_key)) {
        return Err(reader.error(format!("option `columns` has the time key `{time_key}`")));
    }
    Ok((time_key, columns))
}

/// The series with a point per map in `rows`; null if there are none and `columns` does not
/// tell the columns.
fn rows_to_series(
    reader: &Reader,
    time_key: &str,
    columns: Option<Vec<&str>>,
    rows: &[Value],
    interrupt: Check<'_>,
) -> Result<Value> {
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
            for i in checked(0..rows.len(), interrupt) {
                names.extend(row(i?)?.keys().map(String::as_str));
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
    builder.reserve(rows.len(), interrupt)?;
    let mut point = vec![0.0; columns.len()];
    for i in checked(0..rows.len(), interrupt) {
        let i = i?;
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
    reader.finish(builder, interrupt)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use graphbuff_core::Error;
    use graphbuff_core::interrupt::CHECK_EVERY;
    use graphbuff_core::temporal::{Duration, Temporal};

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
        const POINTS: usize = 3 * CHECK_EVERY;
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
        let list: Vec<String> = (0..POINTS).map(|i| i.to_string()).collect();
        let list = list.join(",");
        let texts = [
            format!("[[{}]]", list.replace(',', "],[")),
            format!(r#"{{"time":[{list}],"v":[{list}]}}"#),
        ];
        let [arrays, lists] = texts.map(|t| vec![Value::from(t), options.clone()]);
        let series = series_function("ts.fromjson", &arrays, &|| Ok(()))
            .unwrap()
            .unwrap();
        let day = Value::Temporal(Temporal::Duration(Duration {
            days: 1,
            ..Duration::default()
        }));
        let step = Value::Temporal(Temporal::Duration(Duration {
            nanos: 1,
            ..Duration::default()
        }));
        let pair = Value::list(vec![series.clone(), series.clone()]);
        let prefixes = Value::list(vec!["a".into(), "b".into()]);
        let prefixes = Value::map([("prefixes".to_string(), prefixes)].into());
        // Of three parts: one call before each but the first while points are read, and while
        // they are put into chunks; twice as many while reading rows whose columns must be
        // found first, and times and values in lists of their own. One more before memory is
        // taken for all points at once. `ts.gaps` finds a gap after each point but the last, and
        // makes a list of them.
        for (name, args, calls) in [
            (
                "ts.create",
                vec![numbers.clone(), numbers, options.clone()],
                5,
            ),
            ("ts.fromrows", vec![rows, options], 7),
            ("ts.fromjson", arrays, 7),
            ("ts.fromjson", lists, 11),
            ("ts.tojson", vec![series.clone()], 4),
            ("ts.torows", vec![series.clone()], 3),
            ("ts.times", vec![series.clone()], 3),
            ("ts.values", vec![series.clone()], 3),
            ("ts.info", vec![series.clone()], 3),
            ("ts.shift", vec![series.clone(), Value::Int(1)], 3),
            ("ts.shift", vec![series.clone(), day], 3),
            ("ts.merge", vec![pair.clone()], 6),
            ("ts.join", vec![pair, prefixes], 7),
            ("ts.resample", vec![series.clone(), "1d".into()], 3),
            (
                "ts.rolling",
                vec![series.clone(), "1d".into(), "sum".into()],
                8,
            ),
            ("ts.expanding", vec![series.clone(), "median".into()], 4),
            ("ts.periodtodate", vec![series.clone(), "1d".into()], 8),
            ("ts.sameperiod", vec![series.clone(), "1d".into()], 3),
            ("ts.diff", vec![series.clone()], 3),
            ("ts.cumsum", vec![series.clone()], 3),
            ("ts.fill", vec![series.clone(), "linear".into()], 3),
            ("ts.dropgaps", vec![series.clone()], 3),
            ("ts.gaps", vec![series.clone(), step], 6),
            (
                "ts.filter",
                vec![series, "value".into(), ">".into(), Value::Int(5)],
                3,
            ),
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

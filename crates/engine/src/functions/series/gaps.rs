//! Functions about gaps: values that are missing in points (`ts.fill`, `ts.dropGaps`), and
//! points that are missing between others (`ts.gaps`).

use std::ops::Range;

use graphbuff_core::interrupt::{Check, list};
use graphbuff_core::temporal::{Duration, NANOS_PER_SECOND, Temporal, civil_from_days};
use graphbuff_core::{Error, Fill, Result, Series, Value};

use super::super::arity;
use super::super::options::Options;
use super::period::{positive, step_arg};
use super::read::{column, date_time, series_arg};
use super::reshape::{fixed_nanos, made, plus, wrong_type, zoned};

/// The columns that the option `columns` names, or all.
fn columns_option(function: &str, options: &Options<'_>, s: &Series) -> Result<Vec<usize>> {
    match options.strings("columns")? {
        None => Ok((0..s.names().len()).collect()),
        Some(names) => names.iter().map(|name| column(function, s, name)).collect(),
    }
}

/// What [`filling`] takes.
pub(super) const FILLINGS: &str = "'previous', 'next', 'linear' or a number";

/// What `v` tells to put into gaps.
pub(super) fn filling(v: &Value) -> Option<Fill> {
    match v {
        Value::String(how) => match &**how {
            "previous" => Some(Fill::Previous),
            "next" => Some(Fill::Next),
            "linear" => Some(Fill::Linear),
            _ => None,
        },
        v => v.as_float().map(Fill::Value),
    }
}

/// `ts.fill(series, 'previous' | 'next' | 'linear' | number, options)`.
pub(super) fn fill(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.fill";
    arity(NAME, args, 2, 3)?;
    let options = Options::new(NAME, &["limit", "columns"], args.get(2))?;
    let limit = options.positive("limit")?.unwrap_or(usize::MAX);
    let series = series_arg(NAME, &args[0])?;
    let fill = match &args[1] {
        Value::Null => return Ok(Value::Null),
        v => filling(v).ok_or_else(|| match v {
            Value::String(how) => Error::Semantic(format!(
                "{NAME}(): the filling must be {FILLINGS}, not '{how}'"
            )),
            v => wrong_type(NAME, "the filling", FILLINGS, v),
        })?,
    };
    let Some(s) = series else {
        return Ok(Value::Null);
    };
    let columns = columns_option(NAME, &options, s)?;
    s.fill(&columns, fill, limit, interrupt).map(made)
}

/// `ts.dropGaps(series, options)`.
pub(super) fn drop_gaps(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.dropGaps";
    arity(NAME, args, 1, 2)?;
    let options = Options::new(NAME, &["when", "columns"], args.get(1))?;
    let all = options.choice("when", &[("any", false), ("all", true)])?;
    let Some(s) = series_arg(NAME, &args[0])? else {
        return Ok(Value::Null);
    };
    let columns = columns_option(NAME, &options, s)?;
    s.drop_gaps(&columns, all.unwrap_or(false), interrupt)
        .map(made)
}

/// `ts.gaps(series, step)`.
pub(super) fn gaps(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.gaps";
    arity(NAME, args, 2, 2)?;
    let series = series_arg(NAME, &args[0])?;
    let Some(step) = step_arg(NAME, "the step", &args[1])? else {
        return Ok(Value::Null);
    };
    let step = &step;
    positive(NAME, "the step", step)?;
    let Some(s) = series else {
        return Ok(Value::Null);
    };

    let fixed = fixed_nanos(s, step);
    let mut found: Vec<(Range<i64>, i64)> = Vec::new();
    let mut last = None;
    for chunk in s.chunks() {
        interrupt()?;
        for &to in chunk.times() {
            if let Some(from) = last.replace(to) {
                let missing = match fixed {
                    // Before `to`, so not counting one that would be there.
                    Some(step) => (i128::from(to) - i128::from(from) - 1) / step,
                    None => steps_between(s, from, to, step),
                };
                if missing > 0 {
                    found.push((from..to, i64::try_from(missing).unwrap_or(i64::MAX)));
                }
            }
        }
    }
    let gap = |(times, missing): &(Range<i64>, i64)| {
        let entries = [
            ("from", date_time(s, times.start)?),
            ("to", date_time(s, times.end)?),
            ("missing", Value::Int(*missing)),
        ];
        Ok(Value::map(entries.map(|(k, v)| (k.to_string(), v)).into()))
    };
    list(found.len(), found.iter().map(gap), interrupt)
}

/// How many times one, two or more `step`s after `from` are before `to`, by the calendar.
/// Each is counted from `from`, so that months after the 31st do not drift to the 28th. Steps of
/// only months go from the last day of a month to last days.
fn steps_between(s: &Series, from: i64, to: i64, step: &Duration) -> i128 {
    let only_months = step.days == 0 && step.seconds == 0 && step.nanos == 0;
    // From the first day of the next month, one day less makes last days.
    let (from, back) = match only_months.then(|| after_month(s, from)).flatten() {
        Some(first) => (first, 1),
        None => (from, 0),
    };
    let before = |n: i64| {
        let nanos =
            i128::from(step.seconds) * i128::from(NANOS_PER_SECOND) + i128::from(step.nanos);
        Duration::from_nanos(
            step.months.saturating_mul(n),
            step.days.saturating_mul(n) - back,
            nanos * i128::from(n),
        )
        .and_then(|steps| plus(s, from, &steps))
        // A time out of range is after all points.
        .is_ok_and(|time| time < i128::from(to))
    };
    if !before(1) {
        return 0;
    }
    // `low` steps are before `to`, `high` are not.
    let (mut low, mut high) = (1, 2);
    while before(high) {
        (low, high) = (high, high * 2);
    }
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        match before(middle) {
            true => low = middle,
            false => high = middle,
        }
    }
    low.into()
}

/// The time a day after `time`, if that is on the last day of a month.
fn after_month(s: &Series, time: i64) -> Option<i64> {
    let Ok(Temporal::DateTime { days, .. }) = zoned(s, time) else {
        return None;
    };
    let (.., day) = civil_from_days(days + 1);
    let next = (day == 1).then(|| plus(s, time, &Duration::from_nanos(0, 1, 0).ok()?).ok());
    i64::try_from(next??).ok()
}

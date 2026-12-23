//! Changes between points, such as `ts.diff`, and totals so far, such as `ts.cumSum`.
//!
//! They work on every column, and a null argument gives null.

use graphbuff_core::interrupt::Check;
use graphbuff_core::{Error, Result, Total, Value};

use super::super::arity;
use super::read::series_arg;
use super::reshape::{made, wrong_type};

/// `ts.diff(series, points)`.
pub(super) fn diff(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    change("ts.diff", args, |before, now| now - before, interrupt)
}

/// `ts.pctChange(series, points)`: as a fraction.
pub(super) fn pct_change(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    let change_of = |before: f64, now: f64| match before == 0.0 {
        true => f64::NAN,
        false => (now - before) / before,
    };
    change("ts.pctChange", args, change_of, interrupt)
}

/// `ts.logReturn(series, points)`: the natural logarithm of the ratio.
pub(super) fn log_return(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    let log = |before: f64, now: f64| {
        let ratio = now / before;
        match before != 0.0 && ratio > 0.0 {
            true => ratio.ln(),
            false => f64::NAN,
        }
    };
    change("ts.logReturn", args, log, interrupt)
}

fn change(
    function: &str,
    args: &[Value],
    change: impl Fn(f64, f64) -> f64,
    interrupt: Check<'_>,
) -> Result<Value> {
    arity(function, args, 1, 2)?;
    let series = series_arg(function, &args[0])?;
    let points = match args.get(1) {
        None => 1,
        Some(Value::Null) => return Ok(Value::Null),
        Some(Value::Int(n @ 1..)) => usize::try_from(*n).unwrap_or(usize::MAX),
        Some(Value::Int(n)) => {
            return Err(Error::Runtime(format!(
                "{function}(): the number of points must be above zero, not {n}"
            )));
        }
        Some(o) => {
            return Err(wrong_type(
                function,
                "the number of points",
                "an integer",
                o,
            ));
        }
    };
    match series {
        None => Ok(Value::Null),
        Some(s) => s.changes(points, change, interrupt).map(made),
    }
}

/// `ts.cumSum(series)` and the like.
pub(super) fn cumulate(
    function: &str,
    total: Total,
    args: &[Value],
    interrupt: Check<'_>,
) -> Result<Value> {
    arity(function, args, 1, 1)?;
    match series_arg(function, &args[0])? {
        None => Ok(Value::Null),
        Some(s) => s.cumulate(total, interrupt).map(made),
    }
}

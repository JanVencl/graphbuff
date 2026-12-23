//! `ts.rolling` and `ts.expanding`: aggregates over the points up to each one.

use std::sync::Arc;

use graphbuff_core::interrupt::Check;
use graphbuff_core::{Error, Result, Series, Value, Window};

use super::super::arity;
use super::super::options::Options;
use super::period::{positive, step_arg};
use super::read::series_arg;
use super::resample::agg_columns;
use super::reshape::{made, named, wrong_type};

/// `ts.rolling(series, window, agg, options)`.
pub(super) fn rolling(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.rolling";
    arity(NAME, args, 3, 4)?;
    let min = min_points(NAME, args.get(3))?;
    let series = series_arg(NAME, &args[0])?;
    let window = match &args[1] {
        Value::Null => return Ok(Value::Null),
        Value::Int(n @ 1..) => Window::Points(usize::try_from(*n).unwrap_or(usize::MAX)),
        Value::Int(n) => {
            return Err(Error::Semantic(format!(
                "{NAME}(): the window must have at least one point, not {n}"
            )));
        }
        Value::Float(_) => {
            let expected = "a number of points, a period such as '1h', or a duration";
            return Err(wrong_type(NAME, "the window", expected, &args[1]));
        }
        other => {
            let Some(step) = step_arg(NAME, "the window", other)? else {
                return Ok(Value::Null);
            };
            positive(NAME, "the window", &step)?;
            Window::Time(step)
        }
    };
    let min = match (min, window) {
        (Some(min), Window::Points(n)) if min > n => {
            return Err(Error::Semantic(format!(
                "{NAME}(): option `minPoints` is {min}, but the window has only {n} points"
            )));
        }
        (Some(min), _) => min,
        (None, Window::Points(n)) => n,
        (None, _) => 1,
    };
    roll(NAME, series, window, &args[2], min, interrupt)
}

/// `ts.expanding(series, agg, options)`.
pub(super) fn expanding(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.expanding";
    arity(NAME, args, 2, 3)?;
    let min = min_points(NAME, args.get(2))?.unwrap_or(1);
    let series = series_arg(NAME, &args[0])?;
    roll(NAME, series, Window::All, &args[1], min, interrupt)
}

fn min_points(function: &'static str, options: Option<&Value>) -> Result<Option<usize>> {
    Options::new(function, &["minPoints"], options)?.positive("minPoints")
}

fn roll(
    function: &str,
    series: Option<&Arc<Series>>,
    window: Window,
    agg: &Value,
    min: usize,
    interrupt: Check<'_>,
) -> Result<Value> {
    let Some(s) = series else {
        return Ok(Value::Null);
    };
    s.rolling(window, agg_columns(function, s, agg)?, min, interrupt)
        .map(made)
        .map_err(|e| named(function, e))
}

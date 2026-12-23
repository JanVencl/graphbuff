//! Computing with the values of series: the operators `+ - * / % ^`, and functions of every
//! value by itself.
//!
//! * They work on every column. A gap stays one, and a null operand or argument gives null.
//! * A result that is no number is a gap, and so is a division by zero. One that is too large is
//!   infinite.

use graphbuff_core::interrupt::{Check, check};
use graphbuff_core::{Error, Result, Series, Value};

use super::super::arity;
use super::super::math::{RoundMode, round_decimal};
use super::read::series_arg;
use super::reshape::{made, wrong_type};

/// `a op b` if one of them is a series and the other a series or a number; `None` otherwise.
#[inline(never)] // keeps the callers small, which are fast with numbers
pub(crate) fn arithmetic(op: &str, a: &Value, b: &Value) -> Result<Option<Value>> {
    match op {
        "+" => apply(op, a, b, |x, y| x + y),
        "-" => apply(op, a, b, |x, y| x - y),
        "*" => apply(op, a, b, |x, y| x * y),
        "/" => apply(op, a, b, |x, y| if y == 0.0 { f64::NAN } else { x / y }),
        "%" => apply(op, a, b, |x, y| x % y),
        // Zero to a negative power divides by zero.
        "^" => apply(op, a, b, |x, y| match x == 0.0 && y < 0.0 {
            true => f64::NAN,
            false => x.powf(y),
        }),
        _ => unreachable!("unknown arithmetic operator {op}"),
    }
}

fn apply(op: &str, a: &Value, b: &Value, f: impl Fn(f64, f64) -> f64) -> Result<Option<Value>> {
    // Some functions make a number of NaN: 1 to any power is 1.
    let f = |x: f64, y: f64| match x.is_nan() | y.is_nan() {
        true => f64::NAN,
        false => f(x, y),
    };
    let series = match (a, b) {
        (Value::Series(s), Value::Series(t)) => combine(op, s, t, f)?,
        (Value::Series(s), n) => match n.as_float() {
            Some(n) => s.map(|v| f(v, n), &check)?,
            None => return Ok(None),
        },
        (n, Value::Series(s)) => match n.as_float() {
            Some(n) => s.map(|v| f(n, v), &check)?,
            None => return Ok(None),
        },
        _ => return Ok(None),
    };
    Ok(Some(made(series)))
}

fn combine(op: &str, a: &Series, b: &Series, f: impl Fn(f64, f64) -> f64) -> Result<Series> {
    let error = |problem: String| Error::Runtime(format!("cannot apply '{op}': {problem}"));
    if let (Some(x), Some(y)) = (a.zone(), b.zone())
        && x != y
    {
        return Err(error(format!(
            "the series have different time zones, {} and {}. ts.merge([series], {{timezone: '{}'}}) \
             gives a series another one",
            x.name(),
            y.name(),
            x.name()
        )));
    }
    a.combine(b, f, a.zone().or(b.zone()), &check)
        .map_err(|e| match e {
            Error::Runtime(problem) => error(problem),
            e => e,
        })
}

/// `-s`.
pub(crate) fn negated(s: &Series) -> Result<Value> {
    s.map(|v| -v, &check).map(made)
}

/// `ts.abs(series)`.
pub(super) fn abs(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.abs";
    arity(NAME, args, 1, 1)?;
    match series_arg(NAME, &args[0])? {
        None => Ok(Value::Null),
        Some(s) => s.map(f64::abs, interrupt).map(made),
    }
}

/// `ts.log(series, base)`: the natural logarithm without a base.
pub(super) fn log(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.log";
    arity(NAME, args, 1, 2)?;
    let series = series_arg(NAME, &args[0])?;
    let base = match args.get(1) {
        None => None,
        Some(Value::Null) => return Ok(Value::Null),
        Some(v) => match v.as_float() {
            Some(base) if base > 0.0 && base != 1.0 && base.is_finite() => Some(base),
            Some(_) => {
                return Err(Error::Runtime(format!(
                    "{NAME}(): the base must be a number above zero other than 1, not {v}"
                )));
            }
            None => return Err(wrong_type(NAME, "the base", "a number", v)),
        },
    };
    let Some(s) = series else {
        return Ok(Value::Null);
    };
    let log = |log: fn(f64) -> f64| {
        let log = move |v: f64| if v > 0.0 { log(v) } else { f64::NAN };
        s.map(log, interrupt)
    };
    match base {
        None => log(f64::ln),
        // Exact for the powers of the base.
        Some(2.0) => log(f64::log2),
        Some(10.0) => log(f64::log10),
        Some(base) => log(f64::ln)?.map(|v| v / base.ln(), interrupt),
    }
    .map(made)
}

/// `ts.round(series, digits)`: as `round()` does.
pub(super) fn round(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.round";
    arity(NAME, args, 1, 2)?;
    let series = series_arg(NAME, &args[0])?;
    let digits = match args.get(1) {
        None => None,
        Some(Value::Null) => return Ok(Value::Null),
        Some(Value::Int(digits)) => Some(*digits),
        Some(o) => return Err(wrong_type(NAME, "the number of digits", "an integer", o)),
    };
    let Some(s) = series else {
        return Ok(Value::Null);
    };
    match digits {
        None => s.map(f64::round, interrupt),
        Some(digits) => s.map(|v| round_decimal(v, digits, RoundMode::HalfUp), interrupt),
    }
    .map(made)
}

/// `ts.clip(series, lower, upper)`: null leaves a side open.
pub(super) fn clip(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.clip";
    arity(NAME, args, 2, 3)?;
    let series = series_arg(NAME, &args[0])?;
    let bound = |i: usize, what: &str, open: f64| match args.get(i) {
        None | Some(Value::Null) => Ok(open),
        Some(v) => match v.as_float() {
            Some(bound) if !bound.is_nan() => Ok(bound),
            Some(_) => Err(Error::Runtime(format!("{NAME}(): {what} must not be NaN"))),
            None => Err(wrong_type(NAME, what, "a number or null", v)),
        },
    };
    let lower = bound(1, "the lower bound", f64::NEG_INFINITY)?;
    let upper = bound(2, "the upper bound", f64::INFINITY)?;
    if lower > upper {
        return Err(Error::Runtime(format!(
            "{NAME}(): the lower bound {lower} is above the upper bound {upper}"
        )));
    }
    match series {
        None => Ok(Value::Null),
        Some(s) => s.map(|v| v.clamp(lower, upper), interrupt).map(made),
    }
}

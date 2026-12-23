//! Math functions: `abs`, `round`, `sqrt`, the trigonometric functions, `rand`, …

use std::cell::Cell;

use graphbuff_core::{Error, Result, Value};

use super::{arity, int_arg, num_fn, wrong_type};

/// Math functions; `None` if `name` is not one of them.
pub(super) fn math_function(name: &str, args: &[Value]) -> Result<Option<Value>> {
    let a0 = args.first().unwrap_or(&Value::Null);
    let trig = |f: fn(f64) -> f64| -> Result<Value> {
        arity(name, args, 1, 1)?;
        num_fn(name, a0, f)
    };
    Ok(Some(match name {
        "abs" => {
            arity(name, args, 1, 1)?;
            match a0 {
                Value::Null => Value::Null,
                Value::Int(i) => Value::Int(i.checked_abs().ok_or_else(|| Error::Runtime("integer overflow".into()))?),
                Value::Float(f) => Value::Float(f.abs()),
                o => return Err(wrong_type(name, o)),
            }
        }
        "sign" => {
            arity(name, args, 1, 1)?;
            match a0 {
                Value::Null => Value::Null,
                Value::Int(i) => Value::Int(i.signum()),
                Value::Float(f) => Value::Int(if *f > 0.0 {
                    1
                } else if *f < 0.0 {
                    -1
                } else {
                    0
                }),
                o => return Err(wrong_type(name, o)),
            }
        }
        "isnan" => {
            arity(name, args, 1, 1)?;
            match a0 {
                Value::Null => Value::Null,
                Value::Int(_) => Value::Bool(false),
                Value::Float(f) => Value::Bool(f.is_nan()),
                o => return Err(wrong_type(name, o)),
            }
        }
        "ceil" => num_fn(name, a0, f64::ceil)?,
        "floor" => num_fn(name, a0, f64::floor)?,
        "round" if args.len() > 1 => {
            arity(name, args, 2, 3)?;
            if args.iter().any(Value::is_null) {
                return Ok(Some(Value::Null));
            }
            let x = args[0].as_float().ok_or_else(|| wrong_type(name, &args[0]))?;
            let precision = int_arg(name, &args[1])?;
            let mode = match args.get(2) {
                None => RoundMode::HalfUp,
                Some(Value::String(m)) => RoundMode::parse(m)?,
                Some(o) => return Err(wrong_type(name, o)),
            };
            Value::Float(round_decimal(x, precision, mode))
        }
        "round" => num_fn(name, a0, f64::round)?,
        "sqrt" => num_fn(name, a0, f64::sqrt)?,
        "exp" => num_fn(name, a0, f64::exp)?,
        "log" => num_fn(name, a0, f64::ln)?,
        "log10" => num_fn(name, a0, f64::log10)?,
        "sin" => num_fn(name, a0, f64::sin)?,
        "cos" => num_fn(name, a0, f64::cos)?,
        "tan" => num_fn(name, a0, f64::tan)?,
        "acos" => trig(f64::acos)?,
        "asin" => trig(f64::asin)?,
        "atan" => trig(f64::atan)?,
        "cot" => trig(|x| 1.0 / x.tan())?,
        "degrees" => trig(f64::to_degrees)?,
        "radians" => trig(f64::to_radians)?,
        "haversin" => trig(|x| (1.0 - x.cos()) / 2.0)?,
        "atan2" => {
            arity(name, args, 2, 2)?;
            if args.iter().any(Value::is_null) {
                return Ok(Some(Value::Null));
            }
            let y = args[0].as_float().ok_or_else(|| wrong_type(name, &args[0]))?;
            let x = args[1].as_float().ok_or_else(|| wrong_type(name, &args[1]))?;
            Value::Float(y.atan2(x))
        }
        "pi" => Value::Float(std::f64::consts::PI),
        "e" => Value::Float(std::f64::consts::E),
        "rand" => Value::Float(next_random()),
        _ => return Ok(None),
    }))
}

thread_local! {
    static RNG: Cell<u64> = Cell::new(
        graphbuff_core::clock::unix_time().map(|d| d.as_nanos() as u64).unwrap_or(0x9E37_79B9_7F4A_7C15) | 1,
    );
}

/// xorshift64* — good enough for `rand()`, no dependency needed.
pub(super) fn next_random() -> f64 {
    RNG.with(|s| {
        let mut x = s.get();
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s.set(x);
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    })
}

/// Rounding modes of `round(x, precision, mode)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RoundMode {
    Up,
    Down,
    Ceiling,
    Floor,
    HalfUp,
    HalfDown,
    HalfEven,
}

impl RoundMode {
    fn parse(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_uppercase().as_str() {
            "UP" => Self::Up,
            "DOWN" => Self::Down,
            "CEILING" => Self::Ceiling,
            "FLOOR" => Self::Floor,
            "HALF_UP" => Self::HalfUp,
            "HALF_DOWN" => Self::HalfDown,
            "HALF_EVEN" => Self::HalfEven,
            _ => {
                return Err(Error::Runtime(format!(
                    "unknown rounding mode `{s}` (UP, DOWN, CEILING, FLOOR, HALF_UP, HALF_DOWN or HALF_EVEN)"
                )));
            }
        })
    }
}

/// Rounds `x` to `precision` decimal places, on its shortest decimal form (so
/// `round(2.675, 2)` is 2.68, as written, not 2.67 as the binary value would give).
pub(super) fn round_decimal(x: f64, precision: i64, mode: RoundMode) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let neg = x < 0.0;
    // `d.ddddde±x`: the digits, and how many of them come before the decimal point.
    let sci = format!("{:e}", x.abs());
    let (mantissa, exp) = sci.split_once('e').expect("scientific notation");
    let digits: Vec<u8> = mantissa.bytes().filter(u8::is_ascii_digit).map(|b| b - b'0').collect();
    let point = exp.parse::<i64>().expect("an exponent") + 1;
    let keep = point.saturating_add(precision);
    if keep >= digits.len() as i64 {
        return x; // nothing to round away
    }
    let k = keep.max(0) as usize;
    let rest = &digits[k..];
    // The first discarded digit (0 if the rounding position lies left of every digit).
    let first = if keep >= 0 { rest[0] } else { 0 };
    let after_first_nonzero = if keep >= 0 { rest[1..].iter().any(|&d| d != 0) } else { true };
    let nonzero = rest.iter().any(|&d| d != 0);
    let above_half = first > 5 || (first == 5 && after_first_nonzero);
    let half = first == 5 && !after_first_nonzero;
    let last_odd = k > 0 && digits[k - 1] % 2 == 1;
    let up = match mode {
        RoundMode::Up => nonzero,
        RoundMode::Down => false,
        RoundMode::Ceiling => nonzero && !neg,
        RoundMode::Floor => nonzero && neg,
        RoundMode::HalfUp => above_half || half,
        RoundMode::HalfDown => above_half,
        RoundMode::HalfEven => above_half || (half && last_odd),
    };
    let mut kept: String = digits[..k].iter().map(|d| char::from(b'0' + d)).collect();
    if kept.is_empty() {
        kept.push('0');
    }
    let mut m: u128 = kept.parse().expect("at most 17 digits");
    if up {
        m += 1;
    }
    let magnitude: f64 = format!("{m}e{}", -precision).parse().unwrap_or(0.0);
    if neg { -magnitude } else { magnitude }
}

//! String functions: `toUpper`, `replace`, `substring`, `split`, `trim`, `normalize`, …

use graphbuff_core::{Error, Result, Value};
use graphbuff_cypher::ast::IS_NORMALIZED;

use super::{arity, int_arg, str_fn, wrong_type};
use crate::unicode::{NormalForm, is_normalized, normalize};

/// String functions; `None` if `name` is not one of them.
pub(super) fn string_function(name: &str, args: &[Value]) -> Result<Option<Value>> {
    let a0 = args.first().unwrap_or(&Value::Null);
    Ok(Some(match name {
        "toupper" | "upper" => str_fn(name, a0, str::to_uppercase)?,
        "tolower" | "lower" => str_fn(name, a0, str::to_lowercase)?,
        "replace" => {
            arity(name, args, 3, 3)?;
            match (&args[0], &args[1], &args[2]) {
                (Value::String(s), Value::String(from), Value::String(to)) => Value::string(s.replace(from.as_ref(), to)),
                _ if args.iter().any(Value::is_null) => Value::Null,
                _ => return Err(Error::Type("replace() expects three strings".into())),
            }
        }
        "substring" => {
            arity(name, args, 2, 3)?;
            if args.iter().any(Value::is_null) {
                return Ok(Some(Value::Null));
            }
            let Value::String(s) = &args[0] else {
                return Err(wrong_type(name, &args[0]));
            };
            let start = int_arg(name, &args[1])?.max(0) as usize;
            let chars = s.chars().skip(start);
            Value::string(match args.get(2) {
                Some(len) => chars.take(int_arg(name, len)?.max(0) as usize).collect::<String>(),
                None => chars.collect(),
            })
        }
        "left" | "right" => {
            arity(name, args, 2, 2)?;
            if args[0].is_null() {
                return Ok(Some(Value::Null));
            }
            let Value::String(s) = &args[0] else {
                return Err(wrong_type(name, &args[0]));
            };
            let n = int_arg(name, &args[1])?.max(0) as usize;
            let count = s.chars().count();
            Value::string(if name == "left" {
                s.chars().take(n).collect::<String>()
            } else {
                s.chars().skip(count.saturating_sub(n)).collect()
            })
        }
        "split" => {
            arity(name, args, 2, 2)?;
            match (&args[0], &args[1]) {
                (Value::String(s), Value::String(d)) => {
                    Value::list(s.split(d.as_ref()).map(|p| Value::string(p.to_string())).collect())
                }
                _ if args.iter().any(Value::is_null) => Value::Null,
                _ => return Err(Error::Type("split() expects two strings".into())),
            }
        }
        "trim" | "btrim" => trim(name, args, true, true)?,
        "ltrim" => trim(name, args, true, false)?,
        "rtrim" => trim(name, args, false, true)?,
        "char_length" | "character_length" => {
            arity(name, args, 1, 1)?;
            match a0 {
                Value::Null => Value::Null,
                Value::String(s) => Value::Int(s.chars().count() as i64),
                o => return Err(wrong_type(name, o)),
            }
        }
        "normalize" | IS_NORMALIZED => {
            arity(name, args, 1, 2)?;
            let form = match args.get(1) {
                None => NormalForm::Nfc,
                Some(Value::String(f)) => NormalForm::parse(f).ok_or_else(|| {
                    Error::Runtime(format!("unknown normal form {f:?}; use NFC, NFD, NFKC or NFKD"))
                })?,
                Some(o) => return Err(wrong_type(name, o)),
            };
            match a0 {
                Value::Null => Value::Null,
                Value::String(s) if name == IS_NORMALIZED => Value::Bool(is_normalized(s, form)),
                Value::String(s) => Value::string(normalize(s, form)),
                o if name == IS_NORMALIZED => {
                    return Err(Error::Type(format!("IS NORMALIZED does not accept {}", o.type_name())));
                }
                o => return Err(wrong_type(name, o)),
            }
        }
        _ => return Ok(None),
    }))
}

/// Trims the characters of `chars` (default: whitespace) from the start and/or end.
fn trim(name: &str, args: &[Value], start: bool, end: bool) -> Result<Value> {
    arity(name, args, 1, 2)?;
    if args.iter().any(Value::is_null) {
        return Ok(Value::Null);
    }
    let Value::String(s) = &args[0] else {
        return Err(wrong_type(name, &args[0]));
    };
    let set: Option<Vec<char>> = match args.get(1) {
        None => None,
        Some(Value::String(c)) => Some(c.chars().collect()),
        Some(o) => return Err(wrong_type(name, o)),
    };
    let strip = |c: char| match &set {
        None => c.is_whitespace(),
        Some(set) => set.contains(&c),
    };
    let mut out = s.as_ref();
    if start {
        out = out.trim_start_matches(strip);
    }
    if end {
        out = out.trim_end_matches(strip);
    }
    Ok(Value::string(out.to_string()))
}

//! List functions: `size`, `head`, `last`, `tail`, `range`, `reverse`, `coalesce`, `isEmpty`.

use graphbuff_core::{Error, Result, Value};

use super::{arity, int_arg, wrong_type};

/// Most elements `range()` makes.
const MAX_RANGE: usize = 10_000_000;

/// List functions; `None` if `name` is not one of them.
pub(super) fn list_function(name: &str, args: &[Value]) -> Result<Option<Value>> {
    let a0 = args.first().unwrap_or(&Value::Null);
    Ok(Some(match name {
        "size" | "length" => {
            arity(name, args, 1, 1)?;
            match a0 {
                Value::Null => Value::Null,
                Value::List(l) => Value::Int(l.len() as i64),
                Value::String(s) => Value::Int(s.chars().count() as i64),
                Value::Path(p) => Value::Int(p.rels.len() as i64),
                Value::Series(s) if name == "size" => Value::Int(s.len() as i64),
                o => return Err(wrong_type(name, o)),
            }
        }
        "head" | "last" => {
            arity(name, args, 1, 1)?;
            match a0 {
                Value::Null => Value::Null,
                Value::List(l) => if name == "head" { l.first() } else { l.last() }.cloned().unwrap_or_default(),
                o => return Err(wrong_type(name, o)),
            }
        }
        "tail" => {
            arity(name, args, 1, 1)?;
            match a0 {
                Value::Null => Value::Null,
                Value::List(l) => Value::list(l.iter().skip(1).cloned().collect()),
                o => return Err(wrong_type(name, o)),
            }
        }
        "range" => range(name, args)?,
        "reverse" => {
            arity(name, args, 1, 1)?;
            match a0 {
                Value::Null => Value::Null,
                Value::List(l) => Value::list(l.iter().rev().cloned().collect()),
                Value::String(s) => Value::string(s.chars().rev().collect::<String>()),
                o => return Err(wrong_type(name, o)),
            }
        }
        "coalesce" => args.iter().find(|v| !v.is_null()).cloned().unwrap_or_default(),
        "isempty" => {
            arity(name, args, 1, 1)?;
            match a0 {
                Value::Null => Value::Null,
                Value::List(l) => Value::Bool(l.is_empty()),
                Value::String(s) => Value::Bool(s.is_empty()),
                Value::Map(m) => Value::Bool(m.is_empty()),
                o => return Err(wrong_type(name, o)),
            }
        }
        _ => return Ok(None),
    }))
}

/// `range(start, end, step)`: integers only, so `range(0.0, 1)` fails like `range(true, 1)`.
fn range(name: &str, args: &[Value]) -> Result<Value> {
    arity(name, args, 2, 3)?;
    if let Some(f) = args.iter().find(|a| matches!(a, Value::Float(_))) {
        return Err(wrong_type(name, f));
    }
    let start = int_arg(name, &args[0])?;
    let end = int_arg(name, &args[1])?;
    let step = args.get(2).map(|s| int_arg(name, s)).transpose()?.unwrap_or(1);
    if step == 0 {
        return Err(Error::Runtime("range() step must not be zero".into()));
    }
    let mut out = Vec::new();
    let mut i = start;
    while (step > 0 && i <= end) || (step < 0 && i >= end) {
        out.push(Value::Int(i));
        if out.len() > MAX_RANGE {
            return Err(Error::Runtime("range() would produce more than 10 million elements".into()));
        }
        i = match i.checked_add(step) {
            Some(n) => n,
            None => break,
        };
    }
    Ok(Value::list(out))
}

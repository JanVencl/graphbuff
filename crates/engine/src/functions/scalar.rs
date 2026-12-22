//! Conversions (`toInteger`, `toFloatOrNull`, `toStringList`, …) and other scalar functions:
//! `nullIf`, `valueType`, `randomUUID`, `timestamp`.

use graphbuff_core::{Result, Value};

use super::math::next_random;
use super::{arity, list_arg, wrong_type};
use crate::ops::{cypher_eq, to_plain_string};

/// Scalar functions; `None` if `name` is not one of them.
pub(super) fn scalar_function(name: &str, args: &[Value]) -> Result<Option<Value>> {
    let a0 = args.first().unwrap_or(&Value::Null);
    Ok(Some(match name {
        "tostring" | "tostringornull" | "tointeger" | "tointegerornull" | "tofloat" | "tofloatornull" | "toboolean"
        | "tobooleanornull" => {
            arity(name, args, 1, 1)?;
            let (kind, or_null) = match name.strip_suffix("ornull") {
                Some(n) => (&n[2..], true),
                None => (&name[2..], false),
            };
            if accepts(kind, a0) {
                convert(kind, a0)
            } else if or_null {
                Value::Null
            } else {
                return Err(wrong_type(name, a0));
            }
        }
        "tointegerlist" | "tofloatlist" | "tobooleanlist" | "tostringlist" => {
            arity(name, args, 1, 1)?;
            let kind = &name[2..name.len() - 4];
            match list_arg(name, a0)? {
                None => Value::Null,
                Some(l) => Value::list(l.iter().map(|v| convert(kind, v)).collect()),
            }
        }
        "nullif" => {
            arity(name, args, 2, 2)?;
            if cypher_eq(&args[0], &args[1]) == Some(true) { Value::Null } else { a0.clone() }
        }
        "valuetype" => {
            arity(name, args, 1, 1)?;
            Value::string(value_type(a0))
        }
        "randomuuid" => {
            arity(name, args, 0, 0)?;
            Value::string(random_uuid())
        }
        "timestamp" => Value::Int(graphbuff_core::clock::unix_time().map(|d| d.as_millis() as i64).unwrap_or(0)),
        _ => return Ok(None),
    }))
}

/// Whether `toInteger`, `toFloat`, `toBoolean` or `toString` (by `kind`) takes `v`; the
/// `…OrNull` forms turn the others into null.
fn accepts(kind: &str, v: &Value) -> bool {
    match v {
        Value::Null | Value::String(_) | Value::Int(_) => true,
        Value::Float(_) => kind != "boolean",
        Value::Bool(_) => kind != "float",
        Value::Temporal(_) | Value::Point(_) => kind == "string",
        _ => false,
    }
}

/// The conversion of `v` to `kind` (`integer`, `float`, `boolean` or `string`); null if it
/// has none (a string that is not a number, an infinite float to integer, …).
fn convert(kind: &str, v: &Value) -> Value {
    match (kind, v) {
        (_, Value::Null) => Value::Null,
        ("integer", Value::Int(i)) => Value::Int(*i),
        ("integer", Value::Float(f)) if f.is_finite() => Value::Int(f.trunc() as i64),
        ("integer", Value::Bool(b)) => Value::Int(*b as i64),
        ("integer", Value::String(s)) => {
            let s = s.trim();
            s.parse::<i64>()
                .map(Value::Int)
                .or_else(|_| s.parse::<f64>().map(|f| Value::Int(f.trunc() as i64)))
                .unwrap_or(Value::Null)
        }
        ("float", Value::Int(i)) => Value::Float(*i as f64),
        ("float", Value::Float(f)) => Value::Float(*f),
        ("float", Value::String(s)) => s.trim().parse::<f64>().map(Value::Float).unwrap_or(Value::Null),
        ("boolean", Value::Bool(b)) => Value::Bool(*b),
        ("boolean", Value::Int(i)) => Value::Bool(*i != 0),
        ("boolean", Value::String(s)) if s.trim().eq_ignore_ascii_case("true") => Value::Bool(true),
        ("boolean", Value::String(s)) if s.trim().eq_ignore_ascii_case("false") => Value::Bool(false),
        ("string", Value::String(_)) => v.clone(),
        ("string", v) if accepts("string", v) => Value::string(to_plain_string(v)),
        _ => Value::Null,
    }
}

/// Cypher's name for the type of `v`, as `valueType()` returns it.
fn value_type(v: &Value) -> String {
    fn base(v: &Value) -> String {
        use graphbuff_core::temporal::TemporalKind as K;
        match v {
            Value::Null => "NULL".into(),
            Value::Bool(_) => "BOOLEAN".into(),
            Value::Int(_) => "INTEGER".into(),
            Value::Float(_) => "FLOAT".into(),
            Value::String(_) => "STRING".into(),
            Value::Map(_) => "MAP".into(),
            Value::Node(_) => "NODE".into(),
            Value::Rel(_) => "RELATIONSHIP".into(),
            Value::Path(_) => "PATH".into(),
            Value::Point(_) => "POINT".into(),
            Value::Series(_) => "SERIES".into(),
            Value::Temporal(t) => match t.kind() {
                K::Date => "DATE",
                K::LocalTime => "LOCAL TIME",
                K::Time => "ZONED TIME",
                K::LocalDateTime => "LOCAL DATETIME",
                K::DateTime => "ZONED DATETIME",
                K::Duration => "DURATION",
            }
            .into(),
            Value::List(items) => {
                let mut types: Vec<String> = Vec::new();
                for t in items.iter().filter(|i| !i.is_null()).map(base) {
                    if !types.contains(&t) {
                        types.push(t);
                    }
                }
                let nullable = items.iter().any(Value::is_null);
                let inner = if items.is_empty() {
                    "NOTHING".to_string()
                } else if types.is_empty() {
                    "NULL".to_string()
                } else {
                    let suffix = if nullable { "" } else { " NOT NULL" };
                    types.iter().map(|t| format!("{t}{suffix}")).collect::<Vec<_>>().join(" | ")
                };
                format!("LIST<{inner}>")
            }
        }
    }
    match v {
        Value::Null => "NULL".into(),
        v => format!("{} NOT NULL", base(v)),
    }
}

/// A random (version 4) UUID.
fn random_uuid() -> String {
    let mut bytes = [0u8; 16];
    for chunk in bytes.chunks_mut(6) {
        let r = (next_random() * (1u64 << 48) as f64) as u64;
        for (i, b) in chunk.iter_mut().enumerate() {
            *b = (r >> (8 * i)) as u8;
        }
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!("{}-{}-{}-{}-{}", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..])
}


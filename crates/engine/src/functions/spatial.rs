//! Spatial functions: `point(…)`, `point.distance(…)` and `point.withinBBox(…)`.

use graphbuff_core::{Error, Point, Result, Value};

use super::{arity, wrong_type};

/// `point(…)`, `point.distance(…)` and `point.withinBBox(…)`; `None` if `name` is not
/// one of them.
pub(super) fn spatial_function(name: &str, args: &[Value]) -> Result<Option<Value>> {
    // A point argument: `None` for null.
    let point = |v: &Value| -> Result<Option<Point>> {
        match v {
            Value::Null => Ok(None),
            Value::Point(p) => Ok(Some(*p)),
            o => Err(wrong_type(name, o)),
        }
    };
    Ok(Some(match name {
        "point" => {
            arity(name, args, 1, 1)?;
            match &args[0] {
                Value::Null => Value::Null,
                Value::Map(m) => Point::from_map(m)?.map_or(Value::Null, Value::Point),
                o => return Err(wrong_type(name, o)),
            }
        }
        "point.distance" => {
            arity(name, args, 2, 2)?;
            match (point(&args[0])?, point(&args[1])?) {
                (Some(a), Some(b)) => a.distance(&b).map_or(Value::Null, Value::Float),
                _ => Value::Null,
            }
        }
        "point.withinbbox" => {
            arity(name, args, 3, 3)?;
            match (point(&args[0])?, point(&args[1])?, point(&args[2])?) {
                (Some(p), Some(lo), Some(hi)) => p.within_bbox(&lo, &hi).map_or(Value::Null, Value::Bool),
                _ => Value::Null,
            }
        }
        n if n.starts_with("point.") => {
            return Err(Error::Unsupported(format!("function `{name}` is not supported")));
        }
        _ => return Ok(None),
    }))
}

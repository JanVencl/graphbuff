//! Temporal constructors (`date(…)`, `duration(…)`, …) and the functions of their
//! namespaces (`datetime.fromEpoch`, `date.truncate`, `duration.between`, …).

use std::collections::BTreeMap;

use graphbuff_core::temporal::{BetweenUnit, NANOS_PER_SECOND, Temporal, TemporalKind};
use graphbuff_core::{Error, Result, Value};

use super::{arity, int_arg, wrong_type};
use crate::context::Executor;

/// The temporal kind a constructor name (`date`, `localtime`, …) makes.
pub(super) fn temporal_kind(name: &str) -> Option<TemporalKind> {
    Some(match name {
        "date" => TemporalKind::Date,
        "localtime" => TemporalKind::LocalTime,
        "time" => TemporalKind::Time,
        "localdatetime" => TemporalKind::LocalDateTime,
        "datetime" => TemporalKind::DateTime,
        "duration" => TemporalKind::Duration,
        _ => return None,
    })
}

impl Executor<'_> {
    /// Temporal constructors and functions; `None` if `name` is not one of them.
    pub(super) fn temporal_function(&self, name: &str, args: &[Value]) -> Result<Option<Value>> {
        let (base, member) = match name.split_once('.') {
            Some((b, m)) => (b, Some(m)),
            None => (name, None),
        };
        let Some(kind) = temporal_kind(base) else {
            return Ok(None);
        };
        let temporal = |v: &Value| -> Result<Option<Temporal>> {
            match v {
                Value::Null => Ok(None),
                Value::Temporal(t) => Ok(Some(*t)),
                o => Err(wrong_type(name, o)),
            }
        };
        Ok(Some(match (kind, member) {
            (TemporalKind::Duration, None) => {
                arity(name, args, 1, 1)?;
                Temporal::construct(kind, args.first(), self.statement_time())?
            }
            (_, None) => {
                arity(name, args, 0, 1)?;
                Temporal::construct(kind, args.first(), self.statement_time())?
            }
            // The current time: one clock per statement; in a time zone if one is given.
            (k, Some("statement" | "transaction" | "realtime")) if k != TemporalKind::Duration => {
                arity(name, args, 0, 1)?;
                Temporal::now_in(kind, args.first(), self.statement_time())?
            }
            (k, Some("truncate")) if k != TemporalKind::Duration => {
                arity(name, args, 2, 3)?;
                let Some(t) = temporal(&args[1])? else {
                    return Ok(Some(Value::Null));
                };
                let unit = match &args[0] {
                    Value::Null => return Ok(Some(Value::Null)),
                    Value::String(u) => u.as_str(),
                    o => return Err(wrong_type(name, o)),
                };
                let empty = BTreeMap::new();
                let fields = match args.get(2) {
                    None | Some(Value::Null) => &empty,
                    Some(Value::Map(m)) => m,
                    Some(o) => return Err(wrong_type(name, o)),
                };
                Value::Temporal(Temporal::truncate(k, unit, &t, fields)?)
            }
            (TemporalKind::DateTime, Some("fromepoch")) => {
                arity(name, args, 1, 2)?;
                if args.iter().any(Value::is_null) {
                    return Ok(Some(Value::Null));
                }
                let secs = int_arg(name, &args[0])? as i128;
                let nanos = args.get(1).map(|n| int_arg(name, n)).transpose()?.unwrap_or(0) as i128;
                Value::Temporal(Temporal::from_epoch_nanos(secs * NANOS_PER_SECOND as i128 + nanos)?)
            }
            (TemporalKind::DateTime, Some("fromepochmillis")) => {
                arity(name, args, 1, 1)?;
                if args[0].is_null() {
                    return Ok(Some(Value::Null));
                }
                let ms = int_arg(name, &args[0])? as i128;
                Value::Temporal(Temporal::from_epoch_nanos(ms * 1_000_000)?)
            }
            (TemporalKind::Duration, Some(m @ ("between" | "inmonths" | "indays" | "inseconds"))) => {
                arity(name, args, 2, 2)?;
                let (Some(a), Some(b)) = (temporal(&args[0])?, temporal(&args[1])?) else {
                    return Ok(Some(Value::Null));
                };
                let unit = match m {
                    "between" => BetweenUnit::All,
                    "inmonths" => BetweenUnit::Months,
                    "indays" => BetweenUnit::Days,
                    _ => BetweenUnit::Seconds,
                };
                Value::Temporal(Temporal::Duration(Temporal::between(&a, &b, unit)?))
            }
            _ => return Err(Error::Unsupported(format!("function `{name}` is not supported"))),
        }))
    }
}

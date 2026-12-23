//! Procedures that change the series in a property: `ts.append` and `ts.deleteRange`.
//!
//! * Both ask the store for the change ([`ProcedureContext::change_series`]), which does not
//!   read and write all of a long series.
//! * The row of a call has the numbers of points that the store gives when it makes the change.
//! * For a null entity, and null instead of points, the numbers are 0 and nothing changes.

use graphbuff_core::interrupt::Check;
use graphbuff_core::{Entity, Error, Result, Value};

use super::super::options::Options;
use super::reader::{Reader, bounds};
use super::{ROW_OPTIONS, from_columns, row_options, rows_to_series};
use crate::procedures::{ProcedureContext, ProcedureRows, SeriesChange};

/// `ts.append(entity, key, points, options)`.
pub(crate) fn append(ctx: &ProcedureContext<'_>, args: &[Value]) -> Result<ProcedureRows> {
    const NAME: &str = "ts.append";
    let [entity, key, points, options] = args else {
        unreachable!("the signature has four parameters")
    };
    let nothing = || Ok(vec![vec![Value::Int(0); 2]]);
    let property = property(NAME, entity, key)?;
    let check = || ctx.check_now();
    let points = read_points(NAME, points, options, &check, |reader| {
        // Dates and local times are those of the stored series, unless the option says more.
        if let (None, Some((entity, key))) = (reader.zone, property) {
            reader.zone = super::reader::stored_zone(ctx.store(), entity, key)?;
        }
        Ok(())
    })?;
    match (property, points) {
        (Some((entity, key)), Value::Series(points)) => {
            ctx.change_series(entity, key, SeriesChange::Append(points))?;
            Ok(Vec::new())
        }
        _ => nothing(),
    }
}

/// The points to add: a series, a list of rows, one row, or lists of times and values by
/// name. `set_up` completes the reader of the last three.
fn read_points(
    name: &'static str,
    points: &Value,
    options: &Value,
    interrupt: Check<'_>,
    set_up: impl FnOnce(&mut Reader) -> Result<()>,
) -> Result<Value> {
    let options = Options::new(name, ROW_OPTIONS, Some(options))?;
    let mut reader = Reader::new(name, &options)?;
    let (time_key, columns) = row_options(&reader, &options)?;
    match points {
        Value::Null => Ok(Value::Null),
        Value::Series(_) => match options.first_given() {
            Some(option) => Err(reader.error(format!(
                "option `{option}` is for rows and lists, and the points are a series already"
            ))),
            None => Ok(points.clone()),
        },
        Value::List(rows) => {
            set_up(&mut reader)?;
            rows_to_series(&reader, time_key, columns, rows, interrupt)
        }
        Value::Map(map) => {
            set_up(&mut reader)?;
            let Some(Value::List(times)) = map.get(time_key) else {
                let row = std::slice::from_ref(points);
                return rows_to_series(&reader, time_key, columns, row, interrupt);
            };
            let names: Vec<&str> = match columns {
                Some(columns) => columns,
                None => map
                    .keys()
                    .map(String::as_str)
                    .filter(|k| *k != time_key)
                    .collect(),
            };
            let lists = names.into_iter().map(|name| match map.get(name) {
                Some(Value::List(values)) => Ok((name, &values[..])),
                Some(o) => {
                    Err(reader.wrong_type(&format!("column `{name}`"), "a list of numbers", o))
                }
                None => Err(reader.error(format!("there is no column `{name}`"))),
            });
            let lists = lists.collect::<Result<Vec<_>>>()?;
            if lists.is_empty() {
                return Err(reader.error(format!(
                    "the points have no column, only the time key `{time_key}`"
                )));
            }
            from_columns(&reader, time_key, times, &lists, interrupt)
        }
        o => Err(reader.wrong_type("the points", "a series, a map or a list of maps", o)),
    }
}

/// `ts.deleteRange(entity, key, from, to, options)`.
pub(crate) fn delete_range(ctx: &ProcedureContext<'_>, args: &[Value]) -> Result<ProcedureRows> {
    const NAME: &str = "ts.deleteRange";
    let [entity, key, from, to, options] = args else {
        unreachable!("the signature has five parameters")
    };
    let property = property(NAME, entity, key)?;
    let (from, to) = bounds(NAME, [from, to, options], || match property {
        Some((entity, key)) => super::reader::stored_zone(ctx.store(), entity, key),
        None => Ok(None),
    })?;
    match property {
        Some((entity, key)) => {
            ctx.change_series(entity, key, SeriesChange::DeleteRange(from, to))?;
            Ok(Vec::new())
        }
        None => Ok(vec![vec![Value::Int(0)]]),
    }
}

/// The property to change; `None` for a null entity.
fn property<'v>(name: &str, entity: &Value, key: &'v Value) -> Result<Option<(Entity, &'v str)>> {
    let wrong = |what: &str, expected: &str, got: &Value| {
        Err(Error::Type(format!(
            "{name}(): {what} must be {expected}, not {}",
            got.type_name()
        )))
    };
    let Value::String(key) = key else {
        return wrong("the property key", "a string", key);
    };
    match entity {
        Value::Null => Ok(None),
        Value::Node(id) => Ok(Some((Entity::Node(*id), key))),
        Value::Rel(id) => Ok(Some((Entity::Relationship(*id), key))),
        o => wrong("the entity", "a node or a relationship", o),
    }
}

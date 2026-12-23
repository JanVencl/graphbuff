//! Functions that make one series of several.
//!
//! * They take the series as a list. A null instead of it gives null, and so does an empty one,
//!   as no series tells the columns.
//! * The new series has the time zone of those given, or the one of the option `timezone`.

use std::sync::Arc;

use graphbuff_core::interrupt::Check;
use graphbuff_core::tz::Tz;
use graphbuff_core::{Error, Overlap, Result, Series, Value};

use super::super::arity;
use super::super::options::Options;
use super::reader::zone_option;
use super::reshape::{made, named, wrong_type};

/// The series in the list `arg`, with `None` for a null among them. `None` for null.
fn list_arg<'v>(function: &str, arg: &'v Value) -> Result<Option<Vec<Option<&'v Arc<Series>>>>> {
    const EXPECTED: &str = "a list of SERIES";
    let items = match arg {
        Value::Null => return Ok(None),
        Value::List(items) => items,
        o => return Err(wrong_type(function, "the series", EXPECTED, o)),
    };
    let series = items.iter().map(|v| match v {
        Value::Null => Ok(None),
        Value::Series(s) => Ok(Some(s)),
        o => Err(Error::Type(format!(
            "{function}(): the series must be {EXPECTED}, not a list with {}",
            o.type_name()
        ))),
    });
    series.collect::<Result<_>>().map(Some)
}

/// The time zone for a series made of `series`: `chosen` if given, or else the one that all of
/// them with a zone have.
fn common_zone(function: &str, series: &[&Series], chosen: Option<Tz>) -> Result<Option<Tz>> {
    if chosen.is_some() {
        return Ok(chosen);
    }
    let mut zones = series.iter().filter_map(|s| s.zone());
    let first = zones.next();
    match zones.find(|zone| Some(*zone) != first) {
        Some(other) => Err(Error::Runtime(format!(
            "{function}(): the series have different time zones, {} and {}: option `timezone` must \
             name the one to use",
            first.map_or("", |zone| zone.name()),
            other.name()
        ))),
        None => Ok(first),
    }
}

/// `ts.merge([series, …], options)`.
pub(super) fn merge(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.merge";
    const OVERLAPS: &[(&str, Overlap)] = &[
        ("last", Overlap::Last),
        ("first", Overlap::First),
        ("sum", Overlap::Sum),
        ("avg", Overlap::Avg),
        ("min", Overlap::Min),
        ("max", Overlap::Max),
        ("error", Overlap::Error),
    ];
    arity(NAME, args, 1, 2)?;
    let options = Options::new(NAME, &["duplicates", "timezone"], args.get(1))?;
    let overlap = options.choice("duplicates", OVERLAPS)?.unwrap_or_default();
    let zone = zone_option(&options)?;
    let Some(series) = list_arg(NAME, &args[0])? else {
        return Ok(Value::Null);
    };
    // A series that is not there adds no points.
    let shared: Vec<&Arc<Series>> = series.into_iter().flatten().collect();
    let series: Vec<&Series> = shared.iter().map(|s| &***s).collect();
    let zone = common_zone(NAME, &series, zone)?;
    match shared[..] {
        [] => Ok(Value::Null),
        [one] if one.zone() == zone => Ok(Value::Series(one.clone())),
        _ => Series::merge(&series, overlap, zone, interrupt)
            .map(made)
            .map_err(|e| named(NAME, e)),
    }
}

//! Functions that make one series of several.
//!
//! * They take the series as a list. A null instead of it gives null, and so does an empty one,
//!   as no series tells the columns.
//! * The new series has the time zone of those given, or the one of the option `timezone`.

use std::collections::HashSet;
use std::sync::Arc;

use graphbuff_core::interrupt::Check;
use graphbuff_core::tz::Tz;
use graphbuff_core::{Error, Join, Overlap, Result, Series, Value};

use super::super::arity;
use super::super::options::Options;
use super::gaps::{FILLINGS, filling};
use super::reader::zone_option;
use super::reshape::{made, named, wrong_type};

/// What the option `duplicates` takes.
pub(super) const OVERLAPS: &[(&str, Overlap)] = &[
    ("last", Overlap::Last),
    ("first", Overlap::First),
    ("sum", Overlap::Sum),
    ("avg", Overlap::Avg),
    ("min", Overlap::Min),
    ("max", Overlap::Max),
    ("error", Overlap::Error),
];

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
pub(super) fn common_zone(
    function: &str,
    series: &[&Series],
    chosen: Option<Tz>,
) -> Result<Option<Tz>> {
    if chosen.is_some() {
        return Ok(chosen);
    }
    let mut zones = series.iter().filter_map(|s| s.zone());
    let first = zones.next();
    match zones.find(|zone| Some(*zone) != first) {
        Some(other) => Err(zones_differ(function, first.unwrap_or(other), other)),
        None => Ok(first),
    }
}

/// The error for series with the time zones `a` and `b`.
pub(super) fn zones_differ(function: &str, a: Tz, b: Tz) -> Error {
    Error::Runtime(format!(
        "{function}(): the series have different time zones, {} and {}: option `timezone` must \
         name the one to use",
        a.name(),
        b.name()
    ))
}

/// Fails unless the option `prefixes` has a string for each of `series` series.
pub(super) fn one_each(function: &str, prefixes: Option<&[&str]>, series: usize) -> Result<()> {
    match prefixes {
        Some(prefixes) if prefixes.len() != series => Err(Error::Runtime(format!(
            "{function}(): option `prefixes` must have one string per series, but there are {} \
             for {series}",
            prefixes.len(),
        ))),
        _ => Ok(()),
    }
}

/// The names for the columns of all `series`, with a prefix for those of each, and that of one
/// `more` column. No two may be the same.
pub(super) fn joined_names(
    function: &str,
    series: &[&Series],
    prefixes: Option<&[&str]>,
    more: Option<&str>,
) -> Result<Vec<Arc<str>>> {
    let mut names: Vec<Arc<str>> = Vec::new();
    for (i, s) in series.iter().enumerate() {
        match prefixes.map_or("", |p| p[i]) {
            "" => names.extend(s.names().iter().cloned()),
            prefix => names.extend(s.names().iter().map(|n| format!("{prefix}{n}").into())),
        }
    }
    names.extend(more.map(Arc::from));
    let mut seen = HashSet::with_capacity(names.len());
    if let Some(name) = names.iter().find(|name| !seen.insert(*name)) {
        return Err(Error::Runtime(format!(
            "{function}(): two columns would be called `{name}`: option `prefixes` takes a string \
             per series to put before its column names, such as ['', 'b_']"
        )));
    }
    Ok(names)
}

/// `ts.merge([series, …], options)`.
pub(super) fn merge(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.merge";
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

/// `ts.join([series, …], options)`.
pub(super) fn join(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.join";
    const HOW: &[(&str, Join)] = &[
        ("outer", Join::Outer),
        ("inner", Join::Inner),
        ("left", Join::Left),
    ];
    arity(NAME, args, 1, 2)?;
    let options = Options::new(NAME, &["how", "fill", "prefixes", "timezone"], args.get(1))?;
    let how = options.choice("how", HOW)?.unwrap_or_default();
    let fill = options.converted("fill", FILLINGS, filling)?;
    let prefixes = options.strings("prefixes")?;
    let zone = zone_option(&options)?;
    let Some(series) = list_arg(NAME, &args[0])? else {
        return Ok(Value::Null);
    };
    one_each(NAME, prefixes.as_deref(), series.len())?;
    // Nothing tells the columns of a series that is not there.
    let Some(shared) = series.into_iter().collect::<Option<Vec<_>>>() else {
        return Ok(Value::Null);
    };
    let series: Vec<&Series> = shared.iter().map(|s| &***s).collect();
    let zone = common_zone(NAME, &series, zone)?;

    let names = joined_names(NAME, &series, prefixes.as_deref(), None)?;
    match shared[..] {
        [] => Ok(Value::Null),
        [one] if one.zone() == zone && one.names() == names => Ok(Value::Series(one.clone())),
        _ => Series::join(&series, names, how, fill, zone, interrupt)
            .map(made)
            .map_err(|e| named(NAME, e)),
    }
}

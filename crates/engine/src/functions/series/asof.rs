//! `ts.asof`: a series beside the points of another that are nearest in time.

use graphbuff_core::interrupt::Check;
use graphbuff_core::{Asof, Result, Seek, Value};

use super::super::arity;
use super::super::options::Options;
use super::combine::{common_zone, joined_names, one_each};
use super::period::{positive, step_option};
use super::read::series_arg;
use super::reader::zone_option;
use super::reshape::{made, named};

/// `ts.asof(series, other, options)`.
pub(super) fn asof(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.asof";
    const OPTIONS: &[&str] = &[
        "direction",
        "tolerance",
        "exact",
        "age",
        "prefixes",
        "timezone",
    ];
    const DIRECTIONS: &[(&str, Seek)] = &[
        ("backward", Seek::Backward),
        ("forward", Seek::Forward),
        ("nearest", Seek::Nearest),
    ];
    arity(NAME, args, 2, 3)?;
    let options = Options::new(NAME, OPTIONS, args.get(2))?;
    let direction = options.choice("direction", DIRECTIONS)?;
    let tolerance = step_option(NAME, &options, "tolerance")?;
    if let Some(step) = &tolerance {
        positive(NAME, "option `tolerance`", step)?;
    }
    let age = options.string("age")?;
    let how = Asof {
        direction: direction.unwrap_or_default(),
        tolerance,
        exact: options.boolean("exact")?.unwrap_or(true),
        age: age.is_some(),
    };
    let prefixes = options.strings("prefixes")?;
    one_each(NAME, prefixes.as_deref(), 2)?;
    let zone = zone_option(&options)?;
    let (a, b) = (series_arg(NAME, &args[0])?, series_arg(NAME, &args[1])?);
    // Nothing tells the columns of a series that is not there.
    let (Some(a), Some(b)) = (a, b) else {
        return Ok(Value::Null);
    };
    let zone = common_zone(NAME, &[a, b], zone)?;
    let names = joined_names(NAME, &[a, b], prefixes.as_deref(), age)?;
    a.asof(b, names, &how, zone, interrupt)
        .map(made)
        .map_err(|e| named(NAME, e))
}

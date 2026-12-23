//! `ts.resample`: one point per bucket of a period.

use std::sync::Arc;

use graphbuff_core::interrupt::Check;
use graphbuff_core::{Aggregate, Borders, Error, Result, Series, Value};

use super::super::arity;
use super::super::options::Options;
use super::period::{buckets, period_arg};
use super::read::{column, series_arg};
use super::reader::zone_option;
use super::reshape::{made, named, wrong_type};

const NAME: &str = "ts.resample";

const AGGREGATES: &[(&str, Aggregate)] = &[
    ("first", Aggregate::First),
    ("last", Aggregate::Last),
    ("min", Aggregate::Min),
    ("max", Aggregate::Max),
    ("sum", Aggregate::Sum),
    ("avg", Aggregate::Avg),
    ("median", Aggregate::Median),
    ("count", Aggregate::Count),
    ("stdev", Aggregate::Stdev),
];

/// A column to make: of which one, how, and its name.
type Made = (usize, Aggregate, Arc<str>);

/// The aggregate of a column when none is given.
fn usual(name: &str) -> Aggregate {
    match name.to_lowercase().as_str() {
        "open" => Aggregate::First,
        "high" => Aggregate::Max,
        "low" => Aggregate::Min,
        "volume" => Aggregate::Sum,
        // `close` too.
        _ => Aggregate::Last,
    }
}

/// The columns that `agg` makes of column `c`: one of the same name for the name of an
/// aggregate, or for a list one each, with its name added.
fn columns_of(s: &Series, c: usize, agg: &Value) -> Result<Vec<Made>> {
    let name = &s.names()[c];
    let aggregate = |v: &Value| match v {
        Value::String(a) => {
            let known = AGGREGATES.iter().find(|(name, _)| **a == **name);
            known.copied().ok_or_else(|| {
                let names: Vec<String> = AGGREGATES
                    .iter()
                    .map(|(name, _)| format!("'{name}'"))
                    .collect();
                Error::Semantic(format!(
                    "{NAME}(): the aggregate of `{name}` must be one of {}, not '{a}'",
                    names.join(", ")
                ))
            })
        }
        o => {
            let what = format!("the aggregate of `{name}`");
            Err(wrong_type(NAME, &what, "a string or a list of strings", o))
        }
    };
    match agg {
        Value::List(list) => list
            .iter()
            .map(|v| aggregate(v).map(|(a, how)| (c, how, format!("{name}_{a}").into())))
            .collect(),
        v => Ok(vec![(c, aggregate(v)?.1, name.clone())]),
    }
}

/// The columns that the option `agg` asks for, in the order of those of `s`.
fn columns(s: &Series, agg: Option<&Value>) -> Result<Vec<Made>> {
    let all = 0..s.names().len();
    let columns: Vec<Vec<Made>> = match agg {
        None => {
            let usual = |c: usize| (c, usual(&s.names()[c]), s.names()[c].clone());
            return Ok(all.map(usual).collect());
        }
        Some(Value::Map(by_name)) => {
            let mut given = by_name
                .iter()
                .map(|(name, agg)| Ok((column(NAME, s, name)?, agg)))
                .collect::<Result<Vec<_>>>()?;
            given.sort_unstable_by_key(|&(c, _)| c);
            given
                .into_iter()
                .map(|(c, agg)| columns_of(s, c, agg))
                .collect::<Result<_>>()?
        }
        Some(agg) => all.map(|c| columns_of(s, c, agg)).collect::<Result<_>>()?,
    };
    Ok(columns.into_iter().flatten().collect())
}

/// `ts.resample(series, period, options)`.
pub(super) fn resample(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const SIDES: &[(&str, bool)] = &[("start", false), ("end", true)];
    const OPTIONS: &[&str] = &["agg", "timezone", "offset", "label", "closed", "partial"];
    arity(NAME, args, 2, 3)?;
    let options = Options::new(NAME, OPTIONS, args.get(2))?;
    let borders = Borders {
        label_end: options.choice("label", SIDES)?.unwrap_or_default(),
        closed_end: options.choice("closed", SIDES)?.unwrap_or_default(),
        whole: !options.boolean("partial")?.unwrap_or(true),
    };
    let zone = zone_option(&options)?;
    let series = series_arg(NAME, &args[0])?;
    let Some(period) = period_arg(NAME, &args[1])? else {
        return Ok(Value::Null);
    };
    let zone = zone.or(series.and_then(|s| s.zone()));
    let buckets = buckets(NAME, &options, period, zone.into())?;
    let Some(s) = series else {
        return Ok(Value::Null);
    };
    let columns = columns(s, options.get("agg"))?;
    s.resample(buckets, columns, borders, zone, interrupt)
        .map(made)
        .map_err(|e| named(NAME, e))
}

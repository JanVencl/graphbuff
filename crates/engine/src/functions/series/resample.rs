//! `ts.resample` and `ts.ohlc`: one point per bucket of a period.
//!
//! `agg` arguments, which tell what to make of columns, are read here for other functions too.

use std::sync::Arc;

use graphbuff_core::interrupt::Check;
use graphbuff_core::{Aggregate, Borders, Error, Result, Series, Value};

use super::super::arity;
use super::super::options::Options;
use super::period::{buckets, period_arg};
use super::read::{column, series_arg};
use super::reader::zone_option;
use super::reshape::{made, named, wrong_type};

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

/// The choices of the options `label` and `closed`: whether it is the end of a bucket.
pub(super) const SIDES: &[(&str, bool)] = &[("start", false), ("end", true)];

/// A column to make: of which one, how, and its name.
pub(super) type Made = (usize, Aggregate, Arc<str>);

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
fn columns_of(function: &str, s: &Series, c: usize, agg: &Value) -> Result<Vec<Made>> {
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
                    "{function}(): the aggregate of `{name}` must be one of {}, not '{a}'",
                    names.join(", ")
                ))
            })
        }
        o => {
            let what = format!("the aggregate of `{name}`");
            Err(wrong_type(
                function,
                &what,
                "a string or a list of strings",
                o,
            ))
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

/// The columns that `agg` asks for, in the order of those of `s`: a map with the aggregates of
/// some columns, or those for all.
pub(super) fn agg_columns(function: &str, s: &Series, agg: &Value) -> Result<Vec<Made>> {
    let columns: Vec<Vec<Made>> = match agg {
        Value::Map(by_name) => {
            let mut given = by_name
                .iter()
                .map(|(name, agg)| Ok((column(function, s, name)?, agg)))
                .collect::<Result<Vec<_>>>()?;
            given.sort_unstable_by_key(|&(c, _)| c);
            given
                .into_iter()
                .map(|(c, agg)| columns_of(function, s, c, agg))
                .collect::<Result<_>>()?
        }
        agg => (0..s.names().len())
            .map(|c| columns_of(function, s, c, agg))
            .collect::<Result<_>>()?,
    };
    Ok(columns.into_iter().flatten().collect())
}

/// The columns that the option `agg` asks for, or without it one each, made as usual for its
/// name.
pub(super) fn agg_option(function: &str, s: &Series, agg: Option<&Value>) -> Result<Vec<Made>> {
    match agg {
        Some(agg) => agg_columns(function, s, agg),
        None => {
            let usual = |(c, name): (usize, &Arc<str>)| (c, usual(name), name.clone());
            Ok(s.names().iter().enumerate().map(usual).collect())
        }
    }
}

/// `ts.resample(series, period, options)`.
pub(super) fn resample(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.resample";
    const OPTIONS: &[&str] = &["agg", "timezone", "offset", "label", "closed", "partial"];
    arity(NAME, args, 2, 3)?;
    let options = Options::new(NAME, OPTIONS, args.get(2))?;
    let columns = |s: &Series| agg_option(NAME, s, options.get("agg"));
    points(NAME, args, &options, columns, interrupt)
}

/// `ts.ohlc(series, period, options)`.
pub(super) fn ohlc(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.ohlc";
    const OPTIONS: &[&str] = &[
        "price", "volume", "timezone", "offset", "label", "closed", "partial",
    ];
    arity(NAME, args, 2, 3)?;
    let options = Options::new(NAME, OPTIONS, args.get(2))?;
    let given = (options.string("price")?, options.string("volume")?);
    let columns = |s: &Series| {
        let (price, volume) = price_and_volume(NAME, s, given)?;
        let bars = [
            ("open", Aggregate::First),
            ("high", Aggregate::Max),
            ("low", Aggregate::Min),
            ("close", Aggregate::Last),
        ];
        let bars = bars.map(|(name, how)| (price, how, name.into()));
        let volume = volume.map(|c| (c, Aggregate::Sum, "volume".into()));
        Ok(bars.into_iter().chain(volume).collect())
    };
    points(NAME, args, &options, columns, interrupt)
}

/// The columns with prices and volumes, if there are volumes: those with the names `given`, or
/// else those called so, in any case. A single column besides volumes has the prices.
fn price_and_volume(
    function: &str,
    s: &Series,
    given: (Option<&str>, Option<&str>),
) -> Result<(usize, Option<usize>)> {
    let unclear = |option: &str, columns: &[usize]| {
        let names: Vec<String> = columns
            .iter()
            .map(|&c| format!("`{}`", s.names()[c]))
            .collect();
        Err(Error::Runtime(format!(
            "{function}(): option `{option}` must name the column with the {option}s, as it could \
             be any of {}",
            names.join(", ")
        )))
    };
    let called = |name: &str| -> Vec<usize> {
        let all = 0..s.names().len();
        all.filter(|&c| s.names()[c].to_lowercase() == name)
            .collect()
    };
    let price = given.0.map(|name| column(function, s, name)).transpose()?;
    let volume = match given.1 {
        Some(name) => Some(column(function, s, name)?),
        None => match called("volume")[..] {
            [] => None,
            [c] => (price != Some(c)).then_some(c),
            ref several => return unclear("volume", several),
        },
    };
    let price = match (price, &called("price")[..]) {
        (Some(c), _) | (None, &[c]) => c,
        (None, []) => {
            let others = (0..s.names().len()).filter(|&c| Some(c) != volume);
            match others.collect::<Vec<_>>()[..] {
                [c] => c,
                [] => return unclear("price", &volume.into_iter().collect::<Vec<_>>()),
                ref several => return unclear("price", several),
            }
        }
        (None, several) => return unclear("price", several),
    };
    Ok((price, volume))
}

/// The options `label` and `closed`.
pub(super) fn sides(options: &Options<'_>) -> Result<Borders> {
    Ok(Borders {
        label_end: options.choice("label", SIDES)?.unwrap_or_default(),
        closed_end: options.choice("closed", SIDES)?.unwrap_or_default(),
        whole: false,
    })
}

/// The series that `function` gives for its arguments `(series, period, options)`, with the
/// columns that `columns` tells.
fn points(
    function: &'static str,
    args: &[Value],
    options: &Options<'_>,
    columns: impl Fn(&Series) -> Result<Vec<Made>>,
    interrupt: Check<'_>,
) -> Result<Value> {
    let borders = Borders {
        whole: !options.boolean("partial")?.unwrap_or(true),
        ..sides(options)?
    };
    let zone = zone_option(options)?;
    let series = series_arg(function, &args[0])?;
    let Some(period) = period_arg(function, &args[1])? else {
        return Ok(Value::Null);
    };
    let zone = zone.or(series.and_then(|s| s.zone()));
    let buckets = buckets(function, options, period, zone.into())?;
    let Some(s) = series else {
        return Ok(Value::Null);
    };
    s.resample(buckets, columns(s)?, borders, zone, interrupt)
        .map(made)
        .map_err(|e| named(function, e))
}

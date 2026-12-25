//! `ts.periodToDate` and `ts.samePeriod`: a series beside its own periods.

use graphbuff_core::interrupt::Check;
use graphbuff_core::{Result, Value};

use super::super::arity;
use super::super::options::Options;
use super::period::{buckets, period_arg, positive, step_arg, step_option};
use super::read::series_arg;
use super::reader::zone_option;
use super::resample::{SIDES, agg_option};
use super::reshape::{made, named};

/// `ts.periodToDate(series, period, options)`.
pub(super) fn period_to_date(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.periodToDate";
    arity(NAME, args, 2, 3)?;
    let options = Options::new(NAME, &["agg", "timezone", "offset", "closed"], args.get(2))?;
    let closed_end = options.choice("closed", SIDES)?.unwrap_or_default();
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
    let columns = agg_option(NAME, s, options.get("agg"))?;
    s.period_to_date(buckets, columns, closed_end, zone, interrupt)
        .map(made)
        .map_err(|e| named(NAME, e))
}

/// `ts.samePeriod(series, period, options)`.
pub(super) fn same_period(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.samePeriod";
    arity(NAME, args, 2, 3)?;
    let options = Options::new(NAME, &["tolerance", "timezone"], args.get(2))?;
    let tolerance = step_option(NAME, &options, "tolerance")?;
    if let Some(step) = &tolerance {
        positive(NAME, "option `tolerance`", step)?;
    }
    let zone = zone_option(&options)?;
    let series = series_arg(NAME, &args[0])?;
    let Some(step) = step_arg(NAME, "the period", &args[1])? else {
        return Ok(Value::Null);
    };
    positive(NAME, "the period", &step)?;
    let Some(s) = series else {
        return Ok(Value::Null);
    };
    s.same_period(step, tolerance, zone.or(s.zone()), interrupt)
        .map(made)
        .map_err(|e| named(NAME, e))
}

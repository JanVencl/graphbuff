//! `ts.asFreq`, which gives a series a point at every step of a period, and `ts.inferPeriod`.

use graphbuff_core::interrupt::Check;
use graphbuff_core::period::Buckets;
use graphbuff_core::{Error, Result, Value};

use super::super::arity;
use super::super::options::Options;
use super::gaps::{FILLINGS, filling};
use super::period::{buckets, period_arg};
use super::read::series_arg;
use super::reader::{Reader, zone_option};
use super::reshape::{made, named};

/// `ts.asFreq(series, period, options)`.
pub(super) fn as_freq(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.asFreq";
    const OPTIONS: &[&str] = &["fill", "limit", "from", "to", "timezone", "offset", "unit"];
    arity(NAME, args, 2, 3)?;
    let options = Options::new(NAME, OPTIONS, args.get(2))?;
    let fill = options.converted("fill", FILLINGS, filling)?;
    let limit = options.positive("limit")?;
    if fill.is_none() && limit.is_some() {
        return Err(Error::Semantic(format!(
            "{NAME}(): option `limit` needs option `fill`"
        )));
    }
    let fill = fill.map(|fill| (fill, limit.unwrap_or(usize::MAX)));
    let zone = zone_option(&options)?;
    let series = series_arg(NAME, &args[0])?;
    let zone = zone.or(series.and_then(|s| s.zone()));
    let reader = Reader::for_times(NAME, &options, zone)?;
    let time = |name: &str| {
        let time = options.get(name);
        time.map(|v| reader.time(v, || name.to_string()))
            .transpose()
    };
    let ends = (time("from")?, time("to")?);
    let Some(period) = period_arg(NAME, &args[1])? else {
        return Ok(Value::Null);
    };
    let usual = buckets(NAME, &options, period, zone.into())?;
    let Some(s) = series else {
        return Ok(Value::Null);
    };
    // Without steps that have all points, the usual ones tell which point is not on them.
    let found: Option<Buckets> = match options.get("offset") {
        Some(_) => None,
        None => s.steps(period, zone.into(), interrupt)?,
    };
    s.as_freq(found.unwrap_or(usual), ends, fill, zone, interrupt)
        .map(made)
        .map_err(|e| named(NAME, e))
}

/// `ts.inferPeriod(series)`.
pub(super) fn infer_period(args: &[Value], interrupt: Check<'_>) -> Result<Value> {
    const NAME: &str = "ts.inferPeriod";
    arity(NAME, args, 1, 1)?;
    let Some(s) = series_arg(NAME, &args[0])? else {
        return Ok(Value::Null);
    };
    let period = s.period(interrupt)?;
    Ok(period.map_or(Value::Null, |p| Value::from(p.to_string().as_str())))
}

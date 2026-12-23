//! `ts.mergeAll`, `ts.sumAll` and `ts.avgAll`: the aggregates that make one series of those in
//! many rows.
//!
//! * A row without a series is skipped, and a group without any gives null.
//! * The options must be the same in all rows of a group.
//! * Only a running result is kept, not the series ([`Gather`]).

use graphbuff_core::interrupt::check;
use graphbuff_core::tz::Tz;
use graphbuff_core::{Error, Gather, Gathering, Missing, Result, Value};

use super::super::options::Options;
use super::combine::{OVERLAPS, zones_differ};
use super::read::series_arg;
use super::reader::zone_option;
use super::reshape::{made, named};

const MISSING: &[(&str, Missing)] = &[
    ("gap", Missing::Gap),
    ("drop", Missing::Drop),
    ("previous", Missing::Previous),
    ("skip", Missing::Skip),
];

/// One of the aggregates.
#[derive(Clone, Copy)]
pub(crate) enum GatherKind {
    Merge,
    Sum,
    Avg,
}

impl GatherKind {
    fn name(self) -> &'static str {
        match self {
            GatherKind::Merge => "ts.mergeAll",
            GatherKind::Sum => "ts.sumAll",
            GatherKind::Avg => "ts.avgAll",
        }
    }
}

/// The running result of one group.
pub(crate) struct Gatherer {
    kind: GatherKind,
    /// The options of the first row, and what they say.
    options: Option<(Value, Gather, Option<Tz>)>,
    /// The time zone of the series that have one.
    zone: Option<Tz>,
}

impl Gatherer {
    pub fn new(kind: GatherKind) -> Gatherer {
        Gatherer {
            kind,
            options: None,
            zone: None,
        }
    }

    /// Adds the row with the arguments `series` and `options`.
    pub fn add(&mut self, series: &Value, options: &Value) -> Result<()> {
        let name = self.kind.name();
        let (_, gather, chosen) = match &mut self.options {
            Some(read) if read.0 == *options => read,
            Some(_) => {
                return Err(Error::Runtime(format!(
                    "{name}(): the options must be the same in all rows of a group"
                )));
            }
            first => {
                let (gathering, zone) = read_options(self.kind, options)?;
                first.insert((options.clone(), Gather::new(gathering), zone))
            }
        };
        let Some(s) = series_arg(name, series)? else {
            return Ok(());
        };
        if let (Some(zone), None) = (s.zone(), *chosen)
            && zone != *self.zone.get_or_insert(zone)
        {
            return Err(zones_differ(name, self.zone.unwrap_or(zone), zone));
        }
        gather.add(s, &check).map_err(|e| named(name, e))
    }

    pub fn finish(self) -> Result<Value> {
        let Some((_, gather, chosen)) = self.options else {
            return Ok(Value::Null);
        };
        let series = gather.finish(chosen.or(self.zone), &check);
        let series = series.map_err(|e| named(self.kind.name(), e))?;
        Ok(series.map_or(Value::Null, made))
    }
}

fn read_options(kind: GatherKind, options: &Value) -> Result<(Gathering, Option<Tz>)> {
    let name = kind.name();
    let missing = |make: fn(Missing) -> Gathering| {
        let options = Options::new(name, &["missing", "timezone"], Some(options))?;
        let missing = options.choice("missing", MISSING)?.unwrap_or_default();
        Ok((make(missing), zone_option(&options)?))
    };
    match kind {
        GatherKind::Merge => {
            let options = Options::new(name, &["duplicates", "timezone"], Some(options))?;
            let overlap = options.choice("duplicates", OVERLAPS)?.unwrap_or_default();
            Ok((Gathering::Merge(overlap), zone_option(&options)?))
        }
        GatherKind::Sum => missing(Gathering::Sum),
        GatherKind::Avg => missing(Gathering::Avg),
    }
}

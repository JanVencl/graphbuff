//! `algo.correlate`, `algo.correlate.stats` and `algo.correlate.write`: pairs of nodes whose
//! time series move together, from [`graphbuff_core::correlation`].
//!
//! * The series are read one after the other, only the part inside the window. What is kept is
//!   one column, with one value per period if there is one.
//! * The stream form yields each pair once: by `node1` in node-id order, then the highest
//!   correlation first, then by `node2`.
//! * The write form leaves one relationship per pair. It updates those that an earlier call made
//!   and deletes those of pairs that are no longer found.

use std::collections::{BTreeMap, HashMap};

use graphbuff_core::clock::Instant;
use graphbuff_core::correlation::{Compare, Correlate, Correlated, Tracks};
use graphbuff_core::period::{Before, Buckets, Period, parse_step};
use graphbuff_core::temporal::{Duration, Temporal};
use graphbuff_core::{
    Aggregate, Borders, Direction, Entity, Error, NodeId, Outline, RelId, Result, Series,
    SeriesOutline, Tz, Value,
};

use super::modes::{self, millis, write_config};
use super::{
    AlgoConfig, ProcedureContext, ProcedureRows, ProcedureSignature, ProcedureType, Procedures,
};

const NAME: &str = "algo.correlate";

/// The columns of the stats form before `computeMillis`.
const SUMMARY: [&str; 4] = [
    "nodesCompared",
    "nodePairsConsidered",
    "correlatedPairs",
    "correlationDistribution",
];

const SETTINGS: &str = "column, period, window, timezone, values ('pctChange', 'logReturn', 'diff' or 'level'), \
                        minPoints (10), minCorrelation (0), topK (10)";

fn bad<T>(m: impl std::fmt::Display) -> Result<T> {
    Err(Error::Semantic(format!("{NAME}: {m}")))
}

/// Registers `algo.correlate`, `algo.correlate.stats` and `algo.correlate.write`.
pub(super) fn register(p: &mut Procedures) {
    let signature = |form: &str, outputs: &[&str]| {
        ProcedureSignature::new(
            &format!("{NAME}{form}"),
            ["label", "key"],
            outputs.iter().copied(),
        )
        .optional("config", Value::map(BTreeMap::new()))
        .input_types([
            ProcedureType::String,
            ProcedureType::String,
            ProcedureType::Map,
        ])
    };
    let stream = signature("", &["node1", "node2", "correlation", "points"]).description(&format!(
        "Pairs of the nodes with a label whose time series in property key move together: Pearson's correlation of \
         their changes (values) between the times that both have. Each pair once, if it is among the topK highest of \
         either node and at least minCorrelation. Config: {SETTINGS}."
    ));
    let stats_columns = [&SUMMARY[..], &["computeMillis"]].concat();
    let stats = signature(".stats", &stats_columns).description(&format!(
        "The summary of {NAME} without changing the graph: {}, and computeMillis. Config as {NAME}.",
        SUMMARY.join(", ")
    ));
    let write_columns = [
        &stats_columns[..],
        &[
            "writeMillis",
            "relationshipsWritten",
            "relationshipsDeleted",
        ],
    ]
    .concat();
    let write = signature(".write", &write_columns).writes().description(&format!(
        "Runs {NAME} and leaves one relationship of type writeRelationshipType (required) per pair, with the \
         correlation in property writeProperty (required). Those between nodes with the label that have the property \
         are updated, or deleted if the pair is not found. Yields the columns of {NAME}.stats, writeMillis, \
         relationshipsWritten and relationshipsDeleted. Config as {NAME}, with writeRelationshipType and writeProperty."
    ));
    p.register(stream, |ctx, args| {
        let found = compute(ctx, &args[0], &args[1], &args[2])?;
        let row = |p: &Correlated| {
            let (a, b) = found.nodes(p);
            vec![
                Value::Node(a),
                Value::Node(b),
                Value::Float(p.correlation),
                Value::Int(p.points as i64),
            ]
        };
        Ok(found.pairs.iter().map(row).collect())
    })
    .expect("built-in procedures are valid");
    p.register(stats, |ctx, args| {
        let started = Instant::now();
        let found = compute(ctx, &args[0], &args[1], &args[2])?;
        let mut row = found.summary();
        row.push(millis(started));
        Ok(vec![row])
    })
    .expect("built-in procedures are valid");
    p.register(write, write_form)
        .expect("built-in procedures are valid");
}

fn write_form(ctx: &ProcedureContext<'_>, args: &[Value]) -> Result<ProcedureRows> {
    let (config, [rel_type, property]) =
        write_config(NAME, &args[2], ["writeRelationshipType", "writeProperty"])?;
    let started = Instant::now();
    let found = compute(ctx, &args[0], &args[1], &config)?;
    let mut row = found.summary();
    row.push(millis(started));

    let started = Instant::now();
    let mut old = existing(
        ctx,
        args[0].as_str().unwrap_or_default(),
        &rel_type,
        &property,
    )?;
    let mut deleted = Vec::new();
    for p in &found.pairs {
        let (a, b) = found.nodes(p);
        let value = Value::Float(p.correlation);
        let same = old.remove(&(a, b)).unwrap_or_default();
        match &same[..] {
            [first, others @ ..] => {
                ctx.set_property(&Value::Rel(*first), &property, value)?;
                deleted.extend(others);
            }
            [] => {
                let props = BTreeMap::from([(property.clone(), value)]);
                ctx.create_relationship(a, b, &rel_type, props)?;
            }
        }
    }
    deleted.extend(old.into_values().flatten());
    deleted.sort_unstable();
    for &rel in &deleted {
        ctx.delete_relationship(rel)?;
    }
    ctx.check_now()?;
    row.extend([
        millis(started),
        Value::Int(found.pairs.len() as i64),
        Value::Int(deleted.len() as i64),
    ]);
    Ok(vec![row])
}

/// The relationships of `rel_type` with the property `property` between two nodes with `label`,
/// by these, the lower one first. Those with a value that is no number are not from here.
fn existing(
    ctx: &ProcedureContext<'_>,
    label: &str,
    rel_type: &str,
    property: &str,
) -> Result<HashMap<(NodeId, NodeId), Vec<RelId>>> {
    let store = ctx.store();
    let types = [rel_type.to_string()];
    let mut found: HashMap<_, Vec<RelId>> = HashMap::new();
    if store.relationship_type_count(rel_type) == 0 {
        return Ok(found);
    }
    for node in store.nodes_with_label(label) {
        let node = node?;
        ctx.check_interrupt()?;
        for step in store.expand(node, Direction::Outgoing, &types) {
            let step = step?;
            let value = store.relationship_property(step.rel, property)?;
            if matches!(value, Some(Value::Int(_) | Value::Float(_)))
                && step.other != node
                && store.node_has_label(step.other, label)?
            {
                let pair = (node.min(step.other), node.max(step.other));
                found.entry(pair).or_default().push(step.rel);
            }
        }
    }
    for rels in found.values_mut() {
        rels.sort_unstable();
    }
    Ok(found)
}

struct Found {
    /// The nodes that have a series, in order.
    nodes: Vec<NodeId>,
    pairs: Vec<Correlated>,
}

impl Found {
    fn nodes(&self, p: &Correlated) -> (NodeId, NodeId) {
        (self.nodes[p.pair.0 as usize], self.nodes[p.pair.1 as usize])
    }

    /// The stats columns before `computeMillis`.
    fn summary(&self) -> Vec<Value> {
        let n = self.nodes.len() as i64;
        let correlations: Vec<f64> = self.pairs.iter().map(|p| p.correlation).collect();
        vec![
            Value::Int(n),
            Value::Int(n * (n - 1).max(0) / 2),
            Value::Int(self.pairs.len() as i64),
            modes::value_distribution(&correlations),
        ]
    }
}

/// The step in setting `key`, if it is given.
fn step(cfg: &AlgoConfig, key: &str) -> Result<Option<Duration>> {
    let step = match cfg.get(key) {
        Value::Null => return Ok(None),
        Value::String(text) => {
            parse_step(text).or_else(|e| bad(format!("`{key}`: {}", said(e))))?
        }
        Value::Temporal(Temporal::Duration(d)) => *d,
        o => {
            let got = o.type_name();
            return bad(format!(
                "`{key}` must be a period such as '1d', or a duration, not {got}"
            ));
        }
    };
    let clock = i128::from(step.seconds) * 1_000_000_000 + i128::from(step.nanos);
    let parts = [step.months.into(), step.days.into(), clock];
    if parts.iter().any(|&p| p < 0) || parts == [0; 3] {
        return bad(format!(
            "`{key}` must be longer than zero, without a negative part"
        ));
    }
    Ok(Some(step))
}

/// The message of an error, without its kind.
fn said(e: Error) -> String {
    match e {
        Error::Runtime(m) => m,
        e => e.to_string(),
    }
}

/// What of each series is compared.
struct Selection {
    column: Option<String>,
    period: Option<Period>,
    window: Option<Duration>,
    zone: Option<Tz>,
}

fn compute(
    ctx: &ProcedureContext<'_>,
    label: &Value,
    key: &Value,
    config: &Value,
) -> Result<Found> {
    let cfg = AlgoConfig::parse_with(
        NAME,
        config,
        &[
            ("column", ProcedureType::String, Value::Null),
            ("period", ProcedureType::Any, Value::Null),
            ("window", ProcedureType::Any, Value::Null),
            ("timezone", ProcedureType::String, Value::Null),
            ("values", ProcedureType::String, "pctChange".into()),
            ("minPoints", ProcedureType::Integer, Value::Int(10)),
            ("minCorrelation", ProcedureType::Float, Value::Float(0.0)),
            ("topK", ProcedureType::Integer, Value::Int(10)),
        ],
        &[],
    )?;
    let (Some(label), Some(key)) = (label.as_str(), key.as_str()) else {
        return bad("the label and the property key are required");
    };
    let compare = match cfg.get("values").as_str().unwrap_or_default() {
        "pctChange" => Compare::PctChange,
        "logReturn" => Compare::LogReturn,
        "diff" => Compare::Diff,
        "level" => Compare::Level,
        o => {
            return bad(format!(
                "`values` must be 'pctChange', 'logReturn', 'diff' or 'level', not '{o}'"
            ));
        }
    };
    let (min_points, top_k) = (cfg.int("minPoints"), cfg.int("topK"));
    if min_points < 2 {
        return bad(format!("`minPoints` must be at least 2, not {min_points}"));
    }
    if top_k < 1 {
        return bad(format!("`topK` must be at least 1, not {top_k}"));
    }
    let min_correlation = cfg.float("minCorrelation");
    if !(-1.0..=1.0).contains(&min_correlation) {
        return bad(format!(
            "`minCorrelation` must be from -1 to 1, not {min_correlation}"
        ));
    }
    let zone = match cfg.get("timezone").as_str() {
        None => None,
        Some(name) => match Tz::find(name) {
            Some(zone) => Some(zone),
            None => return bad(format!("`timezone` '{name}' is not a known time zone")),
        },
    };
    let period = step(&cfg, "period")?.map(|d| Period::of(&d)).transpose();
    let mut selection = Selection {
        column: cfg.get("column").as_str().map(str::to_string),
        period: period.or_else(|e| bad(format!("`period`: {}", said(e))))?,
        window: step(&cfg, "window")?,
        zone,
    };

    let series = outlines(ctx, label, key)?;
    if selection.zone.is_none() && (selection.period.is_some() || selection.window.is_some()) {
        let mut zones = series.iter().filter_map(|(_, s)| s.zone);
        selection.zone = zones.next();
        if let Some(other) = zones.find(|z| Some(*z) != selection.zone) {
            let first = selection.zone.unwrap_or(other);
            return bad(format!(
                "the series have different time zones, such as {} and {}: choose one with `timezone`",
                first.name(),
                other.name()
            ));
        }
    }
    let tracks = tracks(ctx, key, &series, &selection)?;
    let how = Correlate {
        compare,
        min_points: usize::try_from(min_points).unwrap_or(usize::MAX),
        min_correlation,
        top_k: usize::try_from(top_k).unwrap_or(usize::MAX),
    };
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    Ok(Found {
        pairs: tracks.correlate(&how, threads, &|| ctx.check_now())?,
        nodes: series.into_iter().map(|(node, _)| node).collect(),
    })
}

/// The nodes with `label` that have the property `key`, and what their series are.
fn outlines(
    ctx: &ProcedureContext<'_>,
    label: &str,
    key: &str,
) -> Result<Vec<(NodeId, SeriesOutline)>> {
    let mut found = Vec::new();
    for node in ctx.store().nodes_with_label(label) {
        let node = node?;
        ctx.check_interrupt()?;
        match ctx.store().outlines(Entity::Node(node))?.remove(key) {
            None => {}
            Some(Outline::Series(s)) => found.push((node, s)),
            Some(Outline::Value(v)) => {
                return Err(Error::Type(format!(
                    "{NAME}: `{key}` of node {} is {}, not a time series",
                    node.0,
                    v.type_name()
                )));
            }
        }
    }
    found.sort_unstable_by_key(|(node, _)| *node);
    Ok(found)
}

/// The values to compare, read from one series after the other.
fn tracks(
    ctx: &ProcedureContext<'_>,
    key: &str,
    series: &[(NodeId, SeriesOutline)],
    selection: &Selection,
) -> Result<Tracks> {
    let last = series.iter().filter_map(|(_, s)| s.ends).map(|e| e.1).max();
    // The window ends with the last point of all, and starts after the time so long before.
    let from = selection.window.zip(last).and_then(|(window, last)| {
        let before = Before::window(window, selection.zone).of(last);
        i64::try_from(before + 1).ok()
    });
    let mut tracks = Tracks::default();
    for (node, outline) in series {
        ctx.check_now()?;
        let c = column(*node, key, outline, selection.column.as_deref())?;
        let part = ctx
            .store()
            .series_range(Entity::Node(*node), key, from, None)?;
        let (times, values) = match part {
            Some(part) => values(&part, c, selection, &|| ctx.check_now())?,
            None => Default::default(),
        };
        tracks.push(times, values);
    }
    Ok(tracks)
}

/// The column to compare: the one named, or else the only one, or the one called close.
fn column(node: NodeId, key: &str, s: &SeriesOutline, name: Option<&str>) -> Result<usize> {
    let names = || {
        let names: Vec<String> = s.names.iter().map(|n| format!("`{n}`")).collect();
        names.join(", ")
    };
    let place = |is: &dyn Fn(&str) -> bool| s.names.iter().position(|n| is(n));
    if let Some(name) = name {
        return place(&|n| n == name).map_or_else(
            || {
                bad(format!(
                    "`{key}` of node {} has no column `{name}`, only {}",
                    node.0,
                    names()
                ))
            },
            Ok,
        );
    }
    if s.names.len() == 1 {
        return Ok(0);
    }
    place(&|n| n.eq_ignore_ascii_case("close")).map_or_else(
        || {
            bad(format!(
                "`column` must name one of the columns of `{key}`, as node {} has {}",
                node.0,
                names()
            ))
        },
        Ok,
    )
}

/// The values of column `c`, one per period if there is one, without gaps, and their times.
fn values(
    s: &Series,
    c: usize,
    selection: &Selection,
    check: graphbuff_core::interrupt::Check<'_>,
) -> Result<(Vec<i64>, Vec<f64>)> {
    let made;
    let (s, c) = match selection.period {
        None => (s, c),
        Some(period) => {
            let buckets = Buckets::new(period, selection.zone.into());
            let columns = vec![(c, Aggregate::Last, s.names()[c].clone())];
            let borders = Borders::default();
            made = s
                .resample(buckets, columns, borders, selection.zone, check)
                .or_else(|e| match e {
                    Error::Runtime(m) => bad(m),
                    e => Err(e),
                })?;
            (&made, 0)
        }
    };
    let (mut times, mut values) = (Vec::new(), Vec::new());
    for chunk in s.chunks() {
        check()?;
        for (&time, &value) in chunk.times().iter().zip(chunk.column(c)) {
            if value.is_finite() {
                times.push(time);
                values.push(value);
            }
        }
    }
    times.shrink_to_fit();
    values.shrink_to_fit();
    Ok((times, values))
}

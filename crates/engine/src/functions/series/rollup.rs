//! Rollups: the series that `ts.resample` makes of others, kept up to date.
//!
//! * A rollup is for the series in one property of all nodes with a label. It keeps the
//!   resampled one in another property of the same node.
//! * It is defined by a node with the label [`LABEL`]. So definitions are saved, rolled back and
//!   backed up as all data. `ts.createRollup` and `ts.dropRollup` create and delete these nodes.
//! * While a statement runs, [`Rollups`] notes what it changes. At the end of the statement
//!   [`Executor::update_rollups`] makes the buckets anew that have such points, in the same
//!   transaction. A new or changed definition makes all of its series anew.

use std::collections::BTreeMap;

use graphbuff_core::interrupt::Check;
use graphbuff_core::period::{Buckets, Period};
use graphbuff_core::{
    Borders, Entity, Error, GraphStore, NodeId, Outline, Result, Series, SeriesBuilder, Tz, Value,
};

use super::super::options::Options;
use super::period::{buckets, period_arg};
use super::reader::zone_option;
use super::resample::{agg_columns, agg_option, sides};
use crate::context::Executor;
use crate::procedures::{ProcedureContext, ProcedureRows, SeriesChange};

/// The label of the nodes that define rollups.
const LABEL: &str = "TsRollup";

/// The properties of such a node: the label, the property with the series, that with the
/// resampled one, and the period. The options have the names that they have as arguments.
const NODE_LABEL: &str = "nodeLabel";
const SOURCE: &str = "source";
const TARGET: &str = "target";
const PERIOD: &str = "period";
const OPTIONS: &[&str] = &["agg", "timezone", "offset", "label", "closed"];

/// The function named in errors about a definition.
const NAME: &str = "ts.createRollup";

/// What a rollup does.
#[derive(Clone, Debug)]
struct Rollup {
    /// The properties of the node that define it.
    properties: BTreeMap<String, Value>,
    label: String,
    source: String,
    target: String,
    agg: Option<Value>,
    zone: Option<Tz>,
    borders: Borders,
    /// In UTC. Those of a series follow its time zone, unless `zone` says otherwise.
    period: Period,
    options: Value,
}

fn wrong<T>(problem: impl std::fmt::Display) -> Result<T> {
    Err(Error::Runtime(format!("{NAME}(): {problem}")))
}

impl Rollup {
    /// Reads the properties of a node, of which those that no rollup has are ignored.
    fn read(mut properties: BTreeMap<String, Value>) -> Result<Rollup> {
        properties.retain(|k, v| {
            let known = [NODE_LABEL, SOURCE, TARGET, PERIOD].contains(&k.as_str());
            !v.is_null() && (known || OPTIONS.contains(&k.as_str()))
        });
        let text = |key: &str, what: &str| match properties.get(key) {
            Some(Value::String(s)) if !s.is_empty() => Ok(s.to_string()),
            _ => wrong(format_args!("{what} must be a string that is not empty")),
        };
        let (label, source, target) = (
            text(NODE_LABEL, "the label")?,
            text(SOURCE, "the property key")?,
            text(TARGET, "the target")?,
        );
        if source == target {
            return wrong("the target must be another property than that of the series");
        }
        if label == LABEL {
            return wrong(format_args!("nodes with the label {LABEL} define rollups"));
        }
        let mut given: BTreeMap<String, Value> = OPTIONS
            .iter()
            .filter_map(|&key| Some((key.to_string(), properties.get(key)?.clone())))
            .collect();
        // No property can hold a map.
        if let Some(Value::String(agg)) = given.get("agg")
            && agg.starts_with('{')
        {
            let agg = crate::json::parse(agg);
            let agg = agg.or_else(|e| wrong(format_args!("option `agg`: {e}")))?;
            given.insert("agg".into(), crate::json::to_value(agg));
        }
        let options = Value::map(given);
        let read = Options::new(NAME, OPTIONS, Some(&options))?;
        let period = period_arg(NAME, properties.get(PERIOD).unwrap_or(&Value::Null))?;
        let Some(period) = period else {
            return wrong("the period must not be null");
        };
        let zone = zone_option(&read)?;
        let borders = sides(&read)?;
        buckets(NAME, &read, period, zone.into())?;
        let agg = read.get("agg").cloned();
        if let Some(agg) = &agg {
            check_agg(agg)?;
        }
        Ok(Rollup {
            properties,
            label,
            source,
            target,
            agg,
            zone,
            borders,
            period,
            options,
        })
    }

    /// The buckets for a series of the time zone `zone`.
    fn buckets(&self, zone: Option<Tz>) -> Result<Buckets> {
        let options = Options::new(NAME, OPTIONS, Some(&self.options))?;
        buckets(NAME, &options, self.period, self.zone.or(zone).into())
    }

    fn resample(&self, s: &Series, check: Check<'_>) -> Result<Series> {
        const NAME: &str = "ts.resample";
        let zone = self.zone.or(s.zone());
        let columns = agg_option(NAME, s, self.agg.as_ref())?;
        s.resample(self.buckets(s.zone())?, columns, self.borders, zone, check)
    }

    /// Fails if `other` keeps the same property, or if one is a rollup of the other.
    fn check_beside(&self, other: &Rollup) -> Result<()> {
        if self.target == other.target {
            return wrong(format_args!(
                "there is another rollup in `{}`, of `{}` of :{}",
                self.target, other.source, other.label
            ));
        }
        for (target, source) in [(self, other), (other, self)] {
            if target.target == source.source {
                return wrong(format_args!(
                    "a rollup cannot be made of `{}`, which is itself one",
                    source.source
                ));
            }
        }
        Ok(())
    }
}

/// Fails if `agg` is not what `ts.resample` takes, whatever the columns.
fn check_agg(agg: &Value) -> Result<()> {
    let names: Vec<&str> = match agg {
        Value::Map(m) if m.is_empty() => return wrong("option `agg` names no column"),
        Value::Map(m) => m.keys().map(String::as_str).collect(),
        _ => vec!["value"],
    };
    let any = SeriesBuilder::new(names)?.finish()?;
    agg_columns(NAME, &any, agg).map(|_| ())
}

type ByNode<T> = Vec<(NodeId, T)>;

/// The rollups that `store` has by the nodes that define them, and the nodes with an error.
fn read_all(store: &dyn GraphStore) -> Result<(ByNode<Rollup>, ByNode<Error>)> {
    let (mut rollups, mut wrong) = (Vec::new(), Vec::new());
    if store.label_count(LABEL) == 0 {
        return Ok((rollups, wrong));
    }
    for id in store.nodes_with_label(LABEL) {
        let id = id?;
        match Rollup::read(store.node_properties(id)?) {
            Ok(rollup) => rollups.push((id, rollup)),
            Err(e) => wrong.push((id, e)),
        }
    }
    Ok((rollups, wrong))
}

/// Times that changed, as buckets: from the start of one, to the start of the bucket after the
/// last. None touches another.
#[derive(Default)]
struct Spans(BTreeMap<i128, i128>);

impl Spans {
    fn add(&mut self, mut start: i128, mut end: i128) {
        while let Some((&from, &to)) = self.0.range(..=end).next_back()
            && to >= start
        {
            self.0.remove(&from);
            (start, end) = (start.min(from), end.max(to));
        }
        self.0.insert(start, end);
    }
}

/// What a rollup of a node must follow.
enum Change {
    /// Points in some buckets.
    Buckets(Spans),
    /// The property was set, or the node got the label.
    All,
    /// The node lost the label.
    Label,
}

/// The rollups when a statement started, and what it changed since that they must follow.
#[derive(Default)]
pub(crate) struct Rollups {
    all: ByNode<Rollup>,
    /// Nodes that define nothing, but did not before the statement either.
    wrong: Vec<NodeId>,
    /// By the node, and the place in `all`.
    changes: BTreeMap<(NodeId, usize), Change>,
}

impl Rollups {
    pub fn of(store: &dyn GraphStore) -> Rollups {
        // If they cannot be read, all count as new at the end, or the error comes again.
        let (all, wrong) = read_all(store).unwrap_or_default();
        Rollups {
            all,
            wrong: wrong.into_iter().map(|(id, _)| id).collect(),
            changes: BTreeMap::new(),
        }
    }

    /// Notes `change` for the rollups that `concerns` picks.
    fn note(&mut self, node: NodeId, concerns: impl Fn(&Rollup) -> bool, change: fn() -> Change) {
        for (i, (_, rollup)) in self.all.iter().enumerate() {
            if concerns(rollup) {
                let noted = self.changes.entry((node, i)).or_insert_with(change);
                if !matches!(noted, Change::Label) {
                    *noted = change();
                }
            }
        }
    }

    /// Property `key` of `node` was set or removed.
    pub fn set(&mut self, node: NodeId, key: &str) {
        // Without the label, the property is no longer the rollup's.
        for (i, (_, rollup)) in self.all.iter().enumerate() {
            if rollup.target == key && matches!(self.changes.get(&(node, i)), Some(Change::Label)) {
                self.changes.remove(&(node, i));
            }
        }
        self.note(node, |r| r.source == key || r.target == key, || Change::All);
    }

    /// A new node, which may have the id of a deleted one.
    pub fn created(&mut self, node: NodeId, labels: &[String]) {
        for i in 0..self.all.len() {
            self.changes.remove(&(node, i));
        }
        for label in labels {
            self.labelled(node, label);
        }
    }

    pub fn labelled(&mut self, node: NodeId, label: &str) {
        self.note(node, |r| r.label == label, || Change::All);
    }

    pub fn unlabelled(&mut self, node: NodeId, label: &str) {
        self.note(node, |r| r.label == label, || Change::Label);
    }
}

impl Executor<'_> {
    /// Notes that `change` was made to the series in property `key` of `node`.
    pub(crate) fn note_series_change(
        &mut self,
        node: NodeId,
        key: &str,
        change: &SeriesChange,
    ) -> Result<()> {
        if self.rollups.all.is_empty() {
            return Ok(());
        }
        // A rollup that something else changed is made anew.
        self.rollups.note(node, |r| r.target == key, || Change::All);
        let mut rollups = std::mem::take(&mut self.rollups);
        let zone = super::reader::stored_zone(self.store(), Entity::Node(node), key)?;
        for (i, (_, rollup)) in rollups.all.iter().enumerate() {
            if rollup.source != key {
                continue;
            }
            let none = || Change::Buckets(Spans::default());
            if let Change::Buckets(spans) = rollups.changes.entry((node, i)).or_insert_with(none) {
                let after = i128::from(rollup.borders.closed_end);
                let mut buckets = rollup.buckets(zone)?;
                match change {
                    SeriesChange::Append(points) => {
                        let mut end = i128::MIN;
                        for time in points.times().map(|t| i128::from(t) - after) {
                            if time >= end {
                                let bucket = buckets.around(time);
                                end = bucket.end;
                                spans.add(bucket.start, bucket.end);
                            }
                        }
                    }
                    SeriesChange::DeleteRange(from, to) => {
                        let first = i128::from(from.unwrap_or(i64::MIN)) - after;
                        let last = to.map_or(i64::MAX.into(), |t| i128::from(t) - 1) - after;
                        spans.add(buckets.around(first).start, buckets.around(last).end);
                    }
                }
            }
        }
        self.rollups = rollups;
        Ok(())
    }

    /// Brings all rollups up to date with what the statement changed.
    pub(crate) fn update_rollups(&mut self) -> Result<()> {
        let before = std::mem::take(&mut self.rollups);
        if !self.is_writing() {
            return Ok(());
        }
        let (now, wrong) = read_all(self.store())?;
        if let Some((_, e)) = wrong.into_iter().find(|(id, _)| !before.wrong.contains(id)) {
            return Err(e);
        }
        // Where each rollup is in `now`, if it is still the same.
        let mut places = vec![None; before.all.len()];
        let mut new = Vec::new();
        for (i, (id, rollup)) in now.iter().enumerate() {
            let same =
                |(node, r): &(NodeId, Rollup)| node == id && r.properties == rollup.properties;
            match before.all.iter().position(same) {
                Some(place) => places[place] = Some(i),
                None => new.push(i),
            }
        }
        for &i in &new {
            for (j, (_, other)) in now.iter().enumerate() {
                if i != j {
                    now[i].1.check_beside(other)?;
                }
            }
        }
        for i in new {
            let rollup = &now[i].1;
            let nodes = self.store().nodes_with_label(&rollup.label);
            for node in nodes.collect::<Result<Vec<_>>>()? {
                self.update_rollup(node, rollup, Change::All)?;
            }
        }
        for ((node, place), change) in before.changes {
            if let Some(i) = places[place] {
                self.update_rollup(node, &now[i].1, change)?;
            }
        }
        Ok(())
    }

    fn update_rollup(&mut self, node: NodeId, rollup: &Rollup, change: Change) -> Result<()> {
        self.check_now()?;
        if !self.store().node_exists(node)? {
            return Ok(());
        }
        let done = match self.store().node_has_label(node, &rollup.label)? {
            true => match change {
                Change::Buckets(spans) => self.update_buckets(node, rollup, spans),
                Change::All | Change::Label => self.make_rollup(node, rollup),
            },
            false => match change {
                Change::Label => self.keep(node, &rollup.target, Value::Null),
                // It is not a node of the rollup.
                _ => return Ok(()),
            },
        };
        let of = |m: String| format!("rollup `{}` of node {}: {m}", rollup.target, node.0);
        done.map_err(|e| match e {
            Error::Runtime(m) => Error::Runtime(of(m)),
            Error::Semantic(m) => Error::Semantic(of(m)),
            e => e,
        })
    }

    /// Sets property `target` of `node` to what a rollup makes.
    fn keep(&mut self, node: NodeId, target: &str, value: Value) -> Result<()> {
        if value.is_null() && self.store().node_property(node, target)?.is_none() {
            return Ok(());
        }
        self.store_mut()?.set_node_property(node, target, value)?;
        self.touch(node);
        Ok(())
    }

    /// Makes all of `rollup` anew for `node`. Without a series there is none.
    fn make_rollup(&mut self, node: NodeId, rollup: &Rollup) -> Result<()> {
        let entity = Entity::Node(node);
        let outline = self.store().outlines(entity)?.remove(&rollup.source);
        let value = match outline {
            Some(Outline::Series(_)) => {
                let s = self
                    .store()
                    .series_range(entity, &rollup.source, None, None)?;
                match s {
                    Some(s) => {
                        let made = rollup.resample(&s, &|| self.check_now())?;
                        Value::Series(std::sync::Arc::new(made))
                    }
                    None => Value::Null,
                }
            }
            _ => Value::Null,
        };
        self.keep(node, &rollup.target, value)
    }

    /// Makes the buckets in `spans` anew. Reads only the points in them.
    fn update_buckets(&mut self, node: NodeId, rollup: &Rollup, spans: Spans) -> Result<()> {
        let entity = Entity::Node(node);
        // An end that no time of a series reaches leaves the side open.
        let time = |t: i128| i64::try_from(t).ok();
        let closed_end = i128::from(rollup.borders.closed_end);
        let label_end = i128::from(rollup.borders.label_end);
        for (start, end) in spans.0 {
            self.check_now()?;
            let (from, to) = (time(start + closed_end), time(end + closed_end));
            let Some(part) = self
                .store()
                .series_range(entity, &rollup.source, from, to)?
            else {
                return self.make_rollup(node, rollup);
            };
            let new = rollup.resample(&part, &|| self.check_now())?;
            // Points of the rollup are at the starts of their buckets, or at the ends.
            let (from, to) = (time(start + label_end), time(end + label_end));
            let old = self.store().series_range(entity, &rollup.target, from, to);
            let old = match old {
                Ok(Some(old)) if old.names() == new.names() && old.zone() == new.zone() => old,
                // The columns are others, or there is no rollup yet.
                Ok(_) | Err(Error::Type(_)) => return self.make_rollup(node, rollup),
                Err(e) => return Err(e),
            };
            if *old == new {
                continue;
            }
            let store = self.store_mut()?;
            // Values alone would not make gaps.
            if !old.is_empty() {
                store.delete_series_range(entity, &rollup.target, from, to)?;
            }
            if !new.is_empty() {
                let new = std::sync::Arc::new(new);
                store.append_series(entity, &rollup.target, &new)?;
            }
            self.touch(node);
        }
        Ok(())
    }
}

/// `ts.createRollup(label, key, target, period, options)`.
pub(crate) fn create(ctx: &ProcedureContext<'_>, args: &[Value]) -> Result<ProcedureRows> {
    let [label, key, target, period, options] = args else {
        unreachable!("the signature has five parameters")
    };
    let given = Options::new(NAME, OPTIONS, Some(options))?;
    let mut properties = BTreeMap::from([
        (NODE_LABEL.to_string(), label.clone()),
        (SOURCE.to_string(), key.clone()),
        (TARGET.to_string(), target.clone()),
        (PERIOD.to_string(), period.clone()),
    ]);
    for &option in OPTIONS {
        if let Some(v) = given.get(option) {
            let v = match v {
                Value::Map(_) => {
                    let mut text = String::new();
                    crate::json::write_value(&mut text, v, &|| ctx.check_now())?;
                    text.into()
                }
                v => v.clone(),
            };
            properties.insert(option.to_string(), v);
        }
    }
    let rollup = Rollup::read(properties)?;
    let (all, _) = read_all(ctx.store())?;
    if all.iter().any(|(_, r)| r.properties == rollup.properties) {
        return Ok(vec![vec![Value::Bool(false)]]);
    }
    for (_, other) in &all {
        rollup.check_beside(other)?;
    }
    for node in ctx.store().nodes_with_label(&rollup.label) {
        ctx.check_interrupt()?;
        let node = node?;
        if ctx
            .store()
            .outlines(Entity::Node(node))?
            .contains_key(&rollup.target)
        {
            return wrong(format_args!(
                "node {} has a property `{}` already, which the rollup would replace",
                node.0, rollup.target
            ));
        }
    }
    ctx.create_node(LABEL, rollup.properties)?;
    Ok(vec![vec![Value::Bool(true)]])
}

/// `ts.dropRollup(label, target, options)`.
pub(crate) fn drop(ctx: &ProcedureContext<'_>, args: &[Value]) -> Result<ProcedureRows> {
    const NAME: &str = "ts.dropRollup";
    let [label, target, options] = args else {
        unreachable!("the signature has three parameters")
    };
    let options = Options::new(NAME, &["keep"], Some(options))?;
    let keep = options.boolean("keep")?.unwrap_or(false);
    let (all, _) = read_all(ctx.store())?;
    let named =
        |r: &Rollup| (Some(&*r.label), Some(&*r.target)) == (label.as_str(), target.as_str());
    let Some((id, rollup)) = all.iter().find(|(_, r)| named(r)) else {
        return Ok(vec![vec![Value::Bool(false)]]);
    };
    ctx.delete_node(*id)?;
    if !keep {
        for node in ctx.store().nodes_with_label(&rollup.label) {
            ctx.check_interrupt()?;
            let node = node?;
            if ctx
                .store()
                .outlines(Entity::Node(node))?
                .contains_key(&rollup.target)
            {
                ctx.set_property(&Value::Node(node), &rollup.target, Value::Null)?;
            }
        }
    }
    Ok(vec![vec![Value::Bool(true)]])
}

/// `ts.rollups()`.
pub(crate) fn list(ctx: &ProcedureContext<'_>, _: &[Value]) -> Result<ProcedureRows> {
    let (all, _) = read_all(ctx.store())?;
    let mut all: Vec<Rollup> = all.into_iter().map(|(_, r)| r).collect();
    all.sort_by(|a, b| (&a.label, &a.target).cmp(&(&b.label, &b.target)));
    let row = |r: Rollup| {
        let period = r.properties.get(PERIOD).cloned().unwrap_or_default();
        vec![
            r.label.into(),
            r.source.into(),
            r.target.into(),
            period,
            r.options,
        ]
    };
    Ok(all.into_iter().map(row).collect())
}

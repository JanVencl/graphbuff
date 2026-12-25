//! The shape of a graph, learnt from a sample: each label's and relationship type's
//! properties with their types, and the label–type–label patterns.
//!
//! * Counts are exact; properties and patterns come from up to `sample` nodes per label and
//!   relationships per type.
//! * Of a series only its outline is read, and of a few a part of the points.
//! * Used by `db.schema.nodeTypeProperties()`, `db.schema.relTypeProperties()`,
//!   `db.schema.visualization()` and [`crate::Database::schema`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use graphbuff_core::interrupt::Check;
use graphbuff_core::period::Period;
use graphbuff_core::{
    Direction, Entity, GraphStore, NodeId, Outline, RelId, Result, Series, SeriesOutline, Temporal,
    Tz, Value,
};

use crate::procedures::{ProcedureContext, ProcedureRows};

/// Nodes per label and relationships per type looked at, unless asked otherwise.
pub const DEFAULT_SAMPLE: usize = 1000;
/// Relationships of one sampled node looked at.
const PER_NODE: usize = 100;
/// Relationships scanned in all to find types that the sampled nodes did not reach.
const SCAN_BUDGET: usize = 1_000_000;
/// Series of one property whose points are looked at, for the distance between them.
const EXCERPTS: usize = 3;

/// A graph's schema; see the [module](self).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GraphSchema {
    /// One per label that some node has, by name.
    pub labels: Vec<EntitySchema>,
    /// One per combination of labels that a sampled node has, as
    /// `db.schema.nodeTypeProperties()` reports them.
    pub node_types: Vec<NodeTypeSchema>,
    /// One per relationship type that some relationship has, by name.
    pub relationship_types: Vec<EntitySchema>,
    /// `(:start)-[:type]->(:end)` seen in the sample, sorted.
    pub patterns: Vec<Pattern>,
}

/// A label or relationship type.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EntitySchema {
    pub name: String,
    /// Nodes with the label, or relationships of the type (exact).
    pub count: usize,
    /// How many of them the properties were learnt from.
    pub sampled: usize,
    pub properties: Vec<PropertySchema>,
}

/// The nodes that have exactly these labels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NodeTypeSchema {
    pub labels: Vec<String>,
    pub properties: Vec<PropertySchema>,
}

/// A property seen in the sample.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PropertySchema {
    pub name: String,
    /// The types of its values, by Neo4j's names (`String`, `Long`, `Double`,
    /// `DoubleArray`, `Date`, …), sorted.
    pub types: Vec<&'static str>,
    /// Whether every sampled node or relationship has it.
    pub mandatory: bool,
    /// What its series have in common, if some values are series.
    pub series: Option<SeriesSchema>,
}

/// The series in a property, as far as they were in the sample.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SeriesSchema {
    /// How many there are.
    pub count: usize,
    /// The names of their columns, in the order in which they were seen, and how many series
    /// have each.
    pub columns: Vec<(Arc<str>, usize)>,
    /// Their time zones. `None` if some have none.
    pub zones: Vec<Option<Tz>>,
    /// The middle one of their numbers of points.
    pub points: usize,
    /// The first and the last time of all, in nanoseconds since 1970 in UTC.
    pub ends: Option<(i64, i64)>,
    /// How far apart points are in a part of the first few series, such as `5m`, or `~3s` if
    /// they are not regular. Not in [`GraphSchema::node_types`].
    pub every: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Pattern {
    pub start: String,
    pub rel_type: String,
    pub end: String,
}

/// The name of the type of a property value, as Neo4j's schema procedures give it.
pub fn property_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "Null",
        Value::Bool(_) => "Boolean",
        Value::Int(_) => "Long",
        Value::Float(_) => "Double",
        Value::String(_) => "String",
        Value::Point(_) => "Point",
        Value::Series(_) => "Series",
        Value::Temporal(t) => match t {
            Temporal::Date(_) => "Date",
            Temporal::LocalTime(_) => "LocalTime",
            Temporal::Time { .. } => "Time",
            Temporal::LocalDateTime { .. } => "LocalDateTime",
            Temporal::DateTime { .. } => "DateTime",
            Temporal::Duration(_) => "Duration",
        },
        Value::List(items) => {
            let mut kinds = items.iter().map(property_type);
            let Some(first) = kinds.next() else { return "List" };
            let numbers = |k: &str| k == "Long" || k == "Double";
            let mut all_same = true;
            let mut all_numbers = numbers(first);
            for k in kinds {
                all_same &= k == first;
                all_numbers &= numbers(k);
            }
            match (all_same, first) {
                (true, "Boolean") => "BooleanArray",
                (true, "Long") => "LongArray",
                (true, "Double") => "DoubleArray",
                (true, "String") => "StringArray",
                (true, "Point") => "PointArray",
                (true, "Date") => "DateArray",
                (true, "LocalTime") => "LocalTimeArray",
                (true, "Time") => "TimeArray",
                (true, "LocalDateTime") => "LocalDateTimeArray",
                (true, "DateTime") => "DateTimeArray",
                (true, "Duration") => "DurationArray",
                _ if all_numbers => "DoubleArray",
                _ => "List",
            }
        }
        Value::Map(_) => "Map",
        Value::Node(_) => "Node",
        Value::Rel(_) => "Relationship",
        Value::Path(_) => "Path",
    }
}

/// Property types and presence over a set of entities.
#[derive(Default)]
struct Props {
    seen: usize,
    keys: BTreeMap<String, PropertySample>,
}

/// The values of one property.
#[derive(Default)]
struct PropertySample {
    types: BTreeSet<&'static str>,
    count: usize,
    series: Option<SeriesSample>,
}

#[derive(Default)]
struct SeriesSample {
    /// All but the numbers of points and the distances between them.
    schema: SeriesSchema,
    places: HashMap<Arc<str>, usize>,
    points: Vec<usize>,
    /// The first few with points to look at.
    some: Vec<Entity>,
}

impl SeriesSample {
    fn add(&mut self, entity: Entity, s: &SeriesOutline) {
        let schema = &mut self.schema;
        schema.count += 1;
        for name in s.names.iter() {
            let place = *self
                .places
                .entry(name.clone())
                .or_insert(schema.columns.len());
            if place == schema.columns.len() {
                schema.columns.push((name.clone(), 0));
            }
            schema.columns[place].1 += 1;
        }
        if !schema.zones.contains(&s.zone) {
            schema.zones.push(s.zone);
        }
        if let Some((first, last)) = s.ends {
            schema.ends = Some(
                schema
                    .ends
                    .map_or((first, last), |(f, l)| (f.min(first), l.max(last))),
            );
        }
        self.points.push(s.points);
        if s.points > 1 && self.some.len() < EXCERPTS {
            self.some.push(entity);
        }
    }

    /// `store` is where to read points from, to see how far apart they are.
    fn finish(
        mut self,
        key: &str,
        store: Option<&dyn GraphStore>,
        check: Check<'_>,
    ) -> Result<SeriesSchema> {
        let middle = (self.points.len() - 1) / 2;
        self.schema.points = *self.points.select_nth_unstable(middle).1;
        for entity in self.some {
            let Some(store) = store else { break };
            check()?;
            let Some(s) = store.series_excerpt(entity, key)? else {
                continue;
            };
            if let Some(every) = distance(&s, check)?
                && !self.schema.every.contains(&every)
            {
                self.schema.every.push(every);
            }
        }
        Ok(self.schema)
    }
}

/// How far apart the points of `s` are: its period, or `~` and about the middle distance.
fn distance(s: &Series, check: Check<'_>) -> Result<Option<String>> {
    if let Some(period) = s.period(check)? {
        return Ok(Some(period.to_string()));
    }
    let times: Vec<i64> = s.times().collect();
    let mut apart: Vec<i64> = times
        .windows(2)
        .map(|t| t[1].saturating_sub(t[0]))
        .collect();
    if apart.is_empty() {
        return Ok(None);
    }
    let middle = (apart.len() - 1) / 2;
    let step = *apart.select_nth_unstable(middle).1;
    const SECOND: i64 = 1_000_000_000;
    const DAY: i64 = 86_400 * SECOND;
    let units = [
        DAY,
        3600 * SECOND,
        60 * SECOND,
        SECOND,
        SECOND / 1000,
        SECOND / 1_000_000,
        1,
    ];
    let unit = units.into_iter().find(|&unit| step >= unit).unwrap_or(1);
    let count = (step / unit + i64::from(step % unit >= unit - unit / 2)).max(1);
    let period = match (unit, count) {
        (DAY, days) => Period::Days(days),
        (_, count) if count * unit == DAY => Period::Days(1),
        _ => Period::Clock(count * unit),
    };
    Ok(Some(format!("~{period}")))
}

impl Props {
    fn add(&mut self, entity: Entity, props: &BTreeMap<String, Outline>) {
        self.seen += 1;
        for (k, v) in props {
            let e = match self.keys.get_mut(k) {
                Some(e) => e,
                None => self.keys.entry(k.clone()).or_default(),
            };
            e.count += 1;
            match v {
                Outline::Value(v) => e.types.insert(property_type(v)),
                Outline::Series(s) => {
                    e.series.get_or_insert_default().add(entity, s);
                    e.types.insert("Series")
                }
            };
        }
    }

    /// `store` is as for [`SeriesSample::finish`].
    fn finish(
        self,
        store: Option<&dyn GraphStore>,
        check: Check<'_>,
    ) -> Result<Vec<PropertySchema>> {
        let seen = self.seen;
        self.keys
            .into_iter()
            .map(|(name, p)| {
                Ok(PropertySchema {
                    types: p.types.into_iter().collect(),
                    mandatory: p.count == seen,
                    series: p.series.map(|s| s.finish(&name, store, check)).transpose()?,
                    name,
                })
            })
            .collect()
    }
}

/// Labels of nodes, read once each.
struct Labels<'a> {
    store: &'a dyn GraphStore,
    cache: HashMap<NodeId, Vec<String>>,
}

impl Labels<'_> {
    fn of(&mut self, n: NodeId) -> Result<&[String]> {
        if !self.cache.contains_key(&n) {
            let mut l = self.store.node_labels(n)?;
            l.sort();
            self.cache.insert(n, l);
        }
        Ok(&self.cache[&n])
    }
}

/// The schema of `store`, from up to `sample` nodes per label and relationships per
/// type (`0`: all of them). `check` is called now and then, and stops the work when it
/// fails (a timeout, a cancel).
pub(crate) fn sample(
    store: &dyn GraphStore,
    sample: usize,
    check: &dyn Fn() -> Result<()>,
) -> Result<GraphSchema> {
    let sample = if sample == 0 { usize::MAX } else { sample };
    let mut ticks = 0usize;
    let mut tick = || -> Result<()> {
        ticks += 1;
        if ticks.is_multiple_of(1024) { check() } else { Ok(()) }
    };
    let mut labels = Labels { store, cache: HashMap::new() };

    // Nodes: the first `sample` of each label.
    let mut names: Vec<String> = store.labels().into_iter().filter(|l| store.label_count(l) > 0).collect();
    names.sort();
    names.dedup();
    let mut by_label = Vec::new();
    let mut by_type: BTreeMap<Vec<String>, Props> = BTreeMap::new();
    let mut typed: HashSet<NodeId> = HashSet::new();
    let mut sampled_nodes = Vec::new();
    for name in &names {
        let mut props = Props::default();
        for n in store.nodes_with_label(name).take(sample) {
            let n = n?;
            tick()?;
            let p = store.outlines(Entity::Node(n))?;
            props.add(Entity::Node(n), &p);
            if typed.insert(n) {
                by_type.entry(labels.of(n)?.to_vec()).or_default().add(Entity::Node(n), &p);
                sampled_nodes.push(n);
            }
        }
        by_label.push(EntitySchema {
            name: name.clone(),
            count: store.label_count(name),
            sampled: props.seen,
            properties: props.finish(Some(store), check)?,
        });
    }

    // Relationships: those of the sampled nodes first, then a scan for the types they
    // did not reach.
    let mut types: Vec<String> =
        store.relationship_types().into_iter().filter(|t| store.relationship_type_count(t) > 0).collect();
    types.sort();
    types.dedup();
    let mut rels: BTreeMap<String, Props> = types.iter().map(|t| (t.clone(), Props::default())).collect();
    let mut seen: HashSet<RelId> = HashSet::new();
    let mut patterns: BTreeSet<Pattern> = BTreeSet::new();
    let mut add = |r: RelId,
                   labels: &mut Labels<'_>,
                   rels: &mut BTreeMap<String, Props>|
     -> Result<()> {
        let Some(t) = store.relationship_type(r)? else { return Ok(()) };
        let Some(props) = rels.get_mut(&t) else { return Ok(()) };
        if props.seen >= sample || !seen.insert(r) {
            return Ok(());
        }
        let entity = Entity::Relationship(r);
        props.add(entity, &store.outlines(entity)?);
        if let Some((a, b)) = store.relationship_endpoints(r)? {
            let start = labels.of(a)?.to_vec();
            for s in &start {
                for e in labels.of(b)? {
                    patterns.insert(Pattern { start: s.clone(), rel_type: t.clone(), end: e.clone() });
                }
            }
        }
        Ok(())
    };
    for &n in &sampled_nodes {
        for x in store.expand(n, Direction::Outgoing, &[]).take(PER_NODE) {
            tick()?;
            add(x?.rel, &mut labels, &mut rels)?;
        }
    }
    if rels.values().any(|p| p.seen == 0) {
        for r in store.all_relationships().take(SCAN_BUDGET) {
            tick()?;
            add(r?, &mut labels, &mut rels)?;
            if rels.values().all(|p| p.seen >= sample) {
                break;
            }
        }
    }
    check()?;
    let relationship_types = rels
        .into_iter()
        .map(|(name, p)| {
            Ok(EntitySchema {
                count: store.relationship_type_count(&name),
                name,
                sampled: p.seen,
                properties: p.finish(Some(store), check)?,
            })
        })
        .collect::<Result<_>>()?;
    Ok(GraphSchema {
        labels: by_label,
        node_types: by_type
            .into_iter()
            .map(|(labels, p)| Ok(NodeTypeSchema { labels, properties: p.finish(None, check)? }))
            .collect::<Result<_>>()?,
        relationship_types,
        patterns: patterns.into_iter().collect(),
    })
}

/// `` :`A`:`B` `` as Neo4j names a combination of labels, or a relationship type.
fn type_name(names: &[String]) -> String {
    names.iter().map(|n| format!(":`{}`", n.replace('`', "``"))).collect()
}

fn sample_size(name: &str, config: &Value) -> Result<usize> {
    let size = match config {
        Value::Null => return Ok(DEFAULT_SAMPLE),
        Value::Map(m) => {
            if let Some(k) = m.keys().find(|k| *k != "sampleSize") {
                return Err(graphbuff_core::Error::Semantic(format!("{name}: unknown config key `{k}` (known: sampleSize)")));
            }
            m.get("sampleSize")
        }
        o => return Err(graphbuff_core::Error::Type(format!("{name}: config must be a map, not {}", o.type_name()))),
    };
    match size {
        None | Some(Value::Null) => Ok(DEFAULT_SAMPLE),
        Some(Value::Int(n)) if *n == -1 => Ok(0),
        Some(Value::Int(n)) if *n >= 1 => Ok(*n as usize),
        _ => Err(graphbuff_core::Error::Semantic(format!("{name}: sampleSize must be a positive integer, or -1 for all"))),
    }
}

fn of_call(ctx: &ProcedureContext<'_>, name: &str, args: &[Value]) -> Result<GraphSchema> {
    let size = sample_size(name, &args[0])?;
    sample(ctx.store(), size, &|| ctx.check_interrupt())
}

fn property_rows(props: &[PropertySchema], mut row: impl FnMut(Value, Value, Value)) {
    if props.is_empty() {
        row(Value::Null, Value::Null, Value::Bool(false));
    }
    for p in props {
        let types = Value::list(p.types.iter().map(|t| Value::String((*t).into())).collect());
        row(Value::string(p.name.clone()), types, Value::Bool(p.mandatory));
    }
}

/// `db.schema.nodeTypeProperties`: nodeType, nodeLabels, propertyName, propertyTypes,
/// mandatory.
pub(crate) fn node_type_properties(ctx: &ProcedureContext<'_>, args: &[Value]) -> Result<ProcedureRows> {
    let s = of_call(ctx, "db.schema.nodeTypeProperties", args)?;
    let mut rows = Vec::new();
    for t in s.node_types {
        let name = Value::string(type_name(&t.labels));
        let labels = Value::list(t.labels.iter().cloned().map(Value::from).collect());
        property_rows(&t.properties, |p, ty, m| rows.push(vec![name.clone(), labels.clone(), p, ty, m]));
    }
    Ok(rows)
}

/// `db.schema.relTypeProperties`: relType, propertyName, propertyTypes, mandatory.
pub(crate) fn rel_type_properties(ctx: &ProcedureContext<'_>, args: &[Value]) -> Result<ProcedureRows> {
    let s = of_call(ctx, "db.schema.relTypeProperties", args)?;
    let mut rows = Vec::new();
    for t in s.relationship_types {
        let name = Value::string(type_name(std::slice::from_ref(&t.name)));
        property_rows(&t.properties, |p, ty, m| rows.push(vec![name.clone(), p, ty, m]));
    }
    Ok(rows)
}

/// `db.schema.visualization`: one row of `nodes` (maps with the label's `name` and
/// `count`) and `relationships` (maps with `type`, `start` and `end` labels).
pub(crate) fn visualization(ctx: &ProcedureContext<'_>, args: &[Value]) -> Result<ProcedureRows> {
    let s = of_call(ctx, "db.schema.visualization", args)?;
    let map = |items: Vec<(&str, Value)>| Value::map(items.into_iter().map(|(k, v)| (k.to_string(), v)).collect());
    let nodes = s
        .labels
        .into_iter()
        .map(|l| map(vec![("name", Value::string(l.name)), ("count", Value::Int(l.count as i64))]))
        .collect();
    let rels = s
        .patterns
        .into_iter()
        .map(|p| map(vec![("type", Value::string(p.rel_type)), ("start", Value::string(p.start)), ("end", Value::string(p.end))]))
        .collect();
    Ok(vec![vec![Value::list(nodes), Value::list(rels)]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_names() {
        assert_eq!(property_type(&Value::list(vec![Value::Int(1), Value::Float(2.0)])), "DoubleArray");
        assert_eq!(property_type(&Value::list(vec![Value::Int(1), Value::Int(2)])), "LongArray");
        assert_eq!(property_type(&Value::list(vec![Value::Int(1), Value::String("a".into())])), "List");
        assert_eq!(property_type(&Value::list(vec![])), "List");
        assert_eq!(type_name(&["A".into(), "b`c".into()]), ":`A`:`b``c`");
    }
}

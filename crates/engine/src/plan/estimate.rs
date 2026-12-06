//! Row estimates for match steps.

use super::*;

/// Share of rows a range seek (`<`, `>`, ...) is assumed to keep.
pub(super) const RANGE_SELECTIVITY: f64 = 0.3;
/// Share of rows a `STARTS WITH` seek is assumed to keep.
pub(super) const PREFIX_SELECTIVITY: f64 = 0.1;
/// Values an `IN` list is assumed to hold.
pub(super) const IN_LIST_SIZE: f64 = 3.0;
/// Share of rows a `WHERE` conjunct is assumed to keep.
pub(super) const FILTER_SELECTIVITY: f64 = 0.5;
/// Share of row pairs a join key is assumed to keep.
pub(super) const JOIN_KEY_SELECTIVITY: f64 = 0.1;

/// Row estimates for match steps, from the store's statistics: node, label and
/// relationship-type counts, and index sizes. The numbers are deliberately simple: they
/// assume independence and average degrees, and fixed shares for ranges and filters.
pub(crate) struct Estimator<'e, 's> {
    pub ex: &'e Executor<'s>,
}

impl Estimator<'_, '_> {
    pub(super) fn nodes(&self) -> f64 {
        self.ex.store().node_count().max(1) as f64
    }

    /// Share of all nodes that carry every one of `labels`.
    pub(super) fn label_share(&self, labels: &[String]) -> f64 {
        let n = self.nodes();
        labels
            .iter()
            .map(|l| self.ex.store().label_count(l) as f64 / n)
            .product()
    }

    /// Entities with `label` (a label, or a relationship type).
    pub(super) fn population(&self, entity: IndexEntity, label: &str) -> f64 {
        let store = self.ex.store();
        match entity {
            IndexEntity::Node => store.label_count(label) as f64,
            IndexEntity::Relationship => store.relationship_type_count(label) as f64,
        }
    }

    /// Entities a composite index seek is expected to find.
    pub(super) fn composite_seek(&self, entity: IndexEntity, s: &CompositeSeek) -> f64 {
        match self.ex.store().schema_index_stats(entity, &s.label, &s.keys) {
            Some(st) => st.entries as f64 / st.distinct.max(1) as f64,
            None => self.population(entity, &s.label),
        }
    }

    /// The smallest of the seeks' expected results.
    pub(super) fn seeks(&self, entity: IndexEntity, sources: &[SeekSource], composite: &[CompositeSeek]) -> f64 {
        let single = sources.iter().map(|s| self.seek(entity, s));
        let multi = composite.iter().map(|c| self.composite_seek(entity, c));
        single.chain(multi).fold(f64::INFINITY, f64::min)
    }

    /// Entities an index seek is expected to find.
    pub(super) fn seek(&self, entity: IndexEntity, s: &SeekSource) -> f64 {
        if s.kind.is_spatial() {
            // A point index keeps no statistics: a range's share of the entities.
            return self.population(entity, &s.label) * RANGE_SELECTIVITY;
        }
        let store = self.ex.store();
        let Some(st) = store.schema_index_stats(entity, &s.label, std::slice::from_ref(&s.key)) else {
            // A text index keeps no statistics either.
            if s.kind.is_textual() {
                return self.population(entity, &s.label) * PREFIX_SELECTIVITY;
            }
            return self.population(entity, &s.label);
        };
        let entries = st.entries as f64;
        let per_value = entries / st.distinct.max(1) as f64;
        match s.kind {
            SeekKind::Eq => per_value,
            SeekKind::In => per_value * IN_LIST_SIZE,
            SeekKind::StartsWith | SeekKind::EndsWith | SeekKind::Contains => entries * PREFIX_SELECTIVITY,
            _ => entries * RANGE_SELECTIVITY,
        }
    }

    /// Candidates of a start step.
    pub(super) fn start(&self, node: &NodePattern, start: &Start) -> f64 {
        match start {
            Start::Bound => 1.0,
            Start::AllNodes => self.nodes(),
            Start::LabelScan(l) | Start::IndexOrdered { label: l, .. } => {
                let others: Vec<String> = node.labels.iter().filter(|x| *x != l).cloned().collect();
                self.ex.store().label_count(l) as f64 * self.label_share(&others)
            }
            Start::Seek { sources, composite, .. } => self.seeks(IndexEntity::Node, sources, composite),
        }
    }

    /// Average relationships per node of `types` (any type if empty) in `dir`.
    pub(super) fn degree(&self, types: &[String], dir: Direction) -> f64 {
        let store = self.ex.store();
        let rels = if types.is_empty() {
            store.relationship_count()
        } else {
            types.iter().map(|t| store.relationship_type_count(t)).sum()
        };
        let d = rels as f64 / self.nodes();
        if dir == Direction::Both { 2.0 * d } else { d }
    }

    /// Rows after each of `steps`, starting from one row.
    pub fn rows(&self, steps: &[Step]) -> Vec<f64> {
        let mut rows = 1.0;
        let mut out = Vec::with_capacity(steps.len());
        for step in steps {
            rows *= match step {
                Step::NodeStart { node, start, .. } => self.start(node, start),
                Step::RelSeek {
                    left_node,
                    right_node,
                    dir,
                    sources,
                    composite,
                    ..
                } => {
                    let rels = self.seeks(IndexEntity::Relationship, sources, composite);
                    let ways = if *dir == Direction::Both { 2.0 } else { 1.0 };
                    rels * ways * self.label_share(&left_node.labels) * self.label_share(&right_node.labels)
                }
                Step::Expand {
                    pattern,
                    node,
                    dir,
                    to_bound,
                    ..
                } => {
                    let d = self.degree(&pattern.types, *dir);
                    let paths = match pattern.length {
                        None => d,
                        Some(len) => {
                            // Unbounded lengths are assumed to stop two hops past the minimum.
                            let max = len.max.unwrap_or(len.min.max(1) + 2).min(len.min + 8);
                            (len.min..=max).map(|k| d.powi(k as i32)).sum()
                        }
                    };
                    // An already bound end keeps one in every node; otherwise its labels.
                    let target = if *to_bound {
                        1.0 / self.nodes()
                    } else {
                        self.label_share(&node.labels)
                    };
                    paths * target
                }
                Step::BuildPath { .. } => 1.0,
                Step::VectorSearch(s) => s.estimate(),
                Step::ShortestPath { all, .. } => {
                    if *all { 2.0 } else { 1.0 }
                }
                Step::Join {
                    right_estimates,
                    keys,
                    ..
                } => {
                    let right = right_estimates.last().copied().unwrap_or(1.0);
                    right * JOIN_KEY_SELECTIVITY.powi(keys.len() as i32)
                }
                Step::Filter(_) => FILTER_SELECTIVITY,
            };
            out.push(rows);
        }
        out
    }
}

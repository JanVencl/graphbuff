//! Where a pattern starts: node scans and index seeks (property, composite, point and
//! text), relationship seeks, and vector index searches.

use super::*;

/// The tighter of two lower (or upper) bounds `(value, inclusive)`; `None` if they are
/// of different kinds (a number and a string), so nothing can satisfy both.
pub(super) fn tighter(old: Option<(Value, bool)>, new: (Value, bool), lower: bool) -> Option<(Value, bool)> {
    let Some(old) = old else {
        return Some(new);
    };
    let num = |v: &Value| match v {
        Value::Int(i) => Some(*i as f64),
        Value::Float(f) => Some(*f),
        _ => None,
    };
    let ord = match (&old.0, &new.0) {
        (Value::String(a), Value::String(b)) => b.cmp(a),
        (a, b) => num(b)?.partial_cmp(&num(a)?).unwrap_or(Ordering::Equal),
    };
    let ord = if lower { ord } else { ord.reverse() };
    Some(match ord {
        Ordering::Greater => new,
        Ordering::Less => old,
        // Equal values: the exclusive bound is the tighter one.
        Ordering::Equal => (old.0, old.1 && new.1),
    })
}

/// `SEARCH`: the entities a vector index finds for the input row, best first.
pub(super) struct VectorSearchStep<'a> {
    pub(super) scope: Scope,
    pub(super) search: &'a crate::vector_search::VectorSearch,
    pub(super) key: usize,
    pub(super) var: usize,
    pub(super) score: Option<usize>,
    pub(super) row: Row,
    pub(super) found: std::vec::IntoIter<(Value, f64)>,
}

impl<'a> Expander<'a> for VectorSearchStep<'a> {
    fn begin(&mut self, ex: &'a Executor<'_>, row: Row) -> Result<()> {
        self.found = self.search.run(ex, &self.scope, &row, self.key)?.into_iter();
        self.row = row;
        Ok(())
    }

    fn next_row(&mut self, ex: &'a Executor<'_>) -> Result<Option<Row>> {
        for (entity, score) in &mut self.found {
            ex.check_interrupt()?;
            // A relationship has no other step to check the rest of its pattern.
            if let (Some(pattern), Value::Rel(id)) = (&self.search.rel, &entity) {
                let t = ex.store().relationship_type(*id)?;
                let type_ok = pattern.types.is_empty() || t.is_some_and(|t| pattern.types.contains(&t));
                if !type_ok || !rel_ok(ex, *id, pattern, &self.scope, &self.row)? {
                    continue;
                }
            }
            let mut r = self.row.clone();
            r[self.var] = entity;
            if let Some(s) = self.score {
                r[s] = Value::Float(score);
            }
            return Ok(Some(r));
        }
        Ok(None)
    }
}

pub(super) struct NodeStartStep<'a> {
    pub(super) scope: Scope,
    pub(super) slot: usize,
    pub(super) var: &'a str,
    pub(super) node: &'a NodePattern,
    pub(super) start: &'a Start,
    pub(super) row: Row,
    pub(super) cands: Option<Scan<'a, NodeId>>,
}

impl<'a> NodeStartStep<'a> {
    pub(super) fn candidates(&self, ex: &'a Executor<'_>, row: &[Value]) -> Result<Scan<'a, NodeId>> {
        let store = ex.store();
        let scan = |label: &Option<String>| -> Scan<'a, NodeId> {
            match label {
                Some(l) => store.nodes_with_label(l),
                None => store.all_nodes(),
            }
        };
        Ok(match self.start {
            Start::Bound => match bound_node(&row[self.slot], self.var)? {
                Some(id) => Box::new(std::iter::once(Ok(id))),
                None => Box::new(std::iter::empty()),
            },
            Start::LabelScan(l) => store.nodes_with_label(l),
            Start::AllNodes => store.all_nodes(),
            Start::IndexOrdered { label, key, descending } => super::ordered::ordered_nodes(ex, label, key, *descending)?,
            Start::Seek {
                sources,
                composite,
                fallback,
            } => match seek_ids(ex, &self.scope, row, IndexEntity::Node, sources, composite)? {
                Some(ids) => Box::new(ids.into_iter().map(|id| Ok(NodeId(id)))),
                None => scan(fallback),
            },
        })
    }
}

impl<'a> Expander<'a> for NodeStartStep<'a> {
    fn begin(&mut self, ex: &'a Executor<'_>, row: Row) -> Result<()> {
        self.cands = Some(self.candidates(ex, &row)?);
        self.row = row;
        Ok(())
    }

    fn next_row(&mut self, ex: &'a Executor<'_>) -> Result<Option<Row>> {
        let Some(cands) = &mut self.cands else {
            return Ok(None);
        };
        // Nodes found by a label have it: an update below this step would have run to
        // the end before it, so no label changes while the scan runs.
        let known = match self.start {
            Start::LabelScan(l) | Start::IndexOrdered { label: l, .. } => Some(l.as_str()),
            _ => None,
        };
        for c in cands {
            ex.check_interrupt()?;
            let c = c?;
            // For a bound start the candidate is the bound node itself.
            if !node_ok_having(ex, c, self.node, self.var, None, &self.scope, &self.row, known)? {
                continue;
            }
            let mut r = self.row.clone();
            r[self.slot] = Value::Node(c);
            return Ok(Some(r));
        }
        Ok(None)
    }
}

/// Ids found by the smallest of `sources` and `composite` (index seeks on `entity`),
/// evaluated in `row`; `None` if no seek value could be evaluated.
pub(super) fn seek_ids(
    ex: &Executor<'_>,
    scope: &Scope,
    row: &[Value],
    entity: IndexEntity,
    sources: &[SeekSource],
    composite: &[CompositeSeek],
) -> Result<Option<Vec<u64>>> {
    let store = ex.store();
    let env = Env::new(scope, row);
    let mut best: Option<Vec<u64>> = None;
    let mut consider = |ids: Vec<u64>| {
        if best.as_ref().is_none_or(|b| ids.len() < b.len()) {
            best = Some(ids);
        }
    };
    // Comparisons on one property, combined: lower bound, upper bound, and
    // whether they can never hold together (a null bound, mixed kinds).
    type Combined<'s> = (&'s str, &'s str, Option<(Value, bool)>, Option<(Value, bool)>, bool);
    let mut ranges: Vec<Combined> = Vec::new();
    for src in sources {
        // Errors are left for the full property / WHERE check to report.
        let Ok(v) = ex.eval(&src.expr, &env) else {
            continue;
        };
        let values = match (src.kind, v) {
            (SeekKind::Eq, v) => vec![v],
            (SeekKind::In, Value::List(items)) => graphbuff_core::take_items(items),
            (SeekKind::In, Value::Null) => Vec::new(),
            (SeekKind::In, _) => continue,
            (SeekKind::StartsWith | SeekKind::EndsWith | SeekKind::Contains, Value::Null) => {
                consider(Vec::new());
                continue;
            }
            (SeekKind::StartsWith, Value::String(p)) => {
                let range = ValueRange::Prefix(p.to_string());
                if let Some(ids) = store.schema_index_range(entity, &src.label, &src.key, &range)? {
                    consider(ids);
                } else if let Some(ids) = text_seek(ex, entity, &src.label, &src.key, TextMatch::StartsWith, &p)? {
                    consider(ids);
                }
                continue;
            }
            (kind @ (SeekKind::EndsWith | SeekKind::Contains), Value::String(p)) => {
                let how = if kind == SeekKind::EndsWith { TextMatch::EndsWith } else { TextMatch::Contains };
                if let Some(ids) = text_seek(ex, entity, &src.label, &src.key, how, &p)? {
                    consider(ids);
                }
                continue;
            }
            (SeekKind::StartsWith | SeekKind::EndsWith | SeekKind::Contains, _) => continue,
            (kind @ (SeekKind::Near | SeekKind::WithinBBox), v) => {
                if let Some(ids) = point_seek(ex, entity, &src.label, &src.key, kind, v)? {
                    consider(ids);
                }
                continue;
            }
            (kind, v) => {
                // Only numbers and strings have range seeks; for anything else (a date,
                // a boolean) the filter decides, and no range is registered: an empty
                // one would wrongly find nothing.
                if !v.is_null() && !matches!(v, Value::Int(_) | Value::Float(_) | Value::String(_)) {
                    continue;
                }
                let i = match ranges
                    .iter()
                    .position(|r| r.0 == src.label && r.1 == src.key)
                {
                    Some(i) => i,
                    None => {
                        ranges.push((src.label.as_str(), src.key.as_str(), None, None, false));
                        ranges.len() - 1
                    }
                };
                let r = &mut ranges[i];
                if v.is_null() {
                    r.4 = true; // a comparison with null is never true
                    continue;
                }
                if !matches!(v, Value::Int(_) | Value::Float(_) | Value::String(_)) {
                    continue; // not seekable; the filter decides
                }
                let inclusive = matches!(kind, SeekKind::Le | SeekKind::Ge);
                let lower = matches!(kind, SeekKind::Gt | SeekKind::Ge);
                let slot = if lower { &mut r.2 } else { &mut r.3 };
                match tighter(slot.take(), (v, inclusive), lower) {
                    Some(b) => *slot = Some(b),
                    None => r.4 = true,
                }
                continue;
            }
        };
        let mut ids = Vec::new();
        let mut answered = true;
        for v in &values {
            let keys = std::slice::from_ref(&src.key);
            match store.schema_index_seek(entity, &src.label, keys, std::slice::from_ref(v))? {
                Some(found) => ids.extend(found),
                // The index cannot tell (a series): the filter decides.
                None => {
                    answered = false;
                    break;
                }
            }
        }
        if !answered {
            continue;
        }
        if values.len() > 1 {
            ids.sort_unstable();
            ids.dedup();
        }
        consider(ids);
    }
    for (label, key, lower, upper, never) in ranges {
        if never {
            consider(Vec::new());
            continue;
        }
        let bound = |b: Option<(Value, bool)>| match b {
            Some((v, true)) => Bound::Included(v),
            Some((v, false)) => Bound::Excluded(v),
            None => Bound::Unbounded,
        };
        let range = ValueRange::Between {
            lower: bound(lower),
            upper: bound(upper),
        };
        if range.numeric().is_none() {
            consider(Vec::new()); // a number and a string bound: nothing fits
            continue;
        }
        if let Some(ids) = store.schema_index_range(entity, label, key, &range)? {
            consider(ids);
        }
    }
    for c in composite {
        // Errors are left for the full property / WHERE check to report.
        let Ok(values) = c.exprs.iter().map(|e| ex.eval(e, &env)).collect::<Result<Vec<_>>>() else {
            continue;
        };
        if let Some(ids) = store.schema_index_seek(entity, &c.label, &c.keys, &values)? {
            consider(ids);
        }
    }
    Ok(best)
}

/// The entities a point index seek finds: `value` is `[center, radius]` (`Near`) or
/// `[lowerLeft, upperRight]` (`WithinBBox`). `None` if the seek cannot run: no point
/// index contents to read (inside a transaction, or while writing), or values the
/// filter has to judge (not points and numbers); then the start falls back to a scan.
pub(super) fn point_seek(
    ex: &Executor<'_>,
    entity: IndexEntity,
    label: &str,
    key: &str,
    kind: SeekKind,
    value: Value,
) -> Result<Option<Vec<u64>>> {
    let Some(accel) = ex.accel.as_ref() else {
        return Ok(None);
    };
    let Value::List(items) = value else { return Ok(None) };
    let [a, b] = &items[..] else { return Ok(None) };
    let key = [key.to_string()];
    let Some(def) = accel
        .snapshot
        .indexes()
        .into_iter()
        .find(|d| d.is_point() && d.same_schema(entity, label, &key))
    else {
        return Ok(None);
    };
    let interrupt = || ex.check_interrupt();
    let ids = match (kind, a, b) {
        // A null argument makes the predicate null: nothing passes.
        (_, Value::Null, _) | (_, _, Value::Null) => Vec::new(),
        (SeekKind::Near, Value::Point(center), Value::Int(_) | Value::Float(_)) => {
            let radius = match b {
                Value::Int(n) => *n as f64,
                Value::Float(f) => *f,
                _ => unreachable!(),
            };
            accel.points.get(&accel.snapshot, &def, &interrupt)?.near(center, radius)
        }
        (SeekKind::WithinBBox, Value::Point(lo), Value::Point(hi)) => {
            accel.points.get(&accel.snapshot, &def, &interrupt)?.in_bbox(lo, hi)
        }
        _ => return Ok(None),
    };
    Ok(Some(ids))
}

/// The entities of the text index on `label`(`key`) whose value matches `needle` (`how`),
/// or `None` without one (or outside a read of a committed state).
pub(super) fn text_seek(
    ex: &Executor<'_>,
    entity: IndexEntity,
    label: &str,
    key: &str,
    how: TextMatch,
    needle: &str,
) -> Result<Option<Vec<u64>>> {
    let Some(accel) = ex.accel.as_ref() else {
        return Ok(None);
    };
    let key = [key.to_string()];
    let Some(def) = accel
        .snapshot
        .indexes()
        .into_iter()
        .find(|d| d.is_text() && d.same_schema(entity, label, &key))
    else {
        return Ok(None);
    };
    let interrupt = || ex.check_interrupt();
    Ok(Some(accel.trigrams.get(&accel.snapshot, &def, &interrupt)?.find(how, needle)))
}

/// Relationships found by an index seek, bound with both ends (see `Step::RelSeek`).
pub(super) struct RelSeekStep<'a> {
    pub(super) scope: Scope,
    pub(super) rel: usize,
    pub(super) left: usize,
    pub(super) left_var: &'a str,
    pub(super) right: usize,
    pub(super) right_var: &'a str,
    pub(super) pattern: &'a RelPattern,
    pub(super) left_node: &'a NodePattern,
    pub(super) right_node: &'a NodePattern,
    pub(super) dir: Direction,
    pub(super) sources: &'a [SeekSource],
    pub(super) composite: &'a [CompositeSeek],
    pub(super) used: Vec<usize>,
    pub(super) row: Row,
    pub(super) cands: Option<Scan<'a, RelId>>,
    /// The second way round of an undirected relationship, still to be reported.
    pub(super) pending: Option<(RelId, NodeId, NodeId)>,
}

impl<'a> RelSeekStep<'a> {
    /// The row for `rel` with ends `left` / `right`, if they match the pattern's nodes.
    pub(super) fn bind(&self, ex: &Executor<'_>, rel: RelId, left: NodeId, right: NodeId) -> Result<Option<Row>> {
        // `(a)-[r]->(a)`: both ends are one variable, so they must be one node.
        if self.left == self.right && left != right {
            return Ok(None);
        }
        if !node_ok(ex, left, self.left_node, self.left_var, None, &self.scope, &self.row)?
            || !node_ok(ex, right, self.right_node, self.right_var, None, &self.scope, &self.row)?
        {
            return Ok(None);
        }
        let mut r = self.row.clone();
        r[self.rel] = Value::Rel(rel);
        r[self.left] = Value::Node(left);
        r[self.right] = Value::Node(right);
        Ok(Some(r))
    }
}

impl<'a> Expander<'a> for RelSeekStep<'a> {
    fn begin(&mut self, ex: &'a Executor<'_>, row: Row) -> Result<()> {
        self.pending = None;
        let ids = seek_ids(ex, &self.scope, &row, IndexEntity::Relationship, self.sources, self.composite)?;
        self.cands = Some(match ids {
            Some(ids) => Box::new(ids.into_iter().map(|id| Ok(RelId(id)))),
            None => ex.store().all_relationships(), // no seek value: check every one
        });
        self.row = row;
        Ok(())
    }

    fn next_row(&mut self, ex: &'a Executor<'_>) -> Result<Option<Row>> {
        if let Some((rel, left, right)) = self.pending.take()
            && let Some(r) = self.bind(ex, rel, left, right)?
        {
            return Ok(Some(r));
        }
        let store = ex.store();
        while let Some(rel) = self.cands.as_mut().and_then(Iterator::next) {
            ex.check_interrupt()?;
            let rel = rel?;
            if is_used(&self.row, &self.used, rel) {
                continue;
            }
            let Some(t) = store.relationship_type(rel)? else { continue };
            if !self.pattern.types.contains(&t) || !rel_ok(ex, rel, self.pattern, &self.scope, &self.row)? {
                continue;
            }
            let Some((start, end)) = store.relationship_endpoints(rel)? else { continue };
            let (left, right) = match self.dir {
                Direction::Incoming => (end, start),
                _ => (start, end),
            };
            if self.dir == Direction::Both && start != end {
                self.pending = Some((rel, end, start));
            }
            if let Some(r) = self.bind(ex, rel, left, right)? {
                return Ok(Some(r));
            }
            if let Some((rel, left, right)) = self.pending.take()
                && let Some(r) = self.bind(ex, rel, left, right)?
            {
                return Ok(Some(r));
            }
        }
        Ok(None)
    }
}

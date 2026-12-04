//! The backtracking pattern matcher that query plans replaced, kept as the independent
//! side of the differential tests ([`super::legacy`]): a depth-first search that, for
//! each pattern part, picks a starting end, finds candidates for it, then expands
//! relationship by relationship. Relationship uniqueness holds across all parts of one
//! `MATCH`, as Cypher requires.

use std::collections::HashSet;
use std::rc::Rc;

use graphbuff_core::{Direction, Error, NodeId, Path, RelId, Result, Scan, Value};
use graphbuff_cypher::ast::{NodePattern, PatternPart, RelDirection, RelPattern, SetItem};

use crate::context::{Env, Executor, Frame, Row, Scope};
use crate::exec::{extend_scope, initial_bound};
use crate::ops::cypher_eq;
use crate::seek::{SeekHint, SeekKind};

/// Mutable state of one matching run.
pub(crate) struct MatchState {
    pub row: Vec<Value>,
    /// Which row slots hold a binding (pre-existing variables, or bound during this match).
    pub bound: Vec<bool>,
    /// Relationships already used by the current partial match.
    pub used: Vec<RelId>,
    /// Property constraints pushed down from `WHERE`, usable for index seeks.
    pub hints: Rc<Vec<SeekHint>>,
}

impl MatchState {
    pub fn new(row: Vec<Value>, bound: Vec<bool>) -> Self {
        MatchState {
            row,
            bound,
            used: Vec::new(),
            hints: Rc::default(),
        }
    }

    pub fn with_hints(mut self, hints: Rc<Vec<SeekHint>>) -> Self {
        self.hints = hints;
        self
    }
}

/// Called for each complete match; return `Ok(false)` to stop the search.
pub(crate) type Emit<'e> = dyn FnMut(&MatchState) -> Result<bool> + 'e;

/// A pattern part laid out in the order it will be traversed.
struct Plan<'p> {
    nodes: Vec<&'p NodePattern>,
    rels: Vec<(&'p RelPattern, Direction)>,
    reversed: bool,
}

/// Path trail of the part currently being matched (in traversal order).
#[derive(Default)]
struct Trail {
    nodes: Vec<NodeId>,
    rels: Vec<RelId>,
}

fn to_direction(d: RelDirection) -> Direction {
    match d {
        RelDirection::Right => Direction::Outgoing,
        RelDirection::Left => Direction::Incoming,
        RelDirection::Both => Direction::Both,
    }
}

impl Executor<'_> {
    /// Enumerates all matches of `parts` (starting at `idx`) extending `st`.
    pub(crate) fn match_parts(
        &self,
        scope: &Scope,
        parts: &[PatternPart],
        idx: usize,
        st: &mut MatchState,
        emit: &mut Emit<'_>,
    ) -> Result<bool> {
        if idx == parts.len() {
            return emit(st);
        }
        let part = &parts[idx];
        let plan = self.plan_part(scope, part, st);
        let first = plan.nodes[0];

        // Scans are lazy: a match that stops early (EXISTS, a pattern predicate) reads
        // only as much of the store as it needs.
        let candidates: Scan<'_, NodeId> = match self.bound_node(scope, first, st)? {
            Some(Some(id)) => Box::new(std::iter::once(Ok(id))),
            Some(None) => return Ok(true), // bound to null: nothing can match
            None => match self.index_candidates(first, scope, st)? {
                Some(ids) => Box::new(ids.into_iter().map(Ok)),
                None => self.scan(first),
            },
        };

        let mut trail = Trail::default();
        for c in candidates {
            self.check_interrupt()?;
            let c = c?;
            if !self.node_matches(c, first, scope, st)? {
                continue;
            }
            let saved = bind(scope, st, first.var.as_deref(), Value::Node(c));
            trail.nodes.push(c);
            let cont = self.match_steps(scope, parts, idx, &plan, 0, c, st, &mut trail, emit)?;
            trail.nodes.pop();
            unbind(st, saved);
            if !cont {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn plan_part<'p>(&self, scope: &Scope, part: &'p PatternPart, st: &MatchState) -> Plan<'p> {
        let mut nodes: Vec<&NodePattern> = vec![&part.start];
        let mut rels = Vec::new();
        for (r, n) in &part.chain {
            rels.push((r, to_direction(r.direction)));
            nodes.push(n);
        }
        let is_bound = |n: &NodePattern| {
            n.var
                .as_deref()
                .and_then(|v| scope.get(v))
                .is_some_and(|i| st.bound[i])
        };
        let bound_now = |name: &str| scope.get(name).is_some_and(|i| st.bound[i]);
        // Lower is cheaper: index seek, then the smallest label scan, then a full scan.
        let selectivity = |n: &NodePattern| {
            if self.seekable(n, &st.hints, &bound_now) {
                return 0;
            }
            n.labels
                .iter()
                .map(|l| self.store().label_count(l).saturating_add(1))
                .min()
                .unwrap_or(usize::MAX)
        };
        let (first, last) = (nodes[0], nodes[nodes.len() - 1]);
        let reverse = !rels.is_empty()
            && !is_bound(first)
            && (is_bound(last) || selectivity(last) < selectivity(first));
        if reverse {
            nodes.reverse();
            rels.reverse();
            for r in &mut rels {
                r.1 = r.1.reverse();
            }
        }
        Plan {
            nodes,
            rels,
            reversed: reverse,
        }
    }

    /// `Some(Some(id))` if the node variable is bound to a node, `Some(None)` if bound to
    /// null, `None` if unbound or anonymous.
    fn bound_node(
        &self,
        scope: &Scope,
        np: &NodePattern,
        st: &MatchState,
    ) -> Result<Option<Option<NodeId>>> {
        let Some(i) = np.var.as_deref().and_then(|v| scope.get(v)) else {
            return Ok(None);
        };
        if !st.bound[i] {
            return Ok(None);
        }
        match &st.row[i] {
            Value::Node(id) => Ok(Some(Some(*id))),
            Value::Null => Ok(Some(None)),
            other => Err(Error::Type(format!(
                "variable `{}` is already bound to a {}, expected a node",
                np.var.as_deref().unwrap_or_default(),
                other.type_name()
            ))),
        }
    }

    /// Candidate nodes for `np` from the most selective usable index, if any.
    fn index_candidates(
        &self,
        np: &NodePattern,
        scope: &Scope,
        st: &MatchState,
    ) -> Result<Option<Vec<NodeId>>> {
        if np.labels.is_empty() {
            return Ok(None);
        }
        let store = self.store();
        let bound_now = |name: &str| scope.get(name).is_some_and(|i| st.bound[i]);
        let env = Env::new(scope, &st.row);
        let mut best: Option<Vec<NodeId>> = None;
        for (key, kind, expr) in self.seek_sources(np, &st.hints) {
            let Some(label) = np.labels.iter().find(|l| store.has_index(l, &key)) else {
                continue;
            };
            if !Self::deps_bound(&expr, &bound_now) {
                continue;
            }
            // Errors are left for the full WHERE / property check to report.
            let Ok(v) = self.eval(&expr, &env) else {
                continue;
            };
            let values = match (kind, v) {
                (SeekKind::Eq, v) => vec![v],
                (SeekKind::In, Value::List(items)) => std::sync::Arc::unwrap_or_clone(items),
                (SeekKind::In, Value::Null) => Vec::new(),
                (SeekKind::In, _) => continue,
                (_, _) => continue,
            };
            let mut ids = Vec::new();
            for v in &values {
                ids.extend(store.index_seek(label, &key, v)?.unwrap_or_default());
            }
            if values.len() > 1 {
                ids.sort_unstable();
                ids.dedup();
            }
            if best.as_ref().is_none_or(|b| ids.len() < b.len()) {
                best = Some(ids);
            }
        }
        Ok(best)
    }

    /// Orders comma-separated pattern parts so that each part is, where possible,
    /// connected to already-bound variables or able to start with an index seek.
    pub(crate) fn order_parts(
        &self,
        parts: &[PatternPart],
        bound: &HashSet<String>,
        hints: &[SeekHint],
    ) -> Vec<PatternPart> {
        let mut placed = bound.clone();
        let mut remaining: Vec<&PatternPart> = parts.iter().collect();
        let mut out = Vec::with_capacity(parts.len());
        while !remaining.is_empty() {
            let is_bound = |name: &str| placed.contains(name);
            let score = |p: &PatternPart| -> usize {
                let mut nodes = vec![&p.start];
                nodes.extend(p.chain.iter().map(|(_, n)| n));
                if nodes.iter().any(|n| n.var.as_deref().is_some_and(is_bound)) {
                    return 0;
                }
                let ends = [nodes[0], nodes[nodes.len() - 1]];
                if ends.iter().any(|n| self.seekable(n, hints, &is_bound)) {
                    return 1;
                }
                if ends.iter().any(|n| !n.labels.is_empty()) {
                    2
                } else {
                    3
                }
            };
            let best = (0..remaining.len())
                .min_by_key(|i| score(remaining[*i]))
                .unwrap_or(0);
            let part = remaining.remove(best);
            for v in part.variables() {
                placed.insert(v.to_string());
            }
            out.push(part.clone());
        }
        out
    }

    /// Whether `np` could start with an index seek, given which variables are bound.
    pub(crate) fn seekable(
        &self,
        np: &NodePattern,
        hints: &[SeekHint],
        is_bound: &dyn Fn(&str) -> bool,
    ) -> bool {
        if np.labels.is_empty() {
            return false;
        }
        self.seek_sources(np, hints).iter().any(|(key, kind, e)| {
            kind.is_exact()
                && Self::deps_bound(e, is_bound)
                && np.labels.iter().any(|l| self.store().has_index(l, key))
        })
    }

    fn scan(&self, np: &NodePattern) -> Scan<'_, NodeId> {
        let store = self.store();
        match np.labels.iter().min_by_key(|l| store.label_count(l)) {
            Some(label) => store.nodes_with_label(label),
            None => store.all_nodes(),
        }
    }

    fn props_match(
        &self,
        expected: &Option<graphbuff_cypher::ast::Expr>,
        scope: &Scope,
        st: &MatchState,
        get: impl Fn(&str) -> Result<Option<Value>>,
    ) -> Result<bool> {
        let Some(expr) = expected else {
            return Ok(true);
        };
        let map = self.eval_map(expr, &Env::new(scope, &st.row))?;
        for (k, v) in &map {
            let actual = get(k)?.unwrap_or_default();
            if cypher_eq(&actual, v) != Some(true) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn node_matches(
        &self,
        id: NodeId,
        np: &NodePattern,
        scope: &Scope,
        st: &MatchState,
    ) -> Result<bool> {
        match self.bound_node(scope, np, st)? {
            Some(Some(b)) if b != id => return Ok(false),
            Some(None) => return Ok(false),
            _ => {}
        }
        let store = self.store();
        for l in &np.labels {
            if !store.node_has_label(id, l)? {
                return Ok(false);
            }
        }
        if let Some(e) = &np.label_expr
            && !e.matches(&store.node_labels(id)?)
        {
            return Ok(false);
        }
        self.props_match(&np.props, scope, st, |k| store.node_property(id, k))
    }

    fn rel_props_match(
        &self,
        id: RelId,
        rp: &RelPattern,
        scope: &Scope,
        st: &MatchState,
    ) -> Result<bool> {
        let store = self.store();
        if let Some(e) = &rp.type_expr {
            let t: Vec<String> = store.relationship_type(id)?.into_iter().collect();
            if !e.matches(&t) {
                return Ok(false);
            }
        }
        self.props_match(&rp.props, scope, st, |k| store.relationship_property(id, k))
    }

    #[allow(clippy::too_many_arguments)]
    fn match_steps(
        &self,
        scope: &Scope,
        parts: &[PatternPart],
        idx: usize,
        plan: &Plan,
        step: usize,
        cur: NodeId,
        st: &mut MatchState,
        trail: &mut Trail,
        emit: &mut Emit<'_>,
    ) -> Result<bool> {
        self.check_interrupt()?;
        if step == plan.rels.len() {
            let path_saved = match &parts[idx].var {
                Some(pv) => {
                    let mut path = Path {
                        nodes: trail.nodes.clone(),
                        rels: trail.rels.clone(),
                    };
                    if plan.reversed {
                        path.nodes.reverse();
                        path.rels.reverse();
                    }
                    bind(scope, st, Some(pv), Value::Path(path))
                }
                None => None,
            };
            let cont = self.match_parts(scope, parts, idx + 1, st, emit)?;
            unbind(st, path_saved);
            return Ok(cont);
        }

        let (rp, dir) = plan.rels[step];
        let target = plan.nodes[step + 1];

        if let Some(len) = rp.length {
            let seg_start = trail.rels.len();
            return self.expand_var_length(
                scope, parts, idx, plan, step, cur, len.min, len.max, seg_start, st, trail, emit,
            );
        }

        let rel_slot = rp.var.as_deref().and_then(|v| scope.get(v));
        let bound_rel = match rel_slot.filter(|i| st.bound[*i]) {
            Some(i) => match &st.row[i] {
                Value::Rel(r) => Some(*r),
                Value::Null => return Ok(true),
                other => {
                    return Err(Error::Type(format!(
                        "variable `{}` is already bound to a {}, expected a relationship",
                        rp.var.as_deref().unwrap_or_default(),
                        other.type_name()
                    )));
                }
            },
            None => None,
        };

        for exp in self.store().expand(cur, dir, &rp.types) {
            let exp = exp?;
            if st.used.contains(&exp.rel) || bound_rel.is_some_and(|b| b != exp.rel) {
                continue;
            }
            if !self.rel_props_match(exp.rel, rp, scope, st)?
                || !self.node_matches(exp.other, target, scope, st)?
            {
                continue;
            }
            let r_saved = bind(scope, st, rp.var.as_deref(), Value::Rel(exp.rel));
            let n_saved = bind(scope, st, target.var.as_deref(), Value::Node(exp.other));
            st.used.push(exp.rel);
            trail.rels.push(exp.rel);
            trail.nodes.push(exp.other);
            let cont = self.match_steps(
                scope,
                parts,
                idx,
                plan,
                step + 1,
                exp.other,
                st,
                trail,
                emit,
            )?;
            trail.nodes.pop();
            trail.rels.pop();
            st.used.pop();
            unbind(st, n_saved);
            unbind(st, r_saved);
            if !cont {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_var_length(
        &self,
        scope: &Scope,
        parts: &[PatternPart],
        idx: usize,
        plan: &Plan,
        step: usize,
        cur: NodeId,
        min: u64,
        max: Option<u64>,
        seg_start: usize,
        st: &mut MatchState,
        trail: &mut Trail,
        emit: &mut Emit<'_>,
    ) -> Result<bool> {
        let (rp, dir) = plan.rels[step];
        let target = plan.nodes[step + 1];
        let depth = (trail.rels.len() - seg_start) as u64;

        if depth >= min && self.node_matches(cur, target, scope, st)? {
            let mut seg: Vec<RelId> = trail.rels[seg_start..].to_vec();
            if plan.reversed {
                seg.reverse();
            }
            let seg_value = Value::list(seg.into_iter().map(Value::Rel).collect());
            let rel_slot = rp.var.as_deref().and_then(|v| scope.get(v));
            let rel_ok = match rel_slot.filter(|i| st.bound[*i]) {
                Some(i) => st.row[i] == seg_value,
                None => true,
            };
            if rel_ok {
                let r_saved = bind(scope, st, rp.var.as_deref(), seg_value);
                let n_saved = bind(scope, st, target.var.as_deref(), Value::Node(cur));
                let cont =
                    self.match_steps(scope, parts, idx, plan, step + 1, cur, st, trail, emit)?;
                unbind(st, n_saved);
                unbind(st, r_saved);
                if !cont {
                    return Ok(false);
                }
            }
        }

        if max.is_some_and(|m| depth >= m) {
            return Ok(true);
        }
        for exp in self.store().expand(cur, dir, &rp.types) {
            let exp = exp?;
            if st.used.contains(&exp.rel) || !self.rel_props_match(exp.rel, rp, scope, st)? {
                continue;
            }
            st.used.push(exp.rel);
            trail.rels.push(exp.rel);
            trail.nodes.push(exp.other);
            let cont = self.expand_var_length(
                scope, parts, idx, plan, step, exp.other, min, max, seg_start, st, trail, emit,
            )?;
            trail.nodes.pop();
            trail.rels.pop();
            st.used.pop();
            if !cont {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

/// Binds `var` to `value` if it isn't bound yet; returns the slot to restore later.
fn bind(scope: &Scope, st: &mut MatchState, var: Option<&str>, value: Value) -> Option<usize> {
    let i = scope.get(var?)?;
    if st.bound[i] {
        return None;
    }
    st.row[i] = value;
    st.bound[i] = true;
    Some(i)
}

fn unbind(st: &mut MatchState, saved: Option<usize>) {
    if let Some(i) = saved {
        st.row[i] = Value::Null;
        st.bound[i] = false;
    }
}

impl Executor<'_> {
    /// `MERGE` the old way: its matches found by this matcher, the rest shared with
    /// [`Executor::exec_merge`].
    pub(crate) fn exec_merge_legacy(
        &mut self,
        pattern: &PatternPart,
        on_create: &[SetItem],
        on_match: &[SetItem],
        frame: Frame,
    ) -> Result<Frame> {
        let (scope, old_len) = extend_scope(frame.scope, std::iter::once(pattern));
        let find = |ex: &Executor<'_>, row: &Row| -> Result<Vec<Row>> {
            let mut matches = Vec::new();
            let mut st = MatchState::new(row.clone(), initial_bound(old_len, scope.len()));
            ex.match_parts(&scope, std::slice::from_ref(pattern), 0, &mut st, &mut |st| {
                matches.push(st.row.clone());
                Ok(true)
            })?;
            Ok(matches)
        };
        self.merge_rows(pattern, on_create, on_match, scope.clone(), old_len, frame.rows, &find)
    }
}

impl SeekKind {
    /// Equality-style seeks (`=`, `IN`) find few nodes; the others find ranges.
    fn is_exact(self) -> bool {
        matches!(self, SeekKind::Eq | SeekKind::In)
    }
}

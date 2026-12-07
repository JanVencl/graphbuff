//! Expansions: single-hop, variable-length and shortest paths.

use super::*;
use graphbuff_core::idhash::{IdMap, IdSet};

/// What a single-hop and a variable-length expansion share.
pub(super) struct ExpandCommon<'a> {
    pub(super) scope: Scope,
    pub(super) from: usize,
    pub(super) rel: usize,
    pub(super) rel_var: &'a str,
    pub(super) to: usize,
    pub(super) to_var: &'a str,
    pub(super) pattern: &'a RelPattern,
    pub(super) node: &'a NodePattern,
    pub(super) dir: graphbuff_core::Direction,
    pub(super) rel_bound: bool,
    pub(super) to_bound: bool,
    pub(super) used: Vec<usize>,
}

impl ExpandCommon<'_> {
    pub(super) fn start_node(&self, row: &[Value]) -> Option<NodeId> {
        match row[self.from] {
            Value::Node(id) => Some(id),
            _ => None,
        }
    }

    pub(super) fn target_ok(&self, ex: &Executor<'_>, id: NodeId, row: &[Value]) -> Result<bool> {
        let bound = self.to_bound.then_some(self.to);
        node_ok(ex, id, self.node, self.to_var, bound, &self.scope, row)
    }
}

pub(super) struct ExpandStep<'a> {
    pub(super) c: ExpandCommon<'a>,
    pub(super) row: Row,
    pub(super) adj: Option<Adjacency<'a>>,
    /// The relationship a bound relationship variable holds.
    pub(super) only: Option<RelId>,
}

impl<'a> Expander<'a> for ExpandStep<'a> {
    fn begin(&mut self, ex: &'a Executor<'_>, row: Row) -> Result<()> {
        self.adj = None;
        self.only = None;
        if self.c.rel_bound {
            match &row[self.c.rel] {
                Value::Rel(r) => self.only = Some(*r),
                Value::Null => {
                    self.row = row;
                    return Ok(());
                }
                other => {
                    return Err(Error::Type(format!(
                        "variable `{}` is already bound to a {}, expected a relationship",
                        self.c.rel_var,
                        other.type_name()
                    )));
                }
            }
        }
        if let Some(from) = self.c.start_node(&row) {
            self.adj = Some(ex.store().expand(from, self.c.dir, &self.c.pattern.types));
        }
        self.row = row;
        Ok(())
    }

    fn next_row(&mut self, ex: &'a Executor<'_>) -> Result<Option<Row>> {
        let Some(adj) = &mut self.adj else {
            return Ok(None);
        };
        for exp in adj {
            let exp = exp?;
            if is_used(&self.row, &self.c.used, exp.rel) || self.only.is_some_and(|b| b != exp.rel) {
                continue;
            }
            if !rel_ok(ex, exp.rel, self.c.pattern, &self.c.scope, &self.row)?
                || !self.c.target_ok(ex, exp.other, &self.row)?
            {
                continue;
            }
            let mut r = self.row.clone();
            if !self.c.rel_bound {
                r[self.c.rel] = Value::Rel(exp.rel);
            }
            if !self.c.to_bound {
                r[self.c.to] = Value::Node(exp.other);
            }
            return Ok(Some(r));
        }
        Ok(None)
    }
}

/// A depth-first walk over paths of `min..=max` relationships. Paths are reported in
/// pre-order (a path before its extensions), in adjacency order, as before.
pub(super) struct VarExpandStep<'a> {
    pub(super) c: ExpandCommon<'a>,
    pub(super) min: u64,
    pub(super) max: Option<u64>,
    pub(super) reversed: bool,
    pub(super) row: Row,
    /// One adjacency iterator per depth (index = depth).
    pub(super) stack: Vec<Adjacency<'a>>,
    /// Relationships of the current path, in traversal order.
    pub(super) rels: Vec<RelId>,
    /// The node just reached, still to be reported and expanded.
    pub(super) visit: Option<NodeId>,
}

impl<'a> Expander<'a> for VarExpandStep<'a> {
    fn begin(&mut self, _: &'a Executor<'_>, row: Row) -> Result<()> {
        self.stack.clear();
        self.rels.clear();
        self.visit = self.c.start_node(&row);
        self.row = row;
        Ok(())
    }

    fn next_row(&mut self, ex: &'a Executor<'_>) -> Result<Option<Row>> {
        loop {
            ex.check_interrupt()?;
            if let Some(node) = self.visit.take() {
                let depth = self.rels.len() as u64;
                self.stack.push(if self.max.is_some_and(|m| depth >= m) {
                    Box::new(std::iter::empty())
                } else {
                    ex.store().expand(node, self.c.dir, &self.c.pattern.types)
                });
                if depth >= self.min && self.c.target_ok(ex, node, &self.row)? {
                    let mut seg = self.rels.clone();
                    if self.reversed {
                        seg.reverse();
                    }
                    let seg = Value::list(seg.into_iter().map(Value::Rel).collect());
                    if !self.c.rel_bound || self.row[self.c.rel] == seg {
                        let mut r = self.row.clone();
                        if !self.c.rel_bound {
                            r[self.c.rel] = seg;
                        }
                        if !self.c.to_bound {
                            r[self.c.to] = Value::Node(node);
                        }
                        return Ok(Some(r));
                    }
                }
                continue;
            }
            let Some(top) = self.stack.last_mut() else {
                return Ok(None);
            };
            match top.next() {
                None => {
                    self.stack.pop();
                    if !self.stack.is_empty() {
                        self.rels.pop();
                    }
                }
                Some(exp) => {
                    let exp = exp?;
                    if self.rels.contains(&exp.rel)
                        || is_used(&self.row, &self.c.used, exp.rel)
                        || !rel_ok(ex, exp.rel, self.c.pattern, &self.c.scope, &self.row)?
                    {
                        continue;
                    }
                    self.rels.push(exp.rel);
                    self.visit = Some(exp.other);
                }
            }
        }
    }
}

/// `shortestPath` / `allShortestPaths` from the node in `from` to the node in `to`.
///
/// Without predicates: a bidirectional breadth-first search that always grows the side
/// with the smaller frontier by one whole level, and stops at the first level where the
/// sides meet. Every node remembers how it was first reached (for `all`: every way it was
/// reached at that depth), and the paths are read back from the meeting nodes.
///
/// With predicates (`WHERE` conjuncts on the path or its relationships), the shortest path
/// that passes them may be longer than the shortest path. Paths are then tried by length,
/// from the shortest distance up, depth first, pruned by each node's distance to the end.
/// This can take exponential time when the predicates reject many paths.
pub(super) struct ShortestStep<'a> {
    pub(super) scope: Scope,
    pub(super) from: usize,
    pub(super) from_var: &'a str,
    pub(super) to: usize,
    pub(super) to_var: &'a str,
    pub(super) rel: usize,
    /// The relationship column holds a list (`*` in the pattern).
    pub(super) list: bool,
    pub(super) path: Option<usize>,
    pub(super) pattern: &'a RelPattern,
    pub(super) dir: graphbuff_core::Direction,
    pub(super) all: bool,
    pub(super) min: u64,
    pub(super) max: Option<u64>,
    pub(super) used: Vec<usize>,
    pub(super) predicates: &'a [Expr],
    pub(super) row: Row,
    pub(super) found: std::vec::IntoIter<Row>,
}

/// Per node reached by one side of the search: its depth and how it was reached (the
/// previous node and the relationship; none for the side's own end).
pub(super) type Reached = IdMap<NodeId, (u64, Vec<(NodeId, RelId)>)>;

impl<'a> ShortestStep<'a> {
    /// Relationships from `node` in `dir` that the pattern allows, with their other ends.
    pub(super) fn neighbors(&self, ex: &Executor<'_>, node: NodeId, dir: graphbuff_core::Direction) -> Result<Vec<(RelId, NodeId)>> {
        ex.check_interrupt()?;
        let mut out = Vec::new();
        for exp in ex.store().expand(node, dir, &self.pattern.types) {
            let exp = exp?;
            if is_used(&self.row, &self.used, exp.rel) || !rel_ok(ex, exp.rel, self.pattern, &self.scope, &self.row)? {
                continue;
            }
            out.push((exp.rel, exp.other));
        }
        Ok(out)
    }

    /// The row with `path` bound, if it passes the predicates.
    pub(super) fn bind(&self, ex: &Executor<'_>, path: Path) -> Result<Option<Row>> {
        let mut r = self.row.clone();
        r[self.rel] = if self.list {
            Value::list(path.rels.iter().map(|&id| Value::Rel(id)).collect())
        } else {
            match path.rels.first() {
                Some(&id) => Value::Rel(id),
                None => Value::Null,
            }
        };
        if let Some(p) = self.path {
            r[p] = Value::Path(path);
        }
        for e in self.predicates {
            if !ex.eval_predicate(e, &Env::new(&self.scope, &r))? {
                return Ok(None);
            }
        }
        Ok(Some(r))
    }

    pub(super) fn search(&self, ex: &Executor<'_>, a: NodeId, b: NodeId) -> Result<Vec<Row>> {
        if a == b {
            // Only the empty path; a path back to the start is never the shortest.
            if self.min > 0 {
                return Ok(Vec::new());
            }
            let empty = Path {
                nodes: vec![a],
                rels: Vec::new(),
            };
            return Ok(self.bind(ex, empty)?.into_iter().collect());
        }
        if self.predicates.is_empty() {
            let mut rows = Vec::new();
            for path in self.bfs(ex, a, b)? {
                rows.extend(self.bind(ex, path)?);
            }
            return Ok(rows);
        }
        self.filtered(ex, a, b)
    }

    pub(super) fn bfs(&self, ex: &Executor<'_>, a: NodeId, b: NodeId) -> Result<Vec<Path>> {
        let mut seen: [Reached; 2] = [IdMap::default(), IdMap::default()];
        seen[0].insert(a, (0, Vec::new()));
        seen[1].insert(b, (0, Vec::new()));
        let mut frontier = [vec![a], vec![b]];
        let mut depth = [0u64; 2];
        loop {
            if self.max.is_some_and(|m| depth[0] + depth[1] >= m) {
                return Ok(Vec::new());
            }
            let side = if frontier[0].len() <= frontier[1].len() { 0 } else { 1 };
            if frontier[side].is_empty() {
                return Ok(Vec::new());
            }
            let d = depth[side] + 1;
            let dir = if side == 0 { self.dir } else { self.dir.reverse() };
            let mut next = Vec::new();
            for &u in &frontier[side] {
                for (r, v) in self.neighbors(ex, u, dir)? {
                    match seen[side].get_mut(&v) {
                        Some((dv, how)) => {
                            if *dv == d && self.all {
                                how.push((u, r));
                            }
                        }
                        None => {
                            seen[side].insert(v, (d, vec![(u, r)]));
                            next.push(v);
                        }
                    }
                }
            }
            depth[side] = d;
            // Nodes of the new level the other side reached: all at the other side's
            // current depth, or the sides would have met at an earlier level.
            let meets: Vec<NodeId> = next.iter().copied().filter(|v| seen[1 - side].contains_key(v)).collect();
            frontier[side] = next;
            if meets.is_empty() {
                continue;
            }
            let mut paths = Vec::new();
            for m in meets {
                let ends = halves(&seen[1], m, self.all);
                for (n0, r0) in halves(&seen[0], m, self.all) {
                    for (n1, r1) in &ends {
                        // n0: m back to a; n1: m on to b.
                        let mut nodes: Vec<NodeId> = n0.iter().rev().copied().collect();
                        nodes.extend(n1.iter().skip(1));
                        let mut rels: Vec<RelId> = r0.iter().rev().copied().collect();
                        rels.extend(r1);
                        paths.push(Path { nodes, rels });
                        if !self.all {
                            return Ok(paths);
                        }
                    }
                }
            }
            return Ok(paths);
        }
    }

    /// The shortest paths that pass the predicates (see the type's documentation).
    pub(super) fn filtered(&self, ex: &Executor<'_>, a: NodeId, b: NodeId) -> Result<Vec<Row>> {
        // Distances to `b`, and the relationships near it (no path is longer).
        let back = self.dir.reverse();
        let mut dist: IdMap<NodeId, u64> = IdMap::from_iter([(b, 0)]);
        let mut rels: IdSet<RelId> = IdSet::default();
        let mut frontier = vec![b];
        let mut d = 0;
        while !frontier.is_empty() && self.max.is_none_or(|m| d < m) {
            d += 1;
            let mut next = Vec::new();
            for &u in &frontier {
                for (r, v) in self.neighbors(ex, u, back)? {
                    rels.insert(r);
                    if let std::collections::hash_map::Entry::Vacant(e) = dist.entry(v) {
                        e.insert(d);
                        next.push(v);
                    }
                }
            }
            frontier = next;
        }
        let Some(&shortest) = dist.get(&a) else {
            return Ok(Vec::new());
        };
        let longest = self.max.unwrap_or(u64::MAX).min(rels.len() as u64);
        for len in shortest.max(1)..=longest {
            let mut found = Vec::new();
            let mut path = Path {
                nodes: vec![a],
                rels: Vec::new(),
            };
            self.walk(ex, b, len, &dist, &mut path, &mut found)?;
            if !found.is_empty() {
                return Ok(found);
            }
        }
        Ok(Vec::new())
    }

    /// Extends `path` depth first to every path of `len` relationships that ends at `b`
    /// and passes the predicates. Returns `true` to stop (one was found and only one is
    /// wanted).
    pub(super) fn walk(
        &self,
        ex: &Executor<'_>,
        b: NodeId,
        len: u64,
        dist: &IdMap<NodeId, u64>,
        path: &mut Path,
        found: &mut Vec<Row>,
    ) -> Result<bool> {
        let here = *path.nodes.last().expect("a path has a node");
        let depth = path.rels.len() as u64;
        if depth == len {
            if here == b
                && let Some(row) = self.bind(ex, path.clone())?
            {
                found.push(row);
                return Ok(!self.all);
            }
            return Ok(false);
        }
        for (r, v) in self.neighbors(ex, here, self.dir)? {
            if path.rels.contains(&r) || dist.get(&v).is_none_or(|&dv| depth + 1 + dv > len) {
                continue;
            }
            path.rels.push(r);
            path.nodes.push(v);
            let stop = self.walk(ex, b, len, dist, path, found)?;
            path.rels.pop();
            path.nodes.pop();
            if stop {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

/// The ways back from `m` to the end of one search side: nodes from `m` to that end, and
/// the relationships between them. Only the first way unless `all`.
pub(super) fn halves(seen: &Reached, m: NodeId, all: bool) -> Vec<(Vec<NodeId>, Vec<RelId>)> {
    let how = &seen[&m].1;
    if how.is_empty() {
        return vec![(vec![m], Vec::new())];
    }
    let mut out = Vec::new();
    for &(prev, r) in if all { &how[..] } else { &how[..1] } {
        for (mut nodes, mut rels) in halves(seen, prev, all) {
            nodes.insert(0, m);
            rels.insert(0, r);
            out.push((nodes, rels));
        }
    }
    out
}

impl<'a> Expander<'a> for ShortestStep<'a> {
    fn begin(&mut self, ex: &'a Executor<'_>, row: Row) -> Result<()> {
        self.row = row;
        let a = bound_node(&self.row[self.from], self.from_var)?;
        let b = bound_node(&self.row[self.to], self.to_var)?;
        self.found = match (a, b) {
            (Some(a), Some(b)) => self.search(ex, a, b)?,
            _ => Vec::new(),
        }
        .into_iter();
        Ok(())
    }

    fn next_row(&mut self, _: &'a Executor<'_>) -> Result<Option<Row>> {
        Ok(self.found.next())
    }
}

/// A variable-length expansion whose end nodes are needed once each (`Step::Expand` with
/// `distinct`): the nodes at the end of some path of `min..=max` relationships, without
/// enumerating the paths. The relationship column stays null.
///
/// Paths may not repeat a relationship (they are trails), while a breadth-first search
/// finds walks. The two agree in most cases, which the search confirms directly:
///
/// * a node other than the start first reached at depth `d` with `min <= d <= max`: the
///   shortest walk to it repeats no node, so it is a path of a length in range;
/// * with `min = 0`, the start itself (the path of length 0);
/// * directed, the start first reached again at depth `g` with `min <= g <= max`: the
///   shortest closed walk through it is a simple cycle.
///
/// What is left, nodes only reached closer than `min` (and the start), is first narrowed
/// to nodes some walk of a length in range reaches (breadth first with a set per depth),
/// and those are then confirmed by a depth-first walk over the trails, as the full
/// expansion does, which stops once all are confirmed.
pub(super) struct PruneExpandStep<'a> {
    pub(super) c: ExpandCommon<'a>,
    pub(super) min: u64,
    pub(super) max: Option<u64>,
    pub(super) row: Row,
    pub(super) found: std::vec::IntoIter<NodeId>,
}

impl<'a> PruneExpandStep<'a> {
    /// The nodes one relationship from `node` that the pattern allows.
    fn neighbours(&self, ex: &'a Executor<'_>, node: NodeId, out: &mut Vec<NodeId>) -> Result<()> {
        for exp in ex.store().expand(node, self.c.dir, &self.c.pattern.types) {
            let exp = exp?;
            if rel_ok(ex, exp.rel, self.c.pattern, &self.c.scope, &self.row)? {
                out.push(exp.other);
            }
        }
        Ok(())
    }

    /// The next breadth-first level: the nodes one relationship from `level`.
    fn step(&self, ex: &'a Executor<'_>, level: &[NodeId]) -> Result<Vec<NodeId>> {
        let mut next = Vec::new();
        let mut seen = IdSet::default();
        let mut buf = Vec::new();
        for &n in level {
            ex.check_interrupt()?;
            buf.clear();
            self.neighbours(ex, n, &mut buf)?;
            next.extend(buf.iter().copied().filter(|o| seen.insert(*o)));
        }
        Ok(next)
    }

    fn reach(&self, ex: &'a Executor<'_>, start: NodeId) -> Result<Vec<NodeId>> {
        let (min, max) = (self.min, self.max);
        if max.is_some_and(|m| m < min) {
            return Ok(Vec::new());
        }
        // Breadth first, each node once: its distance, and when the start is reached again.
        let mut dist: IdMap<NodeId, u64> = IdMap::from_iter([(start, 0)]);
        let mut order: Vec<NodeId> = Vec::new();
        let mut back: Option<u64> = None;
        let mut frontier = vec![start];
        let mut depth = 0;
        let mut buf = Vec::new();
        while !frontier.is_empty() && max.is_none_or(|m| depth < m) {
            depth += 1;
            let mut next = Vec::new();
            for &n in &frontier {
                ex.check_interrupt()?;
                buf.clear();
                self.neighbours(ex, n, &mut buf)?;
                for &o in &buf {
                    if o == start && back.is_none() {
                        back = Some(depth);
                    }
                    if let std::collections::hash_map::Entry::Vacant(e) = dist.entry(o) {
                        e.insert(depth);
                        order.push(o);
                        next.push(o);
                    }
                }
            }
            frontier = next;
        }
        let directed = self.c.dir != graphbuff_core::Direction::Both;
        let mut out: Vec<NodeId> = Vec::new();
        let mut pending: IdSet<NodeId> = IdSet::default();
        if min == 0 || (directed && back.is_some_and(|g| g >= min)) {
            out.push(start);
        } else if back.is_some() {
            pending.insert(start);
        }
        for &n in &order {
            if dist[&n] >= min {
                out.push(n);
            } else {
                pending.insert(n);
            }
        }
        if pending.is_empty() {
            return Ok(out);
        }
        // Walks of a length in range: the level at depth `min`, then on to `max`.
        let mut level = vec![start];
        for _ in 0..min {
            level = self.step(ex, &level)?;
        }
        let mut walked: IdSet<NodeId> = level.iter().copied().collect();
        let mut d = min;
        while !level.is_empty() && max.is_none_or(|m| d < m) {
            level = self.step(ex, &level)?;
            d += 1;
            // Unbounded: the levels from here on only matter as a set.
            if max.is_none() {
                level.retain(|n| !walked.contains(n));
            }
            walked.extend(level.iter().copied());
        }
        pending.retain(|n| walked.contains(n));
        // Trails, depth first, until every node left is confirmed.
        let mut stack: Vec<Adjacency<'a>> = vec![ex.store().expand(start, self.c.dir, &self.c.pattern.types)];
        let mut rels: Vec<RelId> = Vec::new();
        while !pending.is_empty() {
            let Some(top) = stack.last_mut() else { break };
            match top.next() {
                None => {
                    stack.pop();
                    rels.pop();
                }
                Some(exp) => {
                    ex.check_interrupt()?;
                    let exp = exp?;
                    if rels.contains(&exp.rel) || !rel_ok(ex, exp.rel, self.c.pattern, &self.c.scope, &self.row)? {
                        continue;
                    }
                    rels.push(exp.rel);
                    let depth = rels.len() as u64;
                    if depth >= min && pending.remove(&exp.other) {
                        out.push(exp.other);
                    }
                    stack.push(if max.is_some_and(|m| depth >= m) {
                        Box::new(std::iter::empty())
                    } else {
                        ex.store().expand(exp.other, self.c.dir, &self.c.pattern.types)
                    });
                }
            }
        }
        Ok(out)
    }
}

impl<'a> Expander<'a> for PruneExpandStep<'a> {
    fn begin(&mut self, ex: &'a Executor<'_>, row: Row) -> Result<()> {
        self.row = row;
        let found = match self.c.start_node(&self.row) {
            Some(start) => self.reach(ex, start)?,
            None => Vec::new(),
        };
        self.found = found.into_iter();
        Ok(())
    }

    fn next_row(&mut self, ex: &'a Executor<'_>) -> Result<Option<Row>> {
        for node in self.found.by_ref() {
            if self.c.target_ok(ex, node, &self.row)? {
                let mut r = self.row.clone();
                r[self.c.to] = Value::Node(node);
                return Ok(Some(r));
            }
        }
        Ok(None)
    }
}

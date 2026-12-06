//! Planning `MATCH`: pattern parts into steps, start choice, index and relationship
//! seeks, and filter placement.

use super::*;

pub(super) fn to_direction(d: RelDirection) -> Direction {
    match d {
        RelDirection::Right => Direction::Outgoing,
        RelDirection::Left => Direction::Incoming,
        RelDirection::Both => Direction::Both,
    }
}

/// Hidden column names cannot clash with Cypher variables.
pub(super) fn is_hidden(name: &str) -> bool {
    name.starts_with('\u{0}')
}

pub(super) fn plan_match(
    ex: &Executor,
    patterns: &[PatternPart],
    search: Option<VectorSearch>,
    where_: Option<&Expr>,
    bound: &[String],
) -> Result<MatchPlan> {
    let mut named: Vec<String> = Vec::new();
    for v in patterns.iter().flat_map(PatternPart::variables) {
        if !bound.iter().any(|b| b == v) && !named.iter().any(|n| n == v) {
            named.push(v.to_string());
        }
    }
    named.extend(search.iter().filter_map(|s| s.score.clone()));
    // Variables whose properties index seeks may constrain: nodes, and single relationships.
    let mut seek_vars: HashSet<&str> = patterns
        .iter()
        .flat_map(|p| std::iter::once(&p.start).chain(p.chain.iter().map(|(_, n)| n)))
        .filter_map(|n| n.var.as_deref())
        .collect();
    seek_vars.extend(
        patterns
            .iter()
            .flat_map(|p| p.chain.iter().map(|(r, _)| r))
            .filter(|r| r.length.is_none())
            .filter_map(|r| r.var.as_deref()),
    );
    let hints = extract_hints(where_, &seek_vars);
    let mut placed: HashSet<String> = bound.iter().cloned().collect();
    // A search binds its variable before the pattern, which then starts from it (or, for a
    // relationship, says no more than the search checks).
    placed.extend(search.iter().flat_map(VectorSearch::binds).map(str::to_string));
    let patterns = if search.as_ref().is_some_and(|s| s.rel.is_some()) { &[] } else { patterns };
    let mut hidden: Vec<String> = Vec::new();
    // Per part: its steps, what was bound before it, its relationship columns, and
    // whether it is independent of everything before it (a join candidate).
    type PartSteps = (Vec<Step>, HashSet<String>, Vec<String>, bool);
    let mut parts: Vec<PartSteps> = Vec::new();
    let mut rels_so_far: Vec<String> = Vec::new();
    // Shortest-path parts go last: they search between endpoints the others bind.
    let (shortest, mut remaining): (Vec<&PatternPart>, Vec<&PatternPart>) =
        patterns.iter().partition(|p| p.shortest.is_some());
    let estimator = Estimator { ex };
    while !remaining.is_empty() {
        // The next part and its direction: the cheapest by estimated rows over its steps,
        // given what is bound so far. Ties keep the written order and direction.
        let mut best: Option<(f64, usize, PartStart)> = None;
        for (i, part) in remaining.iter().enumerate() {
            let mut starts = vec![PartStart::First];
            if !part.chain.is_empty() {
                starts.push(PartStart::Last);
            }
            for ri in 0..part.chain.len() {
                if rel_seekable(ex, part, ri, &hints, &placed) {
                    starts.push(PartStart::Rel(ri));
                }
            }
            for how in starts {
                let (mut trial_placed, mut trial_hidden) = (placed.clone(), hidden.clone());
                let (steps, _) = plan_pattern_part(ex, part, how, &hints, &mut trial_placed, &mut trial_hidden, &rels_so_far);
                let cost: f64 = estimator.rows(&steps).iter().sum();
                if best.is_none_or(|(c, _, _)| cost < c) {
                    best = Some((cost, i, how));
                }
            }
        }
        let (_, i, how) = best.expect("a part remains");
        let part = remaining.remove(i);
        let before = placed.clone();
        let (mut steps, rels) = plan_pattern_part(ex, part, how, &hints, &mut placed, &mut hidden, &rels_so_far);
        rels_so_far.extend(rels.iter().cloned());
        let part_vars: HashSet<&str> = part.variables().into_iter().collect();
        let independent = !parts.is_empty()
            && part_vars.iter().all(|v| !before.contains(*v))
            && steps.iter().all(|s| {
                let mut reads = HashSet::new();
                s.reads(&mut reads);
                reads.iter().all(|r| part_vars.contains(r.as_str()))
            });
        if independent {
            // Relationships of earlier parts are checked when the sides are combined.
            for s in &mut steps {
                if let Step::Expand { used, .. } = s {
                    used.retain(|u| !before.contains(u));
                }
            }
        }
        parts.push((steps, before, rels, independent));
    }
    // Per shortest-path part: its index in `parts`, its own variables that only the search
    // binds (relationship and path), and the variables bound once it has run.
    let mut searches: Vec<(usize, Vec<String>, HashSet<String>)> = Vec::new();
    for part in shortest {
        let before = placed.clone();
        let (steps, rel, own) = plan_shortest_part(ex, part, &hints, &mut placed, &mut hidden, &rels_so_far)?;
        rels_so_far.push(rel.clone());
        searches.push((parts.len(), own, placed.clone()));
        parts.push((steps, before, vec![rel], false));
    }

    let mut pending: Vec<Expr> = Vec::new();
    if let Some(w) = where_ {
        let mut cs = Vec::new();
        conjuncts(w, &mut cs);
        pending = cs.into_iter().cloned().collect();
    }
    // Conjuncts on a shortest path's relationships or path run inside its search, when
    // everything else they use is bound by then.
    for (i, own, after) in &searches {
        let mut rest = Vec::new();
        for c in pending {
            let mut vars = HashSet::new();
            expr_vars(&c, &mut vars);
            let uses_own = vars.iter().any(|v| own.contains(v));
            let ready = vars.iter().all(|v| after.contains(v) || !named.contains(v));
            if uses_own && ready {
                for s in &mut parts[*i].0 {
                    if let Step::ShortestPath { predicates, .. } = s {
                        predicates.push(c.clone());
                    }
                }
            } else {
                rest.push(c);
            }
        }
        pending = rest;
    }
    let mut steps: Vec<Step> = search.map(|s| Step::VectorSearch(Box::new(s))).into_iter().collect();
    let mut left_rels: Vec<String> = Vec::new();
    for (part_steps, before, rels, independent) in parts {
        if !independent {
            steps.extend(part_steps);
            left_rels.extend(rels);
            continue;
        }
        let own: Vec<String> = part_steps
            .iter()
            .flat_map(Step::binds)
            .filter(|v| !is_hidden(v))
            .map(str::to_string)
            .collect();
        let only_own = |vars: &HashSet<String>| !vars.is_empty() && vars.iter().all(|v| own.contains(v));
        let only_before = |vars: &HashSet<String>| !vars.is_empty() && vars.iter().all(|v| before.contains(v));
        let (mut inside, mut keys, mut rest) = (Vec::new(), Vec::new(), Vec::new());
        for c in pending {
            let mut vars = HashSet::new();
            expr_vars(&c, &mut vars);
            if only_own(&vars) {
                inside.push(c); // runs while the right side is built
                continue;
            }
            if let Expr::Binary(graphbuff_cypher::ast::BinaryOp::Eq, a, b) = &c {
                let (mut va, mut vb) = (HashSet::new(), HashSet::new());
                expr_vars(a, &mut va);
                expr_vars(b, &mut vb);
                if only_before(&va) && only_own(&vb) {
                    keys.push(((**a).clone(), (**b).clone()));
                    continue;
                }
                if only_before(&vb) && only_own(&va) {
                    keys.push(((**b).clone(), (**a).clone()));
                    continue;
                }
            }
            rest.push(c);
        }
        pending = rest;
        let right = place_filters(part_steps, inside, &own);
        let right_estimates = Estimator { ex }.rows(&right);
        steps.push(Step::Join {
            right,
            right_estimates,
            keys,
            left_rels: left_rels.clone(),
            right_rels: rels.clone(),
        });
        left_rels.extend(rels);
    }
    let steps = place_filters(steps, pending, &named);
    let estimates = Estimator { ex }.rows(&steps);
    Ok(MatchPlan {
        steps,
        estimates,
        named,
        hidden,
    })
}

/// Steps for a `shortestPath` part: its endpoints (bound or found like a part's first
/// node), then the search. Returns the steps, the relationship column, and the variables
/// only the search binds (named relationship and path).
pub(super) fn plan_shortest_part(
    ex: &Executor,
    part: &PatternPart,
    hints: &[crate::seek::SeekHint],
    placed: &mut HashSet<String>,
    hidden: &mut Vec<String>,
    rels_so_far: &[String],
) -> Result<(Vec<Step>, String, Vec<String>)> {
    let (rp, end) = &part.chain[0];
    let mut own = Vec::new();
    for v in [&rp.var, &part.var].into_iter().flatten() {
        if placed.contains(v) {
            return Err(Error::Semantic(format!(
                "variable `{v}` is already bound; shortestPath(...) must bind it"
            )));
        }
        own.push(v.clone());
    }
    let mut name_of = |var: &Option<String>| match var {
        Some(v) => v.clone(),
        None => {
            let h = format!("\u{0}{}", hidden.len());
            hidden.push(h.clone());
            h
        }
    };
    let (from, rel, to) = (name_of(&part.start.var), name_of(&rp.var), name_of(&end.var));
    let mut steps = Vec::new();
    for (var, np) in [(&from, &part.start), (&to, end)] {
        steps.push(Step::NodeStart {
            var: var.clone(),
            node: np.clone(),
            start: choose_start(ex, var, np, hints, placed),
        });
        placed.insert(var.clone());
    }
    steps.push(Step::ShortestPath {
        from,
        to,
        rel: rel.clone(),
        path: part.var.clone(),
        pattern: rp.clone(),
        dir: to_direction(rp.direction),
        all: part.shortest == Some(graphbuff_cypher::ast::Shortest::All),
        used: rels_so_far.to_vec(),
        predicates: Vec::new(),
    });
    placed.insert(rel.clone());
    placed.extend(part.var.clone());
    Ok((steps, rel, own))
}

/// Steps for one pattern part, traversed from where `how` says, given the variables
/// bound so far (`placed`, updated). `hidden` collects the names of anonymous columns;
/// `rels_so_far` are the relationship columns of earlier parts. Returns the steps and the
/// part's relationship columns.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_pattern_part(
    ex: &Executor,
    part: &PatternPart,
    how: PartStart,
    hints: &[crate::seek::SeekHint],
    placed: &mut HashSet<String>,
    hidden: &mut Vec<String>,
    rels_so_far: &[String],
) -> (Vec<Step>, Vec<String>) {
    let mut name_of = |var: &Option<String>| match var {
        Some(v) => v.clone(),
        None => {
            let h = format!("\u{0}{}", hidden.len());
            hidden.push(h.clone());
            h
        }
    };
    let mut nodes: Vec<(String, &NodePattern)> = vec![(name_of(&part.start.var), &part.start)];
    let mut rels: Vec<(String, &RelPattern)> = Vec::new();
    for (r, n) in &part.chain {
        rels.push((name_of(&r.var), r));
        nodes.push((name_of(&n.var), n));
    }
    let mut steps = Vec::new();
    let mut used: Vec<String> = rels_so_far.to_vec();
    let n = nodes.len();
    // The hops after the start: (from node, to node, traversed right to left).
    let hops: Vec<(usize, usize, bool)> = match how {
        PartStart::First | PartStart::Last => {
            let reversed = how == PartStart::Last;
            let first = if reversed { n - 1 } else { 0 };
            let (start_var, start_np) = (&nodes[first].0, nodes[first].1);
            steps.push(Step::NodeStart {
                var: start_var.clone(),
                node: start_np.clone(),
                start: choose_start(ex, start_var, start_np, hints, placed),
            });
            placed.insert(start_var.clone());
            if reversed {
                (1..n).rev().map(|i| (i, i - 1, true)).collect()
            } else {
                (0..n - 1).map(|i| (i, i + 1, false)).collect()
            }
        }
        PartStart::Rel(ri) => {
            let (rel, rp) = &rels[ri];
            let (sources, composite) = rel_seeks(ex, rp, hints, placed);
            steps.push(Step::RelSeek {
                rel: rel.clone(),
                left: nodes[ri].0.clone(),
                right: nodes[ri + 1].0.clone(),
                pattern: (*rp).clone(),
                left_node: nodes[ri].1.clone(),
                right_node: nodes[ri + 1].1.clone(),
                dir: to_direction(rp.direction),
                sources,
                composite,
                used: used.clone(),
            });
            used.push(rel.clone());
            placed.insert(rel.clone());
            placed.insert(nodes[ri].0.clone());
            placed.insert(nodes[ri + 1].0.clone());
            let right = (ri + 1..n - 1).map(|i| (i, i + 1, false));
            let left = (1..=ri).rev().map(|i| (i, i - 1, true));
            right.chain(left).collect()
        }
    };
    for (from, to, reversed) in hops {
        let ri = from.min(to); // relationship between nodes ri and ri + 1
        let (rel, rp) = &rels[ri];
        let mut dir = to_direction(rp.direction);
        if reversed {
            dir = dir.reverse();
        }
        let (to_var, to_np) = &nodes[to];
        steps.push(Step::Expand {
            from: nodes[from].0.clone(),
            rel: rel.clone(),
            to: to_var.clone(),
            pattern: (*rp).clone(),
            node: (*to_np).clone(),
            dir,
            rel_bound: placed.contains(rel),
            to_bound: placed.contains(to_var),
            used: used.clone(),
            reversed,
            distinct: false,
        });
        used.push(rel.clone());
        placed.insert(rel.clone());
        placed.insert(to_var.clone());
    }
    if let Some(pv) = &part.var {
        // A path variable that is already bound is not re-checked (as before).
        if !placed.contains(pv) {
            steps.push(Step::BuildPath {
                var: pv.clone(),
                nodes: nodes.iter().map(|(n, _)| n.clone()).collect(),
                rels: rels
                    .iter()
                    .map(|(r, rp)| (r.clone(), rp.length.is_some()))
                    .collect(),
            });
            placed.insert(pv.clone());
        }
    }
    (steps, rels.into_iter().map(|(r, _)| r).collect())
}

/// How to find candidates for the first node `var` of a part (`np`), given what is bound.
pub(super) fn choose_start(
    ex: &Executor,
    var: &str,
    start_np: &NodePattern,
    hints: &[crate::seek::SeekHint],
    placed: &HashSet<String>,
) -> Start {
    if placed.contains(var) {
        return Start::Bound;
    }
    let is_bound = |name: &str| placed.contains(name);
    let store = ex.store();
    let smallest = start_np
        .labels
        .iter()
        .min_by_key(|l| store.label_count(l))
        .cloned();
    let (sources, composite) = index_seeks(
        ex,
        IndexEntity::Node,
        &start_np.labels,
        ex.seek_sources(start_np, hints),
        &is_bound,
    );
    if !sources.is_empty() || !composite.is_empty() {
        Start::Seek {
            sources,
            composite,
            fallback: smallest,
        }
    } else if let Some(l) = smallest {
        Start::LabelScan(l)
    } else {
        Start::AllNodes
    }
}

/// The index seeks usable for an entity with one of `labels` (labels, or relationship
/// types) given its property constraints `found`: single-property seeks, and equality
/// seeks on composite indexes whose every property has an `=` constraint. Constraints
/// whose values need variables that are not bound yet are left out.
pub(super) fn index_seeks(
    ex: &Executor,
    entity: IndexEntity,
    labels: &[String],
    found: Vec<(String, SeekKind, Expr)>,
    is_bound: &dyn Fn(&str) -> bool,
) -> (Vec<SeekSource>, Vec<CompositeSeek>) {
    if labels.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let store = ex.store();
    let found: Vec<(String, SeekKind, Expr)> = found
        .into_iter()
        .filter(|(_, _, e)| Executor::deps_bound(e, is_bound))
        .collect();
    let indexes = store.indexes();
    let sources = found
        .iter()
        .filter_map(|(key, kind, expr)| {
            // Spatial seeks need a point index, `ENDS WITH` and `CONTAINS` a text index,
            // `STARTS WITH` a range or a text index, the others a range index.
            let keys = std::slice::from_ref(key);
            let label = labels.iter().find(|l| {
                let range = || store.schema_index_stats(entity, l, keys).is_some();
                let text = || indexes.iter().any(|d| d.is_text() && d.same_schema(entity, l, keys));
                match kind {
                    k if k.is_spatial() => indexes.iter().any(|d| d.is_point() && d.same_schema(entity, l, keys)),
                    SeekKind::StartsWith => range() || text(),
                    k if k.is_textual() => text(),
                    _ => range(),
                }
            })?;
            Some(SeekSource {
                label: label.clone(),
                key: key.clone(),
                kind: *kind,
                expr: expr.clone(),
            })
        })
        .collect();
    let mut composite = Vec::new();
    if found.len() > 1 {
        for ix in indexes {
            if ix.entity != entity || ix.kind != IndexKind::Range || ix.properties.len() < 2 || !labels.contains(&ix.label) {
                continue;
            }
            let exprs: Option<Vec<Expr>> = ix
                .properties
                .iter()
                .map(|p| {
                    found
                        .iter()
                        .find(|(k, kind, _)| k == p && *kind == SeekKind::Eq)
                        .map(|(_, _, e)| e.clone())
                })
                .collect();
            if let Some(exprs) = exprs {
                composite.push(CompositeSeek {
                    label: ix.label,
                    keys: ix.properties,
                    exprs,
                });
            }
        }
    }
    (sources, composite)
}

/// The relationship index seeks for `rp` (one type, a single hop), given what is bound.
pub(super) fn rel_seeks(
    ex: &Executor,
    rp: &RelPattern,
    hints: &[crate::seek::SeekHint],
    placed: &HashSet<String>,
) -> (Vec<SeekSource>, Vec<CompositeSeek>) {
    if rp.length.is_some() || rp.types.len() != 1 {
        return (Vec::new(), Vec::new());
    }
    let is_bound = |name: &str| placed.contains(name);
    index_seeks(
        ex,
        IndexEntity::Relationship,
        &rp.types,
        ex.seek_sources_of(&rp.props, &rp.var, hints),
        &is_bound,
    )
}

/// Whether relationship `ri` of `part` can start the part with an index seek: none of it
/// and its two nodes is bound yet, and some relationship index applies.
pub(super) fn rel_seekable(
    ex: &Executor,
    part: &PatternPart,
    ri: usize,
    hints: &[crate::seek::SeekHint],
    placed: &HashSet<String>,
) -> bool {
    let (rp, right) = &part.chain[ri];
    let left = if ri == 0 { &part.start } else { &part.chain[ri - 1].1 };
    let bound = |v: &Option<String>| v.as_ref().is_some_and(|v| placed.contains(v));
    if bound(&rp.var) || bound(&left.var) || bound(&right.var) {
        return false;
    }
    let (sources, composite) = rel_seeks(ex, rp, hints, placed);
    !sources.is_empty() || !composite.is_empty()
}

/// Inserts the `WHERE`'s conjuncts into `steps`, each right after the step that binds the
/// last of the match's new variables it uses (before all steps if it uses none), so rows
/// that cannot pass are dropped before they are expanded further. Conjuncts at the same
/// place keep their order. A row passes all conjuncts exactly when it passes the whole
/// `WHERE` (an `AND` is true only if every side is).
pub(super) fn place_filters(steps: Vec<Step>, conjuncts: Vec<Expr>, named: &[String]) -> Vec<Step> {
    if conjuncts.is_empty() {
        return steps;
    }
    // at[i]: conjuncts to run after step i - 1 (at[0]: before the first step).
    let mut at: Vec<Vec<Expr>> = vec![Vec::new(); steps.len() + 1];
    for c in conjuncts {
        let mut deps = HashSet::new();
        expr_vars(&c, &mut deps);
        deps.retain(|v| named.iter().any(|n| n == v));
        let mut bound: HashSet<&str> = HashSet::new();
        let mut pos = 0;
        if !deps.is_empty() {
            pos = steps.len();
            for (i, step) in steps.iter().enumerate() {
                bound.extend(step.binds());
                if deps.iter().all(|d| bound.contains(d.as_str())) {
                    pos = i + 1;
                    break;
                }
            }
        }
        at[pos].push(c);
    }
    let mut out = Vec::with_capacity(steps.len() + at.iter().map(Vec::len).sum::<usize>());
    let mut at = at.into_iter();
    out.extend(at.next().unwrap_or_default().into_iter().map(Step::Filter));
    for (step, filters) in steps.into_iter().zip(at) {
        out.push(step);
        out.extend(filters.into_iter().map(Step::Filter));
    }
    out
}

/// The `AND`-ed parts of `e`, left to right.
pub(super) fn conjuncts<'e>(e: &'e Expr, out: &mut Vec<&'e Expr>) {
    match e {
        Expr::Binary(graphbuff_cypher::ast::BinaryOp::And, a, b) => {
            conjuncts(a, out);
            conjuncts(b, out);
        }
        other => out.push(other),
    }
}

/// Every variable name `e` mentions, including inside pattern predicates. Names bound
/// locally (list comprehensions, quantifiers) are included too, which can only place a
/// filter later than necessary, never too early.
pub(crate) fn expr_vars(e: &Expr, out: &mut HashSet<String>) {
    e.walk(&mut |x| match x {
        Expr::Var(v) => {
            out.insert(v.clone());
        }
        Expr::Subquery { names, .. } => out.extend(names.iter().cloned()),
        Expr::PatternPredicate(part) => {
            out.extend(part.variables().into_iter().map(str::to_string));
            let nodes = std::iter::once(&part.start).chain(part.chain.iter().map(|(_, n)| n));
            let props = nodes
                .filter_map(|n| n.props.as_ref())
                .chain(part.chain.iter().filter_map(|(r, _)| r.props.as_ref()));
            for p in props {
                expr_vars(p, out);
            }
        }
        _ => {}
    });
}

impl Step {
    /// Variables this step binds.
    pub(crate) fn binds(&self) -> Vec<&str> {
        match self {
            Step::NodeStart { var, .. } => vec![var],
            Step::RelSeek { rel, left, right, .. } => vec![rel, left, right],
            Step::Expand { rel, to, .. } => vec![rel, to],
            Step::BuildPath { var, .. } => vec![var],
            Step::VectorSearch(s) => s.binds(),
            Step::ShortestPath { rel, path, .. } => {
                let mut v = vec![rel.as_str()];
                v.extend(path.as_deref());
                v
            }
            Step::Join { right, .. } => right.iter().flat_map(Step::binds).collect(),
            Step::Filter(_) => Vec::new(),
        }
    }

    /// Variables this step's expressions read (property maps, seek values, filters).
    pub(super) fn reads(&self, out: &mut HashSet<String>) {
        let props = |np: &NodePattern, out: &mut HashSet<String>| {
            if let Some(p) = &np.props {
                expr_vars(p, out);
            }
        };
        match self {
            Step::NodeStart { node, start, .. } => {
                props(node, out);
                if let Start::Seek { sources, composite, .. } = start {
                    for s in sources {
                        expr_vars(&s.expr, out);
                    }
                    for c in composite {
                        for e in &c.exprs {
                            expr_vars(e, out);
                        }
                    }
                }
            }
            Step::RelSeek {
                pattern,
                left_node,
                right_node,
                sources,
                composite,
                ..
            } => {
                props(left_node, out);
                props(right_node, out);
                if let Some(p) = &pattern.props {
                    expr_vars(p, out);
                }
                for s in sources {
                    expr_vars(&s.expr, out);
                }
                for c in composite {
                    for e in &c.exprs {
                        expr_vars(e, out);
                    }
                }
            }
            Step::Expand { pattern, node, .. } => {
                props(node, out);
                if let Some(p) = &pattern.props {
                    expr_vars(p, out);
                }
            }
            Step::BuildPath { .. } => {}
            Step::VectorSearch(s) => s.exprs().for_each(|e| expr_vars(e, out)),
            Step::ShortestPath { pattern, predicates, .. } => {
                if let Some(p) = &pattern.props {
                    expr_vars(p, out);
                }
                for e in predicates {
                    expr_vars(e, out);
                }
            }
            Step::Join { right, keys, .. } => {
                for s in right {
                    s.reads(out);
                }
                for (l, r) in keys {
                    expr_vars(l, out);
                    expr_vars(r, out);
                }
            }
            Step::Filter(e) => expr_vars(e, out),
        }
    }
}

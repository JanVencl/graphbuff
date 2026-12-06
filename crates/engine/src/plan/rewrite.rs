//! Rewrites of planned query parts into cheaper forms with the same results.
//!
//! * **Degree lookups.** A pattern that only tests or counts the relationships of a bound
//!   node, with the far node unconstrained (`WHERE (m)-[:T]->()`, `NOT (m)<--()`,
//!   `EXISTS { (m)-[:T]-() }`, `COUNT { (m)-->() }`, `size([(m)-->() | 1])`), becomes
//!   [`GET_DEGREE`]: the node's relationship count by type and direction, which stores keep
//!   per node, instead of a subquery run per row. Likewise a match whose last relationship
//!   leads to an unconstrained node and is only counted per node (`MATCH (m:L)<-[:T]-()
//!   RETURN m.p, count(*)`) keeps the nodes with a degree above zero and sums the degrees.
//! * **Stored counts.** `MATCH (n[:L]) RETURN count(n)` and `MATCH ()-[r[:T]]->() RETURN
//!   count(r)` read the store's counts ([`NODE_COUNT`], [`RELATIONSHIP_COUNT`]).
//! * **Index order.** `ORDER BY n.p [DESC] LIMIT k` over a label scan of `n` reads `n` in
//!   the order of an index on `p` ([`Start::IndexOrdered`]), so the scan stops after the
//!   rows the limit takes instead of sorting every node.
//! * **Pruning variable-length expansion.** When the rows of a match only matter as distinct
//!   bindings (`RETURN DISTINCT c`, `count(DISTINCT c)`) and the relationships of a
//!   variable-length pattern are not used, the expansion finds each reachable end node once
//!   (breadth first) instead of every path to it ([`Step::Expand`] with `distinct`).

use super::*;
use crate::functions::{GET_DEGREE, NODE_COUNT, RELATIONSHIP_COUNT};
use graphbuff_cypher::ast::BinaryOp;

#[cfg(test)]
thread_local! {
    /// Turns the rewrites off on this thread, for tests that compare plans with and
    /// without them.
    pub(crate) static DISABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn enabled() -> bool {
    #[cfg(test)]
    if DISABLED.with(|d| d.get()) {
        return false;
    }
    true
}

// ---- degree lookups in expressions ------------------------------------------------------------

/// A node's relationships that a pattern counts: the bound node's variable, the direction
/// from it, and the types (none for any).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DegreeLookup {
    pub var: String,
    pub dir: Direction,
    pub types: Vec<String>,
}

impl DegreeLookup {
    fn expr(&self) -> Expr {
        let dir = match self.dir {
            Direction::Outgoing => "OUTGOING",
            Direction::Incoming => "INCOMING",
            Direction::Both => "BOTH",
        };
        Expr::Function {
            name: GET_DEGREE.into(),
            distinct: false,
            args: vec![
                Expr::Var(self.var.clone()),
                Expr::Literal(Value::from(dir)),
                Expr::Literal(Value::list(self.types.iter().map(|t| Value::from(t.as_str())).collect())),
            ],
        }
    }

    /// The pattern a degree expression counts, for `EXPLAIN`: `(m)-[:T]->()`.
    pub(crate) fn of(e: &Expr) -> Option<String> {
        let Expr::Function { name, args, .. } = e else { return None };
        if name != GET_DEGREE || args.len() != 3 {
            return None;
        }
        let var = expr_text(&args[0]);
        let types = match &args[2] {
            Expr::Literal(Value::List(l)) => l.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("|"),
            _ => String::new(),
        };
        let rel = if types.is_empty() { String::new() } else { format!("[:{types}]") };
        Some(match &args[1] {
            Expr::Literal(Value::String(d)) if &**d == "OUTGOING" => format!("({var})-{rel}->()"),
            Expr::Literal(Value::String(d)) if &**d == "INCOMING" => format!("({var})<-{rel}-()"),
            _ => format!("({var})-{rel}-()"),
        })
    }
}

/// `true` when a node pattern constrains nothing (no labels or properties).
fn unconstrained(n: &NodePattern) -> bool {
    n.labels.is_empty() && n.label_expr.is_none() && n.props.is_none()
}

/// The degree lookup a pattern stands for: one relationship (single hop, no properties or
/// type expression) between a node bound in `scope`, written without labels or
/// properties, and a node that is unconstrained and not bound. New variables for the
/// relationship and the far node are allowed (in `EXISTS { … }` and `COUNT { … }`), as
/// each still binds exactly once per relationship.
fn degree_pattern(part: &PatternPart, scope: &[String]) -> Option<DegreeLookup> {
    if part.shortest.is_some() || part.var.is_some() || part.chain.len() != 1 {
        return None;
    }
    let (rel, end) = &part.chain[0];
    if rel.length.is_some() || rel.props.is_some() || rel.type_expr.is_some() {
        return None;
    }
    let bound = |n: &NodePattern| n.var.as_ref().is_some_and(|v| scope.contains(v));
    let (near, far, outgoing) = if bound(&part.start) && !bound(end) {
        (&part.start, end, true)
    } else if bound(end) && !bound(&part.start) {
        (end, &part.start, false)
    } else {
        return None;
    };
    let var = near.var.clone()?;
    if !unconstrained(near) || !unconstrained(far) {
        return None;
    }
    // Fresh variables must be distinct from each other and from the bound one.
    let fresh: Vec<&String> = rel.var.iter().chain(far.var.iter()).collect();
    if fresh.iter().any(|v| **v == var || scope.contains(v)) || (fresh.len() == 2 && fresh[0] == fresh[1]) {
        return None;
    }
    let dir = match (rel.direction, outgoing) {
        (RelDirection::Both, _) => Direction::Both,
        (RelDirection::Right, true) | (RelDirection::Left, false) => Direction::Outgoing,
        (RelDirection::Left, true) | (RelDirection::Right, false) => Direction::Incoming,
    };
    let mut types = rel.types.clone();
    types.sort();
    types.dedup();
    Some(DegreeLookup { var, dir, types })
}

/// The pattern of a subquery that is only `MATCH pattern` (no `WHERE`), optionally
/// followed by `RETURN expr` (`ret`: whether it must be).
fn subquery_pattern(query: &Query, ret: bool) -> Option<(&PatternPart, Option<&Expr>)> {
    let [part] = &query.parts[..] else { return None };
    let (pattern, rest) = match &part.clauses[..] {
        [Clause::Match { optional: false, patterns, search: None, where_: None }, rest @ ..] => (patterns, rest),
        _ => return None,
    };
    let [pattern] = &pattern[..] else { return None };
    match rest {
        [] if !ret => Some((pattern, None)),
        [Clause::Return(p)] => {
            let plain = !p.distinct
                && !p.star
                && p.order_by.is_empty()
                && p.skip.is_none()
                && p.limit.is_none()
                && p.where_.is_none();
            match &p.items[..] {
                [item] if plain => Some((pattern, Some(&item.expr))),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Whether evaluating `e` cannot fail when every variable it names is bound (`vars`).
fn infallible(e: &Expr, vars: &[&String]) -> bool {
    match e {
        Expr::Literal(_) => true,
        Expr::Var(v) => vars.contains(&v),
        Expr::Property(t, _) => matches!(&**t, Expr::Var(v) if vars.contains(&v)),
        _ => false,
    }
}

/// `e` with every pattern that only tests or counts a bound node's relationships replaced
/// by a degree lookup. `scope`: the variables bound where `e` is evaluated.
pub(super) fn rewrite_degrees(e: &Expr, scope: &[String]) -> Expr {
    let positive = |d: DegreeLookup| Expr::Binary(BinaryOp::Gt, Box::new(d.expr()), Box::new(Expr::Literal(Value::Int(0))));
    crate::aggregate::rewrite(e, &mut |x| {
        Ok(match x {
            Expr::PatternPredicate(part) => degree_pattern(part, scope).map(positive),
            Expr::Function { name, args, .. } if name == "exists" => match &args[..] {
                [Expr::PatternPredicate(part)] => degree_pattern(part, scope).map(positive),
                _ => None,
            },
            Expr::Subquery { kind: SubqueryKind::Exists, query, .. } => subquery_pattern(query, false)
                .and_then(|(p, _)| degree_pattern(p, scope))
                .map(positive),
            Expr::Subquery { kind: SubqueryKind::Count, query, .. } => subquery_pattern(query, false)
                .and_then(|(p, _)| degree_pattern(p, scope))
                .map(|d| d.expr()),
            // `size([(m)-->() | x])`: the list has a value per relationship, so its size
            // is the degree, provided computing the values could not fail.
            Expr::Function { name, args, distinct: false } if name == "size" => match &args[..] {
                [Expr::Subquery { kind: SubqueryKind::Collect, query, .. }] => {
                    subquery_pattern(query, true).and_then(|(p, ret)| {
                        let d = degree_pattern(p, scope)?;
                        // The pattern's variables are bound for each row it finds.
                        let mut vars: Vec<&String> = scope.iter().collect();
                        vars.extend(p.start.var.iter());
                        vars.extend(p.chain.iter().flat_map(|(r, n)| r.var.iter().chain(n.var.iter())));
                        ret.is_some_and(|r| infallible(r, &vars)).then(|| d.expr())
                    })
                }
                _ => None,
            },
            _ => None,
        })
    })
    .unwrap_or_else(|_| e.clone())
}

/// A clause with [`rewrite_degrees`] applied where it reads rows: a `MATCH`'s `WHERE`,
/// and a projection's items, `WHERE` and `ORDER BY`. `bound`: the variables in scope
/// before the clause.
pub(super) fn rewrite_clause_degrees(clause: &Clause, bound: &[String]) -> Option<Clause> {
    if !enabled() {
        return None;
    }
    let has_pattern = |e: &Expr| {
        let mut found = false;
        e.walk(&mut |x| found |= matches!(x, Expr::PatternPredicate(_) | Expr::Subquery { .. }));
        found
    };
    match clause {
        Clause::Match { optional, patterns, search, where_: Some(w) } if has_pattern(w) => {
            let mut scope = bound.to_vec();
            for v in patterns.iter().flat_map(PatternPart::variables) {
                if !scope.iter().any(|s| s == v) {
                    scope.push(v.to_string());
                }
            }
            Some(Clause::Match {
                optional: *optional,
                patterns: patterns.clone(),
                search: search.clone(),
                where_: Some(rewrite_degrees(w, &scope)),
            })
        }
        Clause::With(p) | Clause::Return(p) => {
            let exprs = p.items.iter().map(|i| &i.expr).chain(p.where_.iter()).chain(p.order_by.iter().map(|s| &s.expr));
            if !exprs.into_iter().any(has_pattern) {
                return None;
            }
            let mut p = p.clone();
            for item in &mut p.items {
                item.expr = rewrite_degrees(&item.expr, bound);
            }
            // After the projection its aliases are in scope, and the variables before it
            // only if it neither aggregates nor is DISTINCT.
            let grouped = p.distinct || p.items.iter().any(|i| i.expr.contains_aggregate());
            let mut after = if grouped { Vec::new() } else { bound.to_vec() };
            after.extend(p.items.iter().map(|i| i.alias.clone()));
            if let Some(w) = &p.where_ {
                p.where_ = Some(rewrite_degrees(w, &after));
            }
            for s in &mut p.order_by {
                s.expr = rewrite_degrees(&s.expr, &after);
            }
            Some(if matches!(clause, Clause::With(_)) { Clause::With(p) } else { Clause::Return(p) })
        }
        _ => None,
    }
}

// ---- rewrites of the operator tree ------------------------------------------------------------

/// Applies the rewrites of the operator tree of one query part, top down.
pub(super) fn rewrite_tree(op: &mut Operator, ex: &Executor) {
    if !enabled() {
        return;
    }
    let mut cur = op;
    loop {
        if let Operator::Select { input } = cur
            && let Some(counted) = stored_count(input)
        {
            **input = counted;
        }
        if let Operator::Aggregate { .. } = cur {
            grouped_degree(cur);
        }
        if let Operator::Top { .. } = cur
            && let Some(ordered) = index_order(cur, ex)
        {
            *cur = ordered;
        }
        prune_var_expand(cur);
        match cur.input_mut() {
            Some(next) => cur = next,
            None => return,
        }
    }
}

/// A `MATCH` straight from the start row (the part's first clause): its plan.
fn first_match(op: &Operator) -> Option<&MatchPlan> {
    match op {
        Operator::Match { input, optional: false, plan } if matches!(**input, Operator::Start) => Some(plan),
        _ => None,
    }
}

/// An aggregate call that gives the same result for any number of copies of each row.
fn duplicate_insensitive(e: &Expr) -> bool {
    match e {
        Expr::Function { name, distinct, .. } if e.is_aggregate_call() => *distinct || name == "min" || name == "max",
        _ => false,
    }
}

/// Whether `e` calls a function whose value differs from call to call.
fn nondeterministic(e: &Expr) -> bool {
    let mut found = false;
    e.walk(&mut |x| {
        found |= matches!(x, Expr::Function { name, .. } if name == "rand" || name == "randomuuid")
            || matches!(x, Expr::Subquery { .. });
    });
    found
}

/// `MATCH (n[:L]) RETURN count(n)` / `MATCH ()-[r[:T]]->() RETURN count(r)` (only counts of
/// the pattern's rows): a projection of the store's count, in place of `agg`.
fn stored_count(agg: &Operator) -> Option<Operator> {
    let Operator::Aggregate { input, star: false, items } = agg else { return None };
    let plan = first_match(input)?;
    // The count expression, the pattern's variables, and the one whose DISTINCT count is
    // also the row count.
    let (count, vars, unique): (Expr, Vec<&String>, &String) = match &plan.steps[..] {
        [Step::NodeStart { var, node, start }]
            if node.props.is_none() && node.label_expr.is_none() && node.labels.len() <= 1 =>
        {
            let args = match (start, node.labels.first()) {
                (Start::AllNodes, None) => Vec::new(),
                (Start::LabelScan(l), Some(_)) => vec![Expr::Literal(Value::from(l.as_str()))],
                _ => return None,
            };
            let f = Expr::Function { name: NODE_COUNT.into(), distinct: false, args };
            (f, vec![var], var)
        }
        [
            Step::NodeStart { var: a, node: an, start: Start::AllNodes },
            Step::Expand { from, rel, to, pattern, node: bn, dir, rel_bound: false, to_bound: false, used, distinct: false, .. },
        ] if from == a
            && used.is_empty()
            && *dir != Direction::Both
            && unconstrained(an)
            && unconstrained(bn)
            && pattern.length.is_none()
            && pattern.props.is_none()
            && pattern.type_expr.is_none() =>
        {
            let mut types = pattern.types.clone();
            types.sort();
            types.dedup();
            let types = Value::list(types.into_iter().map(Value::from).collect());
            let f = Expr::Function { name: RELATIONSHIP_COUNT.into(), distinct: false, args: vec![Expr::Literal(types)] };
            (f, vec![a, rel, to], rel)
        }
        _ => return None,
    };
    let counts = items.iter().all(|(_, e)| match e {
        Expr::CountStar => true,
        Expr::Function { name, distinct, args } if name == "count" => match &args[..] {
            [Expr::Var(v)] => vars.contains(&v) && (!*distinct || v == unique),
            _ => false,
        },
        _ => false,
    });
    if !counts || items.is_empty() {
        return None;
    }
    Some(Operator::Project {
        input: Box::new(Operator::Start),
        star: false,
        items: items.iter().map(|(a, _)| (a.clone(), count.clone())).collect(),
    })
}

/// `MATCH (m…)-[:T]->() RETURN m.p, count(*)`: when a match ends with one relationship to
/// an unconstrained node that nothing else uses, and the aggregation only counts its rows
/// (or uses aggregates that ignore repeated rows), each node `m` stands for as many rows as
/// its degree. The expansion becomes a filter (degree above zero) and the counts sums of
/// the degree.
fn grouped_degree(op: &mut Operator) {
    let Operator::Aggregate { input, star: false, items } = op else { return };
    let Operator::Match { optional: false, plan, .. } = &mut **input else { return };
    let mut expand = None;
    for (i, s) in plan.steps.iter().enumerate() {
        match s {
            Step::NodeStart { .. } | Step::Filter(_) => {}
            Step::Expand { .. } if expand.is_none() => expand = Some(i),
            _ => return,
        }
    }
    let Some(i) = expand else { return };
    let Step::Expand { from, rel, to, pattern, node, dir, rel_bound: false, to_bound: false, used, distinct: false, .. } =
        &plan.steps[i]
    else {
        return;
    };
    let fits = used.is_empty()
        && is_hidden(rel)
        && is_hidden(to)
        && plan.named.contains(from)
        && unconstrained(node)
        && pattern.length.is_none()
        && pattern.props.is_none()
        && pattern.type_expr.is_none();
    if !fits {
        return;
    }
    let mut types = pattern.types.clone();
    types.sort();
    types.dedup();
    let degree = DegreeLookup { var: from.clone(), dir: *dir, types }.expr();
    // Variables that hold a node in every row (count(v) counts every row).
    let nodes: Vec<&String> = plan
        .steps
        .iter()
        .filter_map(|s| match s {
            Step::NodeStart { var, .. } if plan.named.contains(var) => Some(var),
            _ => None,
        })
        .collect();
    let sum = Expr::Function { name: "sum".into(), distinct: false, args: vec![degree.clone()] };
    let mut ok = true;
    let mut aggregates = false;
    let rewritten: Vec<Item> = items
        .iter()
        .map(|(alias, e)| {
            let e = crate::aggregate::rewrite(e, &mut |x| {
                if !x.is_aggregate_call() {
                    return Ok(None);
                }
                aggregates = true;
                Ok(Some(match x {
                    Expr::CountStar => sum.clone(),
                    Expr::Function { name, distinct: false, args } if name == "count" && matches!(&args[..], [Expr::Var(v)] if nodes.contains(&v)) => {
                        sum.clone()
                    }
                    _ if duplicate_insensitive(x) && !nondeterministic(x) => x.clone(),
                    _ => {
                        ok = false;
                        x.clone()
                    }
                }))
            });
            e.map(|e| (alias.clone(), e))
        })
        .collect::<Result<_>>()
        .unwrap_or_default();
    if !ok || !aggregates || rewritten.len() != items.len() {
        return;
    }
    let positive = Expr::Binary(BinaryOp::Gt, Box::new(degree), Box::new(Expr::Literal(Value::Int(0))));
    plan.steps[i] = Step::Filter(positive);
    *items = rewritten;
}

/// `… RETURN … ORDER BY n.p [DESC] [SKIP s] LIMIT k` where `n` comes from a label scan and
/// the store reads an index on `:L(p)` in order: the label scan becomes an ordered index
/// scan (which places nodes without `p` as `ORDER BY` does, and keeps ties in id order, as
/// the stable sort did), and the `Top` goes. Returns the operator in place of `op`.
fn index_order(op: &mut Operator, ex: &Executor) -> Option<Operator> {
    let Operator::Top { input, keys, .. } = op else { return None };
    let [key] = &keys[..] else { return None };
    let Operator::Project { input: m, items, .. } = &**input else { return None };
    let plan = first_match(m)?;
    // The sorted property: `n.p`, or an alias of it.
    let alias = |v: &String| items.iter().rev().find(|(a, _)| a == v).map(|(_, e)| e);
    let (var, prop) = match &key.expr {
        Expr::Property(t, p) => match &**t {
            Expr::Var(v) if alias(v).is_none_or(|e| *e == Expr::Var(v.clone())) => (v.clone(), p.clone()),
            _ => return None,
        },
        Expr::Var(a) => match alias(a)? {
            Expr::Property(t, p) => match &**t {
                Expr::Var(v) => (v.clone(), p.clone()),
                _ => return None,
            },
            _ => return None,
        },
        _ => return None,
    };
    let (Step::NodeStart { var: n, node, start: Start::LabelScan(scanned) }, rest) = plan.steps.split_first()? else {
        return None;
    };
    if *n != var || !rest.iter().all(|s| matches!(s, Step::Filter(_))) {
        return None;
    }
    let store = ex.store();
    let readable = |l: &String| matches!(store.schema_index_ordered(IndexEntity::Node, l, &prop, false), Ok(Some(_)));
    let label = std::iter::once(scanned).chain(&node.labels).find(|l| readable(l))?.clone();
    let descending = key.descending;
    let Operator::Top { input, .. } = std::mem::replace(op, Operator::Start) else { unreachable!() };
    let mut project = *input;
    if let Operator::Project { input: m, .. } = &mut project
        && let Operator::Match { plan, .. } = &mut **m
        && let Some(Step::NodeStart { start, .. }) = plan.steps.first_mut()
    {
        *start = Start::IndexOrdered { label, key: prop, descending };
    }
    Some(project)
}

/// When a match's rows only matter as distinct bindings (under `DISTINCT`, or aggregates
/// that ignore repeated rows) and the relationships of its variable-length pattern are not
/// used, its expansion only needs to find each end node once.
fn prune_var_expand(op: &mut Operator) {
    let m = match op {
        Operator::Distinct { input } => match &mut **input {
            Operator::Project { input, items, .. } if !items.iter().any(|(_, e)| nondeterministic(e)) => input,
            _ => return,
        },
        Operator::Aggregate { input, items, .. } => {
            let mut ok = true;
            for (_, e) in items.iter() {
                ok &= !nondeterministic(e);
                e.walk(&mut |x| ok &= !x.is_aggregate_call() || duplicate_insensitive(x));
            }
            if !ok {
                return;
            }
            input
        }
        _ => return,
    };
    let Operator::Match { plan, .. } = &mut **m else { return };
    let mut target = None;
    for (i, s) in plan.steps.iter().enumerate() {
        match s {
            Step::NodeStart { .. } | Step::Filter(_) => {}
            Step::Expand { rel, pattern, rel_bound: false, to_bound: false, used, .. }
                if target.is_none() && pattern.length.is_some() && is_hidden(rel) && used.is_empty() =>
            {
                target = Some(i);
            }
            _ => return,
        }
    }
    if let Some(i) = target
        && let Step::Expand { distinct, .. } = &mut plan.steps[i]
    {
        *distinct = true;
    }
}

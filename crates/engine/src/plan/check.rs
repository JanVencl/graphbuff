//! Compile-time checks: variable kinds and types per clause, aggregate placement and
//! grouping, and clause order.

use super::*;

/// What a variable is known to hold at compile time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum VarKind {
    Node,
    Rel,
    /// The relationships of a variable-length pattern.
    RelList,
    Path,
    /// A list (it may hold relationships for a variable-length pattern).
    List,
    /// A value that is none of the above (a literal, a map …).
    Value,
    /// Could be anything (a parameter, a function's result, an imported variable …).
    Unknown,
}

impl VarKind {
    pub(super) fn name(self) -> &'static str {
        match self {
            VarKind::Node => "a node",
            VarKind::Rel => "a relationship",
            VarKind::RelList => "a list of relationships",
            VarKind::Path => "a path",
            VarKind::List => "a list",
            VarKind::Value => "a value",
            VarKind::Unknown => "a value",
        }
    }
}

/// What `e` is known to hold.
pub(super) fn expr_kind(e: &Expr, kinds: &HashMap<String, VarKind>) -> VarKind {
    match e {
        Expr::Var(v) => kinds.get(v).copied().unwrap_or(VarKind::Unknown),
        Expr::Literal(Value::Null) => VarKind::Unknown,
        Expr::Literal(Value::List(_)) | Expr::List(_) | Expr::ListComprehension { .. } => VarKind::List,
        Expr::Literal(_) | Expr::Map(_) => VarKind::Value,
        _ => VarKind::Unknown,
    }
}

/// Compile-time checks of the variables in `patterns` (a `MATCH`, or a `CREATE` /
/// `MERGE` when `creating`) against what `kinds` knows, which it then extends: a
/// variable must keep its kind (`VariableTypeConflict`), a path variable and a
/// relationship that is created must be new, and a relationship is matched once per
/// clause (`VariableAlreadyBound`).
/// `var` declared as `want` in a pattern, given what `kinds` knows (updated).
pub(super) fn check_kind(var: &str, want: VarKind, kinds: &mut HashMap<String, VarKind>) -> Result<()> {
    match kinds.get(var).copied() {
        Some(VarKind::List) if want == VarKind::RelList => Ok(()),
        Some(have) if have != want && have != VarKind::Unknown => Err(Error::Semantic(format!(
            "variable `{var}` is {} here but was already declared as {}",
            want.name(),
            have.name()
        ))),
        Some(_) if want == VarKind::Path => {
            Err(Error::Semantic(format!("variable `{var}` already declared; a path variable must be new")))
        }
        _ => {
            kinds.insert(var.to_string(), want);
            Ok(())
        }
    }
}

pub(super) fn check_pattern_vars(patterns: &[PatternPart], kinds: &mut HashMap<String, VarKind>, creating: bool) -> Result<()> {
    let mut fresh_rels: HashSet<&str> = HashSet::new();
    let mut new_here: HashSet<&str> = HashSet::new();
    for part in patterns {
        let mut nodes: Vec<&NodePattern> = vec![&part.start];
        nodes.extend(part.chain.iter().map(|(_, n)| n));
        if let Some(p) = &part.var {
            check_kind(p, VarKind::Path, kinds)?;
            new_here.insert(p);
        }
        for (i, n) in nodes.iter().enumerate() {
            let Some(v) = &n.var else { continue };
            let was_bound = kinds.contains_key(v.as_str()) && !new_here.contains(v.as_str());
            check_kind(v, VarKind::Node, kinds)?;
            if creating && was_bound && (!n.labels.is_empty() || n.props.is_some() || (part.chain.is_empty() && i == 0)) {
                return Err(Error::Semantic(format!(
                    "variable `{v}` already declared; it cannot be created again with labels or properties"
                )));
            }
            if !was_bound {
                new_here.insert(v);
            }
        }
        for (r, _) in &part.chain {
            let Some(v) = &r.var else { continue };
            let was_bound = kinds.contains_key(v.as_str());
            let want = if r.length.is_some() { VarKind::RelList } else { VarKind::Rel };
            check_kind(v, want, kinds)?;
            if (creating && was_bound) || !fresh_rels.insert(v) {
                return Err(Error::Semantic(format!(
                    "variable `{v}` already declared; a relationship can only be used once in a pattern"
                )));
            }
        }
    }
    Ok(())
}

/// The compile-time types of the variables `kinds` knows.
pub(super) fn ty_env(kinds: &HashMap<String, VarKind>) -> TyEnv {
    kinds
        .iter()
        .map(|(v, k)| {
            let t = match k {
                VarKind::Node => Ty::Node,
                VarKind::Rel => Ty::Rel,
                VarKind::RelList => Ty::List(Box::new(Ty::Rel)),
                VarKind::Path => Ty::Path,
                VarKind::List => Ty::List(Box::new(Ty::Any)),
                VarKind::Value | VarKind::Unknown => Ty::Any,
            };
            (v.clone(), t)
        })
        .collect()
}

/// Compile-time check that a clause reads only variables in scope (`UndefinedVariable`).
pub(super) fn check_clause_vars(clause: &Clause, env: &TyEnv, ex: &Executor) -> Result<()> {
    let known = |name: &str| ex.function_exists(name);
    let defined = |e: &Expr, env: &TyEnv| typecheck::check_defined(e, env, &known);
    let var = |v: &str| {
        if env.contains_key(v) {
            Ok(())
        } else {
            Err(Error::Semantic(format!("variable `{v}` not defined")))
        }
    };
    // A pattern is a predicate, not a value (`RETURN (n)-->()`).
    let value = |e: &Expr| {
        if matches!(e, Expr::PatternPredicate(_)) {
            Err(Error::Semantic(
                "a pattern can only be used as a predicate (in WHERE, or with exists())".into(),
            ))
        } else {
            Ok(())
        }
    };
    let set_items = |items: &[SetItem]| -> Result<()> {
        for it in items {
            match it {
                SetItem::Property { var: v, value: x, .. } | SetItem::Replace { var: v, value: x } | SetItem::Merge { var: v, value: x } => {
                    var(v)?;
                    value(x)?;
                    defined(x, env)?;
                }
                SetItem::Labels { var: v, .. } => var(v)?,
            }
        }
        Ok(())
    };
    let pattern_props = |parts: &[PatternPart]| -> Result<()> {
        for part in parts {
            let nodes = std::iter::once(&part.start).chain(part.chain.iter().map(|(_, n)| n));
            let props = nodes
                .filter_map(|n| n.props.as_ref())
                .chain(part.chain.iter().filter_map(|(r, _)| r.props.as_ref()));
            for p in props {
                defined(p, env)?;
            }
        }
        Ok(())
    };
    match clause {
        Clause::Match { patterns, where_, .. } => {
            let param_map = patterns.iter().any(|part| {
                std::iter::once(&part.start)
                    .chain(part.chain.iter().map(|(_, n)| n))
                    .any(|n| matches!(n.props, Some(Expr::Param(_))))
                    || part.chain.iter().any(|(r, _)| matches!(r.props, Some(Expr::Param(_))))
            });
            if param_map {
                return Err(Error::Semantic(
                    "a parameter cannot stand for the properties of a MATCH pattern; write `{key: $param.key}`".into(),
                ));
            }
            pattern_props(patterns)?;
            if let Some(w) = where_ {
                defined(w, env)?;
            }
        }
        Clause::Create { patterns } => pattern_props(patterns)?,
        Clause::Merge { pattern, on_create, on_match } => {
            pattern_props(std::slice::from_ref(pattern))?;
            set_items(on_create)?;
            set_items(on_match)?;
        }
        Clause::Set(items) => set_items(items)?,
        Clause::Remove(items) => {
            for it in items {
                match it {
                    RemoveItem::Property { var: v, .. } | RemoveItem::Labels { var: v, .. } => var(v)?,
                }
            }
        }
        Clause::Delete { exprs, .. } => exprs.iter().try_for_each(|e| defined(e, env))?,
        Clause::Unwind { expr, .. } => defined(expr, env)?,
        Clause::With(p) | Clause::Return(p) => {
            let mut after = env.clone();
            for it in &p.items {
                value(&it.expr)?;
                defined(&it.expr, env)?;
                after.insert(it.alias.clone(), Ty::Any);
            }
            // After aggregating or DISTINCT, ORDER BY sees only the projected columns.
            let grouped = p.distinct || p.items.iter().any(|it| it.expr.contains_aggregate());
            if grouped && !p.star {
                let only: TyEnv = p.items.iter().map(|it| (it.alias.clone(), Ty::Any)).collect();
                for s in &p.order_by {
                    defined(&sort_key_over_items(&s.expr, &p.items)?, &only)?;
                }
            } else {
                for s in &p.order_by {
                    defined(&s.expr, &after)?;
                }
            }
            if let Some(w) = &p.where_ {
                if grouped && !p.star {
                    let only: TyEnv = p.items.iter().map(|it| (it.alias.clone(), Ty::Any)).collect();
                    defined(&sort_key_over_items(w, &p.items)?, &only)?;
                } else {
                    defined(w, &after)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Compile-time type checks of a clause's expressions (see [`crate::typecheck`]).
pub(super) fn check_clause_types(clause: &Clause, kinds: &HashMap<String, VarKind>, ex: &Executor) -> Result<()> {
    let env = ty_env(kinds);
    check_clause_vars(clause, &env, ex)?;
    match clause {
        Clause::Match { where_: Some(w), .. } => typecheck::check_predicate(w, &env)?,
        Clause::With(p) | Clause::Return(p) => {
            let mut after = env.clone();
            for it in &p.items {
                let t = typecheck::check(&it.expr, &env)?;
                after.insert(it.alias.clone(), t);
            }
            for s in &p.order_by {
                typecheck::check(&s.expr, &after)?;
            }
            if let Some(w) = &p.where_ {
                typecheck::check_predicate(w, &after)?;
            }
            for x in [&p.skip, &p.limit].into_iter().flatten() {
                typecheck::check(x, &env)?;
            }
        }
        Clause::Unwind { expr, .. } => {
            typecheck::check(expr, &env)?;
        }
        Clause::Delete { exprs, .. } => {
            for e in exprs {
                typecheck::check_deletable(e, &env)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Where a projection may use aggregates: not inside a list comprehension's body, and in
/// `ORDER BY` only as an aggregate the projection also returns.
pub(super) fn validate_aggregates(p: &Projection) -> Result<()> {
    let mut nested = false;
    for e in p.items.iter().map(|it| &it.expr).chain(p.order_by.iter().map(|s| &s.expr)) {
        e.walk(&mut |x| {
            if let Expr::ListComprehension { filter, map, .. } = x {
                nested |= filter.as_deref().is_some_and(Expr::contains_aggregate)
                    || map.as_deref().is_some_and(Expr::contains_aggregate);
            }
        });
    }
    if nested {
        return Err(Error::Semantic(
            "aggregate functions are not allowed inside a list comprehension".into(),
        ));
    }
    // An aggregate of a random value is not well defined.
    let mut random = false;
    for e in p.items.iter().map(|it| &it.expr) {
        e.walk(&mut |x| {
            if let Expr::Function { args, .. } = x
                && x.is_aggregate_call()
            {
                for a in args {
                    a.walk(&mut |y| random |= matches!(y, Expr::Function { name, .. } if name == "rand"));
                }
            }
        });
    }
    if random {
        return Err(Error::Semantic("rand() cannot be used inside an aggregate function".into()));
    }
    let aggregates = p.items.iter().any(|it| it.expr.contains_aggregate());
    if aggregates {
        // Grouping keys: the items without aggregates.
        let keys: Vec<&Expr> = p.items.iter().map(|it| &it.expr).filter(|e| !e.contains_aggregate()).collect();
        for it in p.items.iter().filter(|it| it.expr.contains_aggregate()) {
            check_grouping(&it.expr, &keys, &[], &mut Vec::new())?;
        }
        // ORDER BY may also use the projected columns by alias.
        let aliases: Vec<&str> = p.items.iter().map(|it| it.alias.as_str()).collect();
        for s in p.order_by.iter().filter(|s| s.expr.contains_aggregate()) {
            check_grouping(&s.expr, &keys, &aliases, &mut Vec::new())?;
        }
    }
    for s in &p.order_by {
        let key = if aggregates { sort_key_over_items(&s.expr, &p.items)? } else { s.expr.clone() };
        if key.contains_aggregate() {
            return Err(Error::Semantic(
                "ORDER BY can only use aggregates that also appear in the projection".into(),
            ));
        }
    }
    Ok(())
}

/// In an expression that aggregates, what is outside the aggregates must be fixed per
/// group: literals, parameters, grouping-key variables (or `aliases`), or a grouping key's
/// property (`n.p` when `n` or `n.p` is a key). Anything else is ambiguous
/// (`me.age + count(*)` without `me` as a key; `a.x + b.x + count(*)` even with
/// `a.x + b.x` as a key). A map projection's own variable is the exception:
/// `p {.name, friends: collect(f)}` groups by `p`.
pub(super) fn check_grouping(e: &Expr, keys: &[&Expr], aliases: &[&str], local: &mut Vec<String>) -> Result<()> {
    let key_var = |v: &str| keys.iter().any(|k| matches!(k, Expr::Var(x) if x == v)) || aliases.contains(&v);
    let ambiguous = |what: &str| {
        Err(Error::Semantic(format!(
            "`{what}` is used next to an aggregate but is not a grouping key; \
             project it on its own (`WITH {what} AS x, …`) and use the alias"
        )))
    };
    match e {
        _ if e.is_aggregate_call() => Ok(()),
        Expr::Literal(_) | Expr::Param(_) | Expr::AggregateRef(_) | Expr::Subquery { .. } => Ok(()),
        Expr::Var(v) if key_var(v) || local.contains(v) => Ok(()),
        Expr::Var(v) => ambiguous(v),
        Expr::Property(base, key) => match base.as_ref() {
            Expr::Var(v) if key_var(v) || local.contains(v) || keys.contains(&e) => Ok(()),
            Expr::Var(v) => ambiguous(&format!("{v}.{key}")),
            other => check_grouping(other, keys, aliases, local),
        },
        Expr::MapProjection { base, items } => {
            if !matches!(base.as_ref(), Expr::Var(_)) {
                check_grouping(base, keys, aliases, local)?;
            }
            for item in items {
                match item {
                    MapProjectionItem::Entry(_, x) => check_grouping(x, keys, aliases, local)?,
                    MapProjectionItem::Var(v) if !key_var(v) && !local.contains(v) => return ambiguous(v),
                    _ => {}
                }
            }
            Ok(())
        }
        Expr::ListComprehension { var, list, filter, map } => {
            check_grouping(list, keys, aliases, local)?;
            local.push(var.clone());
            let r = [filter, map].into_iter().flatten().try_for_each(|x| check_grouping(x, keys, aliases, local));
            local.pop();
            r
        }
        Expr::Quantified { var, list, pred, .. } => {
            check_grouping(list, keys, aliases, local)?;
            local.push(var.clone());
            let r = check_grouping(pred, keys, aliases, local);
            local.pop();
            r
        }
        Expr::Reduce { acc, init, var, list, expr } => {
            check_grouping(init, keys, aliases, local)?;
            check_grouping(list, keys, aliases, local)?;
            local.push(acc.clone());
            local.push(var.clone());
            let r = check_grouping(expr, keys, aliases, local);
            local.truncate(local.len() - 2);
            r
        }
        _ => typecheck::children(e).into_iter().try_for_each(|x| check_grouping(x, keys, aliases, local)),
    }
}

/// A sort key of an aggregating projection with every part that is a projected item
/// read from that item's column instead (`age + count(x)` with `count(x) AS c`).
pub(super) fn sort_key_over_items(e: &Expr, items: &[ProjectionItem]) -> Result<Expr> {
    crate::aggregate::rewrite(e, &mut |x| {
        Ok(items
            .iter()
            .rev()
            .find(|it| it.expr == *x && !matches!(x, Expr::Var(_)))
            .map(|it| Expr::Var(it.alias.clone())))
    })
}

pub(super) fn validate_clause_order(q: &SingleQuery) -> Result<()> {
    let n = q.clauses.len();
    for (i, c) in q.clauses.iter().enumerate() {
        if matches!(c, Clause::Return(_)) && i + 1 != n {
            return Err(Error::Semantic(
                "RETURN can only be used at the end of the query".into(),
            ));
        }
    }
    for c in &q.clauses {
        let where_ = match c {
            Clause::Match { where_, .. } => where_.as_ref(),
            Clause::With(p) => p.where_.as_ref(),
            _ => None,
        };
        if where_.is_some_and(Expr::contains_aggregate) {
            return Err(Error::Semantic(
                "aggregate functions are not allowed in WHERE".into(),
            ));
        }
        if let Clause::With(p) | Clause::Return(p) = c {
            validate_aggregates(p)?;
        }
        if let Clause::CallProcedure { args: Some(args), .. } = c
            && args.iter().any(Expr::contains_aggregate)
        {
            return Err(Error::Semantic("aggregate functions are not allowed in procedure arguments".into()));
        }
    }
    let last = &q.clauses[n - 1];
    let standalone_call = n == 1 && matches!(last, Clause::CallProcedure { .. });
    // `CALL proc(…)` without YIELD (a VOID procedure, checked when it is planned).
    let void_call = matches!(last, Clause::CallProcedure { yields: None, .. });
    // `CALL { … }` returning nothing (its updates may be write procedure calls).
    let unit_call = matches!(last, Clause::CallSubquery { query, .. }
        if query.parts.iter().all(|p| !matches!(p.clauses.last(), Some(Clause::Return(_)))));
    if !matches!(last, Clause::Return(_)) && !last.is_updating() && !standalone_call && !void_call && !unit_call {
        return Err(Error::Semantic(format!(
            "query cannot conclude with {} (must be RETURN, an update clause or a VOID procedure call)",
            last.name()
        )));
    }
    Ok(())
}

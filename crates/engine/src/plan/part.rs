//! Planning a query part: its clauses into one operator tree, procedure calls, subquery
//! imports, and projections.

use super::*;

/// Plans one query part whose start row holds `imported`; also returns the columns it
/// returns (none if it does not end with `RETURN`).
pub(super) fn plan_part(q: &SingleQuery, ex: &Executor, imported: &[String]) -> Result<(PartPlan, Vec<String>)> {
    if q.clauses.iter().any(Clause::is_schema) {
        if q.clauses.len() > 1 {
            return Err(Error::Semantic(
                "index commands must be the only clause in their query".into(),
            ));
        }
        return Ok((PartPlan::Schema(q.clauses[0].clone()), Vec::new()));
    }
    validate_clause_order(q)?;
    let mut op = Operator::Start;
    // Variables in scope before each clause, in scope order.
    let mut bound: Vec<String> = imported.to_vec();
    let add = |bound: &mut Vec<String>, v: &str| {
        if !bound.iter().any(|b| b == v) {
            bound.push(v.to_string());
        }
    };
    // What each variable in scope is known to hold, for the compile-time checks of
    // patterns. Imported variables could hold anything.
    let mut kinds: HashMap<String, VarKind> = imported.iter().map(|v| (v.clone(), VarKind::Unknown)).collect();
    for clause in &q.clauses {
        // Planned before the match adds its variables: the search does not see them.
        let search = match clause {
            Clause::Match { patterns, search: Some(s), .. } => {
                Some(VectorSearch::plan(ex, s, patterns, &ty_env(&kinds))?)
            }
            _ => None,
        };
        if let Some(score) = search.as_ref().and_then(|s| s.score.as_ref()) {
            kinds.insert(score.clone(), VarKind::Value);
        }
        match clause {
            Clause::Match { patterns, .. } => check_pattern_vars(patterns, &mut kinds, false)?,
            Clause::Create { patterns } => check_pattern_vars(patterns, &mut kinds, true)?,
            Clause::Merge { pattern, .. } => check_pattern_vars(std::slice::from_ref(pattern), &mut kinds, true)?,
            _ => {}
        }
        check_clause_types(clause, &kinds)?;
        if let Clause::Return(p) = clause
            && p.star && p.items.is_empty() && bound.is_empty()
        {
            return Err(Error::Semantic("RETURN * needs at least one variable in scope".into()));
        }
        let input = Box::new(op);
        // Patterns that only test or count a node's relationships become degree lookups.
        let rewritten = rewrite_clause_degrees(clause, &bound);
        let clause = rewritten.as_ref().unwrap_or(clause);
        op = match clause {
            Clause::Match {
                optional,
                patterns,
                where_,
                ..
            } => Operator::Match {
                input,
                optional: *optional,
                plan: plan_match(ex, patterns, search, where_.as_ref(), &bound)?,
            },
            Clause::Create { patterns } if patterns.iter().any(|p| p.shortest.is_some()) => {
                return Err(Error::Semantic("shortestPath(...) cannot be used in CREATE".into()));
            }
            Clause::Merge { pattern, .. } if pattern.shortest.is_some() => {
                return Err(Error::Semantic("shortestPath(...) cannot be used in MERGE".into()));
            }
            Clause::Create { patterns } if patterns.iter().any(has_label_expr) => {
                return Err(Error::Semantic(
                    "CREATE needs plain labels (`:A:B` or `:A&B`) and a single relationship type".into(),
                ));
            }
            Clause::Merge { pattern, .. } if pattern.chain.iter().any(|(r, _)| r.types.len() != 1 || r.type_expr.is_some()) => {
                return Err(Error::Semantic("MERGE needs exactly one type for each relationship".into()));
            }
            Clause::Merge { pattern, .. } if has_label_expr(pattern) => {
                return Err(Error::Semantic(
                    "MERGE needs plain labels (`:A:B` or `:A&B`) and a single relationship type".into(),
                ));
            }
            Clause::Create { patterns } => Operator::Create {
                input,
                patterns: patterns.clone(),
            },
            Clause::Merge {
                pattern,
                on_create,
                on_match,
            } => Operator::Merge {
                input,
                pattern: pattern.clone(),
                on_create: on_create.clone(),
                on_match: on_match.clone(),
            },
            Clause::Set(items) => Operator::Set {
                input,
                items: items.clone(),
            },
            Clause::Remove(items) => Operator::Remove {
                input,
                items: items.clone(),
            },
            Clause::Delete { detach, exprs } => Operator::Delete {
                input,
                detach: *detach,
                exprs: exprs.clone(),
            },
            Clause::Unwind { expr, var } => Operator::Unwind {
                input,
                expr: expr.clone(),
                var: var.clone(),
            },
            Clause::With(p) | Clause::Return(p) => plan_projection(input, p),
            Clause::CallSubquery { scope, query, in_transactions, optional } => {
                let imports = call_imports(scope, query, &bound)?;
                let (plan, mut columns) = QueryPlan::build_subquery(query, ex, &imports)?;
                if let Some(c) = columns.iter().find(|c| bound.contains(c)) {
                    return Err(Error::Semantic(format!(
                        "variable `{c}` already declared; a CALL subquery cannot return it"
                    )));
                }
                // `IN TRANSACTIONS` runs through `Database` (see `batched`), never this
                // operator; planning it here checks the query and binds its variables.
                if let Some(status) = in_transactions.as_ref().and_then(|t| t.report_status.as_ref()) {
                    if bound.contains(status) || columns.contains(status) {
                        return Err(Error::Semantic(format!("variable `{status}` already declared")));
                    }
                    columns.push(status.clone());
                }
                let returns = matches!(plan.parts.first(), Some(PartPlan::Pipeline { returns: true, .. }));
                let updating = plan.is_updating();
                Operator::Call {
                    input,
                    plan: Box::new(plan),
                    imports,
                    columns,
                    returns,
                    updating,
                    optional: *optional,
                }
            }
            Clause::Foreach { var, list, body } => {
                if bound.contains(var) {
                    return Err(Error::Semantic(format!("variable `{var}` already declared")));
                }
                if let Some(c) = body.iter().find(|c| {
                    !matches!(
                        c,
                        Clause::Create { .. }
                            | Clause::Merge { .. }
                            | Clause::Set(_)
                            | Clause::Remove(_)
                            | Clause::Delete { .. }
                            | Clause::Foreach { .. }
                    )
                }) {
                    return Err(Error::Semantic(format!(
                        "{} cannot be used inside FOREACH (only CREATE, MERGE, SET, REMOVE, DELETE and FOREACH)",
                        c.name()
                    )));
                }
                let mut imports = bound.clone();
                imports.push(var.clone());
                let (part, _) = plan_part(&SingleQuery { clauses: body.clone() }, ex, &imports)?;
                Operator::Foreach {
                    input,
                    var: var.clone(),
                    list: list.clone(),
                    body: Box::new(QueryPlan {
                        parts: vec![part],
                        union_all: false,
                    }),
                    imports,
                }
            }
            Clause::LoadCsv {
                headers,
                url,
                var,
                terminator,
            } => {
                if bound.contains(var) {
                    return Err(Error::Semantic(format!("variable `{var}` already declared")));
                }
                let terminator = match terminator.as_deref() {
                    None => b',',
                    Some(t) if t.len() == 1 && t.is_ascii() => t.as_bytes()[0],
                    Some(t) => {
                        return Err(Error::Semantic(format!(
                            "FIELDTERMINATOR must be a single ASCII character, not `{t}`"
                        )));
                    }
                };
                Operator::LoadCsv {
                    input,
                    headers: *headers,
                    url: url.clone(),
                    var: var.clone(),
                    terminator,
                }
            }
            Clause::CallProcedure { name, args, yields, optional } => plan_procedure_call(
                ex,
                input,
                name,
                args.as_deref(),
                yields.as_ref(),
                &bound,
                q.clauses.len() == 1,
                *optional,
            )?,
            Clause::CreateIndex { .. }
            | Clause::DropIndex { .. }
            | Clause::ShowIndexes
            | Clause::CreateConstraint { .. }
            | Clause::DropConstraint { .. }
            | Clause::ShowConstraints
            | Clause::ShowProcedures
            | Clause::ShowFunctions { .. } => {
                unreachable!("schema clauses are planned above")
            }
        };
        match clause {
            Clause::Match { patterns, search, .. } => {
                for v in patterns.iter().flat_map(PatternPart::variables) {
                    add(&mut bound, v);
                }
                if let Some(score) = search.as_ref().and_then(|s| s.score.as_ref()) {
                    add(&mut bound, score);
                }
            }
            Clause::Create { patterns } => {
                for v in patterns.iter().flat_map(PatternPart::variables) {
                    add(&mut bound, v);
                }
            }
            Clause::Merge { pattern, .. } => {
                for v in pattern.variables() {
                    add(&mut bound, v);
                }
            }
            Clause::Unwind { var, .. } | Clause::LoadCsv { var, .. } => add(&mut bound, var),
            Clause::CallSubquery { .. } => {
                if let Operator::Call { columns, .. } = &op {
                    for c in columns {
                        add(&mut bound, c);
                    }
                }
            }
            Clause::CallProcedure { .. } => {
                let mut o = &op;
                if let Operator::Filter { input, .. } = o {
                    o = input;
                }
                if let Operator::ProcedureCall { fields, .. } = o {
                    for (_, v) in fields {
                        add(&mut bound, v);
                    }
                }
            }
            Clause::With(p) | Clause::Return(p) => {
                if p.star {
                    bound.sort();
                } else {
                    bound.clear();
                }
                for it in &p.items {
                    add(&mut bound, &it.alias);
                }
            }
            _ => {}
        }
        // Keep `kinds` in step with `bound`.
        let mut next: HashMap<String, VarKind> = HashMap::new();
        for v in &bound {
            let kind = match clause {
                Clause::With(p) | Clause::Return(p) => match p.items.iter().rev().find(|it| &it.alias == v) {
                    Some(it) => expr_kind(&it.expr, &kinds),
                    None => kinds.get(v).copied().unwrap_or(VarKind::Unknown),
                },
                _ => kinds.get(v).copied().unwrap_or(VarKind::Unknown),
            };
            next.insert(v.clone(), kind);
        }
        kinds = next;
    }
    // A standalone `CALL` returns what it yields.
    let returns = match q.clauses.last() {
        Some(Clause::Return(_)) => true,
        Some(Clause::CallProcedure { .. }) => q.clauses.len() == 1 && !bound.is_empty(),
        _ => false,
    };
    let columns = if returns { bound } else { Vec::new() };
    let mut op = op;
    rewrite_tree(&mut op, ex);
    let op = crate::accel::accelerate(q, ex, imported, op);
    Ok((PartPlan::Pipeline { root: op, returns }, columns))
}

/// Plans `CALL name(args) [YIELD …]`. `standalone`: the call is the whole query part, so
/// it may leave out the parentheses (arguments come from the parameters of the same
/// names) and `YIELD` (every output is returned), and may use `YIELD *`.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_procedure_call(
    ex: &Executor,
    input: Box<Operator>,
    name: &str,
    args: Option<&[Expr]>,
    yields: Option<&ProcedureYield>,
    bound: &[String],
    standalone: bool,
    optional: bool,
) -> Result<Operator> {
    let procedure = ex.procedures.resolve(name)?.clone();
    let sig = &procedure.signature;
    let mut args: Vec<Expr> = match args {
        Some(a) => a.to_vec(),
        None if standalone => sig
            .inputs
            .iter()
            .map(|p| match &p.default {
                Some(d) => {
                    // The plan depends on which parameters are given.
                    ex.plan_not_reusable();
                    if ex.params.contains_key(&p.name) { Expr::Param(p.name.clone()) } else { Expr::Literal(d.clone()) }
                }
                None => Expr::Param(p.name.clone()),
            })
            .collect(),
        None => {
            return Err(Error::Semantic(format!(
                "a procedure call inside a larger query needs its arguments in parentheses: `{name}(…)`"
            )));
        }
    };
    if args.len() < sig.required() || args.len() > sig.inputs.len() {
        let expected = if sig.required() == sig.inputs.len() {
            sig.inputs.len().to_string()
        } else {
            format!("{} to {}", sig.required(), sig.inputs.len())
        };
        return Err(Error::Semantic(format!(
            "procedure `{}` takes {expected} argument(s), got {}: {}",
            sig.name,
            args.len(),
            sig.text()
        )));
    }
    for (a, p) in args.iter().zip(&sig.inputs) {
        typecheck::check_procedure_arg(a, p.ty, &sig.name, &p.name)?;
    }
    for p in &sig.inputs[args.len()..] {
        args.push(Expr::Literal(p.default.clone().expect("only optional parameters are left")));
    }
    let all = || sig.outputs.iter().cloned().enumerate().collect::<Vec<_>>();
    let fields: Vec<(usize, String)> = match yields {
        None if standalone => all(),
        None if sig.outputs.is_empty() => Vec::new(),
        None => {
            return Err(Error::Semantic(format!(
                "a procedure call inside a larger query must use YIELD: {}",
                sig.text()
            )));
        }
        Some(_) if sig.outputs.is_empty() => {
            return Err(Error::Semantic(format!(
                "cannot YIELD from the VOID procedure `{}`",
                sig.name
            )));
        }
        Some(y) if y.star => {
            if !standalone {
                return Err(Error::Semantic(
                    "YIELD * can only be used in a standalone procedure call".into(),
                ));
            }
            all()
        }
        Some(y) => y
            .items
            .iter()
            .map(|(field, var)| {
                sig.outputs
                    .iter()
                    .position(|o| o == field)
                    .map(|i| (i, var.clone()))
                    .ok_or_else(|| {
                        Error::Semantic(format!(
                            "procedure `{}` has no output `{field}`: {}",
                            sig.name,
                            sig.text()
                        ))
                    })
            })
            .collect::<Result<_>>()?,
    };
    let mut seen = HashSet::new();
    for (_, v) in &fields {
        if bound.contains(v) || !seen.insert(v) {
            return Err(Error::Semantic(format!("variable `{v}` already declared")));
        }
    }
    let op = Operator::ProcedureCall {
        input,
        procedure,
        args,
        fields,
        optional,
    };
    Ok(match yields.and_then(|y| y.where_.as_ref()) {
        Some(predicate) => {
            if predicate.contains_aggregate() {
                return Err(Error::Semantic("aggregate functions are not allowed in WHERE".into()));
            }
            Operator::Filter {
                input: Box::new(op),
                predicate: predicate.clone(),
            }
        }
        None => op,
    })
}

/// The outer variables (of `bound`) a `CALL { … }` subquery imports.
pub(super) fn call_imports(scope: &CallScope, query: &Query, bound: &[String]) -> Result<Vec<String>> {
    match scope {
        CallScope::All => Ok(bound.to_vec()),
        CallScope::Vars(vars) => {
            for v in vars {
                if !bound.contains(v) {
                    return Err(Error::Semantic(format!("variable `{v}` not defined")));
                }
            }
            Ok(vars.clone())
        }
        CallScope::Implicit => {
            // An importing `WITH`: the first clause, projecting outer variables as
            // themselves (or `*`).
            let mut out: Vec<String> = Vec::new();
            for part in &query.parts {
                let Some(Clause::With(p)) = part.clauses.first() else {
                    continue;
                };
                let mut names: Vec<&String> = Vec::new();
                if p.star {
                    names.extend(bound);
                }
                for it in &p.items {
                    if let Expr::Var(v) = &it.expr
                        && *v == it.alias
                        && bound.contains(v)
                    {
                        names.push(v);
                    }
                }
                for n in names {
                    if !out.contains(n) {
                        out.push(n.clone());
                    }
                }
            }
            Ok(out)
        }
    }
}

pub(super) fn plan_projection(input: Box<Operator>, p: &Projection) -> Operator {
    let items: Vec<Item> = p
        .items
        .iter()
        .map(|it| (it.alias.clone(), it.expr.clone()))
        .collect();
    let aggregates = items.iter().any(|(_, e)| e.contains_aggregate());
    let mut op = if aggregates {
        Operator::Aggregate {
            input,
            star: p.star,
            items: items.clone(),
        }
    } else {
        Operator::Project {
            input,
            star: p.star,
            items: items.clone(),
        }
    };
    if p.distinct {
        op = Operator::Distinct {
            input: Box::new(op),
        };
    }
    if !p.order_by.is_empty() {
        let keys: Vec<SortItem> = if aggregates {
            p.order_by
                .iter()
                .map(|s| SortItem {
                    expr: sort_key_over_items(&s.expr, &p.items).unwrap_or_else(|_| s.expr.clone()),
                    descending: s.descending,
                })
                .collect()
        } else {
            p.order_by.clone()
        };
        op = match &p.limit {
            Some(limit) => Operator::Top {
                input: Box::new(op),
                keys: keys.clone(),
                items,
                skip: p.skip.clone(),
                limit: limit.clone(),
            },
            None => Operator::Sort {
                input: Box::new(op),
                keys: keys.clone(),
                items,
            },
        };
    }
    if let Some(count) = &p.skip {
        op = Operator::Skip {
            input: Box::new(op),
            count: count.clone(),
        };
    }
    if let Some(count) = &p.limit {
        op = Operator::Limit {
            input: Box::new(op),
            count: count.clone(),
        };
    }
    // The WHERE of a WITH that neither aggregates nor is DISTINCT also sees the
    // variables coming in (`WITH c WHERE r IS NULL`), so it runs before `Select`.
    let sees_source = !aggregates && !p.distinct;
    let filter = |op: Operator| match &p.where_ {
        Some(w) => Operator::Filter {
            input: Box::new(op),
            // After DISTINCT or aggregating, parts equal to a projected item read its column.
            predicate: if sees_source { w.clone() } else { sort_key_over_items(w, &p.items).unwrap_or_else(|_| w.clone()) },
        },
        None => op,
    };
    if sees_source {
        op = filter(op);
    }
    op = Operator::Select {
        input: Box::new(op),
    };
    if !sees_source {
        op = filter(op);
    }
    op
}

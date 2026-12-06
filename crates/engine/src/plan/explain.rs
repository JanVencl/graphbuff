//! `EXPLAIN` / `PROFILE` description of plans, and the text of expressions and patterns.

use super::*;

impl Operator {
    /// One line describing this operator (without its input).
    pub(super) fn describe(&self) -> String {
        use Operator as O;
        let items = |star: bool, items: &[Item]| {
            let mut names: Vec<&str> = Vec::new();
            if star {
                names.push("*");
            }
            names.extend(items.iter().map(|(a, _)| a.as_str()));
            names.join(", ")
        };
        let sort_keys = |keys: &[SortItem]| {
            keys.iter()
                .map(|k| format!("{}{}", expr_text(&k.expr), if k.descending { " DESC" } else { "" }))
                .collect::<Vec<_>>()
                .join(", ")
        };
        match self {
            O::Start => "Start".into(),
            O::Match { optional: true, .. } => "Optional".into(),
            O::Match { .. } => unreachable!("a MATCH is explained as its steps"),
            O::Create { patterns, .. } => {
                let pats: Vec<String> = patterns.iter().map(pattern_text).collect();
                format!("Create {}", pats.join(", "))
            }
            O::Merge { pattern, .. } => format!("Merge {}", pattern_text(pattern)),
            O::Set { items, .. } => format!("Set ({} items)", items.len()),
            O::Remove { items, .. } => format!("Remove ({} items)", items.len()),
            O::Delete { detach, exprs, .. } => format!(
                "{} ({} items)",
                if *detach { "DetachDelete" } else { "Delete" },
                exprs.len()
            ),
            O::Unwind { var, .. } => format!("Unwind AS {var}"),
            O::Project { star: false, items: it, input } if matches!(**input, O::Start) && !it.is_empty() && it.iter().all(|(_, e)| stored_count_text(e).is_some()) => {
                let (kind, of) = stored_count_text(&it[0].1).expect("checked above");
                format!("{kind}CountFromCountStore {of} AS {}", items(false, it))
            }
            O::Project { star, items: it, .. } => {
                format!("Project {}{}", items(*star, it), degree_note(it.iter().map(|(_, e)| e)))
            }
            O::Aggregate { star, items: it, .. } => {
                format!("Aggregate {}{}", items(*star, it), degree_note(it.iter().map(|(_, e)| e)))
            }
            O::Distinct { .. } => "Distinct".into(),
            O::Sort { keys, .. } => format!("Sort {}", sort_keys(keys)),
            O::Top { keys, skip, limit, .. } => match skip {
                Some(skip) => format!(
                    "Top {} + {} by {}",
                    expr_text(skip),
                    expr_text(limit),
                    sort_keys(keys)
                ),
                None => format!("Top {} by {}", expr_text(limit), sort_keys(keys)),
            },
            O::Skip { count, .. } => format!("Skip {}", expr_text(count)),
            O::Limit { count, .. } => format!("Limit {}", expr_text(count)),
            O::Select { .. } => "Select".into(),
            O::Filter { predicate, .. } => format!("Filter{}", degree_note(std::iter::once(predicate))),
            O::Call { imports, .. } if imports.is_empty() => "CallSubquery".into(),
            O::Call { imports, .. } => format!("CallSubquery ({})", imports.join(", ")),
            O::Foreach { var, .. } => format!("Foreach {var}"),
            O::Kernel { op, note, .. } => op.describe(note),
            O::LoadCsv { headers, var, .. } => {
                format!("LoadCsv{} AS {var}", if *headers { " WITH HEADERS" } else { "" })
            }
            O::ProcedureCall {
                procedure, fields, ..
            } => {
                let sig = &procedure.signature;
                let yields: Vec<String> = fields
                    .iter()
                    .map(|(i, v)| match &sig.outputs[*i] {
                        f if f == v => v.clone(),
                        f => format!("{f} AS {v}"),
                    })
                    .collect();
                if yields.is_empty() {
                    format!("ProcedureCall {}()", sig.name)
                } else {
                    format!("ProcedureCall {}() YIELD {}", sig.name, yields.join(", "))
                }
            }
        }
    }

    pub(super) fn describe_into(&self, out: &mut Lines, mut depth: usize) {
        let mut op = Some(self);
        while let Some(o) = op {
            match o {
                // A match is its steps, last first, on top of its input.
                Operator::Match {
                    optional: false,
                    plan,
                    ..
                } => depth = describe_steps(&plan.steps, &plan.estimates, out, depth),
                // An optional match runs its steps per input row, from an `Argument`.
                Operator::Match {
                    optional: true,
                    plan,
                    ..
                } => {
                    out.push(depth, "Optional".into(), None, Some(profile_key(o)));
                    let d = describe_steps(&plan.steps, &plan.estimates, out, depth + 1);
                    out.push(d, "Argument".into(), None, None);
                    depth += 1;
                }
                // The subquery is a branch under the call, beside its input.
                Operator::Call { plan, .. } | Operator::Foreach { body: plan, .. } => {
                    out.push(depth, o.describe(), None, Some(profile_key(o)));
                    for part in &plan.parts {
                        if let PartPlan::Pipeline { root, .. } = part {
                            root.describe_into(out, depth + 1);
                        }
                    }
                    depth += 1;
                }
                _ => {
                    out.push(depth, o.describe(), None, Some(profile_key(o)));
                    depth += 1;
                }
            }
            op = o.input();
        }
    }
}

/// Adds match steps, last first, each one level deeper; returns the depth after them.
/// A join's build side is an extra branch under it. Each step carries its estimated rows
/// (per input row).
pub(super) fn describe_steps(steps: &[Step], estimates: &[f64], out: &mut Lines, mut depth: usize) -> usize {
    for (step, rows) in steps.iter().zip(estimates).rev() {
        out.push(depth, step.describe(), Some(*rows), Some(profile_key(step)));
        if let Step::Join {
            right,
            right_estimates,
            ..
        } = step
        {
            describe_steps(right, right_estimates, out, depth + 1);
        }
        depth += 1;
    }
    depth
}

pub(super) fn shown(name: &str) -> &str {
    if is_hidden(name) { "" } else { name }
}

impl Step {
    pub(super) fn describe(&self) -> String {
        match self {
            Step::NodeStart { var, node, start } => {
                let n = node_text(&NodePattern {
                    var: Some(shown(var).to_string()).filter(|v| !v.is_empty()),
                    ..node.clone()
                });
                match start {
                    Start::Bound => format!("Argument {n}"),
                    Start::Seek { sources, composite, .. } => {
                        let keys = seek_text(sources, composite, |l| format!(":{l}"));
                        format!("NodeIndexSeek {n} on {keys}")
                    }
                    // Name the scanned label only when there is a choice.
                    Start::LabelScan(l) if node.labels.len() > 1 => {
                        format!("NodeByLabelScan {n} on :{l}")
                    }
                    Start::LabelScan(_) => format!("NodeByLabelScan {n}"),
                    Start::AllNodes => format!("AllNodesScan {n}"),
                    Start::IndexOrdered { label, key, descending } => format!(
                        "NodeIndexScan {n} on :{label}({key}) {}",
                        if *descending { "DESC" } else { "ASC" }
                    ),
                }
            }
            Step::RelSeek {
                rel,
                left,
                right,
                pattern,
                left_node,
                right_node,
                dir,
                sources,
                composite,
                ..
            } => {
                let named = |var: &str, np: &NodePattern| {
                    node_text(&NodePattern {
                        var: Some(shown(var).to_string()).filter(|v| !v.is_empty()),
                        ..np.clone()
                    })
                };
                let r = rel_text(&RelPattern {
                    var: Some(shown(rel).to_string()).filter(|v| !v.is_empty()),
                    ..pattern.clone()
                });
                let kind = if *dir == Direction::Both { "Undirected" } else { "Directed" };
                let keys = seek_text(sources, composite, |t| format!("[:{t}]"));
                format!(
                    "{kind}RelationshipIndexSeek {}{r}{} on {keys}",
                    named(left, left_node),
                    named(right, right_node)
                )
            }
            Step::Expand {
                from,
                rel,
                to,
                pattern,
                node,
                dir,
                to_bound,
                distinct,
                ..
            } => {
                let r = RelPattern {
                    var: Some(shown(rel).to_string()).filter(|v| !v.is_empty()),
                    direction: match dir {
                        Direction::Outgoing => RelDirection::Right,
                        Direction::Incoming => RelDirection::Left,
                        Direction::Both => RelDirection::Both,
                    },
                    ..pattern.clone()
                };
                let t = NodePattern {
                    var: Some(shown(to).to_string()).filter(|v| !v.is_empty()),
                    ..node.clone()
                };
                format!(
                    "{}({}) ({}){}{}",
                    if pattern.length.is_some() { "VarLengthExpand" } else { "Expand" },
                    if *distinct {
                        "Pruning"
                    } else if *to_bound {
                        "Into"
                    } else {
                        "All"
                    },
                    shown(from),
                    rel_text(&r),
                    node_text(&t)
                )
            }
            Step::BuildPath { var, .. } => format!("ProjectPath {var}"),
            Step::ShortestPath {
                from,
                to,
                rel,
                path,
                pattern,
                dir,
                all,
                predicates,
                ..
            } => {
                let r = RelPattern {
                    var: Some(shown(rel).to_string()).filter(|v| !v.is_empty()),
                    direction: match dir {
                        Direction::Outgoing => RelDirection::Right,
                        Direction::Incoming => RelDirection::Left,
                        Direction::Both => RelDirection::Both,
                    },
                    ..pattern.clone()
                };
                format!(
                    "{}{} ({}){}({}){}",
                    if *all { "AllShortestPaths" } else { "ShortestPath" },
                    path.as_ref().map(|p| format!(" {p} =")).unwrap_or_default(),
                    shown(from),
                    rel_text(&r),
                    shown(to),
                    if predicates.is_empty() { "" } else { " with predicates" }
                )
            }
            Step::Join { keys, .. } if keys.is_empty() => "CartesianProduct".into(),
            Step::Join { keys, .. } => format!(
                "HashJoin {}",
                keys.iter()
                    .map(|(l, r)| format!("{} = {}", expr_text(l), expr_text(r)))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Step::VectorSearch(s) => s.describe(),
            Step::Filter(e) => format!("Filter{}", degree_note(std::iter::once(e))),
        }
    }
}

/// ` with GetDegree …`: the degree lookups ([`rewrite`]) in `exprs`, if any.
pub(super) fn degree_note<'e>(exprs: impl Iterator<Item = &'e Expr>) -> String {
    let mut found: Vec<String> = Vec::new();
    for e in exprs {
        e.walk(&mut |x| {
            if let Some(t) = DegreeLookup::of(x)
                && !found.contains(&t)
            {
                found.push(t);
            }
        });
    }
    if found.is_empty() { String::new() } else { format!(" with GetDegree {}", found.join(", ")) }
}

/// For a read of the store's counts: `Node` or `Relationship`, and the pattern counted.
fn stored_count_text(e: &Expr) -> Option<(&'static str, String)> {
    let Expr::Function { name, args, .. } = e else { return None };
    let arg = |i: usize| match args.get(i) {
        Some(Expr::Literal(Value::String(s))) => vec![s.to_string()],
        Some(Expr::Literal(Value::List(l))) => l.iter().filter_map(Value::as_str).map(str::to_string).collect(),
        _ => Vec::new(),
    };
    match name.as_str() {
        crate::functions::NODE_COUNT => Some(("Node", match arg(0).first() {
            Some(l) => format!("(:{l})"),
            None => "()".into(),
        })),
        crate::functions::RELATIONSHIP_COUNT => {
            let types = arg(0);
            let rel = if types.is_empty() { String::new() } else { format!("[:{}]", types.join("|")) };
            Some(("Relationship", format!("()-{rel}->()")))
        }
        _ => None,
    }
}

/// A short rendering of an expression: names, literals and parameters; `…` otherwise.
pub(crate) fn expr_text(e: &Expr) -> String {
    match e {
        Expr::Literal(v) => v.to_string(),
        Expr::Param(p) => format!("${p}"),
        Expr::Var(v) => v.clone(),
        Expr::Property(t, k) => format!("{}.{k}", expr_text(t)),
        _ => "…".into(),
    }
}

/// The seeks of a start step for `EXPLAIN`: `:L(k) =` and `:L(a, b) =`, joined by `|`.
pub(super) fn seek_text(sources: &[SeekSource], composite: &[CompositeSeek], label: impl Fn(&str) -> String) -> String {
    let single = sources
        .iter()
        .map(|s| format!("{}({}) {}", label(&s.label), s.key, s.kind.text()));
    let multi = composite
        .iter()
        .map(|c| format!("{}({}) =", label(&c.label), c.keys.join(", ")));
    single.chain(multi).collect::<Vec<_>>().join(" | ")
}

/// Whether a pattern uses a label or type expression beyond plain labels and types.
pub(super) fn has_label_expr(p: &PatternPart) -> bool {
    p.start.label_expr.is_some()
        || p.chain
            .iter()
            .any(|(r, n)| r.type_expr.is_some() || n.label_expr.is_some())
}

pub(super) fn node_text(n: &NodePattern) -> String {
    let mut s = String::from("(");
    if let Some(v) = &n.var {
        s.push_str(v);
    }
    match &n.label_expr {
        Some(e) => {
            s.push(':');
            s.push_str(&e.to_string());
        }
        None => {
            for l in &n.labels {
                s.push(':');
                s.push_str(l);
            }
        }
    }
    if n.props.is_some() {
        s.push_str(" {…}");
    }
    s.push(')');
    s
}

pub(super) fn rel_text(r: &RelPattern) -> String {
    let mut inner = String::new();
    if let Some(v) = &r.var {
        inner.push_str(v);
    }
    if let Some(e) = &r.type_expr {
        inner.push(':');
        inner.push_str(&e.to_string());
    } else if !r.types.is_empty() {
        inner.push(':');
        inner.push_str(&r.types.join("|"));
    }
    if let Some(len) = r.length {
        inner.push('*');
        inner.push_str(&len.min.to_string());
        inner.push_str("..");
        if let Some(max) = len.max {
            inner.push_str(&max.to_string());
        }
    }
    if r.props.is_some() {
        inner.push_str(" {…}");
    }
    let body = if inner.is_empty() { String::new() } else { format!("[{inner}]") };
    match r.direction {
        RelDirection::Right => format!("-{body}->"),
        RelDirection::Left => format!("<-{body}-"),
        RelDirection::Both => format!("-{body}-"),
    }
}

pub(crate) fn pattern_text(p: &PatternPart) -> String {
    let mut s = String::new();
    if let Some(v) = &p.var {
        s.push_str(v);
        s.push_str(" = ");
    }
    s.push_str(&node_text(&p.start));
    for (r, n) in &p.chain {
        s.push_str(&rel_text(r));
        s.push_str(&node_text(n));
    }
    s
}

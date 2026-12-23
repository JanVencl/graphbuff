//! Expression evaluation.

use std::collections::BTreeMap;

use graphbuff_core::interrupt::CHECK_EVERY;
use graphbuff_core::{Error, Result, Value};
use std::rc::Rc;

use graphbuff_cypher::ast::{
    BinaryOp, Clause, Expr, LabelExpr, MapProjectionItem, PatternPart, Quantifier, Query, QueryMode, SingleQuery, SubqueryKind,
    UnaryOp,
};

use crate::context::{Env, Executor, Row, Scope, SubPlan, SubShape, SubSource};
use crate::plan::QueryPlan;
use crate::ops::{add, arith, cypher_cmp, cypher_eq};

/// Three-valued boolean: `None` is null.
pub(crate) fn to_tri(v: Value, ctx: &str) -> Result<Option<bool>> {
    match v {
        Value::Null => Ok(None),
        Value::Bool(b) => Ok(Some(b)),
        other => Err(Error::Type(format!(
            "expected a boolean for {ctx}, got {}",
            other.type_name()
        ))),
    }
}

fn from_tri(t: Option<bool>) -> Value {
    t.map_or(Value::Null, Value::Bool)
}

fn list_index(len: usize, i: i64) -> Option<usize> {
    let idx = if i < 0 { len as i64 + i } else { i };
    (0..len as i64).contains(&idx).then_some(idx as usize)
}

/// Clamp a slice bound (supports negative indices).
fn slice_bound(len: usize, i: i64) -> usize {
    let idx = if i < 0 { len as i64 + i } else { i };
    idx.clamp(0, len as i64) as usize
}

/// `NOT v`, `-v` and `+v`.
pub(crate) fn eval_unary(op: UnaryOp, v: Value) -> Result<Value> {
    match op {
        UnaryOp::Not => Ok(from_tri(to_tri(v, "NOT")?.map(|b| !b))),
        UnaryOp::Neg => match v {
            Value::Null => Ok(Value::Null),
            Value::Int(i) => i.checked_neg().map(Value::Int).ok_or_else(|| Error::Runtime("integer overflow".into())),
            Value::Float(f) => Ok(Value::Float(-f)),
            Value::Series(s) => crate::functions::negated(&s),
            o => Err(Error::Type(format!("cannot negate {}", o.type_name()))),
        },
        UnaryOp::Pos => match v {
            Value::Null | Value::Int(_) | Value::Float(_) | Value::Series(_) => Ok(v),
            o => Err(Error::Type(format!("unary '+' expects a number, got {}", o.type_name()))),
        },
    }
}

impl Executor<'_> {
    /// Evaluates a predicate: only `true` passes; `null` and `false` don't.
    pub fn eval_predicate(&self, e: &Expr, env: &Env) -> Result<bool> {
        Ok(to_tri(self.eval(e, env)?, "WHERE")? == Some(true))
    }

    /// `EXISTS { … }`, `COUNT { … }`, `COLLECT { … }`: runs the subquery from a row with
    /// every variable visible here.
    fn eval_subquery(&self, kind: SubqueryKind, query: &Query, env: &Env) -> Result<Value> {
        let source = SubSource::Query(query as *const Query as usize);
        self.run_expression_subquery(kind, source, || Ok(query.clone()), env)
    }

    /// A pattern predicate (`WHERE (a)-->(:B)`): whether `EXISTS { MATCH part }` finds a
    /// row, planned like any `MATCH`.
    fn eval_pattern_predicate(&self, part: &PatternPart, env: &Env) -> Result<bool> {
        let source = SubSource::Pattern(part as *const PatternPart as usize);
        let query = || {
            Ok(Query {
                parts: vec![SingleQuery {
                    clauses: vec![Clause::Match {
                        optional: false,
                        patterns: vec![part.clone()],
                        search: None,
                        where_: None,
                    }],
                }],
                union_all: false,
                mode: QueryMode::Run,
            })
        };
        Ok(self.run_expression_subquery(SubqueryKind::Exists, source, query, env)? == Value::Bool(true))
    }

    /// Plans (once per `source` and set of visible variables) and runs an expression
    /// subquery; `query` gives its text only when it must be planned.
    fn run_expression_subquery(
        &self,
        kind: SubqueryKind,
        source: SubSource,
        query: impl FnOnce() -> Result<Query>,
        env: &Env,
    ) -> Result<Value> {
        // Rows of one stream share their scope: then the plan and where the start row's
        // values come from are known from the row before.
        let start = |shape: &SubShape| {
            let row: Row = shape
                .from
                .iter()
                .map(|&(local, i)| {
                    let v = if local {
                        i.map(|i| &env.locals[i].1)
                    } else {
                        i.and_then(|i| env.row.get(i))
                    };
                    v.cloned().unwrap_or(Value::Null)
                })
                .collect();
            (shape.sub.clone(), row)
        };
        let known = self
            .subshapes
            .borrow()
            .get(&source)
            .filter(|s| s.outer.id() == env.scope.id() && s.locals.iter().eq(env.locals.iter().map(|(n, _)| *n)))
            .map(start);
        let (sub, row) = match known {
            Some(found) => found,
            None => {
                let shape = self.subquery_shape(kind, source, query, env)?;
                let found = start(&shape);
                self.subshapes.borrow_mut().insert(source, shape);
                found
            }
        };
        Ok(match kind {
            SubqueryKind::Exists => Value::Bool(!self.stream_subquery(&sub.plan, &sub.scope, &row, 1)?.1.is_empty()),
            SubqueryKind::Count => Value::Int(self.count_subquery(&sub.plan, &sub.scope, &row)? as i64),
            SubqueryKind::Collect => {
                let (_, rows) = self.stream_subquery(&sub.plan, &sub.scope, &row, usize::MAX)?;
                Value::list(rows.into_iter().map(|mut r| r.swap_remove(0)).collect())
            }
        })
    }

    /// The plan of an expression subquery run in `env` (planned now if it was not yet for
    /// the variables visible there), and where its start row's values are in `env`.
    fn subquery_shape(
        &self,
        kind: SubqueryKind,
        source: SubSource,
        query: impl FnOnce() -> Result<Query>,
        env: &Env,
    ) -> Result<SubShape> {
        let mut names: Vec<String> = Vec::new();
        let visible = env.scope.names().iter().map(String::as_str).chain(env.locals.iter().map(|(n, _)| *n));
        for n in visible {
            if !n.starts_with('\u{0}') && !names.iter().any(|m| m == n) {
                names.push(n.to_string());
            }
        }
        let key = (source, names);
        let cached = self.subplans.borrow().get(&key).cloned();
        let sub = match cached {
            Some(p) => p,
            None => {
                let plan = Rc::new(QueryPlan::build_expression_subquery(kind, &query()?, self, &key.1)?);
                let scope = Scope::from_names(key.1.iter().cloned())?;
                let sub = Rc::new(SubPlan { plan, scope });
                self.subplans.borrow_mut().insert(key, sub.clone());
                sub
            }
        };
        // As `Env::lookup` finds them: the last local of a name, else the scope's slot.
        let from = sub
            .scope
            .names()
            .iter()
            .map(|n| match env.locals.iter().rposition(|(l, _)| *l == n) {
                Some(i) => (true, Some(i)),
                None => (false, env.scope.get(n)),
            })
            .collect();
        Ok(SubShape {
            outer: env.scope.clone(),
            locals: env.locals.iter().map(|(n, _)| n.to_string()).collect(),
            from,
            sub,
        })
    }

    pub fn eval(&self, e: &Expr, env: &Env) -> Result<Value> {
        match e {
            Expr::Subquery { kind, query, .. } => self.eval_subquery(*kind, query, env),
            Expr::Literal(v) => Ok(v.clone()),
            Expr::Param(p) => {
                self.params.get(p).cloned().ok_or_else(|| Error::Semantic(format!("expected parameter ${p} to be provided")))
            }
            Expr::Var(name) => {
                env.lookup(name).cloned().ok_or_else(|| Error::Semantic(format!("variable `{name}` not defined")))
            }
            Expr::Property(target, key) => {
                let v = self.eval(target, env)?;
                self.property_of(&v, key)
            }
            Expr::Index(target, idx) => self.eval_index(target, idx, env),
            Expr::Slice(target, from, to) => self.eval_slice(target, from.as_deref(), to.as_deref(), env),
            Expr::List(items) => Ok(Value::list(items.iter().map(|i| self.eval(i, env)).collect::<Result<_>>()?)),
            Expr::Map(items) => {
                let mut m = BTreeMap::new();
                for (k, v) in items {
                    m.insert(k.clone(), self.eval(v, env)?);
                }
                Ok(Value::map(m))
            }
            Expr::Unary(op, inner) => eval_unary(*op, self.eval(inner, env)?),
            Expr::Binary(op, l, r) => self.eval_binary(*op, l, r, env),
            Expr::IsNull { expr, negated } => Ok(Value::Bool(self.eval(expr, env)?.is_null() != *negated)),
            Expr::HasLabels(target, labels) => self.eval_has_labels(target, labels, env),
            Expr::HasLabelExpr(target, expr) => self.eval_has_label_expr(target, expr, env),
            Expr::MapProjection { base, items } => self.eval_map_projection(base, items, env),
            Expr::Function { name, args, .. } if name == "exists" => {
                if args.len() != 1 {
                    return Err(Error::Semantic("exists() takes exactly one argument".into()));
                }
                match &args[0] {
                    p @ Expr::PatternPredicate(_) => self.eval(p, env),
                    other => Ok(Value::Bool(!self.eval(other, env)?.is_null())),
                }
            }
            Expr::Function { .. } | Expr::CountStar if e.is_aggregate_call() => {
                Err(Error::Semantic("aggregate functions are only allowed in RETURN and WITH projections".into()))
            }
            Expr::Function { name, args, .. } => {
                if name == "ts.slice"
                    && let Some(part) = self.slice_of_property(args, env)?
                {
                    return Ok(part);
                }
                let values = args.iter().map(|a| self.eval(a, env)).collect::<Result<Vec<_>>>()?;
                self.call_function(name, values)
            }
            Expr::CountStar => unreachable!("handled as aggregate above"),
            Expr::AggregateRef(i) => env
                .aggs
                .and_then(|a| a.get(*i))
                .cloned()
                .ok_or_else(|| Error::Semantic("aggregate used outside of an aggregation context".into())),
            Expr::Case { subject, whens, else_ } => self.eval_case(subject.as_deref(), whens, else_.as_deref(), env),
            Expr::ListComprehension { var, list, filter, map } => {
                self.eval_list_comprehension(var, list, filter.as_deref(), map.as_deref(), env)
            }
            Expr::Reduce { acc, init, var, list, expr } => {
                let Some(items) = self.list_operand(list, env, "reduce()")? else {
                    return Ok(Value::Null);
                };
                let init = self.eval(init, env)?;
                let with_acc = env.with_local(acc, init);
                let mut child = with_acc.with_local(var, Value::Null);
                for item in items {
                    child.set_last(0, item);
                    let value = self.eval(expr, &child)?;
                    child.set_last(1, value);
                }
                Ok(child.locals.swap_remove(child.locals.len() - 2).1)
            }
            Expr::Quantified { kind, var, list, pred } => self.eval_quantified(*kind, var, list, pred, env),
            Expr::PatternPredicate(part) => Ok(Value::Bool(self.eval_pattern_predicate(part, env)?)),
        }
    }

    /// The list `list` evaluates to; `None` for null. `what` names the expression in the
    /// error for another type.
    fn list_operand(&self, list: &Expr, env: &Env, what: &str) -> Result<Option<Vec<Value>>> {
        match self.eval(list, env)? {
            Value::Null => Ok(None),
            Value::List(items) => Ok(Some(graphbuff_core::take_items(items))),
            o => Err(Error::Type(format!("{what} expects a list, got {}", o.type_name()))),
        }
    }

    /// `target[idx]`: a list element, or a property of a map, node or relationship.
    fn eval_index(&self, target: &Expr, idx: &Expr, env: &Env) -> Result<Value> {
        let t = self.eval(target, env)?;
        let i = self.eval(idx, env)?;
        match (&t, &i) {
            (Value::Null, _) | (_, Value::Null) => Ok(Value::Null),
            (Value::List(items), Value::Int(n)) => Ok(list_index(items.len(), *n).map_or(Value::Null, |i| items[i].clone())),
            (Value::Map(_) | Value::Node(_) | Value::Rel(_), Value::String(k)) => self.property_of(&t, k),
            _ => Err(Error::Type(format!("cannot index {} with {}", t.type_name(), i.type_name()))),
        }
    }

    /// `target[from..to]`, either bound optional.
    fn eval_slice(&self, target: &Expr, from: Option<&Expr>, to: Option<&Expr>, env: &Env) -> Result<Value> {
        let t = self.eval(target, env)?;
        let from = from.map(|f| self.eval(f, env)).transpose()?;
        let to = to.map(|f| self.eval(f, env)).transpose()?;
        if t.is_null() || from.as_ref().is_some_and(Value::is_null) || to.as_ref().is_some_and(Value::is_null) {
            return Ok(Value::Null);
        }
        let Value::List(items) = t else {
            return Err(Error::Type(format!("cannot slice {}", t.type_name())));
        };
        let bound = |v: Option<Value>, default: usize| -> Result<usize> {
            match v {
                None => Ok(default),
                Some(Value::Int(i)) => Ok(slice_bound(items.len(), i)),
                Some(o) => Err(Error::Type(format!("slice bounds must be integers, got {}", o.type_name()))),
            }
        };
        let (a, b) = (bound(from, 0)?, bound(to, items.len())?);
        Ok(Value::list(if a < b { items[a..b].to_vec() } else { Vec::new() }))
    }

    /// `target:A:B`: whether a node has every label, or a relationship has every type.
    fn eval_has_labels(&self, target: &Expr, labels: &[String], env: &Env) -> Result<Value> {
        match self.eval(target, env)? {
            Value::Null => Ok(Value::Null),
            Value::Node(id) => {
                for l in labels {
                    if !self.store().node_has_label(id, l)? {
                        return Ok(Value::Bool(false));
                    }
                }
                Ok(Value::Bool(true))
            }
            Value::Rel(id) => {
                let t = self.store().relationship_type(id)?;
                Ok(Value::Bool(labels.iter().all(|l| t.as_deref() == Some(l.as_str()))))
            }
            o => Err(Error::Type(format!("label predicates require a node or a relationship, got {}", o.type_name()))),
        }
    }

    /// `target:(A|B&!C)`: a label expression over a node's labels or a relationship's type.
    fn eval_has_label_expr(&self, target: &Expr, expr: &LabelExpr, env: &Env) -> Result<Value> {
        match self.eval(target, env)? {
            Value::Null => Ok(Value::Null),
            Value::Node(id) => Ok(Value::Bool(expr.matches(&self.store().node_labels(id)?))),
            Value::Rel(id) => {
                let t: Vec<String> = self.store().relationship_type(id)?.into_iter().collect();
                Ok(Value::Bool(expr.matches(&t)))
            }
            o => Err(Error::Type(format!("label expressions require a node or a relationship, got {}", o.type_name()))),
        }
    }

    /// `base {.name, .*, key: expr, var}`.
    fn eval_map_projection(&self, base: &Expr, items: &[MapProjectionItem], env: &Env) -> Result<Value> {
        let b = self.eval(base, env)?;
        if b.is_null() {
            return Ok(Value::Null);
        }
        if !matches!(b, Value::Node(_) | Value::Rel(_) | Value::Map(_)) {
            return Err(Error::Type(format!(
                "a map projection needs a node, relationship or map, got {}",
                b.type_name()
            )));
        }
        let mut out = BTreeMap::new();
        for item in items {
            match item {
                MapProjectionItem::Property(k) => {
                    out.insert(k.clone(), self.property_of(&b, k)?);
                }
                MapProjectionItem::AllProperties => {
                    let all = match &b {
                        Value::Node(id) => self.store().node_properties(*id)?,
                        Value::Rel(id) => self.store().relationship_properties(*id)?,
                        Value::Map(m) => (**m).clone(),
                        _ => unreachable!("checked above"),
                    };
                    out.extend(all);
                }
                MapProjectionItem::Entry(k, e) => {
                    out.insert(k.clone(), self.eval(e, env)?);
                }
                MapProjectionItem::Var(v) => {
                    out.insert(v.clone(), self.eval(&Expr::Var(v.clone()), env)?);
                }
            }
        }
        Ok(Value::map(out))
    }

    /// `CASE [subject] WHEN … THEN … [ELSE …] END`.
    fn eval_case(&self, subject: Option<&Expr>, whens: &[(Expr, Expr)], else_: Option<&Expr>, env: &Env) -> Result<Value> {
        let subject = subject.map(|s| self.eval(s, env)).transpose()?;
        for (w, then) in whens {
            let hit = match &subject {
                Some(s) => cypher_eq(s, &self.eval(w, env)?) == Some(true),
                None => to_tri(self.eval(w, env)?, "CASE WHEN")? == Some(true),
            };
            if hit {
                return self.eval(then, env);
            }
        }
        else_.map_or(Ok(Value::Null), |e| self.eval(e, env))
    }

    /// `[var IN list WHERE filter | map]`.
    fn eval_list_comprehension(
        &self,
        var: &str,
        list: &Expr,
        filter: Option<&Expr>,
        map: Option<&Expr>,
        env: &Env,
    ) -> Result<Value> {
        let Some(items) = self.list_operand(list, env, "list comprehension")? else {
            return Ok(Value::Null);
        };
        let mut out = Vec::with_capacity(items.len());
        let mut child = env.with_local(var, Value::Null);
        for item in items {
            child.set_last(0, item);
            if let Some(f) = filter
                && !self.eval_predicate(f, &child)?
            {
                continue;
            }
            out.push(match map {
                Some(m) => self.eval(m, &child)?,
                None => std::mem::take(&mut child.locals.last_mut().expect("the item").1),
            });
        }
        Ok(Value::list(out))
    }

    /// `all`, `any`, `none` and `single(var IN list WHERE pred)`, in three-valued logic.
    fn eval_quantified(&self, kind: Quantifier, var: &str, list: &Expr, pred: &Expr, env: &Env) -> Result<Value> {
        let Some(items) = self.list_operand(list, env, "quantifier")? else {
            return Ok(Value::Null);
        };
        let (mut trues, mut nulls) = (0usize, 0usize);
        let total = items.len();
        let mut child = env.with_local(var, Value::Null);
        for item in items {
            child.set_last(0, item);
            match to_tri(self.eval(pred, &child)?, "quantifier")? {
                Some(true) => trues += 1,
                None => nulls += 1,
                Some(false) => {}
            }
        }
        let falses = total - trues - nulls;
        Ok(match kind {
            Quantifier::All if falses > 0 => Value::Bool(false),
            Quantifier::All if nulls > 0 => Value::Null,
            Quantifier::All => Value::Bool(true),
            Quantifier::Any if trues > 0 => Value::Bool(true),
            Quantifier::Any if nulls > 0 => Value::Null,
            Quantifier::Any => Value::Bool(false),
            Quantifier::None if trues > 0 => Value::Bool(false),
            Quantifier::None if nulls > 0 => Value::Null,
            Quantifier::None => Value::Bool(true),
            Quantifier::Single if trues > 1 => Value::Bool(false),
            Quantifier::Single if nulls > 0 => Value::Null,
            Quantifier::Single => Value::Bool(trues == 1),
        })
    }

    fn eval_binary(&self, op: BinaryOp, l: &Expr, r: &Expr, env: &Env) -> Result<Value> {
        self.binary(op, || self.eval(l, env), || self.eval(r, env))
    }

    /// `l op r`, with `AND`, `OR` and `XOR` in three-valued logic (`AND` and `OR`
    /// evaluate `r` only when `l` does not decide).
    pub(crate) fn binary(
        &self,
        op: BinaryOp,
        l: impl FnOnce() -> Result<Value>,
        r: impl FnOnce() -> Result<Value>,
    ) -> Result<Value> {
        match op {
            BinaryOp::And => {
                let a = to_tri(l()?, "AND")?;
                if a == Some(false) {
                    return Ok(Value::Bool(false));
                }
                let b = to_tri(r()?, "AND")?;
                Ok(match (a, b) {
                    (_, Some(false)) => Value::Bool(false),
                    (Some(true), Some(true)) => Value::Bool(true),
                    _ => Value::Null,
                })
            }
            BinaryOp::Or => {
                let a = to_tri(l()?, "OR")?;
                if a == Some(true) {
                    return Ok(Value::Bool(true));
                }
                let b = to_tri(r()?, "OR")?;
                Ok(match (a, b) {
                    (_, Some(true)) => Value::Bool(true),
                    (Some(false), Some(false)) => Value::Bool(false),
                    _ => Value::Null,
                })
            }
            BinaryOp::Xor => {
                let a = to_tri(l()?, "XOR")?;
                let b = to_tri(r()?, "XOR")?;
                Ok(match (a, b) {
                    (Some(x), Some(y)) => Value::Bool(x != y),
                    _ => Value::Null,
                })
            }
            _ => {
                let a = l()?;
                let b = r()?;
                self.binary_values(op, a, b)
            }
        }
    }

    /// `a op b` for an operator that is not `AND`, `OR` or `XOR`.
    fn binary_values(&self, op: BinaryOp, a: Value, b: Value) -> Result<Value> {
        match op {
            BinaryOp::Eq => Ok(from_tri(cypher_eq(&a, &b))),
            BinaryOp::Neq => Ok(from_tri(cypher_eq(&a, &b).map(|x| !x))),
            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
                if a.is_null() || b.is_null() {
                    return Ok(Value::Null);
                }
                // NaN is neither smaller nor larger than any number.
                let nan = |v: &Value| matches!(v, Value::Float(f) if f.is_nan());
                let number = |v: &Value| matches!(v, Value::Int(_) | Value::Float(_));
                if (nan(&a) || nan(&b)) && number(&a) && number(&b) {
                    return Ok(Value::Bool(false));
                }
                Ok(from_tri(cypher_cmp(&a, &b).map(|o| match op {
                    BinaryOp::Lt => o.is_lt(),
                    BinaryOp::Le => o.is_le(),
                    BinaryOp::Gt => o.is_gt(),
                    _ => o.is_ge(),
                })))
            }
            BinaryOp::Add => add(a, b),
            BinaryOp::Sub => arith("-", a, b),
            BinaryOp::Mul => arith("*", a, b),
            BinaryOp::Div => arith("/", a, b),
            BinaryOp::Mod => arith("%", a, b),
            BinaryOp::Pow => arith("^", a, b),
            BinaryOp::In => match b {
                Value::Null => Ok(Value::Null),
                Value::List(items) => {
                    if a.is_null() {
                        // Nothing is in an empty list, not even null.
                        return Ok(if items.is_empty() { Value::Bool(false) } else { Value::Null });
                    }
                    let mut unknown = false;
                    for item in items.iter() {
                        match cypher_eq(&a, item) {
                            Some(true) => return Ok(Value::Bool(true)),
                            None => unknown = true,
                            Some(false) => {}
                        }
                    }
                    Ok(if unknown {
                        Value::Null
                    } else {
                        Value::Bool(false)
                    })
                }
                o => Err(Error::Type(format!(
                    "IN expects a list on the right, got {}",
                    o.type_name()
                ))),
            },
            BinaryOp::StartsWith | BinaryOp::EndsWith | BinaryOp::Contains => match (&a, &b) {
                (Value::String(x), Value::String(y)) => Ok(Value::Bool(match op {
                    BinaryOp::StartsWith => x.starts_with(y.as_ref()),
                    BinaryOp::EndsWith => x.ends_with(y.as_ref()),
                    _ => x.contains(y.as_ref()),
                })),
                _ => Ok(Value::Null),
            },
            BinaryOp::RegexMatch => match (&a, &b) {
                (Value::String(s), Value::String(re)) => {
                    let cached = self.regexes.borrow().get(&**re).cloned();
                    let regex = match cached {
                        Some(r) => r,
                        None => {
                            let r = Rc::new(crate::regex::Regex::new(re)?);
                            self.regexes.borrow_mut().insert(re.to_string(), r.clone());
                            r
                        }
                    };
                    Ok(Value::Bool(regex.is_full_match(s)))
                }
                _ => Ok(Value::Null),
            },
            BinaryOp::And | BinaryOp::Or | BinaryOp::Xor => unreachable!("handled above"),
        }
    }

    /// A property as read from the store.
    fn stored(&self, v: Option<Value>) -> Result<Value> {
        let v = v.unwrap_or_default();
        self.check_long(std::slice::from_ref(&v))?;
        Ok(v)
    }

    /// Fails if the query must stop and `values` have a long series: to compare or hash one
    /// takes far longer than the values that `check_interrupt` counts on.
    pub fn check_long(&self, values: &[Value]) -> Result<()> {
        let long = |v: &Value| matches!(v, Value::Series(s) if s.len() >= CHECK_EVERY);
        match &self.interrupt {
            Some(interrupt) if values.iter().any(long) => interrupt.check_now(),
            _ => Ok(()),
        }
    }

    pub fn property_of(&self, v: &Value, key: &str) -> Result<Value> {
        self.check_not_deleted(v)?;
        Ok(match v {
            Value::Null => Value::Null,
            Value::Node(id) => self.stored(self.store().node_property(*id, key)?)?,
            Value::Rel(id) => self.stored(self.store().relationship_property(*id, key)?)?,
            Value::Map(m) => m.get(key).cloned().unwrap_or_default(),
            Value::Temporal(t) => t.field(key).ok_or_else(|| {
                Error::Semantic(format!("a {} has no field `{key}`", t.type_name()))
            })?,
            Value::Point(p) => p.field(key).ok_or_else(|| {
                Error::Semantic(format!("a {} point has no field `{key}`", p.crs().name()))
            })?,
            o => {
                return Err(Error::Type(format!(
                    "cannot access property `{key}` on {}",
                    o.type_name()
                )));
            }
        })
    }
}

//! The clause-by-clause executor that query plans replaced, kept for differential testing.
//!
//! * Random queries must give the same rows (or error), update statistics and graph through
//!   both.
//! * Updates call the same per-row code as the planner's update operators.
//! * Every clause materializes all its rows before the next starts.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use graphbuff_core::{Error, Result, Value};
use graphbuff_cypher::ast::{Clause, Expr, PatternPart, Projection, Query};

use crate::aggregate::{Accumulator, AggSpec, extract_aggregates};
use crate::context::{Env, Executor, Frame, Row, Scope};
use crate::exec::{RawResult, extend_scope, initial_bound};
use crate::seek::extract_hints;
use super::legacy_matcher::MatchState;
use crate::ops::order_cmp;

/// A projected row: (output values, source row, aggregate values).
type ProjectedRow = (Row, Row, Vec<Value>);

impl Executor<'_> {
    // ---- MATCH ------------------------------------------------------------------------

    pub(crate) fn exec_match(
        &mut self,
        optional: bool,
        patterns: &[PatternPart],
        where_: Option<&Expr>,
        frame: Frame,
        cap: Option<usize>,
    ) -> Result<Frame> {
        let full = |out: &Vec<Row>| cap.is_some_and(|c| out.len() >= c);
        let (scope, old_len) = extend_scope(frame.scope, patterns.iter());
        let node_vars: HashSet<&str> = patterns
            .iter()
            .flat_map(|p| std::iter::once(&p.start).chain(p.chain.iter().map(|(_, n)| n)))
            .filter_map(|n| n.var.as_deref())
            .collect();
        let hints = Rc::new(extract_hints(where_, &node_vars));
        let ordered;
        let patterns = if patterns.len() > 1 {
            let bound: HashSet<String> = scope.names()[..old_len].iter().cloned().collect();
            ordered = self.order_parts(patterns, &bound, &hints);
            &ordered[..]
        } else {
            patterns
        };
        let mut out = Vec::new();
        for mut row in frame.rows {
            if full(&out) {
                break;
            }
            row.resize(scope.len(), Value::Null);
            let mut st = MatchState::new(row.clone(), initial_bound(old_len, scope.len()))
                .with_hints(Rc::clone(&hints));
            let mut produced = false;
            self.match_parts(&scope, patterns, 0, &mut st, &mut |st| {
                if let Some(w) = where_
                    && !self.eval_predicate(w, &Env::new(&scope, &st.row))?
                {
                    return Ok(true);
                }
                out.push(st.row.clone());
                produced = true;
                Ok(!full(&out)) // false stops the matcher
            })?;
            if optional && !produced {
                out.push(row);
            }
        }
        Ok(Frame::new(scope, out))
    }

    pub(crate) fn exec_unwind(&mut self, expr: &Expr, var: &str, frame: Frame, cap: Option<usize>) -> Result<Frame> {
        let mut scope = frame.scope;
        if scope.get(var).is_some() {
            return Err(Error::Semantic(format!(
                "variable `{var}` already declared"
            )));
        }
        let old_len = scope.len();
        scope.add(var);
        let mut rows = Vec::new();
        let cap = cap.unwrap_or(usize::MAX);
        for row in frame.rows {
            if rows.len() >= cap {
                break;
            }
            let v = self.eval(expr, &Env::new(&scope, &row[..old_len]))?;
            let items = match v {
                Value::Null => continue,
                Value::List(items) => graphbuff_core::take_items(items),
                other => vec![other],
            };
            for item in items.into_iter().take(cap - rows.len()) {
                let mut r = row.clone();
                r.push(item);
                rows.push(r);
            }
        }
        Ok(Frame::new(scope, rows))
    }

    /// Runs a query the old way (schema commands are not supported).
    pub(crate) fn run_legacy(&mut self, q: &Query) -> Result<RawResult> {
        // Validation is shared: it moved into the planner unchanged.
        crate::plan::QueryPlan::build(q, self)?;
        let mut result: Option<RawResult> = None;
        for part in &q.parts {
            let caps = self.legacy_row_caps(&part.clauses);
            let mut frame = Frame::new(Scope::default(), vec![Vec::new()]);
            for (clause, cap) in part.clauses.iter().zip(caps) {
                frame = match clause {
                    Clause::Match { search: Some(_), .. } => {
                        return Err(Error::Unsupported("SEARCH".into()));
                    }
                    Clause::Match {
                        optional,
                        patterns,
                        search: None,
                        where_,
                    } => self.exec_match(*optional, patterns, where_.as_ref(), frame, cap)?,
                    Clause::Unwind { expr, var } => self.exec_unwind(expr, var, frame, cap)?,
                    Clause::With(p) | Clause::Return(p) => self.legacy_projection(p, frame, cap)?,
                    Clause::Create { patterns } => self.exec_create(patterns, frame)?,
                    Clause::Merge {
                        pattern,
                        on_create,
                        on_match,
                    } => self.exec_merge_legacy(pattern, on_create, on_match, frame)?,
                    Clause::Set(items) => {
                        for row in &frame.rows {
                            for item in items {
                                self.apply_set(item, &frame.scope, row)?;
                            }
                        }
                        frame
                    }
                    Clause::Remove(items) => {
                        for row in &frame.rows {
                            for item in items {
                                self.apply_remove(item, &frame.scope, row)?;
                            }
                        }
                        frame
                    }
                    Clause::Delete { detach, exprs } => {
                        self.exec_delete(*detach, exprs, &frame)?;
                        frame
                    }
                    other => panic!("legacy executor does not run {}", other.name()),
                };
            }
            // A part that does not end in RETURN yields nothing.
            let next = if matches!(part.clauses.last(), Some(Clause::Return(_))) {
                RawResult {
                    columns: frame.scope.names().to_vec(),
                    rows: frame.rows,
                }
            } else {
                RawResult {
                    columns: Vec::new(),
                    rows: Vec::new(),
                }
            };
            result = Some(match result {
                None => next,
                Some(mut r) => {
                    if next.columns != r.columns {
                        return Err(Error::Semantic(
                            "all sub queries in a UNION must have the same return column names"
                                .into(),
                        ));
                    }
                    r.rows.extend(next.rows);
                    r
                }
            });
        }
        let mut result = result.expect("one part");
        if q.parts.len() > 1 && !q.union_all {
            let mut seen = HashSet::new();
            result.rows.retain(|r| seen.insert(r.clone()));
        }
        Ok(result)
    }

    fn legacy_row_caps(&self, clauses: &[Clause]) -> Vec<Option<usize>> {
        let mut caps = vec![None; clauses.len()];
        let mut need: Option<usize> = None;
        for (i, clause) in clauses.iter().enumerate().rev() {
            caps[i] = need;
            need = match clause {
                Clause::Return(p) | Clause::With(p) => self.legacy_projection_input_need(p, need),
                Clause::Match { optional: true, .. } => need,
                _ => None,
            };
        }
        caps
    }

    /// How many input rows projection `p` needs when `need` of its output rows are used.
    fn legacy_projection_input_need(&self, p: &Projection, need: Option<usize>) -> Option<usize> {
        if p.distinct
            || !p.order_by.is_empty()
            || p.items.iter().any(|it| it.expr.contains_aggregate())
        {
            return None;
        }
        // An invalid SKIP or LIMIT is reported when the projection runs.
        let skip = self.eval_count(p.skip.as_ref(), "SKIP").ok()?.unwrap_or(0);
        let limit = self.eval_count(p.limit.as_ref(), "LIMIT").ok()?;
        // `WITH ... WHERE` filters after SKIP and LIMIT, so only LIMIT bounds its input.
        let out = match (limit, need, p.where_.is_some()) {
            (Some(l), Some(n), false) => Some(l.min(n)),
            (Some(l), _, _) => Some(l),
            (None, n, false) => n,
            (None, _, true) => None,
        };
        out.map(|o| skip.saturating_add(o))
    }


    fn legacy_projection(
        &mut self,
        proj: &Projection,
        frame: Frame,
        cap: Option<usize>,
    ) -> Result<Frame> {
        let mut items: Vec<(String, Expr)> = Vec::new();
        if proj.star {
            // `*` lists the variables in alphabetical order.
            let mut names = frame.scope.names().to_vec();
            names.sort();
            for name in &names {
                items.push((name.clone(), Expr::Var(name.clone())));
            }
        }
        for it in &proj.items {
            items.push((it.alias.clone(), it.expr.clone()));
        }
        let out_scope = Scope::from_names(items.iter().map(|(a, _)| a.clone()))?;

        let mut aggs: Vec<AggSpec> = Vec::new();
        let rewritten: Vec<Expr> = items
            .iter()
            .map(|(_, e)| extract_aggregates(e, &mut aggs))
            .collect::<Result<_>>()?;

        let mut projected: Vec<ProjectedRow> = Vec::new();
        if aggs.is_empty() {
            // Rows past what SKIP and LIMIT keep are never evaluated.
            let needed = self.legacy_projection_input_need(proj, cap).unwrap_or(usize::MAX);
            for row in frame.rows.into_iter().take(needed) {
                let env = Env::new(&frame.scope, &row);
                let vals = rewritten
                    .iter()
                    .map(|e| self.eval(e, &env))
                    .collect::<Result<Row>>()?;
                projected.push((vals, row, Vec::new()));
            }
        } else {
            let key_idx: Vec<usize> = (0..rewritten.len())
                .filter(|i| !rewritten[*i].contains_aggregate())
                .collect();
            let mut group_of: HashMap<Vec<Value>, usize> = HashMap::new();
            let mut groups: Vec<(Vec<Value>, Row, Vec<Accumulator>)> = Vec::new();
            for row in frame.rows {
                let env = Env::new(&frame.scope, &row);
                let key = key_idx
                    .iter()
                    .map(|i| self.eval(&rewritten[*i], &env))
                    .collect::<Result<Vec<_>>>()?;
                let gi = match group_of.get(&key) {
                    Some(gi) => *gi,
                    None => {
                        let accs = aggs
                            .iter()
                            .map(Accumulator::new)
                            .collect::<Result<Vec<_>>>()?;
                        groups.push((key.clone(), row.clone(), accs));
                        group_of.insert(key, groups.len() - 1);
                        groups.len() - 1
                    }
                };
                for (ai, spec) in aggs.iter().enumerate() {
                    let v = match &spec.arg {
                        None => Value::Null,
                        Some(e) => self.eval(e, &env)?,
                    };
                    groups[gi].2[ai].update(v)?;
                }
            }
            if groups.is_empty() && key_idx.is_empty() {
                let accs = aggs
                    .iter()
                    .map(Accumulator::new)
                    .collect::<Result<Vec<_>>>()?;
                groups.push((Vec::new(), vec![Value::Null; frame.scope.len()], accs));
            }
            for (key, first_row, accs) in groups {
                let agg_values = accs.into_iter().map(Accumulator::finish).collect::<Result<Vec<_>>>()?;
                let mut vals = Vec::with_capacity(rewritten.len());
                let mut keys = key.into_iter();
                for (i, e) in rewritten.iter().enumerate() {
                    if key_idx.contains(&i) {
                        vals.push(keys.next().unwrap_or_default());
                    } else {
                        let mut env = Env::new(&frame.scope, &first_row);
                        env.aggs = Some(&agg_values);
                        vals.push(self.eval(e, &env)?);
                    }
                }
                projected.push((vals, first_row, agg_values));
            }
        }

        if proj.distinct {
            let mut seen = HashSet::new();
            projected.retain(|(vals, _, _)| seen.insert(vals.clone()));
        }

        if !proj.order_by.is_empty() {
            let mut keyed: Vec<(Vec<Value>, ProjectedRow)> = Vec::with_capacity(projected.len());
            for entry in projected {
                let (vals, src, agg_values) = &entry;
                let mut sort_keys = Vec::with_capacity(proj.order_by.len());
                for s in &proj.order_by {
                    // `ORDER BY <same expression as a projection item>` reuses its value.
                    if let Some(i) = items.iter().position(|(_, e)| *e == s.expr) {
                        sort_keys.push(vals[i].clone());
                        continue;
                    }
                    if s.expr.contains_aggregate() {
                        return Err(Error::Semantic(
                            "ORDER BY can only use aggregates that also appear in the projection"
                                .into(),
                        ));
                    }
                    let mut env = Env::new(&frame.scope, src);
                    env.locals = out_scope
                        .names()
                        .iter()
                        .map(String::as_str)
                        .zip(vals.iter().cloned())
                        .collect();
                    env.aggs = Some(agg_values);
                    sort_keys.push(self.eval(&s.expr, &env)?);
                }
                keyed.push((sort_keys, entry));
            }
            keyed.sort_by(|(a, _), (b, _)| {
                for (i, s) in proj.order_by.iter().enumerate() {
                    let o = order_cmp(&a[i], &b[i]);
                    let o = if s.descending { o.reverse() } else { o };
                    if o.is_ne() {
                        return o;
                    }
                }
                std::cmp::Ordering::Equal
            });
            projected = keyed.into_iter().map(|(_, e)| e).collect();
        }

        let skip = self.eval_count(proj.skip.as_ref(), "SKIP")?.unwrap_or(0);
        let limit = self
            .eval_count(proj.limit.as_ref(), "LIMIT")?
            .unwrap_or(usize::MAX);
        let rows: Vec<Row> = projected
            .into_iter()
            .skip(skip)
            .take(limit)
            .map(|(v, _, _)| v)
            .collect();
        let mut frame = Frame::new(out_scope, rows);

        if let Some(w) = &proj.where_ {
            let mut kept = Vec::with_capacity(frame.rows.len());
            for row in frame.rows {
                if self.eval_predicate(w, &Env::new(&frame.scope, &row))? {
                    kept.push(row);
                }
            }
            frame.rows = kept;
        }
        Ok(frame)
    }
}

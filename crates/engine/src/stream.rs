//! Pull-based execution of read operators.
//!
//! * Each read-only stretch of a plan (between two updates) runs as a chain of [`Stream`]s.
//! * [`Stream::next`] returns at most `max` rows, and no stream asks its input for more
//!   rows than it can use, so `LIMIT` stops scans and expansions early.
//! * Aggregation and sorting pull their whole input in batches of [`BATCH`]; aggregation
//!   keeps only its groups.
//! * Streams borrow the store immutably for `'a`; updates run outside them (see
//!   `Executor::run_op`).

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::rc::Rc;

use std::cmp::Ordering;
use std::ops::Bound;
use graphbuff_core::clock::Instant;

use graphbuff_core::{
    Adjacency, Direction, Error, IndexEntity, NodeId, Path, RelId, Result, Scan, Value, ValueRange,
};
use graphbuff_cypher::ast::{Expr, NodePattern, RelPattern, VarLength};

use crate::context::{Env, Executor, Frame, Row, Scope};
use crate::exec::Grouping;
use crate::compiled::{Compiled, Layout};
use crate::exec::{SortSpec, compare_sort_keys, star_names};
use crate::seek::SeekKind;
use crate::text_index::TextMatch;
use crate::ops::cypher_eq;
use crate::plan::{CompositeSeek, MatchPlan, Operator, SeekSource, Start, Step, profile_key};

mod basic;
mod blocking;
mod expand;
mod joins;
mod matching;
mod ordered;
mod per_row;
mod starts;

use basic::*;
use blocking::*;
use expand::*;
use joins::*;
use matching::*;
use per_row::*;
use starts::*;

/// Rows per batch when a stream reads all of its input.
pub(crate) const BATCH: usize = 512;

pub(crate) type BoxStream<'a> = Box<dyn Stream<'a> + 'a>;

pub(crate) trait Stream<'a> {
    /// Variables of the rows this stream yields.
    fn scope(&self) -> &Scope;

    /// Between a projection and its `Select`: the source scope behind the projected
    /// values (see [`Frame::hidden`]).
    fn hidden(&self) -> Option<&Scope> {
        None
    }

    /// Up to `max` (at least 1) more rows, or `None` once the stream is exhausted.
    /// A returned batch is never empty.
    fn next(&mut self, ex: &'a Executor<'_>, max: usize) -> Result<Option<Vec<Row>>>;
}

/// Builds the stream for the read-only chain ending in `op`. `base` is the materialized
/// result of what is below the chain (the update it starts on, or the single empty row).
pub(crate) fn build<'a>(ex: &'a Executor<'_>, op: &'a Operator, base: Frame) -> Result<BoxStream<'a>> {
    let s = build_op(ex, op, base)?;
    Ok(match (&ex.profile, op) {
        // A non-optional match is measured per step; updates are measured where they run.
        (None, _)
        | (_, Operator::ProcedureCall { .. }) if op.is_update() => s,
        (None, _)
        | (_, Operator::Match { optional: false, .. })
        | (
            _,
            Operator::Create { .. }
            | Operator::Merge { .. }
            | Operator::Set { .. }
            | Operator::Remove { .. }
            | Operator::Delete { .. }
            | Operator::Call { updating: true, .. }
            | Operator::Foreach { .. },
        ) => s,
        _ => Profiled::wrap(s, profile_key(op)),
    })
}

fn build_op<'a>(ex: &'a Executor<'_>, op: &'a Operator, base: Frame) -> Result<BoxStream<'a>> {
    use Operator as O;
    Ok(match op {
        // A write procedure call is an update: the base, run before.
        O::ProcedureCall { .. } if op.is_update() => Box::new(Source {
            scope: base.scope,
            rows: base.rows.into(),
            hidden: None,
        }),
        O::Start
        | O::Create { .. }
        | O::Merge { .. }
        | O::Set { .. }
        | O::Remove { .. }
        | O::Delete { .. }
        | O::Call { updating: true, .. }
        | O::Foreach { .. } => {
            Box::new(Source {
                scope: base.scope,
                rows: base.rows.into(),
                hidden: None,
            })
        }
        O::Match {
            input,
            optional,
            plan,
        } => {
            let input = build(ex, input, base)?;
            build_match(ex, input, plan, *optional)
        }
        O::Kernel { op, fallback, .. } => match crate::accel::run(ex, op) {
            Ok(frame) => Box::new(Source {
                scope: frame.scope,
                rows: frame.rows.into(),
                hidden: frame.hidden,
            }),
            // The kernels cannot answer exactly: run the row operators.
            Err(Error::Unsupported(_)) => build(ex, fallback, base)?,
            Err(e) => return Err(e),
        },
        O::Unwind { input, expr, var } => {
            let input = build(ex, input, base)?;
            let mut scope = input.scope().clone();
            if scope.get(var).is_some() {
                return Err(Error::Semantic(format!("variable `{var}` already declared")));
            }
            let width = scope.len();
            scope.add(var);
            Box::new(Expanding::new(
                input,
                scope.clone(),
                UnwindStep {
                    expr,
                    in_scope: scope,
                    width,
                    row: Vec::new(),
                    items: Default::default(),
                    next: 0,
                },
            ))
        }
        O::Project { input, star, items } => {
            let input = build(ex, input, base)?;
            let hidden = input.scope().clone();
            let mut all = Vec::new();
            let mut names = Vec::new();
            if *star {
                for name in star_names(&hidden) {
                    all.push(Compiled::Slot(hidden.get(&name).expect("a variable of the scope")));
                    names.push(name);
                }
            }
            for (alias, e) in items {
                all.push(Compiled::new(e, Layout::Plain(&hidden)));
                names.push(alias.clone());
            }
            let scope = Scope::from_names(names)?;
            Box::new(ProjectStream {
                input,
                all,
                scope,
                hidden,
            })
        }
        O::Aggregate { input, star, items } => {
            let input = build(ex, input, base)?;
            let (grouping, scope) = ex.grouping(*star, items, input.scope())?;
            let hidden = Some(input.scope().clone());
            Box::new(Blocking::new(input, scope, hidden, Aggregation(Some(grouping))))
        }
        O::Sort { input, keys, items } => {
            let input = build(ex, input, base)?;
            let (scope, hidden) = (input.scope().clone(), input.hidden().cloned());
            let src = hidden.clone().unwrap_or_default();
            let sorting = Sorting {
                spec: SortSpec::new(keys, items, Layout::Projected { scope: &scope, src: &src }),
                scope: scope.clone(),
                src,
                keyed: Vec::new(),
            };
            Box::new(Blocking::new(input, scope, hidden, sorting))
        }
        O::Top {
            input,
            keys,
            items,
            skip,
            limit,
        } => {
            let input = build(ex, input, base)?;
            let (scope, hidden) = (input.scope().clone(), input.hidden().cloned());
            let src = hidden.clone().unwrap_or_default();
            Box::new(TopStream {
                spec: SortSpec::new(keys, items, Layout::Projected { scope: &scope, src: &src }),
                input: Some(input),
                skip: skip.as_ref(),
                limit,
                scope,
                hidden,
                out: VecDeque::new(),
            })
        }
        O::Distinct { input } => Box::new(DistinctStream {
            input: build(ex, input, base)?,
            seen: HashSet::new(),
        }),
        O::Skip { input, count } => Box::new(SkipStream {
            input: build(ex, input, base)?,
            count,
            left: None,
        }),
        O::Limit { input, count } => Box::new(LimitStream {
            input: build(ex, input, base)?,
            count,
            left: None,
        }),
        O::Select { input } => {
            let input = build(ex, input, base)?;
            let scope = input.scope().clone();
            let k = scope.len();
            Box::new(Map {
                input,
                scope,
                f: move |row: &mut Row| row.truncate(k),
            })
        }
        O::Filter { input, predicate } => Box::new(FilterStream::new(build(ex, input, base)?, predicate)),
        O::LoadCsv {
            input,
            headers,
            url,
            var,
            terminator,
        } => {
            let input = build(ex, input, base)?;
            let in_scope = input.scope().clone();
            if in_scope.get(var).is_some() {
                return Err(Error::Semantic(format!("variable `{var}` already declared")));
            }
            let mut scope = in_scope.clone();
            let width = scope.len();
            scope.add(var);
            Box::new(Expanding::new(
                input,
                scope,
                CsvStep {
                    url,
                    headers: *headers,
                    terminator: *terminator,
                    in_scope,
                    width,
                    row: Vec::new(),
                    reader: None,
                    header: Vec::new(),
                },
            ))
        }
        O::ProcedureCall {
            input,
            procedure,
            args,
            fields,
            optional,
        } => {
            let input = build(ex, input, base)?;
            let in_scope = input.scope().clone();
            let mut scope = in_scope.clone();
            let width = scope.len();
            for (_, v) in fields {
                if scope.get(v).is_some() {
                    return Err(Error::Semantic(format!("variable `{v}` already declared")));
                }
                scope.add(v);
            }
            Box::new(Expanding::new(
                input,
                scope,
                ProcedureStep {
                    procedure,
                    args,
                    fields,
                    optional: *optional,
                    in_scope,
                    width,
                    out: Vec::new().into_iter(),
                },
            ))
        }
        O::Call {
            input,
            plan,
            imports,
            columns,
            returns,
            updating: false,
            optional,
        } => {
            let input = build(ex, input, base)?;
            let mut scope = input.scope().clone();
            let slots: Vec<usize> = imports
                .iter()
                .map(|v| scope.get(v).ok_or_else(|| Error::Semantic(format!("variable `{v}` not defined"))))
                .collect::<Result<_>>()?;
            let width = scope.len();
            for c in columns {
                scope.add(c);
            }
            Box::new(Expanding::new(
                input,
                scope,
                CallStep {
                    plan,
                    slots,
                    arg_scope: Scope::from_names(imports.iter().cloned())?,
                    columns,
                    returns: *returns,
                    optional: *optional,
                    width,
                    out: Vec::new().into_iter(),
                },
            ))
        }
    })
}

// ---- per-row expansion ---------------------------------------------------------------------

/// A step that turns each input row into zero or more output rows, lazily.
trait Expander<'a> {
    fn begin(&mut self, ex: &'a Executor<'_>, row: Row) -> Result<()>;
    /// The next output row for the current input row, or `None` when it has no more.
    fn next_row(&mut self, ex: &'a Executor<'_>) -> Result<Option<Row>>;
}

/// Drives an [`Expander`] over the rows of its input.
struct Expanding<'a, E> {
    input: BoxStream<'a>,
    scope: Scope,
    step: E,
    pending: VecDeque<Row>,
    active: bool,
    input_done: bool,
}

impl<'a, E> Expanding<'a, E> {
    fn new(input: BoxStream<'a>, scope: Scope, step: E) -> Self {
        Expanding {
            input,
            scope,
            step,
            pending: VecDeque::new(),
            active: false,
            input_done: false,
        }
    }
}

impl<'a, E: Expander<'a>> Stream<'a> for Expanding<'a, E> {
    fn scope(&self) -> &Scope {
        &self.scope
    }

    fn next(&mut self, ex: &'a Executor<'_>, max: usize) -> Result<Option<Vec<Row>>> {
        let mut out = Vec::new();
        while out.len() < max {
            ex.check_interrupt()?;
            if self.active {
                match self.step.next_row(ex)? {
                    Some(r) => {
                        out.push(r);
                        continue;
                    }
                    None => self.active = false,
                }
            }
            let row = match self.pending.pop_front() {
                Some(r) => r,
                None if self.input_done => break,
                None => {
                    match self.input.next(ex, max - out.len())? {
                        Some(batch) => self.pending.extend(batch),
                        None => self.input_done = true,
                    }
                    continue;
                }
            };
            self.step.begin(ex, row)?;
            self.active = true;
        }
        Ok((!out.is_empty()).then_some(out))
    }
}

/// Under `PROFILE`: counts the rows a stream yields and the time spent in it (with its
/// inputs), into [`Executor::profile`].
struct Profiled<'a> {
    input: BoxStream<'a>,
    key: usize,
}

impl<'a> Profiled<'a> {
    fn wrap(input: BoxStream<'a>, key: usize) -> BoxStream<'a> {
        Box::new(Profiled { input, key })
    }
}

impl<'a> Stream<'a> for Profiled<'a> {
    fn scope(&self) -> &Scope {
        self.input.scope()
    }

    fn hidden(&self) -> Option<&Scope> {
        self.input.hidden()
    }

    fn next(&mut self, ex: &'a Executor<'_>, max: usize) -> Result<Option<Vec<Row>>> {
        let t = Instant::now();
        let out = self.input.next(ex, max);
        let rows = match &out {
            Ok(Some(batch)) => batch.len(),
            _ => 0,
        };
        ex.record(self.key, rows, t.elapsed());
        out
    }
}

/// The node in `v`, if any. A bound variable holding something else is a type error.
fn bound_node(v: &Value, var: &str) -> Result<Option<NodeId>> {
    match v {
        Value::Node(id) => Ok(Some(*id)),
        Value::Null => Ok(None),
        other => Err(Error::Type(format!(
            "variable `{var}` is already bound to a {}, expected a node",
            other.type_name()
        ))),
    }
}

/// Whether the property map `expected` (evaluated in the row) matches `get`.
///
/// This runs for every candidate entity. A pattern's `{key: value}` map is not built:
/// literal values are compared where they stand, and only the others are evaluated
/// (all of them, before any comparison, so an error is not hidden by a mismatch).
fn props_ok(
    ex: &Executor<'_>,
    expected: &Option<Expr>,
    scope: &Scope,
    row: &[Value],
    get: impl Fn(&str) -> Result<Option<Value>>,
) -> Result<bool> {
    let Some(expr) = expected else {
        return Ok(true);
    };
    let Expr::Map(items) = expr else {
        let map = ex.eval_map(expr, &Env::new(scope, row))?;
        for (k, v) in &map {
            if cypher_eq(&get(k)?.unwrap_or_default(), v) != Some(true) {
                return Ok(false);
            }
        }
        return Ok(true);
    };
    let env = Env::new(scope, row);
    let computed = items
        .iter()
        .filter(|(_, v)| !matches!(v, Expr::Literal(_)))
        .map(|(_, v)| ex.eval(v, &env))
        .collect::<Result<Vec<_>>>()?;
    let mut computed = computed.iter();
    for (i, (k, v)) in items.iter().enumerate() {
        let expected = match v {
            Expr::Literal(v) => v,
            _ => computed.next().expect("evaluated above"),
        };
        // A key given twice takes its last value, as in a map.
        if items[i + 1..].iter().any(|(later, _)| later == k) {
            continue;
        }
        if cypher_eq(&get(k)?.unwrap_or_default(), expected) != Some(true) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether node `id` can be bound to pattern `np`: labels, properties, and, if the
/// variable is already bound (`bound` slot), the same node.
fn node_ok(
    ex: &Executor<'_>,
    id: NodeId,
    np: &NodePattern,
    var: &str,
    bound: Option<usize>,
    scope: &Scope,
    row: &[Value],
) -> Result<bool> {
    node_ok_having(ex, id, np, var, bound, scope, row, None)
}

/// [`node_ok`] for a node known to have label `known` (it was found by it), which is
/// then not checked again.
#[allow(clippy::too_many_arguments)]
fn node_ok_having(
    ex: &Executor<'_>,
    id: NodeId,
    np: &NodePattern,
    var: &str,
    bound: Option<usize>,
    scope: &Scope,
    row: &[Value],
    known: Option<&str>,
) -> Result<bool> {
    if let Some(i) = bound
        && bound_node(&row[i], var)? != Some(id)
    {
        return Ok(false);
    }
    let store = ex.store();
    for l in &np.labels {
        if known != Some(l.as_str()) && !store.node_has_label(id, l)? {
            return Ok(false);
        }
    }
    if let Some(e) = &np.label_expr
        && !e.matches(&store.node_labels(id)?)
    {
        return Ok(false);
    }
    props_ok(ex, &np.props, scope, row, |k| store.node_property(id, k))
}

fn rel_ok(ex: &Executor<'_>, id: RelId, rp: &RelPattern, scope: &Scope, row: &[Value]) -> Result<bool> {
    let store = ex.store();
    if let Some(e) = &rp.type_expr {
        let t: Vec<String> = store.relationship_type(id)?.into_iter().collect();
        if !e.matches(&t) {
            return Ok(false);
        }
    }
    props_ok(ex, &rp.props, scope, row, |k| store.relationship_property(id, k))
}

/// Whether relationship `rel` is already used by one of the `used` columns.
fn is_used(row: &[Value], used: &[usize], rel: RelId) -> bool {
    used.iter().any(|&i| match &row[i] {
        Value::Rel(r) => *r == rel,
        Value::List(items) => items.contains(&Value::Rel(rel)),
        _ => false,
    })
}

/// The path through the pattern's columns: node slots, and relationship slots holding a
/// relationship or (variable length) a list of them in pattern order.
fn build_path(ex: &Executor<'_>, row: &[Value], nodes: &[usize], rels: &[(usize, bool)]) -> Result<Path> {
    let node_at = |i: usize| match row[nodes[i]] {
        Value::Node(id) => Ok(id),
        _ => Err(Error::Runtime("path node is not bound".into())),
    };
    let mut path = Path {
        nodes: vec![node_at(0)?],
        rels: Vec::new(),
    };
    for (i, &(slot, var_length)) in rels.iter().enumerate() {
        if var_length {
            let Value::List(items) = &row[slot] else {
                return Err(Error::Runtime("path segment is not bound".into()));
            };
            let mut cur = *path.nodes.last().expect("starts with a node");
            for item in items.iter() {
                let Value::Rel(r) = item else {
                    return Err(Error::Runtime("path segment holds a non-relationship".into()));
                };
                let (s, e) = ex
                    .store()
                    .relationship_endpoints(*r)?
                    .ok_or_else(|| Error::Runtime(format!("relationship {r} does not exist")))?;
                cur = if s == cur { e } else { s };
                path.rels.push(*r);
                path.nodes.push(cur);
            }
        } else {
            let Value::Rel(r) = row[slot] else {
                return Err(Error::Runtime("path relationship is not bound".into()));
            };
            path.rels.push(r);
            path.nodes.push(node_at(i + 1)?);
        }
    }
    Ok(path)
}

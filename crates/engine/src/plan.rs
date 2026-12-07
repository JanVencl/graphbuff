//! Query plans: trees of operators built from the AST and run by the executor.
//!
//! * Each query part (each side of a `UNION`) becomes one operator tree.
//! * Leaves are [`Operator::Start`], which yields one empty row; every other operator has
//!   exactly one input.
//! * Read operators run as pull-based streams ([`crate::stream`]); each asks its input for
//!   no more rows than it can use, so `LIMIT` stops scans and expansions early.
//! * Updates are eager: everything below an update runs to completion first, so it applies
//!   to every row.
//!
//! ## `RETURN` and `WITH`
//!
//! They are split into steps:
//!
//! ```text
//! Filter (WITH … WHERE)
//!   Select                 drops the source columns
//!     Limit / Skip
//!       Sort | Top         may read source columns and projected aliases
//!         Distinct
//!           Project | Aggregate    outputs = projected columns, then the source row
//! ```
//!
//! A projection keeps its input row behind its output columns (the frame's `hidden` scope)
//! until `Select`, so `ORDER BY` can use variables that are not returned.
//!
//! ## `MATCH`
//!
//! Planned into steps ([`MatchPlan`]):
//!
//! 1. One start step per pattern part, at its cheaper end: an already bound node, an index
//!    seek, the smallest label scan, or all nodes; or a relationship from a relationship
//!    index seek.
//! 2. One expansion per relationship.
//! 3. A path projection for `p = (…)`.
//! 4. The `WHERE` filter.
//!
//! * Anonymous nodes and relationships get hidden columns, dropped after the match.
//! * Relationship uniqueness is checked against relationships bound earlier in the same
//!   `MATCH`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use graphbuff_core::{Direction, Error, IndexEntity, IndexKind, Result};
use graphbuff_core::Value;
use graphbuff_cypher::ast::{
    CallScope, MapProjectionItem, Clause, Expr, ProcedureYield, NodePattern, PatternPart, Projection, ProjectionItem, Query, RelDirection,
    RelPattern, RemoveItem, SetItem, SingleQuery, SortItem, SubqueryKind,
};

use crate::context::{Executor, Profile};
use crate::result::{PlanDescription, PlanLine};
use crate::seek::{SeekKind, extract_hints};
use crate::procedures::Procedure;
use crate::typecheck::{self, Ty, TyEnv};
use crate::vector_search::VectorSearch;

mod check;
mod estimate;
mod explain;
mod matching;
mod part;
mod rewrite;

use check::*;
use estimate::*;
use explain::*;
use matching::*;
use part::*;
use rewrite::*;

pub(crate) use explain::{expr_text, pattern_text};
pub(crate) use matching::expr_vars;
#[cfg(test)]
pub(crate) use rewrite::DISABLED as REWRITES_DISABLED;

/// The plan of a whole query.
#[derive(Debug, Clone)]
pub(crate) struct QueryPlan {
    pub parts: Vec<PartPlan>,
    /// `UNION ALL` (keep duplicates) rather than `UNION`.
    pub union_all: bool,
}

/// The plan of one query part.
#[derive(Debug, Clone)]
pub(crate) enum PartPlan {
    /// An index command, which is always alone in its query.
    Schema(Clause),
    /// An operator tree; `returns` if the part ends with `RETURN` (else it yields no rows).
    Pipeline { root: Operator, returns: bool },
}

/// A projection item: output column name and expression.
pub(crate) type Item = (String, Expr);

#[derive(Debug, Clone)]
pub(crate) enum Operator {
    /// One empty row.
    Start,
    /// `MATCH` / `OPTIONAL MATCH`: every binding found by `plan`'s steps, per input row.
    /// An optional match yields the input row (new variables null) if there is none.
    Match {
        input: Box<Operator>,
        optional: bool,
        plan: MatchPlan,
    },
    Create {
        input: Box<Operator>,
        patterns: Vec<PatternPart>,
    },
    Merge {
        input: Box<Operator>,
        pattern: PatternPart,
        on_create: Vec<SetItem>,
        on_match: Vec<SetItem>,
    },
    Set {
        input: Box<Operator>,
        items: Vec<SetItem>,
    },
    Remove {
        input: Box<Operator>,
        items: Vec<RemoveItem>,
    },
    Delete {
        input: Box<Operator>,
        detach: bool,
        exprs: Vec<Expr>,
    },
    Unwind {
        input: Box<Operator>,
        expr: Expr,
        var: String,
    },
    /// Evaluates `items` (after every variable in scope, with `star`) per row.
    Project {
        input: Box<Operator>,
        star: bool,
        items: Vec<Item>,
    },
    /// Groups by the items without aggregates and computes the aggregates per group.
    Aggregate {
        input: Box<Operator>,
        star: bool,
        items: Vec<Item>,
    },
    /// Keeps the first row of every distinct set of projected values.
    Distinct { input: Box<Operator> },
    /// Sorts by `keys`; a key equal to one of the projection's `items` reuses its value.
    Sort {
        input: Box<Operator>,
        keys: Vec<SortItem>,
        items: Vec<Item>,
    },
    /// `ORDER BY … LIMIT`: the first `skip + limit` rows of what `Sort` would yield, in
    /// the same order (ties keep their input order), without holding all of the input.
    Top {
        input: Box<Operator>,
        keys: Vec<SortItem>,
        items: Vec<Item>,
        skip: Option<Expr>,
        limit: Expr,
    },
    Skip {
        input: Box<Operator>,
        count: Expr,
    },
    Limit {
        input: Box<Operator>,
        count: Expr,
    },
    /// Drops the source columns a projection kept for `Sort`.
    Select { input: Box<Operator> },
    Filter {
        input: Box<Operator>,
        predicate: Expr,
    },
    /// `CALL { … }`: runs `plan` once per input row, starting from a row that holds the
    /// `imports` (values from the input row). With `returns`, each subquery row is the
    /// input row followed by `columns`; otherwise each input row is kept once. An
    /// `updating` subquery runs eagerly, like an update.
    Call {
        input: Box<Operator>,
        plan: Box<QueryPlan>,
        imports: Vec<String>,
        columns: Vec<String>,
        returns: bool,
        updating: bool,
        /// `OPTIONAL CALL`: an input row the subquery returns nothing for is kept, with
        /// `columns` null.
        optional: bool,
    },
    /// `FOREACH (var IN list | …)`: per input row and element of `list`, runs `body`
    /// from a row holding `imports` (the variables in scope, then `var`). Passes the
    /// input rows through; runs eagerly, like an update.
    Foreach {
        input: Box<Operator>,
        var: String,
        list: Expr,
        body: Box<QueryPlan>,
        imports: Vec<String>,
    },
    /// `CALL proc(args) YIELD …`: per input row, a row per row the procedure returns,
    /// with the yielded `fields` (output index, variable) added. A `VOID` procedure
    /// (no fields) keeps each input row once.
    ProcedureCall {
        input: Box<Operator>,
        procedure: Arc<Procedure>,
        /// One per parameter (defaults filled in).
        args: Vec<Expr>,
        fields: Vec<(usize, String)>,
        /// `OPTIONAL CALL`: an input row the procedure returns nothing for is kept, with
        /// `fields` null.
        optional: bool,
    },
    /// Computes `op` with batched kernels over the CSR export ([`crate::accel`]), in
    /// place of `fallback` (the row operators), which runs instead if the kernels cannot
    /// answer exactly. `input` is always `Start`. `note`: backend and costs, for plans.
    Kernel {
        input: Box<Operator>,
        op: crate::accel::KernelOp,
        fallback: Box<Operator>,
        note: String,
    },
    /// `LOAD CSV`: per input row, a row per record of the file `url` names, with the
    /// record in `var`.
    LoadCsv {
        input: Box<Operator>,
        headers: bool,
        url: Expr,
        var: String,
        terminator: u8,
    },
}

impl QueryPlan {
    /// Plans every part of `q`, checking clause order and placement rules. The store
    /// (label counts, indexes) and the parameters guide where pattern matching starts.
    pub fn build(q: &Query, ex: &Executor) -> Result<QueryPlan> {
        Ok(QueryPlan {
            parts: q
                .parts
                .iter()
                .map(|p| plan_part(p, ex, &[]).map(|(plan, _)| plan))
                .collect::<Result<_>>()?,
            union_all: q.union_all,
        })
    }

    /// Plans a subquery whose start row holds `imported` (outer variables). Returns the
    /// plan and the columns it returns (none for a unit subquery).
    pub fn build_subquery(q: &Query, ex: &Executor, imported: &[String]) -> Result<(QueryPlan, Vec<String>)> {
        let nested = q.parts.iter().flat_map(|p| &p.clauses).any(|c| {
            matches!(c, Clause::CallSubquery { in_transactions: Some(_), .. })
        });
        if nested {
            return Err(Error::Semantic("CALL { … } IN TRANSACTIONS cannot be nested in a subquery".into()));
        }
        let mut parts = Vec::new();
        let mut columns: Option<Vec<String>> = None;
        for p in &q.parts {
            let (plan, cols) = plan_part(p, ex, imported)?;
            if matches!(plan, PartPlan::Schema(_)) {
                return Err(Error::Semantic("index and constraint commands cannot be used in a subquery".into()));
            }
            match &columns {
                None => columns = Some(cols),
                Some(c) => {
                    let (mut a, mut b) = (c.clone(), cols);
                    a.sort();
                    b.sort();
                    if a != b {
                        return Err(Error::Semantic(
                            "all sub queries in a UNION must have the same return column names".into(),
                        ));
                    }
                }
            }
            parts.push(plan);
        }
        Ok((
            QueryPlan {
                parts,
                union_all: q.union_all,
            },
            columns.unwrap_or_default(),
        ))
    }

    /// Plans the query of an `EXISTS` / `COUNT` / `COLLECT` expression (see
    /// [`QueryPlan::build_subquery`]). Parts without a `RETURN` return a constant.
    pub fn build_expression_subquery(
        kind: SubqueryKind,
        q: &Query,
        ex: &Executor,
        imported: &[String],
    ) -> Result<QueryPlan> {
        let name = match kind {
            SubqueryKind::Exists => "EXISTS",
            SubqueryKind::Count => "COUNT",
            SubqueryKind::Collect => "COLLECT",
        };
        if q.is_updating() {
            return Err(Error::Semantic(format!("a {name} subquery cannot change the graph")));
        }
        let mut q = q.clone();
        for part in &mut q.parts {
            if matches!(part.clauses.last(), Some(Clause::Return(_))) {
                continue;
            }
            if kind == SubqueryKind::Collect {
                return Err(Error::Semantic("a COLLECT subquery must end with RETURN".into()));
            }
            part.clauses.push(Clause::Return(Projection {
                distinct: false,
                star: false,
                items: vec![ProjectionItem {
                    expr: Expr::Literal(Value::Int(1)),
                    alias: "\u{0}row".into(),
                }],
                order_by: Vec::new(),
                skip: None,
                limit: None,
                where_: None,
            }));
        }
        let (plan, columns) = Self::build_subquery(&q, ex, imported)?;
        if kind == SubqueryKind::Collect && columns.len() != 1 {
            return Err(Error::Semantic("a COLLECT subquery must return exactly one column".into()));
        }
        Ok(plan)
    }

    /// Whether running the plan can change the graph.
    pub fn is_updating(&self) -> bool {
        fn updating(op: &Operator) -> bool {
            op.is_update() || op.input().is_some_and(updating)
        }
        self.parts.iter().any(|p| match p {
            PartPlan::Schema(_) => true,
            PartPlan::Pipeline { root, .. } => updating(root),
        })
    }

    /// The plan as an indented operator tree, one operator per line, root first.
    pub fn explain(&self) -> String {
        self.describe(None).to_string()
    }

    /// The plan as lines, with what `profile` measured (if the query ran under
    /// `PROFILE`). Times are each operator's own: its inputs' times are subtracted.
    pub fn describe(&self, profile: Option<&Profile>) -> PlanDescription {
        let mut lines = Lines::default();
        let indent = if self.parts.len() > 1 {
            lines.push(0, if self.union_all { "UnionAll" } else { "Union" }.into(), None, None);
            1
        } else {
            0
        };
        for part in &self.parts {
            match part {
                PartPlan::Schema(c) => lines.push(indent, format!("Schema {}", c.name()), None, None),
                PartPlan::Pipeline { root, .. } => root.describe_into(&mut lines, indent),
            }
        }
        let mut out: Vec<PlanLine> = lines
            .0
            .into_iter()
            .map(|(depth, operator, estimated_rows, key)| {
                // A measured line that never ran (say, under `LIMIT 0`) used nothing.
                let measured = key
                    .and_then(|k| profile.map(|p| p.get(&k).copied().unwrap_or_default()));
                PlanLine {
                    depth,
                    operator: operator + &measured.map_or_else(String::new, |m| crate::vector::methods_text(m.searches)),
                    estimated_rows,
                    rows: measured.map(|m| m.rows),
                    time: measured.map(|m| m.time),
                }
            })
            .collect();
        // Inclusive times → own times: subtract the inputs (the lines one level deeper,
        // up to the next line at this level or above).
        for i in 0..out.len() {
            let Some(total) = out[i].time else { continue };
            let d = out[i].depth;
            let inputs: std::time::Duration = out[i + 1..]
                .iter()
                .take_while(|l| l.depth > d)
                .filter(|l| l.depth == d + 1)
                .filter_map(|l| l.time)
                .sum();
            out[i].time = Some(total.saturating_sub(inputs));
        }
        PlanDescription {
            lines: out,
            profiled: profile.is_some(),
        }
    }
}

/// Plan lines being collected: depth, text, estimated rows, profile key.
#[derive(Default)]
struct Lines(Vec<(usize, String, Option<f64>, Option<usize>)>);

impl Lines {
    fn push(&mut self, depth: usize, text: String, estimate: Option<f64>, key: Option<usize>) {
        self.0.push((depth, text, estimate, key));
    }
}

/// The key under which `PROFILE` records a plan node: its address.
pub(crate) fn profile_key<T>(node: &T) -> usize {
    node as *const T as usize
}


// ---- MATCH ----------------------------------------------------------------------------

/// The steps that find the bindings of one `MATCH`, in execution order.
#[derive(Debug, Clone)]
pub(crate) struct MatchPlan {
    pub steps: Vec<Step>,
    /// Estimated rows after each step, per input row (see [`Estimator`]).
    pub estimates: Vec<f64>,
    /// Variables the match adds to the scope, in Cypher's order (as they appear).
    pub named: Vec<String>,
    /// Columns for anonymous nodes and relationships, after `named`; dropped at the end.
    pub hidden: Vec<String>,
}

/// How a pattern part finds candidates for its first node.
#[derive(Debug, Clone)]
pub(crate) enum Start {
    /// The variable is already bound (by an earlier clause or part).
    Bound,
    /// Index seeks; the smallest result is used. Comparisons on the same property are
    /// combined into one range seek. If no seek value can be evaluated, the fallback
    /// label is scanned instead.
    Seek {
        sources: Vec<SeekSource>,
        composite: Vec<CompositeSeek>,
        fallback: Option<String>,
    },
    LabelScan(String),
    AllNodes,
    /// The nodes with `label` in the order of `key` (as `ORDER BY`: nulls last ascending,
    /// first descending; ties in id order), read from an index on it ([`rewrite`]).
    IndexOrdered {
        label: String,
        key: String,
        descending: bool,
    },
}

/// One index-usable constraint: `(:label {key: expr})` or a `WHERE` conjunct. For a
/// relationship seek, `label` is the relationship type.
#[derive(Debug, Clone)]
pub(crate) struct SeekSource {
    pub label: String,
    pub key: String,
    pub kind: SeekKind,
    pub expr: Expr,
}

/// An equality seek on a composite index: one value per indexed property, in order.
#[derive(Debug, Clone)]
pub(crate) struct CompositeSeek {
    pub label: String,
    pub keys: Vec<String>,
    pub exprs: Vec<Expr>,
}

/// Where a pattern part's traversal starts.
#[derive(Debug, Clone, Copy, PartialEq)]
enum PartStart {
    /// At its first node, traversing left to right.
    First,
    /// At its last node, traversing right to left.
    Last,
    /// At relationship `i` (between nodes `i` and `i + 1`), found by an index seek;
    /// then right from node `i + 1` and left from node `i`.
    Rel(usize),
}

#[derive(Debug, Clone)]
pub(crate) enum Step {
    /// Binds `var` to each candidate that matches `node`'s labels and properties.
    NodeStart {
        var: String,
        node: NodePattern,
        start: Start,
    },
    /// Binds `rel` to each relationship a relationship index seek finds (the smallest
    /// result of `sources` and `composite`) that matches `pattern`, and `left` / `right`
    /// to its ends as the pattern reads left to right (`dir`: as written; an undirected
    /// relationship binds both ways round). None of the three is bound before.
    /// `used`: relationship columns bound earlier in this `MATCH` (uniqueness).
    RelSeek {
        rel: String,
        left: String,
        right: String,
        pattern: RelPattern,
        left_node: NodePattern,
        right_node: NodePattern,
        dir: Direction,
        sources: Vec<SeekSource>,
        composite: Vec<CompositeSeek>,
        used: Vec<String>,
    },
    /// From the node in `from`, follows relationships matching `pattern` in `dir` to a node
    /// matching `node`. `rel_bound` / `to_bound`: the variable already holds a value that
    /// must match. `used`: relationship columns bound earlier in this `MATCH` (uniqueness).
    /// With a variable length, `reversed` means the part is traversed right to left (the
    /// relationship list is still bound in pattern order).
    Expand {
        from: String,
        rel: String,
        to: String,
        pattern: RelPattern,
        node: NodePattern,
        dir: Direction,
        rel_bound: bool,
        to_bound: bool,
        used: Vec<String>,
        reversed: bool,
        /// Variable length only: each end node is needed once (the rows are only used
        /// as distinct bindings and the relationships are not used), so the expansion
        /// finds the reachable nodes instead of every path ([`rewrite`]).
        distinct: bool,
    },
    /// Binds `var` to the path through `nodes` and `rels` (pattern order; `true` marks a
    /// variable-length relationship, whose column holds a list).
    BuildPath {
        var: String,
        nodes: Vec<String>,
        rels: Vec<(String, bool)>,
    },
    /// A part of the `MATCH` that uses no variable bound before it: `right` finds its
    /// bindings once (built on first use, then reused for every row), and each row is
    /// combined with those whose `keys` are equal (Cypher `=`; with no keys, with all of
    /// them). `left_rels` / `right_rels`: relationship columns on either side, which must
    /// not share a relationship.
    Join {
        right: Vec<Step>,
        /// Estimated rows after each step of `right`.
        right_estimates: Vec<f64>,
        keys: Vec<(Expr, Expr)>,
        left_rels: Vec<String>,
        right_rels: Vec<String>,
    },
    /// `shortestPath` / `allShortestPaths` between the nodes in `from` and `to` (both
    /// bound by earlier steps): binds `rel` (a list with a variable length, else one
    /// relationship) and `path`. `predicates`: the `WHERE` conjuncts that use `rel` or
    /// `path`; the paths found are the shortest that pass them. `used`: relationship
    /// columns bound earlier in this `MATCH`, which the paths may not use.
    ShortestPath {
        from: String,
        to: String,
        rel: String,
        path: Option<String>,
        pattern: RelPattern,
        dir: Direction,
        all: bool,
        used: Vec<String>,
        predicates: Vec<Expr>,
    },
    /// `SEARCH`: binds its variables to each entity a search of a vector index finds.
    VectorSearch(Box<VectorSearch>),
    /// The `WHERE` of the `MATCH`.
    Filter(Expr),
}

impl Operator {
    pub fn is_update(&self) -> bool {
        matches!(
            self,
            Operator::Create { .. }
                | Operator::Merge { .. }
                | Operator::Set { .. }
                | Operator::Remove { .. }
                | Operator::Delete { .. }
                | Operator::Call { updating: true, .. }
                | Operator::Foreach { .. }
        ) || matches!(self, Operator::ProcedureCall { procedure, .. }
                if procedure.signature.mode == crate::procedures::ProcedureMode::Write)
    }

    /// For a read operator: the update its read-only chain starts on (the nearest update
    /// below it), or `None` if the chain goes down to `Start`.
    pub fn chain_base(&self) -> Option<&Operator> {
        let mut op = self.input();
        while let Some(o) = op {
            if o.is_update() {
                return Some(o);
            }
            op = o.input();
        }
        None
    }

    pub(crate) fn input_mut(&mut self) -> Option<&mut Box<Operator>> {
        use Operator as O;
        match self {
            O::Start => None,
            O::Match { input, .. }
            | O::Create { input, .. }
            | O::Merge { input, .. }
            | O::Set { input, .. }
            | O::Remove { input, .. }
            | O::Delete { input, .. }
            | O::Unwind { input, .. }
            | O::Project { input, .. }
            | O::Aggregate { input, .. }
            | O::Distinct { input }
            | O::Sort { input, .. }
            | O::Top { input, .. }
            | O::Skip { input, .. }
            | O::Limit { input, .. }
            | O::Select { input }
            | O::Filter { input, .. }
            | O::Call { input, .. }
            | O::Foreach { input, .. }
            | O::ProcedureCall { input, .. }
            | O::Kernel { input, .. }
            | O::LoadCsv { input, .. } => Some(input),
        }
    }

    pub(crate) fn input(&self) -> Option<&Operator> {
        use Operator as O;
        match self {
            O::Start => None,
            O::Match { input, .. }
            | O::Create { input, .. }
            | O::Merge { input, .. }
            | O::Set { input, .. }
            | O::Remove { input, .. }
            | O::Delete { input, .. }
            | O::Unwind { input, .. }
            | O::Project { input, .. }
            | O::Aggregate { input, .. }
            | O::Distinct { input }
            | O::Sort { input, .. }
            | O::Top { input, .. }
            | O::Skip { input, .. }
            | O::Limit { input, .. }
            | O::Select { input }
            | O::Filter { input, .. }
            | O::Call { input, .. }
            | O::Foreach { input, .. }
            | O::ProcedureCall { input, .. }
            | O::Kernel { input, .. }
            | O::LoadCsv { input, .. } => Some(input),
        }
    }
}

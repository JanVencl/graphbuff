//! Statements kept parsed and planned for reuse.
//!
//! A statement run again by its text skips parsing, and planning while its plan still
//! fits. Each [`Database`](crate::Database) keeps the statements run on it by their
//! text; a [`DatabaseManager`](crate::DatabaseManager) keeps those its sessions and
//! [`DatabaseManager::prepare`](crate::DatabaseManager::prepare) parse, with a plan for
//! each database they run on. A plan depends on more than the text, so it is kept with
//! what it was made from and checked against that before each reuse:
//!
//! * the database it was made for;
//! * the index definitions (a fingerprint of them): seeks need their index;
//! * the procedures `CALL` resolves against (the same registry);
//! * whether, and how, read queries may run as kernels (part of the key);
//! * the statistics the planner read (node, label, type and index counts): the plan is
//!   made again once one of them has more than doubled or halved since.
//!
//! Plans whose making read anything else are not kept: those that read parameter values
//! (a property map given as a parameter, procedure arguments defaulted when a parameter
//! is missing) and those that weighed running as kernels (which depends on what the
//! kernel cache holds; such queries run long enough that planning does not matter).

use std::collections::HashMap;
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use graphbuff_core::{GraphStore, IndexEntity, IndexStats};

use crate::accel::KernelMode;
use crate::context::Executor;
use crate::cypher::ast::{Query, Statement};
use crate::plan::QueryPlan;
use crate::procedures::Procedures;
use crate::Result;

/// Statements kept per cache.
const CAPACITY: usize = 512;
/// Plans kept per statement: one per database and kernel mode it ran with, the oldest
/// dropped first (a manager's databases share its statements).
const PLANS: usize = 8;
/// Longer statements are parsed and planned each time (they are rarely run again, and
/// a few could hold a lot of memory).
const MAX_TEXT: usize = 16 * 1024;

/// A statistic the planner read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Stat {
    Nodes,
    Relationships,
    Label(String),
    Type(String),
    /// Entries and distinct values of the index on these properties, if there is one.
    Index(IndexEntity, String, Vec<String>),
}

/// A statistic's value: a count, or an index's entries and distinct values.
type Reading = Option<(usize, usize)>;

impl Stat {
    fn read(&self, store: &dyn GraphStore) -> Reading {
        match self {
            Stat::Nodes => Some((store.node_count(), 0)),
            Stat::Relationships => Some((store.relationship_count(), 0)),
            Stat::Label(l) => Some((store.label_count(l), 0)),
            Stat::Type(t) => Some((store.relationship_type_count(t), 0)),
            Stat::Index(entity, label, keys) => {
                store.schema_index_stats(*entity, label, keys).map(|s| (s.entries, s.distinct))
            }
        }
    }
}

/// Whether a plan made when a statistic read `then` still fits it reading `now`: within
/// a factor of two, or a few entities.
fn close(then: Reading, now: Reading) -> bool {
    let near = |a: usize, b: usize| a.max(b) <= a.min(b).saturating_mul(2).saturating_add(16);
    match (then, now) {
        (Some((a, b)), Some((c, d))) => near(a, c) && near(b, d),
        (None, None) => true,
        _ => false,
    }
}

/// What a plan was made from, gathered while it is made.
pub(crate) struct Inputs {
    stats: Vec<(Stat, Reading)>,
    reusable: bool,
}

impl Executor<'_> {
    fn record_stat(&self, stat: impl FnOnce() -> Stat, reading: Reading) {
        if let Some(inputs) = self.planning.borrow_mut().as_mut() {
            let stat = stat();
            if !inputs.stats.iter().any(|(s, _)| *s == stat) {
                inputs.stats.push((stat, reading));
            }
        }
    }

    /// Notes that the plan being made depends on something it is not checked against
    /// (parameter values, the kernel cache): it is used once and not kept.
    pub(crate) fn plan_not_reusable(&self) {
        if let Some(inputs) = self.planning.borrow_mut().as_mut() {
            inputs.reusable = false;
        }
    }

    /// The store's statistics, for the planner: read through these, a kept plan is
    /// checked against them.
    pub(crate) fn node_count_stat(&self) -> usize {
        let n = self.store().node_count();
        self.record_stat(|| Stat::Nodes, Some((n, 0)));
        n
    }

    pub(crate) fn relationship_count_stat(&self) -> usize {
        let n = self.store().relationship_count();
        self.record_stat(|| Stat::Relationships, Some((n, 0)));
        n
    }

    pub(crate) fn label_count_stat(&self, label: &str) -> usize {
        let n = self.store().label_count(label);
        self.record_stat(|| Stat::Label(label.to_string()), Some((n, 0)));
        n
    }

    pub(crate) fn type_count_stat(&self, rel_type: &str) -> usize {
        let n = self.store().relationship_type_count(rel_type);
        self.record_stat(|| Stat::Type(rel_type.to_string()), Some((n, 0)));
        n
    }

    pub(crate) fn index_stats_stat(&self, entity: IndexEntity, label: &str, keys: &[String]) -> Option<IndexStats> {
        let s = self.store().schema_index_stats(entity, label, keys);
        self.record_stat(|| Stat::Index(entity, label.to_string(), keys.to_vec()), s.as_ref().map(|s| (s.entries, s.distinct)));
        s
    }
}


/// A plan and what it was made from.
pub(crate) struct Kept {
    plan: QueryPlan,
    /// The id of the database it was made for.
    database: u64,
    pub(crate) kernels: Option<KernelMode>,
    schema: u64,
    procedures: Arc<Procedures>,
    stats: Vec<(Stat, Reading)>,
}

impl Kept {
    fn fits(&self, ex: &Executor, schema: u64) -> bool {
        self.schema == schema
            && Arc::ptr_eq(&self.procedures, &ex.procedures)
            && self.stats.iter().all(|(stat, then)| close(*then, stat.read(ex.store())))
    }
}

/// A plan to run: kept, or made for this run only.
pub(crate) enum PlanRef {
    Kept(Arc<Kept>),
    Own(QueryPlan),
}

impl Deref for PlanRef {
    type Target = QueryPlan;

    fn deref(&self) -> &QueryPlan {
        match self {
            PlanRef::Kept(k) => &k.plan,
            PlanRef::Own(p) => p,
        }
    }
}

/// A statement, parsed, and the plans kept for it.
pub(crate) struct Prepared {
    pub(crate) statement: Statement,
    used: AtomicU64,
    plans: Mutex<Vec<Arc<Kept>>>,
}

impl Prepared {
    fn new(statement: Statement) -> Self {
        Prepared { statement, used: AtomicU64::new(0), plans: Mutex::new(Vec::new()) }
    }

    /// The graph query this statement is, `USE` aside (the caller resolved it).
    pub(crate) fn query(&self) -> Result<&Query> {
        match &self.statement {
            Statement::Query { query, .. } => Ok(query),
            other => other.plain_query(),
        }
    }

    /// A plan for this statement in `ex`, which runs on the database with id `database`:
    /// a kept one that still fits, or a new one, kept if it may be.
    pub(crate) fn plan(&self, ex: &Executor, database: u64) -> Result<PlanRef> {
        let query = self.query()?;
        let kernels = ex.accel.as_ref().map(|a| a.mode);
        let schema = ex.store().index_fingerprint();
        let kept = self.lock().iter().find(|k| k.database == database && k.kernels == kernels).cloned();
        if let Some(k) = kept
            && k.fits(ex, schema)
        {
            return Ok(PlanRef::Kept(k));
        }
        *ex.planning.borrow_mut() = Some(Inputs { stats: Vec::new(), reusable: true });
        let plan = QueryPlan::build(query, ex);
        let inputs = ex.planning.borrow_mut().take().expect("set above");
        let plan = plan?;
        if !inputs.reusable {
            return Ok(PlanRef::Own(plan));
        }
        let kept = Arc::new(Kept { plan, database, kernels, schema, procedures: ex.procedures.clone(), stats: inputs.stats });
        let dropped = {
            let mut plans = self.lock();
            let mut dropped = Vec::new();
            if let Some(i) = plans.iter().position(|k| k.database == database && k.kernels == kernels) {
                dropped.push(plans.remove(i));
            }
            if plans.len() >= PLANS {
                dropped.push(plans.remove(0));
            }
            plans.push(kept.clone());
            dropped
        };
        // Shared memory, not the query's.
        graphbuff_core::accounting::exempt(|| drop(dropped));
        Ok(PlanRef::Kept(kept))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Arc<Kept>>> {
        self.plans.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// A statement parsed once, with the plans made for it: running it again skips parsing,
/// and planning while a plan kept for it still fits (see
/// [`DatabaseManager::prepare`](crate::DatabaseManager::prepare)). It reads as the
/// [`Statement`] it is.
#[derive(Clone)]
pub struct PreparedStatement(pub(crate) Arc<Prepared>);

impl PreparedStatement {
    /// The graph query the statement is, if it is one (with or without `USE`).
    pub fn query(&self) -> Option<&Query> {
        match &self.0.statement {
            Statement::Query { query, .. } => Some(query),
            _ => None,
        }
    }
}

impl Deref for PreparedStatement {
    type Target = Statement;

    fn deref(&self) -> &Statement {
        &self.0.statement
    }
}

impl std::fmt::Debug for PreparedStatement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.statement.fmt(f)
    }
}

/// Statements kept by their text.
#[derive(Default)]
pub(crate) struct PlanCache {
    statements: Mutex<HashMap<Box<str>, Arc<Prepared>>>,
    clock: AtomicU64,
}

impl PlanCache {
    /// Statement `text`, parsed (or as kept). Only graph queries are kept: commands are
    /// rarely run again, and some hold passwords.
    pub(crate) fn prepare(&self, text: &str) -> Result<Arc<Prepared>> {
        let now = self.clock.fetch_add(1, Ordering::Relaxed);
        if let Some(s) = self.lock().get(text) {
            s.used.store(now, Ordering::Relaxed);
            return Ok(s.clone());
        }
        let statement = Arc::new(Prepared::new(crate::cypher::parse_statement(text)?));
        statement.used.store(now, Ordering::Relaxed);
        if text.len() > MAX_TEXT || !matches!(statement.statement, Statement::Query { .. }) {
            return Ok(statement);
        }
        let evicted = {
            let mut statements = self.lock();
            let evicted = if statements.len() >= CAPACITY {
                let oldest = statements.iter().min_by_key(|(_, s)| s.used.load(Ordering::Relaxed)).map(|(t, _)| t.clone());
                oldest.and_then(|t| statements.remove(&t))
            } else {
                None
            };
            statements.entry(text.into()).or_insert_with(|| statement.clone());
            evicted
        };
        graphbuff_core::accounting::exempt(|| drop(evicted));
        Ok(statement)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<Box<str>, Arc<Prepared>>> {
        self.statements.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Statements kept, for tests.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.lock().len()
    }
}

#[cfg(test)]
impl Prepared {
    /// The plans kept, with their `EXPLAIN` text, for tests.
    pub(crate) fn kept(&self) -> Vec<(Arc<Kept>, String)> {
        self.lock().iter().map(|k| (k.clone(), k.plan.explain())).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statistics_fit_within_a_factor_of_two() {
        assert!(close(Some((100, 0)), Some((200, 0))));
        assert!(close(Some((100, 0)), Some((50, 0))));
        assert!(!close(Some((100, 0)), Some((217, 0))));
        assert!(!close(Some((100, 0)), Some((40, 0))));
        // Small counts may move by a few.
        assert!(close(Some((0, 0)), Some((16, 0))));
        assert!(!close(Some((0, 0)), Some((17, 0))));
        // An index that appeared or went away.
        assert!(!close(None, Some((1, 1))));
        assert!(!close(Some((1, 1)), None));
        assert!(close(None, None));
        // Both of an index's numbers count.
        assert!(!close(Some((1000, 10)), Some((1000, 500))));
        // No overflow at the top.
        assert!(close(Some((usize::MAX, 0)), Some((usize::MAX - 1, 0))));
    }

    #[test]
    fn kept_plans_are_shareable() {
        fn check<T: Send + Sync>() {}
        check::<Prepared>();
        check::<PreparedStatement>();
    }
}

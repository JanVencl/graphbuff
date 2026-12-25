//! Execution context: variable scopes, rows, evaluation environments and store access.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use graphbuff_core::{Error, GraphStore, NodeId, RelId, Result, Value};

use crate::plan::QueryPlan;
use crate::result::QueryStats;

/// Ordered set of variable names; a row stores one value per name, by position.
///
/// Shared: a clone (operators clone their input's scope) costs a reference count, and
/// copies the names only when one of the two is then extended.
#[derive(Clone, Debug, Default)]
pub(crate) struct Scope(Arc<Names>);

#[derive(Clone, Debug, Default)]
struct Names {
    names: Vec<String>,
    index: HashMap<String, usize>,
}

impl Scope {
    pub fn from_names(names: impl IntoIterator<Item = String>) -> Result<Self> {
        let mut s = Scope::default();
        for n in names {
            if s.get(&n).is_some() {
                return Err(Error::Semantic(format!(
                    "multiple result columns with the same name `{n}` are not supported"
                )));
            }
            s.add(&n);
        }
        Ok(s)
    }

    pub fn get(&self, name: &str) -> Option<usize> {
        self.0.index.get(name).copied()
    }

    /// Adds `name` if missing and returns its slot.
    pub fn add(&mut self, name: &str) -> usize {
        if let Some(i) = self.get(name) {
            return i;
        }
        let s = Arc::make_mut(&mut self.0);
        let i = s.names.len();
        s.names.push(name.to_string());
        s.index.insert(name.to_string(), i);
        i
    }

    pub fn len(&self) -> usize {
        self.0.names.len()
    }

    pub fn names(&self) -> &[String] {
        &self.0.names
    }

    /// Identifies these names among the scopes alive now: a scope extended after a
    /// clone (see [`Scope::add`]) gets a new identity.
    pub fn id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }
}

pub(crate) type Row = Vec<Value>;

/// The intermediate result flowing between operators.
pub(crate) struct Frame {
    pub scope: Scope,
    pub rows: Vec<Row>,
    /// Between a projection and its `Select`: the projection's input scope. Each row then
    /// holds the projected values (`scope`) followed by its source row (`hidden`).
    pub hidden: Option<Scope>,
}

impl Frame {
    pub fn new(scope: Scope, rows: Vec<Row>) -> Frame {
        Frame {
            scope,
            rows,
            hidden: None,
        }
    }
}

/// Variables visible to an expression.
pub(crate) struct Env<'a> {
    pub scope: &'a Scope,
    pub row: &'a [Value],
    /// Locals shadow scope variables (list comprehension variables, projected aliases).
    /// The last of a name wins.
    pub locals: Vec<(&'a str, Value)>,
    /// Values of computed aggregates, referenced by `Expr::AggregateRef`.
    pub aggs: Option<&'a [Value]>,
}

impl<'a> Env<'a> {
    pub fn new(scope: &'a Scope, row: &'a [Value]) -> Self {
        Env {
            scope,
            row,
            locals: Vec::new(),
            aggs: None,
        }
    }

    pub fn lookup(&self, name: &str) -> Option<&Value> {
        if let Some((_, v)) = self.locals.iter().rev().find(|(n, _)| *n == name) {
            return Some(v);
        }
        self.scope.get(name).and_then(|i| self.row.get(i))
    }

    /// This environment with one more local. In a loop over items, make it once and
    /// change the value with [`Env::set_last`].
    pub fn with_local<'b>(&'b self, name: &'b str, value: Value) -> Env<'b> {
        let mut locals = Vec::with_capacity(self.locals.len() + 1);
        locals.extend(self.locals.iter().cloned());
        locals.push((name, value));
        Env {
            scope: self.scope,
            row: self.row,
            locals,
            aggs: self.aggs,
        }
    }

    /// Replaces the value of the local `back` places from the end (0: the last one).
    pub fn set_last(&mut self, back: usize, value: Value) {
        let i = self.locals.len() - 1 - back;
        self.locals[i].1 = value;
    }

    /// An environment over `src` and the source part of a projected row (`row[k..]`, with
    /// `k = scope.len()`), where the projected values (`row[..k]`) shadow its variables.
    pub fn projected(scope: &'a Scope, src: &'a Scope, row: &'a [Value]) -> Env<'a> {
        let k = scope.len();
        let mut env = Env::new(src, &row[k..]);
        env.locals = scope.names().iter().map(String::as_str).zip(row[..k].iter().cloned()).collect();
        env
    }
}

pub(crate) enum StoreRef<'s> {
    Read(&'s dyn GraphStore),
    Write(&'s mut dyn GraphStore),
}

/// Executes one parsed query against a store.
pub(crate) struct Executor<'s> {
    store: StoreRef<'s>,
    pub params: &'s BTreeMap<String, Value>,
    pub stats: QueryStats,
    /// Under `PROFILE`: rows and time per operator or match step, by its address.
    pub profile: Option<RefCell<Profile>>,
    /// Nodes this query created or changed (properties, labels), to check against the
    /// constraints before commit. `None` when the store has no constraints.
    pub touched: Option<BTreeSet<NodeId>>,
    /// Relationships this query created or changed, likewise.
    pub touched_rels: Option<BTreeSet<RelId>>,
    /// While a `CALL { … }` subquery with updates runs: its start row (the imported
    /// variables), which replaces the single empty row at the bottom of its plan.
    pub argument: Option<(Scope, Row)>,
    /// Plans of `EXISTS` / `COUNT` / `COLLECT` subqueries and of pattern predicates, by
    /// the address of their query or pattern and the outer variables visible to them.
    pub subplans: RefCell<SubPlans>,
    pub subshapes: RefCell<SubShapes>,
    /// Compiled `=~` patterns, by source.
    pub regexes: RefCell<HashMap<String, Rc<crate::regex::Regex>>>,
    /// Where `LOAD CSV` reads files; `None` disables it.
    pub import_dir: Option<std::path::PathBuf>,
    /// The web URLs `LOAD CSV` may read; `None`: none.
    pub csv_urls: Option<crate::csv::CsvUrls>,
    /// The statement's clock, `(days, nanos)` in UTC, read on first use: `date()`,
    /// `datetime()`, … return the same time throughout a query.
    pub now: std::cell::Cell<Option<(i64, i64)>>,
    /// The procedures `CALL` can run.
    pub procedures: std::sync::Arc<crate::procedures::Procedures>,
    /// The query's time limit and cancellation, if it has either.
    pub interrupt: Option<crate::interrupt::Interrupt>,
    /// Kernels for a read query on a committed state ([`crate::accel`]); `None` runs
    /// everything on rows.
    pub accel: Option<crate::accel::Accel>,
    /// For a writing query: the kernels and caches of the last committed state, which the
    /// open transaction starts from. A write procedure called before the transaction has
    /// changed anything reads the cached export through them; the first change drops them.
    pub committed: Option<crate::accel::Accel>,
    /// What `vector.embed` runs; `None`: it fails.
    pub embedder: Option<std::sync::Arc<dyn crate::embed::Embedder>>,
    /// Nodes this query deleted, and the relationships it deleted with their types:
    /// reading their properties or labels afterwards fails, `type(r)` still answers.
    pub deleted_nodes: std::collections::HashSet<NodeId>,
    pub deleted_rels: HashMap<RelId, String>,
    /// The rollups, and what this statement changed that they must follow.
    pub rollups: crate::functions::Rollups,
    /// The database is read-only: [`Executor::store_mut`] fails.
    pub read_only: bool,
    /// The statement being run, when it was prepared, and the id of the database it runs
    /// on: its plan may be kept.
    pub prepared: Option<(std::sync::Arc<crate::plan_cache::Prepared>, u64)>,
    /// While a plan that may be kept is made: what it is made from.
    pub planning: RefCell<Option<crate::plan_cache::Inputs>>,
}

/// What a cached subquery plan was made from: the address of a subquery's query, or of
/// a pattern predicate's pattern (planned as `EXISTS { MATCH pattern }`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SubSource {
    Query(usize),
    Pattern(usize),
}

/// Cached subquery plans: (source, visible variables) → plan.
pub(crate) type SubPlans = HashMap<(SubSource, Vec<String>), Rc<SubPlan>>;

/// A planned expression subquery, and the scope of the row it starts from.
pub(crate) struct SubPlan {
    pub plan: Rc<QueryPlan>,
    pub scope: Scope,
}

/// Expression subqueries by source, with the scope they last ran in: how to make their
/// start row there without looking up their plan again.
pub(crate) type SubShapes = HashMap<SubSource, SubShape>;

pub(crate) struct SubShape {
    /// The scope it ran in (kept, so that its [`Scope::id`] stays unique).
    pub outer: Scope,
    /// The names of the locals it ran with.
    pub locals: Vec<String>,
    /// Where each value of the start row comes from: a local, or a slot of `outer`.
    pub from: Vec<(bool, Option<usize>)>,
    pub sub: Rc<SubPlan>,
}

/// What `PROFILE` measured, keyed by the address of an [`crate::plan::Operator`] or
/// [`crate::plan::Step`] (the plan outlives the run, so addresses are stable).
pub(crate) type Profile = HashMap<usize, OpProfile>;

/// Rows produced and time spent, including the operator's inputs.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct OpProfile {
    pub rows: u64,
    pub time: Duration,
    /// The vector searches run, by [`Method`](crate::vector::Method).
    pub searches: [u64; crate::vector::Method::ALL.len()],
}

impl<'s> Executor<'s> {
    pub fn new(store: StoreRef<'s>, params: &'s BTreeMap<String, Value>) -> Self {
        let mut ex = Executor {
            store,
            params,
            stats: QueryStats::default(),
            profile: None,
            touched: None,
            touched_rels: None,
            argument: None,
            subplans: RefCell::default(),
            subshapes: RefCell::default(),
            regexes: RefCell::default(),
            import_dir: None,
            csv_urls: None,
            now: std::cell::Cell::new(None),
            procedures: crate::procedures::Procedures::builtin(),
            interrupt: None,
            accel: None,
            committed: None,
            embedder: None,
            deleted_nodes: Default::default(),
            deleted_rels: HashMap::new(),
            rollups: Default::default(),
            read_only: false,
            prepared: None,
            planning: RefCell::new(None),
        };
        if let StoreRef::Write(store) = &ex.store {
            ex.rollups = crate::functions::Rollups::of(&**store);
        }
        if !ex.store().constraints().is_empty() {
            ex.touched = Some(BTreeSet::new());
            ex.touched_rels = Some(BTreeSet::new());
        }
        ex
    }

    /// Fails if `v` is a node or relationship this query deleted.
    pub fn check_not_deleted(&self, v: &Value) -> Result<()> {
        let deleted = match v {
            Value::Node(id) => self.deleted_nodes.contains(id),
            Value::Rel(id) => self.deleted_rels.contains_key(id),
            _ => false,
        };
        if deleted {
            return Err(Error::Runtime(format!("the {} was deleted in this transaction", v.type_name().to_lowercase())));
        }
        Ok(())
    }

    /// The statement's current time (see [`Executor::now`]).
    pub fn statement_time(&self) -> (i64, i64) {
        match self.now.get() {
            Some(t) => t,
            None => {
                let t = graphbuff_core::temporal::now_utc();
                self.now.set(Some(t));
                t
            }
        }
    }

    /// Fails if the query was cancelled or ran out of time. Called once per row produced
    /// or candidate looked at; cheap.
    #[inline]
    pub fn check_interrupt(&self) -> Result<()> {
        match &self.interrupt {
            Some(i) => i.check(),
            None => Ok(()),
        }
    }

    /// Notes that node `id` was created or changed (see [`Executor::touched`]).
    pub fn touch(&mut self, id: NodeId) {
        if let Some(t) = &mut self.touched {
            t.insert(id);
        }
    }

    /// Notes that relationship `id` was created or changed (see [`Executor::touched_rels`]).
    pub fn touch_rel(&mut self, id: RelId) {
        if let Some(t) = &mut self.touched_rels {
            t.insert(id);
        }
    }

    /// Adds `rows` and `time` to what the plan node at `key` has used so far.
    pub fn record(&self, key: usize, rows: usize, time: Duration) {
        if let Some(p) = &self.profile {
            let mut p = p.borrow_mut();
            let e = p.entry(key).or_default();
            e.rows += rows as u64;
            e.time += time;
        }
    }

    /// Notes that the plan node at `key` ran a vector search by `method`.
    pub fn record_search(&self, key: usize, method: crate::vector::Method) {
        if let Some(p) = &self.profile {
            p.borrow_mut().entry(key).or_default().searches[method as usize] += 1;
        }
    }

    pub fn store(&self) -> &dyn GraphStore {
        match &self.store {
            StoreRef::Read(s) => *s,
            StoreRef::Write(s) => &**s,
        }
    }

    /// Whether the query runs in a transaction that can change the store.
    pub fn is_writing(&self) -> bool {
        matches!(self.store, StoreRef::Write(_))
    }

    pub fn store_mut(&mut self) -> Result<&mut dyn GraphStore> {
        if self.read_only {
            return Err(Error::Forbidden(
                "the database is read-only (ALTER DATABASE … SET ACCESS READ WRITE allows writes)".into(),
            ));
        }
        match &mut self.store {
            StoreRef::Write(s) => Ok(&mut **s),
            StoreRef::Read(_) => Err(Error::Runtime(
                "attempted to write in a read-only query".into(),
            )),
        }
    }
}

//! Procedures run by `CALL name(args) YIELD …`, and the registry that names them.
//!
//! * A procedure takes argument values and returns rows, one value per output field of its
//!   [`ProcedureSignature`].
//! * It sees the store through a [`ProcedureContext`].
//! * Applications add procedures with [`crate::Database::register_procedure`].
//!
//! ## Writing procedures
//!
//! * Procedures only read unless their signature says [`ProcedureMode::Write`].
//! * Writing procedures change the graph through the context:
//!   [`ProcedureContext::set_property`], [`add_label`](ProcedureContext::add_label),
//!   [`remove_label`](ProcedureContext::remove_label),
//!   [`create_relationship`](ProcedureContext::create_relationship).
//! * A query calling one is a writing query: it runs as a write and needs write access.
//! * Changes are applied in order when the call returns, so the next input row's call sees
//!   them; the call itself does not.
//!
//! ## Built-in procedures
//!
//! Every registry has:
//!
//! * `db.labels()`, `db.relationshipTypes()`, `db.propertyKeys()`, the `db.schema.*`
//!   procedures, `db.indexes()`, `db.constraints()`, `db.awaitIndexes()`;
//! * `dbms.procedures()`, `dbms.components()`;
//! * writing: `db.create.setNodeVectorProperty()`,
//!   `db.create.setRelationshipVectorProperty()`, `ts.append()`, `ts.deleteRange()`,
//!   `ts.createRollup()`, `ts.dropRollup()`;
//! * `ts.rollups()`;
//! * graph algorithms: `algo.pageRank`, `algo.wcc`, `algo.scc`, `algo.triangleCount`,
//!   `algo.localClusteringCoefficient`, `algo.k1coloring`, `algo.kcore`, `algo.bfs`;
//! * community detection: `algo.labelPropagation`, `algo.louvain`, `algo.leiden`;
//!   overlapping: `algo.sllpa`;
//! * node vectors: `algo.kmeans` (clusters), `algo.hdbscan` (density-based clusters),
//!   `algo.knn` (a k-nearest-neighbour graph);
//! * time series: `algo.correlate` (pairs of nodes whose series move together);
//! * community quality: `algo.modularity`, `algo.conductance`;
//! * the `.stats` and writing `.write` forms of every graph algorithm above but `algo.bfs`
//!   and the community quality ones, such as `algo.wcc.stats` and `algo.wcc.write`;
//!   `algo.knn.write` and `algo.correlate.write` create relationships, the others set node
//!   properties.
//!
//! ## Graph algorithms
//!
//! * They run as kernels ([`graphbuff_core::Kernels`]) over the CSR export of the state the
//!   query reads: cached per committed state, or built from a transaction's own view inside
//!   one.
//! * Each takes an optional configuration map:
//!   * `nodeLabels`: a label or a list; default all. The algorithm runs on the subgraph
//!     induced by the nodes with any of them ([`Csr::induced`], cached with the export);
//!   * `relationshipTypes`: a type or a list; default all;
//!   * `orientation`: `'NATURAL'`, `'REVERSE'` or `'UNDIRECTED'`;
//!   * `maxIterations`, `dampingFactor`, `tolerance` (PageRank), `consecutiveIds` (WCC, SCC),
//!     `seedProperty` (WCC),
//!     `randomSeed` (colouring), `maxDepth` (BFS), `communityProperty` and
//!     `relationshipWeightProperty` (modularity, conductance), or
//!     `relationshipWeightProperty`, `seedProperty`, `maxIterations`, `consecutiveIds` and
//!     `randomSeed` (label propagation), with `maxLevels`, `tolerance`, `gamma` and
//!     `includeIntermediateCommunities` (Louvain), and `theta` and `randomSeed` (Leiden).
//! * Each setting has a type and a default. A value of another type, or an unknown key,
//!   fails the call; a null value counts as left out.
//! * The per-node algorithms (all but `algo.bfs`, `algo.modularity` and `algo.conductance`)
//!   also have a `.stats` form, one summary row, and a `.write` form, which sets node
//!   property `writeProperty` and yields the summary.
//!
//! ```
//! use graphbuff::{Database, ProcedureSignature, Value};
//!
//! let db = Database::in_memory();
//! db.register_procedure(
//!     ProcedureSignature::new("my.range", ["n"], ["i"]).description("0 .. n-1"),
//!     |_ctx, args| {
//!         let n = match args[0] { Value::Int(n) => n, _ => 0 };
//!         Ok((0..n).map(|i| vec![Value::Int(i)]).collect())
//!     },
//! )?;
//! let r = db.execute("CALL my.range(3) YIELD i RETURN sum(i) AS total")?;
//! assert_eq!(r.get(0, "total").and_then(|v| v.as_int()), Some(3));
//! # Ok::<(), graphbuff::Error>(())
//! ```

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{Arc, OnceLock};

mod correlate;
mod hdbscan;
mod kmeans;
mod knn;
mod modes;
mod node_vectors;

use modes::{NodeAlgorithm, NodeOutput};

use graphbuff_core::{
    Bits, Column, CommunityWeights, CpuKernels, Csr, Direction, Entity, Error, GraphStore, Kernels,
    LeidenSettings, Levels, LouvainSettings, NodeId, Num, RelId, RelWeights, Result, Series,
    SllpaSettings, UndirectedGraph, Value, color_classes, label_mask, leiden, louvain, sllpa,
};

/// The rows a procedure returns: one value per output field, in signature order.
pub type ProcedureRows = Vec<Vec<Value>>;

/// A procedure's body.
pub type ProcedureFn = dyn Fn(&ProcedureContext<'_>, &[Value]) -> Result<ProcedureRows> + Send + Sync;

/// A procedure's name, parameters and output fields.
#[derive(Clone, Debug, PartialEq)]
pub struct ProcedureSignature {
    /// Dotted name, such as `db.labels` (case-sensitive).
    pub name: String,
    /// Parameters in order; trailing ones may have defaults.
    pub inputs: Vec<ProcedureParam>,
    /// Output field names in order. None for a `VOID` procedure, which leaves the rows
    /// of the query unchanged.
    pub outputs: Vec<String>,
    pub description: String,
    /// Whether the procedure only reads ([`ProcedureMode::Read`], the default) or may
    /// change the graph.
    pub mode: ProcedureMode,
}

/// What a procedure may do to the graph.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProcedureMode {
    /// It only reads.
    #[default]
    Read,
    /// It may change the graph (through [`ProcedureContext::set_property`] and the like).
    Write,
}

impl ProcedureMode {
    /// `READ` or `WRITE`, as `SHOW PROCEDURES` lists it.
    pub fn name(self) -> &'static str {
        match self {
            ProcedureMode::Read => "READ",
            ProcedureMode::Write => "WRITE",
        }
    }
}

/// A procedure parameter: its name, its type and, if it is optional, its default.
#[derive(Clone, Debug, PartialEq)]
pub struct ProcedureParam {
    pub name: String,
    pub ty: ProcedureType,
    pub default: Option<Value>,
}

/// The type of a procedure parameter. Every type takes `null`; `FLOAT` and `NUMBER` take
/// integers too. An argument of another type fails the call: at compile time when its
/// type is known then (a literal), else when the call runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProcedureType {
    #[default]
    Any,
    Boolean,
    Integer,
    Float,
    Number,
    String,
    List,
    Map,
    Node,
    Relationship,
    Path,
}

impl ProcedureType {
    /// The type named `text` as signatures write it (`INTEGER`, `INTEGER?`, `LIST OF ANY?`,
    /// case-insensitive); `None` for an unknown name.
    pub fn parse(text: &str) -> Option<ProcedureType> {
        let t = text.trim().trim_end_matches('?').trim().to_ascii_uppercase();
        let t = if t.starts_with("LIST") { "LIST" } else { t.as_str() };
        Some(match t {
            "ANY" => ProcedureType::Any,
            "BOOLEAN" => ProcedureType::Boolean,
            "INTEGER" => ProcedureType::Integer,
            "FLOAT" => ProcedureType::Float,
            "NUMBER" => ProcedureType::Number,
            "STRING" => ProcedureType::String,
            "LIST" => ProcedureType::List,
            "MAP" => ProcedureType::Map,
            "NODE" => ProcedureType::Node,
            "RELATIONSHIP" => ProcedureType::Relationship,
            "PATH" => ProcedureType::Path,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            ProcedureType::Any => "ANY",
            ProcedureType::Boolean => "BOOLEAN",
            ProcedureType::Integer => "INTEGER",
            ProcedureType::Float => "FLOAT",
            ProcedureType::Number => "NUMBER",
            ProcedureType::String => "STRING",
            ProcedureType::List => "LIST",
            ProcedureType::Map => "MAP",
            ProcedureType::Node => "NODE",
            ProcedureType::Relationship => "RELATIONSHIP",
            ProcedureType::Path => "PATH",
        }
    }

    /// Whether an argument of this type may be `v`.
    pub fn accepts(self, v: &Value) -> bool {
        use ProcedureType as P;
        matches!(
            (self, v),
            (P::Any, _)
                | (_, Value::Null)
                | (P::Boolean, Value::Bool(_))
                | (P::Integer, Value::Int(_))
                | (P::Float | P::Number, Value::Int(_) | Value::Float(_))
                | (P::String, Value::String(_))
                | (P::List, Value::List(_))
                | (P::Map, Value::Map(_))
                | (P::Node, Value::Node(_))
                | (P::Relationship, Value::Rel(_))
                | (P::Path, Value::Path(_))
        )
    }
}

impl ProcedureSignature {
    /// A signature with required parameters `inputs` and output fields `outputs`.
    pub fn new<I, O>(name: &str, inputs: I, outputs: O) -> Self
    where
        I: IntoIterator,
        I::Item: Into<String>,
        O: IntoIterator,
        O::Item: Into<String>,
    {
        ProcedureSignature {
            name: name.to_string(),
            inputs: inputs
                .into_iter()
                .map(|n| ProcedureParam {
                    name: n.into(),
                    ty: ProcedureType::Any,
                    default: None,
                })
                .collect(),
            outputs: outputs.into_iter().map(Into::into).collect(),
            description: String::new(),
            mode: ProcedureMode::Read,
        }
    }

    /// Adds an optional parameter with a default value (after the others).
    pub fn optional(mut self, name: &str, default: impl Into<Value>) -> Self {
        self.inputs.push(ProcedureParam {
            name: name.to_string(),
            ty: ProcedureType::Any,
            default: Some(default.into()),
        });
        self
    }

    /// Gives the parameters types, in order (the rest stay `ANY`).
    pub fn input_types(mut self, types: impl IntoIterator<Item = ProcedureType>) -> Self {
        for (p, ty) in self.inputs.iter_mut().zip(types) {
            p.ty = ty;
        }
        self
    }

    pub fn description(mut self, text: &str) -> Self {
        self.description = text.to_string();
        self
    }

    /// Marks the procedure as one that changes the graph ([`ProcedureMode::Write`]).
    pub fn writes(mut self) -> Self {
        self.mode = ProcedureMode::Write;
        self
    }

    /// The number of parameters without a default.
    pub fn required(&self) -> usize {
        self.inputs.iter().filter(|p| p.default.is_none()).count()
    }

    /// `name(a, b = 1) :: (x, y)`, or `… :: VOID`.
    pub fn text(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .map(|p| {
                let typed = match p.ty {
                    ProcedureType::Any => p.name.clone(),
                    t => format!("{} :: {}", p.name, t.name()),
                };
                match &p.default {
                    Some(d) => format!("{typed} = {d}"),
                    None => typed,
                }
            })
            .collect();
        let outputs = if self.outputs.is_empty() {
            "VOID".to_string()
        } else {
            format!("({})", self.outputs.join(", "))
        };
        format!("{}({}) :: {outputs}", self.name, inputs.join(", "))
    }

    fn check(&self) -> Result<()> {
        let bad = |why: &str| Err(Error::Semantic(format!("invalid procedure `{}`: {why}", self.name)));
        let ident = |s: &str| {
            !s.is_empty()
                && !s.starts_with(|c: char| c.is_ascii_digit())
                && s.chars().all(|c| c.is_alphanumeric() || c == '_')
        };
        if !self.name.split('.').all(ident) {
            return bad("the name must be dot-separated identifiers");
        }
        if self.inputs.iter().skip_while(|p| p.default.is_none()).any(|p| p.default.is_none()) {
            return bad("parameters with defaults must come last");
        }
        let mut seen = std::collections::HashSet::new();
        if let Some(o) = self.outputs.iter().find(|o| !ident(o) || !seen.insert(o.as_str())) {
            return bad(&format!("output field `{o}` is not a unique identifier"));
        }
        Ok(())
    }
}

/// What a procedure can see while it runs.
pub struct ProcedureContext<'a> {
    pub(crate) store: &'a dyn GraphStore,
    pub(crate) procedures: &'a Procedures,
    pub(crate) accel: Option<&'a crate::accel::Accel>,
    pub(crate) interrupt: Option<&'a crate::interrupt::Interrupt>,
    pub(crate) embedder: Option<&'a Arc<dyn crate::embed::Embedder>>,
    /// The changes a [`ProcedureMode::Write`] procedure asked for; `None` for the others.
    pub(crate) writes: Option<RefCell<Vec<ProcedureWrite>>>,
}

/// A change a write procedure asked for, made when its call returns.
#[derive(Debug)]
pub(crate) enum ProcedureWrite {
    /// Sets (or with `Null` removes) a property of a node or relationship.
    Property {
        target: Value,
        key: String,
        value: Value,
    },
    Label {
        node: NodeId,
        label: String,
        add: bool,
    },
    /// Creates a relationship.
    Relationship {
        start: NodeId,
        end: NodeId,
        rel_type: String,
        props: BTreeMap<String, Value>,
    },
    DeleteRelationship(RelId),
    /// Creates a node.
    Node {
        label: String,
        props: BTreeMap<String, Value>,
    },
    /// Deletes a node and its relationships.
    DeleteNode(NodeId),
    /// Changes the series in a property. What the store says of it is a row of the call, which
    /// follows those that the procedure returns.
    Series {
        entity: Entity,
        key: String,
        change: SeriesChange,
    },
}

/// A change to a series.
#[derive(Debug)]
pub(crate) enum SeriesChange {
    /// Adds points. The row: the numbers of points added and replaced.
    Append(Arc<Series>),
    /// Removes the points from a time (inclusive) up to another (exclusive). The row: their
    /// number.
    DeleteRange(Option<i64>, Option<i64>),
}

impl<'a> ProcedureContext<'a> {
    /// The graph as it was when the call started (without the call's own changes).
    pub fn store(&self) -> &'a dyn GraphStore {
        self.store
    }

    /// Sets property `key` of `target` (a node or relationship; `null` does nothing) to
    /// `value`, or removes it if `value` is `null`. Only for [`ProcedureMode::Write`]
    /// procedures; done when the call returns.
    pub fn set_property(&self, target: &Value, key: &str, value: Value) -> Result<()> {
        if !matches!(target, Value::Node(_) | Value::Rel(_) | Value::Null) {
            return Err(Error::Type(format!("cannot set properties on a {}", target.type_name())));
        }
        self.write(ProcedureWrite::Property { target: target.clone(), key: key.to_string(), value })
    }

    /// Adds `label` to `node`. Only for [`ProcedureMode::Write`] procedures; done when the
    /// call returns.
    pub fn add_label(&self, node: NodeId, label: &str) -> Result<()> {
        self.write(ProcedureWrite::Label { node, label: label.to_string(), add: true })
    }

    /// Removes `label` from `node`. Only for [`ProcedureMode::Write`] procedures; done
    /// when the call returns.
    pub fn remove_label(&self, node: NodeId, label: &str) -> Result<()> {
        self.write(ProcedureWrite::Label { node, label: label.to_string(), add: false })
    }

    /// Creates a relationship of type `rel_type` (not empty) from `start` to `end` with
    /// properties `props`, as `CREATE` does. Only for [`ProcedureMode::Write`] procedures;
    /// done when the call returns.
    pub fn create_relationship(&self, start: NodeId, end: NodeId, rel_type: &str, props: BTreeMap<String, Value>) -> Result<()> {
        if rel_type.is_empty() {
            return Err(Error::Semantic("a relationship type must not be empty".into()));
        }
        self.write(ProcedureWrite::Relationship { start, end, rel_type: rel_type.to_string(), props })
    }

    /// Creates a node. Only for [`ProcedureMode::Write`] procedures; done when the call returns.
    pub(crate) fn create_node(&self, label: &str, props: BTreeMap<String, Value>) -> Result<()> {
        self.write(ProcedureWrite::Node { label: label.to_string(), props })
    }

    /// Deletes a node and its relationships. Only for [`ProcedureMode::Write`] procedures; done
    /// when the call returns.
    pub(crate) fn delete_node(&self, id: NodeId) -> Result<()> {
        self.write(ProcedureWrite::DeleteNode(id))
    }

    /// Deletes a relationship. Only for [`ProcedureMode::Write`] procedures; done when the call
    /// returns.
    pub(crate) fn delete_relationship(&self, id: RelId) -> Result<()> {
        self.write(ProcedureWrite::DeleteRelationship(id))
    }

    /// Changes the series in property `key` of `entity` when the call returns, and adds a row
    /// to those of the call (see [`SeriesChange`]).
    pub(crate) fn change_series(
        &self,
        entity: Entity,
        key: &str,
        change: SeriesChange,
    ) -> Result<()> {
        self.write(ProcedureWrite::Series {
            entity,
            key: key.to_string(),
            change,
        })
    }

    /// Fails if the query must stop.
    pub(crate) fn check_now(&self) -> Result<()> {
        self.interrupt.map_or(Ok(()), |i| i.check_now())
    }

    fn write(&self, change: ProcedureWrite) -> Result<()> {
        match &self.writes {
            Some(w) => {
                w.borrow_mut().push(change);
                Ok(())
            }
            None => Err(Error::Semantic(
                "a read procedure cannot change the graph (register it with ProcedureSignature::writes)".into(),
            )),
        }
    }

    /// The registry the call was resolved in.
    pub fn procedures(&self) -> &'a Procedures {
        self.procedures
    }

    /// The CSR export of [`store`](Self::store): the cached one of the committed state
    /// a read query sees, or (inside a transaction) one built for this call.
    pub fn csr(&self) -> Result<Arc<Csr>> {
        match self.accel {
            Some(a) => a.cache.csr(&a.snapshot),
            None => Csr::build(self.store).map(Arc::new),
        }
    }

    /// The subgraph of [`csr`](Self::csr) induced by the nodes with any of `labels`
    /// (sorted, without repeats; empty = all nodes): cached with the export, or (inside a
    /// transaction) built for this call.
    pub(crate) fn subgraph(&self, labels: &[String]) -> Result<Arc<Csr>> {
        if labels.is_empty() {
            return self.csr();
        }
        if let Some(a) = self.accel {
            return a.cache.subgraph(&a.snapshot, labels);
        }
        let csr = Arc::new(Csr::build(self.store)?);
        let mut keep = Bits::new(csr.node_count());
        for l in labels {
            keep = keep.or(&label_mask(self.store, &csr, l)?);
        }
        Ok(crate::accel::induced(csr, &keep))
    }

    /// The undirected view of `csr` (from [`csr`](Self::csr) or
    /// [`subgraph`](Self::subgraph)) over the relationships of `types`, weighted by
    /// relationship property `weight` ([`RelWeights`]) or not: cached with the export, or
    /// (inside a transaction) built for this call.
    pub(crate) fn undirected(&self, csr: &Csr, types: &[u32], weight: Option<&str>) -> Result<Arc<UndirectedGraph>> {
        match self.accel {
            Some(a) => a.cache.undirected(&a.snapshot, csr, types, weight),
            None => {
                let weights = weight.map(|w| RelWeights::build(self.store, csr, types, w)).transpose()?;
                Ok(Arc::new(UndirectedGraph::build(csr, types, weights.as_ref(), &CpuKernels::new())))
            }
        }
    }

    /// Node property `key` of `csr` (from [`csr`](Self::csr) or
    /// [`subgraph`](Self::subgraph)) as a column by its node indexes: the export's column,
    /// cached with it, or (inside a transaction) built for this call. A value that is not a
    /// number is `Unsupported`.
    pub(crate) fn column(&self, csr: &Csr, key: &str) -> Result<Arc<Column>> {
        if let Some(a) = self.accel {
            let export = a.cache.csr(&a.snapshot)?;
            match a.cache.column(&a.snapshot, key) {
                Ok(column) if csr.id() == export.id() => return Ok(column),
                Ok(column) => {
                    // A subgraph: the values of its nodes, by its own indexes.
                    let values = csr.nodes().iter().map(|&n| export.node_index(n).and_then(|i| column.get(i))).collect();
                    return Ok(Arc::new(Column::from_values(values)));
                }
                // The value that is not a number can be outside the subgraph.
                Err(Error::Unsupported(_)) if csr.id() != export.id() => {}
                Err(e) => return Err(e),
            }
        }
        Column::build(self.store, csr, key).map(Arc::new)
    }

    /// The kernel backend of the database ([`CpuKernels`] if none is set).
    pub fn kernels(&self) -> Arc<dyn Kernels> {
        match self.accel {
            Some(a) => a.kernels.clone(),
            None => Arc::new(CpuKernels::new()),
        }
    }

    /// The vector index cache and the committed state the call reads, if it reads one
    /// (not inside a transaction).
    pub(crate) fn vectors(&self) -> Option<(&'a crate::vector::VectorCache, &'a graphbuff_core::Snapshot)> {
        self.accel.map(|a| (&*a.vectors, &a.snapshot))
    }

    /// The full-text index cache and the committed state the call reads, if it reads one
    /// (not inside a transaction).
    pub(crate) fn texts(&self) -> Option<(&'a crate::fulltext::TextCache, &'a graphbuff_core::Snapshot)> {
        self.accel.map(|a| (&*a.texts, &a.snapshot))
    }

    /// The database's [`crate::Embedder`]; `Unsupported` if none is set.
    pub fn embedder(&self) -> Result<&'a dyn crate::embed::Embedder> {
        self.embedder.map(|e| e.as_ref()).ok_or_else(crate::embed::not_available)
    }

    /// Fails if the query ran out of time or was cancelled; long procedures call it
    /// between steps.
    pub fn check_interrupt(&self) -> Result<()> {
        match self.interrupt {
            Some(i) => i.check_now(),
            None => Ok(()),
        }
    }
}

/// A registered procedure.
pub struct Procedure {
    pub signature: ProcedureSignature,
    body: Box<ProcedureFn>,
}

impl Procedure {
    /// Runs the procedure with `args` (one per parameter, defaults filled in) and checks
    /// that every row has one value per output field.
    pub(crate) fn call(&self, ctx: &ProcedureContext<'_>, args: &[Value]) -> Result<ProcedureRows> {
        for (p, a) in self.signature.inputs.iter().zip(args) {
            if !p.ty.accepts(a) {
                return Err(Error::Type(format!(
                    "procedure `{}` expects {} for `{}`, got {}",
                    self.signature.name,
                    p.ty.name(),
                    p.name,
                    a.type_name()
                )));
            }
        }
        let rows = (self.body)(ctx, args)?;
        let width = self.signature.outputs.len();
        if let Some(r) = rows.iter().find(|r| r.len() != width) {
            return Err(Error::Runtime(format!(
                "procedure `{}` returned a row of {} values for {width} output fields",
                self.signature.name,
                r.len()
            )));
        }
        Ok(rows)
    }
}

impl fmt::Debug for Procedure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Procedure({})", self.signature.text())
    }
}

/// A set of procedures by name: the built-ins plus any registered ones.
#[derive(Clone, Debug)]
pub struct Procedures {
    map: BTreeMap<String, Arc<Procedure>>,
}

impl Default for Procedures {
    fn default() -> Self {
        Self::builtin().as_ref().clone()
    }
}

impl Procedures {
    /// The built-in procedures (shared).
    pub(crate) fn builtin() -> Arc<Procedures> {
        static BUILTIN: OnceLock<Arc<Procedures>> = OnceLock::new();
        BUILTIN
            .get_or_init(|| {
                let mut p = Procedures { map: BTreeMap::new() };
                register_builtins(&mut p);
                Arc::new(p)
            })
            .clone()
    }

    /// Adds a procedure. Fails if the signature is malformed or the name is taken.
    pub fn register<F>(&mut self, signature: ProcedureSignature, body: F) -> Result<()>
    where
        F: Fn(&ProcedureContext<'_>, &[Value]) -> Result<ProcedureRows> + Send + Sync + 'static,
    {
        signature.check()?;
        if self.map.contains_key(&signature.name) {
            return Err(Error::Semantic(format!(
                "a procedure named `{}` already exists",
                signature.name
            )));
        }
        self.map.insert(
            signature.name.clone(),
            Arc::new(Procedure {
                signature,
                body: Box::new(body),
            }),
        );
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<&Arc<Procedure>> {
        self.map.get(name)
    }

    /// Every procedure's signature, by name.
    pub fn signatures(&self) -> impl Iterator<Item = &ProcedureSignature> {
        self.map.values().map(|p| &p.signature)
    }

    /// Looks up `name` for a call, with a helpful error.
    pub(crate) fn resolve(&self, name: &str) -> Result<&Arc<Procedure>> {
        self.get(name).ok_or_else(|| {
            let hint = self
                .map
                .keys()
                .find(|k| k.eq_ignore_ascii_case(name))
                .map(|k| format!(" (did you mean `{k}`?)"))
                .unwrap_or_default();
            Error::Semantic(format!("there is no procedure named `{name}`{hint}"))
        })
    }

    /// Whether `query` calls a [`ProcedureMode::Write`] procedure of this registry (in
    /// any part, `CALL { … }` subquery or `FOREACH`).
    pub fn writes_in(&self, query: &graphbuff_cypher::ast::Query) -> bool {
        query.parts.iter().any(|part| self.writes_in_clauses(&part.clauses))
    }

    /// [`writes_in`](Self::writes_in) for a list of clauses.
    pub(crate) fn writes_in_clauses(&self, clauses: &[graphbuff_cypher::ast::Clause]) -> bool {
        use graphbuff_cypher::ast::Clause;
        clauses.iter().any(|c| match c {
            Clause::CallProcedure { name, .. } => {
                self.get(name).is_some_and(|x| x.signature.mode == ProcedureMode::Write)
            }
            Clause::CallSubquery { query, .. } => self.writes_in(query),
            Clause::Foreach { body, .. } => self.writes_in_clauses(body),
            _ => false,
        })
    }

    /// `SHOW PROCEDURES` / `dbms.procedures()` rows: name, signature, description, mode.
    pub(crate) fn listing(&self) -> ProcedureRows {
        self.signatures()
            .map(|s| {
                vec![
                    Value::string(s.name.clone()),
                    Value::string(s.text()),
                    Value::string(s.description.clone()),
                    Value::String(s.mode.name().into()),
                ]
            })
            .collect()
    }
}

/// A setting of one graph algorithm: its name, its type (`BOOLEAN`, `INTEGER`, `FLOAT`,
/// which takes integers too, `STRING` or `LIST`) and its default.
type Setting = (&'static str, ProcedureType, Value);

/// The configuration map of a graph algorithm: the keys every algorithm takes
/// (`nodeLabels`, `relationshipTypes`, `orientation`) and its own settings. Null values
/// count as left out; unknown keys and values of the wrong type fail.
struct AlgoConfig {
    /// Node labels, sorted and without repeats; empty = all.
    labels: Vec<String>,
    /// Relationship types; empty = all.
    types: Vec<String>,
    dir: Direction,
    /// Every setting's value: the one given, or its default.
    settings: BTreeMap<&'static str, Value>,
}

impl AlgoConfig {
    fn parse(proc_name: &str, v: &Value, settings: &[Setting]) -> Result<AlgoConfig> {
        AlgoConfig::parse_with(proc_name, v, settings, &["nodeLabels", "relationshipTypes", "orientation"])
    }

    /// [`parse`](Self::parse) for an algorithm over nodes alone: `relationshipTypes` and
    /// `orientation` are unknown settings.
    fn parse_nodes(proc_name: &str, v: &Value, settings: &[Setting]) -> Result<AlgoConfig> {
        AlgoConfig::parse_with(proc_name, v, settings, &["nodeLabels"])
    }

    fn parse_with(proc_name: &str, v: &Value, settings: &[Setting], shared: &[&str]) -> Result<AlgoConfig> {
        let bad = |m: String| Error::Semantic(format!("{proc_name}: {m}"));
        let empty = BTreeMap::new();
        let map = match v {
            Value::Null => &empty,
            Value::Map(m) => &**m,
            o => return Err(bad(format!("the configuration must be a map, not {}", o.type_name()))),
        };
        let mut cfg = AlgoConfig {
            labels: Vec::new(),
            types: Vec::new(),
            dir: Direction::Outgoing,
            settings: settings.iter().map(|(name, _, default)| (*name, default.clone())).collect(),
        };
        for (key, v) in map {
            match (key.as_str(), v) {
                (_, Value::Null) => {}
                ("nodeLabels", v) if shared.contains(&"nodeLabels") => {
                    cfg.labels = names(key, v).map_err(bad)?;
                    cfg.labels.sort_unstable();
                    cfg.labels.dedup();
                }
                ("relationshipTypes", v) if shared.contains(&"relationshipTypes") => cfg.types = names(key, v).map_err(bad)?,
                ("orientation", Value::String(o)) if shared.contains(&"orientation") => {
                    cfg.dir = match o.to_ascii_uppercase().as_str() {
                        "NATURAL" => Direction::Outgoing,
                        "REVERSE" => Direction::Incoming,
                        "UNDIRECTED" => Direction::Both,
                        _ => return Err(bad(format!("orientation must be NATURAL, REVERSE or UNDIRECTED, not '{o}'"))),
                    }
                }
                ("orientation", o) if shared.contains(&"orientation") => {
                    return Err(bad(format!("`orientation` must be a string, not {}", o.type_name())));
                }
                (key, v) => {
                    let Some((name, ty, _)) = settings.iter().find(|(name, _, _)| *name == key) else {
                        let mut known = shared.to_vec();
                        known.extend(settings.iter().map(|(name, _, _)| *name));
                        return Err(bad(format!("unknown setting `{key}` (known: {})", known.join(", "))));
                    };
                    if !ty.accepts(v) {
                        let what = match ty {
                            ProcedureType::Boolean => "a boolean",
                            ProcedureType::Integer => "an integer",
                            ProcedureType::Float | ProcedureType::Number => "a number",
                            ProcedureType::String => "a string",
                            ProcedureType::List => "a list",
                            t => t.name(),
                        };
                        return Err(bad(format!("`{key}` must be {what}, not {}", v.type_name())));
                    }
                    cfg.settings.insert(name, v.clone());
                }
            }
        }
        Ok(cfg)
    }

    /// The value of setting `key`: the one given, or its default.
    fn get(&self, key: &str) -> &Value {
        self.settings.get(key).unwrap_or(&Value::Null)
    }

    fn int(&self, key: &str) -> i64 {
        self.get(key).as_int().unwrap_or(0)
    }

    fn float(&self, key: &str) -> f64 {
        self.get(key).as_float().unwrap_or(0.0)
    }

    fn flag(&self, key: &str) -> bool {
        self.get(key).as_bool().unwrap_or(false)
    }
}

/// Config key `key`'s names (labels, relationship types): a string or a list of strings.
/// `*`, or a list holding it, is all of them: an empty list.
fn names(key: &str, v: &Value) -> std::result::Result<Vec<String>, String> {
    let items = match v {
        Value::String(_) => std::slice::from_ref(v),
        Value::List(items) => &items[..],
        o => return Err(format!("`{key}` must be a string or a list of strings, not {}", o.type_name())),
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Value::String(s) => out.push(s.to_string()),
            o => return Err(format!("`{key}` holds {}, not a string", o.type_name())),
        }
    }
    if out.iter().any(|s| s == "*") {
        out.clear();
    }
    Ok(out)
}

/// Per node index, the id of its community: the smallest node id in it, or with
/// `consecutive`, 0, 1, 2, … in the order of those smallest ids. `community[i]` is a node
/// index that stands for node `i`'s community, the same for all its members.
fn community_ids(csr: &Csr, community: &[u32], consecutive: bool) -> Vec<i64> {
    // In index order, so in node-id order: the first member seen of a community is its
    // smallest, and communities are first seen in the order of their smallest members.
    let mut id: Vec<Option<i64>> = vec![None; community.len()];
    let mut seen = 0;
    community
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            *id[c as usize].get_or_insert_with(|| {
                seen += 1;
                if consecutive { seen - 1 } else { csr.node_id(i as u32).0 as i64 }
            })
        })
        .collect()
}

/// One row per node of `csr`: the node and `value(index)`.
fn per_node(csr: &Csr, value: impl Fn(usize) -> Value) -> ProcedureRows {
    csr.nodes().iter().enumerate().map(|(i, n)| vec![Value::Node(*n), value(i)]).collect()
}

fn algo_page_rank(ctx: &ProcedureContext<'_>, config: &Value) -> Result<NodeOutput> {
    let cfg = AlgoConfig::parse(
        "algo.pageRank",
        config,
        &[
            ("maxIterations", ProcedureType::Integer, Value::Int(20)),
            ("dampingFactor", ProcedureType::Float, Value::Float(0.85)),
            ("tolerance", ProcedureType::Float, Value::Float(1e-7)),
        ],
    )?;
    let (iterations, damping, tolerance) = (cfg.int("maxIterations"), cfg.float("dampingFactor"), cfg.float("tolerance"));
    if !(1..=1_000_000).contains(&iterations) || !(0.0..1.0).contains(&damping) || tolerance.is_nan() || tolerance < 0.0 {
        return Err(Error::Semantic(
            "algo.pageRank: needs 1 <= maxIterations <= 1000000, 0 <= dampingFactor < 1 and tolerance >= 0".into(),
        ));
    }
    let csr = ctx.subgraph(&cfg.labels)?;
    ctx.check_interrupt()?;
    let types = csr.type_ids(&cfg.types);
    let (scores, ran, converged) = ctx.kernels().page_rank(&csr, &types, cfg.dir, damping, iterations as u32, tolerance);
    ctx.check_interrupt()?;
    let rows = per_node(&csr, |i| Value::Float(scores[i]));
    Ok(NodeOutput::new(rows, move || {
        vec![Value::Int(i64::from(ran)), Value::Bool(converged), modes::value_distribution(&scores)]
    }))
}

/// The output of a component or community algorithm: per node, its id (`ids`, by node
/// index). The summary is the number of ids, the columns of `extra`, and the distribution
/// of their sizes.
fn components(csr: &Csr, ids: Vec<i64>, extra: Vec<Value>) -> NodeOutput {
    let rows = per_node(csr, |i| Value::Int(ids[i]));
    NodeOutput::new(rows, move || community_summary(&ids, extra, Vec::new()))
}

/// `count, before…, after…, distribution` for the community or component ids `ids`.
fn community_summary(ids: &[i64], before: Vec<Value>, after: Vec<Value>) -> Vec<Value> {
    let (count, distribution) = modes::size_distribution(ids);
    let mut row = vec![count];
    row.extend(before);
    row.extend(after);
    row.push(distribution);
    row
}

fn algo_wcc(ctx: &ProcedureContext<'_>, config: &Value) -> Result<NodeOutput> {
    const NAME: &str = "algo.wcc";
    let cfg = AlgoConfig::parse(
        NAME,
        config,
        &[
            ("seedProperty", ProcedureType::String, Value::Null),
            ("consecutiveIds", ProcedureType::Boolean, Value::Bool(false)),
        ],
    )?;
    let (seed, consecutive) = (cfg.get("seedProperty").as_str(), cfg.flag("consecutiveIds"));
    if seed.is_some() && consecutive {
        return Err(Error::Semantic(format!("{NAME}: `consecutiveIds` cannot be combined with `seedProperty`")));
    }
    let csr = ctx.subgraph(&cfg.labels)?;
    ctx.check_interrupt()?;
    let comp = ctx.kernels().wcc(&csr, &csr.type_ids(&cfg.types));
    ctx.check_interrupt()?;
    let ids = match seed {
        Some(key) => {
            let seeds = node_groups(ctx, NAME, "seed", &csr, key)?;
            ctx.check_interrupt()?;
            seeded_component_ids(NAME, &csr, &comp, &seeds)?
        }
        None => community_ids(&csr, &comp, consecutive),
    };
    Ok(components(&csr, ids, Vec::new()))
}

/// Per node index of `csr`, the id of its component under `seeds` (per node index, from
/// [`node_groups`]); `comp` gives each node's component as a node index.
///
/// * Components that share a seed are one component, with the smallest seed in it as id.
/// * A component without a seed has id `s + 1 + v`: `s` the largest seed (-1 if none),
///   `v` its smallest node id.
/// * An id above `i64::MAX` fails the call (`name` names it).
fn seeded_component_ids(name: &str, csr: &Csr, comp: &[u32], seeds: &[Option<u64>]) -> Result<Vec<i64>> {
    fn root(parent: &mut [u32], mut c: u32) -> u32 {
        while parent[c as usize] != c {
            let up = parent[parent[c as usize] as usize];
            parent[c as usize] = up;
            c = up;
        }
        c
    }
    // Join the components that share a seed; the smaller index stays the root.
    let mut parent: Vec<u32> = (0..comp.len() as u32).collect();
    let mut first: HashMap<u64, u32> = HashMap::new();
    for (i, seed) in seeds.iter().enumerate() {
        if let Some(seed) = *seed {
            let other = *first.entry(seed).or_insert(comp[i]);
            let (a, b) = (root(&mut parent, comp[i]), root(&mut parent, other));
            parent[a.max(b) as usize] = a.min(b);
        }
    }
    let roots: Vec<u32> = comp.iter().map(|&c| root(&mut parent, c)).collect();
    // Per root, the smallest seed of its nodes.
    let mut smallest: Vec<Option<u64>> = vec![None; comp.len()];
    for (i, seed) in seeds.iter().enumerate() {
        if let Some(seed) = *seed {
            let s = &mut smallest[roots[i] as usize];
            *s = Some(s.map_or(seed, |s| s.min(seed)));
        }
    }
    let base = seeds.iter().flatten().max().map_or(0, |&s| u128::from(s) + 1);
    // In index order, so the first node seen of a component is its smallest.
    let mut id: Vec<Option<i64>> = vec![None; comp.len()];
    roots
        .iter()
        .enumerate()
        .map(|(i, &r)| {
            if let Some(id) = id[r as usize] {
                return Ok(id);
            }
            let wide = smallest[r as usize].map_or_else(|| base + u128::from(csr.node_id(i as u32).0), u128::from);
            let new = i64::try_from(wide).map_err(|_| {
                Error::Semantic(format!(
                    "{name}: a component without a seed would get id {wide} (the largest seed + 1 + its \
                     smallest node id), which is too large"
                ))
            })?;
            id[r as usize] = Some(new);
            Ok(new)
        })
        .collect()
}

fn algo_scc(ctx: &ProcedureContext<'_>, config: &Value) -> Result<NodeOutput> {
    let consecutive = ("consecutiveIds", ProcedureType::Boolean, Value::Bool(false));
    let cfg = AlgoConfig::parse("algo.scc", config, &[consecutive])?;
    let csr = ctx.subgraph(&cfg.labels)?;
    ctx.check_interrupt()?;
    let comp = ctx.kernels().scc(&csr, &csr.type_ids(&cfg.types), cfg.dir);
    ctx.check_interrupt()?;
    let ids = community_ids(&csr, &comp, cfg.flag("consecutiveIds"));
    Ok(components(&csr, ids, Vec::new()))
}

fn algo_triangles(ctx: &ProcedureContext<'_>, config: &Value) -> Result<NodeOutput> {
    let cfg = AlgoConfig::parse("algo.triangleCount", config, &[])?;
    let csr = ctx.subgraph(&cfg.labels)?;
    ctx.check_interrupt()?;
    let t = ctx.kernels().triangles(&csr, &csr.type_ids(&cfg.types));
    ctx.check_interrupt()?;
    let rows = per_node(&csr, |i| Value::Int(t[i] as i64));
    Ok(NodeOutput::new(rows, move || {
        // Each triangle is counted at its three nodes.
        let global = t.iter().sum::<u64>() / 3;
        vec![Value::Int(global as i64), Value::Int(t.len() as i64)]
    }))
}

fn algo_local_clustering(ctx: &ProcedureContext<'_>, config: &Value) -> Result<NodeOutput> {
    let cfg = AlgoConfig::parse("algo.localClusteringCoefficient", config, &[])?;
    let csr = ctx.subgraph(&cfg.labels)?;
    ctx.check_interrupt()?;
    let types = csr.type_ids(&cfg.types);
    let t = ctx.kernels().triangles(&csr, &types);
    ctx.check_interrupt()?;
    let view = ctx.undirected(&csr, &types, None)?;
    ctx.check_interrupt()?;
    let coefficients: Vec<f64> = (0..csr.node_count())
        .map(|i| {
            // Distinct neighbours in the simple graph: the view's row without a self-loop.
            let row = view.neighbors(i as u32);
            let d = (row.len() - usize::from(row.binary_search(&(i as u32)).is_ok())) as u64;
            // Both integers are exact, so the quotient is rounded once.
            if d < 2 { 0.0 } else { (2 * t[i]) as f64 / (d * (d - 1)) as f64 }
        })
        .collect();
    let rows = per_node(&csr, |i| Value::Float(coefficients[i]));
    Ok(NodeOutput::new(rows, move || {
        let mut sorted = coefficients;
        sorted.sort_unstable_by(f64::total_cmp);
        let average = if sorted.is_empty() { Value::Null } else { Value::Float(modes::mean(&sorted)) };
        vec![average, Value::Int(sorted.len() as i64)]
    }))
}

fn algo_k1_coloring(ctx: &ProcedureContext<'_>, config: &Value) -> Result<NodeOutput> {
    let cfg = AlgoConfig::parse("algo.k1coloring", config, &[("randomSeed", ProcedureType::Integer, Value::Int(0))])?;
    let csr = ctx.subgraph(&cfg.labels)?;
    ctx.check_interrupt()?;
    let view = ctx.undirected(&csr, &csr.type_ids(&cfg.types), None)?;
    ctx.check_interrupt()?;
    // Any integer is a seed: a negative one stands for its two's-complement bits.
    let color = ctx.kernels().k1_coloring(&view, cfg.int("randomSeed") as u64);
    ctx.check_interrupt()?;
    let rows = per_node(&csr, |i| Value::Int(i64::from(color[i])));
    Ok(NodeOutput::new(rows, move || {
        // Greedy colours are 0, 1, 2, … without gaps; the colouring is done in one pass.
        let colors = color.iter().max().map_or(0, |&c| i64::from(c) + 1);
        vec![Value::Int(color.len() as i64), Value::Int(colors), Value::Int(1), Value::Bool(true)]
    }))
}

fn algo_k_core(ctx: &ProcedureContext<'_>, config: &Value) -> Result<NodeOutput> {
    let cfg = AlgoConfig::parse("algo.kcore", config, &[])?;
    let csr = ctx.subgraph(&cfg.labels)?;
    ctx.check_interrupt()?;
    let view = ctx.undirected(&csr, &csr.type_ids(&cfg.types), None)?;
    ctx.check_interrupt()?;
    let core = ctx.kernels().k_core(&view);
    ctx.check_interrupt()?;
    let rows = per_node(&csr, |i| Value::Int(i64::from(core[i])));
    Ok(NodeOutput::new(rows, move || vec![Value::Int(core.iter().max().map_or(0, |&k| i64::from(k)))]))
}

/// The communities `algo.modularity` and `algo.conductance` (`name`) score, with their
/// weights: those of node property `communityProperty` over the undirected view of the
/// chosen nodes and relationship types, weighted by `relationshipWeightProperty` or not.
fn community_weights(ctx: &ProcedureContext<'_>, name: &str, config: &Value) -> Result<CommunityWeights> {
    let cfg = AlgoConfig::parse(
        name,
        config,
        &[
            ("communityProperty", ProcedureType::String, Value::Null),
            ("relationshipWeightProperty", ProcedureType::String, Value::Null),
        ],
    )?;
    let Some(key) = cfg.get("communityProperty").as_str() else {
        return Err(Error::Semantic(format!("{name}: `communityProperty` is required")));
    };
    let csr = ctx.subgraph(&cfg.labels)?;
    ctx.check_interrupt()?;
    let community = node_groups(ctx, name, "community id", &csr, key)?;
    ctx.check_interrupt()?;
    let view = weighted_view(ctx, name, &cfg, &csr)?;
    ctx.check_interrupt()?;
    let weights = CommunityWeights::build(&view, &community, &CpuKernels::new());
    ctx.check_interrupt()?;
    Ok(weights)
}

/// The undirected view of `csr` over the configured relationship types, weighted by
/// `relationshipWeightProperty` or not; a bad weight's error names procedure `name`.
fn weighted_view(ctx: &ProcedureContext<'_>, name: &str, cfg: &AlgoConfig, csr: &Csr) -> Result<Arc<UndirectedGraph>> {
    let weight = cfg.get("relationshipWeightProperty").as_str();
    ctx.undirected(csr, &csr.type_ids(&cfg.types), weight).map_err(|e| match e {
        Error::Type(m) => Error::Type(format!("{name}: {m}")),
        e => e,
    })
}

/// Per node index of `csr`, its group (a community, a seed; `what` names one): its property
/// `key`, an integer. A node without it, with `null` or with a negative integer is in none.
/// Any other value fails.
fn node_groups(ctx: &ProcedureContext<'_>, name: &str, what: &str, csr: &Csr, key: &str) -> Result<Vec<Option<u64>>> {
    let bad = |node: NodeId, v: &Value| {
        Error::Type(format!("{name}: a {what} must be an integer, but `{key}` of node {} is {}", node.0, v.type_name()))
    };
    let column = match ctx.column(csr, key) {
        Ok(column) => column,
        // A value that is not a number: the first one names the node.
        Err(Error::Unsupported(m)) => {
            for &node in csr.nodes() {
                match ctx.store().node_property(node, key)? {
                    None | Some(Value::Null | Value::Int(_) | Value::Float(_)) => {}
                    Some(v) => return Err(bad(node, &v)),
                }
            }
            return Err(Error::Unsupported(m));
        }
        Err(e) => return Err(e),
    };
    (0..csr.node_count() as u32)
        .map(|i| match column.get(i) {
            None => Ok(None),
            Some(Num::Int(c)) => Ok(u64::try_from(c).ok()),
            Some(Num::Float(f)) => Err(bad(csr.node_id(i), &Value::Float(f))),
        })
        .collect()
}

fn algo_label_propagation(ctx: &ProcedureContext<'_>, config: &Value) -> Result<NodeOutput> {
    const NAME: &str = "algo.labelPropagation";
    let cfg = AlgoConfig::parse(
        NAME,
        config,
        &[
            ("relationshipWeightProperty", ProcedureType::String, Value::Null),
            ("seedProperty", ProcedureType::String, Value::Null),
            ("maxIterations", ProcedureType::Integer, Value::Int(10)),
            ("randomSeed", ProcedureType::Integer, Value::Int(0)),
            ("consecutiveIds", ProcedureType::Boolean, Value::Bool(false)),
        ],
    )?;
    let iterations = cfg.int("maxIterations");
    // Any integer is a seed: a negative one stands for its two's-complement bits.
    let seed = cfg.int("randomSeed") as u64;
    if iterations < 1 {
        return Err(Error::Semantic(format!("{NAME}: `maxIterations` must be at least 1, not {iterations}")));
    }
    let csr = ctx.subgraph(&cfg.labels)?;
    ctx.check_interrupt()?;
    let mut labels = seeded_start(ctx, NAME, &cfg, &csr)?;
    let view = weighted_view(ctx, NAME, &cfg, &csr)?;
    ctx.check_interrupt()?;
    let kernels = ctx.kernels();
    let classes = color_classes(&kernels.k1_coloring(&view, 0));
    ctx.check_interrupt()?;
    let (mut ran, mut converged) = (0, false);
    while ran < iterations {
        let changed = kernels.label_propagation_step(&view, &classes, &mut labels, seed);
        ran += 1;
        ctx.check_interrupt()?;
        if changed == 0 {
            converged = true;
            break;
        }
    }
    let ids = community_ids(&csr, &labels, cfg.flag("consecutiveIds"));
    Ok(components(&csr, ids, vec![Value::Int(ran), Value::Bool(converged)]))
}

fn algo_sllpa(ctx: &ProcedureContext<'_>, config: &Value) -> Result<NodeOutput> {
    const NAME: &str = "algo.sllpa";
    let cfg = AlgoConfig::parse(
        NAME,
        config,
        &[
            ("relationshipWeightProperty", ProcedureType::String, Value::Null),
            ("maxIterations", ProcedureType::Integer, Value::Int(20)),
            ("minAssociationStrength", ProcedureType::Float, Value::Float(0.2)),
            ("randomSeed", ProcedureType::Integer, Value::Int(0)),
            ("consecutiveIds", ProcedureType::Boolean, Value::Bool(false)),
        ],
    )?;
    let iterations = cfg.int("maxIterations");
    if !(1..=1_000_000).contains(&iterations) {
        return Err(Error::Semantic(format!("{NAME}: `maxIterations` must be from 1 to 1000000, not {iterations}")));
    }
    let strength = cfg.float("minAssociationStrength");
    if !(0.0..=1.0).contains(&strength) {
        return Err(Error::Semantic(format!("{NAME}: `minAssociationStrength` must be from 0 to 1, not {strength}")));
    }
    // Any integer is a seed: a negative one stands for its two's-complement bits.
    let settings = SllpaSettings {
        max_iterations: iterations as u32,
        min_association_strength: strength,
        random_seed: cfg.int("randomSeed") as u64,
    };
    let csr = ctx.subgraph(&cfg.labels)?;
    ctx.check_interrupt()?;
    let view = weighted_view(ctx, NAME, &cfg, &csr)?;
    ctx.check_interrupt()?;
    let kept = sllpa(&*ctx.kernels(), &view, &settings, &|| ctx.check_interrupt())?;
    let ids = overlapping_ids(&csr, &kept, cfg.flag("consecutiveIds"));
    let rows = per_node(&csr, |i| Value::list(ids[i].iter().map(|&c| Value::Int(c)).collect()));
    Ok(NodeOutput::new(rows, move || {
        let overlapping = ids.iter().filter(|c| c.len() > 1).count() as i64;
        let memberships: Vec<i64> = ids.into_iter().flatten().collect();
        community_summary(&memberships, vec![Value::Int(iterations)], vec![Value::Int(overlapping)])
    }))
}

/// Per node index of `csr`, ascending, the ids of the overlapping communities it is in.
///
/// * `labels`: per node index, the labels it keeps. A label is the index of the node it
///   started at.
/// * A community is the nodes keeping a label; labels kept by the same nodes are one.
/// * Its id is the node id its label started at (the smallest such label's), or with
///   `consecutive` 0, 1, 2, … in that order.
fn overlapping_ids(csr: &Csr, labels: &[Vec<u32>], consecutive: bool) -> Vec<Vec<i64>> {
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); labels.len()];
    for (i, kept) in labels.iter().enumerate() {
        for &l in kept {
            members[l as usize].push(i as u32);
        }
    }
    // In label order, so the first label seen with a set of members is the smallest.
    let mut first: HashMap<&[u32], i64> = HashMap::new();
    let mut seen = 0;
    let id: Vec<Option<i64>> = members
        .iter()
        .enumerate()
        .map(|(l, m)| {
            (!m.is_empty()).then(|| {
                *first.entry(&m[..]).or_insert_with(|| {
                    seen += 1;
                    if consecutive { seen - 1 } else { csr.node_id(l as u32).0 as i64 }
                })
            })
        })
        .collect();
    labels
        .iter()
        .map(|kept| {
            let mut ids: Vec<i64> = kept.iter().filter_map(|&l| id[l as usize]).collect();
            ids.sort_unstable();
            ids.dedup();
            ids
        })
        .collect()
}

/// Per node index of `csr`, the node index standing for its starting community: its own,
/// or with `seedProperty` that of the first node with the same seed ([`node_groups`]).
fn seeded_start(ctx: &ProcedureContext<'_>, name: &str, cfg: &AlgoConfig, csr: &Csr) -> Result<Vec<u32>> {
    let mut start: Vec<u32> = (0..csr.node_count() as u32).collect();
    if let Some(key) = cfg.get("seedProperty").as_str() {
        let mut first: HashMap<u64, u32> = HashMap::new();
        for (i, seed) in node_groups(ctx, name, "seed", csr, key)?.into_iter().enumerate() {
            if let Some(seed) = seed {
                start[i] = *first.entry(seed).or_insert(i as u32);
            }
        }
        ctx.check_interrupt()?;
    }
    Ok(start)
}

/// The configuration of `algo.louvain` or `algo.leiden` (`name`), with `extra` settings
/// after `gamma`, read and checked: Louvain's settings and the flags
/// `includeIntermediateCommunities` and `consecutiveIds`.
fn louvain_config(name: &str, arg: &Value, extra: &[Setting]) -> Result<(AlgoConfig, LouvainSettings, bool, bool)> {
    let mut settings = vec![
        ("relationshipWeightProperty", ProcedureType::String, Value::Null),
        ("seedProperty", ProcedureType::String, Value::Null),
        ("maxLevels", ProcedureType::Integer, Value::Int(10)),
        ("maxIterations", ProcedureType::Integer, Value::Int(10)),
        ("tolerance", ProcedureType::Float, Value::Float(0.0001)),
        ("gamma", ProcedureType::Float, Value::Float(1.0)),
    ];
    settings.extend_from_slice(extra);
    settings.extend([
        ("includeIntermediateCommunities", ProcedureType::Boolean, Value::Bool(false)),
        ("consecutiveIds", ProcedureType::Boolean, Value::Bool(false)),
    ]);
    let cfg = AlgoConfig::parse(name, arg, &settings)?;
    let bad = |m: String| Err(Error::Semantic(format!("{name}: {m}")));
    let (levels, iterations) = (cfg.int("maxLevels"), cfg.int("maxIterations"));
    let (tolerance, gamma) = (cfg.float("tolerance"), cfg.float("gamma"));
    let (intermediate, consecutive) = (cfg.flag("includeIntermediateCommunities"), cfg.flag("consecutiveIds"));
    if levels < 1 {
        return bad(format!("`maxLevels` must be at least 1, not {levels}"));
    }
    if iterations < 1 {
        return bad(format!("`maxIterations` must be at least 1, not {iterations}"));
    }
    if tolerance.is_nan() || tolerance < 0.0 {
        return bad(format!("`tolerance` must be at least 0, not {tolerance}"));
    }
    if !(gamma.is_finite() && gamma > 0.0) {
        return bad(format!("`gamma` must be a finite number above 0, not {gamma}"));
    }
    if intermediate && consecutive {
        return bad("`consecutiveIds` cannot be combined with `includeIntermediateCommunities`".into());
    }
    let settings = LouvainSettings {
        gamma,
        tolerance,
        max_iterations: iterations.min(i64::from(u32::MAX)) as u32,
        max_levels: levels.min(i64::from(u32::MAX)) as u32,
    };
    Ok((cfg, settings, intermediate, consecutive))
}

/// Runs `algo.louvain` or `algo.leiden` (`name`) with `run` over the weighted view and the
/// seeded start: rows `node, communityId, intermediateCommunityIds`, writing
/// `intermediateCommunityIds` if `intermediate`, else `communityId`. The summary is
/// `communityCount, ranLevels, modularity, modularities`, then `nodeCount` if
/// `node_count`, then `didConverge, communityDistribution`.
fn level_rows(
    ctx: &ProcedureContext<'_>,
    name: &str,
    cfg: &AlgoConfig,
    (intermediate, consecutive, node_count): (bool, bool, bool),
    run: impl Fn(&dyn Kernels, &UndirectedGraph, &[u32]) -> Result<Levels>,
) -> Result<NodeOutput> {
    let csr = ctx.subgraph(&cfg.labels)?;
    ctx.check_interrupt()?;
    let start = seeded_start(ctx, name, cfg, &csr)?;
    let view = weighted_view(ctx, name, cfg, &csr)?;
    ctx.check_interrupt()?;
    let result = run(&*ctx.kernels(), &view, &start)?;
    let ids = community_ids(&csr, result.communities(), consecutive);
    let levels: Vec<Vec<i64>> =
        if intermediate { result.levels.iter().map(|l| community_ids(&csr, l, false)).collect() } else { Vec::new() };
    let rows = csr
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let list = if intermediate { Value::list(levels.iter().map(|l| Value::Int(l[i])).collect()) } else { Value::Null };
            vec![Value::Node(*n), Value::Int(ids[i]), list]
        })
        .collect();
    let summary = move || {
        let mut before = vec![
            Value::Int(result.levels.len() as i64),
            Value::Float(result.modularity()),
            Value::list(result.modularities.iter().map(|&q| Value::Float(q)).collect()),
        ];
        if node_count {
            before.push(Value::Int(ids.len() as i64));
        }
        community_summary(&ids, before, vec![Value::Bool(result.converged)])
    };
    Ok(NodeOutput { rows, write: if intermediate { 2 } else { 1 }, summary: Box::new(summary) })
}

fn algo_louvain(ctx: &ProcedureContext<'_>, config: &Value) -> Result<NodeOutput> {
    const NAME: &str = "algo.louvain";
    let (cfg, settings, intermediate, consecutive) = louvain_config(NAME, config, &[])?;
    level_rows(ctx, NAME, &cfg, (intermediate, consecutive, false), |kernels, view, start| {
        louvain(kernels, view, start, &settings, &|| ctx.check_interrupt())
    })
}

fn algo_leiden(ctx: &ProcedureContext<'_>, config: &Value) -> Result<NodeOutput> {
    const NAME: &str = "algo.leiden";
    let extra =
        [("theta", ProcedureType::Float, Value::Float(0.01)), ("randomSeed", ProcedureType::Integer, Value::Int(0))];
    let (cfg, louvain, intermediate, consecutive) = louvain_config(NAME, config, &extra)?;
    let (theta, seed) = (cfg.float("theta"), cfg.int("randomSeed"));
    if !(theta.is_finite() && theta > 0.0) {
        return Err(Error::Semantic(format!("{NAME}: `theta` must be a finite number above 0, not {theta}")));
    }
    if seed < 0 {
        return Err(Error::Semantic(format!("{NAME}: `randomSeed` must be at least 0, not {seed}")));
    }
    let settings = LeidenSettings { louvain, theta, random_seed: seed as u64 };
    level_rows(ctx, NAME, &cfg, (intermediate, consecutive, true), |kernels, view, start| {
        leiden(kernels, view, start, &settings, &|| ctx.check_interrupt())
    })
}

fn algo_modularity(ctx: &ProcedureContext<'_>, args: &[Value]) -> Result<ProcedureRows> {
    let c = community_weights(ctx, "algo.modularity", &args[0])?;
    let rows = c.ids().iter().zip(c.modularity());
    Ok(rows.map(|(&id, q)| vec![Value::Int(id as i64), Value::Float(q)]).collect())
}

fn algo_conductance(ctx: &ProcedureContext<'_>, args: &[Value]) -> Result<ProcedureRows> {
    let c = community_weights(ctx, "algo.conductance", &args[0])?;
    let rows = c.ids().iter().zip(c.conductance());
    Ok(rows.map(|(&id, x)| vec![Value::Int(id as i64), x.map_or(Value::Null, Value::Float)]).collect())
}

fn algo_bfs(ctx: &ProcedureContext<'_>, args: &[Value]) -> Result<ProcedureRows> {
    let cfg = AlgoConfig::parse("algo.bfs", &args[1], &[("maxDepth", ProcedureType::Integer, Value::Int(-1))])?;
    let csr = ctx.subgraph(&cfg.labels)?;
    let mut sources = Vec::new();
    let mut add = |v: &Value| -> Result<()> {
        match v {
            Value::Node(n) => {
                // Nodes outside the subgraph (or deleted) are not sources.
                sources.extend(csr.node_index(*n));
                Ok(())
            }
            Value::Null => Ok(()),
            o => Err(Error::Type(format!("algo.bfs: sourceNode must be a node or a list of nodes, not {}", o.type_name()))),
        }
    };
    match &args[0] {
        Value::List(items) => items.iter().try_for_each(&mut add)?,
        v => add(v)?,
    }
    let max = match cfg.int("maxDepth") {
        d if d < 0 => u32::MAX - 1,
        d => d.min(i64::from(u32::MAX - 1)) as u32,
    };
    ctx.check_interrupt()?;
    let depth = ctx.kernels().bfs(&csr, &sources, cfg.dir, &csr.type_ids(&cfg.types), max);
    ctx.check_interrupt()?;
    let mut reached: Vec<(u32, NodeId)> = depth
        .iter()
        .enumerate()
        .filter(|(_, d)| **d != u32::MAX)
        .map(|(i, d)| (*d, csr.node_id(i as u32)))
        .collect();
    reached.sort_unstable();
    Ok(reached.into_iter().map(|(d, n)| vec![Value::Node(n), Value::Int(i64::from(d))]).collect())
}

fn strings(items: impl IntoIterator<Item = String>) -> Value {
    Value::list(items.into_iter().map(Value::from).collect())
}

const NONE: [&str; 0] = [];

type Builtin = fn(&ProcedureContext<'_>, &[Value]) -> Result<ProcedureRows>;

fn register_builtins(p: &mut Procedures) {
    let mut add = |sig: ProcedureSignature, f: Builtin| {
        p.register(sig, f).expect("built-in procedures are valid");
    };
    add(
        ProcedureSignature::new("db.labels", NONE, ["label"])
            .description("The labels of the nodes in the graph."),
        |ctx, _| {
            let s = ctx.store();
            let mut labels: Vec<String> = s.labels().into_iter().filter(|l| s.label_count(l) > 0).collect();
            labels.sort();
            Ok(labels.into_iter().map(|l| vec![Value::string(l)]).collect())
        },
    );
    add(
        ProcedureSignature::new("db.relationshipTypes", NONE, ["relationshipType"])
            .description("The types of the relationships in the graph."),
        |ctx, _| {
            let s = ctx.store();
            let mut types: Vec<String> = s
                .relationship_types()
                .into_iter()
                .filter(|t| s.relationship_type_count(t) > 0)
                .collect();
            types.sort();
            Ok(types.into_iter().map(|t| vec![Value::string(t)]).collect())
        },
    );
    add(
        ProcedureSignature::new("db.propertyKeys", NONE, ["propertyKey"])
            .description("The property keys used in the graph."),
        |ctx, _| {
            let mut keys = ctx.store().property_keys();
            keys.sort();
            keys.dedup();
            Ok(keys.into_iter().map(|k| vec![Value::string(k)]).collect())
        },
    );
    for (name, outputs, what, body) in [
        (
            "db.schema.nodeTypeProperties",
            &["nodeType", "nodeLabels", "propertyName", "propertyTypes", "mandatory"][..],
            "The properties of each combination of node labels, with their types and whether every node has them.",
            crate::schema::node_type_properties as Builtin,
        ),
        (
            "db.schema.relTypeProperties",
            &["relType", "propertyName", "propertyTypes", "mandatory"][..],
            "The properties of each relationship type, with their types and whether every relationship has them.",
            crate::schema::rel_type_properties,
        ),
        (
            "db.schema.visualization",
            &["nodes", "relationships"][..],
            "The labels (maps of name and count) and which relationship types connect them (maps of type, start, end).",
            crate::schema::visualization,
        ),
    ] {
        let what = format!("{what} Learnt from a sample; config: sampleSize (1000 per label or type; -1: all).");
        add(
            ProcedureSignature::new(name, NONE, outputs.iter().copied())
                .optional("config", Value::Null)
                .input_types([ProcedureType::Map])
                .description(&what),
            body,
        );
    }
    add(
        ProcedureSignature::new(
            "db.indexes",
            NONE,
            ["name", "entityType", "labelOrType", "properties", "type", "options"],
        )
        .description("The property, vector and full-text indexes (as SHOW INDEXES)."),
        |ctx, _| Ok(ctx.store().indexes().into_iter().map(crate::vector::index_row).collect()),
    );
    add(
        ProcedureSignature::new("db.index.vector.queryNodes", ["indexName", "numberOfNearestNeighbours", "query"], ["node", "score"])
            .description("The nodes of a vector index most similar to a vector, best first, with their scores."),
        |ctx, args| crate::vector::query_index(ctx, graphbuff_core::IndexEntity::Node, args),
    );
    add(
        ProcedureSignature::new(
            "db.index.vector.queryRelationships",
            ["indexName", "numberOfNearestNeighbours", "query"],
            ["relationship", "score"],
        )
        .description("The relationships of a vector index most similar to a vector, best first, with their scores."),
        |ctx, args| crate::vector::query_index(ctx, graphbuff_core::IndexEntity::Relationship, args),
    );
    add(
        ProcedureSignature::new("vector.embedBatch", ["texts"], ["index", "text", "vector"])
            .optional("model", Value::Null)
            .optional("options", Value::Null)
            .input_types([ProcedureType::List, ProcedureType::String, ProcedureType::Map])
            .description("Embeds a list of texts in one pass: one row per text, in order, with its vector (null for a null text)."),
        crate::embed::embed_batch,
    );
    add(
        ProcedureSignature::new("vector.chunk", ["text"], ["index", "text", "start", "length", "tokens"])
            .optional("model", Value::Null)
            .optional("options", Value::Null)
            .input_types([ProcedureType::String, ProcedureType::String, ProcedureType::Map])
            .description(
                "Splits a text into chunks that fit an embedding model, cut at paragraphs, sentences or words: \
                 one row per chunk with its character offset and length and its tokens.",
            ),
        crate::embed::chunk,
    );
    add(
        ProcedureSignature::new("vector.embedChunks", ["text"], ["index", "text", "start", "length", "tokens", "vector"])
            .optional("model", Value::Null)
            .optional("options", Value::Null)
            .input_types([ProcedureType::String, ProcedureType::String, ProcedureType::Map])
            .description("Splits a text into chunks as vector.chunk does and embeds them: one row per chunk, with its vector."),
        crate::embed::embed_chunks,
    );
    add(
        ProcedureSignature::new("vector.models", NONE, ["name", "dimensions", "maxTokens", "loaded", "matryoshka", "sparse", "multiVector"])
            .description("The installed embedding models."),
        crate::embed::models,
    );
    add(
        ProcedureSignature::new("db.create.setNodeVectorProperty", ["node", "key", "vector"], NONE)
            .input_types([ProcedureType::Node, ProcedureType::String, ProcedureType::List])
            .writes()
            .description("Sets a property of a node to a vector (a list of numbers, checked and stored as floats)."),
        |ctx, args| crate::vector::set_vector_property(ctx, graphbuff_core::IndexEntity::Node, args),
    );
    add(
        ProcedureSignature::new("db.create.setRelationshipVectorProperty", ["relationship", "key", "vector"], NONE)
            .input_types([ProcedureType::Relationship, ProcedureType::String, ProcedureType::List])
            .writes()
            .description("Sets a property of a relationship to a vector (a list of numbers, checked and stored as floats)."),
        |ctx, args| crate::vector::set_vector_property(ctx, graphbuff_core::IndexEntity::Relationship, args),
    );
    add(
        ProcedureSignature::new("ts.append", ["entity", "key", "points"], ["added", "replaced"])
            .optional("options", Value::Null)
            .input_types([ProcedureType::Any, ProcedureType::String, ProcedureType::Any, ProcedureType::Map])
            .writes()
            .description(
                "Adds points to the time series in a property of a node or relationship, or makes one: a series, rows, \
                 or lists by column. Counts the points at new times and at times that it had.",
            ),
        crate::functions::append,
    );
    add(
        ProcedureSignature::new("ts.createRollup", ["label", "key", "target", "period"], ["created"])
            .optional("options", Value::Null)
            .input_types([
                ProcedureType::String,
                ProcedureType::String,
                ProcedureType::String,
                ProcedureType::Any,
                ProcedureType::Map,
            ])
            .writes()
            .description(
                "Keeps in property target of all nodes with a label what ts.resample makes of the time series in \
                 property key, whenever that changes. The options agg, timezone, offset, label and closed are those of \
                 ts.resample. Yields false if there is the same rollup already.",
            ),
        crate::functions::create_rollup,
    );
    add(
        ProcedureSignature::new("ts.dropRollup", ["label", "target"], ["dropped"])
            .optional("options", Value::Null)
            .input_types([ProcedureType::String, ProcedureType::String, ProcedureType::Map])
            .writes()
            .description(
                "Drops a rollup and the series that it keeps, or with the option keep: true leaves them as they are. \
                 Yields false if there is none.",
            ),
        crate::functions::drop_rollup,
    );
    add(
        ProcedureSignature::new("ts.rollups", NONE, ["label", "key", "target", "period", "options"])
            .description("The rollups that ts.createRollup made."),
        crate::functions::list_rollups,
    );
    add(
        ProcedureSignature::new("ts.deleteRange", ["entity", "key", "from", "to"], ["removed"])
            .optional("options", Value::Null)
            .input_types([ProcedureType::Any, ProcedureType::String, ProcedureType::Any, ProcedureType::Any, ProcedureType::Map])
            .writes()
            .description(
                "Removes the points from a time on and before another from the time series in a property of a node or \
                 relationship, and counts them; null leaves a side open.",
            ),
        crate::functions::delete_range,
    );
    add(
        ProcedureSignature::new("db.index.fulltext.queryNodes", ["indexName", "queryString"], ["node", "score"])
            .optional("options", Value::map(BTreeMap::new()))
            .description("The nodes of a full-text index matching a query (Lucene syntax), best first, with their scores."),
        |ctx, args| crate::fulltext::query_index(ctx, graphbuff_core::IndexEntity::Node, args),
    );
    add(
        ProcedureSignature::new("db.index.fulltext.queryRelationships", ["indexName", "queryString"], ["relationship", "score"])
            .optional("options", Value::map(BTreeMap::new()))
            .description(
                "The relationships of a full-text index matching a query (Lucene syntax), best first, with their scores.",
            ),
        |ctx, args| crate::fulltext::query_index(ctx, graphbuff_core::IndexEntity::Relationship, args),
    );
    add(
        ProcedureSignature::new("db.index.fulltext.listAvailableAnalyzers", NONE, ["analyzer", "description", "stopwords"])
            .description("The analyzers a full-text index can use."),
        |_, _| Ok(crate::fulltext::list_analyzers()),
    );
    add(
        ProcedureSignature::new("db.index.fulltext.awaitEventuallyConsistentIndexRefresh", NONE, NONE)
            .description("Returns at once: full-text indexes are up to date when a transaction commits."),
        |_, _| Ok(Vec::new()),
    );
    add(
        ProcedureSignature::new("db.constraints", NONE, crate::exec::CONSTRAINT_COLUMNS)
            .description("The constraints (as SHOW CONSTRAINTS)."),
        |ctx, _| Ok(ctx.store().constraints().into_iter().map(crate::exec::constraint_row).collect()),
    );
    add(
        ProcedureSignature::new("db.awaitIndexes", NONE, NONE)
            .optional("timeOutSeconds", 300i64)
            .description("Waits for indexes to come online; they always are, so it returns at once."),
        |_, _| Ok(Vec::new()),
    );
    add(
        ProcedureSignature::new("dbms.procedures", NONE, ["name", "signature", "description", "mode"])
            .description("The procedures that CALL can run (as SHOW PROCEDURES)."),
        |ctx, _| Ok(ctx.procedures().listing()),
    );
    add(
        ProcedureSignature::new("dbms.functions", NONE, crate::catalog::FUNCTION_COLUMNS)
            .description("The built-in functions (as SHOW FUNCTIONS)."),
        |_, _| Ok(crate::catalog::function_rows()),
    );
    let config = || Value::map(BTreeMap::new());
    add(
        ProcedureSignature::new("algo.modularity", NONE, ["communityId", "modularity"])
            .optional("config", config())
            .description(
                "Modularity of the communities a node property assigns, as an undirected graph: one row per \
                 community id, ascending, with its share L/m - (d/2m)^2 (L: the weight inside it, d: its nodes' \
                 weighted degrees, m: the total weight); the rows add up to the total. Config: communityProperty \
                 (required; integer ids, a negative one meaning none), relationshipWeightProperty, nodeLabels, \
                 relationshipTypes.",
            ),
        algo_modularity,
    );
    add(
        ProcedureSignature::new("algo.conductance", NONE, ["community", "conductance"])
            .optional("config", config())
            .description(
                "Conductance of the communities a node property assigns, as an undirected graph: one row per \
                 community id, ascending, with the share of its nodes' weighted degrees that leaves it (null if \
                 they sum to 0). Config: communityProperty (required; integer ids, a negative one meaning none), \
                 relationshipWeightProperty, nodeLabels, relationshipTypes.",
            ),
        algo_conductance,
    );
    add(
        ProcedureSignature::new("algo.bfs", ["sourceNode"], ["node", "depth"])
            .optional("config", config())
            .description(
                "Breadth-first search from a node (or list of nodes): every node reached, with its hop \
                 distance, nearest first. Config: nodeLabels, relationshipTypes, orientation, maxDepth \
                 (-1: no limit).",
            ),
        algo_bfs,
    );
    add(
        ProcedureSignature::new("dbms.components", NONE, ["name", "versions", "edition"])
            .description("The database product and its version."),
        |_, _| {
            Ok(vec![vec![
                Value::String("graphbuff".into()),
                strings([env!("CARGO_PKG_VERSION").to_string()]),
                Value::String("community".into()),
            ]])
        },
    );
    modes::register(
        p,
        NodeAlgorithm {
            name: "algo.pageRank",
            columns: &["score"],
            summary: &["ranIterations", "didConverge", "centralityDistribution"],
            writes: "its score",
            description: "PageRank of every node (Neo4j GDS formula). Config: nodeLabels, relationshipTypes, \
                orientation, maxIterations (20), dampingFactor (0.85), tolerance (1e-7).",
            run: algo_page_rank,
        },
    );
    modes::register(
        p,
        NodeAlgorithm {
            name: "algo.wcc",
            columns: &["componentId"],
            summary: &["componentCount", "componentDistribution"],
            writes: "its componentId",
            description: "Weakly connected components: per node, the id of the smallest node in its component, \
                or with consecutiveIds 0, 1, 2, … in that order. With seedProperty, a component takes the \
                smallest integer seed of its nodes, and one without a seed the largest seed + 1 + its smallest \
                node id. Config: nodeLabels, relationshipTypes, seedProperty, consecutiveIds (false; not with \
                seedProperty).",
            run: algo_wcc,
        },
    );
    modes::register(
        p,
        NodeAlgorithm {
            name: "algo.scc",
            columns: &["componentId"],
            summary: &["componentCount", "componentDistribution"],
            writes: "its componentId",
            description: "Strongly connected components: per node, the id of the smallest node in its component, \
                or with consecutiveIds 0, 1, 2, … in that order. NATURAL and REVERSE give the same \
                components, UNDIRECTED the weakly connected ones. Config: nodeLabels, relationshipTypes, \
                orientation, consecutiveIds (false).",
            run: algo_scc,
        },
    );
    modes::register(
        p,
        NodeAlgorithm {
            name: "algo.triangleCount",
            columns: &["triangleCount"],
            summary: &["globalTriangleCount", "nodeCount"],
            writes: "its triangleCount",
            description: "Triangles through each node, as an undirected simple graph. Config: nodeLabels, \
                relationshipTypes.",
            run: algo_triangles,
        },
    );
    modes::register(
        p,
        NodeAlgorithm {
            name: "algo.localClusteringCoefficient",
            columns: &["localClusteringCoefficient"],
            summary: &["averageClusteringCoefficient", "nodeCount"],
            writes: "its localClusteringCoefficient",
            description: "Local clustering coefficient of each node, as an undirected simple graph: 2T / (d(d-1)), T the \
                triangles through it and d its neighbours; 0 if d < 2. Config: nodeLabels, relationshipTypes.",
            run: algo_local_clustering,
        },
    );
    modes::register(
        p,
        NodeAlgorithm {
            name: "algo.k1coloring",
            columns: &["color"],
            summary: &["nodeCount", "colorCount", "ranIterations", "didConverge"],
            writes: "its color",
            description: "Distance-1 colouring, as an undirected simple graph: per node, a colour 0, 1, 2, … that no \
                neighbour has. Nodes take the smallest free colour by degree, highest first, ties broken by a \
                random draw, then by node id. Config: nodeLabels, relationshipTypes, randomSeed (0).",
            run: algo_k1_coloring,
        },
    );
    modes::register(
        p,
        NodeAlgorithm {
            name: "algo.kcore",
            columns: &["coreValue"],
            summary: &["degeneracy"],
            writes: "its coreValue",
            description: "Core value of each node, as an undirected simple graph: the largest k such that the node is in \
                the k-core, the largest subgraph in which every node has at least k neighbours; 0 for a node \
                without neighbours. Config: nodeLabels, relationshipTypes.",
            run: algo_k_core,
        },
    );
    modes::register(
        p,
        NodeAlgorithm {
            name: "algo.labelPropagation",
            columns: &["communityId"],
            summary: &["communityCount", "ranIterations", "didConverge", "communityDistribution"],
            writes: "its communityId",
            description: "Label propagation communities, as an undirected weighted graph: every node starts with a \
                label of its own (or one per seed), then the colour classes of a distance-1 colouring take \
                in turn the label with the most relationship weight among their neighbours (on a tie their \
                own if tied, else the tied label ranked highest for the node by a draw from randomSeed), \
                until nothing changes. communityId: the smallest node id in the community, or with \
                consecutiveIds 0, 1, 2, … in that order. Config: nodeLabels, relationshipTypes, \
                relationshipWeightProperty, seedProperty, maxIterations (10), randomSeed (0), \
                consecutiveIds (false).",
            run: algo_label_propagation,
        },
    );
    modes::register(
        p,
        NodeAlgorithm {
            name: "algo.sllpa",
            columns: &["communityIds"],
            summary: &["communityCount", "ranIterations", "overlappingNodeCount", "communityDistribution"],
            writes: "the list of its communityIds",
            description: "Overlapping communities by speaker-listener label propagation, as an undirected weighted \
                graph: every node remembers its own label; in each iteration every neighbour speaks a label \
                drawn from its memory, and the node remembers the label heard with the most relationship \
                weight (a tie drawn); draws come from randomSeed, per node and iteration. A node keeps the \
                labels of at least minAssociationStrength of its memory (at least its most frequent one). \
                communityIds: per community, the id of the node its label started at, or with \
                consecutiveIds 0, 1, 2, … in that order; ascending. Config: nodeLabels, relationshipTypes, \
                relationshipWeightProperty, maxIterations (20), minAssociationStrength (0.2), randomSeed \
                (0), consecutiveIds (false).",
            run: algo_sllpa,
        },
    );
    modes::register(
        p,
        NodeAlgorithm {
            name: "algo.louvain",
            columns: &["communityId", "intermediateCommunityIds"],
            summary: &["communityCount", "ranLevels", "modularity", "modularities", "didConverge", "communityDistribution"],
            writes: "its communityId, or with includeIntermediateCommunities its intermediateCommunityIds",
            description: "Louvain communities, as an undirected weighted graph: every node starts alone (or with the \
                nodes of its seed); nodes in node-id order join the neighbouring community of largest \
                modularity gain (on a tie the smallest) while a pass gains at least tolerance, then the \
                communities become the nodes of the next level, until a level merges nothing. communityId: \
                the smallest node id in the community, or with consecutiveIds 0, 1, 2, … in that order; \
                intermediateCommunityIds: the communityId after each level, or null. Config: nodeLabels, \
                relationshipTypes, relationshipWeightProperty, seedProperty, maxLevels (10), maxIterations \
                (10), tolerance (0.0001), gamma (1.0), includeIntermediateCommunities (false), \
                consecutiveIds (false).",
            run: algo_louvain,
        },
    );
    modes::register(
        p,
        NodeAlgorithm {
            name: "algo.leiden",
            columns: &["communityId", "intermediateCommunityIds"],
            summary: &["communityCount", "ranLevels", "modularity", "modularities", "nodeCount", "didConverge", "communityDistribution"],
            writes: "its communityId, or with includeIntermediateCommunities its intermediateCommunityIds",
            description: "Leiden communities, as an undirected weighted graph: each level moves nodes as algo.louvain \
                does, then splits each community into refined ones (nodes in node-id order, while alone and \
                well connected, join a well-connected refined community of their community with gain at \
                least 0, drawn with probability exp(gain / theta)), then the refined communities become the \
                nodes of the next level, starting together by community, until a level merges nothing. \
                Every community is connected. communityId and intermediateCommunityIds as for algo.louvain. \
                Config: nodeLabels, relationshipTypes, relationshipWeightProperty, seedProperty, maxLevels \
                (10), maxIterations (10), tolerance (0.0001), gamma (1.0), theta (0.01), randomSeed (0), \
                includeIntermediateCommunities (false), consecutiveIds (false).",
            run: algo_leiden,
        },
    );
    modes::register(
        p,
        NodeAlgorithm {
            name: "algo.kmeans",
            columns: &["communityId", "distanceFromCentroid", "silhouette"],
            summary: &["communityDistribution", "centroids", "averageDistanceToCentroid", "averageSilhouette"],
            writes: "its communityId",
            description: "k-means clusters of the nodes' vectors in nodeProperty (required; lists of numbers of one \
                dimension): k centroids from a uniform or k-means++ sample (or seedCentroids), then Lloyd \
                iterations until at most deltaThreshold of the nodes change cluster; the restart of smallest \
                total distance wins. communityId: the smallest node id in the cluster, or with consecutiveIds \
                0, 1, 2, … in that order; distanceFromCentroid: Euclidean, or 1 - cosine; silhouette: with \
                computeSilhouette, else null. Config: nodeLabels, nodeProperty, k (10), maxIterations (10), \
                deltaThreshold (0.05), numberOfRestarts (1), initialSampler ('uniform'), seedCentroids, \
                similarity ('EUCLIDEAN' or 'COSINE'), computeSilhouette (false), randomSeed (0), \
                consecutiveIds (false).",
            run: kmeans::algo_kmeans,
        },
    );
    modes::register(
        p,
        NodeAlgorithm {
            name: "algo.hdbscan",
            columns: &["label"],
            summary: &["nodeCount", "numberOfClusters", "numberOfNoisePoints", "clusterDistribution"],
            writes: "its label",
            description: "HDBSCAN clusters of the nodes' vectors in nodeProperty (required; lists of numbers of one \
                dimension): core distances to the samples-th nearest other node, a minimum spanning tree of the \
                mutual-reachability distances, its single-linkage hierarchy condensed to clusters of at least \
                minClusterSize nodes, and the clusters of most stability (excess of mass). label: the smallest \
                node id in the cluster, or with consecutiveIds 0, 1, 2, … in that order; -1 for noise. \
                Distance: Euclidean, or 1 - cosine. Config: nodeLabels, nodeProperty, minClusterSize (5), \
                samples (10), similarity ('EUCLIDEAN' or 'COSINE'), consecutiveIds (false).",
            run: hdbscan::algo_hdbscan,
        },
    );
    knn::register(p);
    correlate::register(p);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn algorithm_settings_are_typed() {
        let settings = [
            ("seed", ProcedureType::Integer, Value::Null),
            ("weight", ProcedureType::String, Value::Null),
            ("centroids", ProcedureType::List, Value::list(Vec::new())),
            ("intermediate", ProcedureType::Boolean, Value::Bool(false)),
            ("tolerance", ProcedureType::Float, Value::Float(0.5)),
        ];
        let parse = |entries: &[(&str, Value)]| {
            let map = entries.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
            AlgoConfig::parse("algo.x", &Value::map(map), &settings)
        };
        let defaults = parse(&[("weight", Value::Null)]).unwrap();
        assert_eq!((defaults.get("seed"), defaults.get("weight"), defaults.get("centroids")), (&Value::Null, &Value::Null, &Value::list(Vec::new())));
        assert_eq!((defaults.flag("intermediate"), defaults.float("tolerance")), (false, 0.5));
        let labels = Value::list(vec!["B".into(), "A".into(), "B".into()]);
        let cfg = parse(&[
            ("seed", Value::Int(7)),
            ("weight", "w".into()),
            ("centroids", Value::list(vec![Value::Int(1)])),
            ("intermediate", Value::Bool(true)),
            ("tolerance", Value::Int(1)),
            ("nodeLabels", labels),
        ])
        .unwrap();
        assert_eq!((cfg.int("seed"), cfg.get("weight").as_str(), cfg.flag("intermediate"), cfg.float("tolerance")), (7, Some("w"), true, 1.0));
        assert_eq!(cfg.get("centroids"), &Value::list(vec![Value::Int(1)]));
        assert_eq!(cfg.labels, ["A", "B"]);
        for (key, v, msg) in [
            ("seed", Value::Float(1.0), "`seed` must be an integer, not FLOAT"),
            ("weight", Value::Int(1), "`weight` must be a string, not INTEGER"),
            ("centroids", "c".into(), "`centroids` must be a list, not STRING"),
            ("intermediate", "yes".into(), "`intermediate` must be a boolean, not STRING"),
            ("tolerance", Value::Bool(true), "`tolerance` must be a number, not BOOLEAN"),
            ("nodeLabels", Value::Int(1), "`nodeLabels` must be a string or a list of strings, not INTEGER"),
            ("nodeLabels", Value::list(vec!["*".into(), Value::Null]), "`nodeLabels` holds NULL, not a string"),
            (
                "colour",
                Value::Int(1),
                "unknown setting `colour` (known: nodeLabels, relationshipTypes, orientation, seed, weight, centroids, \
                 intermediate, tolerance)",
            ),
        ] {
            match parse(&[(key, v)]) {
                Err(Error::Semantic(m)) => assert_eq!(m, format!("algo.x: {msg}")),
                Err(e) => panic!("{key}: {e}"),
                Ok(_) => panic!("{key}: no error"),
            }
        }
    }
}

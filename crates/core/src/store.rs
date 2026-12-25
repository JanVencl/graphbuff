use std::collections::BTreeMap;
use std::ops::Bound;
use std::sync::Arc;

use crate::series::append::{appended, cut, part};
use crate::{Error, NodeId, RelId, Result, Series, Tz, Value};

mod changes;
mod constraint;
mod index;

pub(crate) use changes::ChangeLog;
pub use changes::Changes;
pub use constraint::{ConstraintDef, ConstraintKind, PropertyType};
pub use index::{
    Analyzer, CompressionConfig, HnswConfig, IndexDef, IndexEntity, IndexKind, MAX_INDEX_PROPERTIES,
    MAX_VECTOR_DIMENSIONS, VectorSimilarity,
};

/// A hash of index definitions, for [`GraphStore::index_fingerprint`].
pub(crate) fn fingerprint<'a>(defs: impl Iterator<Item = &'a IndexDef>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::hash::DefaultHasher::new();
    for d in defs {
        d.hash(&mut h);
    }
    h.finish()
}

/// Direction of a relationship relative to a node.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Direction {
    Outgoing,
    Incoming,
    Both,
}

impl Direction {
    pub fn reverse(self) -> Direction {
        match self {
            Direction::Outgoing => Direction::Incoming,
            Direction::Incoming => Direction::Outgoing,
            Direction::Both => Direction::Both,
        }
    }
}

/// A node or a relationship, by its id.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Entity {
    Node(NodeId),
    Relationship(RelId),
}

impl Entity {
    /// Names property `key` of the entity in an error.
    pub(crate) fn property(self, key: &str) -> String {
        match self {
            Entity::Node(id) => format!("property `{key}` of node {id}"),
            Entity::Relationship(id) => format!("property `{key}` of relationship {id}"),
        }
    }
}

/// A property as [`GraphStore::outlines`] gives it.
#[derive(Clone, Debug, PartialEq)]
pub enum Outline {
    /// Any value but a series.
    Value(Value),
    Series(SeriesOutline),
}

/// What a series is, without its points.
#[derive(Clone, Debug, PartialEq)]
pub struct SeriesOutline {
    /// The names of its columns, in order.
    pub names: Arc<[Arc<str>]>,
    pub zone: Option<Tz>,
    pub points: usize,
    /// The times of the first and last point, in nanoseconds since 1970 in UTC.
    pub ends: Option<(i64, i64)>,
}

impl From<Value> for Outline {
    fn from(value: Value) -> Outline {
        match value {
            Value::Series(s) => Outline::Series(SeriesOutline {
                names: s.names().into(),
                zone: s.zone(),
                points: s.len(),
                ends: s.first_time().zip(s.last_time()),
            }),
            value => Outline::Value(value),
        }
    }
}

/// What [`GraphStore::append_series`] did, in points.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Appended {
    /// Points at times that the series did not have.
    pub added: usize,
    /// Points at times that it had already, also where they have only gaps.
    pub replaced: usize,
}

impl Appended {
    /// Of `points` points added to a series that then has `after` instead of `before`.
    pub(crate) fn of(points: usize, before: usize, after: usize) -> Appended {
        let added = after - before;
        Appended {
            added,
            replaced: points - added,
        }
    }
}

/// One step of an expansion: a relationship and the node on its other end.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Expansion {
    pub rel: RelId,
    pub other: NodeId,
}

/// One relationship of [`GraphStore::relationship_records`]: its id, its ends, and its type
/// as an index into the type names returned with the scan.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RelRecord {
    pub rel: RelId,
    pub start: NodeId,
    pub end: NodeId,
    pub rel_type: u32,
}

/// The last points of a series, as [`GraphStore::series_excerpt`] gives them.
pub(crate) fn excerpt(value: Value) -> Option<Arc<Series>> {
    const POINTS: usize = 1000;
    let Value::Series(s) = value else { return None };
    match s.len() {
        ..=POINTS => Some(s),
        len => Some(Arc::new(s.slice(len - POINTS..len))),
    }
}

/// The storage abstraction the query engine executes against.
///
/// Implementations: [`crate::MemoryGraph`], [`crate::HybridGraph`] and
/// [`crate::PersistentGraph`]. GPU-backed stores would implement the same trait,
/// so the Cypher layer stays unchanged.
///
/// Names (labels, relationship types, property keys) cross this boundary as strings;
/// implementations are free to intern them internally.
///
/// ## Reads
/// Reads of entities, scans and traversals return `Result`, because a disk-backed store
/// may fail to read a page (an I/O error or a corrupt file). In-memory stores always
/// return `Ok`. The catalog methods (`node_count`, `labels`, `label_count`, `indexes`, …)
/// are infallible: every store answers them from metadata it keeps in memory.
///
/// Reading an entity that does not exist is not an error: it yields `false`, `None` or
/// an empty collection.
///
/// ## Transactions
/// The engine calls [`begin`](GraphStore::begin) before a query that writes and then
/// exactly one of [`commit`](GraphStore::commit) or [`rollback`](GraphStore::rollback).
/// A rollback must restore the graph to its state at `begin`.
///
/// `commit` may fail (for example when a durable store cannot write its log). A store
/// whose `commit` returns an error must already have rolled the transaction back, so
/// that the caller never sees a half-committed state.
///
/// ## Lifecycle
/// Opening a store is store-specific (see [`crate::open_store`]). Durable stores flush on
/// [`checkpoint`](GraphStore::checkpoint) and when dropped; in-memory stores ignore both.
pub trait GraphStore {
    // ---- writes -------------------------------------------------------------------

    fn create_node(&mut self, labels: &[String], props: BTreeMap<String, Value>) -> Result<NodeId>;

    fn create_relationship(
        &mut self,
        start: NodeId,
        end: NodeId,
        rel_type: &str,
        props: BTreeMap<String, Value>,
    ) -> Result<RelId>;

    /// Deletes a node. Without `detach`, fails if the node still has relationships.
    /// Returns `false` if the node did not exist (e.g. already deleted).
    fn delete_node(&mut self, id: NodeId, detach: bool) -> Result<bool>;

    /// Returns `false` if the relationship did not exist.
    fn delete_relationship(&mut self, id: RelId) -> Result<bool>;

    /// Sets a property; setting `Value::Null` removes it.
    fn set_node_property(&mut self, id: NodeId, key: &str, value: Value) -> Result<()>;

    /// Sets a property; setting `Value::Null` removes it.
    fn set_relationship_property(&mut self, id: RelId, key: &str, value: Value) -> Result<()>;

    /// The properties of an entity, series without their points. Empty if it does not exist.
    ///
    /// Persistent storage does not read the pages of long series.
    fn outlines(&self, entity: Entity) -> Result<BTreeMap<String, Outline>> {
        let properties = match entity {
            Entity::Node(id) => self.node_properties(id)?,
            Entity::Relationship(id) => self.relationship_properties(id)?,
        };
        Ok(properties.into_iter().map(|(k, v)| (k, v.into())).collect())
    }

    /// Some points of the series in property `key` with none left out between them, or all if
    /// it is short. Which ones is up to the store. `None` if the property is not a series.
    ///
    /// Persistent storage reads at most two pages of a long series.
    fn series_excerpt(&self, entity: Entity, key: &str) -> Result<Option<Arc<Series>>> {
        let value = match entity {
            Entity::Node(id) => self.node_property(id, key)?,
            Entity::Relationship(id) => self.relationship_property(id, key)?,
        };
        Ok(value.and_then(excerpt))
    }

    /// The points of the series in property `key` from `from` (inclusive) up to `to` (exclusive);
    /// `None` leaves that side open. `None` if the entity does not have the property. Fails if
    /// it holds something other than a series.
    ///
    /// Persistent storage reads only the parts of a long series that overlap the range.
    fn series_range(
        &self,
        entity: Entity,
        key: &str,
        from: Option<i64>,
        to: Option<i64>,
    ) -> Result<Option<Arc<Series>>> {
        let value = match entity {
            Entity::Node(id) => self.node_property(id, key)?,
            Entity::Relationship(id) => self.relationship_property(id, key)?,
        };
        value
            .map(|v| part(v, from, to, || entity.property(key)))
            .transpose()
    }

    /// Adds `points` to the series in property `key`, as [`Series::append`] does: a value
    /// replaces the one at its time, a gap does not. The property becomes `points` if the
    /// entity does not have it. Fails if it holds something other than a series, or a series
    /// in another time zone.
    ///
    /// The result is that of setting the property to the longer series. Durable stores write
    /// less for it.
    fn append_series(
        &mut self,
        entity: Entity,
        key: &str,
        points: &Arc<Series>,
    ) -> Result<Appended> {
        let old = match entity {
            Entity::Node(id) => self.node_property(id, key)?,
            Entity::Relationship(id) => self.relationship_property(id, key)?,
        };
        let new = appended(old.as_ref(), points, || entity.property(key))?;
        let before = old.as_ref().map_or(0, Value::points);
        let done = Appended::of(points.len(), before, new.len());
        match entity {
            Entity::Node(id) => self.set_node_property(id, key, new.into())?,
            Entity::Relationship(id) => self.set_relationship_property(id, key, new.into())?,
        }
        Ok(done)
    }

    /// Removes the points from `from` (inclusive) up to `to` (exclusive) from the series in
    /// property `key`, and returns how many these were; `None` leaves that side open. A series
    /// without points, but with its columns and time zone, remains when all go. Does nothing if
    /// the entity does not have the property, and fails if it holds something other than a
    /// series.
    ///
    /// The result is that of setting the property to the shorter series. Durable stores write
    /// less for it.
    fn delete_series_range(
        &mut self,
        entity: Entity,
        key: &str,
        from: Option<i64>,
        to: Option<i64>,
    ) -> Result<usize> {
        let old = match entity {
            Entity::Node(id) => self.node_property(id, key)?,
            Entity::Relationship(id) => self.relationship_property(id, key)?,
        };
        let new = old.map(|v| cut(&v, from, to, || entity.property(key)));
        let Some((new, removed)) = new.transpose()?.flatten() else {
            return Ok(0);
        };
        match entity {
            Entity::Node(id) => self.set_node_property(id, key, new.into())?,
            Entity::Relationship(id) => self.set_relationship_property(id, key, new.into())?,
        }
        Ok(removed)
    }

    /// Returns `true` if the label was newly added.
    fn add_label(&mut self, id: NodeId, label: &str) -> Result<bool>;

    /// Returns `true` if the label was present and removed.
    fn remove_label(&mut self, id: NodeId, label: &str) -> Result<bool>;

    // ---- entity reads ---------------------------------------------------------------

    fn node_exists(&self, id: NodeId) -> Result<bool>;
    fn relationship_exists(&self, id: RelId) -> Result<bool>;

    fn node_labels(&self, id: NodeId) -> Result<Vec<String>>;
    fn node_has_label(&self, id: NodeId, label: &str) -> Result<bool>;
    fn node_property(&self, id: NodeId, key: &str) -> Result<Option<Value>>;
    fn node_properties(&self, id: NodeId) -> Result<BTreeMap<String, Value>>;

    fn relationship_type(&self, id: RelId) -> Result<Option<String>>;
    /// `(start, end)` of the relationship.
    fn relationship_endpoints(&self, id: RelId) -> Result<Option<(NodeId, NodeId)>>;
    fn relationship_property(&self, id: RelId, key: &str) -> Result<Option<Value>>;
    fn relationship_properties(&self, id: RelId) -> Result<BTreeMap<String, Value>>;

    // ---- scans & traversal ------------------------------------------------------------

    /// All node ids, in ascending order.
    fn all_nodes(&self) -> Scan<'_, NodeId>;
    /// Node ids carrying `label`, in ascending order.
    fn nodes_with_label(&self, label: &str) -> Scan<'_, NodeId>;
    /// Number of nodes carrying `label` (used by the planner to pick scan order).
    fn label_count(&self, label: &str) -> usize;
    /// All relationship ids, in ascending order.
    fn all_relationships(&self) -> Scan<'_, RelId>;

    /// Every relationship with its ends and type, read in one pass in ascending id order,
    /// for exports of the whole graph ([`crate::Csr::build`]): the type names, and the
    /// scan, whose items give their type as an index into those names. `None` (the
    /// default) when walking [`expand`](GraphStore::expand) from every node is as fast.
    fn relationship_records(&self) -> Option<(Vec<String>, Scan<'_, RelRecord>)> {
        None
    }

    /// Relationships attached to `node` in `dir`, optionally restricted to `types`
    /// (empty slice = any type). With [`Direction::Both`], self-loops appear once.
    ///
    /// The result is lazy: a disk store reads the adjacency list in batches, so a caller
    /// that stops early (`LIMIT`, a failed match further down) reads only what it needs.
    /// A missing node yields nothing; a failed read shows up as an `Err` item.
    fn expand(&self, node: NodeId, dir: Direction, types: &[String]) -> Adjacency<'_>;

    /// [`expand`](GraphStore::expand), collected.
    fn expand_all(&self, node: NodeId, dir: Direction, types: &[String]) -> Result<Vec<Expansion>> {
        self.expand(node, dir, types).collect()
    }

    /// Number of relationships [`expand`](GraphStore::expand) would yield, without
    /// collecting them. Stores answer common cases (one direction, any type) from counts
    /// they keep per node.
    fn degree(&self, node: NodeId, dir: Direction, types: &[String]) -> Result<usize> {
        self.expand(node, dir, types).try_fold(0, |n, e| e.map(|_| n + 1))
    }

    // ---- catalog ----------------------------------------------------------------------

    fn node_count(&self) -> usize;
    fn relationship_count(&self) -> usize;
    /// Labels currently in use.
    fn labels(&self) -> Vec<String>;
    /// Relationship types currently in use.
    fn relationship_types(&self) -> Vec<String>;
    /// Number of relationships of `rel_type` (used by the planner's estimates). Stores
    /// that do not count per type answer with all relationships, an upper bound.
    fn relationship_type_count(&self, rel_type: &str) -> usize {
        let _ = rel_type;
        self.relationship_count()
    }
    /// Property keys ever used.
    fn property_keys(&self) -> Vec<String>;

    // ---- property indexes -------------------------------------------------------------
    //
    // Indexes are optional: the defaults describe a store without index support, and the
    // engine falls back to label scans. Index changes are transactional like data changes.
    //
    // An index covers the nodes with a label, or the relationships of a type, that have
    // every one of its properties. Single-property indexes answer equality and range
    // seeks; composite indexes answer equality seeks on all of their properties. Seeks
    // return entity ids as `u64` (a `NodeId` or `RelId` by the index's entity).
    //
    // Indexes skip series: an entity with one in an indexed property has no entry.

    /// Creates an index and fills it from existing data. Fails if an index with the same
    /// name, or on the same entity, label or type and properties, exists
    /// (see [`IndexDef::check_new`]).
    fn create_index(&mut self, def: IndexDef) -> Result<()> {
        let _ = def;
        Err(Error::Unsupported(
            "this store does not support indexes".into(),
        ))
    }

    /// Returns `false` if no index has that name.
    fn drop_index(&mut self, name: &str) -> Result<bool> {
        let _ = name;
        Ok(false)
    }

    fn indexes(&self) -> Vec<IndexDef> {
        Vec::new()
    }

    /// A fingerprint of [`GraphStore::indexes`]: the same while the index definitions are
    /// (it may also change when they are made again in another order). Query planners
    /// keep plans while it does not change.
    fn index_fingerprint(&self) -> u64 {
        fingerprint(self.indexes().iter())
    }

    /// Size of the index on exactly these properties (in this order) of `label` (a label
    /// or a relationship type), or `None` if there is none.
    fn schema_index_stats(&self, entity: IndexEntity, label: &str, properties: &[String]) -> Option<IndexStats> {
        let _ = (entity, label, properties);
        None
    }

    /// Entities whose properties equal `values` (Cypher equality, one value per property),
    /// in ascending id order, or `None` if there is no index on exactly these properties
    /// or one of `values` is a series, which indexes skip. A null value matches nothing.
    fn schema_index_seek(
        &self,
        entity: IndexEntity,
        label: &str,
        properties: &[String],
        values: &[Value],
    ) -> Result<Option<Vec<u64>>> {
        let _ = (entity, label, properties, values);
        Ok(None)
    }

    /// Entities whose `property` lies in `range`, in ascending id order, or `None` if there
    /// is no single-property index on it. Every entity whose value lies in the range is
    /// included; a store may include others too (with values close to a bound, or long
    /// strings it indexes by a prefix), so callers re-check the predicate.
    fn schema_index_range(
        &self,
        entity: IndexEntity,
        label: &str,
        property: &str,
        range: &ValueRange,
    ) -> Result<Option<Vec<u64>>> {
        let _ = (entity, label, property, range);
        Ok(None)
    }

    /// The entities of the single-property index on `property` of `label` in the order
    /// of their values, for `ORDER BY` read from an index; `None` if there is no such index
    /// or the store cannot read it in order. Only entries whose value is a number or a
    /// string are yielded: all numbers, then all strings (the reverse with `descending`).
    /// Numbers come in order of their `f64` approximation ([`f64::total_cmp`]), so values
    /// that approximate alike (large integers, an integer and an equal float) may come in
    /// any order among themselves; strings come in byte order. Entries with equal values
    /// come in any order. [`IndexOrder::skipped`] counts the entries not yielded, and the
    /// entities that have a value the index skips.
    fn schema_index_ordered(
        &self,
        entity: IndexEntity,
        label: &str,
        property: &str,
        descending: bool,
    ) -> Result<Option<IndexOrder<'_>>> {
        let _ = (entity, label, property, descending);
        Ok(None)
    }

    /// Whether there is a single-property node index on `(:label).property`.
    fn has_index(&self, label: &str, property: &str) -> bool {
        self.index_stats(label, property).is_some()
    }

    /// Size of the single-property node index on `(:label).property`, if any.
    fn index_stats(&self, label: &str, property: &str) -> Option<IndexStats> {
        self.schema_index_stats(IndexEntity::Node, label, &[property.to_string()])
    }

    // ---- constraints ------------------------------------------------------------------
    //
    // A store only keeps constraint definitions (transactionally, and durably if the store
    // is durable). Checking data against them is the query engine's job.

    /// Records a constraint. Fails if one with the same name, or the same kind, label and
    /// properties, exists (see [`ConstraintDef::check_new`]).
    fn create_constraint(&mut self, def: ConstraintDef) -> Result<()> {
        let _ = def;
        Err(Error::Unsupported(
            "this store does not support constraints".into(),
        ))
    }

    /// Returns `false` if no constraint has that name.
    fn drop_constraint(&mut self, name: &str) -> Result<bool> {
        let _ = name;
        Ok(false)
    }

    /// Every constraint, by name.
    fn constraints(&self) -> Vec<ConstraintDef> {
        Vec::new()
    }

    /// Nodes with `label` whose `property` equals `value`, from the single-property node
    /// index ([`schema_index_seek`](GraphStore::schema_index_seek)).
    fn index_seek(&self, label: &str, property: &str, value: &Value) -> Result<Option<Vec<NodeId>>> {
        let ids = self.schema_index_seek(
            IndexEntity::Node,
            label,
            &[property.to_string()],
            std::slice::from_ref(value),
        )?;
        Ok(ids.map(|ids| ids.into_iter().map(NodeId).collect()))
    }

    /// Nodes with `label` whose `property` lies in `range`, from the single-property node
    /// index ([`schema_index_range`](GraphStore::schema_index_range)).
    fn index_range(&self, label: &str, property: &str, range: &ValueRange) -> Result<Option<Vec<NodeId>>> {
        let ids = self.schema_index_range(IndexEntity::Node, label, property, range)?;
        Ok(ids.map(|ids| ids.into_iter().map(NodeId).collect()))
    }

    // ---- transactions -----------------------------------------------------------------

    /// A read-only view of the last committed state that later writes do not change, or
    /// `None` if the store cannot provide one. Taking it must be cheap: the engine takes a
    /// snapshot after every commit and runs read queries on it, so they neither wait for
    /// nor see a transaction in progress. The view's write methods are never called.
    fn snapshot(&self) -> Option<Snapshot> {
        None
    }

    fn begin(&mut self) -> Result<()>;
    /// Makes the open transaction permanent. On error the transaction has been rolled back.
    fn commit(&mut self) -> Result<()>;
    fn rollback(&mut self);

    /// The entities that the commits since the last call created, deleted or changed
    /// (labels, type, properties), for caches of the committed state kept outside the
    /// store: the engine's vector index matrices. It may name more entities than changed
    /// (ones a rolled-back transaction touched, say), never fewer; [`Changes::unknown`]
    /// if the store cannot tell. Called between transactions.
    fn take_changes(&mut self) -> Changes {
        Changes::unknown()
    }

    /// The entities the open transaction (since [`begin`](GraphStore::begin)) created,
    /// deleted or changed so far, sorted and without repeats: what it holds until it
    /// commits or rolls back, for `SHOW LOCKS`. Empty outside a transaction;
    /// [`Changes::unknown`] if the store cannot tell.
    fn pending_changes(&self) -> Changes {
        Changes::unknown()
    }

    // ---- lifecycle --------------------------------------------------------------------

    /// Compacts durable state (e.g. writes a snapshot and truncates the write-ahead log).
    /// Must not be called while a transaction is open. A no-op for volatile stores.
    fn checkpoint(&mut self) -> Result<()> {
        Ok(())
    }

    /// A short human-readable description of the storage, e.g. `in-memory`.
    fn describe(&self) -> String {
        "in-memory".into()
    }

    /// The directory of the store's files, if it has any. The engine keeps files of its own
    /// there (saved HNSW graphs), which the store ignores and which can be deleted.
    fn data_dir(&self) -> Option<&std::path::Path> {
        None
    }

    // ---- maintenance ------------------------------------------------------------------

    /// Writes a copy of the last committed state into `dest`, a new or empty directory,
    /// as a store that opens with the same kind of storage (a persistent store's backup
    /// is a persistent store; an in-memory or hybrid store's backup is a hybrid store).
    /// Called on a [`snapshot`](GraphStore::snapshot), it runs while writers commit
    /// (an online backup). See [`crate::maintenance`].
    fn backup(&self, dest: &std::path::Path) -> Result<crate::BackupInfo> {
        let _ = dest;
        Err(Error::Unsupported(format!("{} storage cannot be backed up", self.describe())))
    }

    /// Checks the store's files for internal consistency: records, adjacency lists,
    /// counts, indexes and constraints. Called on a [`snapshot`](GraphStore::snapshot),
    /// it runs while writers commit.
    fn check(&self) -> Result<crate::CheckReport> {
        Err(Error::Unsupported(format!(
            "consistency checks are for persistent storage, not {}",
            self.describe()
        )))
    }
}

/// A lazily evaluated scan of entity ids. Disk-backed stores read it in batches, so a
/// scan of a huge label never sits in memory at once and can stop early. A failed read
/// shows up as an `Err` item; callers stop at the first one.
///
/// The scan borrows the store immutably, so the store cannot change while it runs.
pub type Scan<'a, T> = Box<dyn Iterator<Item = Result<T>> + 'a>;

/// A lazily evaluated expansion: the relationships of one node, with their other ends.
/// Like [`Scan`], it borrows the store immutably and reports a failed read as an `Err`.
pub type Adjacency<'a> = Box<dyn Iterator<Item = Result<Expansion>> + 'a>;


/// A type-erased store, used when the storage mode is chosen at runtime.
pub type BoxedStore = Box<dyn GraphStore + Send + Sync>;

/// A read-only view of a store's committed state ([`GraphStore::snapshot`]).
pub type Snapshot = std::sync::Arc<dyn GraphStore + Send + Sync>;

/// The entries of an index in value order ([`GraphStore::schema_index_ordered`]).
pub struct IndexOrder<'a> {
    /// Entity ids (a `NodeId` or `RelId` by the index's entity).
    pub ids: Box<dyn Iterator<Item = u64> + 'a>,
    /// Entries of the index whose value is neither a number nor a string, which `ids`
    /// leaves out.
    pub skipped: usize,
}

/// Forwards every method (including the ones with defaults) to the boxed store.
impl<T: GraphStore + ?Sized> GraphStore for Box<T> {
    fn create_node(&mut self, labels: &[String], props: BTreeMap<String, Value>) -> Result<NodeId> {
        (**self).create_node(labels, props)
    }
    fn create_relationship(
        &mut self,
        start: NodeId,
        end: NodeId,
        rel_type: &str,
        props: BTreeMap<String, Value>,
    ) -> Result<RelId> {
        (**self).create_relationship(start, end, rel_type, props)
    }
    fn delete_node(&mut self, id: NodeId, detach: bool) -> Result<bool> {
        (**self).delete_node(id, detach)
    }
    fn delete_relationship(&mut self, id: RelId) -> Result<bool> {
        (**self).delete_relationship(id)
    }
    fn set_node_property(&mut self, id: NodeId, key: &str, value: Value) -> Result<()> {
        (**self).set_node_property(id, key, value)
    }
    fn set_relationship_property(&mut self, id: RelId, key: &str, value: Value) -> Result<()> {
        (**self).set_relationship_property(id, key, value)
    }
    fn outlines(&self, entity: Entity) -> Result<BTreeMap<String, Outline>> {
        (**self).outlines(entity)
    }
    fn series_excerpt(&self, entity: Entity, key: &str) -> Result<Option<Arc<Series>>> {
        (**self).series_excerpt(entity, key)
    }
    fn series_range(
        &self,
        entity: Entity,
        key: &str,
        from: Option<i64>,
        to: Option<i64>,
    ) -> Result<Option<Arc<Series>>> {
        (**self).series_range(entity, key, from, to)
    }
    fn append_series(
        &mut self,
        entity: Entity,
        key: &str,
        points: &Arc<Series>,
    ) -> Result<Appended> {
        (**self).append_series(entity, key, points)
    }
    fn delete_series_range(
        &mut self,
        entity: Entity,
        key: &str,
        from: Option<i64>,
        to: Option<i64>,
    ) -> Result<usize> {
        (**self).delete_series_range(entity, key, from, to)
    }
    fn add_label(&mut self, id: NodeId, label: &str) -> Result<bool> {
        (**self).add_label(id, label)
    }
    fn remove_label(&mut self, id: NodeId, label: &str) -> Result<bool> {
        (**self).remove_label(id, label)
    }
    fn node_exists(&self, id: NodeId) -> Result<bool> {
        (**self).node_exists(id)
    }
    fn relationship_exists(&self, id: RelId) -> Result<bool> {
        (**self).relationship_exists(id)
    }
    fn node_labels(&self, id: NodeId) -> Result<Vec<String>> {
        (**self).node_labels(id)
    }
    fn node_has_label(&self, id: NodeId, label: &str) -> Result<bool> {
        (**self).node_has_label(id, label)
    }
    fn node_property(&self, id: NodeId, key: &str) -> Result<Option<Value>> {
        (**self).node_property(id, key)
    }
    fn node_properties(&self, id: NodeId) -> Result<BTreeMap<String, Value>> {
        (**self).node_properties(id)
    }
    fn relationship_type(&self, id: RelId) -> Result<Option<String>> {
        (**self).relationship_type(id)
    }
    fn relationship_endpoints(&self, id: RelId) -> Result<Option<(NodeId, NodeId)>> {
        (**self).relationship_endpoints(id)
    }
    fn relationship_property(&self, id: RelId, key: &str) -> Result<Option<Value>> {
        (**self).relationship_property(id, key)
    }
    fn relationship_properties(&self, id: RelId) -> Result<BTreeMap<String, Value>> {
        (**self).relationship_properties(id)
    }
    fn all_nodes(&self) -> Scan<'_, NodeId> {
        (**self).all_nodes()
    }
    fn nodes_with_label(&self, label: &str) -> Scan<'_, NodeId> {
        (**self).nodes_with_label(label)
    }
    fn label_count(&self, label: &str) -> usize {
        (**self).label_count(label)
    }
    fn all_relationships(&self) -> Scan<'_, RelId> {
        (**self).all_relationships()
    }
    fn relationship_records(&self) -> Option<(Vec<String>, Scan<'_, RelRecord>)> {
        (**self).relationship_records()
    }
    fn expand(&self, node: NodeId, dir: Direction, types: &[String]) -> Adjacency<'_> {
        (**self).expand(node, dir, types)
    }
    fn expand_all(&self, node: NodeId, dir: Direction, types: &[String]) -> Result<Vec<Expansion>> {
        (**self).expand_all(node, dir, types)
    }
    fn degree(&self, node: NodeId, dir: Direction, types: &[String]) -> Result<usize> {
        (**self).degree(node, dir, types)
    }
    fn node_count(&self) -> usize {
        (**self).node_count()
    }
    fn relationship_count(&self) -> usize {
        (**self).relationship_count()
    }
    fn labels(&self) -> Vec<String> {
        (**self).labels()
    }
    fn relationship_types(&self) -> Vec<String> {
        (**self).relationship_types()
    }
    fn relationship_type_count(&self, rel_type: &str) -> usize {
        (**self).relationship_type_count(rel_type)
    }
    fn property_keys(&self) -> Vec<String> {
        (**self).property_keys()
    }
    fn create_index(&mut self, def: IndexDef) -> Result<()> {
        (**self).create_index(def)
    }
    fn drop_index(&mut self, name: &str) -> Result<bool> {
        (**self).drop_index(name)
    }
    fn indexes(&self) -> Vec<IndexDef> {
        (**self).indexes()
    }
    fn index_fingerprint(&self) -> u64 {
        (**self).index_fingerprint()
    }
    fn schema_index_stats(&self, entity: IndexEntity, label: &str, properties: &[String]) -> Option<IndexStats> {
        (**self).schema_index_stats(entity, label, properties)
    }
    fn schema_index_seek(
        &self,
        entity: IndexEntity,
        label: &str,
        properties: &[String],
        values: &[Value],
    ) -> Result<Option<Vec<u64>>> {
        (**self).schema_index_seek(entity, label, properties, values)
    }
    fn schema_index_range(
        &self,
        entity: IndexEntity,
        label: &str,
        property: &str,
        range: &ValueRange,
    ) -> Result<Option<Vec<u64>>> {
        (**self).schema_index_range(entity, label, property, range)
    }
    fn schema_index_ordered(
        &self,
        entity: IndexEntity,
        label: &str,
        property: &str,
        descending: bool,
    ) -> Result<Option<IndexOrder<'_>>> {
        (**self).schema_index_ordered(entity, label, property, descending)
    }
    fn create_constraint(&mut self, def: ConstraintDef) -> Result<()> {
        (**self).create_constraint(def)
    }
    fn drop_constraint(&mut self, name: &str) -> Result<bool> {
        (**self).drop_constraint(name)
    }
    fn constraints(&self) -> Vec<ConstraintDef> {
        (**self).constraints()
    }
    fn snapshot(&self) -> Option<Snapshot> {
        (**self).snapshot()
    }
    fn begin(&mut self) -> Result<()> {
        (**self).begin()
    }
    fn commit(&mut self) -> Result<()> {
        (**self).commit()
    }
    fn rollback(&mut self) {
        (**self).rollback()
    }
    fn take_changes(&mut self) -> Changes {
        (**self).take_changes()
    }
    fn pending_changes(&self) -> Changes {
        (**self).pending_changes()
    }
    fn checkpoint(&mut self) -> Result<()> {
        (**self).checkpoint()
    }
    fn describe(&self) -> String {
        (**self).describe()
    }
    fn data_dir(&self) -> Option<&std::path::Path> {
        (**self).data_dir()
    }
    fn backup(&self, dest: &std::path::Path) -> Result<crate::BackupInfo> {
        (**self).backup(dest)
    }
    fn check(&self) -> Result<crate::CheckReport> {
        (**self).check()
    }
}
/// Property values an index range seek looks for ([`GraphStore::index_range`]).
#[derive(Clone, Debug, PartialEq)]
pub enum ValueRange {
    /// Numbers between two numbers, or strings between two strings (Cypher `<`, `<=`,
    /// `>`, `>=`). A missing bound is `Unbounded`; the bounds present are of one kind.
    Between { lower: Bound<Value>, upper: Bound<Value> },
    /// Strings that start with the prefix (Cypher `STARTS WITH`).
    Prefix(String),
}

impl ValueRange {
    /// The bounds of a `Between`, if both present ones are numbers (`Some(true)`) or
    /// strings (`Some(false)`); `None` if they mix kinds (nothing can match) or there are
    /// none.
    pub fn numeric(&self) -> Option<bool> {
        let ValueRange::Between { lower, upper } = self else {
            return Some(false);
        };
        let kind = |b: &Bound<Value>| match b {
            Bound::Included(v) | Bound::Excluded(v) => match v {
                Value::Int(_) | Value::Float(_) => Some(Some(true)),
                Value::String(_) => Some(Some(false)),
                _ => Some(None),
            },
            Bound::Unbounded => None,
        };
        match (kind(lower), kind(upper)) {
            (Some(a), Some(b)) if a == b => a,
            (Some(_), Some(_)) => None,
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => None,
        }
    }
}

/// Size of a property index, for the planner's estimates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndexStats {
    /// Indexed entities (labelled nodes, or relationships of the type, that have every
    /// indexed property, none of them a series).
    pub entries: usize,
    /// Distinct indexed values or value combinations (`1` and `1.0` count once).
    pub distinct: usize,
}

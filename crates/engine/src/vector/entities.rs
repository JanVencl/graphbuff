//! What a vector index reads of the entities it covers: their vectors, filter property
//! values and covered properties.

use super::*;

/// The vector of an indexed entity: `value` if it is a list of exactly `dimensions`
/// finite numbers (with a non-zero norm for cosine); anything else is not indexed.
pub(super) fn indexed_vector(value: &Value, dimensions: u32, similarity: Similarity) -> Option<Vec<f64>> {
    let Value::List(items) = value else { return None };
    if items.len() != dimensions as usize {
        return None;
    }
    let v: Vec<f64> = items
        .iter()
        .map(|x| match x {
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) if f.is_finite() => Some(*f),
            _ => None,
        })
        .collect::<Option<_>>()?;
    if similarity == Similarity::Cosine && v.iter().all(|x| *x == 0.0) {
        return None;
    }
    Some(v)
}

/// The dimensions and similarity of a vector index.
pub(super) fn vector_params(def: &IndexDef) -> (u32, Similarity) {
    match def.kind {
        IndexKind::Vector { dimensions, similarity, .. } => (dimensions, similarity),
        IndexKind::Range
        | IndexKind::SparseVector
        | IndexKind::MultiVector { .. }
        | IndexKind::Fulltext { .. }
        | IndexKind::Point
        | IndexKind::Text
        | IndexKind::Lookup => {
            unreachable!("a dense vector index")
        }
    }
}

/// Calls `f` with the id and indexed property value of every entity `def` covers in
/// `store` (nodes with the label, or relationships of the type), in id order.
pub(crate) fn for_each_entity(
    store: &dyn GraphStore,
    def: &IndexDef,
    interrupt: &dyn Fn() -> Result<()>,
    mut f: impl FnMut(u64, Value) -> Result<()>,
) -> Result<()> {
    let key = &def.properties[0];
    let mut n = 0u32;
    let mut tick = || {
        n = n.wrapping_add(1);
        if n.is_multiple_of(4096) { interrupt() } else { Ok(()) }
    };
    match def.entity {
        IndexEntity::Node => {
            for id in store.nodes_with_label(&def.label) {
                let id = id?;
                tick()?;
                if let Some(v) = store.node_property(id, key)? {
                    f(id.0, v)?;
                }
            }
        }
        IndexEntity::Relationship => {
            for id in store.all_relationships() {
                let id = id?;
                tick()?;
                if store.relationship_type(id)?.as_deref() == Some(def.label.as_str())
                    && let Some(v) = store.relationship_property(id, key)?
                {
                    f(id.0, v)?;
                }
            }
        }
    }
    Ok(())
}

/// The f32 row of a vector `value` as a [`Matrix`] keeps it (unit length for cosine), or
/// `None` if the index skips it.
fn matrix_row(value: &Value, dimensions: u32, similarity: Similarity) -> Option<Vec<f32>> {
    Some(row_of(&indexed_vector(value, dimensions, similarity)?, similarity))
}

/// The f32 row of vector `v` (finite numbers; not all zero for cosine) as a [`Matrix`]
/// keeps it: each number rounded to f32, for cosine after scaling to unit length.
pub(crate) fn row_of(v: &[f64], similarity: Similarity) -> Vec<f32> {
    let scale = match similarity {
        Similarity::Cosine => 1.0 / v.iter().map(|x| x * x).sum::<f64>().sqrt(),
        Similarity::Euclidean => 1.0,
    };
    v.iter().map(|x| (x * scale) as f32).collect()
}

/// What a vector index keeps of an entity: its row, and its value of each filter property.
pub(super) struct Entry {
    pub(super) row: Vec<f32>,
    pub(super) filters: Vec<Value>,
}

impl Entry {
    /// The entry of entity `id`, whose vector property is `value`, or `None` if the index
    /// skips it.
    fn read(store: &dyn GraphStore, def: &IndexDef, id: u64, value: &Value) -> Result<Option<Entry>> {
        let (dimensions, similarity) = vector_params(def);
        let Some(row) = matrix_row(value, dimensions, similarity) else { return Ok(None) };
        Ok(Some(Entry { row, filters: read_filters(store, def, id)? }))
    }
}

/// Property `key` of entity `id` of `def`.
pub(crate) fn property(store: &dyn GraphStore, def: &IndexDef, id: u64, key: &str) -> Result<Option<Value>> {
    match def.entity {
        IndexEntity::Node => store.node_property(NodeId(id), key),
        IndexEntity::Relationship => store.relationship_property(RelId(id), key),
    }
}

/// The values entity `id` has for the filter properties of `def`.
pub(crate) fn read_filters(store: &dyn GraphStore, def: &IndexDef, id: u64) -> Result<Vec<Value>> {
    def.filter_properties().iter().map(|key| Ok(filter_value(property(store, def, id, key)?))).collect()
}

/// The entries of every entity `def` covers in `store`, in id order.
pub(super) fn entries(store: &dyn GraphStore, def: &IndexDef, interrupt: &dyn Fn() -> Result<()>) -> Result<Vec<(u64, Entry)>> {
    let mut out = Vec::new();
    for_each_entity(store, def, interrupt, |id, value| {
        if let Some(e) = Entry::read(store, def, id, &value)? {
            out.push((id, e));
        }
        Ok(())
    })?;
    Ok(out)
}

/// Empty columns for the filter properties of `def`.
pub(crate) fn filter_columns(def: &IndexDef) -> Vec<FilterColumn> {
    def.filter_properties().iter().map(|_| FilterColumn::new()).collect()
}

/// The values of `row` in `columns`.
pub(crate) fn filters_at(columns: &[FilterColumn], row: u32) -> Vec<Value> {
    columns.iter().map(|c| c.get(row).clone()).collect()
}

/// The entry entity `id` has in `store` for index `def`, or `None` if the index skips it
/// (or it is gone).
pub(super) fn current_entry(store: &dyn GraphStore, def: &IndexDef, id: u64) -> Result<Option<Entry>> {
    match covered_value(store, def, id, &def.properties[0])? {
        Some(v) => Entry::read(store, def, id, &v),
        None => Ok(None),
    }
}

/// Property `key` of entity `id`, if it is (still) one of those index `def` covers.
pub(crate) fn covered_value(store: &dyn GraphStore, def: &IndexDef, id: u64, key: &str) -> Result<Option<Value>> {
    Ok(match def.entity {
        IndexEntity::Node => {
            let n = NodeId(id);
            if store.node_exists(n)? && store.node_has_label(n, &def.label)? {
                store.node_property(n, key)?
            } else {
                None
            }
        }
        IndexEntity::Relationship => {
            let r = RelId(id);
            if store.relationship_exists(r)? && store.relationship_type(r)?.as_deref() == Some(def.label.as_str()) {
                store.relationship_property(r, key)?
            } else {
                None
            }
        }
    })
}

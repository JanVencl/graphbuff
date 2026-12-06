//! [`Start::IndexOrdered`]: the nodes of a label in `ORDER BY` order of a property, read
//! from an index on it so that a `LIMIT` above stops the scan early.
//!
//! The order is exactly that of a stable sort of the label scan (ascending ids) by the
//! property: nulls (nodes without it) last ascending and first descending, equal values
//! in id order. The index yields numbers by their `f64` approximation and strings in byte
//! order ([`graphbuff_core::GraphStore::schema_index_ordered`]); entries that approximate
//! alike are read as one group and sorted exactly. Nodes without the property are found
//! by a label scan, which stops once it has found as many as the index lacks. When the
//! index holds values it does not order, or numbers and strings together (whose order in
//! the index differs from `ORDER BY`'s), or NaN, the nodes are sorted instead.

use super::*;
use crate::ops::order_cmp;

pub(super) fn ordered_nodes<'a, 'e>(
    ex: &'a Executor<'e>,
    label: &'a str,
    key: &'a str,
    descending: bool,
) -> Result<Scan<'a, NodeId>> {
    let store = ex.store();
    let entity = IndexEntity::Node;
    let value = |id: u64| -> Result<Value> { Ok(store.node_property(NodeId(id), key)?.unwrap_or(Value::Null)) };
    let end = |desc: bool| -> Result<Option<Value>> {
        let first = store.schema_index_ordered(entity, label, key, desc)?.and_then(|mut o| o.ids.next());
        first.map(value).transpose()
    };
    let sorted = || sorted_nodes(ex, label, key, descending);
    let Some(order) = store.schema_index_ordered(entity, label, key, descending)? else {
        return sorted();
    };
    if order.skipped > 0 {
        return sorted();
    }
    if let (Some(lo), Some(hi)) = (end(false)?, end(true)?) {
        let nan = |v: &Value| matches!(v, Value::Float(f) if f.is_nan());
        if kind(&lo) != kind(&hi) || nan(&lo) || nan(&hi) {
            return sorted();
        }
    }
    let entries = store.index_stats(label, key).map_or(0, |s| s.entries);
    let nulls = store.label_count(label).saturating_sub(entries);
    Ok(Box::new(OrderedNodes {
        ex,
        label,
        key,
        descending,
        phase: if descending { Phase::NullsFirst } else { Phase::Index },
        ids: order.ids,
        peeked: None,
        group: Vec::new().into_iter(),
        nulls,
        null_scan: None,
    }))
}

/// 0 for numbers, 1 for strings, 2 otherwise.
fn kind(v: &Value) -> u8 {
    match v {
        Value::Int(_) | Value::Float(_) => 0,
        Value::String(_) => 1,
        _ => 2,
    }
}

/// Whether the index may yield `a` and `b` in either order: numbers with the same `f64`
/// approximation, or equal strings.
fn same_group(a: &Value, b: &Value) -> bool {
    let approx = |v: &Value| match v {
        Value::Int(i) => Some(*i as f64),
        Value::Float(f) => Some(*f),
        _ => None,
    };
    match (approx(a), approx(b)) {
        (Some(x), Some(y)) => x.total_cmp(&y).is_eq() || x == y,
        _ => a == b,
    }
}

/// The nodes of `label` sorted by `key`, read whole.
fn sorted_nodes<'a>(ex: &'a Executor<'_>, label: &str, key: &str, descending: bool) -> Result<Scan<'a, NodeId>> {
    let store = ex.store();
    let mut nodes: Vec<(Value, NodeId)> = Vec::new();
    for id in store.nodes_with_label(label) {
        ex.check_interrupt()?;
        let id = id?;
        nodes.push((store.node_property(id, key)?.unwrap_or(Value::Null), id));
    }
    // Stable: equal values keep the scan's id order.
    nodes.sort_by(|a, b| {
        let o = order_cmp(&a.0, &b.0);
        if descending { o.reverse() } else { o }
    });
    Ok(Box::new(nodes.into_iter().map(|(_, id)| Ok(id))))
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    NullsFirst,
    Index,
    NullsLast,
    Done,
}

struct OrderedNodes<'a, 'e> {
    ex: &'a Executor<'e>,
    label: &'a str,
    key: &'a str,
    descending: bool,
    phase: Phase,
    ids: Box<dyn Iterator<Item = u64> + 'a>,
    /// The first entry of the next group, read while finding the end of the last one.
    peeked: Option<(u64, Value)>,
    group: std::vec::IntoIter<NodeId>,
    /// Nodes without the property not yet yielded.
    nulls: usize,
    null_scan: Option<Scan<'a, NodeId>>,
}

impl OrderedNodes<'_, '_> {
    fn value(&self, id: u64) -> Result<Value> {
        Ok(self.ex.store().node_property(NodeId(id), self.key)?.unwrap_or(Value::Null))
    }

    /// The next node of the label without the property, in id order.
    fn next_null(&mut self) -> Result<Option<NodeId>> {
        if self.nulls == 0 {
            return Ok(None);
        }
        let store = self.ex.store();
        let scan = self.null_scan.get_or_insert_with(|| store.nodes_with_label(self.label));
        for id in scan.by_ref() {
            self.ex.check_interrupt()?;
            let id = id?;
            if store.node_property(id, self.key)?.is_none() {
                self.nulls -= 1;
                return Ok(Some(id));
            }
        }
        self.nulls = 0;
        Ok(None)
    }

    /// Reads the next group of the index; `false` at its end.
    fn next_group(&mut self) -> Result<bool> {
        let first = match self.peeked.take() {
            Some(p) => p,
            None => match self.ids.next() {
                Some(id) => (id, self.value(id)?),
                None => return Ok(false),
            },
        };
        let mut group = vec![first];
        while let Some(id) = self.ids.next() {
            let v = self.value(id)?;
            if same_group(&group[0].1, &v) {
                group.push((id, v));
            } else {
                self.peeked = Some((id, v));
                break;
            }
        }
        let descending = self.descending;
        group.sort_by(|a, b| {
            let o = order_cmp(&a.1, &b.1);
            let o = if descending { o.reverse() } else { o };
            o.then(a.0.cmp(&b.0))
        });
        self.group = group.into_iter().map(|(id, _)| NodeId(id)).collect::<Vec<_>>().into_iter();
        Ok(true)
    }

    fn advance(&mut self) -> Result<Option<NodeId>> {
        loop {
            match self.phase {
                Phase::NullsFirst => match self.next_null()? {
                    Some(id) => return Ok(Some(id)),
                    None => self.phase = Phase::Index,
                },
                Phase::Index => {
                    if let Some(id) = self.group.next() {
                        return Ok(Some(id));
                    }
                    if !self.next_group()? {
                        self.phase = if self.descending { Phase::Done } else { Phase::NullsLast };
                    }
                }
                Phase::NullsLast => match self.next_null()? {
                    Some(id) => return Ok(Some(id)),
                    None => self.phase = Phase::Done,
                },
                Phase::Done => return Ok(None),
            }
        }
    }
}

impl Iterator for OrderedNodes<'_, '_> {
    type Item = Result<NodeId>;

    fn next(&mut self) -> Option<Result<NodeId>> {
        match self.advance() {
            Ok(Some(id)) => Some(Ok(id)),
            Ok(None) => None,
            Err(e) => {
                self.phase = Phase::Done;
                Some(Err(e))
            }
        }
    }
}

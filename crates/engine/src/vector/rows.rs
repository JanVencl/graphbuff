//! The node vectors that dense vector indexes keep, for procedures that read vectors by
//! node.

use std::sync::Arc;

use super::*;

/// The dense vector indexes on nodes of one property and similarity, as cached for the
/// committed state a call reads.
pub(crate) struct NodeRows {
    indexes: Vec<Arc<VectorIndex>>,
}

impl NodeRows {
    /// The dense vector indexes on node property `key` with `similarity` and a label among
    /// `labels` (any label if empty). None inside a transaction, where the call reads a
    /// state no index is cached for.
    pub(crate) fn find(ctx: &ProcedureContext<'_>, labels: &[String], key: &str, similarity: Similarity) -> Result<NodeRows> {
        let mut indexes = Vec::new();
        if let Some((cache, snapshot)) = ctx.vectors() {
            let interrupt = || ctx.check_interrupt();
            for def in ctx.store().indexes() {
                let matches = def.entity == IndexEntity::Node
                    && def.properties.first().is_some_and(|p| p == key)
                    && matches!(def.kind, IndexKind::Vector { similarity: s, .. } if s == similarity)
                    && (labels.is_empty() || labels.contains(&def.label));
                if matches {
                    indexes.push(cache.get(snapshot, &def, &interrupt)?);
                }
            }
        }
        Ok(NodeRows { indexes })
    }

    /// The row an index keeps for node `id` ([`row_of`] its vector), if one keeps one.
    pub(crate) fn get(&self, id: u64) -> Option<&[f32]> {
        self.indexes.iter().find_map(|index| match &**index {
            VectorIndex::Flat(m) => m.row_of.get(&id).map(|&r| m.row(r)),
            VectorIndex::Approximate(a) => a.slot_of.get(&id).map(|&s| a.graph.vector(s)),
            VectorIndex::Sparse(_) | VectorIndex::Multi(_) => None,
        })
    }
}

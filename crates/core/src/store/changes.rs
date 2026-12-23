//! The entities changed by a store's commits.

use crate::{Entity, NodeId, RelId};

/// The entities changed by a store's commits ([`GraphStore::take_changes`]): node and
/// relationship ids, possibly repeated, or `unknown`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Changes {
    pub nodes: Vec<u64>,
    pub rels: Vec<u64>,
    /// The store cannot tell what changed (it does not keep track, or too much did).
    pub unknown: bool,
    /// A node or relationship was created or deleted, or a node's labels changed: more
    /// than property values. A cache of the graph's shape (the engine's CSR export) can
    /// outlive commits without it. Implied by `unknown`.
    pub structure: bool,
}

impl Changes {
    /// More ids than a store records before it gives up and reports [`Changes::unknown`]:
    /// past this a cache does better to rebuild than to apply the changes one by one.
    pub const LIMIT: usize = 1 << 20;

    pub fn unknown() -> Changes {
        Changes { unknown: true, ..Changes::default() }
    }

    /// Whether the commits may have changed more than property values: see
    /// [`Changes::structure`].
    pub fn changes_structure(&self) -> bool {
        self.unknown || self.structure
    }

    /// The number of ids recorded.
    pub fn len(&self) -> usize {
        self.nodes.len() + self.rels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0 && !self.unknown
    }

    /// Adds the changes of later commits.
    pub fn extend(&mut self, later: Changes) {
        if self.unknown || later.unknown || self.len() + later.len() > Changes::LIMIT {
            *self = Changes::unknown();
        } else {
            self.nodes.extend(later.nodes);
            self.rels.extend(later.rels);
            self.structure |= later.structure;
        }
    }

    /// Sorts the ids and drops repeats.
    pub fn normalize(&mut self) {
        for ids in [&mut self.nodes, &mut self.rels] {
            ids.sort_unstable();
            ids.dedup();
        }
    }
}

/// What a store records for [`GraphStore::take_changes`]: the ids its writes touch, in
/// order, with the position at `begin` so that a rollback can forget the transaction's.
#[derive(Clone, Debug, Default)]
pub(crate) struct ChangeLog {
    changes: Changes,
    /// Lengths of the lists and the `unknown` and `structure` flags at `begin`.
    mark: Option<(usize, usize, bool, bool)>,
}

impl ChangeLog {
    pub fn node(&mut self, id: NodeId) {
        if !self.changes.unknown {
            self.changes.nodes.push(id.0);
            self.check();
        }
    }

    pub fn rel(&mut self, id: RelId) {
        if !self.changes.unknown {
            self.changes.rels.push(id.0);
            self.check();
        }
    }

    pub fn entity(&mut self, entity: Entity) {
        match entity {
            Entity::Node(id) => self.node(id),
            Entity::Relationship(id) => self.rel(id),
        }
    }

    /// Node `id` was created or deleted, or its labels changed.
    pub fn node_structure(&mut self, id: NodeId) {
        self.node(id);
        self.changes.structure = true;
    }

    /// Relationship `id` was created or deleted.
    pub fn rel_structure(&mut self, id: RelId) {
        self.rel(id);
        self.changes.structure = true;
    }

    /// Gives up past [`Changes::LIMIT`] ids, so that a store nobody takes changes from
    /// does not grow a log without end.
    fn check(&mut self) {
        if self.changes.len() > Changes::LIMIT {
            self.changes = Changes::unknown();
        }
    }

    pub fn begin(&mut self) {
        let c = &self.changes;
        self.mark = Some((c.nodes.len(), c.rels.len(), c.unknown, c.structure));
    }

    pub fn commit(&mut self) {
        self.mark = None;
    }

    pub fn rollback(&mut self) {
        // A log that gave up inside the transaction stays given up: it no longer has
        // the ids from before.
        if let Some((nodes, rels, unknown, structure)) = self.mark.take()
            && !self.changes.unknown
        {
            self.changes.nodes.truncate(nodes);
            self.changes.rels.truncate(rels);
            self.changes.unknown = unknown;
            self.changes.structure = structure;
        }
    }

    /// The ids the open transaction (since `begin`) touched, sorted and without repeats;
    /// empty outside a transaction, [`Changes::unknown`] if the log gave up inside it.
    pub fn pending(&self) -> Changes {
        let Some((nodes, rels, _, _)) = self.mark else {
            return Changes::default();
        };
        if self.changes.unknown {
            return Changes::unknown();
        }
        let mut pending = Changes {
            nodes: self.changes.nodes.get(nodes..).unwrap_or_default().to_vec(),
            rels: self.changes.rels.get(rels..).unwrap_or_default().to_vec(),
            unknown: false,
            // Possibly set by a commit before the transaction: more, never less.
            structure: self.changes.structure,
        };
        pending.normalize();
        pending
    }

    pub fn take(&mut self) -> Changes {
        self.mark = None;
        std::mem::take(&mut self.changes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_is_the_open_transaction() {
        let mut log = ChangeLog::default();
        log.node(NodeId(1));
        assert_eq!(log.pending(), Changes::default());
        log.begin();
        log.node(NodeId(7));
        log.node(NodeId(3));
        log.node(NodeId(7));
        log.rel(RelId(2));
        assert_eq!(log.pending(), Changes { nodes: vec![3, 7], rels: vec![2], ..Changes::default() });
        log.rollback();
        assert_eq!(log.pending(), Changes::default());
        log.begin();
        log.node(NodeId(4));
        log.commit();
        assert_eq!(log.pending(), Changes::default());
    }

    #[test]
    fn structure_is_kept_by_commits_and_undone_by_rollbacks() {
        let mut log = ChangeLog::default();
        log.begin();
        log.node(NodeId(1));
        log.rel(RelId(1));
        log.commit();
        assert!(!log.take().changes_structure());
        log.begin();
        log.rel_structure(RelId(2));
        log.rollback();
        assert!(!log.take().changes_structure());
        log.begin();
        log.node_structure(NodeId(3));
        log.commit();
        log.begin();
        log.node(NodeId(4));
        log.rollback();
        let taken = log.take();
        assert!(taken.structure);
        assert_eq!(taken.nodes, vec![3]);
        let mut sum = Changes::default();
        sum.extend(taken);
        sum.extend(Changes::default());
        assert!(sum.changes_structure());
        assert!(Changes::unknown().changes_structure());
    }
}

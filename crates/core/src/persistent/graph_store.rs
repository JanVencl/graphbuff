//! The [`GraphStore`] implementations of [`PersistentGraph`] and [`PersistentSnapshot`].

use super::*;
use crate::series::append::part;
use crate::store::excerpt;
use crate::{Appended, Outline};

/// The read methods of [`GraphStore`], shared by [`PersistentGraph`] and
/// [`PersistentSnapshot`]: both have `meta`, `pager`, `reader`, `type_filter` and `at`.
macro_rules! persistent_reads {
    () => {
    fn node_exists(&self, id: NodeId) -> Result<bool> {
        self.reader(|r| Ok(r.node(id)?.is_some()))
    }

    fn relationship_exists(&self, id: RelId) -> Result<bool> {
        self.reader(|r| Ok(r.rel(id)?.is_some()))
    }

    fn node_labels(&self, id: NodeId) -> Result<Vec<String>> {
        self.reader(|r| {
            let Some(rec) = r.node(id)? else {
                return Ok(Vec::new());
            };
            Ok(r.node_labels(&rec)?
                .iter()
                .map(|l| r.m.labels.name(*l).to_string())
                .collect())
        })
    }

    fn node_has_label(&self, id: NodeId, label: &str) -> Result<bool> {
        let Some(t) = self.meta.labels.get(label) else {
            return Ok(false);
        };
        self.reader(|r| match r.node(id)? {
            Some(rec) => r.node_has_label(&rec, t),
            None => Ok(false),
        })
    }

    fn node_property(&self, id: NodeId, key: &str) -> Result<Option<Value>> {
        let Some(k) = self.meta.keys.get(key) else {
            return Ok(None);
        };
        self.reader(|r| match r.node(id)? {
            Some(rec) => r.node_property(&rec, k),
            None => Ok(None),
        })
    }

    fn node_properties(&self, id: NodeId) -> Result<BTreeMap<String, Value>> {
        self.reader(|r| {
            let Some(rec) = r.node(id)? else {
                return Ok(BTreeMap::new());
            };
            let props = r.node_data(&rec)?.props;
            r.named(props)
        })
    }

    fn relationship_type(&self, id: RelId) -> Result<Option<String>> {
        self.reader(|r| {
            Ok(r.rel(id)?
                .map(|rec| r.m.rel_types.name(rec.rel_type).to_string()))
        })
    }

    fn relationship_endpoints(&self, id: RelId) -> Result<Option<(NodeId, NodeId)>> {
        self.reader(|r| Ok(r.rel(id)?.map(|rec| (NodeId(rec.start), NodeId(rec.end)))))
    }

    fn relationship_property(&self, id: RelId, key: &str) -> Result<Option<Value>> {
        let Some(k) = self.meta.keys.get(key) else {
            return Ok(None);
        };
        self.reader(|r| match r.rel(id)? {
            Some(rec) => r.rel_property(&rec, k),
            None => Ok(None),
        })
    }

    fn relationship_properties(&self, id: RelId) -> Result<BTreeMap<String, Value>> {
        self.reader(|r| {
            let Some(rec) = r.rel(id)? else {
                return Ok(BTreeMap::new());
            };
            let props = r.rel_props(&rec)?;
            r.named(props)
        })
    }

    fn outlines(&self, entity: Entity) -> Result<BTreeMap<String, Outline>> {
        self.reader(|r| {
            let props = match entity {
                Entity::Node(id) => r.entity_props(IndexEntity::Node, id.0)?,
                Entity::Relationship(id) => r.entity_props(IndexEntity::Relationship, id.0)?,
            };
            let props = props.unwrap_or_default().into_iter();
            Ok(props
                .map(|(k, v)| (r.m.keys.name(k).to_string(), v.outline()))
                .collect())
        })
    }

    fn series_excerpt(&self, entity: Entity, key: &str) -> Result<Option<Arc<Series>>> {
        let Some(k) = self.meta.keys.get(key) else {
            return Ok(None);
        };
        self.reader(|r| match r.stored_property(entity, k)? {
            Some(Stored::Long(s)) => r.series_excerpt(&s).map(Arc::new).map(Some),
            Some(Stored::Value(v)) => Ok(excerpt(v)),
            None => Ok(None),
        })
    }

    fn series_range(
        &self,
        entity: Entity,
        key: &str,
        from: Option<i64>,
        to: Option<i64>,
    ) -> Result<Option<Arc<Series>>> {
        let Some(k) = self.meta.keys.get(key) else {
            return Ok(None);
        };
        self.reader(|r| {
            match r.stored_property(entity, k)? {
                None => Ok(None),
                Some(Stored::Long(s)) => Ok(Some(Arc::new(r.series_between(&s, from, to)?))),
                Some(Stored::Value(v)) => part(v, from, to, || entity.property(key)).map(Some),
            }
        })
    }

    fn all_nodes(&self) -> Scan<'_, NodeId> {
        let scan = record_scan(NODES, NODE_REC, self.meta.next_node);
        Box::new(Batched::new(&self.pager, self.at(), scan).map(|r| r.map(NodeId)))
    }

    fn nodes_with_label(&self, label: &str) -> Scan<'_, NodeId> {
        let Some(t) = self.meta.labels.get(label) else {
            return Box::new(std::iter::empty());
        };
        let scan = label_scan(self.meta.label_tree, t);
        Box::new(Batched::new(&self.pager, self.at(), scan).map(|r| r.map(NodeId)))
    }

    fn label_count(&self, label: &str) -> usize {
        self.meta
            .labels
            .get(label)
            .map_or(0, |t| self.meta.label_counts[t as usize] as usize)
    }

    fn all_relationships(&self) -> Scan<'_, RelId> {
        let scan = record_scan(RELS, REL_REC, self.meta.next_rel);
        Box::new(Batched::new(&self.pager, self.at(), scan).map(|r| r.map(RelId)))
    }

    fn relationship_records(&self) -> Option<(Vec<String>, Scan<'_, crate::RelRecord>)> {
        let scan = rel_record_scan(self.meta.next_rel);
        Some((self.meta.rel_types.names.clone(), Box::new(Batched::new(&self.pager, self.at(), scan))))
    }

    fn expand(&self, node: NodeId, dir: Direction, types: &[String]) -> Adjacency<'_> {
        let Some(wanted) = self.type_filter(types) else {
            return Box::new(std::iter::empty());
        };
        let walk = adjacency_walk(&self.meta, node, dir, wanted);
        Box::new(Batched::new(&self.pager, self.at(), walk))
    }

    fn degree(&self, node: NodeId, dir: Direction, types: &[String]) -> Result<usize> {
        let Some(mut wanted) = self.type_filter(types) else {
            return Ok(0);
        };
        // Types that cover every type in use count like no types: answered from the
        // node's own counts, without walking its list.
        if wanted.as_ref().is_some_and(|t| {
            self.meta.type_counts.iter().enumerate().all(|(i, &n)| n == 0 || t.contains(&(i as Token)))
        }) {
            wanted = None;
        }
        match self.reader(|r| r.quick_degree(node, dir, &wanted))? {
            Some(d) => Ok(d),
            None => self.expand(node, dir, types).try_fold(0, |n, e| e.map(|_| n + 1)),
        }
    }

    fn node_count(&self) -> usize {
        self.meta.node_count as usize
    }

    fn relationship_count(&self) -> usize {
        self.meta.rel_count as usize
    }

    fn labels(&self) -> Vec<String> {
        self.meta
            .token_names(&self.meta.labels, &self.meta.label_counts)
    }

    fn relationship_types(&self) -> Vec<String> {
        self.meta
            .token_names(&self.meta.rel_types, &self.meta.type_counts)
    }

    fn relationship_type_count(&self, rel_type: &str) -> usize {
        self.meta
            .rel_types
            .get(rel_type)
            .map_or(0, |t| self.meta.type_counts[t as usize] as usize)
    }

    fn schema_index_stats(&self, entity: IndexEntity, label: &str, properties: &[String]) -> Option<IndexStats> {
        let ix = self.meta.find_index(entity, label, properties)?;
        Some(IndexStats {
            entries: ix.entries as usize,
            distinct: ix.distinct as usize,
        })
    }

    fn property_keys(&self) -> Vec<String> {
        let mut out = self.meta.keys.names.clone();
        out.sort();
        out
    }

    fn index_fingerprint(&self) -> u64 {
        crate::store::fingerprint(self.meta.indexes.iter().map(|ix| &ix.def).chain(&self.meta.engine_indexes))
    }

    fn indexes(&self) -> Vec<IndexDef> {
        let mut out: Vec<IndexDef> = self.meta.indexes.iter().map(|ix| ix.def.clone()).collect();
        out.extend(self.meta.engine_indexes.iter().cloned());
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    fn constraints(&self) -> Vec<ConstraintDef> {
        let mut out = self.meta.constraints.clone();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    fn schema_index_seek(
        &self,
        entity: IndexEntity,
        label: &str,
        properties: &[String],
        values: &[Value],
    ) -> Result<Option<Vec<u64>>> {
        self.reader(|r| r.index_seek(entity, label, properties, values))
    }

    fn schema_index_range(
        &self,
        entity: IndexEntity,
        label: &str,
        property: &str,
        range: &ValueRange,
    ) -> Result<Option<Vec<u64>>> {
        self.reader(|r| r.index_range(entity, label, property, range))
    }
    };
}

impl GraphStore for PersistentGraph {
    persistent_reads!();

    fn create_node(&mut self, labels: &[String], props: BTreeMap<String, Value>) -> Result<NodeId> {
        let id = self.writer(|t| t.create_node(labels, props))?;
        self.changes.node_structure(id);
        Ok(id)
    }

    fn create_relationship(
        &mut self,
        start: NodeId,
        end: NodeId,
        rel_type: &str,
        props: BTreeMap<String, Value>,
    ) -> Result<RelId> {
        let id = self.writer(|t| t.create_rel(start, end, rel_type, props))?;
        self.changes.rel_structure(id);
        Ok(id)
    }

    fn delete_node(&mut self, id: NodeId, detach: bool) -> Result<bool> {
        // A detaching delete removes the relationships inside the transaction.
        let attached = if detach { self.expand_all(id, Direction::Both, &[])? } else { Vec::new() };
        let deleted = self.writer(|t| t.delete_node(id, detach))?;
        if deleted {
            self.changes.node_structure(id);
            for e in attached {
                self.changes.rel_structure(e.rel);
            }
        }
        Ok(deleted)
    }

    fn delete_relationship(&mut self, id: RelId) -> Result<bool> {
        let deleted = self.writer(|t| t.delete_rel(id))?;
        if deleted {
            self.changes.rel_structure(id);
        }
        Ok(deleted)
    }

    fn set_node_property(&mut self, id: NodeId, key: &str, value: Value) -> Result<()> {
        self.writer(|t| t.set_node_prop(id, key, value))?;
        self.changes.node(id);
        Ok(())
    }

    fn set_relationship_property(&mut self, id: RelId, key: &str, value: Value) -> Result<()> {
        self.writer(|t| t.set_rel_prop(id, key, value))?;
        self.changes.rel(id);
        Ok(())
    }

    fn append_series(
        &mut self,
        entity: Entity,
        key: &str,
        points: &Arc<Series>,
    ) -> Result<Appended> {
        let done = self.writer(|t| t.append_to(entity, key, points))?;
        self.changes.entity(entity);
        Ok(done)
    }

    fn delete_series_range(
        &mut self,
        entity: Entity,
        key: &str,
        from: Option<i64>,
        to: Option<i64>,
    ) -> Result<usize> {
        let removed = self.writer(|t| t.delete_from(entity, key, from, to))?;
        if removed > 0 {
            self.changes.entity(entity);
        }
        Ok(removed)
    }

    fn add_label(&mut self, id: NodeId, label: &str) -> Result<bool> {
        let added = self.writer(|t| t.add_label(id, label))?;
        if added {
            self.changes.node_structure(id);
        }
        Ok(added)
    }

    fn remove_label(&mut self, id: NodeId, label: &str) -> Result<bool> {
        let removed = self.writer(|t| t.remove_label(id, label))?;
        if removed {
            self.changes.node_structure(id);
        }
        Ok(removed)
    }

    fn create_index(&mut self, def: IndexDef) -> Result<()> {
        self.writer(|t| t.create_index(def))
    }

    fn drop_index(&mut self, name: &str) -> Result<bool> {
        self.writer(|t| t.drop_index(name))
    }

    fn create_constraint(&mut self, def: ConstraintDef) -> Result<()> {
        self.writer(|t| {
            def.check_new(&t.m.constraints)?;
            t.m.constraints.push(def);
            Ok(())
        })
    }

    fn drop_constraint(&mut self, name: &str) -> Result<bool> {
        self.writer(|t| {
            let before = t.m.constraints.len();
            t.m.constraints.retain(|c| c.name != name);
            Ok(t.m.constraints.len() < before)
        })
    }

    fn snapshot(&self) -> Option<Snapshot> {
        Some(Arc::new(self.persistent_snapshot()))
    }

    fn backup(&self, dest: &Path) -> Result<crate::BackupInfo> {
        self.persistent_snapshot().write_backup(dest)
    }

    fn check(&self) -> Result<crate::CheckReport> {
        self.persistent_snapshot().check_store()
    }

    fn begin(&mut self) -> Result<()> {
        self.writable()?;
        if self.saved.is_some() {
            return Err(Error::Runtime("a transaction is already open".into()));
        }
        self.saved = Some(self.meta.clone());
        self.pager_mut().begin();
        self.changes.begin();
        Ok(())
    }

    fn commit(&mut self) -> Result<()> {
        let Some(saved) = self.saved.take() else {
            return Ok(());
        };
        self.changes.commit();
        if !self.pager_mut().changed() && self.meta == saved {
            self.pager_mut().rollback(); // nothing to undo; just ends the transaction
            return Ok(());
        }
        self.meta.seq = saved.seq + 1;
        let mut header = Encoder::new();
        self.meta.encode(&mut header);
        let sync = self.opts.sync == SyncPolicy::EveryCommit;
        let committed = self.pager_mut().commit(&header.buf, sync);
        if let Err(e) = committed {
            self.meta = saved;
            return Err(e);
        }
        let limit = self.opts.checkpoint_after_bytes;
        if limit > 0 && self.pager_mut().wal_len() > limit {
            // The commit is durable already; a failed checkpoint only leaves a longer
            // log, and is retried after the next commit.
            let _ = self.checkpoint();
        }
        Ok(())
    }

    fn rollback(&mut self) {
        if let Some(saved) = self.saved.take() {
            self.meta = saved;
        }
        self.pager_mut().rollback();
        self.changes.rollback();
    }

    fn take_changes(&mut self) -> crate::Changes {
        self.changes.take()
    }

    fn pending_changes(&self) -> crate::Changes {
        self.changes.pending()
    }

    fn data_dir(&self) -> Option<&Path> {
        Some(&self.opts.dir)
    }

    fn checkpoint(&mut self) -> Result<()> {
        if self.saved.is_some() {
            return Err(Error::Runtime(
                "cannot checkpoint while a transaction is open".into(),
            ));
        }
        self.writable()?;
        let mut p = self.pager.exclusive();
        p.flush_all()?;
        write_meta(&self.opts.dir, &self.meta)?;
        p.reset_wal()
    }

    fn describe(&self) -> String {
        let sync = match self.opts.sync {
            SyncPolicy::EveryCommit => "fsync per commit",
            SyncPolicy::OsBuffered => "OS-buffered",
        };
        format!(
            "persistent: paged files in {} ({} MiB page cache, {sync})",
            self.opts.dir.display(),
            self.opts.cache_bytes >> 20
        )
    }
}

impl PersistentSnapshot {
    pub(super) fn at(&self) -> Option<u64> {
        Some(self.at)
    }

    pub(super) fn reader<T>(&self, f: impl FnOnce(&mut Rd<PageReader>) -> Result<T>) -> Result<T> {
        let mut p = PageReader::new(&self.pager, self.at());
        f(&mut Rd {
            p: &mut p,
            m: &self.meta,
        })
    }

    pub(super) fn type_filter(&self, types: &[String]) -> Option<Option<Vec<Token>>> {
        if types.is_empty() {
            return Some(None);
        }
        let t: Vec<Token> = types.iter().filter_map(|t| self.meta.rel_types.get(t)).collect();
        (!t.is_empty()).then_some(Some(t))
    }
}

pub(super) fn read_only() -> Error {
    Error::Runtime("a snapshot is read-only".into())
}

impl GraphStore for PersistentSnapshot {
    persistent_reads!();

    fn create_node(&mut self, _: &[String], _: BTreeMap<String, Value>) -> Result<NodeId> {
        Err(read_only())
    }

    fn create_relationship(&mut self, _: NodeId, _: NodeId, _: &str, _: BTreeMap<String, Value>) -> Result<RelId> {
        Err(read_only())
    }

    fn delete_node(&mut self, _: NodeId, _: bool) -> Result<bool> {
        Err(read_only())
    }

    fn delete_relationship(&mut self, _: RelId) -> Result<bool> {
        Err(read_only())
    }

    fn set_node_property(&mut self, _: NodeId, _: &str, _: Value) -> Result<()> {
        Err(read_only())
    }

    fn set_relationship_property(&mut self, _: RelId, _: &str, _: Value) -> Result<()> {
        Err(read_only())
    }

    fn add_label(&mut self, _: NodeId, _: &str) -> Result<bool> {
        Err(read_only())
    }

    fn remove_label(&mut self, _: NodeId, _: &str) -> Result<bool> {
        Err(read_only())
    }

    fn begin(&mut self) -> Result<()> {
        Err(read_only())
    }

    fn commit(&mut self) -> Result<()> {
        Ok(())
    }

    fn rollback(&mut self) {}

    fn describe(&self) -> String {
        self.description.clone()
    }

    fn backup(&self, dest: &Path) -> Result<crate::BackupInfo> {
        self.write_backup(dest)
    }

    fn check(&self) -> Result<crate::CheckReport> {
        self.check_store()
    }
}

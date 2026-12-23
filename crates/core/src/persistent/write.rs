//! Write access inside a transaction ([`Tx`]).

use super::*;

/// Write access, inside an open transaction.
pub(super) struct Tx<'a> {
    pub(super) p: &'a mut Pager,
    pub(super) m: &'a mut Meta,
    pub(super) dense_threshold: u32,
}

impl Tx<'_> {
    pub(super) fn rd(&mut self) -> Rd<'_> {
        Rd {
            p: &mut *self.p,
            m: &*self.m,
        }
    }

    pub(super) fn write_node_rec(&mut self, id: u64, rec: Option<&NodeRec>) -> Result<()> {
        let (k, o) = locate(NODES, id, NODE_REC);
        let b = &mut self.p.write(k)?[o..o + NODE_REC];
        match rec {
            Some(r) => r.encode(b),
            None => b.fill(0),
        }
        Ok(())
    }

    pub(super) fn write_rel_rec(&mut self, id: u64, rec: Option<&RelRec>) -> Result<()> {
        let (k, o) = locate(RELS, id, REL_REC);
        let b = &mut self.p.write(k)?[o..o + REL_REC];
        match rec {
            Some(r) => r.encode(b),
            None => b.fill(0),
        }
        Ok(())
    }

    pub(super) fn node(&mut self, id: u64) -> Result<NodeRec> {
        self.rd()
            .node(NodeId(id))?
            .ok_or_else(|| corrupt(format!("relationship endpoint {id} is missing")))
    }

    // ---- relationship groups and lists ----

    pub(super) fn write_group(&mut self, g: u64, rec: &GroupRec) -> Result<()> {
        let (k, o) = locate(GROUPS, g, GROUP_REC);
        rec.encode(&mut self.p.write(k)?[o..o + GROUP_REC]);
        Ok(())
    }

    pub(super) fn alloc_group(&mut self) -> Result<u64> {
        let a = &mut self.m.groups;
        if a.free == 0 {
            a.next += 1;
            return Ok(a.next - 1);
        }
        let g = a.free;
        let (k, o) = locate(GROUPS, g, GROUP_REC);
        let next = self.p.read(k, |b| get64(b, o + 8))?;
        if next >= self.m.groups.next {
            return Err(corrupt("group free list out of range"));
        }
        self.m.groups.free = next;
        Ok(g)
    }

    pub(super) fn free_group(&mut self, g: u64) -> Result<()> {
        let (k, o) = locate(GROUPS, g, GROUP_REC);
        let page = self.p.write(k)?;
        page[o..o + GROUP_REC].fill(0);
        put64(page, o + 8, self.m.groups.free);
        self.m.groups.free = g;
        Ok(())
    }

    /// The owner of `node`'s lists for type `t`: the node if it is sparse, else its group
    /// for `t`. A missing group is created in type order if `create`, else it is an error.
    pub(super) fn owner(&mut self, node: u64, t: Token, create: bool) -> Result<Owner> {
        let n = self.node(node)?;
        if !n.dense {
            return Ok(Owner::Node(node));
        }
        let (mut prev, mut g, mut steps) = (0u64, n.first_out, 0u64);
        while g != 0 {
            let rec = self.rd().group(g)?;
            if rec.rel_type == t {
                return Ok(Owner::Group { node, group: g });
            }
            if rec.rel_type > t {
                break;
            }
            steps += 1;
            if steps >= self.m.groups.next {
                return Err(corrupt("relationship group chain has a cycle"));
            }
            (prev, g) = (g, rec.next);
        }
        if !create {
            return Err(corrupt(format!("node {node} has no relationship group for type {t}")));
        }
        let new = self.alloc_group()?;
        self.write_group(
            new,
            &GroupRec {
                rel_type: t,
                next: g,
                ..GroupRec::default()
            },
        )?;
        if prev == 0 {
            let mut n = self.node(node)?;
            n.first_out = new;
            self.write_node_rec(node, Some(&n))?;
        } else {
            let mut p = self.rd().group(prev)?;
            p.next = new;
            self.write_group(prev, &p)?;
        }
        Ok(Owner::Group { node, group: new })
    }

    /// `(first, last)` of the outgoing (`out`) or incoming list of `o`.
    pub(super) fn ends(&mut self, o: Owner, out: bool) -> Result<(u64, u64)> {
        Ok(match o {
            Owner::Node(n) => {
                let r = self.node(n)?;
                if out { (r.first_out, r.last_out) } else { (r.first_in, r.last_in) }
            }
            Owner::Group { group, .. } => {
                let g = self.rd().group(group)?;
                if out { (g.first_out, g.last_out) } else { (g.first_in, g.last_in) }
            }
        })
    }

    /// Sets the ends of a list of `o` and adds `delta` to its degree; for a group, to the
    /// node's total degree as well.
    pub(super) fn set_ends(&mut self, o: Owner, out: bool, ends: (u64, u64), delta: i32) -> Result<()> {
        let node = match o {
            Owner::Node(n) => n,
            Owner::Group { node, group } => {
                let mut g = self.rd().group(group)?;
                if out {
                    (g.first_out, g.last_out) = ends;
                    add_degree(&mut g.out_deg, delta)?;
                } else {
                    (g.first_in, g.last_in) = ends;
                    add_degree(&mut g.in_deg, delta)?;
                }
                self.write_group(group, &g)?;
                node
            }
        };
        let mut r = self.node(node)?;
        if let Owner::Node(_) = o {
            if out {
                (r.first_out, r.last_out) = ends;
            } else {
                (r.first_in, r.last_in) = ends;
            }
        }
        add_degree(if out { &mut r.out_deg } else { &mut r.in_deg }, delta)?;
        self.write_node_rec(node, Some(&r))
    }

    /// Appends relationship `id` (its record already written) to a list of `o`.
    pub(super) fn append(&mut self, o: Owner, id: u64, out: bool) -> Result<()> {
        let link = id + 1;
        let (first, last) = self.ends(o, out)?;
        let mut r = self.rd().live_rel(link)?;
        if out {
            (r.prev_out, r.next_out) = (last, 0);
        } else {
            (r.prev_in, r.next_in) = (last, 0);
        }
        self.write_rel_rec(id, Some(&r))?;
        if last != 0 {
            let mut p = self.rd().live_rel(last)?;
            if out {
                p.next_out = link;
            } else {
                p.next_in = link;
            }
            self.write_rel_rec(last - 1, Some(&p))?;
        }
        self.set_ends(o, out, (if first == 0 { link } else { first }, link), 1)
    }

    /// Unlinks relationship `id` from a list of `o`. Records are re-read before they are
    /// changed, because a self-loop sits on both lists of its node.
    pub(super) fn unlink(&mut self, o: Owner, id: u64, out: bool) -> Result<()> {
        let r = self.rd().live_rel(id + 1)?;
        let (prev, next) = if out { (r.prev_out, r.next_out) } else { (r.prev_in, r.next_in) };
        if prev != 0 {
            let mut x = self.rd().live_rel(prev)?;
            if out {
                x.next_out = next;
            } else {
                x.next_in = next;
            }
            self.write_rel_rec(prev - 1, Some(&x))?;
        }
        if next != 0 {
            let mut x = self.rd().live_rel(next)?;
            if out {
                x.prev_out = prev;
            } else {
                x.prev_in = prev;
            }
            self.write_rel_rec(next - 1, Some(&x))?;
        }
        let (first, last) = self.ends(o, out)?;
        let ends = (
            if prev == 0 { next } else { first },
            if next == 0 { prev } else { last },
        );
        self.set_ends(o, out, ends, -1)
    }

    pub(super) fn add_loops(&mut self, o: Owner, delta: i32) -> Result<()> {
        if let Owner::Group { group, .. } = o {
            let mut g = self.rd().group(group)?;
            add_degree(&mut g.loops, delta)?;
            self.write_group(group, &g)?;
        }
        Ok(())
    }

    /// Removes a group that no longer holds relationships from its node's chain.
    pub(super) fn drop_group_if_empty(&mut self, o: Owner) -> Result<()> {
        let Owner::Group { node, group } = o else {
            return Ok(());
        };
        let g = self.rd().group(group)?;
        if g.out_deg > 0 || g.in_deg > 0 {
            return Ok(());
        }
        let mut n = self.node(node)?;
        if n.first_out == group {
            n.first_out = g.next;
            self.write_node_rec(node, Some(&n))?;
        } else {
            let prev = self
                .rd()
                .groups(&n)?
                .into_iter()
                .find(|(_, p)| p.next == group)
                .ok_or_else(|| corrupt(format!("relationship group {group} is not linked")))?;
            let mut p = prev.1;
            p.next = g.next;
            self.write_group(prev.0, &p)?;
        }
        self.free_group(group)
    }

    /// Turns a sparse node with more than `dense_threshold` relationships into a dense
    /// one, by re-appending its relationships (in their order) to per-type groups.
    pub(super) fn densify_if_needed(&mut self, node: u64) -> Result<()> {
        let n = self.node(node)?;
        if n.dense || u64::from(n.out_deg) + u64::from(n.in_deg) <= u64::from(self.dense_threshold) {
            return Ok(());
        }
        let outs = self.rd().chain(n.first_out, true)?;
        let ins = self.rd().chain(n.first_in, false)?;
        let mut d = n;
        d.dense = true;
        (d.first_out, d.last_out, d.first_in, d.last_in) = (0, 0, 0, 0);
        (d.out_deg, d.in_deg) = (0, 0); // re-counted by `append`
        self.write_node_rec(node, Some(&d))?;
        for (rel, r) in outs {
            let o = self.owner(node, r.rel_type, true)?;
            self.append(o, rel.0, true)?;
        }
        for (rel, r) in ins {
            let o = self.owner(node, r.rel_type, true)?;
            self.append(o, rel.0, false)?;
            if r.start == r.end {
                self.add_loops(o, 1)?;
            }
        }
        Ok(())
    }

    // ---- blobs ----

    pub(super) fn alloc_block(&mut self) -> Result<u64> {
        let a = &mut self.m.blobs;
        if a.free == 0 {
            a.next += 1;
            return Ok(a.next - 1);
        }
        let b = a.free;
        let (k, o) = locate(BLOBS, b, BLOCK);
        let next = self.p.read(k, |p| get64(p, o))?;
        self.m.blobs.free = next;
        Ok(b)
    }

    pub(super) fn free_block(&mut self, b: u64) -> Result<()> {
        let (k, o) = locate(BLOBS, b, BLOCK);
        let page = self.p.write(k)?;
        page[o..o + BLOCK].fill(0);
        put64(page, o, self.m.blobs.free);
        self.m.blobs.free = b;
        Ok(())
    }

    pub(super) fn block_ids(&mut self, first: u64) -> Result<Vec<u64>> {
        let mut ids = Vec::new();
        let mut b = first;
        while b != 0 {
            if ids.len() as u64 >= self.m.blobs.next {
                return Err(corrupt("blob chain has a cycle"));
            }
            ids.push(b);
            b = self.rd().block(b)?.0;
        }
        Ok(ids)
    }

    /// Replaces the blob at `old` (`0` = none) with `data`, reusing its blocks.
    /// Returns the new blob pointer (`0` for empty data).
    pub(super) fn write_blob(&mut self, old: u64, data: &[u8]) -> Result<u64> {
        let old_blocks = self.block_ids(old)?;
        let mut content = Vec::with_capacity(4 + data.len());
        if !data.is_empty() {
            let len = u32::try_from(data.len())
                .map_err(|_| Error::Storage("entity properties exceed 4 GiB".into()))?;
            content.extend_from_slice(&len.to_le_bytes());
            content.extend_from_slice(data);
        }
        let chunks: Vec<&[u8]> = content.chunks(BLOCK_PAYLOAD).collect();
        let mut ids = Vec::with_capacity(chunks.len());
        for i in 0..chunks.len() {
            ids.push(match old_blocks.get(i) {
                Some(&b) => b,
                None => self.alloc_block()?,
            });
        }
        for &b in old_blocks.iter().skip(chunks.len()) {
            self.free_block(b)?;
        }
        for (i, chunk) in chunks.iter().enumerate() {
            let mut block = [0; BLOCK];
            put64(&mut block, 0, ids.get(i + 1).copied().unwrap_or(0));
            block[8..8 + chunk.len()].copy_from_slice(chunk);
            let (k, o) = locate(BLOBS, ids[i], BLOCK);
            // A page is logged only if something in it changes.
            if i >= old_blocks.len() || self.p.read(k, |page| page[o..o + BLOCK] != block)? {
                self.p.write(k)?[o..o + BLOCK].copy_from_slice(&block);
            }
        }
        Ok(ids.first().copied().unwrap_or(0))
    }

    // ---- nodes ----

    pub(super) fn index_entries(&self, id: u64, nd: &NodeData) -> Vec<(usize, Vec<u8>)> {
        self.m
            .indexes
            .iter()
            .enumerate()
            .filter(|(_, ix)| ix.def.entity == IndexEntity::Node && nd.labels.contains(&ix.label))
            .filter_map(|(i, ix)| ix_entry(ix, &nd.props, id).map(|k| (i, k)))
            .collect()
    }

    /// Whether some relationship index covers relationships of type `t`.
    pub(super) fn has_rel_index(&self, t: Token) -> bool {
        self.m
            .indexes
            .iter()
            .any(|ix| ix.def.entity == IndexEntity::Relationship && ix.label == t)
    }

    pub(super) fn rel_index_entries(&self, id: u64, t: Token, props: &Props) -> Vec<(usize, Vec<u8>)> {
        self.m
            .indexes
            .iter()
            .enumerate()
            .filter(|(_, ix)| ix.def.entity == IndexEntity::Relationship && ix.label == t)
            .filter_map(|(i, ix)| ix_entry(ix, props, id).map(|k| (i, k)))
            .collect()
    }

    /// Replaces index entries `before` with `after` (unchanged ones are left alone).
    pub(super) fn swap_index_entries(&mut self, before: &[(usize, Vec<u8>)], after: &[(usize, Vec<u8>)]) -> Result<()> {
        for e in before.iter().filter(|e| !after.contains(e)) {
            self.index_remove(e.0, &e.1)?;
        }
        for e in after.iter().filter(|e| !before.contains(e)) {
            self.index_add(e.0, &e.1)?;
        }
        Ok(())
    }

    /// Moves node `id` from `old` to `new` contents: label index, label counts,
    /// property indexes and blob. Writes the record (marking it live). Long series that
    /// `new` holds as values go to pages of their own; those that it lacks must be freed.
    pub(super) fn update_node(
        &mut self,
        id: u64,
        rec: &mut NodeRec,
        old: &NodeData,
        mut new: NodeData,
    ) -> Result<()> {
        self.move_out(&mut new.props)?;
        for &l in &old.labels {
            if !new.labels.contains(&l) {
                btree::remove(self.p, self.m.label_tree, &label_key(l, id))?;
                self.m.label_counts[l as usize] -= 1;
            }
        }
        for &l in &new.labels {
            if !old.labels.contains(&l) {
                btree::insert(
                    self.p,
                    &mut self.m.index_pages,
                    &mut self.m.label_tree,
                    &label_key(l, id),
                )?;
                self.m.label_counts[l as usize] += 1;
            }
        }
        if !self.m.indexes.is_empty() {
            let before = self.index_entries(id, old);
            let after = self.index_entries(id, &new);
            self.swap_index_entries(&before, &after)?;
        }
        let blob = self.write_blob(rec.blob, &encode_node(&new)?)?;
        if blob == 0 || blob != rec.blob {
            rec.blob = blob;
            self.write_node_rec(id, Some(rec))?;
        }
        Ok(())
    }

    pub(super) fn intern_props(&mut self, props: BTreeMap<String, Value>) -> Result<Props> {
        for (k, v) in &props {
            check_storable(k, v)?;
        }
        Ok(props
            .into_iter()
            .filter(|(_, v)| !v.is_null())
            .map(|(k, v)| (self.m.keys.intern(&k), Stored::Value(v)))
            .collect())
    }

    pub(super) fn create_node(
        &mut self,
        labels: &[String],
        props: BTreeMap<String, Value>,
    ) -> Result<NodeId> {
        let props = self.intern_props(props)?;
        let mut tokens: Vec<Token> = Vec::with_capacity(labels.len());
        for l in labels {
            let t = self.m.intern_label(l);
            if !tokens.contains(&t) {
                tokens.push(t);
            }
        }
        let id = self.m.next_node;
        self.m.next_node += 1;
        self.m.node_count += 1;
        let new = NodeData {
            labels: tokens,
            props,
        };
        self.update_node(id, &mut NodeRec::default(), &NodeData::default(), new)?;
        Ok(NodeId(id))
    }

    pub(super) fn delete_node(&mut self, id: NodeId, detach: bool) -> Result<bool> {
        let Some(rec) = self.rd().node(id)? else {
            return Ok(false);
        };
        if rec.out_deg > 0 || rec.in_deg > 0 {
            if !detach {
                return Err(Error::Constraint(format!(
                    "cannot delete node {id} because it still has relationships; delete them first or use DETACH DELETE"
                )));
            }
            // Each relationship is unlinked from its other end only; this node's own lists
            // (and groups) go away with it, instead of being maintained one by one.
            let groups = self.rd().groups(&rec)?;
            for r in self.rd().attached(&rec)? {
                self.remove_rel(r, Some(id.0))?;
            }
            for (g, _) in groups {
                self.free_group(g)?;
            }
        }
        let mut rec = self.node(id.0)?;
        let data = self.rd().node_data(&rec)?;
        self.free_series(data.props.values())?;
        self.update_node(id.0, &mut rec, &data, NodeData::default())?;
        self.write_node_rec(id.0, None)?;
        self.m.node_count -= 1;
        Ok(true)
    }

    pub(super) fn set_node_prop(&mut self, id: NodeId, key: &str, value: Value) -> Result<()> {
        check_storable(key, &value)?;
        let Some(mut rec) = self.rd().node(id)? else {
            return Err(missing_node(id));
        };
        let k = self.m.keys.intern(key);
        let old = self.rd().node_data(&rec)?;
        let mut new = old.clone();
        if value.is_null() {
            new.props.remove(&k);
        } else {
            new.props.insert(k, Stored::Value(value));
        }
        if new != old {
            // Before the new value is written, which can use its pages.
            self.free_series(old.props.get(&k))?;
            self.update_node(id.0, &mut rec, &old, new)?;
        }
        Ok(())
    }

    pub(super) fn add_label(&mut self, id: NodeId, label: &str) -> Result<bool> {
        let Some(mut rec) = self.rd().node(id)? else {
            return Err(missing_node(id));
        };
        let t = self.m.intern_label(label);
        let old = self.rd().node_data(&rec)?;
        if old.labels.contains(&t) {
            return Ok(false);
        }
        let mut new = old.clone();
        new.labels.push(t);
        self.update_node(id.0, &mut rec, &old, new)?;
        Ok(true)
    }

    pub(super) fn remove_label(&mut self, id: NodeId, label: &str) -> Result<bool> {
        let Some(mut rec) = self.rd().node(id)? else {
            return Err(missing_node(id));
        };
        let Some(t) = self.m.labels.get(label) else {
            return Ok(false);
        };
        let old = self.rd().node_data(&rec)?;
        if !old.labels.contains(&t) {
            return Ok(false);
        }
        let mut new = old.clone();
        new.labels.retain(|l| *l != t);
        self.update_node(id.0, &mut rec, &old, new)?;
        Ok(true)
    }

    // ---- relationships ----

    pub(super) fn create_rel(
        &mut self,
        start: NodeId,
        end: NodeId,
        rel_type: &str,
        props: BTreeMap<String, Value>,
    ) -> Result<RelId> {
        if self.rd().node(start)?.is_none() {
            return Err(missing_node(start));
        }
        if self.rd().node(end)?.is_none() {
            return Err(missing_node(end));
        }
        let mut props = self.intern_props(props)?;
        self.move_out(&mut props)?;
        let t = self.m.intern_type(rel_type);
        let id = self.m.next_rel;
        self.m.next_rel += 1;
        self.m.rel_count += 1;
        self.m.type_counts[t as usize] += 1;

        let r = RelRec {
            rel_type: t,
            start: start.0,
            end: end.0,
            blob: self.write_blob(0, &encode_rel_props(&props)?)?,
            ..RelRec::default()
        };

        self.write_rel_rec(id, Some(&r))?;
        if self.has_rel_index(t) {
            let after = self.rel_index_entries(id, t, &props);
            self.swap_index_entries(&[], &after)?;
        }
        let so = self.owner(start.0, t, true)?;
        self.append(so, id, true)?;
        let eo = self.owner(end.0, t, true)?;
        self.append(eo, id, false)?;
        if start == end {
            self.add_loops(so, 1)?;
        }
        self.densify_if_needed(start.0)?;
        if end != start {
            self.densify_if_needed(end.0)?;
        }
        Ok(RelId(id))
    }

    pub(super) fn delete_rel(&mut self, id: RelId) -> Result<bool> {
        self.remove_rel(id, None)
    }

    /// Deletes relationship `id`. Its lists on node `dying` (a node being detach-deleted)
    /// are left as they are: the caller discards them as a whole.
    pub(super) fn remove_rel(&mut self, id: RelId, dying: Option<u64>) -> Result<bool> {
        let Some(r) = self.rd().rel(id)? else {
            return Ok(false);
        };
        let mut owners: Vec<Owner> = Vec::with_capacity(2);
        if dying != Some(r.start) {
            let so = self.owner(r.start, r.rel_type, false)?;
            self.unlink(so, id.0, true)?;
            if r.start == r.end {
                self.add_loops(so, -1)?;
            }
            owners.push(so);
        }
        if dying != Some(r.end) {
            let eo = self.owner(r.end, r.rel_type, false)?;
            self.unlink(eo, id.0, false)?;
            if !owners.contains(&eo) {
                owners.push(eo);
            }
        }
        for o in owners {
            self.drop_group_if_empty(o)?;
        }
        if self.m.series != PageAlloc::default() {
            let props = self.rd().rel_props(&r)?;
            self.free_series(props.values())?;
        }
        if self.has_rel_index(r.rel_type) {
            let props = self.rd().rel_props(&r)?;
            let before = self.rel_index_entries(id.0, r.rel_type, &props);
            self.swap_index_entries(&before, &[])?;
        }

        self.write_blob(r.blob, &[])?;
        self.write_rel_rec(id.0, None)?;
        self.m.rel_count -= 1;
        self.m.type_counts[r.rel_type as usize] -= 1;
        Ok(true)
    }

    pub(super) fn set_rel_prop(&mut self, id: RelId, key: &str, value: Value) -> Result<()> {
        check_storable(key, &value)?;
        let Some(rec) = self.rd().rel(id)? else {
            return Err(missing_rel(id));
        };
        let k = self.m.keys.intern(key);
        let old = self.rd().rel_props(&rec)?;
        let mut new = old.clone();
        if value.is_null() {
            new.remove(&k);
        } else {
            new.insert(k, Stored::Value(value));
        }
        if new != old {
            self.free_series(old.get(&k))?;
        }
        self.update_rel(id.0, rec, &old, new)
    }

    /// Moves relationship `id` from properties `old` to `new`, if they differ: property
    /// indexes and blob. For long series see [`Self::update_node`].
    pub(super) fn update_rel(
        &mut self,
        id: u64,
        mut rec: RelRec,
        old: &Props,
        mut new: Props,
    ) -> Result<()> {
        if new == *old {
            return Ok(());
        }
        self.move_out(&mut new)?;
        if self.has_rel_index(rec.rel_type) {
            let before = self.rel_index_entries(id, rec.rel_type, old);
            let after = self.rel_index_entries(id, rec.rel_type, &new);
            self.swap_index_entries(&before, &after)?;
        }
        let blob = self.write_blob(rec.blob, &encode_rel_props(&new)?)?;
        if blob != rec.blob {
            rec.blob = blob;
            self.write_rel_rec(id, Some(&rec))?;
        }
        Ok(())
    }

    // ---- indexes ----

    pub(super) fn create_index(&mut self, def: IndexDef) -> Result<()> {
        let mut existing: Vec<IndexDef> = self.m.indexes.iter().map(|ix| ix.def.clone()).collect();
        existing.extend(self.m.engine_indexes.iter().cloned());
        def.check_new(&existing)?;
        if def.is_engine_kept() {
            self.m.engine_indexes.push(def);
            return Ok(());
        }
        let entity = def.entity;
        let label = match entity {
            IndexEntity::Node => self.m.intern_label(&def.label),
            IndexEntity::Relationship => self.m.intern_type(&def.label),
        };
        let keys = def.properties.iter().map(|p| self.m.keys.intern(p)).collect();
        self.m.indexes.push(IndexMeta {
            def,
            label,
            keys,
            root: 0,
            entries: 0,
            distinct: 0,
        });
        let i = self.m.indexes.len() - 1;
        if entity == IndexEntity::Relationship {
            for id in 0..self.m.next_rel {
                let Some(rec) = self.rd().rel(RelId(id))? else { continue };
                if rec.rel_type != label {
                    continue;
                }
                let props = self.rd().rel_props(&rec)?;
                if let Some(k) = ix_entry(&self.m.indexes[i], &props, id) {
                    self.index_add(i, &k)?;
                }
            }
            return Ok(());
        }
        // Walk the label in batches; the label tree is not changed while the new index
        // tree is filled, so the cursor stays valid.
        let mut cursor = btree::Cursor::new(self.m.label_tree, &label.to_be_bytes());
        let mut batch = Vec::new();
        while !cursor.done() {
            batch.clear();
            cursor.next_batch(self.p, SCAN_BATCH, |k| batch.push(label_key_node(k)))?;
            for &id in &batch {
                let Some(rec) = self.rd().node(NodeId(id))? else {
                    return Err(corrupt(format!("label index lists missing node {id}")));
                };
                let props = self.rd().node_data(&rec)?.props;
                if let Some(k) = ix_entry(&self.m.indexes[i], &props, id) {
                    self.index_add(i, &k)?;
                }
            }
        }
        Ok(())
    }

    /// Adds an entry key (value key + entity id) to index `i`, keeping its counts.
    pub(super) fn index_add(&mut self, i: usize, key: &[u8]) -> Result<()> {
        let m = &mut *self.m;
        let change = btree::insert_sharing(self.p, &mut m.index_pages, &mut m.indexes[i].root, key, key.len() - 8)?;
        if change.changed {
            m.indexes[i].entries += 1;
            m.indexes[i].distinct += u64::from(!change.shared);
        }
        Ok(())
    }

    /// Removes an entry key from index `i`, keeping its counts.
    pub(super) fn index_remove(&mut self, i: usize, key: &[u8]) -> Result<()> {
        let change = btree::remove_sharing(self.p, self.m.indexes[i].root, key, key.len() - 8)?;
        if change.changed {
            let ix = &mut self.m.indexes[i];
            ix.entries = ix.entries.saturating_sub(1);
            if !change.shared {
                ix.distinct = ix.distinct.saturating_sub(1);
            }
        }
        Ok(())
    }

    pub(super) fn drop_index(&mut self, name: &str) -> Result<bool> {
        if let Some(pos) = self.m.engine_indexes.iter().position(|d| d.name == name) {
            self.m.engine_indexes.remove(pos);
            return Ok(true);
        }
        let Some(pos) = self.m.indexes.iter().position(|ix| ix.def.name == name) else {
            return Ok(false);
        };
        let ix = self.m.indexes.remove(pos);
        btree::destroy(self.p, &mut self.m.index_pages, ix.root)?;
        Ok(true)
    }
}

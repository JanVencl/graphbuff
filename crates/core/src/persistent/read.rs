//! Read access to records and blobs ([`Rd`]).

use super::*;
use crate::Entity;

/// Read access: the page cache (held by the writer, or a [`PageReader`]) and the metadata.
pub(super) struct Rd<'a, P = Pager> {
    pub(super) p: &'a mut P,
    pub(super) m: &'a Meta,
}

impl<P: PageRead> Rd<'_, P> {
    pub(super) fn node(&mut self, id: NodeId) -> Result<Option<NodeRec>> {
        if id.0 >= self.m.next_node {
            return Ok(None);
        }
        let (k, o) = locate(NODES, id.0, NODE_REC);
        self.p.read(k, |b| NodeRec::decode(&b[o..o + NODE_REC]))
    }

    pub(super) fn rel(&mut self, id: RelId) -> Result<Option<RelRec>> {
        if id.0 >= self.m.next_rel {
            return Ok(None);
        }
        let (k, o) = locate(RELS, id.0, REL_REC);
        self.p.read(k, |b| RelRec::decode(&b[o..o + REL_REC]))
    }

    pub(super) fn live_rel(&mut self, link: u64) -> Result<RelRec> {
        self.rel(RelId(link - 1))?
            .ok_or_else(|| corrupt(format!("adjacency points at missing relationship {}", link - 1)))
    }

    pub(super) fn group(&mut self, g: u64) -> Result<GroupRec> {
        if g == 0 || g >= self.m.groups.next {
            return Err(corrupt(format!("relationship group {g} is out of range")));
        }
        let (k, o) = locate(GROUPS, g, GROUP_REC);
        self.p
            .read(k, |b| GroupRec::decode(&b[o..o + GROUP_REC]))?
            .ok_or_else(|| corrupt(format!("relationship group {g} is not in use")))
    }

    /// The groups of a dense node, in type order.
    pub(super) fn groups(&mut self, n: &NodeRec) -> Result<Vec<(u64, GroupRec)>> {
        let mut out = Vec::new();
        let mut g = if n.dense { n.first_out } else { 0 };
        while g != 0 {
            if out.len() as u64 >= self.m.groups.next {
                return Err(corrupt("relationship group chain has a cycle"));
            }
            let rec = self.group(g)?;
            out.push((g, rec));
            g = rec.next;
        }
        Ok(out)
    }

    /// Heads of the lists an expansion of `n` in `dir` walks, outgoing ones first, with
    /// whether each is an outgoing list. For a dense node, only the matching groups.
    pub(super) fn lists(&mut self, n: &NodeRec, dir: Direction, wanted: &Option<Vec<Token>>) -> Result<Vec<(u64, bool)>> {
        let want_out = matches!(dir, Direction::Outgoing | Direction::Both);
        let want_in = matches!(dir, Direction::Incoming | Direction::Both);
        let heads: Vec<(u64, u64)> = if n.dense {
            self.groups(n)?
                .into_iter()
                .filter(|(_, g)| g.matches(wanted))
                .map(|(_, g)| (g.first_out, g.first_in))
                .collect()
        } else {
            vec![(n.first_out, n.first_in)]
        };
        let mut out = Vec::with_capacity(heads.len() * 2);
        if want_out {
            out.extend(heads.iter().map(|h| (h.0, true)));
        }
        if want_in {
            out.extend(heads.iter().map(|h| (h.1, false)));
        }
        Ok(out)
    }

    /// The degree of `node` if it can be read from records without walking a list:
    /// always for a dense node, for a sparse one only untyped in one direction.
    pub(super) fn quick_degree(&mut self, node: NodeId, dir: Direction, wanted: &Option<Vec<Token>>) -> Result<Option<usize>> {
        let Some(n) = self.node(node)? else {
            return Ok(Some(0));
        };
        if n.dense {
            let groups = self.groups(&n)?;
            return Ok(Some(
                groups
                    .iter()
                    .filter(|(_, g)| g.matches(wanted))
                    .map(|(_, g)| g.degree(dir))
                    .sum(),
            ));
        }
        Ok(match (dir, wanted) {
            (Direction::Outgoing, None) => Some(n.out_deg as usize),
            (Direction::Incoming, None) => Some(n.in_deg as usize),
            _ => None,
        })
    }

    /// Every relationship attached to `n` (self-loops once), in no particular order.
    pub(super) fn attached(&mut self, n: &NodeRec) -> Result<Vec<RelId>> {
        let mut out = Vec::new();
        for (head, outgoing) in self.lists(n, Direction::Both, &None)? {
            out.extend(self.chain(head, outgoing)?.into_iter().map(|(r, _)| r));
        }
        out.sort_unstable();
        out.dedup();
        Ok(out)
    }

    pub(super) fn block(&mut self, b: u64) -> Result<(u64, [u8; BLOCK_PAYLOAD])> {
        if b >= self.m.blobs.next {
            return Err(corrupt(format!("blob block {b} is out of range")));
        }
        let (k, o) = locate(BLOBS, b, BLOCK);
        self.p.read(k, |p| {
            let mut payload = [0u8; BLOCK_PAYLOAD];
            payload.copy_from_slice(&p[o + 8..o + BLOCK]);
            (get64(p, o), payload)
        })
    }

    pub(super) fn blob(&mut self, ptr: u64) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut total = 0usize;
        let mut b = ptr;
        let mut first = true;
        while b != 0 {
            let (next, payload) = self.block(b)?;
            if first {
                total = get32(&payload, 0) as usize;
                out.reserve(total);
                out.extend_from_slice(&payload[4..]);
                first = false;
            } else {
                out.extend_from_slice(&payload);
            }
            if out.len() >= total {
                out.truncate(total);
                return Ok(out);
            }
            b = next;
        }
        if ptr != 0 {
            return Err(corrupt(format!("blob {ptr} ends early")));
        }
        Ok(out)
    }

    /// Runs `f` on the bytes of blob `ptr` (none for `0`). A blob in one block is read
    /// in place, without copying it.
    fn with_blob<R>(&mut self, ptr: u64, f: impl FnOnce(&[u8]) -> Result<R>) -> Result<R> {
        if ptr == 0 {
            return f(&[]);
        }
        if ptr >= self.m.blobs.next {
            return Err(corrupt(format!("blob block {ptr} is out of range")));
        }
        let (k, o) = locate(BLOBS, ptr, BLOCK);
        let mut f = Some(f);
        let done = self.p.read(k, |p| {
            let total = get32(p, o + 8) as usize;
            (total <= BLOCK_PAYLOAD - 4).then(|| (f.take().expect("called once"))(&p[o + 12..o + 12 + total]))
        })?;
        match (done, f) {
            (Some(r), _) => r,
            (None, Some(f)) => f(&self.blob(ptr)?),
            (None, None) => unreachable!("`f` runs at most once"),
        }
    }

    pub(super) fn node_data(&mut self, rec: &NodeRec) -> Result<NodeData> {
        let m = self.m;
        self.with_blob(rec.blob, |bytes| {
            if bytes.is_empty() {
                return Ok(NodeData::default());
            }
            let mut d = Decoder::numbered(bytes, "node blob", rec.blob);
            let labels = decode_labels(&mut d, &m.labels)?;
            let props = decode_props(&mut d, &m.keys)?;
            Ok(NodeData { labels, props })
        })
    }

    /// The labels of a node, decoding none of its properties.
    pub(super) fn node_labels(&mut self, rec: &NodeRec) -> Result<Vec<Token>> {
        let m = self.m;
        self.with_blob(rec.blob, |bytes| {
            if bytes.is_empty() {
                return Ok(Vec::new());
            }
            decode_labels(&mut Decoder::numbered(bytes, "node blob", rec.blob), &m.labels)
        })
    }

    /// Whether a node has label `label`, decoding none of its properties.
    pub(super) fn node_has_label(&mut self, rec: &NodeRec, label: Token) -> Result<bool> {
        let m = self.m;
        self.with_blob(rec.blob, |bytes| {
            if bytes.is_empty() {
                return Ok(false);
            }
            let mut d = Decoder::numbered(bytes, "node blob", rec.blob);
            let mut found = false;
            for _ in 0..d.len(4)? {
                found |= decode_token(&mut d, &m.labels)? == label;
            }
            Ok(found)
        })
    }

    /// Property `key` of a node, decoding only that value.
    pub(super) fn node_property(&mut self, rec: &NodeRec, key: Token) -> Result<Option<Value>> {
        let stored = self.stored_node_property(rec, key)?;
        stored.map(|v| self.load(v)).transpose()
    }

    pub(super) fn stored_node_property(
        &mut self,
        rec: &NodeRec,
        key: Token,
    ) -> Result<Option<Stored>> {
        let m = self.m;
        self.with_blob(rec.blob, |bytes| {
            if bytes.is_empty() {
                return Ok(None);
            }
            let mut d = Decoder::numbered(bytes, "node blob", rec.blob);
            for _ in 0..d.len(4)? {
                decode_token(&mut d, &m.labels)?;
            }
            decode_prop(&mut d, &m.keys, key)
        })
    }

    /// Property `key` of a relationship, decoding only that value.
    pub(super) fn rel_property(&mut self, rec: &RelRec, key: Token) -> Result<Option<Value>> {
        let stored = self.stored_rel_property(rec, key)?;
        stored.map(|v| self.load(v)).transpose()
    }

    pub(super) fn stored_rel_property(
        &mut self,
        rec: &RelRec,
        key: Token,
    ) -> Result<Option<Stored>> {
        let m = self.m;
        self.with_blob(rec.blob, |bytes| {
            if bytes.is_empty() {
                return Ok(None);
            }
            decode_prop(&mut Decoder::numbered(bytes, "relationship blob", rec.blob), &m.keys, key)
        })
    }

    pub(super) fn rel_props(&mut self, rec: &RelRec) -> Result<Props> {
        let m = self.m;
        self.with_blob(rec.blob, |bytes| {
            if bytes.is_empty() {
                return Ok(Props::new());
            }
            decode_props(&mut Decoder::numbered(bytes, "relationship blob", rec.blob), &m.keys)
        })
    }

    /// Property `key` of a node or relationship, a long series without its points.
    pub(super) fn stored_property(&mut self, entity: Entity, key: Token) -> Result<Option<Stored>> {
        match entity {
            Entity::Node(id) => match self.node(id)? {
                Some(rec) => self.stored_node_property(&rec, key),
                None => Ok(None),
            },
            Entity::Relationship(id) => match self.rel(id)? {
                Some(rec) => self.stored_rel_property(&rec, key),
                None => Ok(None),
            },
        }
    }

    /// Stored properties by their names, with all of their values.
    pub(super) fn named(&mut self, props: Props) -> Result<BTreeMap<String, Value>> {
        let m = self.m;
        let named = |(k, v)| Ok((m.keys.name(k).to_string(), self.load(v)?));
        props.into_iter().map(named).collect()
    }

    /// The relationships of one adjacency list, in order.
    pub(super) fn chain(&mut self, first: u64, outgoing: bool) -> Result<Vec<(RelId, RelRec)>> {
        let mut out = Vec::new();
        let mut link = first;
        while link != 0 {
            if out.len() as u64 > self.m.rel_count {
                return Err(corrupt("adjacency list has a cycle"));
            }
            let r = self.live_rel(link)?;
            out.push((RelId(link - 1), r));
            link = if outgoing { r.next_out } else { r.next_in };
        }
        Ok(out)
    }

    /// The properties of node or relationship `id`, or `None` if it does not exist.
    pub(super) fn entity_props(&mut self, entity: IndexEntity, id: u64) -> Result<Option<Props>> {
        Ok(match entity {
            IndexEntity::Node => match self.node(NodeId(id))? {
                Some(rec) => Some(self.node_data(&rec)?.props),
                None => None,
            },
            IndexEntity::Relationship => match self.rel(RelId(id))? {
                Some(rec) => Some(self.rel_props(&rec)?),
                None => None,
            },
        })
    }

    pub(super) fn index_seek(
        &mut self,
        entity: IndexEntity,
        label: &str,
        properties: &[String],
        values: &[Value],
    ) -> Result<Option<Vec<u64>>> {
        let Some(ix) = self.m.find_index(entity, label, properties) else {
            return Ok(None);
        };
        if values.len() != properties.len() {
            return Err(Error::Runtime("an index seek needs one value per property".into()));
        }
        if !values.iter().all(is_indexed) {
            return Ok(None);
        }
        if values.iter().any(Value::is_null) {
            return Ok(Some(Vec::new()));
        }
        let (root, keys) = (ix.root, ix.keys.clone());
        let refs: Vec<&Value> = values.iter().collect();
        let (prefix, lossy) = index_value_key(&refs);
        let mut ids = Vec::new();
        btree::scan_prefix(self.p, root, &prefix, |k| {
            ids.push(u64::from_be_bytes(k[k.len() - 8..].try_into().unwrap()));
        })?;
        if lossy {
            let want: Vec<Value> = values.iter().map(index_key).collect();
            let mut kept = Vec::with_capacity(ids.len());
            for id in ids {
                let Some(props) = self.entity_props(entity, id)? else { continue };
                let got: Vec<Option<Value>> = keys.iter().map(|k| props.get(k)?.value().map(index_key)).collect();
                if got.iter().zip(&want).all(|(g, w)| g.as_ref() == Some(w)) {
                    kept.push(id);
                }
            }
            ids = kept;
        }
        Ok(Some(ids))
    }

    pub(super) fn index_range(
        &mut self,
        entity: IndexEntity,
        label: &str,
        property: &str,
        range: &ValueRange,
    ) -> Result<Option<Vec<u64>>> {
        let Some(ix) = self.m.find_index(entity, label, &[property.to_string()]) else {
            return Ok(None);
        };
        let Some((start, end)) = range_keys(range) else {
            return Ok(Some(Vec::new()));
        };
        let mut ids = Vec::new();
        btree::scan_range(self.p, ix.root, &start, end.as_deref(), |k| {
            ids.push(u64::from_be_bytes(k[k.len() - 8..].try_into().unwrap()));
        })?;
        ids.sort_unstable();
        ids.dedup();
        Ok(Some(ids))
    }
}

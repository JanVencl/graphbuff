//! The metadata: its encoding, `meta` on disk, and redo log replay.

use super::*;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct IndexMeta {
    pub(super) def: IndexDef,
    /// Label token (node index) or relationship type token.
    pub(super) label: Token,
    /// Property key tokens, in the definition's order.
    pub(super) keys: Vec<Token>,
    pub(super) root: u64,
    /// Entries (indexed entities) and distinct values (format 4).
    pub(super) entries: u64,
    pub(super) distinct: u64,
}

/// The format of a store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Version {
    /// Without `series.db`.
    V12,
    V13,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub(super) struct Meta {
    /// Sequence number of the last committed transaction.
    pub(super) seq: u64,
    pub(super) next_node: u64,
    pub(super) next_rel: u64,
    pub(super) node_count: u64,
    pub(super) rel_count: u64,
    pub(super) labels: Interner,
    pub(super) rel_types: Interner,
    pub(super) keys: Interner,
    /// Nodes per label token.
    pub(super) label_counts: Vec<u64>,
    /// Relationships per type token.
    pub(super) type_counts: Vec<u64>,
    /// Block allocator of `blobs.db`.
    pub(super) blobs: PageAlloc,
    /// Page allocator of `index.db`.
    pub(super) index_pages: PageAlloc,
    /// Root of the label index (`label u32 BE | node u64 BE`).
    pub(super) label_tree: u64,
    pub(super) indexes: Vec<IndexMeta>,
    /// Record allocator of `groups.db`.
    pub(super) groups: PageAlloc,
    /// Page allocator of `series.db`.
    pub(super) series: PageAlloc,
    /// Key layout of the property indexes (always [`INDEX_FORMAT`]).
    pub(super) index_format: u8,
    /// Constraint definitions.
    pub(super) constraints: Vec<ConstraintDef>,
    /// Vector, full-text, point, text and lookup index definitions: the engine keeps
    /// their contents.
    pub(super) engine_indexes: Vec<IndexDef>,
}

impl Meta {
    pub(super) fn encode(&self, e: &mut Encoder) {
        for v in [
            self.seq,
            self.next_node,
            self.next_rel,
            self.node_count,
            self.rel_count,
        ] {
            e.u64(v);
        }
        e.strings(&self.labels.names);
        e.strings(&self.rel_types.names);
        e.strings(&self.keys.names);
        for counts in [&self.label_counts, &self.type_counts] {
            e.len(counts.len());
            for &c in counts {
                e.u64(c);
            }
        }
        for a in [self.blobs, self.index_pages] {
            e.u64(a.next);
            e.u64(a.free);
        }
        e.u64(self.label_tree);
        e.len(self.indexes.len());
        for ix in &self.indexes {
            ix.def.encode(e);
            e.u32(ix.label);
            e.len(ix.keys.len());
            for &k in &ix.keys {
                e.u32(k);
            }
            e.u64(ix.root);
            e.u64(ix.entries);
            e.u64(ix.distinct);
        }
        e.u64(self.groups.next);
        e.u64(self.groups.free);
        e.u8(self.index_format);
        ConstraintDef::encode_list(&self.constraints, e);
        IndexDef::encode_vector_list(&self.engine_indexes, e);
        IndexDef::encode_fulltext_list(&self.engine_indexes, e);
        IndexDef::encode_point_list(&self.engine_indexes, e);
        IndexDef::encode_tagged_list(&self.engine_indexes, e);
        e.u64(self.series.next);
        e.u64(self.series.free);
    }

    /// Decodes metadata written by [`encode`](Self::encode).
    pub(super) fn decode(d: &mut Decoder, version: Version) -> Result<Meta> {
        let mut m = Meta {
            seq: d.u64()?,
            next_node: d.u64()?,
            next_rel: d.u64()?,
            node_count: d.u64()?,
            rel_count: d.u64()?,
            ..Meta::default()
        };
        m.labels = Interner::from_names(d.strings()?, d)?;
        m.rel_types = Interner::from_names(d.strings()?, d)?;
        m.keys = Interner::from_names(d.strings()?, d)?;
        for counts in [&mut m.label_counts, &mut m.type_counts] {
            let n = d.len(8)?;
            *counts = (0..n).map(|_| d.u64()).collect::<Result<_>>()?;
        }
        if m.label_counts.len() != m.labels.names.len()
            || m.type_counts.len() != m.rel_types.names.len()
        {
            return Err(d.corrupt("token counts do not match the token tables"));
        }
        for a in [&mut m.blobs, &mut m.index_pages] {
            a.next = d.u64()?;
            a.free = d.u64()?;
        }
        m.label_tree = d.u64()?;
        let n = d.len(32)?;
        for _ in 0..n {
            let def = IndexDef::decode(d)?;
            let label = d.u32()?;
            let n = d.len(4)?;
            let keys: Vec<Token> = (0..n).map(|_| d.u32()).collect::<Result<_>>()?;
            let labels = match def.entity {
                IndexEntity::Node => &m.labels,
                IndexEntity::Relationship => &m.rel_types,
            };
            if label as usize >= labels.names.len()
                || keys.len() != def.properties.len()
                || keys.iter().any(|&k| k as usize >= m.keys.names.len())
            {
                return Err(d.corrupt("index token out of range"));
            }
            let root = d.u64()?;
            let (entries, distinct) = (d.u64()?, d.u64()?);
            m.indexes.push(IndexMeta {
                def,
                label,
                keys,
                root,
                entries,
                distinct,
            });
        }
        m.groups.next = d.u64()?;
        m.groups.free = d.u64()?;
        if m.groups.next == 0 || m.groups.free >= m.groups.next {
            return Err(d.corrupt("group allocator out of range"));
        }
        m.index_format = d.u8()?;
        if m.index_format != INDEX_FORMAT {
            return Err(d.corrupt(format!("unsupported index key format {}", m.index_format)));
        }
        m.constraints = ConstraintDef::decode_list(d)?;
        m.engine_indexes = IndexDef::decode_vector_list(d)?;
        m.engine_indexes.extend(IndexDef::decode_fulltext_list(d)?);
        m.engine_indexes.extend(IndexDef::decode_point_list(d)?);
        m.engine_indexes.extend(IndexDef::decode_tagged_list(d)?);
        if version == Version::V13 {
            m.series.next = d.u64()?;
            m.series.free = d.u64()?;
            if m.series.next == 0 || m.series.free >= m.series.next {
                return Err(d.corrupt("series page allocator out of range"));
            }
        }
        Ok(m)
    }

    pub(super) fn intern_label(&mut self, name: &str) -> Token {
        let t = self.labels.intern(name);
        if self.label_counts.len() <= t as usize {
            self.label_counts.resize(t as usize + 1, 0);
        }
        t
    }

    pub(super) fn intern_type(&mut self, name: &str) -> Token {
        let t = self.rel_types.intern(name);
        if self.type_counts.len() <= t as usize {
            self.type_counts.resize(t as usize + 1, 0);
        }
        t
    }

    pub(super) fn find_index(&self, entity: IndexEntity, label: &str, properties: &[String]) -> Option<&IndexMeta> {
        self.indexes.iter().find(|ix| ix.def.covers(entity, label, properties))
    }

    pub(super) fn token_names(&self, table: &Interner, counts: &[u64]) -> Vec<String> {
        let mut out: Vec<String> = counts
            .iter()
            .enumerate()
            .filter(|(_, c)| **c > 0)
            .map(|(t, _)| table.name(t as Token).to_string())
            .collect();
        out.sort();
        out
    }
}

/// The metadata at `path`, and whether it is in the current format. New if there is none.
pub(super) fn load_meta(path: &Path) -> Result<(Meta, bool)> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let new = Meta {
                index_format: INDEX_FORMAT,
                ..Meta::default()
            };
            return Ok((new, true));
        }
        Err(e) => return Err(io(path, "reading")(e)),
    };
    let what = path.display().to_string();
    let version = match bytes.get(..8) {
        Some(m) if bytes.len() >= 8 + 4 && m == META_MAGIC => Version::V13,
        Some(m) if bytes.len() >= 8 + 4 && m == META_MAGIC_12 => Version::V12,
        m => {
            return Err(other_format(
                m.unwrap_or_default(),
                b"GBMETA",
                b"13",
                path,
                "metadata file",
            ));
        }
    };
    let (body, tail) = bytes.split_at(bytes.len() - 4);
    if crc32(body) != u32::from_le_bytes(tail.try_into().unwrap()) {
        return Err(Error::Storage(format!("{what} is corrupt: checksum mismatch")));
    }
    let mut d = Decoder::new(&body[8..], &what);
    let m = Meta::decode(&mut d, version)?;
    if !d.is_empty() {
        return Err(d.corrupt("trailing data"));
    }
    Ok((m, version == Version::V13))
}

pub(super) fn write_meta(dir: &Path, meta: &Meta) -> Result<()> {
    let mut e = Encoder::new();
    e.buf.extend_from_slice(META_MAGIC);
    meta.encode(&mut e);
    let crc = crc32(&e.buf);
    e.u32(crc);
    let tmp = dir.join(META_TMP);
    let mut f = File::create(&tmp).map_err(io(&tmp, "creating"))?;
    f.write_all(&e.buf)
        .and_then(|_| f.sync_all())
        .map_err(io(&tmp, "writing"))?;
    drop(f);
    let dst = dir.join(META_FILE);
    fs::rename(&tmp, &dst).map_err(io(&dst, "replacing"))?;
    sync_dir(dir)
}

/// Re-applies the log records newer than `meta` to the data files. Stops at the first
/// torn or corrupt record.
pub(super) fn replay(bytes: &[u8], pager: &mut Pager, meta: &mut Meta) -> Result<()> {
    let version = if bytes.starts_with(WAL_MAGIC_12) {
        Version::V12
    } else {
        Version::V13
    };
    for (pos, payload) in Records::new(bytes, WAL_MAGIC.len()) {
        let what = format!("redo log record at byte {pos}");
        let mut d = Decoder::new(payload, &what);
        let m = Meta::decode(&mut d, version)?;
        if m.seq > meta.seq {
            if m.seq != meta.seq + 1 {
                return Err(Error::Storage(format!(
                    "redo log skips from transaction {} to {}",
                    meta.seq, m.seq
                )));
            }
            let n = d.len(9 + PAGE_SIZE)?;
            for _ in 0..n {
                let file = d.u8()?;
                let page = d.u64()?;
                if file as usize >= FILE_NAMES.len() {
                    return Err(d.corrupt(format!("unknown file {file}")));
                }
                let data = d.bytes(PAGE_SIZE)?;
                pager.write_disk(PageKey { file, page }, data)?;
            }
            *meta = m;
        }
    }
    Ok(())
}

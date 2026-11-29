//! Multi-vector indexes: a vector per token (bge-m3's ColBERT output, `vector.embedMulti`),
//! stored one after another in one flat list, scored as `vector.maxSim` scores them. An
//! exact index scores every token vector against every query vector; an approximate one
//! takes candidates from a graph (HNSW) of all token vectors, the nearest few of each
//! query vector, and scores those entities. That graph is kept in a file, as the graph of a
//! dense approximate index is (see `hnsw/file.rs`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io;
use std::path::Path;

use graphbuff_core::{
    Changes, Error, GraphStore, IndexDef, IndexEntity, IndexKind, Result, Value, VectorRows, VectorScores,
    VectorSimilarity as Similarity, vector_row_score,
};

use crate::filter_column::{FilterColumn, Predicate, Selection};
use crate::hnsw::{Bounds, Graph, Loaded, Metric};
use crate::procedures::ProcedureContext;
use crate::vector::{
    FREE, LOAD_DROPPED_SHARE, MIN_SAVED, Method, Nearest, SAVE_EDITS, SAVE_SHARE, SUBSET_ROWS, SUBSET_SHARE, VectorIndex,
    best_k, covered_value, filter_columns, for_each_entity, max_sim_of, near_the_cut, property, read_filters, search_width,
    vector_arg,
};

/// [`MultiIndex`]'s owner of a row or graph node not in use.
const NONE: u32 = u32::MAX;

/// A graph node is saved as the entity it is of and which of the entity's vectors (not
/// counting zero ones) it is, in one number: the vector in the low bits.
const TOKEN_BITS: u32 = 20;
const TOKEN_MASK: u64 = (1 << TOKEN_BITS) - 1;

/// The number a graph node of vector `token` of entity `entity` is saved as; `None` if
/// they do not fit (the graph is not saved then).
fn node_key(entity: u64, token: usize) -> Option<u64> {
    (entity < (1 << (64 - TOKEN_BITS)) - 1 && (token as u64) <= TOKEN_MASK).then(|| entity << TOKEN_BITS | token as u64)
}

/// The query vectors of `value` (`None` for null): a list of vectors of the index's
/// `dimensions`, as `vector.embedMulti` makes it, or all of them in one flat list.
pub(crate) fn query_vectors(what: &str, def: &IndexDef, dimensions: u32, value: &Value) -> Result<Option<Vec<Vec<f64>>>> {
    let d = dimensions as usize;
    let vectors: Vec<Vec<f64>> = match value {
        Value::Null => return Ok(None),
        Value::List(l) if l.first().is_some_and(|x| matches!(x, Value::List(_))) => {
            l.iter().map(|v| vector_arg(what, v).map(Option::unwrap_or_default)).collect::<Result<_>>()?
        }
        Value::List(l) if !l.is_empty() => {
            let all = vector_arg(what, value)?.unwrap_or_default();
            if !all.len().is_multiple_of(d) {
                return Err(Error::Semantic(format!(
                    "{what}: index `{}` has {d} dimensions; a flat list of {} numbers is not vectors of them",
                    def.name,
                    all.len()
                )));
            }
            all.chunks_exact(d).map(<[f64]>::to_vec).collect()
        }
        Value::List(_) => return Err(Error::Semantic(format!("{what}: a multi-vector query needs at least one vector"))),
        o => {
            return Err(Error::Type(format!(
                "{what}: a multi-vector index is searched with a LIST<LIST<FLOAT>> (as vector.embedMulti makes it), not {}",
                o.type_name()
            )));
        }
    };
    if let Some(v) = vectors.iter().find(|v| v.len() != d) {
        return Err(Error::Semantic(format!(
            "{what}: index `{}` has {d} dimensions, a query vector {}",
            def.name,
            v.len()
        )));
    }
    Ok(Some(vectors))
}

/// The numbers of a stored value of `dimensions`-vectors one after another, or `None` if
/// the index skips it: not a non-empty list of finite numbers whose length is a multiple.
fn stored_vectors(value: &Value, dimensions: usize) -> Option<Vec<f64>> {
    let Value::List(items) = value else { return None };
    if items.is_empty() || !items.len().is_multiple_of(dimensions) {
        return None;
    }
    items
        .iter()
        .map(|x| match x {
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) if f.is_finite() => Some(*f),
            _ => None,
        })
        .collect()
}

fn dimensions(def: &IndexDef) -> usize {
    let IndexKind::MultiVector { dimensions, .. } = def.kind else { unreachable!("a multi-vector index") };
    dimensions as usize
}

/// The exact score `vector.maxSim(q, value)`, if the index has `value`.
fn exact(q: &[Vec<f64>], value: &Value, d: usize) -> Option<f64> {
    stored_vectors(value, d).map(|v| max_sim_of(q, v.chunks_exact(d)))
}

/// What the index keeps of an entity: its vectors (rounded to f32, one after another) and
/// its filter values.
struct Doc {
    vectors: Vec<f32>,
    filters: Vec<Value>,
}

fn read_doc(store: &dyn GraphStore, def: &IndexDef, id: u64, value: &Value) -> Result<Option<Doc>> {
    let Some(v) = stored_vectors(value, dimensions(def)) else { return Ok(None) };
    Ok(Some(Doc { vectors: v.iter().map(|x| *x as f32).collect(), filters: read_filters(store, def, id)? }))
}

/// The entities index `def` has in `store`, with what it keeps of them.
fn read_docs(store: &dyn GraphStore, def: &IndexDef, interrupt: &dyn Fn() -> Result<()>) -> Result<Vec<(u64, Doc)>> {
    let mut docs = Vec::new();
    for_each_entity(store, def, interrupt, |id, value| {
        if let Some(doc) = read_doc(store, def, id, &value)? {
            docs.push((id, doc));
        }
        Ok(())
    })?;
    Ok(docs)
}

/// The direction (unit length) of a token vector, as the graph keeps it, and its norm;
/// `None` for a zero vector, which is not in the graph.
fn direction(v: &[f32]) -> Option<(Vec<f32>, f64)> {
    let norm = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    (norm != 0.0).then(|| (v.iter().map(|x| (f64::from(*x) / norm) as f32).collect(), norm))
}

/// Where the token vectors are kept.
#[derive(Clone)]
enum Tokens {
    /// One row each, plus rows not in use (zeros), written in place as commits change them.
    Flat {
        rows: VectorRows,
        /// The slot of each row; [`NONE`] for one not in use.
        owner: Vec<u32>,
        free: Vec<u32>,
    },
    /// A graph of their directions (unit length), with their norms.
    Graph {
        graph: Graph,
        /// The slot of each node.
        owner: Vec<u32>,
        norms: Vec<f32>,
        /// Whether a slot has a zero vector (not in the graph).
        zero: Vec<bool>,
        max_norm: f64,
    },
}

/// A multi-vector index of one committed state. Each indexed entity has a slot and its
/// vectors (rows or graph nodes); a changed entity gives up its slot and takes a new one.
/// Once given up slots outnumber the others (or deleted graph nodes the live ones), the
/// index is built again.
#[derive(Clone)]
pub(crate) struct MultiIndex {
    def: IndexDef,
    /// The entity of each slot; [`FREE`] for one given up.
    ids: Vec<u64>,
    slot_of: HashMap<u64, u32>,
    /// The rows or graph nodes of each slot.
    vectors_of: Vec<Vec<u32>>,
    filters: Vec<FilterColumn>,
    dead: usize,
    tokens: Tokens,
    /// Graph nodes inserted and taken out, since the graph was loaded if it was.
    edits: u64,
}

impl MultiIndex {
    pub fn def(&self) -> &IndexDef {
        &self.def
    }

    pub fn build(store: &dyn GraphStore, def: &IndexDef, interrupt: &dyn Fn() -> Result<()>) -> Result<MultiIndex> {
        let docs = read_docs(store, def, interrupt)?;
        let d = dimensions(def);
        let tokens = match def.kind {
            IndexKind::MultiVector { hnsw: Some(h), .. } => Tokens::Graph {
                graph: Graph::new(d, Metric::Cosine, usize::from(h.m), usize::from(h.ef_construction)),
                owner: Vec::new(),
                norms: Vec::new(),
                zero: Vec::new(),
                max_norm: 0.0,
            },
            _ => {
                let n: usize = docs.iter().map(|(_, doc)| doc.vectors.len() / d).sum();
                flat_rows(d, n)
            }
        };
        let mut ix = MultiIndex {
            def: def.clone(),
            ids: Vec::new(),
            slot_of: HashMap::new(),
            vectors_of: Vec::new(),
            filters: filter_columns(def),
            dead: 0,
            tokens,
            edits: 0,
        };
        let mut writes = BTreeMap::new();
        for (n, (id, doc)) in docs.into_iter().enumerate() {
            if n % 256 == 255 {
                interrupt()?;
            }
            ix.add(id, doc, &mut writes);
        }
        ix.write(writes);
        Ok(ix)
    }

    /// The number of vectors in use.
    fn live_vectors(&self) -> usize {
        match &self.tokens {
            Tokens::Flat { rows, free, .. } => rows.len() - free.len(),
            Tokens::Graph { graph, .. } => graph.live(),
        }
    }

    /// Gives entity `id` a new slot with `doc`; rows to write go to `writes` (a flat
    /// index has enough free rows).
    fn add(&mut self, id: u64, doc: Doc, writes: &mut BTreeMap<u32, Vec<f32>>) {
        let slot = self.ids.len() as u32;
        self.ids.push(id);
        self.slot_of.insert(id, slot);
        for (column, value) in self.filters.iter_mut().zip(&doc.filters) {
            column.push(value);
        }
        let d = dimensions(&self.def);
        let mut mine = Vec::with_capacity(doc.vectors.len() / d);
        match &mut self.tokens {
            Tokens::Flat { owner, free, .. } => {
                for v in doc.vectors.chunks_exact(d) {
                    let r = free.pop().expect("free rows made beforehand");
                    owner[r as usize] = slot;
                    writes.insert(r, v.to_vec());
                    mine.push(r);
                }
            }
            Tokens::Graph { graph, owner, norms, zero, max_norm } => {
                zero.push(false);
                for v in doc.vectors.chunks_exact(d) {
                    let Some((unit, norm)) = direction(v) else {
                        zero[slot as usize] = true;
                        continue;
                    };
                    let node = graph.insert(&unit);
                    self.edits += 1;
                    debug_assert_eq!(node as usize, owner.len());
                    owner.push(slot);
                    norms.push(norm as f32);
                    *max_norm = max_norm.max(norm);
                    mine.push(node);
                }
            }
        }
        self.vectors_of.push(mine);
    }

    /// Gives up the slot of entity `id`, if it has one.
    fn remove(&mut self, id: u64, writes: &mut BTreeMap<u32, Vec<f32>>) {
        let Some(slot) = self.slot_of.remove(&id) else { return };
        self.ids[slot as usize] = FREE;
        for column in &mut self.filters {
            column.set(slot, &Value::Null);
        }
        self.dead += 1;
        let mine = std::mem::take(&mut self.vectors_of[slot as usize]);
        match &mut self.tokens {
            Tokens::Flat { rows, owner, free } => {
                for r in mine {
                    owner[r as usize] = NONE;
                    free.push(r);
                    writes.insert(r, vec![0.0; rows.dims()]);
                }
            }
            Tokens::Graph { graph, owner, zero, .. } => {
                zero[slot as usize] = false;
                for node in mine {
                    graph.remove(node);
                    owner[node as usize] = NONE;
                    self.edits += 1;
                }
            }
        }
    }

    /// Writes `writes` into the rows of a flat index.
    fn write(&mut self, writes: BTreeMap<u32, Vec<f32>>) {
        if let Tokens::Flat { rows, .. } = &mut self.tokens
            && !writes.is_empty()
        {
            let at: Vec<u32> = writes.keys().copied().collect();
            let data: Vec<f32> = writes.into_values().flatten().collect();
            rows.patch(&at, &data);
        }
    }

    /// Lays the rows of a flat index out anew, with room for `more`.
    fn relayout(&mut self, more: usize) {
        let Tokens::Flat { rows, .. } = &self.tokens else { return };
        let d = rows.dims();
        let live: usize = self.vectors_of.iter().map(Vec::len).sum();
        let Tokens::Flat { rows: new_rows, mut owner, mut free } = flat_rows(d, live + more) else { unreachable!() };
        let mut data = new_rows.data().to_vec();
        let mut next = 0u32;
        for (slot, mine) in self.vectors_of.iter_mut().enumerate() {
            for r in mine.iter_mut() {
                let at = next as usize;
                data[at * d..(at + 1) * d].copy_from_slice(&rows.data()[*r as usize * d..(*r as usize + 1) * d]);
                owner[at] = slot as u32;
                *r = next;
                next += 1;
            }
        }
        free.retain(|r| *r >= next);
        self.tokens = Tokens::Flat { rows: VectorRows::new(d, data), owner, free };
    }

    pub fn apply(&mut self, store: &dyn GraphStore, changes: &Changes, interrupt: &dyn Fn() -> Result<()>) -> Result<()> {
        let changed = match self.def.entity {
            IndexEntity::Node => &changes.nodes,
            IndexEntity::Relationship => &changes.rels,
        };
        let mut updates = Vec::new();
        for (n, &id) in changed.iter().enumerate() {
            if n % 256 == 255 {
                interrupt()?;
            }
            let def = &self.def;
            let doc = match covered_value(store, def, id, &def.properties[0])? {
                Some(v) => read_doc(store, def, id, &v)?,
                None => None,
            };
            if doc.is_some() || self.slot_of.contains_key(&id) {
                updates.push((id, doc));
            }
        }
        if updates.is_empty() {
            return Ok(());
        }
        let mut writes = BTreeMap::new();
        for (id, _) in &updates {
            self.remove(*id, &mut writes);
        }
        let d = dimensions(&self.def);
        let wanted: usize = updates.iter().filter_map(|(_, doc)| doc.as_ref()).map(|doc| doc.vectors.len() / d).sum();
        if let Tokens::Flat { free, .. } = &self.tokens
            && free.len() < wanted
        {
            self.write(std::mem::take(&mut writes));
            self.relayout(wanted);
        }
        for (id, doc) in updates {
            if let Some(doc) = doc {
                self.add(id, doc, &mut writes);
            }
        }
        self.write(writes);
        let removed_nodes = match &self.tokens {
            Tokens::Graph { graph, .. } => graph.removed(),
            Tokens::Flat { .. } => 0,
        };
        if (self.dead > 64 && self.dead > self.slot_of.len()) || (removed_nodes > 64 && removed_nodes > self.live_vectors()) {
            let edits = self.edits;
            *self = MultiIndex::build(store, &self.def, interrupt)?;
            self.edits += edits;
        }
        Ok(())
    }

    /// What a saved graph of index `def` must be of (not the filter properties: their
    /// values are read from the store). Unlike a dense index's, it starts with `multi`.
    fn key(def: &IndexDef) -> Vec<u8> {
        let IndexKind::MultiVector { dimensions, hnsw: Some(h) } = def.kind else { unreachable!("an approximate index") };
        let mut key = format!("multi|{}|{dimensions}|{}|{}", def.entity.text(), h.m, h.ef_construction);
        for s in [&def.name, &def.label, &def.properties[0]] {
            key += &format!("|{}:{s}", s.len());
        }
        key.into_bytes()
    }

    /// The saved number of each graph node ([`node_key`]); `None` if one does not fit.
    fn node_keys(&self) -> Option<Vec<u64>> {
        let Tokens::Graph { graph, .. } = &self.tokens else { return None };
        // Deleted nodes are saved without one.
        let mut keys = vec![0; graph.slots()];
        for (slot, mine) in self.vectors_of.iter().enumerate() {
            for (token, &node) in mine.iter().enumerate() {
                keys[node as usize] = node_key(self.ids[slot], token)?;
            }
        }
        Some(keys)
    }

    /// Writes the graph of an approximate index to `file`; removes the file instead if the
    /// graph is too small to be worth it, or cannot be saved.
    pub fn save(&self, file: &Path) -> io::Result<()> {
        let Tokens::Graph { graph, .. } = &self.tokens else { return Ok(()) };
        match self.node_keys().filter(|_| graph.live() >= MIN_SAVED) {
            Some(keys) => graph.save(file, &MultiIndex::key(&self.def), &keys),
            None => match std::fs::remove_file(file) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
                _ => Ok(()),
            },
        }
    }

    pub fn edits(&self) -> u64 {
        self.edits
    }

    pub fn save_due(&self, unsaved: u64) -> bool {
        match &self.tokens {
            Tokens::Graph { graph, .. } => unsaved >= SAVE_EDITS.max(graph.live() as u64 / SAVE_SHARE),
            Tokens::Flat { .. } => false,
        }
    }

    /// The contents of approximate index `def` in `store`, with the graph saved in `file`.
    /// An entity whose vectors are not all in it as they are now has its nodes taken out
    /// and its vectors inserted anew. `None` if there is no graph of the index, or too
    /// much of it is not of this state.
    pub fn load(
        file: &Path,
        store: &dyn GraphStore,
        def: &IndexDef,
        interrupt: &dyn Fn() -> Result<()>,
    ) -> Result<Option<MultiIndex>> {
        let IndexKind::MultiVector { hnsw: Some(h), .. } = def.kind else { return Ok(None) };
        if !file.is_file() {
            return Ok(None);
        }
        let d = dimensions(def);
        let docs = read_docs(store, def, interrupt)?;
        // The directions and norms of each entity's vectors that are not zero, and whether
        // one is.
        let directions: Vec<(Vec<(Vec<f32>, f64)>, bool)> = docs
            .iter()
            .map(|(_, doc)| {
                let all: Vec<_> = doc.vectors.chunks_exact(d).map(direction).collect();
                let zero = all.iter().any(Option::is_none);
                (all.into_iter().flatten().collect(), zero)
            })
            .collect();
        interrupt()?;
        let at: HashMap<u64, usize> = docs.iter().enumerate().map(|(i, (id, _))| (*id, i)).collect();
        let vector = |key: u64| {
            let i = *at.get(&(key >> TOKEN_BITS))?;
            directions[i].0.get((key & TOKEN_MASK) as usize).map(|(u, _)| &u[..])
        };
        let empty = Graph::new(d, Metric::Cosine, usize::from(h.m), usize::from(h.ef_construction));
        let Some(Loaded { mut graph, ids: keys, dropped }) = Graph::load(file, &MultiIndex::key(def), empty, vector)
        else {
            return Ok(None);
        };
        if dropped > 64 && dropped > graph.live() / LOAD_DROPPED_SHARE {
            return Ok(None);
        }
        // The live nodes of each entity, by which of its vectors they are.
        let mut nodes_of: HashMap<u64, Vec<(u64, u32)>> = HashMap::new();
        for (node, &key) in keys.iter().enumerate() {
            if graph.is_live(node as u32) {
                nodes_of.entry(key >> TOKEN_BITS).or_default().push((key & TOKEN_MASK, node as u32));
            }
        }
        let slots = graph.slots();
        let (mut owner, mut norms, mut zero, mut max_norm) = (vec![NONE; slots], vec![0.0; slots], Vec::new(), 0f64);
        let (mut ids, mut slot_of, mut vectors_of, mut filters) = (Vec::new(), HashMap::new(), Vec::new(), filter_columns(def));
        let mut edits = dropped as u64;
        let mut again = Vec::new();
        for ((id, doc), (units, has_zero)) in docs.into_iter().zip(directions) {
            let mut mine = nodes_of.remove(&id).unwrap_or_default();
            // The file has no two nodes of one vector, nor any of a vector it does not have.
            if mine.len() != units.len() {
                for (_, node) in mine {
                    graph.remove(node);
                    edits += 1;
                }
                again.push((id, doc));
                continue;
            }
            mine.sort_unstable();
            let slot = ids.len() as u32;
            ids.push(id);
            slot_of.insert(id, slot);
            for (column, value) in filters.iter_mut().zip(&doc.filters) {
                column.push(value);
            }
            zero.push(has_zero);
            for (&(_, node), (_, norm)) in mine.iter().zip(&units) {
                owner[node as usize] = slot;
                norms[node as usize] = *norm as f32;
                max_norm = max_norm.max(*norm);
            }
            vectors_of.push(mine.into_iter().map(|(_, node)| node).collect());
        }
        if graph.removed() > 64 && graph.removed() > graph.live() {
            return Ok(None);
        }
        let mut ix = MultiIndex {
            def: def.clone(),
            ids,
            slot_of,
            vectors_of,
            filters,
            dead: 0,
            tokens: Tokens::Graph { graph, owner, norms, zero, max_norm },
            edits,
        };
        let mut writes = BTreeMap::new();
        for (n, (id, doc)) in again.into_iter().enumerate() {
            if n % 256 == 255 {
                interrupt()?;
            }
            ix.add(id, doc, &mut writes);
        }
        Ok(Some(ix))
    }

    /// The approximate MaxSim of slot `slot` against `q` (from the f32 vectors kept).
    fn approx(&self, slot: u32, q: &[Vec<f64>]) -> f64 {
        let mine = &self.vectors_of[slot as usize];
        let total: f64 = q
            .iter()
            .map(|a| {
                let best = match &self.tokens {
                    Tokens::Flat { rows, .. } => {
                        let d = rows.dims();
                        mine.iter()
                            .map(|&r| vector_row_score(&rows.data()[r as usize * d..(r as usize + 1) * d], a, Similarity::Cosine))
                            .fold(f64::NEG_INFINITY, f64::max)
                    }
                    Tokens::Graph { graph, norms, zero, .. } => {
                        let start = if zero[slot as usize] { 0.0 } else { f64::NEG_INFINITY };
                        mine.iter()
                            .map(|&n| f64::from(norms[n as usize]) * vector_row_score(graph.vector(n), a, Similarity::Cosine))
                            .fold(start, f64::max)
                    }
                };
                best
            })
            .sum();
        total / q.len() as f64
    }

    /// A bound on how far an approximate MaxSim may be from the exact one. Rounding the
    /// vectors to f32 (for a graph, their directions and norms apart) moves each dot
    /// product by a few units of roundoff of `|r||q|`; MaxSim moves by at most the mean of
    /// those.
    fn tolerance(&self, q: &[Vec<f64>], f32_terms: u32) -> f64 {
        let (max_norm, factor) = match &self.tokens {
            Tokens::Flat { rows, .. } => (rows.max_norm(), 1.0),
            Tokens::Graph { max_norm, .. } => (*max_norm, 4.0),
        };
        let unit = VectorScores { values: Vec::new(), f32_terms }.error_bound(Similarity::Cosine, 1.0, 1.0);
        let norms: f64 = q.iter().map(|a| a.iter().map(|x| x * x).sum::<f64>().sqrt()).sum::<f64>() / q.len() as f64;
        factor * unit * max_norm.max(1e-300) * norms
    }

    /// Approximate scores of all slots in use (in `selected`, if given), from all rows of
    /// a flat index with the database's kernels.
    fn score_all(
        &self,
        q: &[Vec<f64>],
        selected: Option<&Selection>,
        kernels: &dyn graphbuff_core::Kernels,
        interrupt: &dyn Fn() -> Result<()>,
    ) -> Result<(Vec<(f64, u64)>, f64)> {
        let Tokens::Flat { rows, owner, .. } = &self.tokens else { unreachable!("a flat index") };
        let n = self.ids.len();
        let mut best = vec![f64::NEG_INFINITY; n * q.len()];
        let mut terms = 0;
        for (i, a) in q.iter().enumerate() {
            interrupt()?;
            let s = kernels.vector_scores(rows, a, Similarity::Cosine);
            terms = terms.max(s.f32_terms);
            for (r, v) in s.values.into_iter().enumerate() {
                let o = owner[r];
                if o != NONE {
                    let b = &mut best[o as usize * q.len() + i];
                    *b = b.max(v);
                }
            }
        }
        let scores = (0..n as u32)
            .filter(|&slot| self.ids[slot as usize] != FREE && selected.is_none_or(|s| s.contains(slot)))
            .map(|slot| {
                let row = &best[slot as usize * q.len()..(slot as usize + 1) * q.len()];
                (row.iter().sum::<f64>() / q.len() as f64, self.ids[slot as usize])
            })
            .collect();
        Ok((scores, self.tolerance(q, terms)))
    }

    /// Approximate scores of `slots`, on the calling thread.
    fn score_slots(
        &self,
        q: &[Vec<f64>],
        slots: impl Iterator<Item = u32>,
        interrupt: &dyn Fn() -> Result<()>,
    ) -> Result<(Vec<(f64, u64)>, f64)> {
        let mut out = Vec::new();
        for (n, slot) in slots.enumerate() {
            if n % 64 == 63 {
                interrupt()?;
            }
            if self.ids[slot as usize] != FREE {
                out.push((self.approx(slot, q), self.ids[slot as usize]));
            }
        }
        Ok((out, self.tolerance(q, 0)))
    }

    /// The slots of the vectors the graph finds nearest to each query vector (`width` of
    /// each), among those in `selected` if given.
    fn candidates(
        &self,
        q: &[Vec<f64>],
        width: usize,
        selected: Option<&Selection>,
        interrupt: &dyn Fn() -> Result<()>,
    ) -> Result<Vec<u32>> {
        let Tokens::Graph { graph, owner, zero, .. } = &self.tokens else { unreachable!("an approximate index") };
        let mut found = HashSet::new();
        for a in q {
            let norm = a.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm == 0.0 {
                continue;
            }
            let unit: Vec<f32> = a.iter().map(|x| (x / norm) as f32).collect();
            let accept = |node: u32| selected.is_none_or(|s| s.contains(owner[node as usize]));
            let near = graph.search_where(&unit, width, width, accept, Bounds { budget: usize::MAX, interrupt })?;
            found.extend(near.unwrap_or_default().into_iter().map(|(_, node)| owner[node as usize]));
        }
        // An entity with a zero vector scores at least 0 for every query vector.
        found.extend(
            zero.iter()
                .enumerate()
                .filter(|(slot, z)| **z && selected.is_none_or(|s| s.contains(*slot as u32)))
                .map(|(slot, _)| slot as u32),
        );
        Ok(found.into_iter().collect())
    }
}

/// Flat tokens of `n` rows of `d` in use, plus room (an eighth more, at least 16), all
/// free.
fn flat_rows(d: usize, n: usize) -> Tokens {
    let capacity = n + (n / 8).max(16);
    Tokens::Flat {
        rows: VectorRows::new(d, vec![0.0; capacity * d]),
        owner: vec![NONE; capacity],
        free: (0..capacity as u32).rev().collect(),
    }
}

/// [`nearest`](crate::vector::nearest) of a multi-vector index: the `k` entities with the
/// highest `vector.maxSim(q, …)`. Exact, except for an approximate index on a committed
/// state: the entities of the [`search_width`]`(k)` vectors its graph finds nearest to
/// each query vector are scored, so one whose vectors are each a little less near can be
/// missed.
pub(crate) fn nearest(
    ctx: &ProcedureContext<'_>,
    def: &IndexDef,
    q: &[Vec<f64>],
    k: usize,
    filter: &[Predicate],
) -> Result<Nearest> {
    let interrupt = || ctx.check_interrupt();
    let store = ctx.store();
    let d = dimensions(def);
    let Some((cache, snapshot)) = ctx.vectors() else {
        // Inside a transaction (or writing): every entity, as the query sees it.
        let mut out = Vec::new();
        for_each_entity(store, def, &interrupt, |id, value| {
            if let Some(score) = exact(q, &value, d) {
                let values = if filter.is_empty() { Vec::new() } else { read_filters(store, def, id)? };
                if filter.iter().all(|p| p.passes(&values[p.column])) {
                    out.push((score, id));
                }
            }
            Ok(())
        })?;
        return Ok((best_k(out, k), Some(Method::Store)));
    };
    let index = cache.get(snapshot, def, &interrupt)?;
    let VectorIndex::Multi(ix) = &*index else { unreachable!("a multi-vector index") };
    let selected = match filter {
        [] => None,
        filter => Some(Selection::new(&ix.filters, filter, &interrupt)?),
    };
    let few = |s: &Selection| {
        let vectors: usize = s.iter().map(|slot| ix.vectors_of[slot as usize].len()).sum();
        vectors <= SUBSET_ROWS.max(ix.live_vectors() / SUBSET_SHARE)
    };
    let ((approx, tolerance), method) = match (&ix.tokens, &selected) {
        (_, Some(s)) if few(s) => (ix.score_slots(q, s.iter(), &interrupt)?, Method::Matches),
        (Tokens::Flat { .. }, s) => (ix.score_all(q, s.as_ref(), &*ctx.kernels(), &interrupt)?, Method::All),
        (Tokens::Graph { .. }, s) => {
            let slots = ix.candidates(q, search_width(k), s.as_ref(), &interrupt)?;
            (ix.score_slots(q, slots.into_iter(), &interrupt)?, Method::Graph)
        }
    };
    // The exact scores of those near the cut, from the stored vectors.
    let mut best = Vec::new();
    for (n, id) in near_the_cut(&approx, tolerance, k).enumerate() {
        if n % 64 == 63 {
            interrupt()?;
        }
        if let Some(score) = property(store, def, id, &def.properties[0])?.and_then(|v| exact(q, &v, d)) {
            best.push((score, id));
        }
    }
    Ok((best_k(best, k), Some(method)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index(db: &crate::Database, name: &str) -> MultiIndex {
        match &*db.vector_cache.entry(name).expect("built") {
            VectorIndex::Multi(m) => m.clone(),
            _ => panic!("a multi-vector index"),
        }
    }

    #[test]
    fn node_keys() {
        assert_eq!(node_key(3, 5), Some(3 << 20 | 5));
        assert_eq!(node_key(3, 1 << 20), None);
        assert_eq!(node_key((1 << 44) - 1, 0), None, "would be a deleted node's");
        assert_eq!(node_key((1 << 44) - 2, (1 << 20) - 1), Some(u64::MAX - (1 << 20)));
        // An index whose keys do not fit saves no graph, and removes one saved before.
        let dir = std::env::temp_dir().join(format!("graphbuff-multi-keys-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("hnsw-0000000000000000.graph");
        let db = crate::Database::in_memory();
        db.execute(
            "CREATE VECTOR INDEX m FOR (d:D) ON d.v OPTIONS {indexConfig: {`vector.type`: 'multi', \
             `vector.dimensions`: 1, `vector.hnsw.enabled`: true}}",
        )
        .unwrap();
        db.execute("UNWIND range(1, 1100) AS i CREATE (:D {v: [i]})").unwrap();
        db.execute("CALL db.index.vector.queryNodes('m', 1, [[1]])").unwrap();
        let mut ix = index(&db, "m");
        ix.save(&file).unwrap();
        assert!(file.is_file());
        ix.ids[0] = 1 << 50;
        std::fs::write(&file, b"x").unwrap();
        ix.save(&file).unwrap();
        assert!(!file.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rows_follow_commits() {
        for hnsw in [false, true] {
            let db = crate::Database::in_memory();
            db.execute(&format!(
                "CREATE VECTOR INDEX m FOR (d:D) ON d.v OPTIONS {{indexConfig: {{`vector.type`: 'multi', \
                 `vector.dimensions`: 2, `vector.hnsw.enabled`: {hnsw}}}}}"
            ))
            .unwrap();
            db.execute("UNWIND range(1, 100) AS i CREATE (:D {k: i, v: [1, 0, 0, i]})").unwrap();
            let q = "CALL db.index.vector.queryNodes('m', 2, [[0, 1]]) YIELD node RETURN node.k";
            let top = |db: &crate::Database| {
                db.execute(q).unwrap().rows.iter().map(|r| r[0].to_string()).collect::<Vec<_>>()
            };
            assert_eq!(top(&db), ["100", "99"]);
            assert_eq!(index(&db, "m").live_vectors(), 200);
            // Vectors replaced, added and gone.
            db.execute("MATCH (d:D) WHERE d.k <= 40 SET d.v = d.v + [0, 1000 + d.k]").unwrap();
            db.execute("MATCH (d:D) WHERE d.k > 90 DETACH DELETE d").unwrap();
            assert_eq!(top(&db), ["40", "39"]);
            let ix = index(&db, "m");
            assert_eq!((ix.slot_of.len(), ix.live_vectors()), (90, 220));
            // Most entities changed: built again.
            db.execute("MATCH (d:D) WHERE d.k > 40 SET d.v = [0, -1]").unwrap();
            assert_eq!(top(&db), ["40", "39"]);
            let ix = index(&db, "m");
            assert_eq!((ix.dead, ix.slot_of.len(), ix.live_vectors()), (0, 90, 170));
            // Values the index skips.
            db.execute("CREATE (:D {k: 0, v: [1, 2, 3]}), (:D {k: -1, v: 'x'}), (:D {k: -2, v: []})").unwrap();
            assert_eq!(top(&db), ["40", "39"]);
            assert_eq!(index(&db, "m").slot_of.len(), 90);
        }
    }
}

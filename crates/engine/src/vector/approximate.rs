//! The approximate vector index: an HNSW graph, and the choice between searching it and
//! scoring the vectors that pass a filter.

use super::*;

/// An approximate vector index of one committed state: an HNSW graph of its vectors
/// (unit length for cosine), one slot per indexed entity. A changed entity's old slot is
/// deleted and its vector inserted anew; the graph is built again once deleted slots
/// outnumber live ones.
#[derive(Clone)]
pub(crate) struct Approximate {
    pub(super) def: IndexDef,
    pub(super) graph: Graph,
    /// The entity of each slot.
    pub(super) ids: Vec<u64>,
    /// The live slot of each entity.
    pub(super) slot_of: HashMap<u64, u32>,
    /// The filter properties' values by slot (`null` for a deleted one).
    pub(super) filters: Vec<FilterColumn>,
    /// Vectors inserted into and taken out of the graph, since it was loaded if it was.
    pub(super) edits: u64,
}

impl Approximate {
    fn new(def: &IndexDef) -> Approximate {
        let (dimensions, similarity) = vector_params(def);
        let IndexKind::Vector { hnsw: Some(h), .. } = def.kind else { unreachable!("an approximate index") };
        let metric = match similarity {
            Similarity::Cosine => Metric::Cosine,
            Similarity::Euclidean => Metric::Euclidean,
        };
        Approximate {
            def: def.clone(),
            graph: Graph::new(dimensions as usize, metric, usize::from(h.m), usize::from(h.ef_construction)),
            ids: Vec::new(),
            slot_of: HashMap::new(),
            filters: filter_columns(def),
            edits: 0,
        }
    }

    /// The graph of `entries`, inserted in order.
    fn with(def: &IndexDef, entries: Vec<(u64, Entry)>, interrupt: &dyn Fn() -> Result<()>) -> Result<Approximate> {
        let mut a = Approximate::new(def);
        for (n, (id, entry)) in entries.into_iter().enumerate() {
            if n % 256 == 255 {
                interrupt()?;
            }
            a.insert(id, &entry);
        }
        Ok(a)
    }

    fn insert(&mut self, id: u64, entry: &Entry) {
        let slot = self.graph.insert(&entry.row);
        self.edits += 1;
        debug_assert_eq!(slot as usize, self.ids.len());
        self.ids.push(id);
        self.slot_of.insert(id, slot);
        for (column, value) in self.filters.iter_mut().zip(&entry.filters) {
            column.push(value);
        }
    }

    pub(super) fn build(store: &dyn GraphStore, def: &IndexDef, interrupt: &dyn Fn() -> Result<()>) -> Result<Approximate> {
        Approximate::with(def, entries(store, def, interrupt)?, interrupt)
    }

    pub(super) fn apply(&mut self, store: &dyn GraphStore, changes: &Changes, interrupt: &dyn Fn() -> Result<()>) -> Result<()> {
        for id in changed_ids(changes, self.def.entity, 256, interrupt) {
            let id = id?;
            let entry = current_entry(store, &self.def, id)?;
            if let Some(slot) = self.slot_of.get(&id).copied() {
                if let Some(e) = &entry
                    && e.row == self.graph.vector(slot)
                {
                    // The same vector: at most its filter values changed.
                    for (column, value) in self.filters.iter_mut().zip(&e.filters) {
                        column.set(slot, value);
                    }
                    continue;
                }
                self.graph.remove(slot);
                self.edits += 1;
                self.slot_of.remove(&id);
                for column in &mut self.filters {
                    column.set(slot, &Value::Null);
                }
            }
            if let Some(entry) = entry {
                self.insert(id, &entry);
            }
        }
        if self.graph.removed() > 64 && self.graph.removed() > self.graph.live() {
            let mut entries: Vec<(u64, Entry)> = self
                .slot_of
                .iter()
                .map(|(&id, &slot)| {
                    (id, Entry { row: self.graph.vector(slot).to_vec(), filters: filters_at(&self.filters, slot) })
                })
                .collect();
            entries.sort_unstable_by_key(|e| e.0);
            let edits = self.edits;
            *self = Approximate::with(&self.def, entries, interrupt)?;
            self.edits += edits;
        }
        Ok(())
    }

    /// What a saved graph of index `def` must be of. The filter properties are not part of
    /// it: their values are read from the store.
    pub(super) fn key(def: &IndexDef) -> Vec<u8> {
        let (dimensions, similarity) = vector_params(def);
        let IndexKind::Vector { hnsw: Some(h), .. } = def.kind else { unreachable!("an approximate index") };
        let mut key = format!("{}|{dimensions}|{}|{}|{}", def.entity.text(), similarity.name(), h.m, h.ef_construction);
        for s in [&def.name, &def.label, &def.properties[0]] {
            key += &format!("|{}:{s}", s.len());
        }
        key.into_bytes()
    }

    /// The contents of index `def` in `store`, with the graph saved in `file`: vectors it
    /// does not have are inserted. `None` if there is no graph of the index, or too much
    /// of it is not of this state.
    pub(super) fn load(
        file: &Path,
        store: &dyn GraphStore,
        def: &IndexDef,
        interrupt: &dyn Fn() -> Result<()>,
    ) -> Result<Option<Approximate>> {
        if !file.is_file() {
            return Ok(None);
        }
        let entries = entries(store, def, interrupt)?;
        let at: HashMap<u64, usize> = entries.iter().enumerate().map(|(i, (id, _))| (*id, i)).collect();
        let mut a = Approximate::new(def);
        let empty = std::mem::replace(&mut a.graph, Graph::new(1, Metric::Cosine, 2, 1));
        let row = |id: u64| at.get(&id).map(|&i| &entries[i].1.row[..]);
        let Some(Loaded { graph, ids, dropped }) = Graph::load(file, &Approximate::key(def), empty, row) else {
            return Ok(None);
        };
        if dropped > 64 && dropped > graph.live() / LOAD_DROPPED_SHARE || graph.removed() > 64 && graph.removed() > graph.live() {
            return Ok(None);
        }
        a.graph = graph;
        a.edits = dropped as u64;
        for (slot, id) in ids.iter().enumerate() {
            let values = if a.graph.is_live(slot as u32) {
                a.slot_of.insert(*id, slot as u32);
                Some(&entries[at[id]].1.filters)
            } else {
                None
            };
            for (i, column) in a.filters.iter_mut().enumerate() {
                column.push(values.map_or(&Value::Null, |v| &v[i]));
            }
        }
        a.ids = ids;
        for (n, (id, entry)) in entries.iter().enumerate() {
            if n % 256 == 255 {
                interrupt()?;
            }
            if !a.slot_of.contains_key(id) {
                a.insert(*id, entry);
            }
        }
        Ok(Some(a))
    }

    /// The query vector as the graph's vectors are kept (unit length for cosine).
    fn query(&self, q: &[f64]) -> Vec<f32> {
        let (_, similarity) = vector_params(&self.def);
        let scale = match similarity {
            Similarity::Cosine => 1.0 / q.iter().map(|x| x * x).sum::<f64>().sqrt(),
            Similarity::Euclidean => 1.0,
        };
        q.iter().map(|x| (x * scale) as f32).collect()
    }

    /// The entities of the (up to) `n` vectors the graph finds closest to `q`.
    pub(super) fn candidates(&self, q: &[f64], n: usize, interrupt: &dyn Fn() -> Result<()>) -> Result<Vec<u64>> {
        let bounds = crate::hnsw::Bounds { budget: usize::MAX, interrupt };
        let found = self.graph.search_where(&self.query(q), n, n, |_| true, bounds)?.unwrap_or_default();
        Ok(found.into_iter().map(|(_, slot)| self.ids[slot as usize]).collect())
    }

    /// The entities of the (up to) `n` selected vectors the graph finds closest to `q`, at
    /// least `min(k, selected.count())`; `None` if scoring all the selected ones takes
    /// less work, or the search turned out to take as much or to find too few.
    pub(super) fn candidates_where(
        &self,
        q: &[f64],
        k: usize,
        n: usize,
        selected: &Selection,
        interrupt: &dyn Fn() -> Result<()>,
    ) -> Result<Option<Vec<u64>>> {
        let matches = selected.count();
        if matches <= n || filtered_search_cost(n, self.graph.slots(), matches) >= matches as f64 {
            return Ok(None);
        }
        let bounds = crate::hnsw::Bounds { budget: matches, interrupt };
        let found = self.graph.search_where(&self.query(q), n, n, |slot| selected.contains(slot), bounds)?;
        Ok(found
            .filter(|found| found.len() >= k.min(matches))
            .map(|found| found.into_iter().map(|(_, slot)| self.ids[slot as usize]).collect()))
    }
}

/// About how many distances a graph search that keeps `ef` candidates measures when
/// `matches` of the `slots` vectors pass its filter: it looks at all vectors around the
/// query to find the ones that pass.
pub(super) fn filtered_search_cost(ef: usize, slots: usize, matches: usize) -> f64 {
    FILTERED_SEARCH_FACTOR * ef as f64 * slots as f64 / matches.max(1) as f64
}

/// The distances a graph search measures per candidate it keeps (`filtered_search_cost_measured`):
/// about 4 to 6 on clustered vectors and 10 to 26 on uniformly random ones, when a quarter
/// or more pass. With 8, the search chosen was the faster one, or close to it, for every
/// size and share measured (graph and scan take the same time near one in ten of 100,000
/// clustered 128-dimension vectors).
const FILTERED_SEARCH_FACTOR: f64 = 8.0;

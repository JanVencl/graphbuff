//! The flat (exact) vector index: one f32 row per entity, every row scored.

use super::*;

/// [`Matrix::ids`] of a row not in use.
pub(crate) const FREE: u64 = u64::MAX;

/// A vector index's vectors in one committed state: one f32 row per indexed entity (unit
/// length for cosine), in no particular order, plus rows not in use (all zeros), so that
/// a commit's changes are written into rows in place ([`Matrix::apply`]) and the number
/// of rows (the layout of a GPU copy) seldom changes.
#[derive(Clone)]
pub(crate) struct Matrix {
    pub(super) def: IndexDef,
    /// The entity of each row; [`FREE`] for a row not in use.
    pub(super) ids: Vec<u64>,
    /// The row of each entity.
    pub(super) row_of: HashMap<u64, u32>,
    /// The rows not in use.
    free: Vec<u32>,
    pub(super) rows: VectorRows,
    /// The filter properties' values by row (`null` for a row not in use).
    pub(super) filters: Vec<FilterColumn>,
}

impl Matrix {
    pub(super) fn build(store: &dyn GraphStore, def: &IndexDef, interrupt: &dyn Fn() -> Result<()>) -> Result<Matrix> {
        Ok(Matrix::layout(def, entries(store, def, interrupt)?))
    }

    /// The rows of `entries`, then rows not in use (an eighth more, at least 16).
    fn layout(def: &IndexDef, entries: Vec<(u64, Entry)>) -> Matrix {
        let (dimensions, _) = vector_params(def);
        let d = dimensions as usize;
        let n = entries.len();
        let capacity = n + (n / 8).max(16);
        let mut ids = Vec::with_capacity(capacity);
        let mut row_of = HashMap::with_capacity(n);
        let mut data = Vec::with_capacity(capacity * d);
        let mut filters = filter_columns(def);
        for (i, (id, entry)) in entries.into_iter().enumerate() {
            ids.push(id);
            row_of.insert(id, i as u32);
            data.extend(entry.row);
            for (column, value) in filters.iter_mut().zip(&entry.filters) {
                column.push(value);
            }
        }
        ids.resize(capacity, FREE);
        data.resize(capacity * d, 0.0);
        for column in &mut filters {
            column.pad(capacity);
        }
        Matrix {
            def: def.clone(),
            ids,
            row_of,
            free: (n as u32..capacity as u32).rev().collect(),
            rows: VectorRows::new(d, data),
            filters,
        }
    }

    /// The vector of row `r`.
    pub(super) fn row(&self, r: u32) -> &[f32] {
        let (d, r) = (self.rows.dims(), r as usize);
        &self.rows.data()[r * d..(r + 1) * d]
    }

    /// Sets the filter values of row `r`.
    fn set_filters(&mut self, r: u32, values: &[Value]) {
        for (column, value) in self.filters.iter_mut().zip(values) {
            column.set(r, value);
        }
    }

    /// Brings the matrix to `store`, a later committed state, given (a superset of) the
    /// entities changed since: their rows are rewritten, freed or taken from the free
    /// ones; the row of an unchanged vector stays, whatever its filter values. Laid out
    /// anew when the free rows run out or most rows are free.
    pub(super) fn apply(&mut self, store: &dyn GraphStore, changes: &Changes, interrupt: &dyn Fn() -> Result<()>) -> Result<()> {
        let mut updates = Vec::new();
        for id in changed_ids(changes, self.def.entity, 4096, interrupt) {
            let id = id?;
            let entry = current_entry(store, &self.def, id)?;
            if entry.is_some() || self.row_of.contains_key(&id) {
                updates.push((id, entry));
            }
        }
        if updates.is_empty() {
            return Ok(());
        }
        let removed = updates.iter().filter(|(id, r)| r.is_none() && self.row_of.contains_key(id)).count();
        let added = updates.iter().filter(|(id, r)| r.is_some() && !self.row_of.contains_key(id)).count();
        let live = self.row_of.len() + added - removed;
        if added > self.free.len() + removed || (self.ids.len() > 64 && live < self.ids.len() / 2) {
            self.relayout(updates);
            return Ok(());
        }
        let d = self.rows.dims();
        let mut writes: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        // Free rows first, so that new entities can take them.
        for (id, entry) in &updates {
            if entry.is_none()
                && let Some(r) = self.row_of.remove(id)
            {
                self.ids[r as usize] = FREE;
                self.free.push(r);
                writes.insert(r, vec![0.0; d]);
                for column in &mut self.filters {
                    column.set(r, &Value::Null);
                }
            }
        }
        for (id, entry) in updates {
            let Some(Entry { row, filters }) = entry else { continue };
            let r = match self.row_of.get(&id) {
                Some(&r) => r,
                None => {
                    let r = self.free.pop().expect("free rows counted above");
                    self.ids[r as usize] = id;
                    self.row_of.insert(id, r);
                    r
                }
            };
            self.set_filters(r, &filters);
            if writes.contains_key(&r) || self.row(r) != row {
                writes.insert(r, row);
            }
        }
        if writes.is_empty() {
            return Ok(());
        }
        let at: Vec<u32> = writes.keys().copied().collect();
        let data: Vec<f32> = writes.into_values().flatten().collect();
        self.rows.patch(&at, &data);
        Ok(())
    }

    /// Lays the matrix out anew with `updates` applied.
    fn relayout(&mut self, updates: Vec<(u64, Option<Entry>)>) {
        let updated: HashMap<u64, Option<Entry>> = updates.into_iter().collect();
        let mut entries: Vec<(u64, Entry)> = Vec::with_capacity(self.row_of.len() + updated.len());
        for (i, &id) in self.ids.iter().enumerate() {
            if id != FREE && !updated.contains_key(&id) {
                let r = i as u32;
                entries.push((id, Entry { row: self.row(r).to_vec(), filters: filters_at(&self.filters, r) }));
            }
        }
        entries.extend(updated.into_iter().filter_map(|(id, entry)| entry.map(|e| (id, e))));
        entries.sort_unstable_by_key(|e| e.0);
        *self = Matrix::layout(&self.def, entries);
    }

    /// Approximate scores of every row against `q`, from `kernels` (the GPU, when the
    /// database has one), and a bound on how far one may be from the exact score of the
    /// stored vector. Rows not in use are scored too; [`Matrix::ids`] tells them apart.
    pub(super) fn approximate(&self, q: &[f64], kernels: &dyn Kernels) -> (Vec<f64>, f64) {
        let (_, similarity) = vector_params(&self.def);
        let query = RowQuery::new(similarity, q);
        let s = kernels.vector_scores(&self.rows, &query.vector, similarity);
        let bound = s.error_bound(similarity, self.rows.max_norm(), query.norm);
        (s.values.iter().map(|&v| query.score(v)).collect(), bound)
    }
}

/// A query vector as rows are compared with it (unit length for cosine).
pub(super) struct RowQuery {
    similarity: Similarity,
    vector: Vec<f64>,
    /// The norm of `vector`.
    norm: f64,
}

impl RowQuery {
    pub(super) fn new(similarity: Similarity, q: &[f64]) -> RowQuery {
        let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        match similarity {
            Similarity::Cosine => RowQuery { similarity, vector: q.iter().map(|x| x / norm).collect(), norm: 1.0 },
            Similarity::Euclidean => RowQuery { similarity, vector: q.to_vec(), norm },
        }
    }

    /// The score of a row for which the kernels computed `v`. For cosine, `(1 + dot) / 2`
    /// moves by half as much as the dot product; for euclidean, `1 / (1 + d²)` moves by at
    /// most as much as d².
    fn score(&self, v: f64) -> f64 {
        match self.similarity {
            Similarity::Cosine => (1.0 + v.clamp(-1.0, 1.0)) / 2.0,
            Similarity::Euclidean => 1.0 / (1.0 + v.max(0.0)),
        }
    }

    /// Approximate scores of `rows` (with their entities), and a bound on how far one may
    /// be from the exact score of the stored vector.
    pub(super) fn scores<'a>(
        &self,
        rows: impl Iterator<Item = (u64, &'a [f32])>,
        interrupt: &dyn Fn() -> Result<()>,
    ) -> Result<(Vec<(f64, u64)>, f64)> {
        let mut out = Vec::new();
        let mut max_norm = 1.0f64;
        for (n, (id, row)) in rows.enumerate() {
            if n % 4096 == 4095 {
                interrupt()?;
            }
            let v = vector_row_score(row, &self.vector, self.similarity);
            if self.similarity == Similarity::Euclidean {
                max_norm = max_norm.max(self.norm + v.max(0.0).sqrt());
            }
            out.push((self.score(v), id));
        }
        let bound = VectorScores { values: Vec::new(), f32_terms: 0 }.error_bound(self.similarity, max_norm, self.norm);
        Ok((out, bound))
    }
}

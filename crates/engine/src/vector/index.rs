//! The in-memory vector indexes of a committed state, their cache, and when graphs are
//! saved.

use super::*;

/// An exact index scores only the selected rows, on the calling thread, if they are at
/// most this many or at most one in [`SUBSET_SHARE`]: otherwise all rows, with the
/// database's kernels.
pub(crate) const SUBSET_ROWS: usize = 1024;
pub(crate) const SUBSET_SHARE: usize = 8;

/// A saved graph is not used if more than one in this many of its vectors are no longer
/// those of their entities: the search of a graph suffers from taking out many.
pub(crate) const LOAD_DROPPED_SHARE: usize = 8;

/// Graphs of fewer vectors are not saved: building one takes a fraction of a second.
pub(crate) const MIN_SAVED: usize = 1000;

/// A graph is saved while queries run once this many of its vectors (and one in
/// [`SAVE_SHARE`]) were inserted or taken out since.
pub(crate) const SAVE_EDITS: u64 = 1000;
pub(crate) const SAVE_SHARE: u64 = 10;

/// Whether `name` is a file that graphs (or the centroids of a compressed multi-vector
/// index) are saved in, or written to before.
pub(crate) fn is_graph_file(name: &str) -> bool {
    [("hnsw-", ".graph"), ("plaid-", ".cells")].into_iter().any(|(prefix, suffix)| {
        name.strip_prefix(prefix).is_some_and(|rest| {
            rest.strip_suffix(suffix).or(rest.strip_suffix(".tmp")).is_some_and(|hash| {
                hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())
            })
        })
    })
}

/// The in-memory contents of a vector index of one committed state.
#[derive(Clone)]
pub(crate) enum VectorIndex {
    /// Exact: every vector is scored.
    Flat(Matrix),
    Approximate(Approximate),
    /// Lexical weights: an inverted index.
    Sparse(crate::sparse_vector::SparseIndex),
    /// A vector per token.
    Multi(crate::multi_vector::MultiIndex),
}

impl Cached for VectorIndex {
    fn def(&self) -> &IndexDef {
        match self {
            VectorIndex::Flat(m) => &m.def,
            VectorIndex::Approximate(a) => &a.def,
            VectorIndex::Sparse(s) => s.def(),
            VectorIndex::Multi(m) => m.def(),
        }
    }

    fn build(store: &dyn GraphStore, def: &IndexDef, interrupt: &dyn Fn() -> Result<()>) -> Result<VectorIndex> {
        Ok(match def.kind {
            IndexKind::SparseVector => VectorIndex::Sparse(crate::sparse_vector::SparseIndex::build(store, def, interrupt)?),
            IndexKind::MultiVector { .. } => VectorIndex::Multi(crate::multi_vector::MultiIndex::build(store, def, interrupt)?),
            IndexKind::Vector { hnsw: Some(_), .. } => VectorIndex::Approximate(Approximate::build(store, def, interrupt)?),
            _ => VectorIndex::Flat(Matrix::build(store, def, interrupt)?),
        })
    }

    fn apply(&mut self, store: &dyn GraphStore, changes: &Changes, interrupt: &dyn Fn() -> Result<()>) -> Result<()> {
        match self {
            VectorIndex::Flat(m) => m.apply(store, changes, interrupt),
            VectorIndex::Approximate(a) => a.apply(store, changes, interrupt),
            VectorIndex::Sparse(s) => s.apply(store, changes, interrupt),
            VectorIndex::Multi(m) => m.apply(store, changes, interrupt),
        }
    }

    /// `hnsw-<hash of the index's name>.graph` for an approximate index, dense or
    /// multi-vector; `plaid-<hash>.cells` for a compressed multi-vector index.
    fn file_name(def: &IndexDef) -> Option<String> {
        let prefix = match def.kind {
            IndexKind::Vector { hnsw: Some(_), .. } | IndexKind::MultiVector { hnsw: Some(_), .. } => "hnsw",
            IndexKind::MultiVector { compression: Some(_), .. } => "plaid",
            _ => return None,
        };
        // FNV-1a. (Another index with the same hash would only make both graphs be built:
        // the file says which index it is of.)
        let hash = def.name.bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3));
        Some(match prefix {
            "hnsw" => format!("hnsw-{hash:016x}.graph"),
            _ => format!("plaid-{hash:016x}.cells"),
        })
    }

    fn load(
        file: &Path,
        store: &dyn GraphStore,
        def: &IndexDef,
        interrupt: &dyn Fn() -> Result<()>,
    ) -> Result<Option<VectorIndex>> {
        Ok(match def.kind {
            IndexKind::MultiVector { .. } => {
                crate::multi_vector::MultiIndex::load(file, store, def, interrupt)?.map(VectorIndex::Multi)
            }
            _ => Approximate::load(file, store, def, interrupt)?.map(VectorIndex::Approximate),
        })
    }

    fn save(&self, file: &Path) -> io::Result<()> {
        match self {
            VectorIndex::Approximate(a) if a.graph.live() >= MIN_SAVED => {
                a.graph.save(file, &Approximate::key(&a.def), &a.ids)
            }
            VectorIndex::Approximate(_) => match std::fs::remove_file(file) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => Err(e),
                _ => Ok(()),
            },
            VectorIndex::Multi(m) => m.save(file),
            VectorIndex::Flat(_) | VectorIndex::Sparse(_) => Ok(()),
        }
    }

    fn edits(&self) -> u64 {
        match self {
            VectorIndex::Flat(_) | VectorIndex::Sparse(_) => 0,
            VectorIndex::Approximate(a) => a.edits,
            VectorIndex::Multi(m) => m.edits(),
        }
    }

    fn save_due(&self, unsaved: u64) -> bool {
        match self {
            VectorIndex::Flat(_) | VectorIndex::Sparse(_) => false,
            VectorIndex::Multi(m) => m.save_due(unsaved),
            VectorIndex::Approximate(a) => unsaved >= SAVE_EDITS.max(a.graph.live() as u64 / SAVE_SHARE),
        }
    }
}

/// The vector indexes of a committed state.
pub(crate) type VectorCache = IndexCache<VectorIndex>;

/// How many candidates an approximate search for `k` neighbours keeps (`ef`, four times
/// `k` and at least 200: recall@10 0.99 on clustered 128-dimension vectors): those are
/// scored exactly, and the best `k` returned.
pub(crate) fn search_width(k: usize) -> usize {
    k.saturating_mul(4).max(200)
}

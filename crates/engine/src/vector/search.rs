//! The vector procedures (`db.create.set*VectorProperty`, `db.index.vector.query*`) and
//! nearest-neighbour search.

use super::*;

/// `db.create.setNodeVectorProperty(node, key, vector)` (`entity` Node) and
/// `db.create.setRelationshipVectorProperty(relationship, key, vector)`: sets the property
/// to `vector`, which must be a non-empty list of finite numbers (stored as floats). A
/// `null` entity does nothing; a `null` vector removes the property.
pub fn set_vector_property(ctx: &ProcedureContext<'_>, entity: IndexEntity, args: &[Value]) -> Result<ProcedureRows> {
    let procedure = match entity {
        IndexEntity::Node => "db.create.setNodeVectorProperty",
        IndexEntity::Relationship => "db.create.setRelationshipVectorProperty",
    };
    let Value::String(key) = &args[1] else {
        return Err(Error::Type(format!("{procedure} needs a property key, got {}", args[1].type_name())));
    };
    let value = match &args[2] {
        Value::Null => Value::Null,
        Value::List(items) if !items.is_empty() && items.len() <= MAX_VECTOR_DIMENSIONS as usize => Value::list(
            items
                .iter()
                .map(|x| match x {
                    Value::Int(i) => Ok(Value::Float(*i as f64)),
                    Value::Float(f) if f.is_finite() => Ok(Value::Float(*f)),
                    other => Err(Error::Type(format!(
                        "{procedure} needs a vector of finite numbers, got an element {other}"
                    ))),
                })
                .collect::<Result<_>>()?,
        ),
        Value::List(items) => {
            return Err(Error::Runtime(format!(
                "{procedure} needs a vector of 1 to {MAX_VECTOR_DIMENSIONS} numbers, got {}",
                items.len()
            )));
        }
        other => return Err(Error::Type(format!("{procedure} needs a vector (a list of numbers), got {}", other.type_name()))),
    };
    ctx.set_property(&args[0], key, value)?;
    Ok(Vec::new())
}

/// `db.index.vector.queryNodes(indexName, k, vector)` (`entity` Node) and
/// `db.index.vector.queryRelationships(…)`: the `k` indexed entities most similar to
/// `vector`, as `[entity, score]` rows, best first (ties by id). The scores and order are
/// those of `vector.similarity.*` over the stored vectors. Exact, except for an
/// approximate (HNSW) index on a committed state: its graph proposes
/// [`search_width`]`(k)` candidates, which are scored exactly, so a true neighbour the
/// search misses can be absent.
pub fn query_index(ctx: &ProcedureContext<'_>, entity: IndexEntity, args: &[Value]) -> Result<ProcedureRows> {
    let procedure = match entity {
        IndexEntity::Node => "db.index.vector.queryNodes",
        IndexEntity::Relationship => "db.index.vector.queryRelationships",
    };
    let name = match &args[0] {
        Value::String(s) => s.clone(),
        o => return Err(Error::Type(format!("{procedure}: indexName must be a STRING, not {}", o.type_name()))),
    };
    let k = match &args[1] {
        Value::Int(k) if *k >= 1 => *k as usize,
        Value::Int(k) => return Err(Error::Semantic(format!("{procedure}: numberOfNearestNeighbours must be at least 1, not {k}"))),
        o => {
            return Err(Error::Type(format!(
                "{procedure}: numberOfNearestNeighbours must be an INTEGER, not {}",
                o.type_name()
            )));
        }
    };
    let Some(def) = ctx.store().indexes().into_iter().find(|d| *d.name == *name && d.is_vector()) else {
        return Err(Error::Semantic(format!("{procedure}: there is no vector index named `{name}`")));
    };
    if def.entity != entity {
        let other = match def.entity {
            IndexEntity::Node => "db.index.vector.queryNodes",
            IndexEntity::Relationship => "db.index.vector.queryRelationships",
        };
        return Err(Error::Semantic(format!(
            "{procedure}: `{name}` indexes {}s; use {other}",
            def.entity.text().to_lowercase()
        )));
    }
    let q = query_vector(procedure, &def, &args[2])?
        .ok_or_else(|| Error::Type(format!("{procedure}: the query vector is null")))?;
    Ok(nearest(ctx, &def, &q, k, &[])?
        .0
        .into_iter()
        .map(|(score, id)| {
            let e = match entity {
                IndexEntity::Node => Value::Node(NodeId(id)),
                IndexEntity::Relationship => Value::Rel(RelId(id)),
            };
            vec![e, Value::Float(score)]
        })
        .collect())
}

/// How a search of a vector index found its results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Method {
    /// Through the graph of an approximate index.
    Graph,
    /// By scoring every vector that passes the filter.
    Matches,
    /// By scoring all vectors of the index.
    All,
    /// By reading the graph, inside a transaction.
    Store,
    /// Through the inverted index of a sparse index.
    Postings,
    /// Through the centroids of a compressed multi-vector index.
    Centroids,
}

impl Method {
    pub const ALL: [Method; 6] =
        [Method::Graph, Method::Matches, Method::All, Method::Store, Method::Postings, Method::Centroids];

    fn text(self) -> &'static str {
        match self {
            Method::Graph => "HNSW graph",
            Method::Matches => "matching vectors",
            Method::All => "all vectors",
            Method::Store => "scan of the store",
            Method::Postings => "inverted index",
            Method::Centroids => "centroids",
        }
    }
}

/// The scores and ids a search found, best first, and how, if there was anything to search.
pub(crate) type Nearest = (Vec<(f64, u64)>, Option<Method>);

/// How many searches used each method, for a `PROFILE` line: ` by HNSW graph`, or
/// ` by HNSW graph (3), matching vectors (1)`. Empty without any.
pub(crate) fn methods_text(searches: [u64; Method::ALL.len()]) -> String {
    let used: Vec<(Method, u64)> = Method::ALL.into_iter().zip(searches).filter(|(_, n)| *n > 0).collect();
    match &used[..] {
        [] => String::new(),
        [(method, _)] => format!(" by {}", method.text()),
        several => {
            let parts: Vec<String> = several.iter().map(|(m, n)| format!("{} ({n})", m.text())).collect();
            format!(" by {}", parts.join(", "))
        }
    }
}

/// What a vector index is searched with: a vector (dense), token weights (sparse), or a
/// vector per token (multi-vector).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum VectorQuery {
    Dense(Vec<f64>),
    Sparse(BTreeMap<String, f64>),
    Multi(Vec<Vec<f64>>),
}

/// What `value` searches index `def` with (`None` for null). A dense index takes a vector
/// of its dimensions, not zero for cosine; a sparse one a map of token to weight (as
/// `vector.embedSparse` makes it); a multi-vector one a list of vectors of its
/// dimensions (as `vector.embedMulti` makes it). `what` searches, for errors.
pub(crate) fn query_vector(what: &str, def: &IndexDef, value: &Value) -> Result<Option<VectorQuery>> {
    match def.kind {
        IndexKind::SparseVector => crate::sparse_vector::query_weights(what, value).map(|q| q.map(VectorQuery::Sparse)),
        IndexKind::MultiVector { dimensions, .. } => {
            crate::multi_vector::query_vectors(what, def, dimensions, value).map(|q| q.map(VectorQuery::Multi))
        }
        _ => Ok(dense_query(what, def, value)?.map(VectorQuery::Dense)),
    }
}

/// The vector `value` to search dense index `def` with (`None` for null).
fn dense_query(what: &str, def: &IndexDef, value: &Value) -> Result<Option<Vec<f64>>> {
    let (dimensions, similarity) = vector_params(def);
    let Some(q) = vector_arg(what, value)? else { return Ok(None) };
    if q.len() != dimensions as usize {
        return Err(Error::Semantic(format!(
            "{what}: index `{}` has {dimensions} dimensions, the query vector {}",
            def.name,
            q.len()
        )));
    }
    if similarity == Similarity::Cosine && q.iter().all(|x| *x == 0.0) {
        return Err(Error::Semantic(format!("{what}: a zero vector has no cosine similarity")));
    }
    Ok(Some(q))
}

/// The `k` entities of vector index `def` most similar to `q` (of the index's dimensions,
/// not zero for cosine) among those whose filter properties pass every predicate of
/// `filter`: their scores and ids, best first (ties by id). All that pass, if they are
/// fewer. Exact, except for an approximate index on a committed state when its graph is
/// searched; even then the scores are exact and `k` entities are returned if as many pass
/// a (non-empty) filter. Also how they were found, if there was anything to search.
///
/// A sparse index finds the entities that share a token with `q` (neither weight 0),
/// scored as `vector.sparseScore`; a multi-vector one scores as `vector.maxSim`.
pub(crate) fn nearest(
    ctx: &ProcedureContext<'_>,
    def: &IndexDef,
    q: &VectorQuery,
    k: usize,
    filter: &[Predicate],
) -> Result<Nearest> {
    if k == 0 {
        return Ok((Vec::new(), None));
    }
    match q {
        VectorQuery::Dense(q) => nearest_dense(ctx, def, q, k, filter),
        VectorQuery::Sparse(q) => crate::sparse_vector::nearest(ctx, def, q, k, filter),
        VectorQuery::Multi(q) => crate::multi_vector::nearest(ctx, def, q, k, filter),
    }
}

/// The ids among `approx` (approximate scores) to score exactly so that the best `k` are
/// among them, when each approximate score is within `tolerance` of the exact one.
pub(crate) fn near_the_cut(approx: &[(f64, u64)], tolerance: f64, k: usize) -> impl Iterator<Item = u64> + '_ {
    let cut = if approx.len() <= k {
        f64::NEG_INFINITY
    } else {
        let mut sorted: Vec<f64> = approx.iter().map(|a| a.0).collect();
        let i = sorted.len() - k;
        *sorted.select_nth_unstable_by(i, f64::total_cmp).1 - tolerance
    };
    approx.iter().filter(move |(s, _)| *s >= cut).map(|(_, id)| *id)
}

/// The best `k` of `found`: best first, equal scores in id order.
pub(crate) fn best_k(mut found: Vec<(f64, u64)>, k: usize) -> Vec<(f64, u64)> {
    found.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    found.truncate(k);
    found
}

/// [`nearest`] of a dense index.
fn nearest_dense(ctx: &ProcedureContext<'_>, def: &IndexDef, q: &[f64], k: usize, filter: &[Predicate]) -> Result<Nearest> {
    let (dimensions, similarity) = vector_params(def);
    let interrupt = || ctx.check_interrupt();
    let store = ctx.store();
    let exact = |value: &Value| indexed_vector(value, dimensions, similarity).and_then(|v| similarity.score(&v, q));
    // The exact scores of `ids`, from the stored vectors.
    let rescore = |ids: &mut dyn Iterator<Item = u64>| -> Result<Vec<(f64, u64)>> {
        let mut out = Vec::new();
        for (n, id) in ids.enumerate() {
            if n % 256 == 255 {
                interrupt()?;
            }
            if let Some(score) = property(store, def, id, &def.properties[0])?.as_ref().and_then(exact) {
                out.push((score, id));
            }
        }
        Ok(out)
    };
    // The exact scores of those of `approx` that may be among the best `k`, when each of
    // its scores is within `tolerance` of the exact one.
    let near_the_cut = |(approx, tolerance): (Vec<(f64, u64)>, f64)| -> Result<Vec<(f64, u64)>> {
        rescore(&mut near_the_cut(&approx, tolerance, k))
    };

    let (best, method) = match ctx.vectors() {
        // A committed state: the cached index, then exact scores near the cut.
        Some((cache, snapshot)) => {
            let index = cache.get(snapshot, def, &interrupt)?;
            let columns = match &*index {
                VectorIndex::Flat(m) => &m.filters,
                VectorIndex::Approximate(a) => &a.filters,
                VectorIndex::Sparse(_) | VectorIndex::Multi(_) => unreachable!("a dense index"),
            };
            let selected = match filter {
                [] => None,
                filter => Some(Selection::new(columns, filter, &interrupt)?),
            };
            let query = RowQuery::new(similarity, q);
            match (&*index, selected) {
                (VectorIndex::Flat(m), Some(s)) if s.count() <= SUBSET_ROWS.max(m.ids.len() / SUBSET_SHARE) => {
                    let approx = query.scores(s.iter().map(|r| (m.ids[r as usize], m.row(r))), &interrupt)?;
                    (near_the_cut(approx)?, Method::Matches)
                }
                (VectorIndex::Flat(m), selected) => {
                    let (all, tolerance) = m.approximate(q, &*ctx.kernels());
                    let in_use = |r: usize| match &selected {
                        Some(s) => s.contains(r as u32),
                        None => m.ids[r] != FREE,
                    };
                    let approx = all.into_iter().enumerate().filter(|(r, _)| in_use(*r)).map(|(r, s)| (s, m.ids[r]));
                    (near_the_cut((approx.collect(), tolerance))?, Method::All)
                }
                (VectorIndex::Approximate(a), None) => {
                    let ids = a.candidates(q, search_width(k), &interrupt)?;
                    (rescore(&mut ids.into_iter())?, Method::Graph)
                }
                (VectorIndex::Approximate(a), Some(s)) => {
                    match a.candidates_where(q, k, search_width(k), &s, &interrupt)? {
                        Some(ids) => (rescore(&mut ids.into_iter())?, Method::Graph),
                        None => {
                            let rows = s.iter().map(|r| (a.ids[r as usize], a.graph.vector(r)));
                            (near_the_cut(query.scores(rows, &interrupt)?)?, Method::Matches)
                        }
                    }
                }
                (VectorIndex::Sparse(_) | VectorIndex::Multi(_), _) => unreachable!("a dense index"),
            }
        }
        // Inside a transaction (or writing): every entity, as the query sees it.
        None => {
            let mut out = Vec::new();
            for_each_entity(store, def, &interrupt, |id, value| {
                if let Some(score) = exact(&value) {
                    let values = if filter.is_empty() { Vec::new() } else { read_filters(store, def, id)? };
                    if filter.iter().all(|p| p.passes(&values[p.column])) {
                        out.push((score, id));
                    }
                }
                Ok(())
            })?;
            (out, Method::Store)
        }
    };
    Ok((best_k(best, k), Some(method)))
}

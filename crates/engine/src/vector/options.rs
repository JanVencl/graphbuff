//! Index options: the kind of index `CREATE … INDEX … OPTIONS {…}` asks for, a vector
//! index's embedding model, and the `SHOW INDEXES` row of an index.

use super::*;

/// The kind of index `CREATE [VECTOR | FULLTEXT | POINT] INDEX … OPTIONS {…}` asks for. A vector
/// index needs `indexConfig: {`vector.dimensions`: n}` and may name
/// `vector.similarity_function` (`'cosine'`, the default, or `'euclidean'`); it is
/// approximate (HNSW) with `vector.hnsw.enabled: true` or when `vector.hnsw.m` or
/// `vector.hnsw.ef_construction` is given (defaults 16 and 100); a full-text
/// index takes `fulltext.analyzer` and `fulltext.eventually_consistent` (see
/// [`fulltext_kind`](crate::fulltext::fulltext_kind)), a point index the `spatial.*`
/// bounds (see [`point_kind`](crate::point_index::point_kind)); `indexProvider` is accepted and
/// ignored.
pub fn index_kind(kind: IndexType, options: &BTreeMap<String, Value>) -> Result<IndexKind> {
    let mut config = BTreeMap::new();
    for (k, v) in options {
        match (k.as_str(), v) {
            ("indexProvider", Value::String(_) | Value::Null) => {}
            ("indexConfig", Value::Map(m)) => config = (**m).clone(),
            ("indexConfig", Value::Null) => {}
            ("indexProvider" | "indexConfig", o) => {
                return Err(Error::Type(format!("index option `{k}` does not accept {}", o.type_name())));
            }
            _ => return Err(Error::Semantic(format!("unknown index option `{k}`"))),
        }
    }
    if kind == IndexType::Fulltext {
        return crate::fulltext::fulltext_kind(&config);
    }
    if kind == IndexType::Point {
        return crate::point_index::point_kind(&config);
    }
    if kind == IndexType::Text {
        return crate::text_index::text_kind(&config);
    }
    if kind == IndexType::Lookup {
        return crate::text_index::lookup_kind(&config);
    }
    if kind == IndexType::Range {
        if let Some(k) = config.keys().next() {
            return Err(Error::Semantic(format!("unknown index setting `{k}` for a range index")));
        }
        return Ok(IndexKind::Range);
    }
    let form = match config.get("vector.type") {
        None | Some(Value::Null) => "dense",
        Some(Value::String(t)) => match t.to_ascii_lowercase().as_str() {
            "dense" => "dense",
            "sparse" => "sparse",
            "multi" => "multi",
            _ => return Err(Error::Semantic(format!("`vector.type` is 'dense', 'sparse' or 'multi', not '{t}'"))),
        },
        Some(o) => return Err(Error::Type(format!("`vector.type` needs a STRING, not {}", o.type_name()))),
    };
    let (mut dimensions, mut similarity, mut similarity_given) = (None, Similarity::Cosine, false);
    let (mut enabled, mut m, mut ef) = (None, None, None);
    let (mut compressed, mut bits, mut centroids) = (None, None, None);
    let hnsw_int = |k: &str, v: &Value, min: u16, max: u16| -> Result<u16> {
        match v {
            Value::Int(n) if (i64::from(min)..=i64::from(max)).contains(n) => Ok(*n as u16),
            o => Err(Error::Semantic(format!("`{k}` needs an integer from {min} to {max}, not {o}"))),
        }
    };
    for (k, v) in &config {
        match (k.as_str(), v) {
            ("vector.hnsw.enabled", Value::Bool(b)) => enabled = Some(*b),
            ("vector.hnsw.enabled", o) => {
                return Err(Error::Type(format!("`vector.hnsw.enabled` needs a BOOLEAN, not {}", o.type_name())));
            }
            ("vector.compression.enabled", Value::Bool(b)) => compressed = Some(*b),
            ("vector.compression.enabled", o) => {
                return Err(Error::Type(format!("`vector.compression.enabled` needs a BOOLEAN, not {}", o.type_name())));
            }
            ("vector.compression.bits", Value::Int(n)) if matches!(n, 1 | 2 | 4 | 8) => bits = Some(*n as u8),
            ("vector.compression.bits", o) => {
                return Err(Error::Semantic(format!("`vector.compression.bits` is 1, 2, 4 or 8, not {o}")));
            }
            ("vector.compression.centroids", Value::Int(n))
                if (1..=i64::from(CompressionConfig::MAX_CENTROIDS)).contains(n) =>
            {
                centroids = Some(*n as u32);
            }
            ("vector.compression.centroids", o) => {
                return Err(Error::Semantic(format!(
                    "`vector.compression.centroids` needs an integer from 1 to {}, not {o}",
                    CompressionConfig::MAX_CENTROIDS
                )));
            }
            ("vector.hnsw.m", v) => m = Some(hnsw_int(k, v, 2, HnswConfig::MAX_M)?),
            ("vector.hnsw.ef_construction", v) => {
                ef = Some(hnsw_int(k, v, 1, HnswConfig::MAX_EF_CONSTRUCTION)?);
            }
            ("vector.dimensions", Value::Int(n)) if (1..=i64::from(MAX_VECTOR_DIMENSIONS)).contains(n) => {
                dimensions = Some(*n as u32);
            }
            ("vector.dimensions", o) => {
                return Err(Error::Semantic(format!(
                    "`vector.dimensions` needs an integer from 1 to {MAX_VECTOR_DIMENSIONS}, not {}",
                    o
                )));
            }
            ("vector.similarity_function", Value::String(f)) => {
                similarity_given = true;
                similarity = Similarity::parse(f).ok_or_else(|| {
                    Error::Semantic(format!(
                        "`vector.similarity_function` is 'cosine' or 'euclidean', not '{f}'"
                    ))
                })?;
            }
            ("vector.similarity_function", o) => {
                return Err(Error::Type(format!("`vector.similarity_function` does not accept {}", o.type_name())));
            }
            // Recorded on the definition: see `embedding_model`.
            ("vector.embedding_model" | "vector.type", _) => {}
            (k, _) if k.starts_with("vector.") => {
                return Err(Error::Unsupported(format!("vector index setting `{k}` is not supported")));
            }
            _ => return Err(Error::Semantic(format!("unknown index setting `{k}` for a vector index"))),
        }
    }
    let compression = match compressed {
        Some(false) if bits.is_some() || centroids.is_some() => {
            return Err(Error::Semantic(
                "`vector.compression.bits` and `vector.compression.centroids` need `vector.compression.enabled: true`".into(),
            ));
        }
        Some(false) => None,
        None if bits.is_none() && centroids.is_none() => None,
        _ => Some(CompressionConfig {
            centroids: centroids.unwrap_or(CompressionConfig::DEFAULT.centroids),
            bits: bits.unwrap_or(CompressionConfig::DEFAULT.bits),
        }),
    };
    if compression.is_some() && form != "multi" {
        return Err(Error::Semantic(
            "only a multi-vector index (`vector.type`: 'multi') takes `vector.compression.*`".into(),
        ));
    }
    if form == "sparse" {
        if dimensions.is_some() || similarity_given || enabled.is_some() || m.is_some() || ef.is_some() {
            return Err(Error::Semantic(
                "a sparse vector index takes no `vector.dimensions`, `vector.similarity_function` or `vector.hnsw.*`".into(),
            ));
        }
        return Ok(IndexKind::SparseVector);
    }
    if form == "multi" && similarity_given {
        return Err(Error::Semantic(
            "a multi-vector index scores by MaxSim (dot products) and takes no `vector.similarity_function`".into(),
        ));
    }
    let dimensions = dimensions.ok_or_else(|| {
        Error::Semantic("a vector index needs OPTIONS {indexConfig: {`vector.dimensions`: n}}".into())
    })?;
    let hnsw = match enabled {
        Some(false) if m.is_some() || ef.is_some() => {
            return Err(Error::Semantic(
                "`vector.hnsw.m` and `vector.hnsw.ef_construction` need `vector.hnsw.enabled: true`".into(),
            ));
        }
        Some(false) => None,
        None if m.is_none() && ef.is_none() => None,
        _ => Some(HnswConfig {
            m: m.unwrap_or(HnswConfig::DEFAULT.m),
            ef_construction: ef.unwrap_or(HnswConfig::DEFAULT.ef_construction),
        }),
    };
    if form == "multi" {
        if hnsw.is_some() && compression.is_some() {
            return Err(Error::Semantic(
                "a multi-vector index takes candidates from an HNSW graph (`vector.hnsw.*`) or from centroids \
                 (`vector.compression.*`), not both"
                    .into(),
            ));
        }
        return Ok(IndexKind::MultiVector { dimensions, hnsw, compression });
    }
    Ok(IndexKind::Vector { dimensions, similarity, hnsw })
}

/// The `vector.embedding_model` of a vector index's `OPTIONS`: the model that makes its
/// vectors, used by search to embed query text.
pub fn embedding_model(options: &BTreeMap<String, Value>) -> Result<Option<String>> {
    let Some(Value::Map(config)) = options.get("indexConfig") else { return Ok(None) };
    match config.get("vector.embedding_model") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(m)) if !m.trim().is_empty() => Ok(Some(m.as_ref().to_owned())),
        Some(o) => Err(Error::Type(format!("`vector.embedding_model` needs a model name (a STRING), not {o}"))),
    }
}

/// A `SHOW INDEXES` / `db.indexes()` row: name, entity type, label or type, properties,
/// index type and options.
pub fn index_row(d: IndexDef) -> Vec<Value> {
    let options = match d.kind {
        IndexKind::Range => BTreeMap::new(),
        IndexKind::Point | IndexKind::Text | IndexKind::Lookup => {
            BTreeMap::from([("indexConfig".to_string(), Value::map(BTreeMap::new()))])
        }
        IndexKind::Vector { dimensions, similarity, hnsw } => {
            let mut config = BTreeMap::from([
                ("vector.dimensions".to_string(), Value::Int(i64::from(dimensions))),
                ("vector.similarity_function".to_string(), Value::String(similarity.name().into())),
                ("vector.hnsw.enabled".to_string(), Value::Bool(hnsw.is_some())),
            ]);
            if let Some(m) = &d.embedding_model {
                config.insert("vector.embedding_model".into(), Value::string(m.clone()));
            }
            if let Some(h) = hnsw {
                config.insert("vector.hnsw.m".into(), Value::Int(i64::from(h.m)));
                config.insert("vector.hnsw.ef_construction".into(), Value::Int(i64::from(h.ef_construction)));
            }
            BTreeMap::from([("indexConfig".to_string(), Value::map(config))])
        }
        IndexKind::SparseVector | IndexKind::MultiVector { .. } => {
            let mut config = BTreeMap::new();
            if let IndexKind::MultiVector { dimensions, hnsw, compression } = d.kind {
                config.insert("vector.type".to_string(), Value::String("multi".into()));
                config.insert("vector.dimensions".to_string(), Value::Int(i64::from(dimensions)));
                config.insert("vector.hnsw.enabled".to_string(), Value::Bool(hnsw.is_some()));
                if let Some(h) = hnsw {
                    config.insert("vector.hnsw.m".into(), Value::Int(i64::from(h.m)));
                    config.insert("vector.hnsw.ef_construction".into(), Value::Int(i64::from(h.ef_construction)));
                }
                config.insert("vector.compression.enabled".to_string(), Value::Bool(compression.is_some()));
                if let Some(c) = compression {
                    config.insert("vector.compression.bits".into(), Value::Int(i64::from(c.bits)));
                    // Not shown when it follows the number of token vectors.
                    if c.centroids != 0 {
                        config.insert("vector.compression.centroids".into(), Value::Int(i64::from(c.centroids)));
                    }
                }
            } else {
                config.insert("vector.type".to_string(), Value::String("sparse".into()));
            }
            if let Some(m) = &d.embedding_model {
                config.insert("vector.embedding_model".into(), Value::string(m.clone()));
            }
            BTreeMap::from([("indexConfig".to_string(), Value::map(config))])
        }
        IndexKind::Fulltext { analyzer } => BTreeMap::from([(
            "indexConfig".to_string(),
            Value::map(BTreeMap::from([
                ("fulltext.analyzer".to_string(), Value::String(analyzer.name().into())),
                ("fulltext.eventually_consistent".to_string(), Value::Bool(false)),
            ])),
        )]),
    };
    // A full-text index on several labels shows them as `A|B`; a lookup index has none.
    let (labels, properties) = if d.is_lookup() {
        (Value::Null, Value::Null)
    } else {
        (
            Value::string(d.labels().collect::<Vec<_>>().join("|")),
            Value::list(d.properties.into_iter().map(Value::from).collect()),
        )
    };
    vec![
        Value::string(d.name),
        Value::String(d.entity.text().into()),
        labels,
        properties,
        Value::String(d.kind.text().into()),
        Value::map(options),
    ]
}

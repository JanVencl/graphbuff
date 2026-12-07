//! Index definitions: property, vector, full-text and point indexes, and their encoding.

use crate::codec::{Decoder, Encoder};
use crate::{Error, Result};

/// Whether an index covers nodes (by label) or relationships (by type).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexEntity {
    Node,
    Relationship,
}

impl IndexEntity {
    /// `NODE` or `RELATIONSHIP`, as `SHOW INDEXES` lists it.
    pub fn text(self) -> &'static str {
        match self {
            IndexEntity::Node => "NODE",
            IndexEntity::Relationship => "RELATIONSHIP",
        }
    }
}

/// Most properties a composite index may have (its keys must fit a B+tree key).
pub const MAX_INDEX_PROPERTIES: usize = 16;

/// Most dimensions a vector index may have.
pub const MAX_VECTOR_DIMENSIONS: u32 = 4096;

/// Set in the similarity byte of an encoded vector index that is approximate (HNSW).
const HNSW_FLAG: u8 = 0x80;
/// Set in the similarity byte of a vector index that records its embedding model; the
/// model's name follows the HNSW settings.
const MODEL_FLAG: u8 = 0x40;
/// Set in the similarity byte of a sparse vector index ([`IndexKind::SparseVector`]).
const SPARSE_FLAG: u8 = 0x20;
/// Set in the similarity byte of a multi-vector index ([`IndexKind::MultiVector`]).
const MULTI_FLAG: u8 = 0x10;
/// Set in the similarity byte of a compressed multi-vector index; its number of centroids
/// and bits per dimension follow the HNSW settings.
const COMPRESSED_FLAG: u8 = 0x08;

/// How vectors are compared. Scores are normalized to [0, 1] as Neo4j does, higher
/// meaning more similar: cosine `(1 + cos) / 2`, euclidean `1 / (1 + d²)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VectorSimilarity {
    Cosine,
    Euclidean,
}

impl VectorSimilarity {
    /// `'cosine'` or `'euclidean'` (any case), as in index options.
    pub fn parse(name: &str) -> Option<VectorSimilarity> {
        match name.to_ascii_lowercase().as_str() {
            "cosine" => Some(VectorSimilarity::Cosine),
            "euclidean" => Some(VectorSimilarity::Euclidean),
            _ => None,
        }
    }

    /// `COSINE` or `EUCLIDEAN`, as `SHOW INDEXES` shows it.
    pub fn name(self) -> &'static str {
        match self {
            VectorSimilarity::Cosine => "COSINE",
            VectorSimilarity::Euclidean => "EUCLIDEAN",
        }
    }

    /// The normalized score of `a` and `b` (same length); `None` for cosine with a zero
    /// vector.
    pub fn score(self, a: &[f64], b: &[f64]) -> Option<f64> {
        match self {
            VectorSimilarity::Cosine => {
                let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
                for (x, y) in a.iter().zip(b) {
                    dot += x * y;
                    na += x * x;
                    nb += y * y;
                }
                if na == 0.0 || nb == 0.0 {
                    return None;
                }
                let cos = (dot / (na * nb).sqrt()).clamp(-1.0, 1.0);
                Some((1.0 + cos) / 2.0)
            }
            VectorSimilarity::Euclidean => {
                let d2: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
                Some(1.0 / (1.0 + d2))
            }
        }
    }
}

/// How a full-text index splits text into terms (Lucene's analyzers, as Neo4j names
/// them).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Analyzer {
    /// Words (Unicode word boundaries), lowercased.
    #[default]
    StandardNoStopWords,
    /// Words, lowercased, without English stop words.
    Standard,
    /// Words, lowercased, without English stop words and possessive `'s`, stemmed
    /// (Porter).
    English,
    /// Runs of letters, lowercased.
    Simple,
    /// Runs of letters, lowercased, without English stop words.
    Stop,
    /// Runs of non-whitespace characters, as written.
    Whitespace,
    /// The whole value as one term, as written.
    Keyword,
}

impl Analyzer {
    pub const ALL: [Analyzer; 7] = [
        Analyzer::StandardNoStopWords,
        Analyzer::Standard,
        Analyzer::English,
        Analyzer::Simple,
        Analyzer::Stop,
        Analyzer::Whitespace,
        Analyzer::Keyword,
    ];

    /// Its name in index options, such as `standard-no-stop-words`.
    pub fn name(self) -> &'static str {
        match self {
            Analyzer::StandardNoStopWords => "standard-no-stop-words",
            Analyzer::Standard => "standard",
            Analyzer::English => "english",
            Analyzer::Simple => "simple",
            Analyzer::Stop => "stop",
            Analyzer::Whitespace => "whitespace",
            Analyzer::Keyword => "keyword",
        }
    }

    /// The analyzer named `name` (any case).
    pub fn parse(name: &str) -> Option<Analyzer> {
        Analyzer::ALL.into_iter().find(|a| a.name().eq_ignore_ascii_case(name))
    }

    fn code(self) -> u8 {
        Analyzer::ALL.iter().position(|a| *a == self).expect("listed") as u8 + 1
    }

    fn from_code(code: u8) -> Option<Analyzer> {
        Analyzer::ALL.get(usize::from(code).checked_sub(1)?).copied()
    }
}

/// The settings of an approximate vector index: a graph of the vectors (HNSW) searched
/// instead of every vector. `m` is the number of neighbours a vector keeps per layer
/// (twice that on the bottom layer), `ef_construction` how many candidates an insertion
/// considers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HnswConfig {
    pub m: u16,
    pub ef_construction: u16,
}

impl HnswConfig {
    /// Neo4j's defaults.
    pub const DEFAULT: HnswConfig = HnswConfig { m: 16, ef_construction: 100 };
    /// The largest `m` (Neo4j's).
    pub const MAX_M: u16 = 512;
    /// The largest `ef_construction` (Neo4j's).
    pub const MAX_EF_CONSTRUCTION: u16 = 3200;

    pub fn is_valid(self) -> bool {
        (2..=Self::MAX_M).contains(&self.m) && (1..=Self::MAX_EF_CONSTRUCTION).contains(&self.ef_construction)
    }
}

/// The settings of a compressed multi-vector index (PLAID): token vectors are kept as the
/// nearest of `centroids` centroids (k-means; 0: as many as the number of token vectors
/// calls for) and their difference from it, `bits` per dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CompressionConfig {
    pub centroids: u32,
    pub bits: u8,
}

impl CompressionConfig {
    pub const DEFAULT: CompressionConfig = CompressionConfig { centroids: 0, bits: 2 };
    /// The most centroids (a token's centroid is kept in 16 bits).
    pub const MAX_CENTROIDS: u32 = 1 << 16;

    pub fn is_valid(self) -> bool {
        matches!(self.bits, 1 | 2 | 4 | 8) && self.centroids <= Self::MAX_CENTROIDS
    }
}

/// What an index is: a property index answering seeks, a vector index answering
/// nearest-neighbour queries over one list-of-numbers property, a full-text index
/// answering text queries over string properties, or a point index answering distance
/// and bounding-box seeks over one point property.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum IndexKind {
    #[default]
    Range,
    Vector {
        dimensions: u32,
        similarity: VectorSimilarity,
        /// Approximate search (HNSW); `None`: exact search over every vector.
        hnsw: Option<HnswConfig>,
    },
    /// Lexical weights (bge-m3's sparse output): a list of tokens and a list of their
    /// weights, scored by the dot product over shared tokens with an inverted index.
    SparseVector,
    /// A vector per token (bge-m3's ColBERT output), stored one after another in one flat
    /// list of numbers, scored by MaxSim.
    MultiVector {
        dimensions: u32,
        /// Candidates from a graph of all token vectors (HNSW); `None`: every one is scored.
        hnsw: Option<HnswConfig>,
        /// Token vectors kept compressed, candidates from their centroids; never with `hnsw`.
        compression: Option<CompressionConfig>,
    },
    Fulltext {
        analyzer: Analyzer,
    },
    Point,
    /// A string index (trigrams) on one property, for `STARTS WITH`, `ENDS WITH` and
    /// `CONTAINS`.
    Text,
    /// A token lookup index: the labels of all nodes, or the types of all relationships.
    /// No label or properties.
    Lookup,
}

impl IndexKind {
    /// `RANGE`, `VECTOR`, `FULLTEXT`, `POINT`, `TEXT` or `LOOKUP`, as `SHOW INDEXES` lists it.
    pub fn text(self) -> &'static str {
        match self {
            IndexKind::Range => "RANGE",
            IndexKind::Vector { .. } | IndexKind::SparseVector | IndexKind::MultiVector { .. } => "VECTOR",
            IndexKind::Fulltext { .. } => "FULLTEXT",
            IndexKind::Point => "POINT",
            IndexKind::Text => "TEXT",
            IndexKind::Lookup => "LOOKUP",
        }
    }
}

/// An index on one or more properties of the nodes with a label, or of the
/// relationships of a type: a property (range) index, a vector index, or a full-text
/// index (which may cover several labels or types).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IndexDef {
    pub name: String,
    pub entity: IndexEntity,
    /// The label (node index) or relationship type (relationship index).
    pub label: String,
    /// Further labels or types of a full-text index; empty for other indexes.
    pub extra_labels: Vec<String>,
    /// One property, or several for a composite index (in order). A vector index has its
    /// vector property first (a sparse one its tokens, then its weights), then its filter
    /// properties.
    pub properties: Vec<String>,
    pub kind: IndexKind,
    /// The embedding model that made a vector index's vectors (`vector.embedding_model`),
    /// if it was given: search uses it to embed query text. Always `None` for other kinds.
    pub embedding_model: Option<String>,
}

impl IndexDef {
    /// A single-property node index.
    pub fn node(name: impl Into<String>, label: impl Into<String>, property: impl Into<String>) -> IndexDef {
        IndexDef {
            name: name.into(),
            entity: IndexEntity::Node,
            label: label.into(),
            extra_labels: Vec::new(),
            properties: vec![property.into()],
            kind: IndexKind::Range,
            embedding_model: None,
        }
    }

    /// A vector index on one property of the nodes with `label`, or of the relationships
    /// of a type (`entity`).
    pub fn vector(
        name: impl Into<String>,
        entity: IndexEntity,
        label: impl Into<String>,
        property: impl Into<String>,
        dimensions: u32,
        similarity: VectorSimilarity,
    ) -> IndexDef {
        IndexDef {
            name: name.into(),
            entity,
            label: label.into(),
            extra_labels: Vec::new(),
            properties: vec![property.into()],
            kind: IndexKind::Vector { dimensions, similarity, hnsw: None },
            embedding_model: None,
        }
    }

    /// The same vector index, searched approximately with `hnsw`.
    pub fn with_hnsw(mut self, hnsw: HnswConfig) -> IndexDef {
        if let IndexKind::Vector { hnsw: h, .. } | IndexKind::MultiVector { hnsw: h, .. } = &mut self.kind {
            *h = Some(hnsw);
        }
        self
    }

    /// A sparse vector index on the `tokens` and `weights` properties of the nodes with
    /// `label`, or of the relationships of a type (`entity`).
    pub fn sparse_vector(
        name: impl Into<String>,
        entity: IndexEntity,
        label: impl Into<String>,
        tokens: impl Into<String>,
        weights: impl Into<String>,
    ) -> IndexDef {
        IndexDef {
            properties: vec![tokens.into(), weights.into()],
            kind: IndexKind::SparseVector,
            ..IndexDef::vector(name, entity, label, "", 1, VectorSimilarity::Cosine)
        }
    }

    /// A multi-vector index on one property: vectors of `dimensions`, one after another.
    pub fn multi_vector(
        name: impl Into<String>,
        entity: IndexEntity,
        label: impl Into<String>,
        property: impl Into<String>,
        dimensions: u32,
    ) -> IndexDef {
        IndexDef {
            kind: IndexKind::MultiVector { dimensions, hnsw: None, compression: None },
            ..IndexDef::vector(name, entity, label, property, dimensions, VectorSimilarity::Cosine)
        }
    }

    /// The same multi-vector index, its token vectors compressed with `compression`.
    pub fn with_compression(mut self, compression: CompressionConfig) -> IndexDef {
        if let IndexKind::MultiVector { compression: c, .. } = &mut self.kind {
            *c = Some(compression);
        }
        self
    }

    /// The same vector index, recording `model` as the embedding model of its vectors.
    pub fn with_model(mut self, model: impl Into<String>) -> IndexDef {
        self.embedding_model = Some(model.into());
        self
    }

    /// The same vector index with `filters` as its filter properties.
    pub fn with_filters(mut self, filters: impl IntoIterator<Item = String>) -> IndexDef {
        self.properties.extend(filters);
        self
    }

    /// The filter properties of a vector index: kept next to its vectors, for filters
    /// applied during a search. Empty for other indexes.
    pub fn filter_properties(&self) -> &[String] {
        match self.kind {
            IndexKind::SparseVector => self.properties.get(2..).unwrap_or_default(),
            _ if self.is_vector() => self.properties.get(1..).unwrap_or_default(),
            _ => &[],
        }
    }

    /// The properties that tell indexes of one kind apart: all but the filter properties
    /// of a vector index.
    fn key_properties(&self) -> &[String] {
        &self.properties[..self.properties.len() - self.filter_properties().len()]
    }

    /// A full-text index on `properties` of the nodes with any of `labels`, or of the
    /// relationships of any of the types (`entity`).
    pub fn fulltext(
        name: impl Into<String>,
        entity: IndexEntity,
        labels: Vec<String>,
        properties: Vec<String>,
        analyzer: Analyzer,
    ) -> IndexDef {
        let mut labels = labels.into_iter();
        IndexDef {
            name: name.into(),
            entity,
            label: labels.next().unwrap_or_default(),
            extra_labels: labels.collect(),
            properties,
            kind: IndexKind::Fulltext { analyzer },
            embedding_model: None,
        }
    }

    /// Whether this is a vector index of any form: a vector per entity, lexical weights
    /// (sparse) or a vector per token (multi-vector).
    pub fn is_vector(&self) -> bool {
        matches!(self.kind, IndexKind::Vector { .. } | IndexKind::SparseVector | IndexKind::MultiVector { .. })
    }

    /// Whether this is a vector index of one vector per entity.
    pub fn is_dense_vector(&self) -> bool {
        matches!(self.kind, IndexKind::Vector { .. })
    }

    pub fn is_fulltext(&self) -> bool {
        matches!(self.kind, IndexKind::Fulltext { .. })
    }

    /// A point index on one property of the nodes with `label`, or of the relationships
    /// of a type (`entity`).
    pub fn point(
        name: impl Into<String>,
        entity: IndexEntity,
        label: impl Into<String>,
        property: impl Into<String>,
    ) -> IndexDef {
        IndexDef {
            name: name.into(),
            entity,
            label: label.into(),
            extra_labels: Vec::new(),
            properties: vec![property.into()],
            kind: IndexKind::Point,
            embedding_model: None,
        }
    }

    pub fn is_point(&self) -> bool {
        self.kind == IndexKind::Point
    }

    /// A text index on one property of the nodes with `label`, or of the relationships
    /// of a type (`entity`).
    pub fn text(
        name: impl Into<String>,
        entity: IndexEntity,
        label: impl Into<String>,
        property: impl Into<String>,
    ) -> IndexDef {
        IndexDef { kind: IndexKind::Text, ..IndexDef::point(name, entity, label, property) }
    }

    pub fn is_text(&self) -> bool {
        self.kind == IndexKind::Text
    }

    /// The token lookup index of the nodes' labels or the relationships' types.
    pub fn lookup(name: impl Into<String>, entity: IndexEntity) -> IndexDef {
        IndexDef {
            name: name.into(),
            entity,
            label: String::new(),
            extra_labels: Vec::new(),
            properties: Vec::new(),
            kind: IndexKind::Lookup,
            embedding_model: None,
        }
    }

    pub fn is_lookup(&self) -> bool {
        self.kind == IndexKind::Lookup
    }

    /// Whether the engine keeps the index's contents (vector, full-text, point and text
    /// indexes; a lookup index has none of its own): the store keeps only its definition.
    pub fn is_engine_kept(&self) -> bool {
        !matches!(self.kind, IndexKind::Range)
    }

    /// The labels (or types) the index covers: [`label`](Self::label), then the
    /// [`extra_labels`](Self::extra_labels) of a full-text index.
    pub fn labels(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.label.as_str()).chain(self.extra_labels.iter().map(String::as_str))
    }

    /// Whether `self` and `other` are indexes of the same kind (range, vector or
    /// full-text) on the same labels or types and properties: one makes the other
    /// redundant. The filter properties of vector indexes do not count.
    pub fn same_index(&self, other: &IndexDef) -> bool {
        let mut a: Vec<&str> = self.labels().collect();
        let mut b: Vec<&str> = other.labels().collect();
        a.sort_unstable();
        b.sort_unstable();
        std::mem::discriminant(&self.kind) == std::mem::discriminant(&other.kind)
            && self.entity == other.entity
            && a == b
            && self.key_properties() == other.key_properties()
    }

    /// A single-property relationship index.
    pub fn relationship(
        name: impl Into<String>,
        rel_type: impl Into<String>,
        property: impl Into<String>,
    ) -> IndexDef {
        IndexDef {
            name: name.into(),
            entity: IndexEntity::Relationship,
            label: rel_type.into(),
            extra_labels: Vec::new(),
            properties: vec![property.into()],
            kind: IndexKind::Range,
            embedding_model: None,
        }
    }

    /// Whether `self` is a property (range) index on exactly these properties of
    /// `label` (a label or type). Vector indexes cover nothing: they answer no seeks.
    pub fn covers(&self, entity: IndexEntity, label: &str, properties: &[String]) -> bool {
        self.kind == IndexKind::Range && self.same_schema(entity, label, properties)
    }

    /// Whether `self` is on exactly these properties of `label`, whatever its kind.
    pub fn same_schema(&self, entity: IndexEntity, label: &str, properties: &[String]) -> bool {
        self.entity == entity && self.label == label && self.properties == properties
    }

    /// The indexed schema in Cypher style: `:Label(a, b)` or `[:TYPE](a)` (`:A|B(a)` for a
    /// full-text index on several labels), without the filter properties of a vector index.
    pub fn target(&self) -> String {
        if self.is_lookup() {
            return match self.entity {
                IndexEntity::Node => "labels(n)".into(),
                IndexEntity::Relationship => "type(r)".into(),
            };
        }
        let props = self.key_properties().join(", ");
        let labels = self.labels().collect::<Vec<_>>().join("|");
        match self.entity {
            IndexEntity::Node => format!(":{labels}({props})"),
            IndexEntity::Relationship => format!("[:{labels}]({props})"),
        }
    }

    /// Checks that `self` is well formed and does not clash with `existing`.
    pub fn check_new(&self, existing: &[IndexDef]) -> Result<()> {
        if self.is_lookup() {
            if !self.label.is_empty() || !self.properties.is_empty() {
                return Err(Error::Semantic("a lookup index has no label, type or properties".into()));
            }
        } else if self.properties.is_empty() {
            return Err(Error::Semantic("an index needs at least one property".into()));
        }
        if let IndexKind::MultiVector { hnsw, compression: Some(c), .. } = self.kind {
            if hnsw.is_some() {
                return Err(Error::Semantic(
                    "a multi-vector index takes candidates from an HNSW graph or from centroids, not both".into(),
                ));
            }
            if !c.is_valid() {
                return Err(Error::Semantic(format!(
                    "compression needs `vector.compression.bits` 1, 2, 4 or 8 and at most {} `vector.compression.centroids`",
                    CompressionConfig::MAX_CENTROIDS
                )));
            }
        }
        if let IndexKind::Vector { dimensions, hnsw, .. } | IndexKind::MultiVector { dimensions, hnsw, .. } = self.kind {
            if hnsw.is_some_and(|h| !h.is_valid()) {
                return Err(Error::Semantic(format!(
                    "HNSW needs `vector.hnsw.m` from 2 to {} and `vector.hnsw.ef_construction` from 1 to {}",
                    HnswConfig::MAX_M,
                    HnswConfig::MAX_EF_CONSTRUCTION
                )));
            }
            if dimensions == 0 || dimensions > MAX_VECTOR_DIMENSIONS {
                return Err(Error::Semantic(format!(
                    "a vector index needs 1 to {MAX_VECTOR_DIMENSIONS} dimensions, not {dimensions}"
                )));
            }
        }
        if self.kind == IndexKind::SparseVector && self.properties.len() < 2 {
            return Err(Error::Semantic("a sparse vector index is on a tokens and a weights property".into()));
        }
        if (self.is_point() || self.is_text()) && self.properties.len() != 1 {
            return Err(Error::Semantic(format!("a {} index is on exactly one property", self.kind.text().to_lowercase())));
        }
        if let Some(m) = &self.embedding_model
            && (!self.is_vector() || m.trim().is_empty() || m.len() > 256)
        {
            return Err(Error::Semantic(if self.is_vector() {
                "`vector.embedding_model` needs a model name".into()
            } else {
                "only a vector index records an embedding model".into()
            }));
        }
        if !self.extra_labels.is_empty() && !self.is_fulltext() {
            return Err(Error::Semantic("only a full-text index covers several labels or types".into()));
        }
        for (i, l) in self.extra_labels.iter().enumerate() {
            if *l == self.label || self.extra_labels[..i].contains(l) {
                return Err(Error::Semantic(format!("`{l}` is repeated in the index")));
            }
        }
        if self.properties.len() > MAX_INDEX_PROPERTIES {
            return Err(Error::Semantic(format!(
                "an index can have at most {MAX_INDEX_PROPERTIES} properties"
            )));
        }
        for (i, p) in self.properties.iter().enumerate() {
            if self.properties[..i].contains(p) {
                return Err(Error::Semantic(format!(
                    "property `{p}` is repeated in the index"
                )));
            }
        }
        for ix in existing {
            if ix.name == self.name {
                return Err(Error::Constraint(format!(
                    "an index named `{}` already exists",
                    self.name
                )));
            }
            if ix.same_index(self) {
                return Err(Error::Constraint(format!(
                    "{} index on {} already exists",
                    match self.kind {
                        IndexKind::Range => "an",
                        IndexKind::Vector { .. } => "a vector",
                        IndexKind::SparseVector => "a sparse vector",
                        IndexKind::MultiVector { .. } => "a multi-vector",
                        IndexKind::Fulltext { .. } => "a full-text",
                        IndexKind::Point => "a point",
                        IndexKind::Text => "a text",
                        IndexKind::Lookup => "a lookup",
                    },
                    self.target()
                )));
            }
        }
        Ok(())
    }

    /// Encodes the definition (persistent format 6 and hybrid log 3 on).
    pub(crate) fn encode(&self, e: &mut Encoder) {
        e.str(&self.name);
        e.u8(match self.entity {
            IndexEntity::Node => 1,
            IndexEntity::Relationship => 2,
        });
        e.str(&self.label);
        e.strings(&self.properties);
    }

    pub(crate) fn decode(d: &mut Decoder) -> Result<IndexDef> {
        let name = d.str()?;
        let entity = match d.u8()? {
            1 => IndexEntity::Node,
            2 => IndexEntity::Relationship,
            t => return Err(d.corrupt(format!("unknown index entity {t}"))),
        };
        let label = d.str()?;
        let properties = d.strings()?;
        if properties.is_empty() || properties.len() > MAX_INDEX_PROPERTIES {
            return Err(d.corrupt(format!("index `{name}` has {} properties", properties.len())));
        }
        Ok(IndexDef {
            name,
            entity,
            label,
            extra_labels: Vec::new(),
            properties,
            kind: IndexKind::Range,
            embedding_model: None,
        })
    }

    /// Encodes a vector index: the definition as [`encode`](Self::encode) writes it, then
    /// its dimensions and similarity (persistent format 9, hybrid log op 14, memory
    /// snapshot 6). An approximate index sets [`HNSW_FLAG`] in the similarity byte and
    /// follows it with `m` and `ef_construction`; one that records its embedding model sets
    /// [`MODEL_FLAG`] and ends with the model's name. Filter properties follow the vector
    /// property in the definition's properties. 0.5 and older refuse an index with filter
    /// properties or a model. A sparse index sets [`SPARSE_FLAG`] (dimensions 0), a
    /// multi-vector one [`MULTI_FLAG`] (similarity cosine); 0.6 and older refuse both. A
    /// compressed multi-vector index sets [`COMPRESSED_FLAG`] and follows the HNSW settings
    /// (it has none) with its number of centroids and bits; 0.6, and builds from before it
    /// was added, refuse it (an unknown similarity).
    pub(crate) fn encode_vector(&self, e: &mut Encoder) {
        let mut compression = None;
        let (dimensions, code, hnsw) = match self.kind {
            IndexKind::Vector { dimensions, similarity, hnsw } => (
                dimensions,
                match similarity {
                    VectorSimilarity::Cosine => 1,
                    VectorSimilarity::Euclidean => 2,
                },
                hnsw,
            ),
            IndexKind::SparseVector => (0, 1 | SPARSE_FLAG, None),
            IndexKind::MultiVector { dimensions, hnsw, compression: c } => {
                compression = c;
                (dimensions, 1 | MULTI_FLAG | if c.is_some() { COMPRESSED_FLAG } else { 0 }, hnsw)
            }
            _ => unreachable!("encode_vector of another index"),
        };
        self.encode(e);
        e.u32(dimensions);
        let model = if self.embedding_model.is_some() { MODEL_FLAG } else { 0 };
        match hnsw {
            None => e.u8(code | model),
            Some(h) => {
                e.u8(code | model | HNSW_FLAG);
                e.u32(u32::from(h.m));
                e.u32(u32::from(h.ef_construction));
            }
        }
        if let Some(c) = compression {
            e.u32(c.centroids);
            e.u8(c.bits);
        }
        if let Some(m) = &self.embedding_model {
            e.str(m);
        }
    }

    pub(crate) fn decode_vector(d: &mut Decoder) -> Result<IndexDef> {
        let mut def = IndexDef::decode(d)?;
        let dimensions = d.u32()?;
        let code = d.u8()?;
        let form = code & (SPARSE_FLAG | MULTI_FLAG);
        let similarity = match code & !(HNSW_FLAG | MODEL_FLAG | SPARSE_FLAG | MULTI_FLAG | COMPRESSED_FLAG) {
            1 => VectorSimilarity::Cosine,
            2 => VectorSimilarity::Euclidean,
            t => return Err(d.corrupt(format!("unknown vector similarity {t}"))),
        };
        let hnsw = if code & HNSW_FLAG != 0 {
            let (m, ef) = (d.u32()?, d.u32()?);
            let h = HnswConfig { m: u16::try_from(m).unwrap_or(0), ef_construction: u16::try_from(ef).unwrap_or(0) };
            if !h.is_valid() {
                return Err(d.corrupt(format!("bad HNSW settings of vector index `{}`", def.name)));
            }
            Some(h)
        } else {
            None
        };
        let compression = if code & COMPRESSED_FLAG != 0 {
            let (centroids, bits) = (d.u32()?, d.u8()?);
            let c = CompressionConfig { centroids, bits };
            if form != MULTI_FLAG || hnsw.is_some() || !c.is_valid() {
                return Err(d.corrupt(format!("bad compression of vector index `{}`", def.name)));
            }
            Some(c)
        } else {
            None
        };
        if code & MODEL_FLAG != 0 {
            def.embedding_model = Some(d.str()?);
        }
        let bad = |d: &Decoder, def: &IndexDef| d.corrupt(format!("bad vector index `{}`", def.name));
        def.kind = match form {
            0 => IndexKind::Vector { dimensions, similarity, hnsw },
            SPARSE_FLAG => {
                if dimensions != 0 || hnsw.is_some() || similarity != VectorSimilarity::Cosine || def.properties.len() < 2 {
                    return Err(bad(d, &def));
                }
                def.kind = IndexKind::SparseVector;
                return Ok(def);
            }
            MULTI_FLAG if similarity == VectorSimilarity::Cosine => IndexKind::MultiVector { dimensions, hnsw, compression },
            _ => return Err(bad(d, &def)),
        };
        if dimensions == 0 || dimensions > MAX_VECTOR_DIMENSIONS {
            return Err(bad(d, &def));
        }
        Ok(def)
    }

    /// Encodes the vector indexes among `defs`.
    pub(crate) fn encode_vector_list(defs: &[IndexDef], e: &mut Encoder) {
        let vectors: Vec<&IndexDef> = defs.iter().filter(|d| d.is_vector()).collect();
        e.len(vectors.len());
        for d in vectors {
            d.encode_vector(e);
        }
    }

    pub(crate) fn decode_vector_list(d: &mut Decoder) -> Result<Vec<IndexDef>> {
        let n = d.len(8)?;
        (0..n).map(|_| IndexDef::decode_vector(d)).collect()
    }

    /// Encodes a full-text index: the definition as [`encode`](Self::encode) writes it,
    /// then its further labels and its analyzer (persistent format 10, hybrid log op 15,
    /// memory snapshot 7).
    pub(crate) fn encode_fulltext(&self, e: &mut Encoder) {
        let IndexKind::Fulltext { analyzer } = self.kind else {
            unreachable!("encode_fulltext of another index")
        };
        self.encode(e);
        e.strings(&self.extra_labels);
        e.u8(analyzer.code());
    }

    pub(crate) fn decode_fulltext(d: &mut Decoder) -> Result<IndexDef> {
        let mut def = IndexDef::decode(d)?;
        def.extra_labels = d.strings()?;
        let code = d.u8()?;
        let analyzer = Analyzer::from_code(code).ok_or_else(|| d.corrupt(format!("unknown analyzer {code}")))?;
        def.kind = IndexKind::Fulltext { analyzer };
        Ok(def)
    }

    /// Encodes the full-text indexes among `defs`.
    pub(crate) fn encode_fulltext_list(defs: &[IndexDef], e: &mut Encoder) {
        let texts: Vec<&IndexDef> = defs.iter().filter(|d| d.is_fulltext()).collect();
        e.len(texts.len());
        for d in texts {
            d.encode_fulltext(e);
        }
    }

    pub(crate) fn decode_fulltext_list(d: &mut Decoder) -> Result<Vec<IndexDef>> {
        let n = d.len(8)?;
        (0..n).map(|_| IndexDef::decode_fulltext(d)).collect()
    }

    /// Encodes the point indexes among `defs`, each as [`encode`](Self::encode) writes it
    /// (persistent format 11, hybrid log op 16, memory snapshot 8).
    pub(crate) fn encode_point_list(defs: &[IndexDef], e: &mut Encoder) {
        let points: Vec<&IndexDef> = defs.iter().filter(|d| d.is_point()).collect();
        e.len(points.len());
        for d in points {
            d.encode(e);
        }
    }

    pub(crate) fn decode_point(d: &mut Decoder) -> Result<IndexDef> {
        let mut def = IndexDef::decode(d)?;
        if def.properties.len() != 1 {
            return Err(d.corrupt(format!("point index `{}` has {} properties", def.name, def.properties.len())));
        }
        def.kind = IndexKind::Point;
        Ok(def)
    }

    pub(crate) fn decode_point_list(d: &mut Decoder) -> Result<Vec<IndexDef>> {
        let n = d.len(8)?;
        (0..n).map(|_| IndexDef::decode_point(d)).collect()
    }

    /// Encodes the text and lookup indexes among `defs`, each as a kind tag (1 text,
    /// 2 lookup) and the definition's name, entity, label and properties (persistent
    /// format 12, hybrid log op 17, memory snapshot 9). Later kinds take further tags.
    pub(crate) fn encode_tagged_list(defs: &[IndexDef], e: &mut Encoder) {
        let tagged: Vec<&IndexDef> = defs.iter().filter(|d| d.is_text() || d.is_lookup()).collect();
        e.len(tagged.len());
        for d in tagged {
            d.encode_tagged(e);
        }
    }

    /// One definition of [`encode_tagged_list`](Self::encode_tagged_list).
    pub(crate) fn encode_tagged(&self, e: &mut Encoder) {
        e.u8(match self.kind {
            IndexKind::Text => 1,
            IndexKind::Lookup => 2,
            _ => unreachable!("encode_tagged of a {} index", self.kind.text()),
        });
        e.str(&self.name);
        e.u8(match self.entity {
            IndexEntity::Node => 1,
            IndexEntity::Relationship => 2,
        });
        e.str(&self.label);
        e.strings(&self.properties);
    }

    pub(crate) fn decode_tagged(d: &mut Decoder) -> Result<IndexDef> {
        let tag = d.u8()?;
        let name = d.str()?;
        let entity = match d.u8()? {
            1 => IndexEntity::Node,
            2 => IndexEntity::Relationship,
            t => return Err(d.corrupt(format!("unknown index entity {t}"))),
        };
        let label = d.str()?;
        let properties = d.strings()?;
        let def = match tag {
            1 if properties.len() == 1 => IndexDef::text(name, entity, label, properties[0].clone()),
            2 if properties.is_empty() && label.is_empty() => IndexDef::lookup(name, entity),
            1 | 2 => return Err(d.corrupt(format!("bad index `{name}`"))),
            t => return Err(d.corrupt(format!("unknown index kind {t}"))),
        };
        Ok(def)
    }

    pub(crate) fn decode_tagged_list(d: &mut Decoder) -> Result<Vec<IndexDef>> {
        let n = d.len(8)?;
        (0..n).map(|_| IndexDef::decode_tagged(d)).collect()
    }
}

#[cfg(test)]
mod vector_definition_tests {
    use super::*;
    use crate::codec::{Decoder, Encoder};

    fn encoded(def: &IndexDef) -> Vec<u8> {
        let mut e = Encoder::new();
        def.encode_vector(&mut e);
        e.buf
    }

    #[test]
    fn compressed_multi_vector_definitions() {
        let plain = IndexDef::multi_vector("m", IndexEntity::Node, "D", "v", 1024);
        let compressed = plain.clone().with_compression(CompressionConfig { centroids: 512, bits: 4 }).with_model("bge-m3");
        for def in [&plain, &compressed, &compressed.clone().with_filters(["g".to_string()])] {
            let buf = encoded(def);
            assert_eq!(&IndexDef::decode_vector(&mut Decoder::new(&buf, "test")).unwrap(), def);
        }
        // The similarity byte: builds that do not know the flag see an unknown similarity
        // (0.6 knew HNSW and model only; builds since, also sparse and multi).
        let mut head = Encoder::new();
        plain.encode(&mut head);
        let at = head.buf.len() + 4;
        let byte = encoded(&compressed)[at];
        assert_eq!(byte, 1 | MULTI_FLAG | COMPRESSED_FLAG | MODEL_FLAG);
        assert!(!matches!(byte & !(HNSW_FLAG | MODEL_FLAG | SPARSE_FLAG | MULTI_FLAG), 1 | 2));
        assert_eq!(encoded(&plain)[at], 1 | MULTI_FLAG, "an index without compression is encoded as before");
        // Refused: compression of another form, with HNSW, or out of range.
        let bad = |def: IndexDef, flags: u8, tail: &[u8]| {
            let mut buf = encoded(&def);
            buf[at] |= flags;
            buf.extend_from_slice(tail);
            IndexDef::decode_vector(&mut Decoder::new(&buf, "test")).unwrap_err().to_string()
        };
        let dense = IndexDef::vector("m", IndexEntity::Node, "D", "v", 1024, VectorSimilarity::Cosine);
        assert!(bad(dense, COMPRESSED_FLAG, &[0, 0, 0, 0, 2]).contains("bad compression"));
        let hnsw = plain.clone().with_hnsw(HnswConfig::DEFAULT);
        assert!(bad(hnsw, COMPRESSED_FLAG, &[0, 0, 0, 0, 2]).contains("bad compression"));
        assert!(bad(plain.clone(), COMPRESSED_FLAG, &[0, 0, 0, 0, 3]).contains("bad compression"));
        let too_many = (CompressionConfig::MAX_CENTROIDS + 1).to_le_bytes();
        assert!(bad(plain.clone(), COMPRESSED_FLAG, &[too_many[0], too_many[1], too_many[2], too_many[3], 2]).contains("bad compression"));
        // A new index is checked the same.
        let both = plain.clone().with_hnsw(HnswConfig::DEFAULT).with_compression(CompressionConfig::DEFAULT);
        assert!(both.check_new(&[]).unwrap_err().to_string().contains("not both"));
        let bits = plain.with_compression(CompressionConfig { centroids: 0, bits: 3 });
        assert!(bits.check_new(&[]).unwrap_err().to_string().contains("1, 2, 4 or 8"));
    }
}

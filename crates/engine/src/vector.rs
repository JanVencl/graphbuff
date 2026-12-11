//! Vectors: `vector.similarity.cosine` / `vector.similarity.euclidean`, and the similarity
//! measures vector indexes score with.
//!
//! * A vector is a list of numbers.
//! * Scores are normalized to [0, 1] as in Neo4j, higher meaning more similar: cosine
//!   `(1 + cos) / 2`, euclidean `1 / (1 + d²)`.

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::path::Path;

use graphbuff_core::{
    Changes, CompressionConfig, Error, GraphStore, HnswConfig, IndexDef, IndexEntity, IndexKind, Kernels, MAX_VECTOR_DIMENSIONS, NodeId,
    RelId, Result, Value, VectorRows, VectorScores, VectorSimilarity as Similarity, vector_row_score,
};
use graphbuff_cypher::ast::IndexType;

use crate::filter_column::{FilterColumn, Predicate, Selection, filter_value};
use crate::hnsw::{Graph, Loaded, Metric};
use crate::index_cache::{Cached, IndexCache, changed_ids};
use crate::procedures::{ProcedureContext, ProcedureRows};

mod approximate;
mod entities;
mod functions;
mod index;
mod matrix;
mod options;
mod rows;
mod search;
#[cfg(test)]
mod tests;

pub(crate) use approximate::*;
pub(crate) use entities::*;
pub(crate) use functions::*;
pub(crate) use index::*;
pub(crate) use matrix::*;
pub(crate) use options::*;
pub(crate) use rows::*;
pub(crate) use search::*;

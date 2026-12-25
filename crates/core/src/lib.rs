//! Core data model and storage for graphbuff.
//!
//! * [`Value`]: the dynamically typed value used by queries and stored as properties.
//! * [`NodeId`] / [`RelId`]: stable entity identifiers.
//! * [`GraphStore`]: the storage interface the query engine runs against.
//! * [`MemoryGraph`]: in-memory [`GraphStore`].
//! * [`HybridGraph`]: a `MemoryGraph` made durable with a write-ahead log and snapshots.
//! * [`PersistentGraph`]: disk-resident paged storage with a bounded page cache.
//! * [`StorageMode`] / [`open_store`]: choose one of these at runtime.
//! * [`Csr`]: compressed sparse row export of the adjacency, for GPU execution.
//! * [`Kernels`] / [`CpuKernels`]: batched expand, filter, aggregate and Top-N kernels over
//!   it.
//! * [`UndirectedGraph`] / [`RelWeights`]: a weighted undirected view of it, for community
//!   detection; [`CommunityWeights`]: the modularity and conductance of communities on it;
//!   [`louvain()`] and [`leiden()`]: Louvain and Leiden communities of it.
//! * [`Series`]: a time series, points in time order with named columns.
//! * [`rng::SplitMix64`]: a seeded random number generator.

pub mod accounting;
#[cfg(feature = "fuzzing")]
#[doc(hidden)]
pub mod fuzzing;
pub mod clock;
mod codec;
pub mod correlation;
pub mod csr;
mod error;
pub mod kernels;
pub mod leiden;
pub mod louvain;
pub mod hybrid;
pub mod idhash;
pub mod interrupt;
pub mod maintenance;
mod memory;
pub mod period;
pub mod persistent;
pub mod rng;
pub mod series;
pub mod sllpa;
pub mod spatial;
mod storage;
mod store;
pub mod temporal;
pub mod tz;
pub mod undirected;
mod value;

pub use csr::{Csr, CsrAdjacency};
pub use error::{Error, Result};
pub use hybrid::{HybridGraph, HybridOptions, SyncPolicy};
pub use kernels::{
    Aggregates, Bits, CmpOp, Column, CpuKernels, ExpandBatch, Hop, KMeansMetric, Kernels, Mask,
    Num, VectorPairScores, VectorRows, VectorScores, color_classes, dot_f32, hop_degree,
    label_mask, layouts, vector_row_score, vector_row_score_f32,
};
pub use leiden::{LeidenSettings, Refinement, leiden};
pub use louvain::{
    Levels, LocalMoving, LouvainSettings, Proposal, dense_communities, louvain, move_classes,
};
pub use maintenance::{BackupInfo, CheckReport};
pub use memory::MemoryGraph;
pub use persistent::{
    BulkLoader, DEFAULT_MAX_TRANSACTION_BYTES, PersistentGraph, PersistentOptions, sync_dir,
};
pub use series::{
    Aggregate, Asof, Borders, Duplicates, Fill, Gather, Gathering, Join, Missing, Overlap, Seek,
    Series, SeriesBuilder, SeriesPoint, Total, Window,
};
pub use sllpa::{LabelMemory, SllpaSettings, sllpa};
pub use spatial::{Crs, Point};
pub use storage::{StorageMode, open_store};
pub use store::{
    Adjacency, Analyzer, Appended, BoxedStore, Changes, CompressionConfig, ConstraintDef,
    ConstraintKind, Direction, Entity, Expansion, GraphStore, HnswConfig, IndexDef, IndexEntity,
    IndexKind, IndexOrder, IndexStats, MAX_INDEX_PROPERTIES, MAX_VECTOR_DIMENSIONS, Outline,
    PropertyType, RelRecord, Scan, SeriesOutline, Snapshot, ValueRange, VectorSimilarity,
};
pub use temporal::{Duration, Temporal, TemporalKind};
pub use tz::Tz;
pub use undirected::{CommunityWeights, RelWeights, UndirectedGraph};
pub use value::{NodeId, Path, RelId, Value, format_float, take_items, write_quoted};

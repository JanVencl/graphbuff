//! # graphbuff-ann
//!
//! Approximate nearest-neighbour search for the vector indexes of `graphbuff`.
//!
//! * [`hnsw`]: the graph an approximate vector index searches instead of every vector.
//! * [`plaid`]: the compressed token vectors of a multi-vector index.
//! * [`kmeans`]: k-means over vectors, which trains PLAID's centroids and runs
//!   `algo.kmeans`.
//! * [`knn`]: the exact k nearest neighbours of every vector, which runs `algo.knn`.
//! * [`hdbscan`]: density-based clusters of vectors, which runs `algo.hdbscan`.
//!
//! The first two save to and load from their own files, so an index need not be rebuilt
//! after a restart. The indexes themselves (what is indexed, keeping it current) are in the engine.

pub mod hdbscan;
pub mod hnsw;
pub mod kmeans;
pub mod knn;
pub mod plaid;

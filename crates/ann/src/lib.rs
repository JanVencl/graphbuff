//! # graphbuff-ann
//!
//! Approximate nearest-neighbour search for the vector indexes of `graphbuff`.
//!
//! * [`hnsw`]: the graph an approximate vector index searches instead of every vector.
//! * [`plaid`]: the compressed token vectors of a multi-vector index.
//!
//! Both save to and load from their own files, so an index need not be rebuilt after a
//! restart. The indexes themselves (what is indexed, keeping it current) are in the engine.

pub mod hnsw;
pub mod plaid;

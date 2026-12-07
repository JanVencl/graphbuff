//! # graphbuff-util
//!
//! Parts of the `graphbuff` engine that need none of its state.
//!
//! * [`csv`]: locating a `LOAD CSV` file or URL and reading its records.
//! * [`gzip`]: decompressing gzip files as they are read.
//! * [`regex`]: Cypher's `=~`, Java's syntax matched with the `regex` crate.
//! * [`unicode`]: `normalize()` and `IS NORMALIZED`.

pub mod csv;
pub mod gzip;
pub mod regex;
pub mod unicode;

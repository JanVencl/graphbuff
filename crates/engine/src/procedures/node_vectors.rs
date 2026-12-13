//! The node vectors of the vector algorithms (`algo.kmeans`, `algo.hdbscan`, `algo.knn`),
//! checked the same way for all.
//!
//! * [`read`] gives the vectors of a subgraph's nodes in node-id order, as `f32` rows (unit
//!   length for cosine).
//! * A dense vector index that covers the label and property with the same similarity
//!   gives its rows; else the property is read. Both give the same rows.
//! * A missing value, a value that is not a non-empty list of finite numbers, a number
//!   outside the range of `f32`, another dimension, or an all-zero vector for cosine fails
//!   the call, naming the node.

use graphbuff_core::{Csr, Error, Result, Value, VectorSimilarity};

use super::ProcedureContext;
use crate::vector::{NodeRows, row_of};

/// `value` as a vector: a non-empty list of finite numbers; else what is wrong with it.
pub(super) fn numbers(value: &Value) -> std::result::Result<Vec<f64>, String> {
    let Value::List(items) = value else {
        return Err(format!("is {}, not a list of numbers", value.type_name()));
    };
    if items.is_empty() {
        return Err("is an empty list".into());
    }
    items
        .iter()
        .enumerate()
        .map(|(i, x)| match x {
            Value::Int(n) => Ok(*n as f64),
            Value::Float(f) if f.is_finite() => Ok(*f),
            Value::Float(_) => Err(format!("holds {x} at index {i}, not a finite number")),
            x => Err(format!("holds {} at index {i}, not a number", x.type_name())),
        })
        .collect()
}

/// Setting `similarity`: `'EUCLIDEAN'` or `'COSINE'`, in any case; else what is wrong with
/// it.
pub(super) fn similarity(value: &Value) -> std::result::Result<VectorSimilarity, String> {
    match value.as_str().map(str::to_ascii_uppercase).as_deref() {
        Some("EUCLIDEAN") => Ok(VectorSimilarity::Euclidean),
        Some("COSINE") => Ok(VectorSimilarity::Cosine),
        _ => Err(format!("`similarity` must be 'EUCLIDEAN' or 'COSINE', not '{}'", value.as_str().unwrap_or_default())),
    }
}

/// What is wrong with `row` (from [`row_of`]) as a vector of `similarity`, if anything.
pub(super) fn row_problem(row: &[f32], similarity: VectorSimilarity) -> Option<&'static str> {
    if row.iter().any(|x| !x.is_finite()) {
        return Some("holds a number outside the range of 32-bit floats");
    }
    if similarity == VectorSimilarity::Cosine && row.iter().all(|x| *x == 0.0) {
        return Some("cannot be scaled to unit length for COSINE");
    }
    None
}

/// The vectors in property `key` of the nodes of `csr` (of `labels`) in node order, `d`
/// each, and `d` (0 without nodes). Errors name procedure `name`.
pub(super) fn read(
    ctx: &ProcedureContext<'_>,
    name: &str,
    labels: &[String],
    key: &str,
    similarity: VectorSimilarity,
    csr: &Csr,
) -> Result<(Vec<f32>, usize)> {
    let indexed = NodeRows::find(ctx, labels, key, similarity)?;
    let fail = |node: u64, problem: &str| Err(Error::Type(format!("{name}: `{key}` of node {node} {problem}")));
    let mut out: Vec<f32> = Vec::new();
    let mut first: Option<(u64, usize)> = None;
    for (i, &node) in csr.nodes().iter().enumerate() {
        if i % 4096 == 4095 {
            ctx.check_interrupt()?;
        }
        let owned;
        let row: &[f32] = match indexed.get(node.0) {
            Some(row) => row,
            None => {
                let value = ctx.store().node_property(node, key)?.unwrap_or(Value::Null);
                if value.is_null() {
                    return fail(node.0, "is missing");
                }
                let v = match numbers(&value) {
                    Ok(v) => v,
                    Err(problem) => return fail(node.0, &problem),
                };
                if similarity == VectorSimilarity::Cosine && v.iter().all(|x| *x == 0.0) {
                    return fail(node.0, "is all zeros, which has no direction for COSINE");
                }
                owned = row_of(&v, similarity);
                &owned
            }
        };
        match first {
            None => first = Some((node.0, row.len())),
            Some((other, d)) if d != row.len() => {
                return fail(node.0, &format!("has {} dimensions, but that of node {other} has {d}", row.len()));
            }
            Some(_) => {}
        }
        if let Some(problem) = row_problem(row, similarity) {
            return fail(node.0, problem);
        }
        out.extend_from_slice(row);
    }
    Ok((out, first.map_or(0, |(_, d)| d)))
}

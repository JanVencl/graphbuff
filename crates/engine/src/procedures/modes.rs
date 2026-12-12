//! The stream, stats and write forms of the per-node graph algorithms.
//!
//! * An algorithm is a [`NodeAlgorithm`]: its name, columns and a function that computes a
//!   [`NodeOutput`] from the configuration map.
//! * [`register`] adds its three procedures:
//!   * `algo.<name>(config)`: one row per node, the node and its columns;
//!   * `algo.<name>.stats(config)`: one row, the algorithm's summary and `computeMillis`;
//!   * `algo.<name>.write(config)`: the stats row with `writeMillis` and
//!     `nodePropertiesWritten`, after setting node property `writeProperty` of every node
//!     the algorithm covered.
//! * [`size_distribution`] and [`value_distribution`] build the summary maps, with
//!   nearest-rank percentiles.

use std::collections::BTreeMap;

use graphbuff_core::clock::Instant;

use super::{ProcedureContext, ProcedureRows, ProcedureSignature, Procedures};
use crate::{Error, Result, Value};

/// What a per-node algorithm computed.
pub(super) struct NodeOutput {
    /// The stream form's rows: per node covered, by node index, the node and its columns.
    pub rows: ProcedureRows,
    /// The column of `rows` that the write form stores.
    pub write: usize,
    /// The summary columns of the stats form, without `computeMillis`; built only for the
    /// stats and write forms.
    pub summary: Box<dyn FnOnce() -> Vec<Value>>,
}

impl NodeOutput {
    /// Rows from [`super::per_node`], writing column 1.
    pub fn new(rows: ProcedureRows, summary: impl FnOnce() -> Vec<Value> + 'static) -> NodeOutput {
        NodeOutput { rows, write: 1, summary: Box::new(summary) }
    }
}

/// A per-node graph algorithm, registered in three forms by [`register`].
#[derive(Clone, Copy)]
pub(super) struct NodeAlgorithm {
    /// The stream form's name, such as `algo.wcc`.
    pub name: &'static str,
    /// The stream form's columns after `node`.
    pub columns: &'static [&'static str],
    /// The stats form's columns before `computeMillis`.
    pub summary: &'static [&'static str],
    /// What the write form stores, for its description.
    pub writes: &'static str,
    /// The stream form's description.
    pub description: &'static str,
    /// Computes the result from the configuration map.
    pub run: fn(&ProcedureContext<'_>, &Value) -> Result<NodeOutput>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Stream,
    Stats,
    Write,
}

/// Registers `algo` as `<name>`, `<name>.stats` and `<name>.write`.
pub(super) fn register(p: &mut Procedures, algo: NodeAlgorithm) {
    let config = || Value::map(BTreeMap::new());
    let name = algo.name;
    let stream = ProcedureSignature::new(name, super::NONE, ["node"].iter().chain(algo.columns).copied())
        .optional("config", config())
        .description(algo.description);
    let stats_columns = || algo.summary.iter().copied().chain(["computeMillis"]);
    let stats = ProcedureSignature::new(&format!("{name}.stats"), super::NONE, stats_columns())
        .optional("config", config())
        .description(&format!(
            "The summary of {name} without changing the graph: {}, and computeMillis. Config as {name}.",
            algo.summary.join(", ")
        ));
    let write = ProcedureSignature::new(
        &format!("{name}.write"),
        super::NONE,
        stats_columns().chain(["writeMillis", "nodePropertiesWritten"]),
    )
    .optional("config", config())
    .writes()
    .description(&format!(
        "Runs {name} and sets node property writeProperty (required) of every node it covers to {}; yields \
         the columns of {name}.stats, writeMillis and nodePropertiesWritten. Config as {name}, with \
         writeProperty.",
        algo.writes
    ));
    for (sig, mode) in [(stream, Mode::Stream), (stats, Mode::Stats), (write, Mode::Write)] {
        p.register(sig, move |ctx, args| call(ctx, &args[0], algo, mode)).expect("built-in procedures are valid");
    }
}

/// Runs `algo` in `mode`.
fn call(ctx: &ProcedureContext<'_>, config: &Value, algo: NodeAlgorithm, mode: Mode) -> Result<ProcedureRows> {
    let (config, property) = match mode {
        Mode::Write => {
            let (config, [property]) = write_config(algo.name, config, ["writeProperty"])?;
            (config, Some(property))
        }
        _ => (config.clone(), None),
    };
    let started = Instant::now();
    let out = (algo.run)(ctx, &config)?;
    if mode == Mode::Stream {
        return Ok(out.rows);
    }
    let compute = millis(started);
    let mut row = (out.summary)();
    row.push(compute);
    if let Some(property) = property {
        let started = Instant::now();
        let written = out.rows.len() as i64;
        for mut r in out.rows {
            let value = std::mem::replace(&mut r[out.write], Value::Null);
            ctx.set_property(&r[0], &property, value)?;
        }
        ctx.check_interrupt()?;
        row.extend([millis(started), Value::Int(written)]);
    }
    Ok(vec![row])
}

/// The milliseconds since `since`.
pub(super) fn millis(since: Instant) -> Value {
    Value::Int(since.elapsed().as_millis().min(i64::MAX as u128) as i64)
}

/// The configuration of a write form without the settings `keys`, and their values: each
/// required, a non-empty string.
pub(super) fn write_config<const N: usize>(name: &str, config: &Value, keys: [&str; N]) -> Result<(Value, [String; N])> {
    let bad = |m: String| Error::Semantic(format!("{name}.write: {m}"));
    let mut map = match config {
        Value::Map(m) => (**m).clone(),
        Value::Null => BTreeMap::new(),
        o => return Err(bad(format!("the configuration must be a map, not {}", o.type_name()))),
    };
    let mut values = Vec::with_capacity(N);
    for key in keys {
        match map.remove(key) {
            None | Some(Value::Null) => return Err(bad(format!("`{key}` is required"))),
            Some(Value::String(s)) if s.is_empty() => return Err(bad(format!("`{key}` must not be empty"))),
            Some(Value::String(s)) => values.push(s.to_string()),
            Some(o) => return Err(bad(format!("`{key}` must be a string, not {}", o.type_name()))),
        }
    }
    Ok((Value::map(map), values.try_into().expect("one value per key")))
}

/// The percentiles of a distribution map, in per mille: `p50` … `p999`.
const PERCENTILES: [(&str, usize); 6] =
    [("p50", 500), ("p75", 750), ("p90", 900), ("p95", 950), ("p99", 990), ("p999", 999)];

/// The nearest-rank percentile `per_mille` of `sorted` (ascending, not empty): the value at
/// rank `ceil(per_mille * n / 1000)`, counted from 1, and at least rank 1.
fn percentile<T: Copy>(sorted: &[T], per_mille: usize) -> T {
    let rank = (per_mille * sorted.len()).div_ceil(1000).max(1);
    sorted[rank - 1]
}

/// The number of distinct `ids` and the distribution of their group sizes: `min`, `max`
/// and the percentiles as integers, `mean` as a float. Every entry is `null` without ids.
pub(super) fn size_distribution(ids: &[i64]) -> (Value, Value) {
    let mut sizes: BTreeMap<i64, i64> = BTreeMap::new();
    for &id in ids {
        *sizes.entry(id).or_default() += 1;
    }
    let mut sizes: Vec<i64> = sizes.into_values().collect();
    sizes.sort_unstable();
    let count = Value::Int(sizes.len() as i64);
    if sizes.is_empty() {
        return (count, empty_distribution(false));
    }
    let mut map = BTreeMap::new();
    map.insert("min".to_string(), Value::Int(sizes[0]));
    map.insert("max".to_string(), Value::Int(sizes[sizes.len() - 1]));
    map.insert("mean".to_string(), Value::Float(ids.len() as f64 / sizes.len() as f64));
    for (key, p) in PERCENTILES {
        map.insert(key.to_string(), Value::Int(percentile(&sizes, p)));
    }
    (count, Value::map(map))
}

/// The distribution of `values`: `min`, `max`, `mean`, the percentiles and `stdDev` (the
/// population standard deviation), as floats. Sums run in ascending order of value. Every
/// entry is `null` without values.
pub(super) fn value_distribution(values: &[f64]) -> Value {
    if values.is_empty() {
        return empty_distribution(true);
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let mean = mean(&sorted);
    let variance = sorted.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / sorted.len() as f64;
    let mut map = BTreeMap::new();
    map.insert("min".to_string(), Value::Float(sorted[0]));
    map.insert("max".to_string(), Value::Float(sorted[sorted.len() - 1]));
    map.insert("mean".to_string(), Value::Float(mean));
    map.insert("stdDev".to_string(), Value::Float(variance.sqrt()));
    for (key, p) in PERCENTILES {
        map.insert(key.to_string(), Value::Float(percentile(&sorted, p)));
    }
    Value::map(map)
}

/// The mean of `sorted` (ascending, not empty), summed in that order.
pub(super) fn mean(sorted: &[f64]) -> f64 {
    sorted.iter().sum::<f64>() / sorted.len() as f64
}

/// A distribution map of nothing: every key `null`.
fn empty_distribution(std_dev: bool) -> Value {
    let keys = ["min", "max", "mean"].into_iter().chain(PERCENTILES.map(|(k, _)| k)).chain(std_dev.then_some("stdDev"));
    Value::map(keys.map(|k| (k.to_string(), Value::Null)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_percentiles() {
        let ten: Vec<i64> = (1..=10).collect();
        let got: Vec<i64> = PERCENTILES.iter().map(|&(_, p)| percentile(&ten, p)).collect();
        assert_eq!(got, [5, 8, 9, 10, 10, 10]);
        assert_eq!(percentile(&[7], 500), 7);
        let thousand: Vec<i64> = (1..=1000).collect();
        let got: Vec<i64> = PERCENTILES.iter().map(|&(_, p)| percentile(&thousand, p)).collect();
        assert_eq!(got, [500, 750, 900, 950, 990, 999]);
    }

    #[test]
    fn distributions() {
        let (count, dist) = size_distribution(&[3, 3, 1, 3, 9]);
        assert_eq!(count, Value::Int(3));
        let Value::Map(m) = dist else { panic!() };
        assert_eq!((m["min"].clone(), m["max"].clone(), m["p50"].clone()), (Value::Int(1), Value::Int(3), Value::Int(1)));
        assert_eq!(m["mean"], Value::Float(5.0 / 3.0));
        let (count, dist) = size_distribution(&[]);
        assert_eq!(count, Value::Int(0));
        let Value::Map(m) = dist else { panic!() };
        assert!(m.len() == 9 && m.values().all(|v| *v == Value::Null));
        let Value::Map(m) = value_distribution(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]) else { panic!() };
        assert_eq!((m["mean"].clone(), m["stdDev"].clone(), m["p50"].clone()), (Value::Float(5.0), Value::Float(2.0), Value::Float(4.0)));
        let Value::Map(m) = value_distribution(&[]) else { panic!() };
        assert!(m.len() == 10 && m.values().all(|v| *v == Value::Null));
    }
}

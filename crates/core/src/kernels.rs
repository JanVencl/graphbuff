//! Batched kernels over a [`Csr`] export.
//!
//! Kernels work on dense `u32` node indexes and flat arrays, the form a GPU backend takes.
//! [`Kernels`] is the backend interface; [`CpuKernels`] is the reference implementation and
//! the fallback without a GPU, splitting independent work over threads.
//!
//! * [`Kernels::expand`]: rows (one source node each) to the rows of their relationships,
//!   in [`Csr::expand`] order.
//! * [`Kernels::propagate`]: one hop of walk counts per node, the whole-graph form of a
//!   multi-hop `count(*)`. Walks may reuse a relationship and Cypher paths may not, so the
//!   planner uses it only where they agree.
//! * [`Kernels::bfs`]: hop distances from a set of sources, up to a depth.
//! * [`Kernels::filter`]: a numeric property [`Column`] compared with a constant, with
//!   Cypher's three-valued result (a [`Mask`]); masks combine with `AND`, `OR`, `NOT`.
//! * [`Kernels::aggregate`]: `count`, `sum`, `min`, `max`, `avg` of a column over rows, in
//!   row order, equal to the engine's aggregates value for value.
//!   [`Kernels::aggregate_counts`] does the same over walk counts.
//! * [`Kernels::top_n`]: `ORDER BY column [DESC] LIMIT n` over rows.
//! * [`Kernels::kmeans_assign`]: the nearest k-means centroid of each vector.
//!
//! Columns hold integers and floats only. A property with other values is `Unsupported`,
//! and the caller runs the query on the row engine.

use std::cmp::Ordering;
use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use crate::leiden::{LeidenSettings, Refinement};
use crate::louvain::{LocalMoving, LouvainSettings};
use crate::rng::SplitMix64;
use crate::sllpa::LabelMemory;
use crate::store::VectorSimilarity;
use crate::{Csr, CsrAdjacency, Direction, Error, GraphStore, RelId, Result, UndirectedGraph, Value};

// ---------------------------------------------------------------------------------------
// Bit sets and three-valued masks
// ---------------------------------------------------------------------------------------

/// A fixed-size bit set, one bit per node index.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bits {
    words: Vec<u64>,
    len: usize,
}

impl Bits {
    /// `len` bits, all clear.
    pub fn new(len: usize) -> Bits {
        Bits { words: vec![0; len.div_ceil(64)], len }
    }

    /// `len` bits, all set.
    pub fn ones(len: usize) -> Bits {
        Bits::from_words(vec![u64::MAX; len.div_ceil(64)], len)
    }

    fn from_words(words: Vec<u64>, len: usize) -> Bits {
        debug_assert_eq!(words.len(), len.div_ceil(64));
        let mut b = Bits { words, len };
        if !len.is_multiple_of(64)
            && let Some(w) = b.words.last_mut()
        {
            *w &= (1u64 << (len % 64)) - 1;
        }
        b
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, i: u32) -> bool {
        let i = i as usize;
        i < self.len && (self.words[i / 64] >> (i % 64)) & 1 == 1
    }

    pub fn set(&mut self, i: u32, on: bool) {
        let i = i as usize;
        assert!(i < self.len, "bit {i} out of range (length {})", self.len);
        let bit = 1u64 << (i % 64);
        if on {
            self.words[i / 64] |= bit;
        } else {
            self.words[i / 64] &= !bit;
        }
    }

    /// The number of set bits.
    pub fn count_ones(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    /// The set bits, ascending.
    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        self.words.iter().enumerate().flat_map(|(k, &w)| {
            let mut w = w;
            std::iter::from_fn(move || {
                if w == 0 {
                    return None;
                }
                let b = w.trailing_zeros();
                w &= w - 1;
                Some(k as u32 * 64 + b)
            })
        })
    }

    /// The underlying words (bit `i` is bit `i % 64` of word `i / 64`).
    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// The bits set in either.
    pub fn or(&self, other: &Bits) -> Bits {
        self.zip(other, |a, b| a | b)
    }

    fn zip(&self, other: &Bits, f: impl Fn(u64, u64) -> u64) -> Bits {
        assert_eq!(self.len, other.len, "bit sets of different lengths");
        Bits::from_words(self.words.iter().zip(&other.words).map(|(&a, &b)| f(a, b)).collect(), self.len)
    }
}

/// A three-valued (`true`, `false`, `null`) result per node index, as Cypher predicates
/// give. `true` bits are a subset of the known bits; a node passes a `WHERE` only when its
/// result is `true`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mask {
    value: Bits,
    known: Bits,
}

impl Mask {
    /// Every node `true` (`Some(true)`), `false` or `null` (`None`).
    pub fn all(len: usize, v: Option<bool>) -> Mask {
        match v {
            Some(true) => Mask { value: Bits::ones(len), known: Bits::ones(len) },
            Some(false) => Mask { value: Bits::new(len), known: Bits::ones(len) },
            None => Mask { value: Bits::new(len), known: Bits::new(len) },
        }
    }

    /// A two-valued mask: set bits `true`, the rest `false` (a label test, say).
    pub fn from_bits(bits: Bits) -> Mask {
        let known = Bits::ones(bits.len);
        Mask { value: bits, known }
    }

    pub fn len(&self) -> usize {
        self.value.len
    }

    pub fn is_empty(&self) -> bool {
        self.value.len == 0
    }

    /// The result for node index `i` (`None` is `null`).
    pub fn get(&self, i: u32) -> Option<bool> {
        self.known.get(i).then(|| self.value.get(i))
    }

    /// Whether node index `i`'s result is `true`.
    pub fn passes(&self, i: u32) -> bool {
        self.value.get(i)
    }

    /// The nodes whose result is `true`.
    pub fn passing(&self) -> &Bits {
        &self.value
    }

    /// The nodes whose result is not `null`.
    pub fn known(&self) -> &Bits {
        &self.known
    }

    fn falses(&self) -> Bits {
        self.known.zip(&self.value, |k, v| k & !v)
    }

    /// Cypher `AND` (Kleene logic).
    pub fn and(&self, other: &Mask) -> Mask {
        let value = self.value.zip(&other.value, |a, b| a & b);
        let known = value.zip(&self.falses().zip(&other.falses(), |a, b| a | b), |a, b| a | b);
        Mask { value, known }
    }

    /// Cypher `OR` (Kleene logic).
    pub fn or(&self, other: &Mask) -> Mask {
        let value = self.value.zip(&other.value, |a, b| a | b);
        let known = value.zip(&self.falses().zip(&other.falses(), |a, b| a & b), |a, b| a | b);
        Mask { value, known }
    }

    /// Cypher `NOT`: `null` stays `null`.
    pub fn not(&self) -> Mask {
        Mask { value: self.falses(), known: self.known.clone() }
    }
}

/// The nodes with `label`, as a bit set over `csr`'s node indexes.
pub fn label_mask<S: GraphStore + ?Sized>(store: &S, csr: &Csr, label: &str) -> Result<Bits> {
    let mut bits = Bits::new(csr.node_count());
    for n in store.nodes_with_label(label) {
        if let Some(i) = csr.node_index(n?) {
            bits.set(i, true);
        }
    }
    Ok(bits)
}

// ---------------------------------------------------------------------------------------
// Numeric property columns
// ---------------------------------------------------------------------------------------

/// A number in a [`Column`]: Cypher keeps integers and floats apart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Num {
    Int(i64),
    Float(f64),
}

impl Num {
    fn as_f64(self) -> f64 {
        match self {
            Num::Int(i) => i as f64,
            Num::Float(f) => f,
        }
    }

    pub fn to_value(self) -> Value {
        match self {
            Num::Int(i) => Value::Int(i),
            Num::Float(f) => Value::Float(f),
        }
    }

    pub fn from_value(v: &Value) -> Option<Num> {
        match *v {
            Value::Int(i) => Some(Num::Int(i)),
            Value::Float(f) => Some(Num::Float(f)),
            _ => None,
        }
    }

    /// Cypher `=` on two numbers.
    fn cypher_eq(self, o: Num) -> bool {
        match (self, o) {
            (Num::Int(a), Num::Int(b)) => a == b,
            _ => self.as_f64() == o.as_f64(),
        }
    }

    /// Cypher `<` and friends: `None` (null) when a NaN is involved.
    fn cypher_cmp(self, o: Num) -> Option<Ordering> {
        match (self, o) {
            (Num::Int(a), Num::Int(b)) => Some(a.cmp(&b)),
            _ => self.as_f64().partial_cmp(&o.as_f64()),
        }
    }

    /// The `ORDER BY` order: numerically, NaN above every number.
    fn order(self, o: Num) -> Ordering {
        match (self, o) {
            (Num::Int(a), Num::Int(b)) => a.cmp(&b),
            _ => {
                let (x, y) = (self.as_f64(), o.as_f64());
                x.partial_cmp(&y).unwrap_or_else(|| x.is_nan().cmp(&y.is_nan()))
            }
        }
    }
}

/// `ORDER BY` on optional numbers: nulls after every number.
fn order_opt(a: Option<Num>, b: Option<Num>) -> Ordering {
    match (a, b) {
        (Some(a), Some(b)) => a.order(b),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

/// One numeric property of every node, by node index.
#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    present: Bits,
    data: ColumnData,
}

#[derive(Clone, Debug, PartialEq)]
enum ColumnData {
    Int(Vec<i64>),
    Float(Vec<f64>),
    /// Both kinds: `floats[i]` where `is_float` is set, `ints[i]` otherwise.
    Mixed { ints: Vec<i64>, floats: Vec<f64>, is_float: Bits },
}

impl Column {
    /// Reads property `key` of every node of `csr` from `store` (the state `csr` was built
    /// from). Values that are neither integers nor floats are `Unsupported`.
    pub fn build<S: GraphStore + ?Sized>(store: &S, csr: &Csr, key: &str) -> Result<Column> {
        let mut values = Vec::with_capacity(csr.node_count());
        for &id in csr.nodes() {
            values.push(match store.node_property(id, key)? {
                None | Some(Value::Null) => None,
                Some(v) => Some(Num::from_value(&v).ok_or_else(|| {
                    Error::Unsupported(format!(
                        "a property column holds numbers, but `{key}` of node {} is {}",
                        id.0,
                        v.type_name()
                    ))
                })?),
            });
        }
        Ok(Column::from_values(values))
    }

    /// A column from values by node index (`None` = no value).
    pub fn from_values(values: Vec<Option<Num>>) -> Column {
        let n = values.len();
        let mut present = Bits::new(n);
        let (mut ints, mut floats) = (false, false);
        for (i, v) in values.iter().enumerate() {
            match v {
                Some(Num::Int(_)) => ints = true,
                Some(Num::Float(_)) => floats = true,
                None => continue,
            }
            present.set(i as u32, true);
        }
        let data = match (ints, floats) {
            (_, false) => ColumnData::Int(
                values.iter().map(|v| if let Some(Num::Int(x)) = v { *x } else { 0 }).collect(),
            ),
            (false, true) => ColumnData::Float(
                values.iter().map(|v| if let Some(Num::Float(x)) = v { *x } else { 0.0 }).collect(),
            ),
            (true, true) => {
                let mut is_float = Bits::new(n);
                let mut iv = vec![0i64; n];
                let mut fv = vec![0f64; n];
                for (i, v) in values.iter().enumerate() {
                    match *v {
                        Some(Num::Int(x)) => iv[i] = x,
                        Some(Num::Float(x)) => {
                            fv[i] = x;
                            is_float.set(i as u32, true);
                        }
                        None => {}
                    }
                }
                ColumnData::Mixed { ints: iv, floats: fv, is_float }
            }
        };
        Column { present, data }
    }

    /// Nodes in the column.
    pub fn len(&self) -> usize {
        self.present.len
    }

    pub fn is_empty(&self) -> bool {
        self.present.len == 0
    }

    /// The value of node index `i`, or `None` if it has none.
    #[inline]
    pub fn get(&self, i: u32) -> Option<Num> {
        if !self.present.get(i) {
            return None;
        }
        let k = i as usize;
        Some(match &self.data {
            ColumnData::Int(v) => Num::Int(v[k]),
            ColumnData::Float(v) => Num::Float(v[k]),
            ColumnData::Mixed { ints, floats, is_float } => {
                if is_float.get(i) {
                    Num::Float(floats[k])
                } else {
                    Num::Int(ints[k])
                }
            }
        })
    }

    /// The nodes that have a value.
    pub fn present(&self) -> &Bits {
        &self.present
    }

    /// For a column of integers only (or no values): the largest absolute value, else
    /// `None`. Sums of fewer than `2^53 / bound` such values are exact in any order, as
    /// integers and as floats.
    pub fn int_bound(&self) -> Option<u64> {
        match &self.data {
            ColumnData::Int(v) => Some(self.present.iter().map(|i| v[i as usize].unsigned_abs()).max().unwrap_or(0)),
            ColumnData::Float(_) if self.present.count_ones() == 0 => Some(0),
            _ => None,
        }
    }

    /// Approximate heap memory, in bytes.
    pub fn memory_bytes(&self) -> usize {
        let n = self.present.len;
        n / 8
            + match &self.data {
                ColumnData::Int(_) | ColumnData::Float(_) => n * 8,
                ColumnData::Mixed { .. } => n * 16 + n / 8,
            }
    }
}

/// A comparison of a column with a constant: `column op constant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    /// The operator with its operands swapped: `c op x` is `x op.flip() c`.
    pub fn flip(self) -> CmpOp {
        match self {
            CmpOp::Lt => CmpOp::Gt,
            CmpOp::Le => CmpOp::Ge,
            CmpOp::Gt => CmpOp::Lt,
            CmpOp::Ge => CmpOp::Le,
            o => o,
        }
    }

    /// Cypher's result of `a op b`, for a number `a`.
    fn eval(self, a: Num, b: &Value) -> Option<bool> {
        let Some(b) = Num::from_value(b) else {
            // A number against a non-number: `=` is false, `<>` true, the rest null.
            return match self {
                CmpOp::Eq => Some(false),
                CmpOp::Ne => Some(true),
                _ => None,
            };
        };
        match self {
            CmpOp::Eq => Some(a.cypher_eq(b)),
            CmpOp::Ne => Some(!a.cypher_eq(b)),
            CmpOp::Lt => a.cypher_cmp(b).map(Ordering::is_lt),
            CmpOp::Le => a.cypher_cmp(b).map(Ordering::is_le),
            CmpOp::Gt => a.cypher_cmp(b).map(Ordering::is_gt),
            CmpOp::Ge => a.cypher_cmp(b).map(Ordering::is_ge),
        }
    }
}

// ---------------------------------------------------------------------------------------
// Kernel results
// ---------------------------------------------------------------------------------------

/// The rows an [`expand`](Kernels::expand) produced: per output row, the input row it came
/// from, the node index on the other end and the relationship.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExpandBatch {
    pub rows: Vec<u32>,
    pub targets: Vec<u32>,
    pub rels: Vec<RelId>,
}

impl ExpandBatch {
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    fn append(&mut self, mut other: ExpandBatch) {
        self.rows.append(&mut other.rows);
        self.targets.append(&mut other.targets);
        self.rels.append(&mut other.rels);
    }
}

/// `count(*)`, `count(x)`, `sum(x)`, `avg(x)`, `min(x)` and `max(x)` of a column over a
/// set of rows, as the engine's aggregate functions return them.
#[derive(Clone, Debug, PartialEq)]
pub struct Aggregates {
    /// `count(*)`: rows.
    pub rows: i64,
    /// `count(x)`: rows with a value.
    pub count: i64,
    /// `sum(x)`: an integer while every value is one and the sum fits, else a float.
    pub sum: Value,
    /// `avg(x)`: a float, `null` without values.
    pub avg: Value,
    /// `min(x)`: `null` without values.
    pub min: Value,
    /// `max(x)`: `null` without values.
    pub max: Value,
}

/// The engine's `count`/`sum`/`avg`/`min`/`max` accumulators, for numbers.
struct Acc {
    rows: i64,
    count: i64,
    int: i64,
    float: f64,
    is_float: bool,
    avg: f64,
    min: Option<Num>,
    max: Option<Num>,
}

impl Acc {
    fn new() -> Acc {
        Acc { rows: 0, count: 0, int: 0, float: 0.0, is_float: false, avg: 0.0, min: None, max: None }
    }

    #[inline]
    fn add(&mut self, v: Option<Num>) {
        self.rows += 1;
        let Some(v) = v else { return };
        self.count += 1;
        match v {
            Num::Int(i) => match self.int.checked_add(i) {
                Some(s) => self.int = s,
                None => {
                    self.float += i as f64;
                    self.is_float = true;
                }
            },
            Num::Float(f) => {
                self.float += f;
                self.is_float = true;
            }
        }
        self.avg += v.as_f64();
        self.minmax(v);
    }

    fn minmax(&mut self, v: Num) {
        if self.min.is_none_or(|m| v.order(m) == Ordering::Less) {
            self.min = Some(v);
        }
        if self.max.is_none_or(|m| v.order(m) == Ordering::Greater) {
            self.max = Some(v);
        }
    }

    fn finish(self) -> Aggregates {
        Aggregates {
            rows: self.rows,
            count: self.count,
            sum: if self.is_float { Value::Float(self.int as f64 + self.float) } else { Value::Int(self.int) },
            avg: if self.count == 0 { Value::Null } else { Value::Float(self.avg / self.count as f64) },
            min: self.min.map_or(Value::Null, Num::to_value),
            max: self.max.map_or(Value::Null, Num::to_value),
        }
    }
}

fn overflow(what: &str) -> Error {
    Error::Unsupported(format!("{what} overflows a 64-bit integer; aggregate the rows instead"))
}

// ---------------------------------------------------------------------------------------
// The kernel interface
// ---------------------------------------------------------------------------------------

/// The vectors of a vector index as rows of `f32`, for [`Kernels::vector_scores`]: unit
/// length for cosine, as stored for euclidean. Each value has its own [`id`](Self::id), so
/// that a backend can keep a copy (on a device) while it is in use; a [`patch`](Self::patch)
/// makes a new value that remembers which rows differ from the values before it, so that
/// such a copy can be brought up to date by writing only those.
#[derive(Clone, Debug)]
pub struct VectorRows {
    id: u64,
    dims: usize,
    data: Vec<f32>,
    /// At least the largest row norm.
    max_norm: f64,
    /// Earlier values this one was patched from, newest first, each with the rows (sorted)
    /// that differ from it.
    history: Vec<(u64, Vec<u32>)>,
}

/// How many earlier values a [`VectorRows`] remembers.
const VECTOR_HISTORY: usize = 4;

fn next_rows_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

fn row_norm(row: &[f32]) -> f64 {
    row.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt()
}

impl VectorRows {
    /// Rows of `dims` values each (`data.len()` a multiple of `dims`, `dims` > 0).
    pub fn new(dims: usize, data: Vec<f32>) -> VectorRows {
        assert!(dims > 0 && data.len().is_multiple_of(dims), "rows of {dims} values");
        let max_norm = data.chunks_exact(dims).map(row_norm).fold(0.0, f64::max);
        VectorRows { id: next_rows_id(), dims, data, max_norm, history: Vec::new() }
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    /// Sets the rows at `at` (sorted, distinct) to the rows of `data`, in order, making
    /// this a new value with a new [`id`](Self::id). The number of rows stays the same.
    pub fn patch(&mut self, at: &[u32], data: &[f32]) {
        let d = self.dims;
        assert_eq!(at.len() * d, data.len(), "rows of {d} values");
        assert!(at.windows(2).all(|w| w[0] < w[1]), "sorted rows");
        if at.is_empty() {
            return;
        }
        for (&i, row) in at.iter().zip(data.chunks_exact(d)) {
            let i = i as usize;
            self.data[i * d..(i + 1) * d].copy_from_slice(row);
            self.max_norm = self.max_norm.max(row_norm(row));
        }
        let half = self.len() / 2;
        let mut history = vec![(self.id, at.to_vec())];
        for (id, rows) in self.history.drain(..) {
            let mut merged = Vec::with_capacity(rows.len() + at.len());
            let (mut a, mut b) = (rows.iter().peekable(), at.iter().peekable());
            loop {
                let next = match (a.peek(), b.peek()) {
                    (Some(x), Some(y)) if x < y => a.next(),
                    (Some(x), Some(y)) if x > y => b.next(),
                    (Some(_), Some(_)) => {
                        b.next();
                        a.next()
                    }
                    (Some(_), None) => a.next(),
                    (None, Some(_)) => b.next(),
                    (None, None) => break,
                };
                merged.extend(next.copied());
            }
            // Past half the rows, a fresh copy costs about as much as the writes.
            if merged.len() > half || history.len() == VECTOR_HISTORY {
                break;
            }
            history.push((id, merged));
        }
        self.history = history;
        self.id = next_rows_id();
    }

    /// The earlier values this one was [patched](Self::patch) from, newest first, each
    /// with the rows (sorted) that differ from it; only the last few, while those rows
    /// are few.
    pub fn changed_since(&self) -> impl Iterator<Item = (u64, &[u32])> {
        self.history.iter().map(|(id, rows)| (*id, rows.as_slice()))
    }

    pub fn dims(&self) -> usize {
        self.dims
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        self.data.len() / self.dims
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// The largest row norm, or more (after a patch replaced the largest).
    pub fn max_norm(&self) -> f64 {
        self.max_norm
    }
}

/// What [`Kernels::vector_scores`] computes per row: for cosine the dot product with the
/// (unit) query, for euclidean the squared distance.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorScores {
    pub values: Vec<f64>,
    /// How many terms each value summed in `f32` (0: the sums are `f64`), which bounds its
    /// rounding error: see [`VectorScores::error_bound`].
    pub f32_terms: u32,
}

impl VectorScores {
    /// A bound on how far each value may be from the same computation in exact arithmetic
    /// on the original (unrounded) vectors, for rows of norm at most `max_norm` and a
    /// query of norm `query_norm` (1 for cosine). With unit roundoff u = 2^-24 and
    /// `t` terms summed in f32: rounding rows and the query to f32 moves a dot product by
    /// at most 2u·|r||q|, and summing adds t·u·Σ|rᵢqᵢ| (to first order); a squared
    /// distance moves by at most (t + 5)·u·(|r| + |q|)². The bound returned is four times
    /// that, for the higher-order terms and some margin.
    pub fn error_bound(&self, similarity: VectorSimilarity, max_norm: f64, query_norm: f64) -> f64 {
        let u = 2f64.powi(-24);
        let t = f64::from(self.f32_terms);
        match similarity {
            VectorSimilarity::Cosine => 4.0 * (t + 2.0) * u,
            VectorSimilarity::Euclidean => 4.0 * (t + 5.0) * u * (max_norm + query_norm).powi(2),
        }
    }
}

/// What [`Kernels::vector_scores_of_rows`] computes: [`VectorScores`] of several queries,
/// as `f32`, the type the device sums in.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorPairScores {
    pub values: Vec<f32>,
    /// As [`VectorScores::f32_terms`], above 0.
    pub f32_terms: u32,
}

impl VectorPairScores {
    /// [`VectorScores::error_bound`] for these scores.
    pub fn error_bound(&self, similarity: VectorSimilarity, max_norm: f64, query_norm: f64) -> f64 {
        VectorScores { values: Vec::new(), f32_terms: self.f32_terms }.error_bound(similarity, max_norm, query_norm)
    }
}

/// What [`Kernels::vector_scores`] computes for one row, with `f64` sums.
pub fn vector_row_score(row: &[f32], query: &[f64], similarity: VectorSimilarity) -> f64 {
    match similarity {
        VectorSimilarity::Cosine => row.iter().zip(query).map(|(r, q)| f64::from(*r) * q).sum(),
        VectorSimilarity::Euclidean => row.iter().zip(query).map(|(r, q)| (f64::from(*r) - q).powi(2)).sum(),
    }
}

/// [`vector_row_score`] summed in `f32`, in eight running sums: within
/// [`VectorScores::error_bound`] of the exact score for `dims` terms, and several times
/// faster. For bounds that decide which rows need the exact score.
pub fn vector_row_score_f32(row: &[f32], query: &[f32], similarity: VectorSimilarity) -> f32 {
    let mut s = [0f32; 8];
    let ((cr, rr), (cq, rq)) = (row.as_chunks::<8>(), query.as_chunks::<8>());
    let tail: f32 = match similarity {
        VectorSimilarity::Cosine => {
            for (x, y) in cr.iter().zip(cq) {
                for i in 0..8 {
                    s[i] += x[i] * y[i];
                }
            }
            rr.iter().zip(rq).map(|(x, y)| x * y).sum()
        }
        VectorSimilarity::Euclidean => {
            for (x, y) in cr.iter().zip(cq) {
                for i in 0..8 {
                    let t = x[i] - y[i];
                    s[i] += t * t;
                }
            }
            rr.iter().zip(rq).map(|(x, y)| (x - y) * (x - y)).sum()
        }
    };
    ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7])) + tail
}

/// Queries scored together in [`vector_pairs_cpu`], against one tile of rows at a time.
const PAIR_QUERIES: usize = 16;

/// [`Kernels::vector_scores_of_rows`] on the CPU for the queries in `queries`, with
/// [`vector_row_score_f32`]. Blocks of [`PAIR_QUERIES`] queries go over tiles of about
/// 64 KiB of rows, so that each row is read from memory once per block.
fn vector_pairs_cpu(rows: &VectorRows, queries: Range<usize>, similarity: VectorSimilarity) -> Vec<f32> {
    let (n, d) = (rows.len(), rows.dims);
    let row = |i: usize| &rows.data[i * d..(i + 1) * d];
    let tile = (65536 / (4 * d)).clamp(8, 1024);
    let mut values = vec![0f32; queries.len() * n];
    for (b, block) in values.chunks_mut(PAIR_QUERIES * n.max(1)).enumerate() {
        let first = queries.start + b * PAIR_QUERIES;
        for start in (0..n).step_by(tile) {
            let end = (start + tile).min(n);
            for (q, out) in block.chunks_exact_mut(n).enumerate() {
                let query = row(first + q);
                for (j, v) in out[start..end].iter_mut().enumerate() {
                    *v = vector_row_score_f32(row(start + j), query, similarity);
                }
            }
        }
    }
    values
}

/// [`Kernels::vector_scores`] on the CPU over the rows in `range`, with `f64` sums.
fn vector_scores_cpu(rows: &VectorRows, query: &[f64], similarity: VectorSimilarity, range: Range<usize>) -> Vec<f64> {
    let d = rows.dims;
    rows.data[range.start * d..range.end * d]
        .chunks_exact(d)
        .map(|row| vector_row_score(row, query, similarity))
        .collect()
}

/// How k-means measures a vector's distance to a centroid ([`Kernels::kmeans_assign`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KMeansMetric {
    /// The squared Euclidean distance, summed in `f64` in dimension order.
    Euclidean,
    /// For unit vectors: `2 - 2·dot`, the squared distance on the unit sphere, with the dot
    /// product summed in `f32` ([`dot_f32`]) and the result rounded to `f32`, then at least
    /// 0. The nearest centroid is the one of largest dot product.
    Cosine,
}

impl KMeansMetric {
    /// The distance from `v` to `centroid`.
    pub fn distance(self, centroid: &[f32], v: &[f32]) -> f64 {
        match self {
            KMeansMetric::Euclidean => {
                centroid.iter().zip(v).map(|(c, x)| (f64::from(*x) - f64::from(*c)).powi(2)).sum()
            }
            KMeansMetric::Cosine => chord(dot_f32(centroid, v)),
        }
    }

    /// The nearest of `centroids` (`d` each) to `v` and its distance; on a tie the lowest.
    pub fn nearest(self, centroids: &[f32], d: usize, v: &[f32]) -> (u32, f64) {
        match self {
            KMeansMetric::Euclidean => {
                let mut best = (0, f64::INFINITY);
                for (c, row) in centroids.chunks_exact(d).enumerate() {
                    let s = self.distance(row, v);
                    if s < best.1 {
                        best = (c as u32, s);
                    }
                }
                best
            }
            KMeansMetric::Cosine => {
                let mut best = (0, f32::NEG_INFINITY);
                for (c, row) in centroids.chunks_exact(d).enumerate() {
                    let s = dot_f32(row, v);
                    if s > best.1 {
                        best = (c as u32, s);
                    }
                }
                (best.0, chord(best.1))
            }
        }
    }
}

/// `2 - 2·dot` in `f32`, at least 0.
fn chord(dot: f32) -> f64 {
    f64::from(2.0 - 2.0 * dot).max(0.0)
}

/// The dot product of `a` and `b` in `f32`: four sums side by side (dimensions `i`, `i+4`,
/// … each), added in order, then the dimensions past the last multiple of four.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 4];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<4>(), b.as_chunks::<4>());
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..4 {
            s[i] += x[i] * y[i];
        }
    }
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    s[0] + s[1] + s[2] + s[3] + tail
}

/// One hop of a [`Kernels::walk`]: relationships of `types` in `dir`, then only the nodes
/// set in `mask` keep their counts (`None`: all do).
#[derive(Clone, Copy, Debug)]
pub struct Hop<'a> {
    pub dir: Direction,
    pub types: &'a [u32],
    pub mask: Option<&'a Bits>,
}

/// The kernels an execution backend provides. Node indexes and type ids are those of the
/// [`Csr`] passed in (type ids from [`Csr::type_ids`]; an empty list matches nothing),
/// and columns and masks are by the same node indexes.
pub trait Kernels: Send + Sync {
    /// A short name for plans (`"cpu"`, `"wgpu"`, …).
    fn name(&self) -> &str;

    /// What runs the kernels, for logs: the GPU backend names its adapter. By default,
    /// [`Kernels::name`].
    fn device(&self) -> String {
        self.name().to_string()
    }

    /// Expands every source (one per input row) over the relationships of `types` in
    /// `dir`. Output rows are grouped by input row, in input order; within a row they come
    /// in [`Csr::expand`] order, with self-loops once under `Direction::Both`.
    fn expand(&self, csr: &Csr, sources: &[u32], dir: Direction, types: &[u32]) -> ExpandBatch;

    /// One hop of walk counts: `result[j]` is the sum of `counts[i]` over the
    /// relationships a hop in `dir` takes from `i` to `j` (self-loops once under
    /// `Direction::Both`). `Unsupported` if a count overflows `u64`.
    fn propagate(&self, csr: &Csr, counts: &[u64], dir: Direction, types: &[u32]) -> Result<Vec<u64>>;

    /// Walk counts over several hops: [`propagate`](Self::propagate) for each hop in
    /// turn, then the counts of nodes outside the hop's mask set to zero. A backend may
    /// keep the counts where it computes them between hops; the result is the same.
    fn walk(&self, csr: &Csr, counts: &[u64], hops: &[Hop<'_>]) -> Result<Vec<u64>> {
        let mut counts = counts.to_vec();
        for hop in hops {
            counts = self.propagate(csr, &counts, hop.dir, hop.types)?;
            if let Some(m) = hop.mask {
                for (x, c) in counts.iter_mut().enumerate() {
                    if !m.get(x as u32) {
                        *c = 0;
                    }
                }
            }
        }
        Ok(counts)
    }

    /// Hop distances from `sources` (distance 0) up to `max_depth`; `u32::MAX` for nodes
    /// not reached.
    fn bfs(&self, csr: &Csr, sources: &[u32], dir: Direction, types: &[u32], max_depth: u32) -> Vec<u32>;

    /// `column op value` for every node, three-valued as in Cypher: a node without a value,
    /// or a `null` constant, gives `null`.
    fn filter(&self, column: &Column, op: CmpOp, value: &Value) -> Mask;

    /// The positions in `rows` (node indexes) whose node passes `mask`, ascending.
    fn select(&self, rows: &[u32], mask: &Mask) -> Vec<u32>;

    /// Aggregates of `column` over `rows` (node indexes, repeats allowed), equal to the
    /// engine's aggregate functions fed the rows in order.
    fn aggregate(&self, column: &Column, rows: &[u32]) -> Aggregates;

    /// Aggregates of `column` over `counts[i]` rows of every node `i` (walk counts from
    /// [`propagate`](Self::propagate)). `count`, integer `sum`, `min` and `max` equal the
    /// row form; float `sum` and `avg` multiply instead of adding repeatedly, so their last
    /// bits may differ, and a tie between an integer and an equal float in `min` or `max`
    /// keeps the lower node index rather than the first row. `Unsupported` when an integer
    /// would overflow (the row form would switch to floats there).
    fn aggregate_counts(&self, column: &Column, counts: &[u64]) -> Result<Aggregates>;

    /// `ORDER BY column [DESC] LIMIT n` over `rows` (node indexes): the positions in `rows`
    /// of the first `n` rows, in order. Nulls sort last ascending and first descending;
    /// equal keys keep input order, as a stable sort does.
    fn top_n(&self, column: &Column, rows: &[u32], n: usize, descending: bool) -> Vec<usize>;

    /// PageRank over the relationships of `types`, followed in `dir` (`Both`: as
    /// undirected, self-loops once), as Neo4j GDS computes it: every score starts at
    /// `1 - damping` and becomes `(1 - damping) + damping * sum(score(u) / degree(u))` over
    /// the relationships reaching it; nodes without relationships pass nothing on.
    /// Stops after `max_iterations`, or once no score moved by more than `tolerance`.
    /// Returns the scores, the iterations run, and whether it stopped because no score
    /// moved by more than `tolerance` (converged).
    fn page_rank(
        &self,
        csr: &Csr,
        types: &[u32],
        dir: Direction,
        damping: f64,
        max_iterations: u32,
        tolerance: f64,
    ) -> (Vec<f64>, u32, bool);

    /// Weakly connected components over the relationships of `types` (direction
    /// ignored): per node, the smallest node index in its component.
    fn wcc(&self, csr: &Csr, types: &[u32]) -> Vec<u32>;

    /// Triangles through each node over the relationships of `types`, as an undirected
    /// simple graph: direction ignored, parallel relationships counted once, self-loops
    /// ignored.
    fn triangles(&self, csr: &Csr, types: &[u32]) -> Vec<u64>;

    /// A distance-1 colouring of `graph` with self-loops ignored: per node, a colour 0, 1,
    /// 2, … that no neighbour has. It is the greedy colouring in priority order, where each
    /// node takes the smallest colour that none of its neighbours before it has.
    ///
    /// Priority goes to the higher degree (self-loop not counted), then to the higher draw
    /// from [`SplitMix64`] seeded with `seed` (one draw per node, in index order), then to
    /// the lower index.
    fn k1_coloring(&self, graph: &UndirectedGraph, seed: u64) -> Vec<u32>;

    /// The core value of each node of `graph` with self-loops ignored: the largest `k` such
    /// that the node is in the k-core, the largest subgraph in which every node has at
    /// least `k` neighbours. A node without neighbours has 0.
    fn k_core(&self, graph: &UndirectedGraph) -> Vec<u32>;

    /// Strongly connected components over the relationships of `types`, followed in `dir`:
    /// per node, the smallest node index in its component. `Outgoing` and `Incoming` give
    /// the same components; `Both` gives the weakly connected ones, as [`Kernels::wcc`].
    fn scc(&self, csr: &Csr, types: &[u32], dir: Direction) -> Vec<u32>;

    /// One iteration of label propagation over `graph`, updating `labels` in place.
    ///
    /// * The classes of `classes` update in order, each all at once from the labels its
    ///   nodes' neighbours have then. No two nodes of a class may be neighbours
    ///   ([`color_classes`] of a [`k1_coloring`](Self::k1_coloring)).
    /// * A node takes the label with the largest summed weight among its neighbours, each
    ///   label's weights added in neighbour order. Self-loops and entries of weight 0 do
    ///   not vote.
    /// * On a tie it keeps its own label if that is tied, else takes the tied label of
    ///   highest [`tie_rank`] for `seed`. A node without votes keeps its label.
    ///
    /// Returns how many nodes changed label.
    fn label_propagation_step(&self, graph: &UndirectedGraph, classes: &[Vec<u32>], labels: &mut [u32], seed: u64)
    -> usize;

    /// One iteration of speaker–listener label propagation over `graph` at the iteration
    /// `memory` is at (`memory.size() - 1`): every node speaks a label drawn from its
    /// memory ([`spoken_label`](crate::sllpa::spoken_label)), then each hears the label its
    /// neighbours' weight votes for most ([`heard_label`](crate::sllpa::heard_label)).
    /// Returns the heard labels. Every node draws from a stream of its own and reads
    /// `memory` as given, so the order of nodes does not matter.
    fn sllpa_listen(&self, graph: &UndirectedGraph, memory: &LabelMemory, seed: u64) -> Vec<u32>;

    /// One level of Louvain's local moving over `graph`, updating `community` (per node,
    /// a node index standing for its community) in place.
    ///
    /// * A pass visits the classes of `classes` in order. No two nodes of a class may be
    ///   neighbours ([`color_classes`] of a [`k1_coloring`](Self::k1_coloring)).
    /// * In a class, every node proposes from the state before the class
    ///   ([`propose`](crate::louvain::propose)). It may join a community it has
    ///   relationship weight to (its self-loop and entries of weight 0 aside); it proposes
    ///   the one of largest modularity gain at resolution `settings.gamma`, on a tie the
    ///   smallest, if that gain over staying is above 0.
    /// * The gain of joining community C is `k_C - d_C * gamma * k / 2m`: `k_C` the node's
    ///   weight to C, added in neighbour order; `d_C` the strength of C without the node;
    ///   `k` the node's strength; `m` the graph's total weight. Community totals are added
    ///   by node index at the start, then updated on each move.
    /// * Then the proposals apply in node order, each only if its gain over staying is
    ///   still above 0 with the totals the class's earlier moves left. The weights do not
    ///   change within a class, as its nodes are not neighbours.
    /// * Passes stop after one that moves nothing, one gaining less modularity than
    ///   `settings.tolerance`, or `settings.max_iterations` of them. `interrupt` is called
    ///   between passes; its error ends the call.
    fn louvain_local_moving(
        &self,
        graph: &UndirectedGraph,
        classes: &[Vec<u32>],
        community: &mut [u32],
        settings: &LouvainSettings,
        interrupt: &dyn Fn() -> Result<()>,
    ) -> Result<LocalMoving>;

    /// The graph of the communities of `community` (per node, its community 0, 1, 2, …,
    /// every one used, as from [`dense_communities`](crate::dense_communities)).
    ///
    /// * Node `c` stands for community `c`.
    /// * Entries between communities hold the weight between their nodes, and a self-loop
    ///   the weight inside one, so strengths and the total weight carry over.
    /// * Each entry adds its node pairs' weights in (lower, higher) order.
    fn aggregate_communities(&self, graph: &UndirectedGraph, community: &[u32]) -> UndirectedGraph;

    /// One level of Leiden's refinement of `community` (per node, a node index standing for
    /// its community, as left by [`louvain_local_moving`](Self::louvain_local_moving)) over
    /// `graph`, drawing from `SplitMix64::new(seed)`.
    ///
    /// * Every node starts as a refined community of its own. Nodes are visited in index
    ///   order; a node is considered only while still alone and well connected to its
    ///   community S: its weight to the rest of S is at least
    ///   `gamma * k * (d_S - k) / 2m` (`k` its strength, `d_S` the strength of S).
    /// * Its candidates are the refined communities R in S it has weight to that are well
    ///   connected to S by the same test (R's weight to S - R, R's strength) and whose gain
    ///   `k_R - d_R * gamma * k / 2m` (as in local moving) is at least 0. Staying alone
    ///   gains 0.
    /// * With candidates, it draws one of staying and the candidates, with probability
    ///   ∝ `exp(gain / theta)`: weights `exp((gain - top) / theta)` for the largest gain
    ///   `top`, added staying first, then by refined community; one number per draw.
    /// * Every merge joins a node to a refined community it has weight to, so each refined
    ///   community is connected.
    fn leiden_refinement(
        &self,
        graph: &UndirectedGraph,
        community: &[u32],
        settings: &LeidenSettings,
        seed: u64,
    ) -> Refinement;

    /// Per row of `rows`: the dot product with `query` (cosine; `query` of unit length) or
    /// the squared distance to it (euclidean). Approximate within
    /// [`VectorScores::error_bound`]; callers needing exact scores re-score the rows near
    /// their cut. The default runs on the calling thread with `f64` sums.
    fn vector_scores(&self, rows: &VectorRows, query: &[f64], similarity: VectorSimilarity) -> VectorScores {
        VectorScores { values: vector_scores_cpu(rows, query, similarity, 0..rows.len()), f32_terms: 0 }
    }

    /// [`Kernels::vector_scores`] of every row against each of rows `queries` as the query
    /// (for cosine, rows of unit length), query by query: `queries.len()` times
    /// `rows.len()` values, within the same bound. `None` where the kernels have no faster
    /// way than one [`Kernels::vector_scores`] per query; the default.
    fn vector_scores_of_rows(
        &self,
        rows: &VectorRows,
        queries: Range<usize>,
        similarity: VectorSimilarity,
    ) -> Option<VectorPairScores> {
        let _ = (rows, queries, similarity);
        None
    }

    /// One k-means assignment: for each of `vectors` (`d` each), the nearest of
    /// `centroids` (`d` each, at least one) by `metric` ([`KMeansMetric::nearest`]), on a
    /// tie the lowest, and its distance to it. Each vector's result is computed alone, so
    /// it does not depend on how the vectors are split.
    fn kmeans_assign(&self, vectors: &[f32], d: usize, centroids: &[f32], metric: KMeansMetric) -> (Vec<u32>, Vec<f64>);
}

/// The CPU implementation of [`Kernels`]: independent work (rows of an expand or select,
/// nodes of a propagate or filter) is split over threads; order-dependent work
/// (aggregates, which add in row order, and BFS levels) runs on the calling thread.
#[derive(Clone, Debug)]
pub struct CpuKernels {
    threads: usize,
}

impl Default for CpuKernels {
    fn default() -> Self {
        CpuKernels::new()
    }
}

/// Work items below which a kernel stays on the calling thread.
const PARALLEL_MIN: usize = 1 << 14;

impl CpuKernels {
    /// One thread per available core.
    pub fn new() -> CpuKernels {
        CpuKernels { threads: std::thread::available_parallelism().map_or(1, |n| n.get()) }
    }

    /// At most `threads` threads (at least one).
    pub fn with_threads(threads: usize) -> CpuKernels {
        CpuKernels { threads: threads.max(1) }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// How many ranges `work` items of work go in: one below [`PARALLEL_MIN`], else up to
    /// one per thread, each at least a quarter of `PARALLEL_MIN`.
    fn parts(&self, work: usize) -> usize {
        if work < PARALLEL_MIN { 1 } else { self.threads.min(work / (PARALLEL_MIN / 4)).max(1) }
    }

    /// Splits `0..n` into contiguous ranges, [`parts`](Self::parts) of them for `n` items.
    fn ranges(&self, n: usize) -> Vec<Range<usize>> {
        let parts = self.parts(n);
        let step = n.div_ceil(parts).max(1);
        (0..parts).map(|p| (p * step).min(n)..((p + 1) * step).min(n)).filter(|r| !r.is_empty()).collect()
    }

    /// Splits `0..n` into contiguous ranges by work, item `i` weighing `work(i)` plus one:
    /// each range but the last takes items until it has an even share of the total, as
    /// split into [`parts`](Self::parts).
    fn ranges_by_work(&self, n: usize, work: impl Fn(usize) -> usize) -> Vec<Range<usize>> {
        let total: usize = (0..n).map(|i| work(i) + 1).sum();
        let each = total.div_ceil(self.parts(total)).max(1);
        let (mut ranges, mut start, mut done) = (Vec::new(), 0, 0);
        for i in 0..n {
            done += work(i) + 1;
            if done >= each {
                ranges.push(start..i + 1);
                (start, done) = (i + 1, 0);
            }
        }
        if start < n {
            ranges.push(start..n);
        }
        ranges
    }

    /// Runs `f` on each range of `0..n`, in parallel when there are several; results in
    /// order.
    pub(crate) fn split<T: Send>(&self, n: usize, f: impl Fn(Range<usize>) -> T + Sync) -> Vec<T> {
        self.run(self.ranges(n), f)
    }

    /// [`split`](Self::split) into ranges of about equal work, item `i` weighing `work(i)`
    /// plus one.
    pub(crate) fn split_by_work<T: Send>(
        &self,
        n: usize,
        work: impl Fn(usize) -> usize,
        f: impl Fn(Range<usize>) -> T + Sync,
    ) -> Vec<T> {
        self.run(self.ranges_by_work(n, work), f)
    }

    /// Runs `f` on each of `ranges`, in parallel when there are several; results in order.
    fn run<T: Send>(&self, ranges: Vec<Range<usize>>, f: impl Fn(Range<usize>) -> T + Sync) -> Vec<T> {
        if ranges.len() <= 1 {
            return ranges.into_iter().map(f).collect();
        }
        let f = &f;
        std::thread::scope(|s| {
            let handles: Vec<_> = ranges.into_iter().map(|r| s.spawn(move || f(r))).collect();
            handles.into_iter().map(|h| h.join().expect("kernel thread panicked")).collect()
        })
    }
}

/// Which layouts one hop in `dir` reads: (outgoing, incoming). Shared with the GPU
/// backend so both read the same layouts.
pub fn layouts(dir: Direction) -> (bool, bool) {
    (matches!(dir, Direction::Outgoing | Direction::Both), matches!(dir, Direction::Incoming | Direction::Both))
}

impl Kernels for CpuKernels {
    fn name(&self) -> &str {
        "cpu"
    }

    fn vector_scores(&self, rows: &VectorRows, query: &[f64], similarity: VectorSimilarity) -> VectorScores {
        // Split by rows, weighted by their length.
        let n = rows.len();
        let per = (PARALLEL_MIN / rows.dims.max(1)).max(1);
        let parts: Vec<Range<usize>> = (0..n.div_ceil(per)).map(|p| p * per..((p + 1) * per).min(n)).collect();
        let chunks = parts.len().div_ceil(self.threads).max(1);
        let values = if parts.len() <= 1 {
            vector_scores_cpu(rows, query, similarity, 0..n)
        } else {
            std::thread::scope(|s| {
                let handles: Vec<_> = parts
                    .chunks(chunks)
                    .map(|group| {
                        let range = group[0].start..group[group.len() - 1].end;
                        s.spawn(move || vector_scores_cpu(rows, query, similarity, range))
                    })
                    .collect();
                handles.into_iter().flat_map(|h| h.join().expect("kernel thread panicked")).collect()
            })
        };
        VectorScores { values, f32_terms: 0 }
    }

    /// In `f32`, split by queries over the kernel threads: the dot products and squared
    /// distances of rows far from the origin could overflow `f32`, and give `None`.
    fn vector_scores_of_rows(
        &self,
        rows: &VectorRows,
        queries: Range<usize>,
        similarity: VectorSimilarity,
    ) -> Option<VectorPairScores> {
        let in_range = (2.0 * rows.max_norm()).powi(2) < 1e30;
        if !in_range {
            return None;
        }
        let work = rows.len() * rows.dims;
        let start = queries.start;
        let parts = self.split_by_work(queries.len(), |_| work, |r| {
            vector_pairs_cpu(rows, start + r.start..start + r.end, similarity)
        });
        Some(VectorPairScores { values: parts.concat(), f32_terms: rows.dims.max(1) as u32 })
    }

    fn expand(&self, csr: &Csr, sources: &[u32], dir: Direction, types: &[u32]) -> ExpandBatch {
        let (out, inc) = layouts(dir);
        let parts = self.split(sources.len(), |r| {
            let mut b = ExpandBatch::default();
            for row in r {
                let i = sources[row];
                for &t in types {
                    if out {
                        let a = csr.adjacency(t, Direction::Outgoing);
                        let k = a.range(i);
                        b.rows.extend(std::iter::repeat_n(row as u32, k.len()));
                        b.targets.extend_from_slice(&a.targets()[k.clone()]);
                        b.rels.extend_from_slice(&a.rels()[k]);
                    }
                    if inc {
                        let a = csr.adjacency(t, Direction::Incoming);
                        for k in a.range(i) {
                            let j = a.targets()[k];
                            if dir == Direction::Both && j == i {
                                continue; // a self-loop, already reported as outgoing
                            }
                            b.rows.push(row as u32);
                            b.targets.push(j);
                            b.rels.push(a.rels()[k]);
                        }
                    }
                }
            }
            b
        });
        let mut parts = parts.into_iter();
        let mut batch = parts.next().unwrap_or_default();
        for p in parts {
            batch.append(p);
        }
        batch
    }

    fn propagate(&self, csr: &Csr, counts: &[u64], dir: Direction, types: &[u32]) -> Result<Vec<u64>> {
        let n = csr.node_count();
        assert_eq!(counts.len(), n, "one count per node");
        // Pull: node j sums the counts of the nodes a hop in `dir` reaches it from, its
        // neighbours in the reverse direction. Every j is written by one thread.
        let (out, inc) = layouts(dir.reverse());
        let parts = self.split(n, |r| -> Option<Vec<u64>> {
            let mut res = Vec::with_capacity(r.len());
            for j in r {
                let j = j as u32;
                let mut sum = 0u64;
                for &t in types {
                    if out {
                        for &i in csr.adjacency(t, Direction::Outgoing).neighbors(j) {
                            sum = sum.checked_add(counts[i as usize])?;
                        }
                    }
                    if inc {
                        for &i in csr.adjacency(t, Direction::Incoming).neighbors(j) {
                            if dir == Direction::Both && i == j {
                                continue; // a self-loop, already counted as outgoing
                            }
                            sum = sum.checked_add(counts[i as usize])?;
                        }
                    }
                }
                res.push(sum);
            }
            Some(res)
        });
        let mut res = Vec::with_capacity(n);
        for p in parts {
            res.extend(p.ok_or_else(|| overflow("a walk count"))?);
        }
        Ok(res)
    }

    fn bfs(&self, csr: &Csr, sources: &[u32], dir: Direction, types: &[u32], max_depth: u32) -> Vec<u32> {
        let mut depth = vec![u32::MAX; csr.node_count()];
        let mut frontier = Vec::new();
        for &s in sources {
            if depth[s as usize] != 0 {
                depth[s as usize] = 0;
                frontier.push(s);
            }
        }
        let (out, inc) = layouts(dir);
        let mut d = 0;
        while !frontier.is_empty() && d < max_depth {
            d += 1;
            let mut next = Vec::new();
            for &i in &frontier {
                for &t in types {
                    let outs = if out { csr.adjacency(t, Direction::Outgoing).neighbors(i) } else { &[] };
                    let ins = if inc { csr.adjacency(t, Direction::Incoming).neighbors(i) } else { &[] };
                    for &j in outs.iter().chain(ins) {
                        if depth[j as usize] == u32::MAX {
                            depth[j as usize] = d;
                            next.push(j);
                        }
                    }
                }
            }
            frontier = next;
        }
        depth
    }

    fn filter(&self, column: &Column, op: CmpOp, value: &Value) -> Mask {
        let n = column.len();
        if value.is_null() {
            return Mask::all(n, None);
        }
        let parts = self.split(n.div_ceil(64), |r| {
            let mut vals = Vec::with_capacity(r.len());
            let mut known = Vec::with_capacity(r.len());
            for w in r {
                let (mut v, mut k) = (0u64, 0u64);
                let mut present = column.present.words[w];
                while present != 0 {
                    let b = present.trailing_zeros();
                    present &= present - 1;
                    let a = column.get((w * 64) as u32 + b).expect("present");
                    if let Some(x) = op.eval(a, value) {
                        k |= 1 << b;
                        v |= u64::from(x) << b;
                    }
                }
                vals.push(v);
                known.push(k);
            }
            (vals, known)
        });
        let (mut vals, mut known) = (Vec::new(), Vec::new());
        for (v, k) in parts {
            vals.extend(v);
            known.extend(k);
        }
        Mask { value: Bits::from_words(vals, n), known: Bits::from_words(known, n) }
    }

    fn select(&self, rows: &[u32], mask: &Mask) -> Vec<u32> {
        self.split(rows.len(), |r| r.filter(|&p| mask.passes(rows[p])).map(|p| p as u32).collect::<Vec<_>>())
            .concat()
    }

    fn aggregate(&self, column: &Column, rows: &[u32]) -> Aggregates {
        let mut acc = Acc::new();
        for &i in rows {
            acc.add(column.get(i));
        }
        acc.finish()
    }

    fn aggregate_counts(&self, column: &Column, counts: &[u64]) -> Result<Aggregates> {
        assert_eq!(counts.len(), column.len(), "one count per node");
        let mut acc = Acc::new();
        for (i, &c) in counts.iter().enumerate() {
            if c == 0 {
                continue;
            }
            let c = i64::try_from(c).map_err(|_| overflow("a row count"))?;
            acc.rows = acc.rows.checked_add(c).ok_or_else(|| overflow("count(*)"))?;
            let Some(v) = column.get(i as u32) else { continue };
            acc.count += c; // at most `rows`
            match v {
                Num::Int(x) => {
                    acc.int = x.checked_mul(c).and_then(|p| acc.int.checked_add(p)).ok_or_else(|| overflow("sum"))?;
                }
                Num::Float(f) => {
                    acc.float += f * c as f64;
                    acc.is_float = true;
                }
            }
            acc.avg += v.as_f64() * c as f64;
            acc.minmax(v);
        }
        Ok(acc.finish())
    }

    fn top_n(&self, column: &Column, rows: &[u32], n: usize, descending: bool) -> Vec<usize> {
        if n == 0 {
            return Vec::new();
        }
        let cmp = |a: &usize, b: &usize| {
            let o = order_opt(column.get(rows[*a]), column.get(rows[*b]));
            if descending { o.reverse() } else { o }.then(a.cmp(b))
        };
        let mut idx: Vec<usize> = (0..rows.len()).collect();
        if n < idx.len() {
            idx.select_nth_unstable_by(n - 1, cmp);
            idx.truncate(n);
        }
        idx.sort_unstable_by(cmp);
        idx
    }

    fn page_rank(
        &self,
        csr: &Csr,
        types: &[u32],
        dir: Direction,
        damping: f64,
        max_iterations: u32,
        tolerance: f64,
    ) -> (Vec<f64>, u32, bool) {
        let n = csr.node_count();
        let base = 1.0 - damping;
        // Hops each node passes its score along.
        let degree: Vec<u32> = self
            .split(n, |r| {
                r.map(|i| types.iter().map(|&t| hop_degree(csr, t, dir, i as u32)).sum::<u32>())
                    .collect::<Vec<_>>()
            })
            .concat();
        let mut score = vec![base; n];
        let mut iterations = 0;
        // Pull: node j sums the shares of the nodes a hop in `dir` reaches it from, in a
        // fixed order, so results do not depend on the number of threads.
        let (out, inc) = layouts(dir.reverse());
        while iterations < max_iterations {
            iterations += 1;
            let share: Vec<f64> =
                score.iter().zip(&degree).map(|(&s, &d)| if d == 0 { 0.0 } else { s / f64::from(d) }).collect();
            let next: Vec<f64> = self
                .split(n, |r| {
                    r.map(|j| {
                        let j = j as u32;
                        let mut sum = 0.0;
                        for &t in types {
                            if out {
                                for &i in csr.adjacency(t, Direction::Outgoing).neighbors(j) {
                                    sum += share[i as usize];
                                }
                            }
                            if inc {
                                for &i in csr.adjacency(t, Direction::Incoming).neighbors(j) {
                                    if dir != Direction::Both || i != j {
                                        sum += share[i as usize];
                                    }
                                }
                            }
                        }
                        base + damping * sum
                    })
                    .collect::<Vec<_>>()
                })
                .concat();
            let moved = next.iter().zip(&score).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            score = next;
            if moved <= tolerance {
                return (score, iterations, true);
            }
        }
        (score, iterations, false)
    }

    fn wcc(&self, csr: &Csr, types: &[u32]) -> Vec<u32> {
        // Union-find: every root is the smallest index of its set.
        let n = csr.node_count();
        let mut parent: Vec<u32> = (0..n as u32).collect();
        fn find(parent: &mut [u32], mut x: u32) -> u32 {
            while parent[x as usize] != x {
                let up = parent[parent[x as usize] as usize];
                parent[x as usize] = up; // path halving
                x = up;
            }
            x
        }
        for &t in types {
            let a = csr.adjacency(t, Direction::Outgoing);
            for x in 0..n as u32 {
                for &y in a.neighbors(x) {
                    let (rx, ry) = (find(&mut parent, x), find(&mut parent, y));
                    if rx != ry {
                        let (lo, hi) = if rx < ry { (rx, ry) } else { (ry, rx) };
                        parent[hi as usize] = lo;
                    }
                }
            }
        }
        (0..n as u32).map(|x| find(&mut parent, x)).collect()
    }

    fn triangles(&self, csr: &Csr, types: &[u32]) -> Vec<u64> {
        let n = csr.node_count();
        let (offsets, targets) = self.oriented_neighbours(csr, types);
        let forward = |u: usize| &targets[offsets[u]..offsets[u + 1]];
        let parts = self.split(n, |r| {
            let mut counts = vec![0u64; n];
            for u in r {
                let fu = forward(u);
                for &v in fu {
                    // Sorted intersection of the two forward lists.
                    let fv = forward(v as usize);
                    let (mut i, mut j) = (0, 0);
                    while i < fu.len() && j < fv.len() {
                        match fu[i].cmp(&fv[j]) {
                            Ordering::Less => i += 1,
                            Ordering::Greater => j += 1,
                            Ordering::Equal => {
                                counts[u] += 1;
                                counts[v as usize] += 1;
                                counts[fu[i] as usize] += 1;
                                i += 1;
                                j += 1;
                            }
                        }
                    }
                }
            }
            counts
        });
        let mut parts = parts.into_iter();
        let mut total = parts.next().unwrap_or_else(|| vec![0; n]);
        for p in parts {
            for (t, c) in total.iter_mut().zip(p) {
                *t += c;
            }
        }
        total
    }

    fn k1_coloring(&self, graph: &UndirectedGraph, seed: u64) -> Vec<u32> {
        // Jones–Plassmann in rounds: a node takes its colour once all its neighbours
        // before it have theirs. The nodes of a round are never neighbours, and each
        // colour depends only on earlier ones, so the result is the greedy colouring.
        let n = graph.node_count();
        let mut rng = SplitMix64::new(seed);
        let draws: Vec<u64> = (0..n).map(|_| rng.next_u64()).collect();
        let key: Vec<u128> =
            self.split(n, |r| r.map(|i| coloring_priority(graph, i as u32, draws[i])).collect::<Vec<_>>()).concat();
        drop(draws);
        // Per node, how many neighbours before it have no colour yet. The work is per
        // neighbour, and so is the split: a round of a few hundred nodes can have tens of
        // thousands of them.
        let degree = |i: u32| graph.neighbors(i).len();
        let mut waiting: Vec<AtomicU32> = Vec::with_capacity(n);
        let mut round: Vec<u32> = Vec::new();
        let parts = self.split_by_work(n, |i| degree(i as u32), |r| {
            let (mut counts, mut ready) = (Vec::with_capacity(r.len()), Vec::new());
            for v in r {
                let kv = key[v];
                let before = graph.neighbors(v as u32).iter().filter(|&&u| key[u as usize] > kv).count();
                if before == 0 {
                    ready.push(v as u32);
                }
                counts.push(AtomicU32::new(before as u32));
            }
            (counts, ready)
        });
        for (counts, ready) in parts {
            waiting.extend(counts);
            round.extend(ready);
        }
        let mut color = vec![0u32; n];
        while !round.is_empty() {
            let parts = self.split_by_work(round.len(), |p| degree(round[p]), |r| {
                // `taken[c] == stamp`: a neighbour before the node with that stamp has
                // colour `c`.
                let mut taken: Vec<u32> = Vec::new();
                let (mut colors, mut ready) = (Vec::with_capacity(r.len()), Vec::new());
                for (stamp, p) in (1..).zip(r) {
                    let v = round[p];
                    let (kv, nb) = (key[v as usize], graph.neighbors(v));
                    // The smallest free colour is at most the number of neighbours.
                    if taken.len() <= nb.len() {
                        taken.resize(nb.len() + 1, 0);
                    }
                    for &u in nb {
                        let ku = key[u as usize];
                        if ku > kv {
                            if let Some(t) = taken.get_mut(color[u as usize] as usize) {
                                *t = stamp;
                            }
                        } else if ku < kv && waiting[u as usize].fetch_sub(1, Relaxed) == 1 {
                            ready.push(u);
                        }
                    }
                    colors.push(taken.iter().position(|&t| t != stamp).expect("a free colour") as u32);
                }
                (colors, ready)
            });
            let mut next = Vec::new();
            let mut at = 0;
            for (colors, ready) in parts {
                for c in colors {
                    color[round[at] as usize] = c;
                    at += 1;
                }
                next.extend(ready);
            }
            // Colours do not depend on the order within a round. Sorted, it does not depend
            // on which thread released a node either, and goes through memory in order.
            next.sort_unstable();
            round = next;
        }
        color
    }
    fn k_core(&self, graph: &UndirectedGraph) -> Vec<u32> {
        // Batagelj–Zaversnik bucket peeling: take nodes in order of current degree, and
        // lower each neighbour of a higher degree by one, moving it down one bucket (never
        // the node itself through a self-loop). A node's degree when it is taken is its core
        // value.
        let n = graph.node_count();
        let mut degree: Vec<u32> =
            self.split(n, |r| r.map(|i| simple_degree(graph, i as u32)).collect::<Vec<_>>()).concat();
        let max = degree.iter().copied().max().unwrap_or(0) as usize;
        // `bin[d]`: where the nodes of degree `d` start in `vert`, which holds the nodes by
        // degree; `pos[v]`: where node `v` is in `vert`.
        let mut bin = vec![0u32; max + 1];
        for &d in &degree {
            bin[d as usize] += 1;
        }
        let mut start = 0;
        for b in &mut bin {
            (*b, start) = (start, start + *b);
        }
        let (mut vert, mut pos) = (vec![0u32; n], vec![0u32; n]);
        for v in 0..n {
            let b = &mut bin[degree[v] as usize];
            (pos[v], vert[*b as usize]) = (*b, v as u32);
            *b += 1;
        }
        bin.copy_within(..max, 1);
        bin[0] = 0;
        for i in 0..n {
            let v = vert[i];
            for &u in graph.neighbors(v) {
                let du = degree[u as usize];
                if du > degree[v as usize] {
                    // Swap `u` with the first node of its bucket, then start the bucket one
                    // later: `u` is now at the end of the bucket below.
                    let (pu, pw) = (pos[u as usize], bin[du as usize]);
                    let w = vert[pw as usize];
                    (vert[pu as usize], vert[pw as usize]) = (w, u);
                    (pos[w as usize], pos[u as usize]) = (pu, pw);
                    bin[du as usize] += 1;
                    degree[u as usize] = du - 1;
                }
            }
        }
        degree
    }

    fn scc(&self, csr: &Csr, types: &[u32], dir: Direction) -> Vec<u32> {
        // Tarjan's algorithm with an explicit call stack, so a long path cannot overflow the
        // thread's stack. A node's neighbours are its lists in `lists`, read in turn.
        const UNSEEN: u32 = u32::MAX;
        let n = csr.node_count();
        let (out, inc) = layouts(dir);
        let lists: Vec<&CsrAdjacency> = types
            .iter()
            .flat_map(|&t| {
                [out.then(|| csr.adjacency(t, Direction::Outgoing)), inc.then(|| csr.adjacency(t, Direction::Incoming))]
            })
            .flatten()
            .collect();
        // `order[v]`: when `v` was reached; `low[v]`: the earliest node on `stack` reached
        // from `v`'s subtree; `comp[v]`: set once `v`'s component is complete.
        let (mut order, mut low, mut comp) = (vec![UNSEEN; n], vec![0u32; n], vec![UNSEEN; n]);
        let mut stack: Vec<u32> = Vec::new();
        // Per node being visited: the node, the list it is reading and the position there.
        let mut calls: Vec<(u32, u32, u32)> = Vec::new();
        let mut next = 0u32;
        for root in 0..n as u32 {
            if order[root as usize] != UNSEEN {
                continue;
            }
            (order[root as usize], low[root as usize]) = (next, next);
            next += 1;
            stack.push(root);
            calls.push((root, 0, 0));
            while let Some(&(v, mut list, mut at)) = calls.last() {
                let mut child = None;
                while child.is_none() && (list as usize) < lists.len() {
                    let nb = lists[list as usize].neighbors(v);
                    let Some(&w) = nb.get(at as usize) else {
                        (list, at) = (list + 1, 0);
                        continue;
                    };
                    at += 1;
                    if order[w as usize] == UNSEEN {
                        child = Some(w);
                    } else if comp[w as usize] == UNSEEN {
                        // On the stack: in the component being built.
                        low[v as usize] = low[v as usize].min(order[w as usize]);
                    }
                }
                *calls.last_mut().unwrap() = (v, list, at);
                if let Some(w) = child {
                    (order[w as usize], low[w as usize]) = (next, next);
                    next += 1;
                    stack.push(w);
                    calls.push((w, 0, 0));
                    continue;
                }
                calls.pop();
                if low[v as usize] == order[v as usize] {
                    // `v` and the nodes above it on the stack make a component.
                    let start = stack.iter().rposition(|&x| x == v).unwrap();
                    let smallest = *stack[start..].iter().min().unwrap();
                    for &x in &stack[start..] {
                        comp[x as usize] = smallest;
                    }
                    stack.truncate(start);
                }
                if let Some(&(u, _, _)) = calls.last() {
                    low[u as usize] = low[u as usize].min(low[v as usize]);
                }
            }
        }
        comp
    }

    fn label_propagation_step(&self, graph: &UndirectedGraph, classes: &[Vec<u32>], labels: &mut [u32], seed: u64)
    -> usize {
        let key = tie_key(seed);
        let mut changed = 0;
        for class in classes {
            // Every node of the class reads the labels as they were before the class: none
            // of them is another's neighbour, so the order within it does not matter.
            let current = &*labels;
            let parts = self.split_by_work(class.len(), |p| graph.neighbors(class[p]).len(), |r| {
                let mut votes = Vec::new();
                let mut moves = Vec::new();
                for &v in &class[r] {
                    let label = propagated_label(graph, v, current, key, &mut votes);
                    if label != current[v as usize] {
                        moves.push((v, label));
                    }
                }
                moves
            });
            for (v, label) in parts.into_iter().flatten() {
                labels[v as usize] = label;
                changed += 1;
            }
        }
        changed
    }

    fn sllpa_listen(&self, graph: &UndirectedGraph, memory: &LabelMemory, seed: u64) -> Vec<u32> {
        let n = graph.node_count();
        let spoken = self.split(n, |r| r.map(|v| crate::sllpa::spoken_label(memory, v as u32, seed)).collect::<Vec<u32>>()).concat();
        let parts = self.split_by_work(n, |v| graph.neighbors(v as u32).len(), |r| {
            let mut votes = Vec::new();
            r.map(|v| crate::sllpa::heard_label(graph, memory, &spoken, v as u32, seed, &mut votes)).collect::<Vec<u32>>()
        });
        parts.concat()
    }

    fn louvain_local_moving(
        &self,
        graph: &UndirectedGraph,
        classes: &[Vec<u32>],
        community: &mut [u32],
        settings: &LouvainSettings,
        interrupt: &dyn Fn() -> Result<()>,
    ) -> Result<LocalMoving> {
        let on_the_cpu = &mut |_: usize, _: &[u32], _: &[u32], _: &[f64], _: &[u32]| None;
        crate::louvain::local_moving_with(self, graph, classes, community, settings, interrupt, on_the_cpu)
    }

    fn aggregate_communities(&self, graph: &UndirectedGraph, community: &[u32]) -> UndirectedGraph {
        graph.aggregate(community, self)
    }

    fn leiden_refinement(
        &self,
        graph: &UndirectedGraph,
        community: &[u32],
        settings: &LeidenSettings,
        seed: u64,
    ) -> Refinement {
        crate::leiden::refinement(self, graph, community, settings, seed)
    }

    fn kmeans_assign(&self, vectors: &[f32], d: usize, centroids: &[f32], metric: KMeansMetric) -> (Vec<u32>, Vec<f64>) {
        let n = vectors.len() / d;
        // Each vector weighs its operations: one per dimension and centroid.
        let work = n.saturating_mul(centroids.len());
        let parts = if work < KMEANS_PARALLEL_MIN { 1 } else { self.threads.min(n).max(1) };
        let step = n.div_ceil(parts).max(1);
        let ranges = (0..parts).map(|p| (p * step).min(n)..((p + 1) * step).min(n)).filter(|r| !r.is_empty()).collect();
        let parts = self.run(ranges, |r| {
            vectors[r.start * d..r.end * d].chunks_exact(d).map(|v| metric.nearest(centroids, d, v)).collect::<Vec<_>>()
        });
        parts.into_iter().flatten().unzip()
    }
}

/// Operations below which [`Kernels::kmeans_assign`] stays on the calling thread.
const KMEANS_PARALLEL_MIN: usize = 1 << 22;

/// The nodes of each colour of `color` (from [`Kernels::k1_coloring`]), ascending: the
/// classes of [`Kernels::label_propagation_step`] and [`Kernels::louvain_local_moving`],
/// colour 0 first.
pub fn color_classes(color: &[u32]) -> Vec<Vec<u32>> {
    let mut classes: Vec<Vec<u32>> = vec![Vec::new(); color.iter().max().map_or(0, |&c| c as usize + 1)];
    for (i, &c) in color.iter().enumerate() {
        classes[c as usize].push(i as u32);
    }
    classes
}

/// A bijection of `u32` that mixes every input bit into every output bit (Wellons's
/// `lowbias32`). The GPU's label propagation computes the same.
pub fn mix32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^ (x >> 16)
}

/// `seed` folded to the 32 bits that [`tie_rank`] reads.
pub fn tie_key(seed: u64) -> u32 {
    mix32(seed as u32 ^ mix32((seed >> 32) as u32))
}

/// The rank of `label` among the labels tied at node `v` in
/// [`Kernels::label_propagation_step`], for `key` ([`tie_key`] of the seed): the highest
/// wins. Distinct labels rank differently at each node, and each node ranks them in an
/// order of its own.
pub fn tie_rank(key: u32, v: u32, label: u32) -> u32 {
    mix32(label ^ mix32(v ^ key))
}

/// The label node `v` of `graph` takes in [`Kernels::label_propagation_step`], its
/// neighbours having `labels`, ties ranked by [`tie_rank`] with `key`. `votes` is scratch
/// space.
fn propagated_label(graph: &UndirectedGraph, v: u32, labels: &[u32], key: u32, votes: &mut Vec<(u32, f64)>) -> u32 {
    votes.clear();
    for (&u, &w) in graph.neighbors(v).iter().zip(graph.weights(v)) {
        if u != v && w > 0.0 {
            votes.push((labels[u as usize], w));
        }
    }
    // A stable sort: each label's weights stay in neighbour order.
    votes.sort_by_key(|&(label, _)| label);
    let own = labels[v as usize];
    let (mut best, mut most, mut own_sum) = (own, 0.0, None);
    for run in votes.chunk_by(|a, b| a.0 == b.0) {
        let sum = run.iter().fold(0.0, |s, &(_, w)| s + w);
        // `best` is `own` only before the first run (every vote weighs more than 0).
        if sum > most || (sum == most && tie_rank(key, v, run[0].0) > tie_rank(key, v, best)) {
            (best, most) = (run[0].0, sum);
        }
        if run[0].0 == own {
            own_sum = Some(sum);
        }
    }
    if own_sum == Some(most) { own } else { best }
}

/// The number of neighbours of node `i` in `graph`, a self-loop not counted.
fn simple_degree(graph: &UndirectedGraph, i: u32) -> u32 {
    let nb = graph.neighbors(i);
    (nb.len() - usize::from(nb.binary_search(&i).is_ok())) as u32
}

/// The priority of node `i` in [`Kernels::k1_coloring`], given its draw, as one number
/// (higher first): its degree without a self-loop, then the draw, then the lower index.
fn coloring_priority(graph: &UndirectedGraph, i: u32, draw: u64) -> u128 {
    (u128::from(simple_degree(graph, i)) << 96) | (u128::from(draw) << 32) | u128::from(!i)
}

impl CpuKernels {
    /// The undirected simple graph over the relationships of `types` (direction ignored,
    /// parallel relationships once, self-loops left out), with every edge kept only at its
    /// lower-ranked end (by degree, then index), in CSR form: `(offsets, targets)`, each
    /// row sorted. Every triangle is the intersection of a row with the row of one of its
    /// entries, exactly once.
    pub fn oriented_neighbours(&self, csr: &Csr, types: &[u32]) -> (Vec<usize>, Vec<u32>) {
        let n = csr.node_count();
        let neighbours: Vec<Vec<u32>> = self
            .split(n, |r| {
                r.map(|x| {
                    let x = x as u32;
                    let mut nb = Vec::new();
                    for &t in types {
                        nb.extend_from_slice(csr.adjacency(t, Direction::Outgoing).neighbors(x));
                        nb.extend_from_slice(csr.adjacency(t, Direction::Incoming).neighbors(x));
                    }
                    nb.retain(|&y| y != x);
                    nb.sort_unstable();
                    nb.dedup();
                    nb
                })
                .collect::<Vec<_>>()
            })
            .concat();
        let rank = |x: u32| (neighbours[x as usize].len(), x);
        let forward: Vec<Vec<u32>> = self
            .split(n, |r| {
                r.map(|x| neighbours[x].iter().copied().filter(|&y| rank(y) > rank(x as u32)).collect::<Vec<_>>())
                    .collect::<Vec<_>>()
            })
            .concat();
        drop(neighbours);
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0);
        for f in &forward {
            offsets.push(offsets.last().unwrap() + f.len());
        }
        (offsets, forward.concat())
    }
}

/// The hops of type `t` from node `i` in `dir` (self-loops once under `Both`): the
/// out-degree PageRank divides by. Shared with the GPU backend, whose results must equal
/// `CpuKernels` bit for bit.
pub fn hop_degree(csr: &Csr, t: u32, dir: Direction, i: u32) -> u32 {
    let o = csr.adjacency(t, Direction::Outgoing).neighbors(i);
    let n = csr.adjacency(t, Direction::Incoming).degree(i) as u32;
    match dir {
        Direction::Outgoing => o.len() as u32,
        Direction::Incoming => n,
        Direction::Both => o.len() as u32 + n - o.iter().filter(|&&x| x == i).count() as u32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::leiden::leiden;
    use crate::louvain::{dense_communities, louvain};
    use crate::rng::SplitMix64;
    use crate::{CommunityWeights, MemoryGraph, NodeId, RelWeights, UndirectedGraph};
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn cpu_pair_scores_are_within_their_bound() {
        let mut rng = SplitMix64::new(5);
        for (n, d, offset) in [(70, 1, 0.0), (90, 37, 3.0), (50, 384, -40.0), (33, 9, 1e5)] {
            let mut data: Vec<f32> = (0..n * d).map(|_| ((rng.next_u64() >> 40) as f64 / 1e6 + offset) as f32).collect();
            for similarity in [VectorSimilarity::Euclidean, VectorSimilarity::Cosine] {
                if similarity == VectorSimilarity::Cosine {
                    data.chunks_exact_mut(d).for_each(|r| {
                        let norm = row_norm(r) as f32;
                        r.iter_mut().for_each(|x| *x /= norm);
                    });
                }
                let rows = VectorRows::new(d, data.clone());
                let queries = 3..n - 4;
                let one = CpuKernels::with_threads(1).vector_scores_of_rows(&rows, queries.clone(), similarity).unwrap();
                assert_eq!((one.values.len(), one.f32_terms), (queries.len() * n, d as u32));
                // The same on any number of threads.
                for threads in [2, 3, 8] {
                    let many = CpuKernels::with_threads(threads).vector_scores_of_rows(&rows, queries.clone(), similarity);
                    assert_eq!(many.as_ref(), Some(&one), "{threads} threads");
                }
                for (qi, q) in queries.clone().enumerate() {
                    let query: Vec<f64> = rows.data()[q * d..(q + 1) * d].iter().map(|x| f64::from(*x)).collect();
                    let e = one.error_bound(similarity, rows.max_norm(), row_norm(&rows.data()[q * d..(q + 1) * d]));
                    for j in 0..n {
                        let exact = vector_row_score(&rows.data()[j * d..(j + 1) * d], &query, similarity);
                        let fast = f64::from(one.values[qi * n + j]);
                        assert!((fast - exact).abs() <= e, "{n}x{d} {similarity:?}: query {q}, row {j}: {fast} vs {exact}, bound {e}");
                    }
                }
            }
        }
        // Squared distances that could overflow `f32`: none.
        let huge = VectorRows::new(2, vec![1e18, 0.0, -1e18, 0.0]);
        assert_eq!(CpuKernels::new().vector_scores_of_rows(&huge, 0..2, VectorSimilarity::Euclidean), None);
    }

    #[test]
    fn patched_vector_rows_remember_what_changed() {
        let mut rows = VectorRows::new(2, vec![0.0; 2 * 10]);
        let first = rows.id();
        rows.patch(&[0, 7], &[1.0, 0.0, 3.0, 4.0]);
        let second = rows.id();
        assert_ne!(first, second);
        assert_eq!(rows.max_norm(), 5.0);
        rows.patch(&[2, 7], &[0.0, 1.0, 0.0, 0.0]);
        rows.patch(&[], &[]);
        let third = rows.id();
        assert_eq!(&rows.data()[..6], &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(&rows.data()[14..16], &[0.0, 0.0]);
        let since: Vec<(u64, Vec<u32>)> = rows.changed_since().map(|(id, at)| (id, at.to_vec())).collect();
        assert_eq!(since, [(second, vec![2, 7]), (first, vec![0, 2, 7])]);
        // Changes to more than half the rows since an earlier value are not worth writing.
        rows.patch(&[1, 3, 4, 5], &[0.0; 8]);
        let since: Vec<u64> = rows.changed_since().map(|(id, _)| id).collect();
        assert_eq!(since, [third]);
    }

    #[test]
    fn three_valued_masks() {
        // a = t t t f f f n n n, b = t f n t f n t f n.
        let a = Mask { value: Bits::from_words(vec![0b000_000_111], 9), known: Bits::from_words(vec![0b000_111_111], 9) };
        let b = Mask { value: Bits::from_words(vec![0b001_001_001], 9), known: Bits::from_words(vec![0b011_011_011], 9) };
        let get = |m: &Mask| (0..9).map(|i| m.get(i)).collect::<Vec<_>>();
        let (t, f, n) = (Some(true), Some(false), None);
        assert_eq!(get(&a.and(&b)), [t, f, n, f, f, f, n, f, n]);
        assert_eq!(get(&a.or(&b)), [t, t, t, t, f, n, t, n, n]);
        assert_eq!(get(&a.not()), [f, f, f, t, t, t, n, n, n]);
        assert_eq!(Bits::ones(70).count_ones(), 70);
        assert_eq!(Bits::ones(70).iter().last(), Some(69));
    }

    #[test]
    fn filter_compares_like_cypher() {
        let k = CpuKernels::with_threads(2);
        let col = Column::from_values(vec![
            Some(Num::Int(1)),
            Some(Num::Float(1.0)),
            Some(Num::Float(f64::NAN)),
            None,
            Some(Num::Int(i64::MAX)),
        ]);
        let get = |m: Mask| (0..5).map(|i| m.get(i)).collect::<Vec<_>>();
        let (t, f, n) = (Some(true), Some(false), None);
        assert_eq!(get(k.filter(&col, CmpOp::Eq, &Value::Int(1))), [t, t, f, n, f]);
        assert_eq!(get(k.filter(&col, CmpOp::Ne, &Value::Float(1.0))), [f, f, t, n, t]);
        assert_eq!(get(k.filter(&col, CmpOp::Gt, &Value::Int(0))), [t, t, n, n, t]);
        assert_eq!(get(k.filter(&col, CmpOp::Lt, &Value::Int(i64::MAX))), [t, t, n, n, f]);
        assert_eq!(get(k.filter(&col, CmpOp::Eq, &Value::from("1"))), [f, f, f, n, f]);
        assert_eq!(get(k.filter(&col, CmpOp::Le, &Value::from("1"))), [n, n, n, n, n]);
        assert_eq!(get(k.filter(&col, CmpOp::Eq, &Value::Null)), [n, n, n, n, n]);
    }

    #[test]
    fn aggregates_follow_the_engine() {
        let k = CpuKernels::new();
        let col = Column::from_values(vec![Some(Num::Int(i64::MAX)), Some(Num::Int(1)), None, Some(Num::Float(0.5))]);
        let a = k.aggregate(&col, &[0, 1, 2, 3, 1]);
        assert_eq!((a.rows, a.count), (5, 4));
        // The two 1s overflow the integer sum, so they are added as floats.
        assert_eq!(a.sum, Value::Float(i64::MAX as f64 + 2.5));
        assert_eq!((a.min, a.max), (Value::Float(0.5), Value::Int(i64::MAX)));
        let e = k.aggregate(&col, &[2]);
        assert_eq!((e.rows, e.count, e.sum, e.avg, e.min), (1, 0, Value::Int(0), Value::Null, Value::Null));
        assert!(k.aggregate_counts(&col, &[1, 1, 0, 0]).is_err());
        let c = k.aggregate_counts(&col, &[0, 3, 7, 2]).unwrap();
        assert_eq!((c.rows, c.count, c.sum, c.max), (12, 5, Value::Float(4.0), Value::Int(1)));
    }

    #[test]
    fn top_n_is_a_stable_sort_prefix() {
        let k = CpuKernels::new();
        let col = Column::from_values(vec![Some(Num::Int(3)), None, Some(Num::Float(f64::NAN)), Some(Num::Float(3.0))]);
        let rows = [0, 1, 2, 3, 0, 1];
        assert_eq!(k.top_n(&col, &rows, 10, false), [0, 3, 4, 2, 1, 5]);
        assert_eq!(k.top_n(&col, &rows, 3, false), [0, 3, 4]);
        assert_eq!(k.top_n(&col, &rows, 3, true), [1, 5, 2]);
        assert!(k.top_n(&col, &rows, 0, true).is_empty());
    }

    #[test]
    fn expand_propagate_bfs() {
        let mut g = MemoryGraph::new();
        let n: Vec<NodeId> = (0..4).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
        for (a, b) in [(0, 1), (0, 2), (1, 2), (2, 2), (2, 3)] {
            g.create_relationship(n[a], n[b], "T", BTreeMap::new()).unwrap();
        }
        let csr = Csr::build(&g).unwrap();
        let k = CpuKernels::new();
        let all = csr.type_ids(&[]);
        let b = k.expand(&csr, &[2, 0], Direction::Both, &all);
        let got: Vec<(u32, u32)> = b.rows.iter().zip(&b.targets).map(|(&r, &t)| (r, t)).collect();
        assert_eq!(got, [(0, 2), (0, 3), (0, 0), (0, 1), (1, 1), (1, 2)]);
        assert_eq!(k.propagate(&csr, &[1, 0, 0, 0], Direction::Outgoing, &all).unwrap(), [0, 1, 1, 0]);
        assert_eq!(k.propagate(&csr, &[0, 1, 1, 0], Direction::Outgoing, &all).unwrap(), [0, 0, 2, 1]);
        assert_eq!(k.propagate(&csr, &[0, 0, 1, 0], Direction::Both, &all).unwrap(), [1, 1, 1, 1]);
        assert_eq!(k.propagate(&csr, &[0, 0, 0, 1], Direction::Incoming, &all).unwrap(), [0, 0, 1, 0]);
        assert!(k.propagate(&csr, &[u64::MAX, u64::MAX, 0, 0], Direction::Outgoing, &all).is_err());
        assert_eq!(k.bfs(&csr, &[3], Direction::Incoming, &all, 9), [2, 2, 1, 0]);
        assert_eq!(k.bfs(&csr, &[0], Direction::Outgoing, &all, 1), [0, 1, 1, u32::MAX]);
        assert!(k.expand(&csr, &[0], Direction::Outgoing, &[]).is_empty());
    }

    #[test]
    fn algorithms() {
        // Triangles 0-1-2 (with a parallel 2 -> 0) and 1-2-3 (3 has a self-loop), a
        // separate pair 5 -> 4 and a lonely node 6.
        let mut g = MemoryGraph::new();
        let n: Vec<NodeId> = (0..7).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
        for (a, b) in [(0, 1), (1, 2), (2, 0), (2, 0), (3, 1), (2, 3), (3, 3), (5, 4)] {
            g.create_relationship(n[a], n[b], "T", BTreeMap::new()).unwrap();
        }
        let csr = Csr::build(&g).unwrap();
        let all = csr.type_ids(&[]);
        for k in [CpuKernels::with_threads(1), CpuKernels::with_threads(3)] {
            assert_eq!(k.wcc(&csr, &all), [0, 0, 0, 0, 4, 4, 6]);
            assert_eq!(k.triangles(&csr, &all), [1, 2, 2, 1, 0, 0, 0]);
            let (s, it, converged) = k.page_rank(&csr, &all, Direction::Outgoing, 0.85, 1000, 1e-12);
            assert!(it < 1000 && converged);
            assert_eq!((s[5], s[6]), (1.0 - 0.85, 1.0 - 0.85));
            assert!((s[4] - (0.15 + 0.85 * 0.15)).abs() < 1e-12);
            let (one, it, converged) = k.page_rank(&csr, &all, Direction::Outgoing, 0.85, 1, 0.0);
            assert_eq!((it, converged), (1, false));
            // Node 0 gets 2 of node 2's 3 hops (two parallel 2 -> 0).
            assert!((one[0] - (0.15 + 0.85 * 0.15 * 2.0 / 3.0)).abs() < 1e-12);
            // 1 and 2 have three neighbours and come first, then 0 and 3 (the self-loop
            // aside, two each), then 4 and 5. The draws only order 1 and 2, and 4 and 5.
            let view = UndirectedGraph::build(&csr, &all, None, &k);
            let pair = |a: u32, b: u32| [a.min(b), a.max(b)];
            let mut first = BTreeSet::new();
            for seed in 0..8 {
                let c = k.k1_coloring(&view, seed);
                assert_eq!((c[0], c[3], c[6]), (2, 2, 0), "seed {seed}");
                assert_eq!((pair(c[1], c[2]), pair(c[4], c[5])), ([0, 1], [0, 1]), "seed {seed}");
                first.insert(c[1]);
            }
            assert_eq!(first.len(), 2, "the draws put 1 or 2 first");
        }
    }

    /// The greedy colouring in [`Kernels::k1_coloring`]'s priority order, one node at a
    /// time.
    fn greedy_coloring(view: &UndirectedGraph, seed: u64) -> Vec<u32> {
        let n = view.node_count();
        let mut rng = SplitMix64::new(seed);
        let draws: Vec<u64> = (0..n).map(|_| rng.next_u64()).collect();
        let neighbours = |i: usize| view.neighbors(i as u32).iter().map(|&j| j as usize).filter(move |&j| j != i);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| (std::cmp::Reverse((neighbours(i).count(), draws[i])), i));
        let mut color: Vec<Option<u32>> = vec![None; n];
        for i in order {
            let taken: BTreeSet<u32> = neighbours(i).filter_map(|j| color[j]).collect();
            color[i] = (0..).find(|c| !taken.contains(c));
        }
        color.into_iter().map(Option::unwrap).collect()
    }

    #[test]
    fn k1_coloring_is_the_greedy_colouring_in_priority_order() {
        let mut rng = SplitMix64::new(0xC0102);
        for (nodes, rels) in [(0, 0), (1, 3), (40, 150), (500, 400), (3_000, 30_000), (60_000, 25_000)] {
            let g = random_graph(&mut rng, nodes, rels);
            let csr = Csr::build(&g).unwrap();
            for names in [&[][..], &["A", "C"]] {
                let types = csr.type_ids(&names.iter().map(|t| t.to_string()).collect::<Vec<_>>());
                let cpu = CpuKernels::new();
                let view = UndirectedGraph::build(&csr, &types, None, &cpu);
                let n = view.node_count() as u32;
                let neighbours = |i: u32| view.neighbors(i).iter().copied().filter(move |&j| j != i);
                let max_degree = (0..n).map(|i| neighbours(i).count()).max().unwrap_or(0) as u32;
                for seed in [0, 7, u64::MAX] {
                    let what = format!("{nodes} nodes, {rels} relationships of {names:?}, seed {seed}");
                    let c = cpu.k1_coloring(&view, seed);
                    assert!(c == greedy_coloring(&view, seed), "{what}: not the greedy colouring");
                    assert!((0..n).all(|i| neighbours(i).all(|j| c[i as usize] != c[j as usize])), "{what}: not proper");
                    let used: BTreeSet<u32> = c.iter().copied().collect();
                    let k = used.last().copied().unwrap_or(0);
                    assert_eq!(used.len() as u32, k + u32::from(n > 0), "{what}: gaps in {used:?}");
                    assert!(k <= max_degree, "{what}: colour {k} above degree {max_degree}");
                }
            }
        }
    }

    /// `nodes` nodes, a tenth of them without relationships, and `rels` relationships of
    /// types A, B and C: self-loops, parallel and two-way relationships, a quarter of the
    /// ends among the first 32 nodes (hubs). Most weigh `w`, an integer or a float. One node
    /// in 97 is deleted again, so the ids have gaps.
    fn random_graph(rng: &mut SplitMix64, nodes: usize, rels: usize) -> MemoryGraph {
        let mut g = MemoryGraph::new();
        let ids: Vec<NodeId> = (0..nodes).map(|_| g.create_node(&[], BTreeMap::new()).unwrap()).collect();
        let linked: Vec<NodeId> = ids.iter().copied().filter(|_| rng.below(10) != 0).collect();
        let pick = |rng: &mut SplitMix64| {
            let hub = rng.below(4) == 0;
            linked[rng.below(if hub { linked.len().min(32) } else { linked.len() })]
        };
        if !linked.is_empty() {
            let (mut a, mut b) = (linked[0], linked[0]);
            for _ in 0..rels {
                (a, b) = match rng.below(10) {
                    0 => {
                        let x = pick(rng);
                        (x, x)
                    }
                    1 => (a, b),
                    2 => (b, a),
                    _ => (pick(rng), pick(rng)),
                };
                let w = match rng.below(4) {
                    0 => None,
                    1 => Some(Value::Int(rng.below(10) as i64)),
                    _ => Some(Value::Float(rng.below(1 << 20) as f64 / 3e3)),
                };
                let ty = ["A", "B", "C"][rng.below(3)];
                g.create_relationship(a, b, ty, w.map(|w| ("w".to_string(), w)).into_iter().collect()).unwrap();
            }
        }
        for &n in ids.iter().skip(5).step_by(97) {
            g.delete_node(n, true).unwrap();
        }
        g
    }

    /// The results of the kernels behind the `algo.*` procedures, of the undirected view
    /// (weights read from `store`) and of the community weights on it, on `cpu`'s threads:
    /// labelled, floats as their bits.
    fn algorithm_results(
        cpu: &CpuKernels,
        store: &MemoryGraph,
        csr: &Csr,
        sources: &[u32],
    ) -> Vec<(String, Vec<u64>)> {
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
        let wide = |v: Vec<u32>| v.into_iter().map(u64::from).collect::<Vec<u64>>();
        let mut out = Vec::new();
        for names in [&[][..], &["B"], &["D"]] {
            let types = csr.type_ids(&names.iter().map(|t| t.to_string()).collect::<Vec<_>>());
            out.push((format!("wcc {names:?}"), wide(cpu.wcc(csr, &types))));
            out.push((format!("triangles {names:?}"), cpu.triangles(csr, &types)));
            for dir in [Direction::Outgoing, Direction::Incoming, Direction::Both] {
                // `algo.pageRank`'s damping and tolerance; few iterations, as each runs the
                // same code.
                let (scores, ran, _) = cpu.page_rank(csr, &types, dir, 0.85, 5, 1e-7);
                let mut v = bits(&scores);
                v.push(u64::from(ran));
                out.push((format!("page_rank {dir:?} {names:?}"), v));
                for depth in [2, u32::MAX - 1] {
                    let depths = cpu.bfs(csr, sources, dir, &types, depth);
                    out.push((format!("bfs {dir:?} {names:?} {depth}"), wide(depths)));
                }
            }
            let weights = RelWeights::build(store, csr, &types, "w").unwrap();
            for w in [None, Some(&weights)] {
                let view = UndirectedGraph::build(csr, &types, w, cpu);
                let mut v = Vec::new();
                for i in 0..view.node_count() as u32 {
                    v.push(view.neighbors(i).len() as u64);
                    v.extend(view.neighbors(i).iter().map(|&j| u64::from(j)));
                    v.extend(bits(view.weights(i)));
                    v.push(view.strength(i).to_bits());
                }
                v.push(view.total_weight().to_bits());
                out.push((format!("undirected view {names:?}, weighted: {}", w.is_some()), v));
                // Interleaved communities, one node in nine in none.
                let community: Vec<Option<u64>> =
                    (0..view.node_count() as u64).map(|i| (i % 9 != 4).then_some(i % 13 * 1000)).collect();
                let c = CommunityWeights::build(&view, &community, cpu);
                let mut v: Vec<u64> = c.ids().to_vec();
                for x in [c.internal(), c.strength(), c.cut(), &c.modularity()[..]] {
                    v.extend(bits(x));
                }
                v.extend(c.conductance().iter().map(|x| x.map_or(u64::MAX, f64::to_bits)));
                out.push((format!("community weights {names:?}, weighted: {}", w.is_some()), v));
            }
            let view = UndirectedGraph::build(csr, &types, None, cpu);
            for seed in [0, u64::MAX] {
                out.push((format!("k1_coloring {names:?}, seed {seed}"), wide(cpu.k1_coloring(&view, seed))));
            }
            out.push((format!("k_core {names:?}"), wide(cpu.k_core(&view))));
            for dir in [Direction::Outgoing, Direction::Incoming, Direction::Both] {
                out.push((format!("scc {dir:?} {names:?}"), wide(cpu.scc(csr, &types, dir))));
            }
            let classes = color_classes(&cpu.k1_coloring(&view, 0));
            for w in [None, Some(&weights)] {
                let view = UndirectedGraph::build(csr, &types, w, cpu);
                for seed in [0, u64::MAX] {
                    let mut labels: Vec<u32> = (0..view.node_count() as u32).collect();
                    for step in 0..3 {
                        let changed = cpu.label_propagation_step(&view, &classes, &mut labels, seed);
                        let mut v = wide(labels.clone());
                        v.push(changed as u64);
                        let what = format!("label_propagation_step {step} {names:?}, weighted: {}, seed {seed}", w.is_some());
                        out.push((what, v));
                    }
                }
            }
            for w in [None, Some(&weights)] {
                let view = UndirectedGraph::build(csr, &types, w, cpu);
                let what = format!("{names:?}, weighted: {}", w.is_some());
                let start: Vec<u32> = (0..view.node_count() as u32).collect();
                let settings = LouvainSettings::default();
                let mut community = start.clone();
                let classes = crate::louvain::move_classes(cpu, &view);
                let moved = cpu.louvain_local_moving(&view, &classes, &mut community, &settings, &|| Ok(())).unwrap();
                let mut v = wide(community.clone());
                v.extend([u64::from(moved.passes), moved.moves as u64, moved.gain.to_bits(), moved.modularity.to_bits()]);
                out.push((format!("louvain_local_moving {what}"), v));
                dense_communities(&mut community);
                let g = cpu.aggregate_communities(&view, &community);
                let mut v = Vec::new();
                for c in 0..g.node_count() as u32 {
                    v.extend(g.neighbors(c).iter().map(|&j| u64::from(j)));
                    v.extend(bits(g.weights(c)));
                    v.push(g.strength(c).to_bits());
                }
                v.push(g.total_weight().to_bits());
                out.push((format!("aggregate_communities {what}"), v));
                let settings = LouvainSettings { gamma: 1.5, ..settings };
                let r = louvain(cpu, &view, &start, &settings, &|| Ok(())).unwrap();
                let mut v = wide(r.levels.concat());
                v.extend(bits(&r.modularities));
                out.push((format!("louvain {what}"), v));
                let settings = LeidenSettings { louvain: settings, theta: 0.5, random_seed: 3 };
                let r = cpu.leiden_refinement(&view, &community, &settings, 9);
                let mut v = wide(r.refined);
                v.extend([r.merges as u64, r.modularity.to_bits()]);
                out.push((format!("leiden_refinement {what}"), v));
                let r = leiden(cpu, &view, &start, &settings, &|| Ok(())).unwrap();
                let mut v = wide(r.levels.concat());
                v.extend(bits(&r.modularities));
                out.push((format!("leiden {what}"), v));
            }
        }
        // k-means assignments of a vector per node to 16 centroids, both metrics.
        let d = 24;
        let n = csr.node_count();
        let vectors: Vec<f32> = (0..n * d).map(|i| ((i * 7919 % 1009) as f32 - 504.0) / 97.0).collect();
        let mut units = vectors.clone();
        for u in units.chunks_exact_mut(d) {
            let norm = u.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
            u.iter_mut().for_each(|x| *x = (f64::from(*x) / norm) as f32);
        }
        for (v, metric) in [(&vectors, KMeansMetric::Euclidean), (&units, KMeansMetric::Cosine)] {
            let centroids: Vec<f32> = v.iter().copied().step_by(3).take(16 * d).collect();
            if centroids.len() < d {
                continue;
            }
            let (cluster, distance) = cpu.kmeans_assign(v, d, &centroids, metric);
            let mut out_v = wide(cluster);
            out_v.extend(bits(&distance));
            out.push((format!("kmeans_assign {metric:?}"), out_v));
        }
        out
    }

    #[test]
    fn kmeans_assign_takes_the_nearest_centroid() {
        let k = CpuKernels::with_threads(2);
        // Ties go to the lower centroid.
        let (c, dist) = k.kmeans_assign(&[0.0, 1.0, 2.0, 3.0], 1, &[1.0, 3.0, 1.0], KMeansMetric::Euclidean);
        assert_eq!((c, dist), (vec![0, 0, 0, 1], vec![1.0, 0.0, 1.0, 0.0]));
        let (c, dist) = k.kmeans_assign(&[1.0, 0.0, 0.0, 1.0, -1.0, 0.0], 2, &[0.0, 1.0, 1.0, 0.0], KMeansMetric::Cosine);
        assert_eq!((c, dist), (vec![1, 0, 0], vec![0.0, 0.0, 2.0]));
        assert_eq!(dot_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1.0; 5]), 15.0);
    }

    /// Core values by peeling, one node at a time: a node of the smallest degree left goes,
    /// with its core value the largest of those degrees so far.
    fn peeled_cores(view: &UndirectedGraph) -> Vec<u32> {
        let n = view.node_count();
        let mut degree: Vec<usize> =
            (0..n as u32).map(|i| view.neighbors(i).iter().filter(|&&j| j != i).count()).collect();
        let mut left: BTreeSet<(usize, u32)> = (0..n as u32).map(|i| (degree[i as usize], i)).collect();
        let (mut core, mut k) = (vec![0u32; n], 0);
        while let Some((d, v)) = left.pop_first() {
            k = k.max(d as u32);
            core[v as usize] = k;
            degree[v as usize] = usize::MAX;
            for &u in view.neighbors(v) {
                let du = &mut degree[u as usize];
                if u != v && *du != usize::MAX {
                    left.remove(&(*du, u));
                    *du -= 1;
                    left.insert((*du, u));
                }
            }
        }
        core
    }

    #[test]
    fn k_core_is_the_peeling_order() {
        let mut rng = SplitMix64::new(0xC0BE);
        for (nodes, rels) in [(0, 0), (1, 3), (40, 150), (500, 400), (3_000, 30_000), (20_000, 25_000)] {
            let g = random_graph(&mut rng, nodes, rels);
            let csr = Csr::build(&g).unwrap();
            for names in [&[][..], &["A", "C"]] {
                let types = csr.type_ids(&names.iter().map(|t| t.to_string()).collect::<Vec<_>>());
                let cpu = CpuKernels::new();
                let view = UndirectedGraph::build(&csr, &types, None, &cpu);
                let core = cpu.k_core(&view);
                assert!(core == peeled_cores(&view), "{nodes} nodes, {rels} relationships of {names:?}");
                // Each node has at least its core value of neighbours with at least as high a one.
                for i in 0..view.node_count() as u32 {
                    let c = core[i as usize];
                    let up = view.neighbors(i).iter().filter(|&&j| j != i && core[j as usize] >= c).count();
                    assert!(up >= c as usize, "node {i}: core {c}, {up} neighbours as high");
                }
            }
        }
    }

    #[test]
    fn tie_ranks() {
        // Values from an implementation of lowbias32 in Python; a bijection, so distinct
        // labels rank differently.
        assert_eq!((mix32(0), mix32(1), mix32(0xFFFF_FFFF)), (0, 0x6889_90C0, 0x6768_824A));
        let ranks: std::collections::HashSet<u32> = (0..100_000).map(|l| tie_rank(tie_key(3), 17, l)).collect();
        assert_eq!(ranks.len(), 100_000);
        // Each node orders the labels its own way, and the seed changes the orders.
        let order = |key: u32, v: u32| {
            let mut l: Vec<u32> = (0..8).collect();
            l.sort_by_key(|&l| tie_rank(key, v, l));
            l
        };
        assert_ne!(order(tie_key(0), 1), order(tie_key(0), 2));
        assert_ne!(order(tie_key(0), 1), order(tie_key(1), 1));
        assert_ne!(tie_key(1), tie_key(1 << 32));
    }

    #[test]
    fn label_propagation_step_takes_the_heaviest_label() {
        let mut rng = SplitMix64::new(0x1AB);
        for (nodes, rels) in [(0, 0), (1, 3), (40, 150), (500, 400), (3_000, 30_000)] {
            let g = random_graph(&mut rng, nodes, rels);
            let csr = Csr::build(&g).unwrap();
            for names in [&[][..], &["A", "C"]] {
                let types = csr.type_ids(&names.iter().map(|t| t.to_string()).collect::<Vec<_>>());
                let cpu = CpuKernels::new();
                let weights = RelWeights::build(&g, &csr, &types, "w").unwrap();
                let view = UndirectedGraph::build(&csr, &types, Some(&weights), &cpu);
                let n = view.node_count();
                let color = cpu.k1_coloring(&view, 0);
                let classes = color_classes(&color);
                assert_eq!(classes.iter().map(Vec::len).sum::<usize>(), n);
                let in_class = |c: usize, m: &[u32]| m.is_sorted() && m.iter().all(|&v| color[v as usize] == c as u32);
                assert!(classes.iter().enumerate().all(|(c, m)| in_class(c, m)));
                for seed in [0, 7, u64::MAX] {
                    let mut labels: Vec<u32> = (0..n as u32).collect();
                    let key = tie_key(seed);
                    for step in 0..4 {
                        let what = format!("{nodes} nodes, {rels} relationships of {names:?}, seed {seed}, step {step}");
                        // One class at a time, each node from the labels before its class.
                        let mut want = labels.clone();
                        for class in &classes {
                            let before = want.clone();
                            for &v in class {
                                let mut votes: BTreeMap<u32, f64> = BTreeMap::new();
                                for (&u, &w) in view.neighbors(v).iter().zip(view.weights(v)) {
                                    if u != v && w > 0.0 {
                                        *votes.entry(before[u as usize]).or_default() += w;
                                    }
                                }
                                let most = votes.values().copied().fold(0.0, f64::max);
                                let own = before[v as usize];
                                if votes.get(&own) != Some(&most) && !votes.is_empty() {
                                    let tied = votes.iter().filter(|(_, w)| **w == most).map(|(l, _)| *l);
                                    want[v as usize] = tied.max_by_key(|&l| tie_rank(key, v, l)).unwrap();
                                }
                            }
                        }
                        let changed = want.iter().zip(&labels).filter(|(a, b)| a != b).count();
                        assert_eq!(cpu.label_propagation_step(&view, &classes, &mut labels, seed), changed, "{what}");
                        assert!(labels == want, "{what}");
                    }
                }
            }
        }
    }

    #[test]
    fn scc_is_mutual_reachability() {
        let mut rng = SplitMix64::new(0x5CC);
        for (nodes, rels) in [(0, 0), (1, 3), (40, 60), (200, 300), (300, 1_500)] {
            let g = random_graph(&mut rng, nodes, rels);
            let csr = Csr::build(&g).unwrap();
            for names in [&[][..], &["A", "C"]] {
                let types = csr.type_ids(&names.iter().map(|t| t.to_string()).collect::<Vec<_>>());
                let cpu = CpuKernels::new();
                let n = csr.node_count();
                let reach: Vec<Vec<u32>> =
                    (0..n as u32).map(|i| cpu.bfs(&csr, &[i], Direction::Outgoing, &types, u32::MAX - 1)).collect();
                // The smallest node that reaches node `i` and that `i` reaches.
                let want: Vec<u32> = (0..n)
                    .map(|i| (0..n).find(|&j| reach[i][j] != u32::MAX && reach[j][i] != u32::MAX).unwrap() as u32)
                    .collect();
                let what = format!("{nodes} nodes, {rels} relationships of {names:?}");
                if nodes >= 200 {
                    let joined = want.iter().enumerate().filter(|&(i, &c)| c as usize != i).count();
                    assert!(joined > 0 && joined + 1 < n, "{what}: {joined} nodes in a component they do not lead");
                }
                assert!(cpu.scc(&csr, &types, Direction::Outgoing) == want, "{what}");
                assert!(cpu.scc(&csr, &types, Direction::Incoming) == want, "{what}, reversed");
                assert!(cpu.scc(&csr, &types, Direction::Both) == cpu.wcc(&csr, &types), "{what}, undirected");
            }
        }
    }

    #[test]
    fn work_is_split_by_weight() {
        let k = CpuKernels::with_threads(4);
        assert_eq!(k.ranges_by_work(0, |_| 5), []);
        // Below `PARALLEL_MIN` in all: one range.
        let one = k.ranges_by_work(100, |_| 10);
        assert_eq!((one.len(), one[0].clone()), (1, 0..100));
        // Items of equal weight: as `ranges`.
        assert_eq!(k.ranges_by_work(40_000, |_| 0), k.ranges(40_000));
        // The first 1,000 items weigh as much as the 100,000 after them.
        let heavy = |i: usize| if i < 1_000 { 99 } else { 0 };
        assert_eq!(k.ranges_by_work(101_000, heavy), [0..500, 500..1_000, 1_000..51_000, 51_000..101_000]);
        // One item heavier than the rest together: it and the rest.
        assert_eq!(k.ranges_by_work(50_000, |i| if i == 3 { 1 << 20 } else { 0 }), [0..4, 4..50_000]);
    }

    #[test]
    fn algorithms_are_the_same_on_any_number_of_threads() {
        let mut rng = SplitMix64::new(0x5EED);
        let mut widest = 0;
        for (nodes, rels) in [(0, 0), (1, 2), (60, 300), (36_000, 45_000)] {
            let g = random_graph(&mut rng, nodes, rels);
            let csr = Csr::build(&g).unwrap();
            // Also the subgraph induced by about three quarters of the nodes, as `nodeLabels`
            // makes.
            let mut keep = Bits::new(csr.node_count());
            for x in 0..csr.node_count() as u32 {
                keep.set(x, rng.below(4) != 0);
            }
            for csr in [&csr, &csr.induced(&keep)] {
                let n = csr.node_count();
                widest = widest.max(CpuKernels::with_threads(8).ranges(n).len());
                let sources: Vec<u32> = (0..n.min(3)).map(|_| rng.below(n) as u32).collect();
                let one = algorithm_results(&CpuKernels::with_threads(1), &g, csr, &sources);
                for threads in [2, 3, 8] {
                    let other = algorithm_results(&CpuKernels::with_threads(threads), &g, csr, &sources);
                    assert_eq!(one.len(), other.len());
                    for ((what, a), (_, b)) in one.iter().zip(&other) {
                        assert!(a == b, "{what} on {n} nodes: {threads} threads and one differ");
                    }
                }
            }
        }
        // The largest graph is split eight ways.
        assert_eq!(widest, 8);
    }
}

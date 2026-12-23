//! Aggregates over the values of several points.

use super::changes::Sum;

/// One value made of several. Gaps do not count; of none, it is a gap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aggregate {
    First,
    Last,
    Min,
    Max,
    Sum,
    Avg,
    /// As [`percentile_cont`] at 0.5.
    Median,
    /// The number of values: 0 of none.
    Count,
    /// As [`stdev`] of a sample.
    Stdev,
}

/// Collects values for an [`Aggregate`], slice by slice.
pub(super) struct Aggregator {
    aggregate: Aggregate,
    /// How many there were.
    count: u64,
    /// The first, last, smallest or largest.
    value: f64,
    sum: Sum,
    /// All of them, for the aggregates that need them at the end.
    all: Vec<f64>,
}

impl Aggregator {
    pub fn new(aggregate: Aggregate) -> Aggregator {
        Aggregator {
            aggregate,
            count: 0,
            value: f64::NAN,
            sum: Sum::default(),
            all: Vec::new(),
        }
    }

    /// Adds `values`, which come after those before.
    pub fn add(&mut self, values: &[f64]) {
        let there = || values.iter().copied().filter(|v| !v.is_nan());
        match self.aggregate {
            Aggregate::First if self.value.is_nan() => {
                self.value = there().next().unwrap_or(f64::NAN);
            }
            Aggregate::First => {}
            Aggregate::Last => self.value = there().next_back().unwrap_or(self.value),
            // These take the other number for a NaN.
            Aggregate::Min => self.value = values.iter().copied().fold(self.value, f64::min),
            Aggregate::Max => self.value = values.iter().copied().fold(self.value, f64::max),
            Aggregate::Sum | Aggregate::Avg => {
                for v in there() {
                    self.sum.add(v);
                    self.count += 1;
                }
            }
            Aggregate::Count => self.count += there().count() as u64,
            Aggregate::Median | Aggregate::Stdev => self.all.extend(there()),
        }
    }

    /// The aggregate of the values since the last call.
    pub fn take(&mut self) -> f64 {
        let value = match self.aggregate {
            Aggregate::Count => self.count as f64,
            Aggregate::Sum if self.count > 0 => self.sum.total(),
            Aggregate::Avg if self.count > 0 => self.sum.total() / self.count as f64,
            Aggregate::Median => percentile_cont(&mut self.all, 0.5).unwrap_or(f64::NAN),
            Aggregate::Stdev if !self.all.is_empty() => stdev(&self.all, true),
            Aggregate::Sum | Aggregate::Avg | Aggregate::Stdev => f64::NAN,
            _ => self.value,
        };
        self.count = 0;
        self.value = f64::NAN;
        self.sum = Sum::default();
        self.all.clear();
        value
    }
}

/// The value at `p` (0 to 1) of the way through the sorted `values`, on the line between the
/// two next to it. `None` if there are none. Sorts `values`.
pub fn percentile_cont(values: &mut [f64], p: f64) -> Option<f64> {
    values.sort_unstable_by(f64::total_cmp);
    let at = p * values.len().checked_sub(1)? as f64;
    let (low, high) = (values[at.floor() as usize], values[at.ceil() as usize]);
    Some(between_ranks(low, high, at - at.floor()))
}

/// The value at `share` of the way from `low` to `high`, the values at two ranks.
pub(super) fn between_ranks(low: f64, high: f64, share: f64) -> f64 {
    low + (high - low) * share
}

/// The standard deviation of `values`, which are a `sample` or else all there are. 0 if they
/// are too few.
pub fn stdev(values: &[f64], sample: bool) -> f64 {
    let n = values.len();
    let denom = if sample { n.saturating_sub(1) } else { n };
    if denom == 0 {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    let var = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / denom as f64;
    var.sqrt()
}

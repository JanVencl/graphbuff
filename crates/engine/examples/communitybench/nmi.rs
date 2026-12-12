//! Normalised mutual information (NMI) of two partitions of the same nodes.
//!
//! * Normalisation: the arithmetic mean of the entropies,
//!   `NMI = I(X; Y) / ((H(X) + H(Y)) / 2)`, as scikit-learn's
//!   `normalized_mutual_info_score` does by default. The log base cancels; this uses `ln`.
//! * 1 for the same partition up to renaming, about 0 for independent ones.
//! * Two partitions with one community each give 1. One with a single community against
//!   one with more gives 0.

use std::collections::BTreeMap;

/// The NMI of partitions `a` and `b`: `a[i]` and `b[i]` are node `i`'s community ids.
/// Panics if the lengths differ.
pub fn nmi(a: &[i64], b: &[i64]) -> f64 {
    assert_eq!(a.len(), b.len(), "partitions of different lengths");
    let n = a.len() as f64;
    // BTreeMaps, so that the sums run in one order on every run.
    let mut ca: BTreeMap<i64, u64> = BTreeMap::new();
    let mut cb: BTreeMap<i64, u64> = BTreeMap::new();
    let mut joint: BTreeMap<(i64, i64), u64> = BTreeMap::new();
    for (&x, &y) in a.iter().zip(b) {
        *ca.entry(x).or_default() += 1;
        *cb.entry(y).or_default() += 1;
        *joint.entry((x, y)).or_default() += 1;
    }
    if ca.len() <= 1 && cb.len() <= 1 {
        return 1.0;
    }
    let entropy =
        |c: &BTreeMap<i64, u64>| -> f64 { -c.values().map(|&k| k as f64 / n).map(|p| p * p.ln()).sum::<f64>() };
    let mi: f64 = joint
        .iter()
        .map(|(&(x, y), &k)| {
            let k = k as f64;
            k / n * (n * k / (ca[&x] as f64 * cb[&y] as f64)).ln()
        })
        .sum();
    if mi <= 0.0 {
        return 0.0;
    }
    mi / ((entropy(&ca) + entropy(&cb)) / 2.0)
}

#[cfg(test)]
mod tests {
    use super::nmi;
    use graphbuff_core::rng::SplitMix64;

    #[test]
    fn identical_partitions_give_one() {
        let a = [0, 0, 1, 1, 2, 2, 2];
        assert!((nmi(&a, &a) - 1.0).abs() < 1e-12);
        // Renamed communities are the same partition.
        let b = [7, 7, -1, -1, 3, 3, 3];
        assert!((nmi(&a, &b) - 1.0).abs() < 1e-12);
        assert_eq!(nmi(&[5; 4], &[9; 4]), 1.0);
    }

    #[test]
    fn independent_partitions_give_zero() {
        // Exactly independent: every pair of ids occurs equally often.
        let a: Vec<i64> = (0..400).map(|i| i % 2).collect();
        let b: Vec<i64> = (0..400).map(|i| (i / 2) % 4).collect();
        assert!(nmi(&a, &b).abs() < 1e-12, "{}", nmi(&a, &b));
        // One community against several.
        assert_eq!(nmi(&[0; 6], &[0, 1, 2, 0, 1, 2]), 0.0);
        // Random ids: small, not exactly 0.
        let mut rng = SplitMix64::new(3);
        let a: Vec<i64> = (0..20_000).map(|_| rng.below(10) as i64).collect();
        let b: Vec<i64> = (0..20_000).map(|_| rng.below(10) as i64).collect();
        let v = nmi(&a, &b);
        assert!(v > 0.0 && v < 0.01, "{v}");
    }

    #[test]
    fn a_worked_example() {
        // X = {0,1}{2,3}, Y = {0,1,2}{3}. With ln: H(X) = ln 2,
        // H(Y) = 2 ln 2 - 3/4 ln 3, I = 3/2 ln 2 - 3/4 ln 3, so
        // NMI = (3 ln 2 - 3/2 ln 3) / (3 ln 2 - 3/4 ln 3) = 0.343711…
        let (l2, l3) = (2f64.ln(), 3f64.ln());
        let want = (3.0 * l2 - 1.5 * l3) / (3.0 * l2 - 0.75 * l3);
        let got = nmi(&[0, 0, 1, 1], &[0, 0, 0, 1]);
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        assert!((got - 0.343_711).abs() < 1e-6, "{got}");
        // Symmetric.
        assert!((nmi(&[0, 0, 0, 1], &[0, 0, 1, 1]) - want).abs() < 1e-12);
    }
}

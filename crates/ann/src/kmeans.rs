//! k-means over flat `f32` vectors (`d` each): k-means++ or uniform seeding, then Lloyd
//! iterations.
//!
//! * [`Metric`]: Euclidean, or cosine over unit vectors (spherical k-means: centroids are
//!   renormalised after each update).
//! * [`seed`] picks the first centroids with a caller's [`SplitMix64`]; a [`KMeans`] starts
//!   from them or from given ones.
//! * [`KMeans::step`] is one Lloyd iteration: one [`Kernels::kmeans_assign`] call, then each
//!   centroid moves to the mean of its vectors, summed in `f64` in vector order.
//! * Ties go to the lowest centroid, so results do not depend on the number of threads.
//! * [`Empty`] says what happens to a centroid that is left without vectors.

use graphbuff_core::rng::SplitMix64;
use graphbuff_core::{Kernels, Result};

pub use graphbuff_core::KMeansMetric as Metric;

/// How [`seed`] picks the first centroids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampler {
    /// `k` distinct vectors, each equally likely (a partial Fisher–Yates shuffle of the
    /// vectors' indexes, one draw per centroid).
    Uniform,
    /// k-means++: the first a uniform draw, each next one a vector drawn with odds its
    /// distance to the nearest centroid so far. Stops early when every vector is on a
    /// centroid.
    KMeansPlusPlus,
}

/// What an update does with a centroid left without vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Empty {
    /// It becomes a vector drawn uniformly. For [`Metric::Cosine`], so does a centroid whose
    /// vectors sum to zero.
    Random,
    /// It becomes the vector farthest from its centroid in this iteration's assignment
    /// (the lowest on a tie), each vector taken by at most one empty centroid, in centroid
    /// order. It stays where it is if every remaining vector is on its centroid. For
    /// [`Metric::Cosine`], a centroid whose vectors sum to zero stays where it is.
    Farthest,
}

/// Vector `i` of `vectors` (`d` each).
fn row(vectors: &[f32], d: usize, i: usize) -> &[f32] {
    &vectors[i * d..(i + 1) * d]
}

/// Scales `v` to unit length (the norm in `f64`); false, leaving it as it is, if it is zero.
pub fn normalize(v: &mut [f32]) -> bool {
    let n = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    if n == 0.0 {
        return false;
    }
    for x in v {
        *x = (f64::from(*x) / n) as f32;
    }
    true
}

/// The first `k` centroids (fewer with [`Sampler::KMeansPlusPlus`] if fewer vectors are
/// distinct, and at most one per vector) for `vectors` (`d` each), drawn from `rng`.
/// `interrupt` is called every 64 centroids of k-means++; its error ends the call.
#[allow(clippy::too_many_arguments)]
pub fn seed(
    kernels: &dyn Kernels,
    vectors: &[f32],
    d: usize,
    k: usize,
    metric: Metric,
    sampler: Sampler,
    rng: &mut SplitMix64,
    interrupt: &dyn Fn() -> Result<()>,
) -> Result<Vec<f32>> {
    let n = vectors.len() / d;
    let k = k.min(n);
    let mut centroids: Vec<f32> = Vec::with_capacity(k * d);
    if k == 0 {
        return Ok(centroids);
    }
    match sampler {
        Sampler::Uniform => {
            let mut order: Vec<usize> = (0..n).collect();
            for i in 0..k {
                let j = i + rng.below(n - i);
                order.swap(i, j);
                centroids.extend_from_slice(row(vectors, d, order[i]));
            }
        }
        Sampler::KMeansPlusPlus => {
            let first = rng.below(n);
            centroids.extend_from_slice(row(vectors, d, first));
            let mut far: Vec<f64> = vec![f64::INFINITY; n];
            for picked in 1..=k {
                let last = &centroids[(picked - 1) * d..picked * d];
                let (_, to_last) = kernels.kmeans_assign(vectors, d, last, metric);
                for (f, t) in far.iter_mut().zip(to_last) {
                    *f = f.min(t);
                }
                if picked == k {
                    break;
                }
                if picked % 64 == 0 {
                    interrupt()?;
                }
                let total: f64 = far.iter().sum();
                if total <= 0.0 {
                    // No more distinct vectors.
                    break;
                }
                let mut at = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * total;
                let i = far.iter().position(|f| {
                    at -= f;
                    at < 0.0
                });
                centroids.extend_from_slice(row(vectors, d, i.unwrap_or(n - 1)));
            }
        }
    }
    Ok(centroids)
}

/// Lloyd's k-means over borrowed vectors: the centroids, and the assignment of the last
/// [`step`](KMeans::step).
#[derive(Clone, Debug)]
pub struct KMeans<'a> {
    vectors: &'a [f32],
    d: usize,
    metric: Metric,
    empty: Empty,
    centroids: Vec<f32>,
    /// Per vector, its centroid in the last step; empty before the first.
    cluster: Vec<u32>,
    /// Per vector, its distance to that centroid as it was before the step's update.
    distance: Vec<f64>,
}

impl<'a> KMeans<'a> {
    /// k-means of `vectors` (`d` each; unit length for [`Metric::Cosine`]) from
    /// `centroids` (`d` each, at least one).
    pub fn new(vectors: &'a [f32], d: usize, metric: Metric, empty: Empty, centroids: Vec<f32>) -> KMeans<'a> {
        debug_assert!(d > 0 && !centroids.is_empty() && centroids.len().is_multiple_of(d));
        KMeans { vectors, d, metric, empty, centroids, cluster: Vec::new(), distance: Vec::new() }
    }

    /// The number of centroids.
    pub fn len(&self) -> usize {
        self.centroids.len() / self.d
    }

    pub fn is_empty(&self) -> bool {
        self.centroids.is_empty()
    }

    /// The centroids, `d` each.
    pub fn centroids(&self) -> &[f32] {
        &self.centroids
    }

    /// Per vector, its centroid in the last step (empty before the first).
    pub fn clusters(&self) -> &[u32] {
        &self.cluster
    }

    /// Per vector, its distance ([`Metric::distance`]) to its centroid in the last step,
    /// before that step moved the centroids.
    pub fn distances(&self) -> &[f64] {
        &self.distance
    }

    /// One Lloyd iteration: each vector goes to its nearest centroid (one
    /// [`Kernels::kmeans_assign`] call), then each centroid moves to the mean of its
    /// vectors (for [`Metric::Cosine`], their sum scaled to unit length), and empty ones
    /// are handled as [`Empty`] says, drawing from `rng` in centroid order. Returns how
    /// many vectors changed centroid: all of them in the first step.
    pub fn step(&mut self, kernels: &dyn Kernels, rng: &mut SplitMix64) -> usize {
        let (vectors, d) = (self.vectors, self.d);
        let n = vectors.len() / d;
        let (cluster, distance) = kernels.kmeans_assign(vectors, d, &self.centroids, self.metric);
        let changed = if self.cluster.is_empty() {
            n
        } else {
            cluster.iter().zip(&self.cluster).filter(|(a, b)| a != b).count()
        };
        (self.cluster, self.distance) = (cluster, distance);
        let count = self.len();
        let mut sums = vec![0f64; count * d];
        let mut sizes = vec![0usize; count];
        for (v, &c) in vectors.chunks_exact(d).zip(&self.cluster) {
            let c = c as usize;
            sizes[c] += 1;
            for (s, x) in sums[c * d..(c + 1) * d].iter_mut().zip(v) {
                *s += f64::from(*x);
            }
        }
        let mut empty = Vec::new();
        for c in 0..count {
            let centroid = &mut self.centroids[c * d..(c + 1) * d];
            let sums = &sums[c * d..(c + 1) * d];
            if sizes[c] == 0 {
                match self.empty {
                    Empty::Random => centroid.copy_from_slice(row(vectors, d, rng.below(n))),
                    Empty::Farthest => empty.push(c),
                }
                continue;
            }
            match self.metric {
                Metric::Euclidean => {
                    for (x, s) in centroid.iter_mut().zip(sums) {
                        *x = (*s / sizes[c] as f64) as f32;
                    }
                }
                Metric::Cosine => {
                    let before = (self.empty == Empty::Farthest).then(|| centroid.to_vec());
                    for (x, s) in centroid.iter_mut().zip(sums) {
                        *x = *s as f32;
                    }
                    if !normalize(centroid) {
                        match before {
                            Some(before) => centroid.copy_from_slice(&before),
                            None => centroid.copy_from_slice(row(vectors, d, rng.below(n))),
                        }
                    }
                }
            }
        }
        if !empty.is_empty() {
            let mut taken = vec![false; n];
            for c in empty {
                let mut best: Option<(usize, f64)> = None;
                for (i, &f) in self.distance.iter().enumerate() {
                    if !taken[i] && f > 0.0 && best.is_none_or(|(_, b)| f > b) {
                        best = Some((i, f));
                    }
                }
                if let Some((i, _)) = best {
                    taken[i] = true;
                    self.centroids[c * d..(c + 1) * d].copy_from_slice(row(vectors, d, i));
                }
            }
        }
        changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use graphbuff_core::CpuKernels;

    /// Three tight groups on a line, at 0, 10 and 20.
    fn groups() -> Vec<f32> {
        (0..30).flat_map(|i| [(i / 10 * 10) as f32 + (i % 10) as f32 * 0.01, 1.0]).collect()
    }

    /// k-means++ finds the groups; from uniform seeds, Lloyd can stop with two centroids
    /// in one group, but it stops.
    #[test]
    fn lloyd_finds_separated_groups() {
        let k = CpuKernels::new();
        let v = groups();
        for sampler in [Sampler::Uniform, Sampler::KMeansPlusPlus] {
            for seed_value in 0..20 {
                let mut rng = SplitMix64::new(seed_value);
                let start = seed(&k, &v, 2, 3, Metric::Euclidean, sampler, &mut rng, &|| Ok(())).unwrap();
                let mut m = KMeans::new(&v, 2, Metric::Euclidean, Empty::Farthest, start);
                let changed: Vec<usize> = (0..10).map(|_| m.step(&k, &mut rng)).collect();
                assert_eq!(changed.last(), Some(&0), "{sampler:?}, seed {seed_value}");
                let c = m.clusters();
                let found = (0..30).all(|i| c[i] == c[i / 10 * 10]) && c[0] != c[10] && c[10] != c[20] && c[0] != c[20];
                assert!(found || sampler == Sampler::Uniform, "{sampler:?}, seed {seed_value}: {c:?}");
            }
        }
    }

    #[test]
    fn uniform_seeds_are_distinct_vectors() {
        let k = CpuKernels::new();
        let v: Vec<f32> = (0..50).map(|i| i as f32).collect();
        let mut rng = SplitMix64::new(3);
        let mut c = seed(&k, &v, 1, 50, Metric::Euclidean, Sampler::Uniform, &mut rng, &|| Ok(())).unwrap();
        c.sort_by(f32::total_cmp);
        assert_eq!(c, v);
        assert_eq!(seed(&k, &v, 1, 80, Metric::Euclidean, Sampler::Uniform, &mut rng, &|| Ok(())).unwrap().len(), 50);
    }

    #[test]
    fn kmeans_plus_plus_stops_at_the_distinct_vectors() {
        let k = CpuKernels::new();
        let v: Vec<f32> = (0..40).map(|i| (i % 4) as f32).collect();
        let mut rng = SplitMix64::new(9);
        let mut c = seed(&k, &v, 1, 10, Metric::Euclidean, Sampler::KMeansPlusPlus, &mut rng, &|| Ok(())).unwrap();
        c.sort_by(f32::total_cmp);
        assert_eq!(c, [0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn empty_centroids_take_the_farthest_vectors() {
        let k = CpuKernels::new();
        // Two centroids on the same vector: the second is empty and takes 9, the vector
        // farthest from the first.
        let v: Vec<f32> = vec![0.0, 1.0, 2.0, 9.0];
        let mut m = KMeans::new(&v, 1, Metric::Euclidean, Empty::Farthest, vec![0.0, 0.0, 100.0]);
        let mut rng = SplitMix64::new(0);
        assert_eq!(m.step(&k, &mut rng), 4);
        assert_eq!(m.clusters(), [0, 0, 0, 0]);
        assert_eq!(m.centroids(), [3.0, 9.0, 2.0]);
        // Then 0, 1 and 2 go to 2, 9 to 9; the first, now empty, takes 0 (4 from 2).
        assert_eq!(m.step(&k, &mut rng), 4);
        assert_eq!(m.clusters(), [2, 2, 2, 1]);
        assert_eq!(m.centroids(), [0.0, 9.0, 1.0]);
        // Duplicates: an empty centroid stays when every vector is on its centroid.
        let v: Vec<f32> = vec![5.0; 3];
        let mut m = KMeans::new(&v, 1, Metric::Euclidean, Empty::Farthest, vec![5.0, 5.0]);
        m.step(&k, &mut rng);
        assert_eq!((m.clusters(), m.centroids()), (&[0, 0, 0][..], &[5.0, 5.0][..]));
    }

    #[test]
    fn steps_are_the_same_on_any_number_of_threads() {
        let mut rng = SplitMix64::new(77);
        let (n, d) = (20_000, 24);
        let v: Vec<f32> = (0..n * d).map(|_| (rng.next_u64() >> 40) as f32 / 1000.0).collect();
        let mut units = v.clone();
        units.chunks_exact_mut(d).for_each(|u| assert!(normalize(u)));
        for (vectors, metric) in [(&v, Metric::Euclidean), (&units, Metric::Cosine)] {
            let run = |k: &CpuKernels| {
                let mut rng = SplitMix64::new(5);
                let start = seed(k, vectors, d, 40, metric, Sampler::KMeansPlusPlus, &mut rng, &|| Ok(())).unwrap();
                let mut m = KMeans::new(vectors, d, metric, Empty::Farthest, start);
                let changed: Vec<usize> = (0..4).map(|_| m.step(k, &mut rng)).collect();
                let bits: Vec<u32> = m.centroids().iter().map(|x| x.to_bits()).collect();
                let dist: Vec<u64> = m.distances().iter().map(|x| x.to_bits()).collect();
                (changed, bits, m.clusters().to_vec(), dist)
            };
            let one = run(&CpuKernels::with_threads(1));
            for threads in [2, 3, 8] {
                assert!(run(&CpuKernels::with_threads(threads)) == one, "{metric:?}: {threads} threads");
            }
        }
    }
}

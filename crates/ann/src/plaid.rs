//! Compressed token vectors of a multi-vector index, as PLAID (ColBERTv2's residual
//! compression) stores them.
//!
//! * A token vector's direction (unit length) is stored as its nearest centroid plus a
//!   residual (the difference from that centroid).
//! * Centroids come from spherical k-means over the directions.
//! * Each residual dimension is one of `2^bits` values, the quantiles of all residual
//!   values.
//! * A token vector takes a 16-bit centroid, a 32-bit norm and `bits` per dimension: 262
//!   bytes for 1024 dimensions at 2 bits (plus 12 of bookkeeping), against 4096 as `f32`.
//! * Search candidates are the token vectors in the cells of the centroids nearest to a
//!   query vector.

use graphbuff_core::Result;
use graphbuff_core::rng::SplitMix64;

pub mod file;

/// The centroids and residual values of a compressed index.
#[derive(Debug)]
pub struct Codebook {
    d: usize,
    bits: u8,
    /// Unit length, `d` each; at most [`CompressionConfig::MAX_CENTROIDS`](graphbuff_core::CompressionConfig::MAX_CENTROIDS).
    centroids: Vec<f32>,
    /// The value of each code of a residual's dimension (`2^bits`), ascending.
    weights: Vec<f32>,
    /// The cutoffs between codes: the midpoints of adjacent weights.
    cutoffs: Vec<f32>,
}

/// The number of centroids of an index of `n` token vectors, if not set: a power of two near
/// `4 √n` (PLAID takes one near `16 √n`, with the GPU to train them), and at most `n`.
pub fn auto_centroids(n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let target = (4.0 * (n as f64).sqrt()).max(1.0);
    let pow = 1usize << (target.log2().floor() as u32);
    pow.min(graphbuff_core::CompressionConfig::MAX_CENTROIDS as usize).min(n)
}

/// k-means sees at most this many token vectors per centroid (at least [`MIN_SAMPLE`]).
const SAMPLE_PER_CENTROID: usize = 32;
const MIN_SAMPLE: usize = 4096;
/// Rounds of k-means.
const ROUNDS: usize = 8;
/// The residual quantiles are taken from at most this many values.
const QUANTILE_VALUES: usize = 1 << 20;

fn dot32(a: &[f32], b: &[f32]) -> f32 {
    // Four sums side by side, for the vectorizer.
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

/// The nearest (largest dot product) of `centroids` to `u`.
fn nearest(centroids: &[f32], d: usize, u: &[f32]) -> u16 {
    let mut best = (f32::NEG_INFINITY, 0usize);
    for (c, row) in centroids.chunks_exact(d).enumerate() {
        let s = dot32(row, u);
        if s > best.0 {
            best = (s, c);
        }
    }
    best.1 as u16
}

/// `f(o, u)` for each of `out` and of `units` (`d` each), on all threads if `work` (about
/// the number of operations) is enough to.
fn par_each<T: Send>(out: &mut [T], units: &[f32], d: usize, work: usize, f: impl Fn(&mut T, &[f32]) + Sync) {
    let threads = if work < 1 << 22 { 1 } else { std::thread::available_parallelism().map_or(1, |t| t.get()) };
    if threads <= 1 {
        out.iter_mut().zip(units.chunks_exact(d)).for_each(|(o, u)| f(o, u));
        return;
    }
    let per = out.len().div_ceil(threads).max(1);
    let f = &f;
    std::thread::scope(|s| {
        for (part, units) in out.chunks_mut(per).zip(units.chunks(per * d)) {
            s.spawn(move || part.iter_mut().zip(units.chunks_exact(d)).for_each(|(o, u)| f(o, u)));
        }
    });
}

/// `nearest` of each of `units` (`d` each).
pub fn assign(centroids: &[f32], d: usize, units: &[f32]) -> Vec<u16> {
    let mut out = vec![0u16; units.len() / d];
    par_each(&mut out, units, d, units.len().saturating_mul(centroids.len() / d), |o, u| *o = nearest(centroids, d, u));
    out
}

fn normalize(v: &mut [f32]) -> bool {
    let n = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    if n == 0.0 {
        return false;
    }
    for x in v {
        *x = (f64::from(*x) / n) as f32;
    }
    true
}

impl Codebook {
    /// Trains `count` centroids (fewer if there are fewer distinct vectors to start from)
    /// on `units` (directions, `d` each), with residuals of `bits` per dimension.
    pub fn train(
        units: &[f32],
        d: usize,
        count: usize,
        bits: u8,
        interrupt: &dyn Fn() -> Result<()>,
    ) -> Result<Codebook> {
        let n = units.len() / d;
        let count = count.min(n);
        let levels = 1usize << bits;
        if count == 0 {
            let weights = vec![0.0; levels];
            let cutoffs = vec![0.0; levels - 1];
            return Ok(Codebook { d, bits, centroids: Vec::new(), weights, cutoffs });
        }
        // Seeded by the input's size, so that an index is built the same each time.
        let mut rng = SplitMix64::new(0x5EED ^ (n as u64) << 16 ^ d as u64);
        // A sample of the vectors, and the first centroids from it.
        let sample: Vec<f32> = if n <= (count * SAMPLE_PER_CENTROID).max(MIN_SAMPLE) {
            units.to_vec()
        } else {
            let m = (count * SAMPLE_PER_CENTROID).max(MIN_SAMPLE);
            // Every n/m-th, from a random start in each stretch.
            (0..m).flat_map(|i| {
                let at = i * n / m + rng.below((n / m).max(1));
                units[at * d..(at + 1) * d].iter().copied()
            })
            .collect()
        };
        let s = sample.len() / d;
        // k-means++: each next centroid is a vector picked with odds its squared distance
        // to the nearest centroid so far.
        let mut centroids: Vec<f32> = Vec::with_capacity(count * d);
        let first = rng.below(s);
        centroids.extend_from_slice(&sample[first * d..(first + 1) * d]);
        let mut far: Vec<f64> = vec![f64::INFINITY; s];
        for picked in 1..=count {
            let last = &centroids[(picked - 1) * d..picked * d];
            par_each(&mut far, &sample, d, sample.len(), |f, v| *f = f.min(f64::from(2.0 - 2.0 * dot32(last, v)).max(0.0)));
            if picked == count {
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
            let i = i.unwrap_or(s - 1);
            centroids.extend_from_slice(&sample[i * d..(i + 1) * d]);
        }
        let count = centroids.len() / d;
        let mut of = vec![0u16; s];
        for _ in 0..ROUNDS {
            interrupt()?;
            of = assign(&centroids, d, &sample);
            let mut sums = vec![0f64; count * d];
            let mut sizes = vec![0usize; count];
            for (v, &c) in sample.chunks_exact(d).zip(&of) {
                sizes[c as usize] += 1;
                for (s, x) in sums[c as usize * d..(c as usize + 1) * d].iter_mut().zip(v) {
                    *s += f64::from(*x);
                }
            }
            for c in 0..count {
                let row = &mut centroids[c * d..(c + 1) * d];
                if sizes[c] == 0 {
                    // An empty cell starts again from a random vector.
                    let i = rng.below(s);
                    row.copy_from_slice(&sample[i * d..(i + 1) * d]);
                    continue;
                }
                for (x, s) in row.iter_mut().zip(&sums[c * d..(c + 1) * d]) {
                    *x = *s as f32;
                }
                if !normalize(row) {
                    let i = rng.below(s);
                    row.copy_from_slice(&sample[i * d..(i + 1) * d]);
                }
            }
        }
        interrupt()?;
        of = assign(&centroids, d, &sample);
        // The residual values' quantiles: code `i` of `2^bits` stands for the
        // `(i + ½) / 2^bits` quantile.
        let step = (s * d).div_ceil(QUANTILE_VALUES).max(1);
        let mut values: Vec<f32> = Vec::with_capacity(s * d / step + 1);
        let mut at = 0usize;
        for (v, &c) in sample.chunks_exact(d).zip(&of) {
            let centroid = &centroids[c as usize * d..(c as usize + 1) * d];
            for (x, y) in v.iter().zip(centroid) {
                if at.is_multiple_of(step) {
                    values.push(x - y);
                }
                at += 1;
            }
        }
        values.sort_unstable_by(f32::total_cmp);
        let weights: Vec<f32> = (0..levels)
            .map(|i| {
                let q = (i as f64 + 0.5) / levels as f64;
                values.get(((q * values.len() as f64) as usize).min(values.len().saturating_sub(1))).copied().unwrap_or(0.0)
            })
            .collect();
        let cutoffs = weights.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
        Ok(Codebook { d, bits, centroids, weights, cutoffs })
    }

    /// A codebook of `centroids` (unit length, `d` each) and `weights` (`2^bits`,
    /// ascending), as [`file`](mod@file) keeps them.
    pub fn from_parts(d: usize, bits: u8, centroids: Vec<f32>, weights: Vec<f32>) -> Codebook {
        let cutoffs = weights.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
        Codebook { d, bits, centroids, weights, cutoffs }
    }

    pub fn len(&self) -> usize {
        self.centroids.len() / self.d
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn centroids(&self) -> &[f32] {
        &self.centroids
    }

    /// Bytes of a token vector's residual codes.
    pub fn code_bytes(&self) -> usize {
        (self.d * usize::from(self.bits)).div_ceil(8)
    }

    /// The residual codes of direction `u` against centroid `c`, appended to `out`, and how
    /// far the vector they stand for (centroid plus residual) is from `u`.
    pub fn encode(&self, u: &[f32], c: u16, out: &mut Vec<u8>) -> f64 {
        let centroid = &self.centroids[usize::from(c) * self.d..(usize::from(c) + 1) * self.d];
        let bits = usize::from(self.bits);
        let start = out.len();
        out.resize(start + self.code_bytes(), 0);
        let mut err = 0f64;
        for (i, (x, y)) in u.iter().zip(centroid).enumerate() {
            let r = x - y;
            let code = self.cutoffs.partition_point(|&t| t < r);
            out[start + i * bits / 8] |= (code as u8) << (i * bits % 8);
            err += (f64::from(*x) - (f64::from(*y) + f64::from(self.weights[code]))).powi(2);
        }
        err.sqrt()
    }

    /// The dot products of `a` with each centroid.
    pub fn centroid_scores(&self, a: &[f64]) -> Vec<f64> {
        self.centroids.chunks_exact(self.d).map(|c| c.iter().zip(a).map(|(x, y)| f64::from(*x) * y).sum()).collect()
    }

    /// The dot product of `a` with the residual of `codes`.
    pub fn residual_dot(&self, codes: &[u8], a: &[f64]) -> f64 {
        let bits = usize::from(self.bits);
        let mask = ((1u16 << bits) - 1) as u8;
        let w = &self.weights;
        let mut total = 0f64;
        for (byte, chunk) in codes.iter().zip(a.chunks(8 / bits)) {
            for (j, x) in chunk.iter().enumerate() {
                total += x * f64::from(w[usize::from((byte >> (j * bits)) & mask)]);
            }
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centroids_and_codes() {
        assert_eq!([0, 1, 4, 100, 10_000, 1_000_000].map(auto_centroids), [0, 1, 4, 32, 256, 2048]);
        let d = 8;
        let mut rng = SplitMix64::new(1);
        let mut units = Vec::new();
        for i in 0..2000 {
            let mut v: Vec<f32> = (0..d).map(|j| if j == i % 4 { 1.0 } else { 0.0 } + (rng.below(1000) as f32 / 5000.0)).collect();
            normalize(&mut v);
            units.extend(v);
        }
        let mut worsts = Vec::new();
        for bits in [1, 2, 4, 8] {
            let book = Codebook::train(&units, d, 4, bits, &|| Ok(())).unwrap();
            assert_eq!(book.len(), 4);
            assert_eq!(book.code_bytes(), (d * usize::from(bits)).div_ceil(8));
            let of = assign(book.centroids(), d, &units);
            let mut worst = 0f64;
            let a: Vec<f64> = (0..d).map(|i| i as f64 / 3.0 - 1.0).collect();
            for (u, &c) in units.chunks_exact(d).zip(&of) {
                let mut codes = Vec::new();
                let err = book.encode(u, c, &mut codes);
                worst = worst.max(err);
                // The score from the codes is within the error of the exact one.
                let approx = book.centroid_scores(&a)[usize::from(c)] + book.residual_dot(&codes, &a);
                let exact: f64 = u.iter().zip(&a).map(|(x, y)| f64::from(*x) * y).sum();
                let norm = a.iter().map(|x| x * x).sum::<f64>().sqrt();
                assert!((approx - exact).abs() <= err * norm * (1.0 + 1e-6) + 1e-6, "{bits} bits: {approx} {exact} {err}");
            }
            worsts.push(worst);
        }
        // More bits, closer.
        eprintln!("{worsts:?}");
        assert!(worsts.windows(2).all(|w| w[1] < w[0]), "{worsts:?}");
        assert!(worsts[3] < 0.01, "{worsts:?}");
    }

    /// A hash of a codebook's centroids, weights and cutoffs, bit for bit.
    fn codebook_hash(book: &Codebook) -> u64 {
        let mut h = crate::hnsw::file::Hash::new();
        for x in book.centroids.iter().chain(&book.weights).chain(&book.cutoffs) {
            h.word(u64::from(x.to_bits()));
        }
        h.finish((book.centroids.len() + book.weights.len() + book.cutoffs.len()) as u64)
    }

    /// `n` directions of `d` dimensions around `clusters` random ones, from `seed`.
    fn generated(n: usize, d: usize, clusters: usize, seed: u64) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        let mut uniform = || (rng.next_u64() >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0;
        let centers: Vec<f32> = (0..clusters * d).map(|_| uniform()).collect();
        let mut units = Vec::with_capacity(n * d);
        for i in 0..n {
            let c = &centers[(i * 7 % clusters) * d..(i * 7 % clusters + 1) * d];
            let mut v: Vec<f32> = c.iter().map(|x| x + 0.3 * uniform()).collect();
            normalize(&mut v);
            units.extend(v);
        }
        units
    }

    /// Trained codebooks stay the same bit for bit: a saved index's codes depend on them.
    #[test]
    fn trained_codebooks_are_fixed() {
        let cases: [(usize, usize, usize, usize, u8, u64); 5] = [
            // Sampled: more vectors than k-means sees.
            (6000, 16, 64, 12, 2, 0x67DC_719D_3577_3824),
            // All the vectors, with more centroids than clusters (empty cells).
            (900, 8, 100, 5, 4, 0x0AD7_B093_A985_32BA),
            // Fewer distinct vectors than centroids.
            (300, 4, 50, 3, 1, 0x0C80_D535_413C_D75E),
            // Lloyd rounds that leave cells empty.
            (400, 2, 100, 7, 2, 0xAA8D_243F_32C0_9E6B),
            // Odd dimension, eight bits.
            (2500, 13, 37, 9, 8, 0x1A2E_C8EC_589F_1B48),
        ];
        let mut got = Vec::new();
        for (n, d, count, clusters, bits, _) in cases {
            let mut units = generated(n, d, clusters, n as u64 ^ d as u64);
            if n == 300 {
                // Only ten distinct vectors.
                for i in 10..n {
                    units.copy_within((i % 10) * d..(i % 10 + 1) * d, i * d);
                }
            }
            got.push(codebook_hash(&Codebook::train(&units, d, count, bits, &|| Ok(())).unwrap()));
        }
        let want: Vec<u64> = cases.iter().map(|c| c.5).collect();
        assert_eq!(got.iter().map(|h| format!("{h:#018X}")).collect::<Vec<_>>(), want.iter().map(|h| format!("{h:#018X}")).collect::<Vec<_>>());
    }
}

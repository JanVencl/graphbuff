//! Exact k-nearest neighbours of every vector among the others.
//!
//! * [`similarity`] is that of the vector indexes, in [0, 1], higher meaning nearer: cosine
//!   `(1 + dot) / 2` over unit rows, Euclidean `1 / (1 + d²)`. The dot product or squared
//!   distance is [`vector_row_score`], summed in `f64` in dimension order, so the
//!   similarity of two rows is the same both ways, bit for bit.
//! * [`top_k`] gives each vector the `k` others of highest similarity, at least a cutoff:
//!   highest first, the lower index first on a tie.
//! * Every pair is scored. Where [`Kernels::vector_scores_of_rows`] can (in `f32`, on the
//!   CPU or a device), it scores batches of vectors against every row (the next batch
//!   while the neighbours of one are picked), and the rows that could be among a vector's
//!   neighbours within the scores' error bound are scored again exactly. Otherwise worker
//!   threads score exactly, one vector's scores at a time.
//! * The result does not depend on the kernels or the number of threads.

use graphbuff_core::{Kernels, Result, VectorPairScores, VectorRows, VectorSimilarity, vector_row_score};

/// One of a vector's neighbours.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Neighbour {
    /// The neighbour's row.
    pub index: u32,
    /// Its [`similarity`] to the vector.
    pub similarity: f64,
}

/// The neighbours of each vector, from [`top_k`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Neighbours {
    /// Where each vector's neighbours start in `list`, and one past the last vector's.
    offsets: Vec<usize>,
    list: Vec<Neighbour>,
}

impl Neighbours {
    /// The number of vectors.
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The neighbours of vector `i`, nearest first.
    pub fn of(&self, i: usize) -> &[Neighbour] {
        &self.list[self.offsets[i]..self.offsets[i + 1]]
    }

    /// Every vector's neighbours, in vector order.
    pub fn iter(&self) -> impl Iterator<Item = (usize, &[Neighbour])> {
        (0..self.len()).map(|i| (i, self.of(i)))
    }

    /// The number of (vector, neighbour) pairs.
    pub fn pairs(&self) -> usize {
        self.list.len()
    }
}

/// The similarity of two rows whose [`vector_row_score`] is `score`: cosine
/// `(1 + dot) / 2` (the dot product clamped to [-1, 1]), Euclidean `1 / (1 + d²)`.
pub fn similarity(score: f64, similarity: VectorSimilarity) -> f64 {
    match similarity {
        VectorSimilarity::Cosine => (1.0 + score.clamp(-1.0, 1.0)) / 2.0,
        VectorSimilarity::Euclidean => 1.0 / (1.0 + score.max(0.0)),
    }
}

/// For each of `rows` (unit length for cosine), the `k` other rows (at least 1) of highest
/// [`similarity`] at least `cutoff`, highest first, the lower index first on a tie; fewer
/// where fewer pass the cutoff.
///
/// Work is split over `threads` threads (at least 1). `interrupt` is called between
/// batches of vectors; its error ends the call.
pub fn top_k(
    kernels: &dyn Kernels,
    rows: &VectorRows,
    measure: VectorSimilarity,
    k: usize,
    cutoff: f64,
    threads: usize,
    interrupt: &dyn Fn() -> Result<()>,
) -> Result<Neighbours> {
    let n = rows.len();
    let mut out = Neighbours { offsets: vec![0], list: Vec::new() };
    if n == 0 {
        return Ok(out);
    }
    let search = Search { rows, measure, k: k.max(1), cutoff };
    let threads = threads.max(1);
    let mut push = |found: Vec<Vec<Neighbour>>| {
        for f in found {
            out.list.extend(f);
            out.offsets.push(out.list.len());
        }
    };
    // Where the kernels score a batch of vectors at once on a device: batches of about
    // 2^23 scores, the next scored while the neighbours of this one are picked.
    let per_call = ((1usize << 23) / n).clamp(1, n);
    if let Some(first) = kernels.vector_scores_of_rows(rows, 0..per_call, measure) {
        let mut scores = Some(first);
        for begin in (0..n).step_by(per_call) {
            interrupt()?;
            let end = (begin + per_call).min(n);
            let after = (end + per_call).min(n);
            let (found, next) = std::thread::scope(|scope| {
                let next = (end < n).then(|| scope.spawn(move || kernels.vector_scores_of_rows(rows, end..after, measure)));
                let found = match &scores {
                    Some(s) => parallel(begin..end, threads, |i| search.scored(i, s, (i - begin) * n)),
                    // The device stopped: the CPU.
                    None => parallel(begin..end, threads, |i| search.exact(i)),
                };
                (found, next.and_then(|h| h.join().expect("k-NN scoring thread panicked")))
            });
            push(found);
            scores = next;
        }
    } else {
        // Batches of about 2^24 values scored per thread between interrupt checks.
        let batch = ((1usize << 24) / rows.data().len()).max(1) * threads;
        for begin in (0..n).step_by(batch) {
            interrupt()?;
            let end = (begin + batch).min(n);
            push(parallel(begin..end, threads, |i| search.exact(i)));
        }
    }
    interrupt()?;
    Ok(out)
}

/// `f` of each of `range`, in order, split over `threads` threads.
fn parallel(range: std::ops::Range<usize>, threads: usize, f: impl Fn(usize) -> Vec<Neighbour> + Sync) -> Vec<Vec<Neighbour>> {
    let (start, end) = (range.start, range.end);
    if threads == 1 || end - start < 2 {
        return range.map(f).collect();
    }
    let per = (end - start).div_ceil(threads);
    let f = &f;
    std::thread::scope(|scope| {
        let handles: Vec<_> = (start..end)
            .step_by(per)
            .map(|from| scope.spawn(move || (from..(from + per).min(end)).map(f).collect::<Vec<_>>()))
            .collect();
        handles.into_iter().flat_map(|h| h.join().expect("k-NN thread panicked")).collect()
    })
}

/// One [`top_k`] call's settings.
struct Search<'a> {
    rows: &'a VectorRows,
    measure: VectorSimilarity,
    k: usize,
    cutoff: f64,
}

impl Search<'_> {
    fn row(&self, i: usize) -> &[f32] {
        let d = self.rows.dims();
        &self.rows.data()[i * d..(i + 1) * d]
    }

    /// Row `i` as a query.
    fn query(&self, i: usize) -> Vec<f64> {
        self.row(i).iter().map(|x| f64::from(*x)).collect()
    }

    /// The similarity of rows `i` and `j`, exact.
    fn similarity(&self, q: &[f64], j: u32) -> f64 {
        similarity(vector_row_score(self.row(j as usize), q, self.measure), self.measure)
    }

    /// The neighbours of vector `i`, scoring every row here.
    fn exact(&self, i: usize) -> Vec<Neighbour> {
        let q = self.query(i);
        let found = (0..self.rows.len() as u32).filter(|&j| j as usize != i).map(|j| (self.similarity(&q, j), j)).collect();
        self.pick(found)
    }

    /// The neighbours of vector `i` from its scores against every row, at `at` in `all`.
    fn scored(&self, i: usize, all: &VectorPairScores, at: usize) -> Vec<Neighbour> {
        let scores = &all.values[at..at + self.rows.len()];
        let q = self.query(i);
        let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        // How far a score here may be from the exact one, a little more for the rounding
        // of the exact `f64` sum (which is 2^29 times smaller).
        let e = all.error_bound(self.measure, self.rows.max_norm(), norm) * (1.0 + 1e-6);
        // Nearer is a higher key: the dot product, or minus the squared distance.
        let key = |s: f64| match self.measure {
            VectorSimilarity::Cosine => s,
            VectorSimilarity::Euclidean => -s,
        };
        // A row among the exact k nearest has an approximate key at least 2e below the
        // k-th approximate: k rows are at least that key less e exactly.
        let mut floor = f64::NEG_INFINITY;
        if scores.len() - 1 > self.k {
            let mut keys: Vec<f64> = scores.iter().enumerate().filter(|&(j, _)| j != i).map(|(_, &s)| key(f64::from(s))).collect();
            let (_, kth, _) = keys.select_nth_unstable_by(self.k - 1, |a, b| b.total_cmp(a));
            floor = *kth - 2.0 * e;
        }
        // A row at least the cutoff has an approximate key at most e below the cutoff's.
        if self.cutoff > 0.0 {
            let at_cutoff = match self.measure {
                VectorSimilarity::Cosine => 2.0 * self.cutoff - 1.0,
                VectorSimilarity::Euclidean => -(1.0 / self.cutoff - 1.0),
            };
            floor = floor.max(at_cutoff - e - 1e-9 * (1.0 + at_cutoff.abs()));
        }
        let found = scores
            .iter()
            .enumerate()
            .filter(|&(j, &s)| j != i && key(f64::from(s)) >= floor)
            .map(|(j, _)| (self.similarity(&q, j as u32), j as u32))
            .collect();
        self.pick(found)
    }

    /// The `k` nearest of `found` at least the cutoff, nearest first.
    fn pick(&self, mut found: Vec<(f64, u32)>) -> Vec<Neighbour> {
        found.retain(|c| c.0 >= self.cutoff);
        if found.len() > self.k {
            found.select_nth_unstable_by(self.k - 1, nearer);
            found.truncate(self.k);
        }
        found.sort_unstable_by(nearer);
        found.into_iter().map(|(similarity, index)| Neighbour { index, similarity }).collect()
    }
}

/// Higher similarity first, then the lower index.
fn nearer(a: &(f64, u32), b: &(f64, u32)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use graphbuff_core::CpuKernels;
    use graphbuff_core::rng::SplitMix64;

    fn run(rows: &VectorRows, measure: VectorSimilarity, k: usize, cutoff: f64) -> Neighbours {
        top_k(&CpuKernels::new(), rows, measure, k, cutoff, 2, &|| Ok(())).unwrap()
    }

    fn indexes(n: &Neighbours, i: usize) -> Vec<u32> {
        n.of(i).iter().map(|x| x.index).collect()
    }

    #[test]
    fn points_on_a_line() {
        let rows = VectorRows::new(1, vec![0.0, 1.0, 3.0, 7.0]);
        let n = run(&rows, VectorSimilarity::Euclidean, 2, 0.0);
        assert_eq!(n.len(), 4);
        assert_eq!([indexes(&n, 0), indexes(&n, 1), indexes(&n, 2), indexes(&n, 3)], [[1, 2], [0, 2], [1, 0], [2, 1]]);
        assert_eq!(n.of(0)[0].similarity, 0.5);
        assert_eq!(n.of(3)[0].similarity, 1.0 / 17.0);
        assert_eq!(n.pairs(), 8);
        // k above the others: every other row.
        let all = run(&rows, VectorSimilarity::Euclidean, 10, 0.0);
        assert_eq!(indexes(&all, 3), [2, 1, 0]);
        // Cutoff: at least 0.2, so d² at most 4.
        let near = run(&rows, VectorSimilarity::Euclidean, 10, 0.2);
        assert_eq!([indexes(&near, 0), indexes(&near, 1), indexes(&near, 2), indexes(&near, 3)], [vec![1], vec![0, 2], vec![1], vec![]]);
        assert!(run(&VectorRows::new(1, Vec::new()), VectorSimilarity::Euclidean, 3, 0.0).is_empty());
        assert_eq!(run(&VectorRows::new(1, vec![5.0]), VectorSimilarity::Euclidean, 3, 0.0).of(0), []);
    }

    #[test]
    fn ties_go_to_the_lower_index() {
        // 0 is as near to 1, 2, 3 and 4; duplicates of 0 at 5 and 6.
        let rows = VectorRows::new(2, vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0]);
        let n = run(&rows, VectorSimilarity::Euclidean, 4, 0.0);
        assert_eq!(indexes(&n, 0), [5, 6, 1, 2]);
        assert_eq!(indexes(&n, 5), [0, 6, 1, 2]);
        assert_eq!(indexes(&n, 3), [0, 5, 6, 2]);
        let cos = VectorRows::new(2, vec![1.0, 0.0, 0.0, 1.0, 0.0, -1.0, -1.0, 0.0]);
        let n = run(&cos, VectorSimilarity::Cosine, 3, 0.0);
        assert_eq!(n.of(0), [
            Neighbour { index: 1, similarity: 0.5 },
            Neighbour { index: 2, similarity: 0.5 },
            Neighbour { index: 3, similarity: 0.0 },
        ]);
        assert_eq!(indexes(&run(&cos, VectorSimilarity::Cosine, 3, 0.25), 0), [1, 2]);
    }

    /// Against sorting every pair, and the same on any number of threads.
    #[test]
    fn matches_a_full_sort_on_any_number_of_threads() {
        let mut rng = SplitMix64::new(11);
        let (n, d) = (700, 6);
        // Few distinct values, so that many pairs tie.
        let mut data: Vec<f32> = (0..n * d).map(|_| rng.below(5) as f32).collect();
        for measure in [VectorSimilarity::Euclidean, VectorSimilarity::Cosine] {
            if measure == VectorSimilarity::Cosine {
                data.chunks_exact_mut(d).for_each(|r| {
                    r[0] += 1.0;
                    crate::kmeans::normalize(r);
                });
            }
            let rows = VectorRows::new(d, data.clone());
            for (k, cutoff) in [(1, 0.0), (7, 0.0), (7, 0.3), (n + 5, 0.0)] {
                let one = top_k(&CpuKernels::with_threads(1), &rows, measure, k, cutoff, 1, &|| Ok(())).unwrap();
                for i in (0..n).step_by(37) {
                    let q: Vec<f64> = rows.data()[i * d..(i + 1) * d].iter().map(|x| f64::from(*x)).collect();
                    let mut all: Vec<(f64, u32)> = (0..n)
                        .filter(|&j| j != i)
                        .map(|j| (similarity(vector_row_score(&rows.data()[j * d..(j + 1) * d], &q, measure), measure), j as u32))
                        .filter(|c| c.0 >= cutoff)
                        .collect();
                    all.sort_by(nearer);
                    all.truncate(k);
                    let want: Vec<Neighbour> = all.into_iter().map(|(similarity, index)| Neighbour { index, similarity }).collect();
                    assert_eq!(one.of(i), want, "{measure:?}, k {k}, cutoff {cutoff}, vector {i}");
                }
                for threads in [2, 3, 8] {
                    let many = top_k(&CpuKernels::with_threads(threads), &rows, measure, k, cutoff, threads, &|| Ok(())).unwrap();
                    assert!(many == one, "{measure:?}, k {k}: {threads} threads");
                }
            }
        }
    }

    /// Rows far from the origin, in many dimensions, with near ties: the scores in `f32`
    /// pick the same neighbours as the exact ones.
    #[test]
    fn matches_a_full_sort_far_from_the_origin() {
        let mut rng = SplitMix64::new(17);
        let (n, d) = (300, 96);
        let mut data: Vec<f32> = (0..n * d).map(|_| 500.0 + (rng.below(1000) as f32) / 997.0).collect();
        // Rows differing in one value by a little: their distances to the others nearly tie.
        for i in (0..n).step_by(10) {
            let (src, dst) = (i * d, (i + 1) * d);
            data.copy_within(src..src + d, dst);
            data[dst + 3] += 1e-3;
        }
        let rows = VectorRows::new(d, data.clone());
        for measure in [VectorSimilarity::Euclidean, VectorSimilarity::Cosine] {
            let rows = if measure == VectorSimilarity::Cosine {
                let mut unit = data.clone();
                unit.chunks_exact_mut(d).for_each(|r| {
                    crate::kmeans::normalize(r);
                });
                VectorRows::new(d, unit)
            } else {
                rows.clone()
            };
            for (k, cutoff) in [(1, 0.0), (6, 0.0), (6, 0.03), (6, 0.9999)] {
                let got = run(&rows, measure, k, cutoff);
                for i in 0..n {
                    let q: Vec<f64> = rows.data()[i * d..(i + 1) * d].iter().map(|x| f64::from(*x)).collect();
                    let mut all: Vec<(f64, u32)> = (0..n)
                        .filter(|&j| j != i)
                        .map(|j| (similarity(vector_row_score(&rows.data()[j * d..(j + 1) * d], &q, measure), measure), j as u32))
                        .filter(|c| c.0 >= cutoff)
                        .collect();
                    all.sort_by(nearer);
                    all.truncate(k);
                    let want: Vec<Neighbour> = all.into_iter().map(|(similarity, index)| Neighbour { index, similarity }).collect();
                    assert_eq!(got.of(i), want, "{measure:?}, k {k}, cutoff {cutoff}, vector {i}");
                }
            }
        }
    }

    #[test]
    fn similarities_are_symmetric() {
        let mut rng = SplitMix64::new(3);
        let d = 9;
        let data: Vec<f32> = (0..40 * d).map(|_| (rng.next_u64() >> 40) as f32 / 1e4 - 800.0).collect();
        let rows = VectorRows::new(d, data);
        let n = run(&rows, VectorSimilarity::Euclidean, 40, 0.0);
        for (i, found) in n.iter() {
            for nb in found {
                let back = n.of(nb.index as usize).iter().find(|x| x.index as usize == i).unwrap();
                assert_eq!(back.similarity.to_bits(), nb.similarity.to_bits());
            }
        }
    }

    #[test]
    fn interrupts_end_the_call() {
        let rows = VectorRows::new(1, vec![0.0, 1.0]);
        let e = top_k(&CpuKernels::new(), &rows, VectorSimilarity::Euclidean, 1, 0.0, 1, &|| {
            Err(graphbuff_core::Error::Runtime("stop".into()))
        });
        assert!(e.is_err());
    }
}

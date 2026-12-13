//! `graphbuff_ann::hdbscan::clusters` against a brute-force HDBSCAN, and on any number of
//! threads.

use graphbuff_ann::hdbscan::clusters;
use graphbuff_core::rng::SplitMix64;
use graphbuff_core::{CpuKernels, VectorRows, VectorSimilarity};

fn run(rows: &VectorRows, measure: VectorSimilarity, samples: usize, min_size: usize, threads: usize) -> Vec<Option<u32>> {
    clusters(&CpuKernels::new(), rows, measure, samples, min_size, threads, &|| Ok(())).unwrap()
}

/// A brute-force HDBSCAN over the full mutual-reachability matrix: each cluster splits
/// into the components of its rows below its largest spanning-tree edge.
struct Reference {
    mr: Vec<Vec<f64>>,
    min_size: usize,
}

/// A cluster of the reference's condensed tree.
struct Node {
    rows: Vec<usize>,
    stability: f64,
    /// Rows that fell out of this cluster.
    fell: Vec<usize>,
    kids: Vec<Node>,
}

impl Reference {
    fn new(data: &[f32], d: usize, measure: VectorSimilarity, samples: usize, min_size: usize) -> Reference {
        let n = data.len() / d;
        let v = |i: usize| &data[i * d..(i + 1) * d];
        let dist = |a: usize, b: usize| -> f64 {
            match measure {
                VectorSimilarity::Euclidean => {
                    v(a).iter().zip(v(b)).map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2)).sum::<f64>().sqrt()
                }
                VectorSimilarity::Cosine => {
                    (1.0 - v(a).iter().zip(v(b)).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum::<f64>()).clamp(0.0, 2.0)
                }
            }
        };
        let core: Vec<f64> = (0..n)
            .map(|i| {
                let mut others: Vec<f64> = (0..n).filter(|&j| j != i).map(|j| dist(i, j)).collect();
                others.sort_by(f64::total_cmp);
                others.get(samples.min(others.len()).wrapping_sub(1)).copied().unwrap_or(0.0)
            })
            .collect();
        let mr = (0..n).map(|i| (0..n).map(|j| dist(i, j).max(core[i]).max(core[j])).collect()).collect();
        Reference { mr, min_size }
    }

    /// The largest edge of a minimum spanning tree of `rows`.
    fn bottleneck(&self, rows: &[usize]) -> f64 {
        let mut best: Vec<f64> = rows.iter().map(|&r| self.mr[rows[0]][r]).collect();
        let mut done = vec![false; rows.len()];
        done[0] = true;
        let mut top = 0.0f64;
        for _ in 1..rows.len() {
            let k = (0..rows.len()).filter(|&k| !done[k]).min_by(|&a, &b| best[a].total_cmp(&best[b])).unwrap();
            done[k] = true;
            top = top.max(best[k]);
            for j in 0..rows.len() {
                best[j] = best[j].min(self.mr[rows[k]][rows[j]]);
            }
        }
        top
    }

    /// The components of `rows` with edges below `below`, by smallest row.
    fn components(&self, rows: &[usize], below: f64) -> Vec<Vec<usize>> {
        let mut seen = vec![false; rows.len()];
        let mut out = Vec::new();
        for s in 0..rows.len() {
            if seen[s] {
                continue;
            }
            seen[s] = true;
            let mut part = vec![s];
            let mut i = 0;
            while i < part.len() {
                let a = part[i];
                for b in 0..rows.len() {
                    if !seen[b] && self.mr[rows[a]][rows[b]] < below {
                        seen[b] = true;
                        part.push(b);
                    }
                }
                i += 1;
            }
            let mut part: Vec<usize> = part.into_iter().map(|k| rows[k]).collect();
            part.sort_unstable();
            out.push(part);
        }
        out.sort();
        out
    }

    fn condense(&self, rows: Vec<usize>, birth: f64) -> Node {
        let mut node = Node { rows: rows.clone(), stability: 0.0, fell: Vec::new(), kids: Vec::new() };
        let mut current = rows;
        loop {
            if current.len() < 2 {
                // One row left: it leaves at λ = ∞ (it is at distance 0 from itself).
                node.stability += current.len() as f64 * f64::INFINITY;
                node.fell.extend(current);
                return node;
            }
            let delta = self.bottleneck(&current);
            let l = if delta > 0.0 { 1.0 / delta } else { f64::INFINITY };
            let parts = self.components(&current, delta);
            let (big, small): (Vec<_>, Vec<_>) = parts.into_iter().partition(|p| p.len() >= self.min_size);
            let leaving: usize = small.iter().map(Vec::len).sum::<usize>() + if big.len() >= 2 { big.iter().map(Vec::len).sum() } else { 0 };
            if leaving > 0 {
                node.stability += leaving as f64 * (l - birth);
            }
            node.fell.extend(small.into_iter().flatten());
            match big.len() {
                0 => return node,
                1 => current = big.into_iter().next().unwrap(),
                _ => {
                    node.kids = big.into_iter().map(|p| self.condense(p, l)).collect();
                    return node;
                }
            }
        }
    }

    fn labels(&self) -> Vec<Option<u32>> {
        let n = self.mr.len();
        let mut out = vec![None; n];
        if n < self.min_size {
            return out;
        }
        let root = self.condense((0..n).collect(), 0.0);
        // Excess of mass: the chosen clusters under `node`, and their stability.
        fn choose(node: &Node) -> (f64, Vec<&Node>) {
            if node.kids.is_empty() {
                return (node.stability, vec![node]);
            }
            let mut sum = 0.0;
            let mut chosen = Vec::new();
            for k in &node.kids {
                let (s, c) = choose(k);
                sum += s;
                chosen.extend(c);
            }
            if sum > node.stability { (sum, chosen) } else { (node.stability, vec![node]) }
        }
        for c in choose(&root).1 {
            let label = c.rows[0] as u32;
            for &r in &c.rows {
                out[r] = Some(label);
            }
        }
        out
    }
}

/// Labels as cluster numbers in a readable form: noise `-1`, else the smallest row.
fn ids(labels: &[Option<u32>]) -> Vec<i64> {
    labels.iter().map(|l| l.map_or(-1, i64::from)).collect()
}

#[test]
fn matches_the_reference_on_random_vectors() {
    let mut rng = SplitMix64::new(5);
    for case in 0..60 {
        let n = 8 + rng.below(50) as usize;
        let d = 1 + rng.below(3) as usize;
        let measure = if case % 3 == 2 { VectorSimilarity::Cosine } else { VectorSimilarity::Euclidean };
        // Some fixtures on a small grid, so that many distances tie; the others in blobs.
        let grid = case % 2 == 0;
        let centres: Vec<f32> = (0..3 * d).map(|_| rng.below(40) as f32).collect();
        let mut data: Vec<f32> = (0..n)
            .flat_map(|i| {
                let c = i % 3;
                let centres = &centres;
                (0..d).map(move |k| (c, k)).collect::<Vec<_>>().into_iter().map(move |(c, k)| centres[c * d + k])
            })
            .collect();
        for x in &mut data {
            *x += if grid { rng.below(4) as f32 } else { (rng.below(1 << 20) as f32) / (1 << 18) as f32 };
        }
        if measure == VectorSimilarity::Cosine {
            for r in data.chunks_exact_mut(d) {
                r[0] += 1.0;
                graphbuff_ann::kmeans::normalize(r);
            }
        }
        let rows = VectorRows::new(d, data.clone());
        let samples = 1 + rng.below(6) as usize;
        let min_size = 2 + rng.below(6) as usize;
        let want = Reference::new(&data, d, measure, samples, min_size).labels();
        let got = run(&rows, measure, samples, min_size, 2);
        assert_eq!(ids(&got), ids(&want), "case {case}: n {n}, d {d}, samples {samples}, min size {min_size}, {measure:?}");
    }
}

#[test]
fn the_same_on_any_number_of_threads() {
    let mut rng = SplitMix64::new(9);
    let (n, d) = (600, 4);
    let data: Vec<f32> = (0..n * d).map(|i| ((i / d) % 5) as f32 * 8.0 + rng.below(1000) as f32 / 250.0).collect();
    let rows = VectorRows::new(d, data);
    let one = run(&rows, VectorSimilarity::Euclidean, 10, 5, 1);
    assert!(one.iter().any(Option::is_some));
    for threads in [2, 3, 8] {
        assert_eq!(run(&rows, VectorSimilarity::Euclidean, 10, 5, threads), one, "{threads} threads");
    }
}

#[test]
fn blobs_noise_and_small_inputs() {
    // Two blobs of six on a line, and a far point.
    let mut data: Vec<f32> = Vec::new();
    data.extend((0..6).map(|i| i as f32 * 0.1));
    data.extend((0..6).map(|i| 10.0 + i as f32 * 0.1));
    data.push(100.0);
    let rows = VectorRows::new(1, data);
    let got = ids(&run(&rows, VectorSimilarity::Euclidean, 2, 3, 2));
    assert_eq!(got, [0, 0, 0, 0, 0, 0, 6, 6, 6, 6, 6, 6, -1]);
    // Too few rows for a cluster: all noise.
    assert_eq!(ids(&run(&VectorRows::new(1, vec![0.0, 1.0]), VectorSimilarity::Euclidean, 1, 3, 1)), [-1, -1]);
    assert!(run(&VectorRows::new(1, Vec::new()), VectorSimilarity::Euclidean, 1, 2, 1).is_empty());
    // Duplicates: distance 0, λ infinite; still two clusters.
    let dup = VectorRows::new(1, vec![0.0, 0.0, 0.0, 0.0, 5.0, 5.0, 5.0, 5.0]);
    assert_eq!(ids(&run(&dup, VectorSimilarity::Euclidean, 2, 2, 3)), [0, 0, 0, 0, 4, 4, 4, 4]);
    // One blob: the root cluster, no noise.
    let blob = VectorRows::new(1, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
    assert_eq!(ids(&run(&blob, VectorSimilarity::Euclidean, 1, 5, 1)), [0; 5]);
}

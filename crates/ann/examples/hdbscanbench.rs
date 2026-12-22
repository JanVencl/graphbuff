//! HDBSCAN timing on Gaussian blobs: `cargo run --release -p graphbuff-ann --example hdbscanbench -- N DIMS [cosine]`.
//! Prints the time of one batch of pair scores, of the k-NN, and of the whole call, with a
//! checksum of the labels to compare builds.

use std::time::Instant;

use graphbuff_ann::{hdbscan, knn};
use graphbuff_core::rng::SplitMix64;
use graphbuff_core::{CpuKernels, VectorRows, VectorSimilarity};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let n: usize = args.first().map_or(20_000, |a| a.parse().unwrap());
    let d: usize = args.get(1).map_or(384, |a| a.parse().unwrap());
    let measure = if args.get(2).is_some_and(|a| a == "cosine") { VectorSimilarity::Cosine } else { VectorSimilarity::Euclidean };
    let mut rng = SplitMix64::new(7);
    let mut unit = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
    let blobs = 20;
    let centres: Vec<f32> = (0..blobs * d).map(|_| (unit() * 10.0) as f32).collect();
    let mut data = Vec::with_capacity(n * d);
    for i in 0..n {
        let c = i % blobs;
        for j in 0..d {
            // Box-Muller.
            let g = (-2.0 * unit().max(1e-12).ln()).sqrt() * (std::f64::consts::TAU * unit()).cos();
            data.push(centres[c * d + j] + g as f32);
        }
        if measure == VectorSimilarity::Cosine {
            let row = &mut data[i * d..];
            let norm = row.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt() as f32;
            row.iter_mut().for_each(|x| *x /= norm);
        }
    }
    let rows = VectorRows::new(d, data);
    let k = CpuKernels::new();
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    use graphbuff_core::Kernels;
    let t = Instant::now();
    let q = (1usize << 23) / n;
    let pairs = k.vector_scores_of_rows(&rows, 0..q, measure).map(|p| p.values.len());
    println!("pair scores {pairs:?} of {q} queries in {} ms ({:.1} ns per pair)", t.elapsed().as_millis(), t.elapsed().as_nanos() as f64 / (q * n) as f64);
    let t = Instant::now();
    knn::top_k(&k, &rows, measure, 10, 0.0, threads, &|| Ok(())).unwrap();
    let knn_ms = t.elapsed().as_millis();
    let t = Instant::now();
    let labels = hdbscan::clusters(&k, &rows, measure, 10, 5, threads, &|| Ok(())).unwrap();
    let all_ms = t.elapsed().as_millis();
    let clusters = labels.iter().flatten().collect::<std::collections::BTreeSet<_>>().len();
    let noise = labels.iter().filter(|l| l.is_none()).count();
    let checksum = labels.iter().enumerate().fold(0u64, |h, (i, l)| h.wrapping_mul(31).wrapping_add(l.map_or(u64::MAX, u64::from) ^ i as u64));
    println!("n {n} dims {d} {measure:?} threads {threads}: k-NN {knn_ms} ms, clusters() {all_ms} ms (spanning tree and rest ~{} ms); {clusters} clusters, {noise} noise, checksum {checksum:x}", all_ms.saturating_sub(knn_ms));
}

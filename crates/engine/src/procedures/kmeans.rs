//! `algo.kmeans`: k-means clustering of nodes by a vector property, with Lloyd's method
//! from [`graphbuff_ann::kmeans`].
//!
//! * Vectors are read in node-id order, from a dense vector index that keeps them where one
//!   covers the label and property with the same similarity, else from the property; both
//!   give the same `f32` rows.
//! * One [`Kernels::kmeans_assign`](graphbuff_core::Kernels::kmeans_assign) call per Lloyd
//!   iteration, with an interrupt check between calls.
//! * Of several restarts, the run with the smallest total distance to centroids wins; the
//!   first on a tie.
//! * `silhouette` is exact: O(n²) distances, with interrupt checks between batches of nodes.

use graphbuff_ann::kmeans::{self, Empty, KMeans, Metric, Sampler};
use graphbuff_core::rng::SplitMix64;
use graphbuff_core::{Csr, Error, Result, Value, VectorSimilarity};

use super::modes::{self, NodeOutput};
use super::{AlgoConfig, ProcedureContext, ProcedureType, community_ids};
use crate::vector::{NodeRows, row_of};

const NAME: &str = "algo.kmeans";

/// The checked settings of a call.
struct Settings {
    key: String,
    k: usize,
    max_iterations: u32,
    delta: f64,
    restarts: u32,
    sampler: Sampler,
    /// The seed centroids as numbers, `k` of them.
    seeds: Option<Vec<Vec<f64>>>,
    similarity: VectorSimilarity,
    silhouette: bool,
    random_seed: u64,
    consecutive: bool,
}

fn bad<T>(m: String) -> Result<T> {
    Err(Error::Semantic(format!("{NAME}: {m}")))
}

fn settings(cfg: &AlgoConfig) -> Result<Settings> {
    let Some(key) = cfg.get("nodeProperty").as_str() else { return bad("`nodeProperty` is required".into()) };
    let (k, iterations, delta) = (cfg.int("k"), cfg.int("maxIterations"), cfg.float("deltaThreshold"));
    let (restarts, random_seed) = (cfg.int("numberOfRestarts"), cfg.int("randomSeed"));
    if k < 1 {
        return bad(format!("`k` must be at least 1, not {k}"));
    }
    if iterations < 1 {
        return bad(format!("`maxIterations` must be at least 1, not {iterations}"));
    }
    if !(0.0..=1.0).contains(&delta) {
        return bad(format!("`deltaThreshold` must be from 0 to 1, not {delta}"));
    }
    if restarts < 1 {
        return bad(format!("`numberOfRestarts` must be at least 1, not {restarts}"));
    }
    if random_seed < 0 {
        return bad(format!("`randomSeed` must be at least 0, not {random_seed}"));
    }
    let sampler = match cfg.get("initialSampler").as_str().map(str::to_ascii_lowercase).as_deref() {
        None | Some("uniform") => Sampler::Uniform,
        Some("kmeans++") => Sampler::KMeansPlusPlus,
        Some(_) => {
            let given = cfg.get("initialSampler").as_str().unwrap_or_default();
            return bad(format!("`initialSampler` must be 'uniform' or 'kmeans++', not '{given}'"));
        }
    };
    let similarity = match cfg.get("similarity").as_str().map(str::to_ascii_uppercase).as_deref() {
        Some("EUCLIDEAN") => VectorSimilarity::Euclidean,
        Some("COSINE") => VectorSimilarity::Cosine,
        _ => {
            let given = cfg.get("similarity").as_str().unwrap_or_default();
            return bad(format!("`similarity` must be 'EUCLIDEAN' or 'COSINE', not '{given}'"));
        }
    };
    let seeds = match cfg.get("seedCentroids") {
        Value::List(items) => {
            if restarts > 1 {
                return bad("`seedCentroids` cannot be combined with `numberOfRestarts` above 1".into());
            }
            if !cfg.get("initialSampler").is_null() {
                return bad("`seedCentroids` cannot be combined with `initialSampler`".into());
            }
            if items.len() as i64 != k {
                return bad(format!("`seedCentroids` must hold k = {k} lists, not {}", items.len()));
            }
            let mut seeds = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                let what = format!("`seedCentroids` entry {i}");
                match numbers(item) {
                    Ok(v) => seeds.push(v),
                    Err(problem) => return bad(format!("{what} {problem}")),
                }
            }
            Some(seeds)
        }
        _ => None,
    };
    Ok(Settings {
        key: key.to_string(),
        k: usize::try_from(k).unwrap_or(usize::MAX),
        max_iterations: iterations.min(i64::from(u32::MAX)) as u32,
        delta,
        restarts: restarts.min(i64::from(u32::MAX)) as u32,
        sampler,
        seeds,
        similarity,
        silhouette: cfg.flag("computeSilhouette"),
        random_seed: random_seed as u64,
        consecutive: cfg.flag("consecutiveIds"),
    })
}

/// `value` as a vector: a non-empty list of finite numbers; else what is wrong with it.
fn numbers(value: &Value) -> std::result::Result<Vec<f64>, String> {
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

/// What is wrong with `row` (from [`row_of`]) as a vector of `similarity`, if anything.
fn row_problem(row: &[f32], similarity: VectorSimilarity) -> Option<&'static str> {
    if row.iter().any(|x| !x.is_finite()) {
        return Some("holds a number outside the range of 32-bit floats");
    }
    if similarity == VectorSimilarity::Cosine && row.iter().all(|x| *x == 0.0) {
        return Some("cannot be scaled to unit length for COSINE");
    }
    None
}

/// The vectors of the nodes of `csr` in node order, `d` each, and `d`.
fn read_vectors(ctx: &ProcedureContext<'_>, cfg: &AlgoConfig, s: &Settings, csr: &Csr) -> Result<(Vec<f32>, usize)> {
    let key = &s.key;
    let indexed = NodeRows::find(ctx, &cfg.labels, key, s.similarity)?;
    let fail = |node: u64, problem: &str| Err(Error::Type(format!("{NAME}: `{key}` of node {node} {problem}")));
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
                if s.similarity == VectorSimilarity::Cosine && v.iter().all(|x| *x == 0.0) {
                    return fail(node.0, "is all zeros, which has no direction for COSINE");
                }
                owned = row_of(&v, s.similarity);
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
        if let Some(problem) = row_problem(row, s.similarity) {
            return fail(node.0, problem);
        }
        out.extend_from_slice(row);
    }
    Ok((out, first.map_or(0, |(_, d)| d)))
}

/// The distance `distanceFromCentroid` and `silhouette` report: Euclidean, or `1 - cos`
/// between unit vectors (in `f64`, from 0 to 2).
fn distance(metric: Metric, a: &[f32], b: &[f32]) -> f64 {
    match metric {
        Metric::Euclidean => metric.distance(a, b).sqrt(),
        Metric::Cosine => (1.0 - a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum::<f64>()).clamp(0.0, 2.0),
    }
}

/// One k-means run's result.
struct Run {
    /// Per node, its centroid.
    cluster: Vec<u32>,
    centroids: Vec<f32>,
    /// Per node, [`distance`] to its centroid.
    distance: Vec<f64>,
    /// Their sum, in node order.
    total: f64,
}

/// The k-means runs of `s` over `vectors` (`d` each, unit length for cosine): the best.
fn cluster(ctx: &ProcedureContext<'_>, s: &Settings, vectors: &[f32], d: usize) -> Result<Run> {
    let n = vectors.len() / d;
    let metric = match s.similarity {
        VectorSimilarity::Euclidean => Metric::Euclidean,
        VectorSimilarity::Cosine => Metric::Cosine,
    };
    let seeds: Option<Vec<f32>> = match &s.seeds {
        Some(seeds) => {
            let mut flat = Vec::with_capacity(seeds.len() * d);
            for (i, v) in seeds.iter().enumerate() {
                if v.len() != d {
                    return bad(format!("`seedCentroids` entry {i} has {} dimensions, but the vectors have {d}", v.len()));
                }
                if metric == Metric::Cosine && v.iter().all(|x| *x == 0.0) {
                    return bad(format!("`seedCentroids` entry {i} is all zeros, which has no direction for COSINE"));
                }
                let row = row_of(v, s.similarity);
                if let Some(problem) = row_problem(&row, s.similarity) {
                    return bad(format!("`seedCentroids` entry {i} {problem}"));
                }
                flat.extend(row);
            }
            Some(flat)
        }
        None => None,
    };
    let kernels = ctx.kernels();
    let interrupt = || ctx.check_interrupt();
    let mut rng = SplitMix64::new(s.random_seed);
    let mut best: Option<Run> = None;
    for _ in 0..s.restarts {
        ctx.check_interrupt()?;
        let start = match &seeds {
            Some(seeds) => seeds.clone(),
            None => kmeans::seed(&*kernels, vectors, d, s.k, metric, s.sampler, &mut rng, &interrupt)?,
        };
        let mut lloyd = KMeans::new(vectors, d, metric, Empty::Farthest, start);
        for _ in 0..s.max_iterations {
            ctx.check_interrupt()?;
            let changed = lloyd.step(&*kernels, &mut rng);
            if changed as f64 / n as f64 <= s.delta {
                break;
            }
        }
        ctx.check_interrupt()?;
        let centroids = lloyd.centroids().to_vec();
        let cluster = lloyd.clusters().to_vec();
        let dist: Vec<f64> = vectors
            .chunks_exact(d)
            .zip(&cluster)
            .map(|(v, &c)| distance(metric, &centroids[c as usize * d..(c as usize + 1) * d], v))
            .collect();
        let total = dist.iter().sum();
        if best.as_ref().is_none_or(|b| total < b.total) {
            best = Some(Run { cluster, centroids, distance: dist, total });
        }
    }
    Ok(best.expect("at least one restart"))
}

/// The exact silhouette of each vector under `cluster` (`count` clusters): `(b - a) /
/// max(a, b)`, with `a` the mean [`distance`] to the others of its cluster and `b` the
/// smallest mean distance to another cluster's vectors; 0 for a vector alone in its
/// cluster, with no other cluster, or where `a` and `b` are both 0. Each vector's sums run
/// in vector order, so the result does not depend on the threads.
fn silhouettes(
    ctx: &ProcedureContext<'_>,
    metric: Metric,
    vectors: &[f32],
    d: usize,
    cluster: &[u32],
    count: usize,
) -> Result<Vec<f64>> {
    let n = cluster.len();
    let mut sizes = vec![0usize; count];
    for &c in cluster {
        sizes[c as usize] += 1;
    }
    let one = |i: usize| -> f64 {
        let own = cluster[i] as usize;
        if sizes[own] < 2 {
            return 0.0;
        }
        let v = &vectors[i * d..(i + 1) * d];
        let mut sums = vec![0f64; count];
        for (j, (w, &c)) in vectors.chunks_exact(d).zip(cluster).enumerate() {
            if j != i {
                sums[c as usize] += distance(metric, v, w);
            }
        }
        let a = sums[own] / (sizes[own] - 1) as f64;
        let b = (0..count).filter(|&c| c != own && sizes[c] > 0).map(|c| sums[c] / sizes[c] as f64).reduce(f64::min);
        match b {
            Some(b) if a.max(b) > 0.0 => (b - a) / a.max(b),
            _ => 0.0,
        }
    };
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    // Batches of about 2^24 distances between interrupt checks, split over the threads.
    let batch = ((1usize << 24) / (n * d).max(1)).max(1) * threads;
    let mut out = Vec::with_capacity(n);
    for start in (0..n).step_by(batch) {
        ctx.check_interrupt()?;
        let end = (start + batch).min(n);
        if threads <= 1 || end - start < 2 {
            out.extend((start..end).map(one));
            continue;
        }
        let per = (end - start).div_ceil(threads);
        let one = &one;
        let parts: Vec<Vec<f64>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (start..end)
                .step_by(per)
                .map(|from| scope.spawn(move || (from..(from + per).min(end)).map(one).collect::<Vec<f64>>()))
                .collect();
            handles.into_iter().map(|h| h.join().expect("silhouette thread panicked")).collect()
        });
        out.extend(parts.into_iter().flatten());
    }
    Ok(out)
}

pub(super) fn algo_kmeans(ctx: &ProcedureContext<'_>, config: &Value) -> Result<NodeOutput> {
    let cfg = AlgoConfig::parse_nodes(
        NAME,
        config,
        &[
            ("nodeProperty", ProcedureType::String, Value::Null),
            ("k", ProcedureType::Integer, Value::Int(10)),
            ("maxIterations", ProcedureType::Integer, Value::Int(10)),
            ("deltaThreshold", ProcedureType::Float, Value::Float(0.05)),
            ("numberOfRestarts", ProcedureType::Integer, Value::Int(1)),
            ("initialSampler", ProcedureType::String, Value::Null),
            ("seedCentroids", ProcedureType::List, Value::Null),
            ("similarity", ProcedureType::String, Value::String("EUCLIDEAN".into())),
            ("computeSilhouette", ProcedureType::Boolean, Value::Bool(false)),
            ("randomSeed", ProcedureType::Integer, Value::Int(0)),
            ("consecutiveIds", ProcedureType::Boolean, Value::Bool(false)),
        ],
    )?;
    let s = settings(&cfg)?;
    let csr = ctx.subgraph(&cfg.labels)?;
    ctx.check_interrupt()?;
    let (vectors, d) = read_vectors(ctx, &cfg, &s, &csr)?;
    ctx.check_interrupt()?;
    let n = csr.node_count();
    let (run, silhouette) = if n == 0 {
        (Run { cluster: Vec::new(), centroids: Vec::new(), distance: Vec::new(), total: 0.0 }, None)
    } else {
        let run = cluster(ctx, &s, &vectors, d)?;
        let metric = if s.similarity == VectorSimilarity::Cosine { Metric::Cosine } else { Metric::Euclidean };
        let count = run.centroids.len() / d;
        let silhouette =
            if s.silhouette { Some(silhouettes(ctx, metric, &vectors, d, &run.cluster, count)?) } else { None };
        (run, silhouette)
    };
    // Each cluster stands for its first node, so ids follow the smallest node id.
    let mut first: Vec<Option<u32>> = vec![None; run.centroids.len() / d.max(1)];
    let community: Vec<u32> =
        run.cluster.iter().enumerate().map(|(i, &c)| *first[c as usize].get_or_insert(i as u32)).collect();
    let ids = community_ids(&csr, &community, s.consecutive);
    let rows = csr
        .nodes()
        .iter()
        .enumerate()
        .map(|(i, node)| {
            vec![
                Value::Node(*node),
                Value::Int(ids[i]),
                Value::Float(run.distance[i]),
                silhouette.as_ref().map_or(Value::Null, |s| Value::Float(s[i])),
            ]
        })
        .collect();
    let summary = move || {
        let (_, distribution) = modes::size_distribution(&ids);
        // The centroids of the clusters with nodes, in the order of their ids.
        let mut order: Vec<(u32, usize)> =
            first.iter().enumerate().filter_map(|(c, f)| f.map(|f| (f, c))).collect();
        order.sort_unstable();
        let centroids = order
            .iter()
            .map(|&(_, c)| Value::list(run.centroids[c * d..(c + 1) * d].iter().map(|x| Value::Float(f64::from(*x))).collect()))
            .collect();
        let average = |values: &[f64]| {
            if values.is_empty() {
                return Value::Null;
            }
            let mut sorted = values.to_vec();
            sorted.sort_unstable_by(f64::total_cmp);
            Value::Float(modes::mean(&sorted))
        };
        vec![
            distribution,
            Value::list(centroids),
            average(&run.distance),
            silhouette.as_deref().map_or(Value::Null, average),
        ]
    };
    Ok(NodeOutput::new(rows, summary))
}

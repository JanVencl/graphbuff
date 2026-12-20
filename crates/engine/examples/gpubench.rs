//! GPU kernel benchmark: the same kernels and Cypher queries on [`CpuKernels`] (every core)
//! and on [`WgpuKernels`], with results checked equal.
//!
//! * Graph (in memory): `--people` `(:P {id, v})` nodes, each with 10 `:FOLLOWS` skewed
//!   towards low ids and 3 `:LIKES` to uniformly chosen people, as in `csrbench`; `v` is a
//!   point for `algo.kmeans`.
//! * The default of one million people makes 13 million relationships.
//! * The undirected kernels (colouring, core values, label propagation) run on the
//!   undirected view of every type; k-means assignment on one random 16-dimensional
//!   vector per person, with 32 centroids; k-NN on the first 20,000 of those vectors,
//!   HDBSCAN on the first 5,000.
//!
//! ```text
//! cargo run --release -p graphbuff --features gpu --example gpubench
//! cargo run --release -p graphbuff --features gpu --example gpubench -- --people 200000 --reps 5
//! ```

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use graphbuff::{
    CpuKernels, Database, Direction, GraphStore, Hop, KMeansMetric, KernelMode, Kernels, MemoryGraph, NodeId, Result,
    UndirectedGraph, Value, WgpuKernels, color_classes,
};
use graphbuff_core::{VectorRows, VectorSimilarity};

const FOLLOWS: usize = 10;
const LIKES: usize = 3;

fn main() -> Result<()> {
    let (people, reps) = parse_args();
    let gpu = Arc::new(WgpuKernels::new()?);
    let cpu = Arc::new(CpuKernels::new());
    println!("GPU: {} (64-bit floats: {}); CPU: {} threads", gpu.adapter(), gpu.has_f64(), cpu.threads());

    let mut store = MemoryGraph::new();
    let t = Instant::now();
    load(&mut store, people)?;
    let db = Database::with_store(store);
    let csr = db.csr()?;
    println!(
        "graph: {} nodes, {} relationships (load {:.1?}), median of {reps}\n",
        csr.node_count(),
        csr.relationship_count(),
        t.elapsed()
    );
    let n = csr.node_count();
    let all = csr.type_ids(&[]);
    let follows = csr.type_ids(&["FOLLOWS".to_string()]);
    let backends: [(&str, Arc<dyn Kernels>); 2] = [("cpu", cpu.clone()), ("gpu", gpu.clone())];

    println!("  {:<40} {:>10} {:>10} {:>8}", "kernel", "cpu ms", "gpu ms", "speedup");
    let row = |name: &str, f: &dyn Fn(&dyn Kernels) -> Result<String>| -> Result<()> {
        // The first GPU call copies the export's layouts to the device: untimed.
        let mut outs = Vec::new();
        for (_, k) in &backends {
            outs.push(f(&**k)?);
        }
        assert_eq!(outs[0], outs[1], "{name}: CPU and GPU disagree");
        let mut times = Vec::new();
        for (_, k) in &backends {
            times.push(median(reps, || {
                let t = Instant::now();
                f(&**k)?;
                Ok(t.elapsed())
            })?);
        }
        println!(
            "  {:<40} {:>10.1} {:>10.1} {:>7.1}x",
            name,
            ms(times[0]),
            ms(times[1]),
            times[0].as_secs_f64() / times[1].as_secs_f64()
        );
        Ok(())
    };
    // Walk counts from every node, all hops in one `walk` call (on the GPU, the counts stay
    // on the device between hops).
    let walks = |k: &dyn Kernels, hops: usize, dir: Direction, types: &[u32]| -> Result<String> {
        let hops = vec![Hop { dir, types, mask: None }; hops];
        Ok(k.walk(&csr, &vec![1u64; n], &hops)?.iter().sum::<u64>().to_string())
    };
    row("1-hop walk, FOLLOWS out", &|k| walks(k, 1, Direction::Outgoing, &follows))?;
    row("2-hop walks, FOLLOWS out", &|k| walks(k, 2, Direction::Outgoing, &follows))?;
    row("3-hop walks, FOLLOWS out", &|k| walks(k, 3, Direction::Outgoing, &follows))?;
    row("3-hop walks, all types both ways", &|k| walks(k, 3, Direction::Both, &all))?;
    row("6-hop walks, LIKES out", &|k| walks(k, 6, Direction::Outgoing, &csr.type_ids(&["LIKES".to_string()])))?;
    row("BFS from node 0, both ways", &|k| {
        let d = k.bfs(&csr, &[0], Direction::Both, &all, u32::MAX);
        Ok(format!("{:?}", d.iter().filter(|&&x| x != u32::MAX).max()))
    })?;
    row("WCC", &|k| Ok(format!("{:?}", k.wcc(&csr, &all).iter().sum::<u32>())))?;
    row("SCC", &|k| Ok(format!("{:x}", hash(&k.scc(&csr, &all, Direction::Outgoing)))))?;
    row("PageRank, 20 iterations", &|k| {
        let (s, it, _) = k.page_rank(&csr, &all, Direction::Outgoing, 0.85, 20, 0.0);
        Ok(format!("{it} {:x}", s.iter().fold(0u64, |h, x| h.rotate_left(5) ^ x.to_bits())))
    })?;
    row("triangles", &|k| Ok(k.triangles(&csr, &all).iter().sum::<u64>().to_string()))?;
    // The undirected view and the colour classes, built once (untimed).
    let view = UndirectedGraph::build(&csr, &all, None, &cpu);
    let classes = color_classes(&cpu.k1_coloring(&view, 0));
    row("k1 colouring", &|k| Ok(format!("{:x}", hash(&k.k1_coloring(&view, 0)))))?;
    row("k-core", &|k| Ok(format!("{:x}", hash(&k.k_core(&view)))))?;
    row("label propagation, one iteration", &|k| {
        let mut labels: Vec<u32> = (0..n as u32).collect();
        let changed = k.label_propagation_step(&view, &classes, &mut labels, 0);
        Ok(format!("{changed} {:x}", hash(&labels)))
    })?;
    for metric in [KMeansMetric::Euclidean, KMeansMetric::Cosine] {
        let (vectors, centroids) = kmeans_input(n, metric);
        row(&format!("k-means assignment, {metric:?}"), &|k| {
            let (cluster, distance) = k.kmeans_assign(&vectors, KMEANS_DIMS, &centroids, metric);
            let bits: Vec<u32> = distance.iter().map(|d| d.to_bits() as u32).collect();
            Ok(format!("{:x} {:x}", hash(&cluster), hash(&bits)))
        })?;
    }
    // k-NN scores every pair, so on fewer vectors.
    let knn_n = n.min(KNN_VECTORS);
    for (metric, similarity) in [(KMeansMetric::Euclidean, VectorSimilarity::Euclidean), (KMeansMetric::Cosine, VectorSimilarity::Cosine)] {
        let (mut vectors, _) = kmeans_input(knn_n, metric);
        vectors.truncate(knn_n * KMEANS_DIMS);
        let rows = VectorRows::new(KMEANS_DIMS, vectors);
        row(&format!("k-NN, {knn_n} vectors, top 10, {metric:?}"), &|k| {
            let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
            let found = graphbuff_ann::knn::top_k(k, &rows, similarity, 10, 0.0, threads, &|| Ok(()))?;
            let bits: Vec<u32> = found.iter().flat_map(|(_, nb)| nb.iter().flat_map(|x| [x.index, x.similarity.to_bits() as u32])).collect();
            Ok(format!("{:x}", hash(&bits)))
        })?;
    }
    // HDBSCAN: k-NN core distances on the backend, the rest on the CPU.
    let hdbscan_n = n.min(HDBSCAN_VECTORS);
    let (mut vectors, _) = kmeans_input(hdbscan_n, KMeansMetric::Euclidean);
    vectors.truncate(hdbscan_n * KMEANS_DIMS);
    let rows = VectorRows::new(KMEANS_DIMS, vectors);
    row(&format!("HDBSCAN, {hdbscan_n} vectors, samples 10"), &|k| {
        let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
        let labels = graphbuff_ann::hdbscan::clusters(k, &rows, VectorSimilarity::Euclidean, 10, 5, threads, &|| Ok(()))?;
        let ids: Vec<u32> = labels.iter().map(|l| l.unwrap_or(u32::MAX)).collect();
        Ok(format!("{:x}", hash(&ids)))
    })?;

    // Cypher, with the planner choosing kernels (its cost model is the same for both
    // backends); columns and export built by an untimed first run.
    println!("\n  {:<40} {:>10} {:>10} {:>8}", "Cypher (kernel mode Auto)", "cpu ms", "gpu ms", "speedup");
    db.set_kernel_mode(KernelMode::Auto);
    for (name, q) in [
        ("2-hop count(*)", "MATCH (a)-[:FOLLOWS]->()-[:FOLLOWS]->(c) RETURN count(*)"),
        ("2-hop sum(c.id), any direction", "MATCH (a)-[:FOLLOWS]-()-[]-(c) RETURN sum(c.id)"),
        ("algo.pageRank (20 iterations)", "CALL algo.pageRank() YIELD score RETURN max(score)"),
        ("algo.wcc", "CALL algo.wcc() YIELD componentId RETURN count(DISTINCT componentId)"),
        ("algo.scc", "CALL algo.scc() YIELD componentId RETURN count(DISTINCT componentId)"),
        ("algo.labelPropagation", "CALL algo.labelPropagation() YIELD communityId RETURN count(DISTINCT communityId)"),
        ("algo.louvain", "CALL algo.louvain() YIELD communityId RETURN count(DISTINCT communityId)"),
        ("algo.leiden", "CALL algo.leiden() YIELD communityId RETURN count(DISTINCT communityId)"),
        ("algo.kmeans", "CALL algo.kmeans({nodeProperty: 'v'}) YIELD communityId RETURN count(DISTINCT communityId)"),
        ("algo.triangleCount", "CALL algo.triangleCount() YIELD triangleCount RETURN sum(triangleCount) / 3"),
        (
            "algo.localClusteringCoefficient",
            "CALL algo.localClusteringCoefficient() YIELD localClusteringCoefficient RETURN avg(localClusteringCoefficient)",
        ),
        ("algo.k1coloring", "CALL algo.k1coloring() YIELD color RETURN max(color) + 1"),
        ("algo.kcore", "CALL algo.kcore() YIELD coreValue RETURN max(coreValue)"),
    ] {
        let mut outs = Vec::new();
        let mut times = Vec::new();
        for (_, k) in &backends {
            db.set_kernels(k.clone());
            let first = db.execute(q)?.rows;
            times.push(median(reps, || {
                let t = Instant::now();
                db.execute(q)?;
                Ok(t.elapsed())
            })?);
            outs.push(first);
        }
        assert_eq!(outs[0], outs[1], "{q}: CPU and GPU disagree");
        println!(
            "  {:<40} {:>10.1} {:>10.1} {:>7.1}x",
            name,
            ms(times[0]),
            ms(times[1]),
            times[0].as_secs_f64() / times[1].as_secs_f64()
        );
    }
    println!("\nGPU kernel calls: {}", gpu.gpu_runs());
    Ok(())
}

/// A hash of `values`, for checking results equal.
fn hash(values: &[u32]) -> u64 {
    values.iter().fold(0u64, |h, &x| h.rotate_left(5) ^ u64::from(x))
}

const KMEANS_DIMS: usize = 16;
/// The vectors of the k-NN rows, at most.
const KNN_VECTORS: usize = 20_000;
/// The vectors HDBSCAN clusters: its spanning tree is O(n²).
const HDBSCAN_VECTORS: usize = 5_000;
const KMEANS_K: usize = 32;

/// `n` random vectors (unit length for cosine) and the first `KMEANS_K` of them as centroids.
fn kmeans_input(n: usize, metric: KMeansMetric) -> (Vec<f32>, Vec<f32>) {
    let mut rng = 0x6B6D_u64;
    let mut vectors = Vec::with_capacity(n * KMEANS_DIMS);
    for _ in 0..n {
        let mut v: Vec<f32> =
            (0..KMEANS_DIMS).map(|_| (next(&mut rng) >> 40) as f32 / (1u64 << 24) as f32 - 0.5).collect();
        if metric == KMeansMetric::Cosine {
            let norm = v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
            v.iter_mut().for_each(|x| *x = (f64::from(*x) / norm) as f32);
        }
        vectors.extend(v);
    }
    let centroids = vectors[..KMEANS_K.min(n) * KMEANS_DIMS].to_vec();
    (vectors, centroids)
}

fn median(reps: usize, mut f: impl FnMut() -> Result<Duration>) -> Result<Duration> {
    let mut times = (0..reps).map(|_| f()).collect::<Result<Vec<_>>>()?;
    times.sort();
    Ok(times[times.len() / 2])
}

fn load(s: &mut MemoryGraph, people: usize) -> Result<()> {
    s.begin()?;
    let mut ids: Vec<NodeId> = Vec::with_capacity(people);
    for i in 0..people {
        let props = BTreeMap::from([("id".to_string(), Value::Int(i as i64)), ("v".to_string(), position(i))]);
        ids.push(s.create_node(&["P".into()], props)?);
    }
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    for &p in &ids {
        for _ in 0..FOLLOWS {
            let u = (next(&mut rng) >> 11) as f64 / (1u64 << 53) as f64;
            s.create_relationship(p, ids[((u * u) * people as f64) as usize], "FOLLOWS", BTreeMap::new())?;
        }
        for _ in 0..LIKES {
            let target = ids[(next(&mut rng) % people as u64) as usize];
            s.create_relationship(p, target, "LIKES", BTreeMap::new())?;
        }
    }
    s.commit()
}

/// A point on a spiral, from the id: the `v` that `algo.kmeans` clusters.
fn position(i: usize) -> Value {
    let t = i as f64 * 0.001;
    Value::list(vec![Value::Float(t.cos() * (1.0 + t)), Value::Float(t.sin() * (1.0 + t))])
}

fn next(state: &mut u64) -> u64 {
    // xorshift64*
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    state.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn parse_args() -> (usize, usize) {
    let (mut people, mut reps) = (1_000_000, 3);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = || -> usize {
            args.next().and_then(|v| v.replace('_', "").parse().ok()).unwrap_or_else(|| {
                eprintln!("usage: gpubench [--people N] [--reps N]");
                std::process::exit(2)
            })
        };
        match a.as_str() {
            "--people" => people = val().max(1),
            "--reps" => reps = val().max(1),
            _ => {
                eprintln!("usage: gpubench [--people N] [--reps N]");
                std::process::exit(2)
            }
        }
    }
    (people, reps)
}

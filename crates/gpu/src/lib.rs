//! A GPU backend for graphbuff's kernels on [`wgpu`] (Vulkan, Direct3D 12 or Metal).
//!
//! [`WgpuKernels`] implements [`Kernels`].
//!
//! * On the GPU: walk counts ([`Kernels::propagate`]), [`Kernels::bfs`], [`Kernels::wcc`],
//!   [`Kernels::triangles`], [`Kernels::k1_coloring`], [`Kernels::k_core`],
//!   [`Kernels::scc`], on devices with 64-bit floats [`Kernels::page_rank`], and in part
//!   [`Kernels::label_propagation_step`], [`Kernels::louvain_local_moving`] and
//!   [`Kernels::kmeans_assign`] (below).
//! * Results equal the CPU's exactly: integer work is order-independent, and PageRank sums
//!   each node's shares in the CPU's order with additions only (divisions and damping stay
//!   on the CPU).
//! * Label propagation: on the GPU when the weights are integers in units of a power of
//!   two (every unweighted view), so that sums are exact; rows of up to [`LP_NARROW`]
//!   entries vote an invocation each, up to [`LP_ROW`] a workgroup each, longer ones on the
//!   CPU.
//! * Louvain local moving: each colour class's picks on the GPU, with the weights in
//!   label propagation's units and twice the total weight below 2^32 of them. Gains are
//!   compared in `f32` within a bound covering the CPU's `f64` rounding; unsure rows and
//!   rows over [`LP_ROW`] entries are decided on the CPU, which applies every move.
//! * k-means: the GPU finds each vector's nearest centroid in `f32`; a vector whose best
//!   and second-best centroids are within the error bound of each other is assigned again
//!   on the CPU, and every distance is the CPU's. Fewer centroids than
//!   [`KMEANS_MIN_CENTROIDS`] stay on the CPU.
//! * k-core: by h-index iteration; after [`KCORE_SWEEPS`] sweeps without convergence the
//!   CPU's peeling runs instead.
//! * Strongly connected components: by forward–backward colouring with trimming; after
//!   [`SCC_SWEEPS`] sweeps the CPU finds the components of the nodes left.
//! * On [`CpuKernels`]: expand, filter, select, aggregates and Top-N (one pass over host
//!   data, where the copy would cost as much as the pass),
//!   [`Kernels::aggregate_communities`], [`Kernels::leiden_refinement`], [`Kernels::sllpa_listen`], kernels below
//!   [`WgpuKernels::with_min_work`] relationships (entries of an undirected view, values of
//!   k-means vectors), and anything the device cannot hold.
//! * A device error (out of memory, lost device) turns the backend off; everything runs on
//!   the CPU from then on.
//! * The CSR adjacency is copied to the GPU once per export ([`Csr::id`]), one layout (type
//!   and direction) at a time as kernels first need it; an undirected view once per
//!   [`UndirectedGraph::id`]. The two most recent of each stay.

mod shaders;

use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, mpsc};

use graphbuff_core::{
    Aggregates, Bits, CmpOp, Column, CpuKernels, Csr, Direction, Error, ExpandBatch, Hop, KMeansMetric, Kernels,
    LabelMemory, LeidenSettings, LocalMoving, LouvainSettings, Mask, Proposal, Refinement, Result, UndirectedGraph,
    Value, VectorPairScores, VectorRows, VectorScores, VectorSimilarity, hop_degree,
    kernels::tie_key,
    layouts,
    louvain::{gain_factor, local_moving_with, propose},
    rng::SplitMix64,
};
use wgpu::util::DeviceExt;

/// Relationships a kernel must read before it runs on the GPU, by default.
pub const DEFAULT_MIN_WORK: usize = 1 << 18;

/// BFS levels or WCC rounds recorded per submission between checks for convergence.
const BATCH: u32 = 8;

/// Triangle work (row entries read) per submission, so that no submission runs long
/// enough for the operating system to reset the device.
const TRIANGLE_SLICE: u64 = 1 << 26;

/// k-means work (vector values times centroids) per submission, for the same reason.
const KMEANS_SLICE: u64 = 1 << 30;

/// Centroids below which [`Kernels::kmeans_assign`] stays on the CPU (unless
/// [`WgpuKernels::with_min_work`] is 0), by metric. The GPU's call costs a pass over every
/// vector value on the host (columns, norms, distances), the CPU's a pass per centroid, and
/// the CPU's cosine (an `f32` dot product) is about three times as fast as its Euclidean
/// distance (in `f64`).
pub const KMEANS_MIN_CENTROIDS: [(KMeansMetric, usize); 2] =
    [(KMeansMetric::Euclidean, 16), (KMeansMetric::Cosine, 48)];

/// Exports kept on the device.
const KEPT_EXPORTS: usize = 2;

/// Rows of an undirected view longer than this many entries vote on the CPU in
/// [`Kernels::label_propagation_step`]: the GPU's vote holds a row in workgroup memory.
pub const LP_ROW: usize = 1024;

/// Rows of up to this many entries vote an invocation each in
/// [`Kernels::label_propagation_step`] (time quadratic in the row); longer ones up to
/// [`LP_ROW`] a workgroup each.
pub const LP_NARROW: usize = 64;

/// h-index sweeps of [`Kernels::k_core`] on the GPU before the CPU's peeling takes over.
pub const KCORE_SWEEPS: u32 = 1024;

/// Sweeps of [`Kernels::scc`] on the GPU (trimming, forward or backward colouring) before
/// the CPU finds the components of the nodes left.
pub const SCC_SWEEPS: u32 = 1024;

/// Buffers kept for reuse between kernel calls.
const POOLED: usize = 16;

/// The usage of device copies of vector rows: a patched copy is copied from an earlier one.
const VECTOR_ROWS: wgpu::BufferUsages =
    wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_SRC).union(wgpu::BufferUsages::COPY_DST);

/// The usage of buffers a kernel call reads, writes and copies out.
const SCRATCH: wgpu::BufferUsages =
    wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_SRC).union(wgpu::BufferUsages::COPY_DST);

/// Kernels on a GPU through `wgpu`, with [`CpuKernels`] for the rest.
pub struct WgpuKernels {
    cpu: CpuKernels,
    gpu: Gpu,
    min_work: usize,
    gpu_runs: AtomicU64,
}

impl std::fmt::Debug for WgpuKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WgpuKernels").field("adapter", &self.adapter()).field("min_work", &self.min_work).finish()
    }
}

/// The device, its pipelines and the exports copied to it.
struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    max_binding: u64,
    propagate: wgpu::ComputePipeline,
    propagate_heavy: wgpu::ComputePipeline,
    mask: wgpu::ComputePipeline,
    bfs: wgpu::ComputePipeline,
    wcc_hook: wgpu::ComputePipeline,
    wcc_jump: wgpu::ComputePipeline,
    scc_trim_mark: wgpu::ComputePipeline,
    scc_trim: wgpu::ComputePipeline,
    scc_init: wgpu::ComputePipeline,
    scc_forward: wgpu::ComputePipeline,
    scc_forward_jump: wgpu::ComputePipeline,
    scc_backward: wgpu::ComputePipeline,
    scc_backward_jump: wgpu::ComputePipeline,
    scc_assign: wgpu::ComputePipeline,
    triangles: wgpu::ComputePipeline,
    /// `None` without 64-bit float support.
    page_rank: Option<wgpu::ComputePipeline>,
    vectors: wgpu::ComputePipeline,
    vector_patch: wgpu::ComputePipeline,
    vector_pairs: wgpu::ComputePipeline,
    k1_init: wgpu::ComputePipeline,
    k1_color: wgpu::ComputePipeline,
    k1_release: wgpu::ComputePipeline,
    kcore_degree: wgpu::ComputePipeline,
    kcore_sweep: wgpu::ComputePipeline,
    lp_vote: wgpu::ComputePipeline,
    lp_vote_wide: wgpu::ComputePipeline,
    lp_apply: wgpu::ComputePipeline,
    lp_gather: wgpu::ComputePipeline,
    lm_decide: wgpu::ComputePipeline,
    lm_decide_wide: wgpu::ComputePipeline,
    lm_scatter: wgpu::ComputePipeline,
    kmeans: wgpu::ComputePipeline,
    exports: Mutex<Vec<(u64, Arc<DeviceCsr>)>>,
    /// Undirected views copied to the device, by [`UndirectedGraph::id`], most recent last.
    graphs: Mutex<Vec<(u64, Arc<DeviceGraph>)>>,
    /// Vector rows copied to the device, by [`VectorRows::id`], most recent last.
    vector_rows: Mutex<Vec<(u64, Arc<wgpu::Buffer>)>>,
    /// Buffers a kernel call is done with, for the next to reuse (allocating a large
    /// buffer, and the first touch of its pages, cost more than the kernels do).
    pool: Mutex<Vec<wgpu::Buffer>>,
    /// Set by the first device error; the backend runs on the CPU from then on.
    failed: Arc<AtomicBool>,
    error: Arc<Mutex<Option<String>>>,
}

/// The layouts of one export on the device, by (type, outgoing).
#[derive(Default)]
struct DeviceCsr {
    layouts: Mutex<HashMap<(u32, bool), Arc<Layout>>>,
}

/// One CSR layout on the device.
struct Layout {
    offsets: wgpu::Buffer,
    targets: wgpu::Buffer,
    /// The rows longer than `HEAVY` entries, and how many there are.
    heavy: wgpu::Buffer,
    heavy_rows: u32,
}

/// An undirected view on the device: its rows, as `u32`.
struct DeviceGraph {
    offsets: wgpu::Buffer,
    targets: wgpu::Buffer,
    /// The weights in whole units of 2^-s and that `s`, made on first use; `None` inside
    /// if they have none ([`integer_weights`]).
    weights: OnceLock<Option<(wgpu::Buffer, i32)>>,
}

/// Rows longer than this many entries are summed by a whole workgroup (`HEAVY` in the
/// walk shader).
const HEAVY: u32 = 256;

/// A result copied back from the device, mapped: unmapped and returned to the pool when
/// dropped.
struct Readback<'g> {
    gpu: &'g Gpu,
    buffer: Option<wgpu::Buffer>,
    len: usize,
}

impl Readback<'_> {
    /// The bytes as values of `T`, in one copy.
    fn get<T: bytemuck::Pod>(&self) -> Vec<T> {
        let b = self.buffer.as_ref().expect("mapped");
        bytemuck::pod_collect_to_vec(&b.get_mapped_range(..).expect("mapped")[..self.len])
    }

    /// The first 32-bit word (a flag or a counter).
    fn word(&self) -> u32 {
        self.get::<u32>()[0]
    }
}

impl Drop for Readback<'_> {
    fn drop(&mut self) {
        if let Some(b) = self.buffer.take() {
            b.unmap();
            self.gpu.recycle([b]);
        }
    }
}

/// A layout a pulling kernel reads: which one, and whether to skip self-loops in it.
struct Pull {
    layout: Arc<Layout>,
    skip_self: bool,
}

impl WgpuKernels {
    /// The highest-performance adapter the system offers. `Unsupported` if there is none,
    /// or it cannot run the kernels.
    pub fn new() -> Result<WgpuKernels> {
        Ok(WgpuKernels {
            cpu: CpuKernels::new(),
            gpu: Gpu::new()?,
            min_work: DEFAULT_MIN_WORK,
            gpu_runs: AtomicU64::new(0),
        })
    }

    /// Kernels reading fewer than `min_work` relationships run on the CPU (`0`: every
    /// GPU kernel runs on the GPU).
    pub fn with_min_work(mut self, min_work: usize) -> WgpuKernels {
        self.min_work = min_work;
        self
    }

    /// The CPU backend used for the other kernels.
    pub fn with_cpu(mut self, cpu: CpuKernels) -> WgpuKernels {
        self.cpu = cpu;
        self
    }

    /// The adapter: its name and graphics API, e.g. `"AMD Radeon RX 5700 XT (Vulkan)"`.
    pub fn adapter(&self) -> String {
        format!("{} ({:?})", self.gpu.info.name, self.gpu.info.backend)
    }

    /// Whether PageRank runs on the GPU (the device has 64-bit floats).
    pub fn has_f64(&self) -> bool {
        self.gpu.page_rank.is_some()
    }

    /// Kernel calls that ran on the GPU so far.
    pub fn gpu_runs(&self) -> u64 {
        self.gpu_runs.load(Relaxed)
    }

    /// The device error that turned the backend off, if any.
    pub fn error(&self) -> Option<String> {
        self.gpu.error.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Whether a kernel reading `work` relationships goes to the GPU.
    fn on_gpu(&self, work: usize) -> bool {
        work >= self.min_work && !self.gpu.failed.load(Relaxed)
    }

    fn ran<T>(&self, r: Option<T>) -> Option<T> {
        if r.is_some() {
            self.gpu_runs.fetch_add(1, Relaxed);
        }
        r
    }
}

/// Relationships a pull in `dir` over `types` reads.
fn pull_work(csr: &Csr, dir: Direction, types: &[u32]) -> usize {
    let (out, inc) = layouts(dir);
    types
        .iter()
        .map(|&t| {
            usize::from(out) * csr.adjacency(t, Direction::Outgoing).len()
                + usize::from(inc) * csr.adjacency(t, Direction::Incoming).len()
        })
        .sum()
}

impl Kernels for WgpuKernels {
    fn name(&self) -> &str {
        "wgpu"
    }

    fn device(&self) -> String {
        let f64 = if self.has_f64() { "" } else { "; PageRank on the CPU, no 64-bit floats" };
        format!("wgpu, {}{f64}", self.adapter())
    }

    fn expand(&self, csr: &Csr, sources: &[u32], dir: Direction, types: &[u32]) -> ExpandBatch {
        self.cpu.expand(csr, sources, dir, types)
    }

    fn propagate(&self, csr: &Csr, counts: &[u64], dir: Direction, types: &[u32]) -> Result<Vec<u64>> {
        assert_eq!(counts.len(), csr.node_count(), "one count per node");
        if self.on_gpu(pull_work(csr, dir.reverse(), types))
            && let Some(r) = self.ran(self.gpu.propagate(csr, counts, dir, types))
        {
            return r;
        }
        self.cpu.propagate(csr, counts, dir, types)
    }

    fn walk(&self, csr: &Csr, counts: &[u64], hops: &[Hop<'_>]) -> Result<Vec<u64>> {
        assert_eq!(counts.len(), csr.node_count(), "one count per node");
        let work = hops.iter().map(|h| pull_work(csr, h.dir.reverse(), h.types)).sum();
        if self.on_gpu(work)
            && let Some(r) = self.ran(self.gpu.walk(csr, counts, hops))
        {
            return r;
        }
        let mut counts = counts.to_vec();
        for hop in hops {
            counts = self.cpu.propagate(csr, &counts, hop.dir, hop.types)?;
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

    fn bfs(&self, csr: &Csr, sources: &[u32], dir: Direction, types: &[u32], max_depth: u32) -> Vec<u32> {
        if self.on_gpu(pull_work(csr, dir.reverse(), types))
            && let Some(r) = self.ran(self.gpu.bfs(csr, sources, dir, types, max_depth))
        {
            return r;
        }
        self.cpu.bfs(csr, sources, dir, types, max_depth)
    }

    fn filter(&self, column: &Column, op: CmpOp, value: &Value) -> Mask {
        self.cpu.filter(column, op, value)
    }

    fn select(&self, rows: &[u32], mask: &Mask) -> Vec<u32> {
        self.cpu.select(rows, mask)
    }

    fn aggregate(&self, column: &Column, rows: &[u32]) -> Aggregates {
        self.cpu.aggregate(column, rows)
    }

    fn aggregate_counts(&self, column: &Column, counts: &[u64]) -> Result<Aggregates> {
        self.cpu.aggregate_counts(column, counts)
    }

    fn top_n(&self, column: &Column, rows: &[u32], n: usize, descending: bool) -> Vec<usize> {
        self.cpu.top_n(column, rows, n, descending)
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
        if self.gpu.page_rank.is_some()
            && self.on_gpu(pull_work(csr, dir.reverse(), types))
            && let Some(r) = self.ran(self.gpu.page_rank(csr, types, dir, damping, max_iterations, tolerance))
        {
            return r;
        }
        self.cpu.page_rank(csr, types, dir, damping, max_iterations, tolerance)
    }

    fn wcc(&self, csr: &Csr, types: &[u32]) -> Vec<u32> {
        if self.on_gpu(pull_work(csr, Direction::Outgoing, types))
            && let Some(r) = self.ran(self.gpu.wcc(csr, types))
        {
            return r;
        }
        self.cpu.wcc(csr, types)
    }

    fn vector_scores(&self, rows: &VectorRows, query: &[f64], similarity: VectorSimilarity) -> VectorScores {
        // f32 sums cannot hold squared distances near f32::MAX: those stay on the CPU.
        let query_norm = query.iter().map(|x| x * x).sum::<f64>().sqrt();
        let in_range = (rows.max_norm() + query_norm).powi(2) < 1e30;
        if in_range && self.on_gpu(rows.data().len()) {
            let scores = self.ran(self.gpu.vector_scores(rows, query, similarity));
            if let Some(values) = scores {
                return VectorScores { values, f32_terms: rows.dims() as u32 };
            }
        }
        self.cpu.vector_scores(rows, query, similarity)
    }

    fn vector_scores_of_rows(
        &self,
        rows: &VectorRows,
        queries: Range<usize>,
        similarity: VectorSimilarity,
    ) -> Option<VectorPairScores> {
        let in_range = (2.0 * rows.max_norm()).powi(2) < 1e30;
        if in_range
            && self.on_gpu(rows.data().len())
            && let Some(values) = self.ran(self.gpu.vector_pairs(rows, queries.clone(), similarity))
        {
            return Some(VectorPairScores { values, f32_terms: rows.dims().max(1) as u32 });
        }
        self.cpu.vector_scores_of_rows(rows, queries, similarity)
    }

    fn triangles(&self, csr: &Csr, types: &[u32]) -> Vec<u64> {
        if self.on_gpu(pull_work(csr, Direction::Outgoing, types)) {
            let (offsets, targets) = self.cpu.oriented_neighbours(csr, types);
            if let Some(r) = self.ran(self.gpu.triangles(csr.node_count(), &offsets, &targets)) {
                return r;
            }
            return cpu_triangles(csr.node_count(), &offsets, &targets);
        }
        self.cpu.triangles(csr, types)
    }

    fn k1_coloring(&self, graph: &UndirectedGraph, seed: u64) -> Vec<u32> {
        if self.on_gpu(graph.targets().len())
            && let Some(r) = self.ran(self.gpu.k1_coloring(graph, seed))
        {
            return r;
        }
        self.cpu.k1_coloring(graph, seed)
    }

    fn k_core(&self, graph: &UndirectedGraph) -> Vec<u32> {
        if self.on_gpu(graph.targets().len())
            && let Some(r) = self.ran(self.gpu.k_core(graph))
        {
            return r;
        }
        self.cpu.k_core(graph)
    }

    fn scc(&self, csr: &Csr, types: &[u32], dir: Direction) -> Vec<u32> {
        if dir == Direction::Both {
            return self.wcc(csr, types);
        }
        if self.on_gpu(pull_work(csr, Direction::Both, types))
            && let Some(r) = self.ran(self.gpu.scc(csr, types, &self.cpu))
        {
            return r;
        }
        self.cpu.scc(csr, types, dir)
    }

    fn label_propagation_step(
        &self,
        graph: &UndirectedGraph,
        classes: &[Vec<u32>],
        labels: &mut [u32],
        seed: u64,
    ) -> usize {
        if self.on_gpu(graph.targets().len())
            && let Some(r) = self.ran(self.gpu.label_propagation_step(graph, classes, labels, seed, &self.cpu))
        {
            return r;
        }
        self.cpu.label_propagation_step(graph, classes, labels, seed)
    }

    fn sllpa_listen(&self, graph: &UndirectedGraph, memory: &LabelMemory, seed: u64) -> Vec<u32> {
        self.cpu.sllpa_listen(graph, memory, seed)
    }

    fn louvain_local_moving(
        &self,
        graph: &UndirectedGraph,
        classes: &[Vec<u32>],
        community: &mut [u32],
        settings: &LouvainSettings,
        interrupt: &dyn Fn() -> Result<()>,
    ) -> Result<LocalMoving> {
        if self.on_gpu(graph.targets().len())
            && let Some(mut lm) = self.gpu.local_moving(graph, classes, settings.gamma)
        {
            let r = local_moving_with(
                &self.cpu,
                graph,
                classes,
                community,
                settings,
                interrupt,
                &mut |c, class, com, tot, moved| lm.decide(c, class, com, tot, moved, &self.cpu),
            );
            if lm.ran {
                self.gpu_runs.fetch_add(1, Relaxed);
            }
            lm.recycle();
            return r;
        }
        self.cpu.louvain_local_moving(graph, classes, community, settings, interrupt)
    }

    fn aggregate_communities(&self, graph: &UndirectedGraph, community: &[u32]) -> UndirectedGraph {
        self.cpu.aggregate_communities(graph, community)
    }

    fn leiden_refinement(
        &self,
        graph: &UndirectedGraph,
        community: &[u32],
        settings: &LeidenSettings,
        seed: u64,
    ) -> Refinement {
        self.cpu.leiden_refinement(graph, community, settings, seed)
    }

    fn kmeans_assign(
        &self,
        vectors: &[f32],
        d: usize,
        centroids: &[f32],
        metric: KMeansMetric,
    ) -> (Vec<u32>, Vec<f64>) {
        // With one centroid there is nothing to choose, and the distances are the CPU's.
        let k = centroids.len().checked_div(d).unwrap_or(0);
        let floor = KMEANS_MIN_CENTROIDS.iter().find(|(m, _)| *m == metric).map_or(2, |&(_, k)| k);
        if k >= 2
            && (self.min_work == 0 || k >= floor)
            && self.on_gpu(vectors.len())
            && let Some(r) = self.ran(self.kmeans_assign_gpu(vectors, d, centroids, metric))
        {
            return r;
        }
        self.cpu.kmeans_assign(vectors, d, centroids, metric)
    }
}

impl WgpuKernels {
    /// [`Kernels::kmeans_assign`] with the nearest centroids found on the GPU, each checked
    /// with [`kmeans_sure`]; the others, and every distance, from the CPU.
    fn kmeans_assign_gpu(
        &self,
        vectors: &[f32],
        d: usize,
        centroids: &[f32],
        metric: KMeansMetric,
    ) -> Option<(Vec<u32>, Vec<f64>)> {
        let n = vectors.len() / d;
        let threads = self.cpu.threads();
        if d + 2 >= 1 << 20 {
            return None;
        }
        let (columns, norms) = columns_and_norms(vectors, d, threads);
        let c_norms: Vec<f64> = centroids.chunks_exact(d).map(norm).collect();
        // Not finite: a NaN or an infinity, which the bound does not cover.
        if !norms.iter().chain(&c_norms).all(|x| x.is_finite()) {
            return None;
        }
        let c_max = c_norms.iter().copied().fold(0.0, f64::max);
        let v_max = norms.iter().copied().fold(0.0, f64::max);
        // As for vector scores: f32 sums cannot hold squared distances near f32::MAX.
        if (v_max + c_max).powi(2) >= 1e30 {
            return None;
        }
        let (best, scores) = self.gpu.kmeans(&columns, n, d, centroids, metric)?;
        drop(columns);
        // A sure vector takes the GPU's centroid and the CPU's distance; the others are
        // marked `UNSURE` and assigned again on the CPU.
        const UNSURE: u32 = u32::MAX;
        let (mut cluster, mut distance) = (vec![0u32; n], vec![0f64; n]);
        par_fill(threads, &mut cluster, &mut distance, |i, c, dist| {
            if kmeans_sure(metric, d, norms[i], c_max, scores[i]) {
                let b = best[i] as usize;
                *c = b as u32;
                *dist = metric.distance(&centroids[b * d..(b + 1) * d], &vectors[i * d..(i + 1) * d]);
            } else {
                *c = UNSURE;
            }
        });
        let unsure: Vec<usize> = (0..n).filter(|&i| cluster[i] == UNSURE).collect();
        if !unsure.is_empty() {
            let mut again = Vec::with_capacity(unsure.len() * d);
            for &i in &unsure {
                again.extend_from_slice(&vectors[i * d..(i + 1) * d]);
            }
            let (c, dist) = self.cpu.kmeans_assign(&again, d, centroids, metric);
            for ((&i, c), dist) in unsure.iter().zip(c).zip(dist) {
                (cluster[i], distance[i]) = (c, dist);
            }
        }
        Some((cluster, distance))
    }
}

/// The Euclidean norm of `v`, summed in `f64` in order.
fn norm(v: &[f32]) -> f64 {
    v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt()
}

/// `vectors` (`d` values each) column by column, as the k-means shader reads them, and the
/// [`norm`] of each, in one pass on up to `threads` threads.
fn columns_and_norms(vectors: &[f32], d: usize, threads: usize) -> (Vec<f32>, Vec<f64>) {
    let n = vectors.len() / d;
    let (mut columns, mut norms) = (vec![0f32; n * d], vec![0f64; n]);
    if n == 0 {
        return (columns, norms);
    }
    let parts = threads.min(n / 4096).max(1);
    let step = n.div_ceil(parts);
    // Each part's share of every column.
    let mut shares: Vec<Vec<&mut [f32]>> = (0..parts).map(|_| Vec::with_capacity(d)).collect();
    for column in columns.chunks_mut(n) {
        let mut rest = column;
        for share in &mut shares {
            let (part, after) = rest.split_at_mut(step.min(rest.len()));
            share.push(part);
            rest = after;
        }
    }
    std::thread::scope(|scope| {
        for ((p, mut share), norms) in shares.into_iter().enumerate().zip(norms.chunks_mut(step)) {
            scope.spawn(move || {
                for (k, out) in norms.iter_mut().enumerate() {
                    let row = &vectors[(p * step + k) * d..(p * step + k + 1) * d];
                    for (column, x) in share.iter_mut().zip(row) {
                        column[k] = *x;
                    }
                    *out = norm(row);
                }
            });
        }
    });
    (columns, norms)
}

/// `f(i, &mut a[i], &mut b[i])` for every index of `a` (as long as `b`), on up to
/// `threads` threads.
fn par_fill<A: Send, B: Send>(threads: usize, a: &mut [A], b: &mut [B], f: impl Fn(usize, &mut A, &mut B) + Sync) {
    let n = a.len();
    let parts = threads.min(n / 4096).max(1);
    let step = n.div_ceil(parts).max(1);
    std::thread::scope(|scope| {
        let f = &f;
        for (p, (a, b)) in a.chunks_mut(step).zip(b.chunks_mut(step)).enumerate() {
            scope.spawn(move || {
                for (k, (x, y)) in a.iter_mut().zip(b).enumerate() {
                    f(p * step + k, x, y);
                }
            });
        }
    });
}

/// `f32` unit roundoff.
const UNIT_F32: f64 = 1.0 / (1u64 << 24) as f64;

/// γ(k) = k·u / (1 - k·u) for `f32`: a sum of `k` products, in any order (fused or not),
/// is within γ(k)·Σ|xᵢyᵢ| of the exact value.
fn gamma(k: usize) -> f64 {
    let ku = k as f64 * UNIT_F32;
    ku / (1.0 - ku)
}

/// Whether the GPU's nearest centroid of a vector is the CPU's: the vector has `d` values
/// and norm `norm`, every centroid a norm of at most `c_max`, and the GPU's best and
/// second-best keys are `scores` (squared distances, or negated dot products).
///
/// * Every key on either side is within `E` of the exact value on the `f32` inputs. For
///   the dot product, `E = 2γ(d)·|v|·C + A` (both sides sum in `f32`, Σ|vᵢcᵢ| ≤ |v|·C); for
///   the squared distance, `E(s) = 2γ(d + 2)·(s + A) + A` around the GPU's key `s` (the CPU
///   sums in `f64`, whose error is far below the second γ(d + 2)).
/// * `A = 2^-120·(d + 1)·(1 + |v| + C)` covers a device that flushes subnormal numbers to
///   zero.
/// * The centroid is sure when its key's upper end is below every other key's lower end:
///   the CPU then finds it nearest, alone.
fn kmeans_sure(metric: KMeansMetric, d: usize, norm: f64, c_max: f64, scores: [f32; 2]) -> bool {
    let a = 2f64.powi(-120) * (d as f64 + 1.0) * (1.0 + norm + c_max);
    let (first, second) = (f64::from(scores[0]), f64::from(scores[1]));
    // Comparisons with a NaN are false: such a vector goes to the CPU.
    match metric {
        KMeansMetric::Euclidean => {
            let g = gamma(d + 2);
            let e = |s: f64| 2.0 * g * (s + a) + a;
            second - e(second) > first + e(first)
        }
        KMeansMetric::Cosine => second - first > 2.0 * (2.0 * gamma(d) * norm * c_max + a),
    }
}

/// Node `i`'s neighbours in `graph`, a self-loop not counted (as `CpuKernels` counts them).
fn simple_degree(graph: &UndirectedGraph, i: u32) -> u32 {
    let nb = graph.neighbors(i);
    (nb.len() - usize::from(nb.binary_search(&i).is_ok())) as u32
}

/// The weights of `graph` as whole numbers of a unit 2^-s, for label propagation on the
/// GPU, or `None` if there is no such unit. Every weight must be a multiple of 2^-s for one
/// `s` up to 60, and each row's weights must add up to fewer than 2^32 units. Then every
/// partial sum of a row is a multiple of 2^-s below 2^(32 - s): exact in `f64` (as the CPU
/// adds) and in `u32` (as the GPU adds), so both choose the same labels.
fn integer_weights(graph: &UndirectedGraph) -> Option<(Vec<u32>, i32)> {
    let weights = graph.all_weights();
    let mut s = 0i32;
    for &w in weights {
        if !(w.is_finite() && w >= 0.0) {
            return None;
        }
        if w != 0.0 {
            let bits = w.to_bits();
            let (exp, frac) = ((bits >> 52) as i32 & 0x7ff, bits & ((1 << 52) - 1));
            // w = mantissa · 2^e
            let (mantissa, e) = if exp == 0 { (frac, -1074) } else { (frac | 1 << 52, exp - 1075) };
            s = s.max(-(e + mantissa.trailing_zeros() as i32));
        }
    }
    if s > 60 {
        return None;
    }
    let scale = 2f64.powi(s);
    let units: Vec<u32> = weights
        .iter()
        .map(|&w| {
            let x = w * scale; // a power of two: exact
            (x < 4_294_967_296.0).then_some(x as u32)
        })
        .collect::<Option<_>>()?;
    let offsets = graph.offsets();
    for r in offsets.windows(2) {
        if units[r[0]..r[1]].iter().map(|&x| u64::from(x)).sum::<u64>() >= 1 << 32 {
            return None;
        }
    }
    Some((units, s))
}

/// One colour class of [`Gpu::local_moving`]: its rows of up to [`LP_ROW`] entries (a range
/// of the call's `short`, the first `narrow` of up to [`LP_NARROW`]) and its longer rows.
struct ClassRows {
    short: Range<usize>,
    narrow: usize,
    long: Vec<u32>,
}

/// The device state of one [`Kernels::louvain_local_moving`] call: the communities and
/// community totals (in units) as of the last class, and the class rows.
struct LocalMovingGpu<'g> {
    gpu: &'g Gpu,
    graph: &'g UndirectedGraph,
    gamma: f64,
    /// 2^s: one weight is this many units.
    unit: f64,
    g: Arc<DeviceGraph>,
    kf: wgpu::Buffer,
    nodes: wgpu::Buffer,
    out: wgpu::Buffer,
    community: wgpu::Buffer,
    totals: wgpu::Buffer,
    short: Vec<u32>,
    parts: Vec<ClassRows>,
    /// The communities as on the device; empty before the first class.
    mirror: Vec<u32>,
    /// Set by a device error: later classes go to the CPU.
    failed: bool,
    /// Whether a class ran on the device.
    ran: bool,
}

impl LocalMovingGpu<'_> {
    /// Class `c`'s proposals, as `local_moving_with` asks for them: its short rows decide
    /// on the device; rows the device is unsure of and long rows on `cpu`, from `community`
    /// and `totals`. First the nodes of `moved` are written to the device. `None` after a
    /// device error.
    fn decide(
        &mut self,
        c: usize,
        class: &[u32],
        community: &[u32],
        totals: &[f64],
        moved: &[u32],
        cpu: &CpuKernels,
    ) -> Option<Vec<Proposal>> {
        if self.failed || !self.gpu.ok() {
            self.failed = true;
            return None;
        }
        let r = self.decide_gpu(c, community, totals, moved);
        let Some((mut proposals, mut again)) = r else {
            self.failed = true;
            return None;
        };
        self.ran = true;
        let part = &self.parts[c];
        again.extend_from_slice(&part.long);
        if !again.is_empty() {
            again.sort_unstable();
            proposals.extend(propose(cpu, self.graph, &again, community, totals, self.gamma));
            proposals.sort_unstable_by_key(|p| p.node);
        }
        debug_assert!(proposals.iter().all(|p| class.binary_search(&p.node).is_ok()));
        Some(proposals)
    }

    /// The device's part of [`decide`](Self::decide): its proposals in node order, and the
    /// rows it is unsure of.
    fn decide_gpu(
        &mut self,
        c: usize,
        community: &[u32],
        totals: &[f64],
        moved: &[u32],
    ) -> Option<(Vec<Proposal>, Vec<u32>)> {
        let gpu = self.gpu;
        let units = |x: f64| (x * self.unit) as u32; // whole units below 2^32: exact
        let mut enc = gpu.encoder();
        let mut pairs_buf = None;
        if self.mirror.is_empty() {
            self.mirror = community.to_vec();
            let t: Vec<u32> = totals.iter().map(|&x| units(x)).collect();
            gpu.queue.write_buffer(&self.community, 0, bytes(community));
            gpu.queue.write_buffer(&self.totals, 0, bytes(&t));
        } else if !moved.is_empty() {
            // The moved nodes' communities, then the totals of the communities they left
            // and joined.
            let mut pairs: Vec<[u32; 2]> = moved.iter().map(|&v| [v, community[v as usize]]).collect();
            let mut touched: Vec<u32> = Vec::with_capacity(2 * moved.len());
            for &v in moved {
                touched.push(self.mirror[v as usize]);
                touched.push(community[v as usize]);
                self.mirror[v as usize] = community[v as usize];
            }
            touched.sort_unstable();
            touched.dedup();
            pairs.extend(touched.iter().map(|&t| [t, units(totals[t as usize])]));
            let buf = gpu.input("moves", bytes(&pairs))?;
            let params = gpu.params_raw([pairs.len() as u32, moved.len() as u32, 0, 0]);
            gpu.dispatch_bound(
                &mut enc,
                &gpu.lm_scatter,
                &params,
                &[(4, &self.community), (7, &self.totals), (9, &buf)],
                pairs.len() as u32,
            );
            pairs_buf = Some(buf);
        }
        let part = &self.parts[c];
        let count = part.short.len() as u32;
        let (narrow, wide) = (part.narrow as u32, count - part.narrow as u32);
        let start = part.short.start as u32;
        let (weights, _) = gpu.unit_weights(self.graph, &self.g)?;
        let bufs = [
            (1, &self.g.offsets),
            (2, &self.g.targets),
            (3, weights),
            (4, &self.community),
            (5, &self.nodes),
            (6, &self.out),
            (7, &self.totals),
            (8, &self.kf),
        ];
        let params = gpu.params_raw([narrow, start, 0, 0]);
        gpu.dispatch_bound(&mut enc, &gpu.lm_decide, &params, &bufs, narrow);
        if wide > 0 {
            // A workgroup per row: `dispatch_bound` counts invocations.
            let params = gpu.params_raw([wide, start + narrow, 0, narrow]);
            gpu.dispatch_bound(&mut enc, &gpu.lm_decide_wide, &params, &bufs, wide * 256);
        }
        let read = gpu.finish(enc, &[(&self.out, u64::from(count) * 16)])?;
        let out: Vec<[u32; 4]> = if count == 0 { Vec::new() } else { read[0].get() };
        drop(read);
        if let Some(b) = pairs_buf {
            gpu.recycle([b]);
        }
        let (mut proposals, mut again) = (Vec::new(), Vec::new());
        let scale = 1.0 / self.unit;
        for (&v, &[to, unsure, w_to, w_own]) in self.short[part.short.clone()].iter().zip(&out) {
            if unsure != 0 {
                again.push(v);
            } else if to != u32::MAX {
                let p =
                    Proposal { node: v, to, weight_to: f64::from(w_to) * scale, weight_own: f64::from(w_own) * scale };
                proposals.push(p);
            }
        }
        // Narrow rows, then wide ones: back to node order.
        proposals.sort_unstable_by_key(|p| p.node);
        Some((proposals, again))
    }

    /// Returns the call's buffers to the pool.
    fn recycle(self) {
        self.gpu.recycle([self.kf, self.nodes, self.out, self.community, self.totals]);
    }
}

/// Triangles over oriented neighbour lists on the calling thread (the GPU failed after
/// the lists were built).
fn cpu_triangles(n: usize, offsets: &[usize], targets: &[u32]) -> Vec<u64> {
    let row = |u: usize| &targets[offsets[u]..offsets[u + 1]];
    let mut counts = vec![0u64; n];
    for u in 0..n {
        let fu = row(u);
        for &v in fu {
            let fv = row(v as usize);
            let (mut i, mut j) = (0, 0);
            while i < fu.len() && j < fv.len() {
                match fu[i].cmp(&fv[j]) {
                    std::cmp::Ordering::Less => i += 1,
                    std::cmp::Ordering::Greater => j += 1,
                    std::cmp::Ordering::Equal => {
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
}

// ---------------------------------------------------------------------------------------
// The device
// ---------------------------------------------------------------------------------------

/// Runs a future to completion on this thread (wgpu's native futures need no reactor).
fn block_on<F: std::future::Future>(f: F) -> F::Output {
    use std::task::{Context, Poll, Wake, Waker};
    struct Unpark(std::thread::Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut f = std::pin::pin!(f);
    loop {
        match f.as_mut().poll(&mut cx) {
            Poll::Ready(v) => return v,
            Poll::Pending => std::thread::park(),
        }
    }
}

fn unsupported(m: impl std::fmt::Display) -> Error {
    Error::Unsupported(m.to_string())
}

fn bytes<T: bytemuck::Pod>(v: &[T]) -> &[u8] {
    bytemuck::cast_slice(v)
}

impl Gpu {
    fn new() -> Result<Gpu> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            ..Default::default()
        }))
        .map_err(|e| unsupported(format!("no GPU adapter: {e}")))?;
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err(unsupported(format!("the only adapter, {}, is a software renderer", info.name)));
        }
        let limits = adapter.limits();
        let f64 = adapter.features().contains(wgpu::Features::SHADER_F64);
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("graphbuff"),
            required_features: if f64 { wgpu::Features::SHADER_F64 } else { wgpu::Features::empty() },
            required_limits: wgpu::Limits {
                max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
                max_buffer_size: limits.max_buffer_size,
                max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage.min(8),
                ..wgpu::Limits::downlevel_defaults()
            },
            ..Default::default()
        }))
        .map_err(|e| unsupported(format!("cannot open {}: {e}", info.name)))?;
        let failed = Arc::new(AtomicBool::new(false));
        let error = Arc::new(Mutex::new(None));
        {
            let (failed, error) = (failed.clone(), error.clone());
            device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
                failed.store(true, Relaxed);
                error.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(|| e.to_string());
            }));
        }
        let pipeline = |src: String, entry: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(entry),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let gpu = Gpu {
            propagate: pipeline(shaders::propagate(), "main"),
            propagate_heavy: pipeline(shaders::propagate(), "heavy"),
            mask: pipeline(shaders::mask(), "main"),
            bfs: pipeline(shaders::bfs(), "main"),
            wcc_hook: pipeline(shaders::wcc(), "hook"),
            wcc_jump: pipeline(shaders::wcc(), "jump"),
            scc_trim_mark: pipeline(shaders::scc(), "trim_mark"),
            scc_trim: pipeline(shaders::scc(), "trim"),
            scc_init: pipeline(shaders::scc(), "init"),
            scc_forward: pipeline(shaders::scc(), "forward"),
            scc_forward_jump: pipeline(shaders::scc(), "forward_jump"),
            scc_backward: pipeline(shaders::scc(), "backward"),
            scc_backward_jump: pipeline(shaders::scc(), "backward_jump"),
            scc_assign: pipeline(shaders::scc(), "assign"),
            triangles: pipeline(shaders::triangles(), "main"),
            page_rank: f64.then(|| pipeline(shaders::page_rank(), "main")),
            vectors: pipeline(shaders::vectors(), "main"),
            vector_patch: pipeline(shaders::vector_patch(), "main"),
            vector_pairs: pipeline(shaders::vector_pairs(), "main"),
            k1_init: pipeline(shaders::k1_coloring(), "init"),
            k1_color: pipeline(shaders::k1_coloring(), "color_round"),
            k1_release: pipeline(shaders::k1_coloring(), "release"),
            kcore_degree: pipeline(shaders::k_core(), "degree"),
            kcore_sweep: pipeline(shaders::k_core(), "sweep"),
            lp_vote: pipeline(shaders::label_propagation(), "vote"),
            lp_vote_wide: pipeline(shaders::label_propagation(), "vote_wide"),
            lp_apply: pipeline(shaders::label_propagation(), "apply"),
            lp_gather: pipeline(shaders::label_propagation(), "gather"),
            lm_decide: pipeline(shaders::louvain(), "decide"),
            lm_decide_wide: pipeline(shaders::louvain(), "decide_wide"),
            lm_scatter: pipeline(shaders::louvain(), "scatter"),
            kmeans: pipeline(shaders::kmeans(), "main"),
            vector_rows: Mutex::new(Vec::new()),
            graphs: Mutex::new(Vec::new()),
            max_binding: limits.max_storage_buffer_binding_size.min(limits.max_buffer_size),
            device,
            queue,
            info,
            exports: Mutex::new(Vec::new()),
            pool: Mutex::new(Vec::new()),
            failed,
            error,
        };
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).map_err(unsupported)?;
        if gpu.failed.load(Relaxed) {
            let e = gpu.error.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default();
            return Err(unsupported(format!("cannot build the GPU kernels: {e}")));
        }
        Ok(gpu)
    }

    fn ok(&self) -> bool {
        !self.failed.load(Relaxed)
    }

    /// A storage buffer holding `data` that lives as long as the export (a layout), or
    /// `None` if it is too large.
    fn upload(&self, label: &str, data: &[u8]) -> Option<wgpu::Buffer> {
        if data.len() as u64 > self.max_binding {
            return None;
        }
        let pad = [0u8; 4];
        let contents = if data.is_empty() { &pad[..] } else { data };
        Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage: wgpu::BufferUsages::STORAGE,
        }))
    }

    /// [`upload`](Self::upload) with `usage`.
    fn upload_with(&self, label: &str, data: &[u8], usage: wgpu::BufferUsages) -> Option<wgpu::Buffer> {
        if data.len() as u64 > self.max_binding {
            return None;
        }
        let pad = [0u8; 4];
        let contents = if data.is_empty() { &pad[..] } else { data };
        Some(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage }))
    }

    /// A buffer of at least `len` bytes with `usage`, from the pool if it has one.
    fn take(&self, label: &str, len: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        let size = len.max(4).next_multiple_of(4);
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = pool.iter().position(|b| b.size() == size && b.usage() == usage) {
            return pool.swap_remove(k);
        }
        drop(pool);
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    /// Returns buffers to the pool, which keeps the most recent `POOLED`.
    fn recycle(&self, buffers: impl IntoIterator<Item = wgpu::Buffer>) {
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        pool.extend(buffers);
        let extra = pool.len().saturating_sub(POOLED);
        pool.drain(..extra);
    }

    /// A storage buffer for one kernel call holding `data`, or `None` if it is too large.
    /// The copy is queued: it happens before work submitted later.
    fn input(&self, label: &str, data: &[u8]) -> Option<wgpu::Buffer> {
        if data.len() as u64 > self.max_binding {
            return None;
        }
        let b = self.take(label, data.len() as u64, SCRATCH);
        if !data.is_empty() {
            self.queue.write_buffer(&b, 0, data);
        }
        Some(b)
    }

    /// A zeroed storage buffer for one kernel call of `len` bytes (at least 4), or `None`
    /// if it is too large. The clearing is queued: it happens before work submitted later.
    fn zeroed(&self, label: &str, len: u64) -> Option<wgpu::Buffer> {
        if len > self.max_binding {
            return None;
        }
        let b = self.take(label, len, SCRATCH);
        let mut enc = self.encoder();
        enc.clear_buffer(&b, 0, None);
        self.queue.submit([enc.finish()]);
        Some(b)
    }

    fn params(&self, n: u32, arg: u32, skip_self: bool, slot: u32) -> wgpu::Buffer {
        self.params_raw([n, arg, u32::from(skip_self), slot])
    }

    /// The parameters `(n, arg, skip_self, slot)`, the third as a number.
    fn params_raw(&self, p: [u32; 4]) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytes(&p),
            usage: wgpu::BufferUsages::UNIFORM,
        })
    }

    /// The device copy of `csr`'s layout of type `t` (outgoing or incoming).
    fn layout(&self, csr: &Csr, t: u32, out: bool) -> Option<Arc<Layout>> {
        let export = {
            let mut exports = self.exports.lock().unwrap_or_else(|e| e.into_inner());
            let e = match exports.iter().position(|(id, _)| *id == csr.id()) {
                Some(k) => exports.remove(k).1,
                None => Arc::new(DeviceCsr::default()),
            };
            exports.push((csr.id(), e.clone()));
            if exports.len() > KEPT_EXPORTS {
                exports.remove(0);
            }
            e
        };
        let mut layouts = export.layouts.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(l) = layouts.get(&(t, out)) {
            return Some(l.clone());
        }
        let a = csr.adjacency(t, if out { Direction::Outgoing } else { Direction::Incoming });
        let heavy: Vec<u32> = (0..csr.node_count() as u32).filter(|&i| a.degree(i) > HEAVY as usize).collect();
        let l = Arc::new(Layout {
            offsets: self.upload("offsets", bytes(a.offsets()))?,
            targets: self.upload("targets", bytes(a.targets()))?,
            heavy: self.upload("heavy rows", bytes(&heavy))?,
            heavy_rows: heavy.len() as u32,
        });
        layouts.insert((t, out), l.clone());
        Some(l)
    }

    /// The layouts a node pulls from for a hop in `dir` over `types`, in the CPU's order:
    /// per type, outgoing then incoming; under `Both`, self-loops only on the outgoing side.
    fn pulls(&self, csr: &Csr, dir: Direction, types: &[u32]) -> Option<Vec<Pull>> {
        let (out, inc) = layouts(dir.reverse());
        let mut pulls = Vec::new();
        for &t in types {
            if out {
                pulls.push(Pull { layout: self.layout(csr, t, true)?, skip_self: false });
            }
            if inc {
                pulls.push(Pull { layout: self.layout(csr, t, false)?, skip_self: dir == Direction::Both });
            }
        }
        Some(pulls)
    }

    /// Records one dispatch of `pipeline` over `n` invocations, with `buffers` at bindings
    /// 1, 2, ….
    fn dispatch(
        &self,
        enc: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        params: &wgpu::Buffer,
        buffers: &[&wgpu::Buffer],
        n: u32,
    ) {
        let bound: Vec<(u32, &wgpu::Buffer)> = (1..).zip(buffers.iter().copied()).collect();
        self.dispatch_bound(enc, pipeline, params, &bound, n);
    }

    /// Records one dispatch of `pipeline` over `n` invocations, with the parameters at
    /// binding 0 and each of `buffers` at its binding. A pipeline's automatic layout has
    /// only the bindings its entry point uses.
    fn dispatch_bound(
        &self,
        enc: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        params: &wgpu::Buffer,
        buffers: &[(u32, &wgpu::Buffer)],
        n: u32,
    ) {
        if n == 0 {
            return;
        }
        let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() }];
        entries.extend(
            buffers.iter().map(|&(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() }),
        );
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let groups = n.div_ceil(256);
        let x = groups.min(65_535);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(x, groups.div_ceil(x), 1);
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default())
    }

    /// Submits `enc` after copying the first `len` bytes of each of `reads` out, waits,
    /// and returns them, mapped; `None` after a device error.
    fn finish(&self, mut enc: wgpu::CommandEncoder, reads: &[(&wgpu::Buffer, u64)]) -> Option<Vec<Readback<'_>>> {
        let staging: Vec<(wgpu::Buffer, u64)> = reads
            .iter()
            .map(|&(src, len)| {
                let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
                let b = self.take("readback", len, usage);
                enc.copy_buffer_to_buffer(src, 0, &b, 0, len.max(4).next_multiple_of(4));
                (b, len)
            })
            .collect();
        self.queue.submit([enc.finish()]);
        let (tx, rx) = mpsc::channel();
        for (k, (b, _)) in staging.iter().enumerate() {
            let tx = tx.clone();
            b.map_async(wgpu::MapMode::Read, .., move |r| {
                let _ = tx.send((k, r.is_ok()));
            });
        }
        drop(tx);
        if self.device.poll(wgpu::PollType::wait_indefinitely()).is_err() {
            self.fail("waiting for the device failed");
            return None;
        }
        let mapped = rx.iter().take(staging.len()).all(|(_, ok)| ok);
        if !mapped || !self.ok() {
            self.fail("reading a result back failed");
            return None;
        }
        Some(staging.into_iter().map(|(b, len)| Readback { gpu: self, buffer: Some(b), len: len as usize }).collect())
    }

    /// The device copy of `rows` (the last [`KEPT_EXPORTS`] are kept), or `None` if it is
    /// too large.
    fn vector_rows(&self, rows: &VectorRows) -> Option<Arc<wgpu::Buffer>> {
        let mut kept = self.vector_rows.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = kept.iter().position(|(id, _)| *id == rows.id()) {
            let entry = kept.remove(k);
            let b = entry.1.clone();
            kept.push(entry);
            return Some(b);
        }
        // A copy of an earlier value, brought up to date with the rows changed since.
        let earlier =
            rows.changed_since().find_map(|(id, at)| kept.iter().find(|(k, _)| *k == id).map(|(_, b)| (b.clone(), at)));
        let b = match earlier {
            Some((earlier, at)) => self.patched_rows(&earlier, rows, at)?,
            None => {
                // Column by column (see the shader).
                let (n, d) = (rows.len(), rows.dims());
                let mut columns = vec![0f32; n * d];
                for (i, row) in rows.data().chunks_exact(d).enumerate() {
                    for (k, x) in row.iter().enumerate() {
                        columns[k * n + i] = *x;
                    }
                }
                self.upload_with("vector rows", bytes(&columns), VECTOR_ROWS)?
            }
        };
        let b = Arc::new(b);
        kept.push((rows.id(), b.clone()));
        if kept.len() > KEPT_EXPORTS {
            kept.remove(0);
        }
        Some(b)
    }

    /// A device copy of `rows` made from `earlier`, the copy of a value it was patched
    /// from: copied on the device, then the rows at `at` written.
    fn patched_rows(&self, earlier: &wgpu::Buffer, rows: &VectorRows, at: &[u32]) -> Option<wgpu::Buffer> {
        let (n, d) = (rows.len(), rows.dims());
        let len = (n * d * 4) as u64;
        if len > self.max_binding || earlier.size() != len.max(4) {
            return None;
        }
        let b = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vector rows"),
            size: len,
            usage: VECTOR_ROWS,
            mapped_at_creation: false,
        });
        let mut values = Vec::with_capacity(at.len() * d);
        for &r in at {
            values.extend_from_slice(&rows.data()[r as usize * d..(r as usize + 1) * d]);
        }
        let at_buf = self.input("vector patch rows", bytes(at))?;
        let values_buf = self.input("vector patch values", bytes(&values))?;
        let writes = (at.len() * d) as u32;
        let params = self.params(writes, d as u32, false, n as u32);
        let mut enc = self.encoder();
        enc.copy_buffer_to_buffer(earlier, 0, &b, 0, len);
        self.dispatch(&mut enc, &self.vector_patch, &params, &[&b, &at_buf, &values_buf], writes);
        self.queue.submit([enc.finish()]);
        // Later work runs after this submission, so the buffers can be reused.
        self.recycle([at_buf, values_buf]);
        Some(b)
    }

    fn vector_scores(&self, rows: &VectorRows, query: &[f64], similarity: VectorSimilarity) -> Option<Vec<f64>> {
        let n = rows.len();
        if n == 0 {
            return Some(Vec::new());
        }
        let device_rows = self.vector_rows(rows)?;
        let q: Vec<f32> = query.iter().map(|x| *x as f32).collect();
        let query_buf = self.input("vector query", bytes(&q))?;
        let out = self.zeroed("vector scores", n as u64 * 4)?;
        let slot = match similarity {
            VectorSimilarity::Cosine => 0,
            VectorSimilarity::Euclidean => 1,
        };
        let params = self.params(n as u32, rows.dims() as u32, false, slot);
        let mut enc = self.encoder();
        self.dispatch(&mut enc, &self.vectors, &params, &[&device_rows, &query_buf, &out], n as u32);
        let read = self.finish(enc, &[(&out, n as u64 * 4)])?;
        let values: Vec<f32> = read[0].get();
        drop(read);
        self.recycle([query_buf, out]);
        Some(values.into_iter().map(f64::from).collect())
    }

    /// The scores of every row of `rows` against each of rows `queries` as the query, in
    /// `f32` (see the shader), query by query.
    fn vector_pairs(&self, rows: &VectorRows, queries: Range<usize>, similarity: VectorSimilarity) -> Option<Vec<f32>> {
        let n = rows.len();
        let count = queries.len() * n;
        if count == 0 {
            return Some(Vec::new());
        }
        if count > u32::MAX as usize || count as u64 * 4 > self.max_binding {
            return None;
        }
        let device_rows = self.vector_rows(rows)?;
        let out = self.zeroed("vector pair scores", count as u64 * 4)?;
        let slot = match similarity {
            VectorSimilarity::Cosine => 0,
            VectorSimilarity::Euclidean => 1,
        };
        let params = self.params_raw([count as u32, rows.dims() as u32, n as u32, slot]);
        let slice = self.params_raw([queries.start as u32, 0, 0, 0]);
        let mut enc = self.encoder();
        self.dispatch_bound(&mut enc, &self.vector_pairs, &params, &[(1, &device_rows), (2, &out), (3, &slice)], count as u32);
        let read = self.finish(enc, &[(&out, count as u64 * 4)])?;
        let values: Vec<f32> = read[0].get();
        drop(read);
        self.recycle([out]);
        Some(values)
    }

    fn fail(&self, m: &str) {
        self.failed.store(true, Relaxed);
        self.error.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(|| m.to_string());
    }

    fn propagate(&self, csr: &Csr, counts: &[u64], dir: Direction, types: &[u32]) -> Option<Result<Vec<u64>>> {
        self.walk(csr, counts, &[Hop { dir, types, mask: None }])
    }

    /// Walk counts over `hops`, kept on the device between hops (two buffers in turn).
    fn walk(&self, csr: &Csr, counts: &[u64], hops: &[Hop<'_>]) -> Option<Result<Vec<u64>>> {
        let n = csr.node_count();
        let len = n as u64 * 8;
        let mut cur = self.input("counts", bytes(counts))?;
        let mut next = self.zeroed("counts", len)?;
        let flags = self.zeroed("flags", 4)?;
        let mut enc = self.encoder();
        let mut keep = Vec::new(); // masks and parameters, alive until submitted
        for hop in hops {
            enc.clear_buffer(&next, 0, None);
            for p in self.pulls(csr, hop.dir, hop.types)? {
                let l = &p.layout;
                let params = self.params(n as u32, 0, p.skip_self, 0);
                let bufs = [&l.offsets, &l.targets, &cur, &next, &flags, &l.heavy];
                self.dispatch(&mut enc, &self.propagate, &params, &bufs[..5], n as u32);
                if l.heavy_rows > 0 {
                    // A workgroup per heavy row: `dispatch` counts invocations.
                    let params = self.params(l.heavy_rows, 0, p.skip_self, 0);
                    self.dispatch(&mut enc, &self.propagate_heavy, &params, &bufs, l.heavy_rows * 256);
                }
            }
            if let Some(m) = hop.mask {
                let mask = self.input("mask", bytes(m.words()))?;
                let params = self.params(n as u32, 0, false, 0);
                self.dispatch(&mut enc, &self.mask, &params, &[&mask, &next], n as u32);
                keep.push(mask);
            }
            std::mem::swap(&mut cur, &mut next);
        }
        let out = self.finish(enc, &[(&cur, len), (&flags, 4)])?;
        self.recycle(keep.into_iter().chain([cur, next, flags]));
        if out[1].word() != 0 {
            return Some(Err(unsupported("a walk count overflows a 64-bit integer; aggregate the rows instead")));
        }
        Some(Ok(out[0].get()))
    }

    fn bfs(&self, csr: &Csr, sources: &[u32], dir: Direction, types: &[u32], max_depth: u32) -> Option<Vec<u32>> {
        let n = csr.node_count();
        let mut depth = vec![u32::MAX; n];
        for &s in sources {
            depth[s as usize] = 0;
        }
        // Pull: a node is reached from the nodes a hop in `dir` comes from. Self-loops
        // never reach an unreached node, so none are skipped.
        let pulls = self.pulls(csr, dir, types)?;
        let depth_buf = self.input("depth", bytes(&depth))?;
        let mut level = 0;
        while level < max_depth {
            let batch = BATCH.min(max_depth - level);
            let changed = self.zeroed("changed", u64::from(batch) * 4)?;
            let mut enc = self.encoder();
            for b in 0..batch {
                // Each level counts the nodes it reaches into its own slot.
                let params = self.params(n as u32, level + b + 1, false, b);
                for p in &pulls {
                    let bufs = [&p.layout.offsets, &p.layout.targets, &depth_buf, &changed];
                    self.dispatch(&mut enc, &self.bfs, &params, &bufs, n as u32);
                }
            }
            let out = self.finish(enc, &[(&changed, u64::from(batch) * 4)])?;
            let per_level: Vec<u32> = out[0].get();
            level += batch;
            if per_level.contains(&0) {
                break; // a level reached no node: so will every later one
            }
        }
        let enc = self.encoder();
        let out = self.finish(enc, &[(&depth_buf, n as u64 * 4)])?;
        Some(out[0].get())
    }

    fn page_rank(
        &self,
        csr: &Csr,
        types: &[u32],
        dir: Direction,
        damping: f64,
        max_iterations: u32,
        tolerance: f64,
    ) -> Option<(Vec<f64>, u32, bool)> {
        let pipeline = self.page_rank.as_ref()?;
        let n = csr.node_count();
        let base = 1.0 - damping;
        let degree: Vec<u32> = (0..n as u32).map(|i| types.iter().map(|&t| hop_degree(csr, t, dir, i)).sum()).collect();
        let pulls = self.pulls(csr, dir, types)?;
        let share_buf = self.zeroed("share", n as u64 * 8)?;
        let sum = self.zeroed("sum", n as u64 * 8)?;
        let mut score = vec![base; n];
        let mut iterations = 0;
        // As `CpuKernels::page_rank`, with each node's sum of shares taken on the device.
        while iterations < max_iterations {
            iterations += 1;
            let share: Vec<f64> =
                score.iter().zip(&degree).map(|(&s, &d)| if d == 0 { 0.0 } else { s / f64::from(d) }).collect();
            if n > 0 {
                self.queue.write_buffer(&share_buf, 0, bytes(&share));
            }
            let mut enc = self.encoder();
            enc.clear_buffer(&sum, 0, None);
            for p in &pulls {
                let params = self.params(n as u32, 0, p.skip_self, 0);
                let bufs = [&p.layout.offsets, &p.layout.targets, &share_buf, &sum];
                self.dispatch(&mut enc, pipeline, &params, &bufs, n as u32);
            }
            let out = self.finish(enc, &[(&sum, n as u64 * 8)])?;
            let sums: Vec<f64> = out[0].get();
            let next: Vec<f64> = sums.iter().map(|&s| base + damping * s).collect();
            let moved = next.iter().zip(&score).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            score = next;
            if moved <= tolerance {
                return Some((score, iterations, true));
            }
        }
        Some((score, iterations, false))
    }

    fn wcc(&self, csr: &Csr, types: &[u32]) -> Option<Vec<u32>> {
        let n = csr.node_count();
        let outs: Vec<Arc<Layout>> = types.iter().map(|&t| self.layout(csr, t, true)).collect::<Option<_>>()?;
        let init: Vec<u32> = (0..n as u32).collect();
        let labels = self.input("labels", bytes(&init))?;
        let changed = self.zeroed("changed", 4)?;
        let params = self.params(n as u32, 0, false, 0);
        loop {
            let mut enc = self.encoder();
            enc.clear_buffer(&changed, 0, None);
            for _ in 0..BATCH {
                for l in &outs {
                    let bufs = [&l.offsets, &l.targets, &labels, &changed];
                    self.dispatch(&mut enc, &self.wcc_hook, &params, &bufs, n as u32);
                }
                // The jump pass uses only the labels and the flag.
                self.dispatch_bound(&mut enc, &self.wcc_jump, &params, &[(3, &labels), (4, &changed)], n as u32);
            }
            let out = self.finish(enc, &[(&changed, 4)])?;
            if out[0].word() == 0 {
                break;
            }
        }
        let out = self.finish(self.encoder(), &[(&labels, n as u64 * 4)])?;
        Some(out[0].get())
    }

    /// Strongly connected components by forward–backward colouring with trimming (see the
    /// shader), [`BATCH`] sweeps per submission. Components are the same in both
    /// directions, so this reads both layouts of every type whatever the direction. After
    /// [`SCC_SWEEPS`] sweeps, `cpu` finds the components of the nodes left, in the subgraph
    /// they induce: every component found so far is whole, so the others lie inside it.
    fn scc(&self, csr: &Csr, types: &[u32], cpu: &CpuKernels) -> Option<Vec<u32>> {
        const NONE: u32 = u32::MAX;
        let n = csr.node_count();
        if n == 0 {
            return Some(Vec::new());
        }
        let layouts = |out: bool| types.iter().map(|&t| self.layout(csr, t, out)).collect::<Option<Vec<_>>>();
        let (outs, ins) = (layouts(true)?, layouts(false)?);
        let comp = self.input("components", bytes(&vec![NONE; n]))?;
        let color = self.zeroed("colours", n as u64 * 4)?;
        let back = self.zeroed("back colours", n as u64 * 4)?;
        let has = self.zeroed("trim bits", n as u64 * 4)?;
        let counts = self.zeroed("counts", u64::from(BATCH) * 4)?;
        let state = [(3, &comp), (4, &color), (5, &back), (6, &has), (7, &counts)];
        let mut sweeps = 0;
        // Records `k` sweeps of `sweep` (given its slot) and returns each one's count.
        let run = |sweeps: &mut u32, k: u32, sweep: &dyn Fn(&mut wgpu::CommandEncoder, u32)| {
            let mut enc = self.encoder();
            enc.clear_buffer(&counts, 0, None);
            for b in 0..k {
                sweep(&mut enc, b);
            }
            *sweeps += k;
            let out = self.finish(enc, &[(&counts, u64::from(k) * 4)])?;
            Some(out[0].get::<u32>())
        };
        // One dispatch, with the bindings of `state` it uses (an entry point's automatic
        // layout has only those) and the rows of `layout`.
        let pass = |enc: &mut wgpu::CommandEncoder, pipeline, uses: &[u32], arg, slot, layout: Option<&Arc<Layout>>| {
            let params = self.params(n as u32, arg, false, slot);
            let mut bufs: Vec<(u32, &wgpu::Buffer)> = state.iter().filter(|(b, _)| uses.contains(b)).copied().collect();
            if let Some(l) = layout {
                bufs.extend([(1, &l.offsets), (2, &l.targets)]);
            }
            self.dispatch_bound(enc, pipeline, &params, &bufs, n as u32);
        };
        let mut left = n;
        'rounds: while left > 0 && sweeps < SCC_SWEEPS {
            // Trim until a sweep finds no node without a predecessor or a successor.
            loop {
                let found = run(&mut sweeps, BATCH, &|enc, b| {
                    for l in &ins {
                        pass(enc, &self.scc_trim_mark, &[3, 6], 1, b, Some(l));
                    }
                    for l in &outs {
                        pass(enc, &self.scc_trim_mark, &[3, 6], 2, b, Some(l));
                    }
                    pass(enc, &self.scc_trim, &[3, 6, 7], 0, b, None);
                })?;
                left -= found.iter().map(|&c| c as usize).sum::<usize>();
                if left == 0 || found.contains(&0) {
                    break;
                }
                if sweeps >= SCC_SWEEPS {
                    break 'rounds;
                }
            }
            if left == 0 {
                break;
            }
            // Colour forward from the smallest node reaching each node, then backward.
            let mut first = true;
            let phases = [
                (&ins, &self.scc_forward, [3, 4, 7].as_slice(), &self.scc_forward_jump, [3, 4, 7].as_slice()),
                (&outs, &self.scc_backward, &[3, 4, 5, 7], &self.scc_backward_jump, &[3, 5, 7]),
            ];
            for (lists, step, step_uses, jump, jump_uses) in phases {
                loop {
                    let start = std::mem::take(&mut first);
                    let changed = run(&mut sweeps, BATCH, &|enc, b| {
                        if start && b == 0 {
                            pass(enc, &self.scc_init, &[4, 5], 0, 0, None);
                        }
                        for l in lists {
                            pass(enc, step, step_uses, 0, b, Some(l));
                        }
                        pass(enc, jump, jump_uses, 0, b, None);
                    })?;
                    if changed.contains(&0) {
                        break;
                    }
                    if sweeps >= SCC_SWEEPS {
                        break 'rounds;
                    }
                }
            }
            let found = run(&mut sweeps, 1, &|enc, _| pass(enc, &self.scc_assign, &[3, 4, 5, 7], 0, 0, None))?;
            left -= found[0] as usize;
        }
        let out = self.finish(self.encoder(), &[(&comp, n as u64 * 4)])?;
        let mut comp_host: Vec<u32> = out[0].get();
        drop(out);
        self.recycle([comp, color, back, has, counts]);
        if left > 0 {
            let mut keep = Bits::new(n);
            for (j, &c) in comp_host.iter().enumerate() {
                keep.set(j as u32, c == NONE);
            }
            let kept: Vec<u32> = keep.iter().collect();
            let sub = csr.induced(&keep);
            let names = csr.types();
            let sub_types: Vec<u32> = types.iter().filter_map(|&t| sub.type_id(&names[t as usize])).collect();
            for (s, c) in cpu.scc(&sub, &sub_types, Direction::Outgoing).into_iter().enumerate() {
                comp_host[kept[s] as usize] = kept[c as usize];
            }
        }
        Some(comp_host)
    }

    fn triangles(&self, n: usize, offsets: &[usize], targets: &[u32]) -> Option<Vec<u64>> {
        let offs: Vec<u32> = offsets.iter().map(|&o| u32::try_from(o).ok()).collect::<Option<_>>()?;
        let off_buf = self.upload("offsets", bytes(&offs))?;
        let tgt_buf = self.upload("targets", bytes(targets))?;
        let counts = self.zeroed("counts", n as u64 * 4)?;
        let flags = self.zeroed("flags", 4)?;
        let degree = |u: usize| (offsets[u + 1] - offsets[u]) as u64;
        // Node ranges of about `TRIANGLE_SLICE` entries read, one submission each.
        let mut start = 0;
        while start < n {
            let mut work = 0u64;
            let mut end = start;
            while end < n && (end == start || work < TRIANGLE_SLICE) {
                let row = &targets[offsets[end]..offsets[end + 1]];
                work += row.iter().map(|&v| row.len() as u64 + degree(v as usize)).sum::<u64>() + 1;
                end += 1;
            }
            let mut enc = self.encoder();
            let params = self.params((end - start) as u32, start as u32, false, 0);
            let bufs = [&off_buf, &tgt_buf, &counts, &flags];
            self.dispatch(&mut enc, &self.triangles, &params, &bufs, (end - start) as u32);
            self.queue.submit([enc.finish()]);
            if self.device.poll(wgpu::PollType::wait_indefinitely()).is_err() || !self.ok() {
                self.fail("the triangle kernel failed");
                return None;
            }
            start = end;
        }
        let out = self.finish(self.encoder(), &[(&counts, n as u64 * 4), (&flags, 4)])?;
        if out[1].word() != 0 {
            return None; // a count passed 2^32 - 1: the CPU counts in 64 bits
        }
        Some(out[0].get::<u32>().into_iter().map(u64::from).collect())
    }
}

// ---------------------------------------------------------------------------------------
// Undirected views: colouring, core values, label propagation; k-means
// ---------------------------------------------------------------------------------------

impl Gpu {
    /// The device copy of `graph` (the last [`KEPT_EXPORTS`] are kept), or `None` if it is
    /// too large.
    fn graph(&self, graph: &UndirectedGraph) -> Option<Arc<DeviceGraph>> {
        let mut kept = self.graphs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = kept.iter().position(|(id, _)| *id == graph.id()) {
            let entry = kept.remove(k);
            let g = entry.1.clone();
            kept.push(entry);
            return Some(g);
        }
        let offsets: Vec<u32> = graph.offsets().iter().map(|&o| u32::try_from(o).ok()).collect::<Option<_>>()?;
        let g = Arc::new(DeviceGraph {
            offsets: self.upload("view offsets", bytes(&offsets))?,
            targets: self.upload("view targets", bytes(graph.targets()))?,
            weights: OnceLock::new(),
        });
        kept.push((graph.id(), g.clone()));
        if kept.len() > KEPT_EXPORTS {
            kept.remove(0);
        }
        Some(g)
    }

    /// Jones–Plassmann rounds, as `CpuKernels::k1_coloring`: a node takes its colour once
    /// every neighbour above it has one. [`BATCH`] rounds per submission.
    fn k1_coloring(&self, graph: &UndirectedGraph, seed: u64) -> Option<Vec<u32>> {
        let n = graph.node_count();
        if n == 0 {
            return Some(Vec::new());
        }
        let g = self.graph(graph)?;
        // The CPU's priorities: degree, then the draw, then the lower index, high to low.
        let mut rng = SplitMix64::new(seed);
        let keys: Vec<[u32; 4]> = (0..n as u32)
            .map(|i| {
                let draw = rng.next_u64();
                [simple_degree(graph, i), (draw >> 32) as u32, draw as u32, !i]
            })
            .collect();
        let keys = self.input("priorities", bytes(&keys))?;
        let color = self.input("colours", bytes(&vec![u32::MAX; n]))?;
        let waiting = self.zeroed("waiting", n as u64 * 4)?;
        let counts = self.zeroed("coloured", u64::from(BATCH) * 4)?;
        let rows = [(1, &g.offsets), (2, &g.targets), (3, &keys)];
        let mut enc = self.encoder();
        let params = self.params(n as u32, 0, false, 0);
        self.dispatch_bound(&mut enc, &self.k1_init, &params, &[rows[0], rows[1], rows[2], (5, &waiting)], n as u32);
        let mut done = 0;
        while done < n {
            enc.clear_buffer(&counts, 0, None);
            for b in 0..BATCH {
                let params = self.params(n as u32, 0, false, b);
                let round = [rows[0], rows[1], rows[2], (4, &color), (5, &waiting), (6, &counts)];
                self.dispatch_bound(&mut enc, &self.k1_color, &params, &round, n as u32);
                self.dispatch_bound(&mut enc, &self.k1_release, &params, &round[..5], n as u32);
            }
            let out = self.finish(std::mem::replace(&mut enc, self.encoder()), &[(&counts, u64::from(BATCH) * 4)])?;
            let coloured: usize = out[0].get::<u32>().iter().map(|&c| c as usize).sum();
            if coloured == 0 {
                return None; // cannot happen: the highest uncoloured node is always ready
            }
            done += coloured;
        }
        let out = self.finish(enc, &[(&color, n as u64 * 4)])?;
        let colors = out[0].get();
        drop(out);
        self.recycle([keys, color, waiting, counts]);
        Some(colors)
    }

    /// Core values by h-index sweeps (see the shader), [`BATCH`] per submission; `None`
    /// after [`KCORE_SWEEPS`] without convergence.
    fn k_core(&self, graph: &UndirectedGraph) -> Option<Vec<u32>> {
        let n = graph.node_count();
        if n == 0 {
            return Some(Vec::new());
        }
        let g = self.graph(graph)?;
        let values = self.zeroed("core values", n as u64 * 4)?;
        let mut awake = self.input("awake", bytes(&vec![1u32; n]))?;
        let mut next = self.zeroed("awake", n as u64 * 4)?;
        let changed = self.zeroed("changed", u64::from(BATCH) * 4)?;
        let mut enc = self.encoder();
        let params = self.params(n as u32, 0, false, 0);
        self.dispatch_bound(
            &mut enc,
            &self.kcore_degree,
            &params,
            &[(1, &g.offsets), (2, &g.targets), (3, &values)],
            n as u32,
        );
        let mut sweeps = 0;
        loop {
            if sweeps >= KCORE_SWEEPS {
                return None;
            }
            enc.clear_buffer(&changed, 0, None);
            for b in 0..BATCH {
                enc.clear_buffer(&next, 0, None);
                let params = self.params(n as u32, 0, false, b);
                let bufs = [(1, &g.offsets), (2, &g.targets), (3, &values), (4, &awake), (5, &next), (6, &changed)];
                self.dispatch_bound(&mut enc, &self.kcore_sweep, &params, &bufs, n as u32);
                std::mem::swap(&mut awake, &mut next);
            }
            sweeps += BATCH;
            let out = self.finish(std::mem::replace(&mut enc, self.encoder()), &[(&changed, u64::from(BATCH) * 4)])?;
            if out[0].get::<u32>().contains(&0) {
                break; // a sweep changed nothing: every value is its core value
            }
        }
        let out = self.finish(enc, &[(&values, n as u64 * 4)])?;
        let core = out[0].get();
        drop(out);
        self.recycle([values, awake, next, changed]);
        Some(core)
    }

    /// The device copy of `graph`'s weights in whole units and the unit's exponent
    /// ([`integer_weights`]), made on first use.
    fn unit_weights<'g>(&self, graph: &UndirectedGraph, g: &'g DeviceGraph) -> Option<(&'g wgpu::Buffer, i32)> {
        g.weights
            .get_or_init(|| {
                integer_weights(graph).and_then(|(w, s)| Some((self.upload("view weights", bytes(&w))?, s)))
            })
            .as_ref()
            .map(|(b, s)| (b, *s))
    }

    /// One iteration of label propagation, class by class: rows of at most [`LP_ROW`]
    /// entries vote on the GPU in integer units ([`integer_weights`]; `None` without them),
    /// an invocation each up to [`LP_NARROW`] entries and a workgroup each above, and
    /// longer ones on `cpu` from the labels their neighbours have on the device. Ties are
    /// ranked as on the CPU, for `seed`. `labels` is written only on success.
    fn label_propagation_step(
        &self,
        graph: &UndirectedGraph,
        classes: &[Vec<u32>],
        labels: &mut [u32],
        seed: u64,
        cpu: &CpuKernels,
    ) -> Option<usize> {
        let n = graph.node_count();
        if labels.len() != n || classes.iter().flatten().any(|&v| v as usize >= n) {
            return None; // the CPU's call panics
        }
        let g = self.graph(graph)?;
        let (weights, _) = self.unit_weights(graph, &g)?;
        /// One class: its short rows (a range of `short`, the narrow ones first, then
        /// `wide` of them), its long rows, and their neighbours (a range of `around`).
        struct Part {
            short: Range<usize>,
            wide: usize,
            long: Vec<u32>,
            around: Range<usize>,
        }
        let offsets = graph.offsets();
        let (mut short, mut around, mut parts) = (Vec::new(), Vec::new(), Vec::new());
        for class in classes {
            let (s0, a0) = (short.len(), around.len());
            let (mut wide, mut long) = (Vec::new(), Vec::new());
            for &v in class {
                let len = offsets[v as usize + 1] - offsets[v as usize];
                if len > LP_ROW {
                    long.push(v);
                    around.extend_from_slice(graph.neighbors(v));
                } else if len > LP_NARROW {
                    wide.push(v);
                } else {
                    short.push(v);
                }
            }
            let w = wide.len();
            short.extend(wide);
            parts.push(Part { short: s0..short.len(), wide: w, long, around: a0..around.len() });
        }
        // `vote_wide` takes a workgroup of 256 invocations per row, counted in 32 bits.
        if short.len() > u32::MAX as usize
            || around.len() > u32::MAX as usize
            || parts.iter().any(|p| p.wide > (u32::MAX / 256) as usize)
        {
            return None;
        }
        let widest = parts.iter().map(|p| p.short.len()).max().unwrap_or(0) as u64;
        let gathered_len = parts.iter().map(|p| p.around.len()).max().unwrap_or(0) as u64;
        let labels_buf = self.input("labels", bytes(labels))?;
        let short_buf = self.input("class rows", bytes(&short))?;
        let around_buf = self.input("long-row neighbours", bytes(&around))?;
        let out = self.zeroed("votes", widest * 8)?;
        let gathered = self.zeroed("gathered labels", gathered_len * 4)?;
        let changed = self.zeroed("changed", 4)?;
        // The labels the long rows read, exact where they read them.
        let mut mirror = if around.is_empty() { Vec::new() } else { labels.to_vec() };
        let mut cpu_changed = 0;
        let mut enc = self.encoder();
        for part in &parts {
            let count = part.short.len() as u32;
            let (narrow, wide) = (count - part.wide as u32, part.wide as u32);
            let start = part.short.start as u32;
            let vote = [(1, &g.offsets), (2, &g.targets), (3, weights), (4, &labels_buf), (5, &short_buf), (6, &out)];
            let params = self.params_raw([narrow, start, tie_key(seed), 0]);
            self.dispatch_bound(&mut enc, &self.lp_vote, &params, &vote, narrow);
            if wide > 0 {
                // A workgroup per row: `dispatch_bound` counts invocations.
                let params = self.params_raw([wide, start + narrow, tie_key(seed), narrow]);
                self.dispatch_bound(&mut enc, &self.lp_vote_wide, &params, &vote, wide * 256);
            }
            let params = self.params_raw([count, start, tie_key(seed), 0]);
            if !part.long.is_empty() {
                // The long rows read the labels as they are before the class.
                let len = part.around.len() as u32;
                let gather = self.params_raw([len, part.around.start as u32, 0, 0]);
                let bufs = [(4, &labels_buf), (5, &around_buf), (6, &gathered)];
                self.dispatch_bound(&mut enc, &self.lp_gather, &gather, &bufs, len);
                let enc_class = std::mem::replace(&mut enc, self.encoder());
                let read = self.finish(enc_class, &[(&gathered, u64::from(len) * 4)])?;
                for (&u, &l) in around[part.around.clone()].iter().zip(&read[0].get::<u32>()) {
                    mirror[u as usize] = l;
                }
                drop(read);
                let before: Vec<u32> = part.long.iter().map(|&v| mirror[v as usize]).collect();
                cpu_changed += cpu.label_propagation_step(graph, std::slice::from_ref(&part.long), &mut mirror, seed);
                for (&v, b) in part.long.iter().zip(before) {
                    let l = mirror[v as usize];
                    if l != b {
                        // Queued: written before the next submission.
                        self.queue.write_buffer(&labels_buf, u64::from(v) * 4, bytes(&[l]));
                    }
                }
            }
            let apply = [(4, &labels_buf), (5, &short_buf), (6, &out), (7, &changed)];
            self.dispatch_bound(&mut enc, &self.lp_apply, &params, &apply, count);
        }
        let read = self.finish(enc, &[(&labels_buf, n as u64 * 4), (&changed, 4)])?;
        labels.copy_from_slice(&read[0].get::<u32>());
        let gpu_changed = read[1].word() as usize;
        drop(read);
        self.recycle([labels_buf, short_buf, around_buf, out, gathered, changed]);
        Some(gpu_changed + cpu_changed)
    }

    /// Device state for one [`Kernels::louvain_local_moving`] call over `graph` with
    /// `classes`, or `None` if it must run on the CPU: weights without whole units
    /// ([`integer_weights`]), strengths or twice the total weight of 2^32 units or more, a
    /// gain factor that is not a normal `f32`, or buffers the device cannot hold.
    fn local_moving<'g>(
        &'g self,
        graph: &'g UndirectedGraph,
        classes: &[Vec<u32>],
        gamma: f64,
    ) -> Option<LocalMovingGpu<'g>> {
        let n = graph.node_count();
        let m = graph.total_weight();
        if n == 0 || !m.is_finite() || m <= 0.0 || classes.iter().flatten().any(|&v| v as usize >= n) {
            return None;
        }
        let g = self.graph(graph)?;
        let (_, s) = self.unit_weights(graph, &g)?;
        let unit = 2f64.powi(s);
        const LIMIT: f64 = 4_294_967_296.0;
        if 2.0 * m * unit >= LIMIT {
            return None;
        }
        let mut kf = Vec::with_capacity(n);
        for i in 0..n as u32 {
            let k = graph.strength(i);
            let f = gain_factor(gamma, k, m);
            let f32_ = f as f32;
            if !(f32_.is_finite() && (f == 0.0 || f32_.is_normal())) {
                return None;
            }
            kf.push([(k * unit) as u32, f32_.to_bits()]);
        }
        let offsets = graph.offsets();
        let (mut short, mut parts) = (Vec::new(), Vec::new());
        for class in classes {
            let start = short.len();
            let (mut wide, mut long) = (Vec::new(), Vec::new());
            for &v in class {
                let len = offsets[v as usize + 1] - offsets[v as usize];
                if len > LP_ROW {
                    long.push(v);
                } else if len > LP_NARROW {
                    wide.push(v);
                } else {
                    short.push(v);
                }
            }
            let narrow = short.len() - start;
            short.extend(wide);
            parts.push(ClassRows { short: start..short.len(), narrow, long });
        }
        if short.len() > u32::MAX as usize || parts.iter().any(|p| p.short.len() - p.narrow > (u32::MAX / 256) as usize)
        {
            return None;
        }
        let widest = parts.iter().map(|p| p.short.len()).max().unwrap_or(0) as u64;
        Some(LocalMovingGpu {
            gpu: self,
            graph,
            gamma,
            unit,
            kf: self.input("strengths and factors", bytes(&kf))?,
            nodes: self.input("class rows", bytes(&short))?,
            out: self.zeroed("proposals", widest * 16)?,
            community: self.zeroed("communities", n as u64 * 4)?,
            totals: self.zeroed("community totals", n as u64 * 4)?,
            g,
            short,
            parts,
            mirror: Vec::new(),
            failed: false,
            ran: false,
        })
    }

    /// The nearest centroid of each of `n` vectors of `d` values in `f32` (see the shader),
    /// from `columns` (the vectors column by column): per vector, the best centroid, and
    /// the best and second-best keys. Ranges of vectors of about [`KMEANS_SLICE`] work go
    /// in a submission each.
    fn kmeans(
        &self,
        columns: &[f32],
        n: usize,
        d: usize,
        centroids: &[f32],
        metric: KMeansMetric,
    ) -> Option<(Vec<u32>, Vec<[f32; 2]>)> {
        let k = centroids.len() / d;
        if n == 0 {
            return Some((Vec::new(), Vec::new()));
        }
        // The shader indexes values in 32 bits.
        if columns.len() > u32::MAX as usize || centroids.len() > u32::MAX as usize {
            return None;
        }
        let rows = self.input("k-means vectors", bytes(columns))?;
        let cents = self.input("centroids", bytes(centroids))?;
        let best = self.zeroed("nearest", n as u64 * 4)?;
        let scores = self.zeroed("nearest keys", n as u64 * 8)?;
        let slot = match metric {
            KMeansMetric::Cosine => 0,
            KMeansMetric::Euclidean => 1,
        };
        // Ranges of vectors of about `KMEANS_SLICE` work, one submission each.
        let step = (KMEANS_SLICE / (d * k) as u64).clamp(1, n as u64) as usize;
        for first in (0..n).step_by(step) {
            let count = step.min(n - first) as u32;
            let params = self.params_raw([count, d as u32, k as u32, slot]);
            let slice = self.params_raw([first as u32, n as u32, 0, 0]);
            let bufs = [(1, &rows), (2, &cents), (3, &best), (4, &scores), (5, &slice)];
            let mut enc = self.encoder();
            self.dispatch_bound(&mut enc, &self.kmeans, &params, &bufs, count);
            self.queue.submit([enc.finish()]);
            if self.device.poll(wgpu::PollType::wait_indefinitely()).is_err() || !self.ok() {
                self.fail("the k-means kernel failed");
                return None;
            }
        }
        let out = self.finish(self.encoder(), &[(&best, n as u64 * 4), (&scores, n as u64 * 8)])?;
        let r = (out[0].get(), out[1].get());
        drop(out);
        self.recycle([rows, cents, best, scores]);
        Some(r)
    }
}

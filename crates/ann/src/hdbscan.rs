//! HDBSCAN: density-based clusters of vectors, with noise.
//!
//! * [`clusters`] labels each vector with its cluster, or none for noise.
//! * Phases, with an interrupt check in each:
//!   1. core distances: the distance to the `samples`-th nearest other vector, from
//!      [`knn::top_k`];
//!   2. a minimum spanning tree of the mutual-reachability distances
//!      `max(core(a), core(b), d(a, b))`, by an exact O(n²) Prim, split over threads. A
//!      pair's distance is first bounded from below with 8-bit copies of the rows
//!      ([`Quantized`], a quarter of the memory, so that it stays in cache), and computed
//!      exactly only where the bound could improve the pair's edge;
//!   3. the single-linkage hierarchy, with the edges of one distance merged at once;
//!   4. the condensed tree of clusters of at least `min_cluster_size` vectors, and its
//!      stabilities, with `λ = 1 / distance`;
//!   5. the clusters of most stability (excess of mass), and the labels.
//! * Distance: Euclidean, or `1 - cos` between unit rows, from [`vector_row_score`].
//! * Determinism: the hierarchy depends only on which vectors are connected at each
//!   distance, not on which spanning tree was found; sums run in a fixed order. The result
//!   does not depend on the kernels or the number of threads.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Barrier, Mutex};

use graphbuff_core::{Kernels, Result, VectorRows, VectorSimilarity, vector_row_score};

use crate::knn;

/// The distance between `row` and `query` (another row in `f64`): Euclidean, or
/// `1 - dot` from 0 to 2 for cosine. The same both ways, bit for bit.
pub fn distance(row: &[f32], query: &[f64], measure: VectorSimilarity) -> f64 {
    let score = vector_row_score(row, query, measure);
    match measure {
        VectorSimilarity::Euclidean => score.max(0.0).sqrt(),
        VectorSimilarity::Cosine => (1.0 - score).clamp(0.0, 2.0),
    }
}

/// The HDBSCAN clusters of `rows` (unit length for cosine): per row, its cluster as the
/// smallest row index in it, or `None` for noise.
///
/// * `samples` (at least 1): the neighbours that set a row's core distance; with fewer
///   other rows, the farthest of them.
/// * `min_cluster_size` (at least 2): the smallest cluster.
/// * The root cluster (every row) can be chosen, if there are at least
///   `min_cluster_size` rows.
///
/// Work is split over `threads` threads (at least 1). `interrupt` is called between
/// phases and batches of work; its error ends the call.
pub fn clusters(
    kernels: &dyn Kernels,
    rows: &VectorRows,
    measure: VectorSimilarity,
    samples: usize,
    min_cluster_size: usize,
    threads: usize,
    interrupt: &dyn Fn() -> Result<()>,
) -> Result<Vec<Option<u32>>> {
    let n = rows.len();
    let min_size = min_cluster_size.max(2);
    if n < min_size {
        return Ok(vec![None; n]);
    }
    let core = core_distances(kernels, rows, measure, samples.max(1), threads, interrupt)?;
    interrupt()?;
    let edges = spanning_tree(rows, measure, &core, threads.max(1), interrupt)?;
    interrupt()?;
    let tree = Dendrogram::build(n, edges, interrupt)?;
    interrupt()?;
    let condensed = Condensed::build(&tree, min_size);
    Ok(condensed.labels())
}

fn row(rows: &VectorRows, i: usize) -> &[f32] {
    let d = rows.dims();
    &rows.data()[i * d..(i + 1) * d]
}

fn query(rows: &VectorRows, i: usize) -> Vec<f64> {
    row(rows, i).iter().map(|x| f64::from(*x)).collect()
}

/// Per row, the largest exact [`distance`] to its `samples` nearest others by
/// [`knn::top_k`]; 0 for a row alone.
fn core_distances(
    kernels: &dyn Kernels,
    rows: &VectorRows,
    measure: VectorSimilarity,
    samples: usize,
    threads: usize,
    interrupt: &dyn Fn() -> Result<()>,
) -> Result<Vec<f64>> {
    let found = knn::top_k(kernels, rows, measure, samples, 0.0, threads, interrupt)?;
    let mut core = Vec::with_capacity(rows.len());
    for (i, neighbours) in found.iter() {
        if i % 4096 == 4095 {
            interrupt()?;
        }
        let q = query(rows, i);
        core.push(neighbours.iter().map(|nb| distance(row(rows, nb.index as usize), &q, measure)).fold(0.0, f64::max));
    }
    Ok(core)
}

/// A spanning-tree edge: its mutual-reachability distance and its ends.
type Edge = (f64, u32, u32);

/// No more vertices: the workers of [`spanning_tree`] stop.
const STOP: u32 = u32::MAX;

/// The shared state of one [`spanning_tree`] call.
struct Prim<'a> {
    rows: &'a VectorRows,
    measure: VectorSimilarity,
    core: &'a [f64],
    quantized: Quantized,
    /// The vertices of each worker: `[t * per, (t + 1) * per)`.
    per: usize,
    /// The vertex last added to the tree, or [`STOP`].
    current: AtomicU32,
    /// Per worker, its nearest vertex outside the tree: (distance, vertex, tree end).
    nearest: Vec<Mutex<Edge>>,
    barrier: Barrier,
}

impl Prim<'_> {
    /// Worker `t`'s loop; the lead (worker 0) picks each next vertex, checks `interrupt`
    /// and returns the edges.
    fn run(&self, t: usize, lead: Option<&dyn Fn() -> Result<()>>) -> Result<Vec<Edge>> {
        let n = self.core.len();
        let range = (t * self.per).min(n)..((t + 1) * self.per).min(n);
        let len = range.len();
        let mut best = vec![f64::INFINITY; len];
        let mut from = vec![0u32; len];
        let mut done = vec![false; len];
        let mut edges = Vec::new();
        let mut failed = None;
        loop {
            let v = self.current.load(Ordering::Acquire);
            if v == STOP {
                break;
            }
            let v = v as usize;
            if range.contains(&v) {
                done[v - range.start] = true;
            }
            let q = query(self.rows, v);
            let mut local: Edge = (f64::INFINITY, STOP, 0);
            for k in 0..len {
                if done[k] {
                    continue;
                }
                let j = range.start + k;
                let floor = self.core[v].max(self.core[j]);
                if floor < best[k] && floor.max(self.quantized.lower(v, j, self.measure)) < best[k] {
                    let d = floor.max(distance(row(self.rows, j), &q, self.measure));
                    if d < best[k] {
                        best[k] = d;
                        from[k] = v as u32;
                    }
                }
                if best[k] < local.0 {
                    local = (best[k], j as u32, from[k]);
                }
            }
            *self.nearest[t].lock().expect("no worker panics") = local;
            self.barrier.wait();
            if let Some(interrupt) = lead {
                // The nearest of all: by distance, then the smaller vertex.
                let (d, j, end) = self
                    .nearest
                    .iter()
                    .map(|m| *m.lock().expect("no worker panics"))
                    .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
                    .expect("at least one worker");
                edges.push((d, end, j));
                let mut next = if edges.len() + 1 == n { STOP } else { j };
                if edges.len() % 256 == 0
                    && let Err(e) = interrupt()
                {
                    failed = Some(e);
                    next = STOP;
                }
                self.current.store(next, Ordering::Release);
            }
            self.barrier.wait();
        }
        match failed {
            Some(e) => Err(e),
            None => Ok(edges),
        }
    }
}

/// The `n - 1` edges of a minimum spanning tree of the mutual-reachability distances, by
/// Prim from row 0: each step adds the nearest row outside the tree (the smaller index on
/// a tie). Rows are split over `threads` workers, which meet twice per step.
fn spanning_tree(
    rows: &VectorRows,
    measure: VectorSimilarity,
    core: &[f64],
    threads: usize,
    interrupt: &dyn Fn() -> Result<()>,
) -> Result<Vec<Edge>> {
    let n = core.len();
    if n < 2 {
        return Ok(Vec::new());
    }
    let threads = threads.min(n);
    let prim = Prim {
        rows,
        measure,
        core,
        quantized: Quantized::new(rows),
        per: n.div_ceil(threads),
        current: AtomicU32::new(0),
        nearest: (0..threads).map(|_| Mutex::new((f64::INFINITY, STOP, 0))).collect(),
        barrier: Barrier::new(threads),
    };
    let prim = &prim;
    std::thread::scope(|scope| {
        let workers: Vec<_> = (1..threads).map(|t| scope.spawn(move || prim.run(t, None))).collect();
        let edges = prim.run(0, Some(interrupt));
        for w in workers {
            w.join().expect("spanning-tree thread panicked")?;
        }
        edges
    })
}

/// The rows in 8 bits per value, for lower bounds on their distances: row `a` is about
/// `scale[a]` times its codes, and `error[a]` bounds how far (Euclidean) it is from that.
struct Quantized {
    dims: usize,
    codes: Vec<i8>,
    scale: Vec<f64>,
    /// The squared norm of each row's codes, exact.
    codes_sq: Vec<i64>,
    error: Vec<f64>,
    /// The squared norm of each row, for cosine.
    norm_sq: Vec<f64>,
}

impl Quantized {
    fn new(rows: &VectorRows) -> Quantized {
        let (n, d) = (rows.len(), rows.dims());
        let mut q = Quantized {
            dims: d,
            codes: Vec::with_capacity(n * d),
            scale: Vec::with_capacity(n),
            codes_sq: Vec::with_capacity(n),
            error: Vec::with_capacity(n),
            norm_sq: Vec::with_capacity(n),
        };
        for i in 0..n {
            let r = row(rows, i);
            let max = r.iter().fold(0f64, |m, x| m.max(f64::from(*x).abs()));
            let scale = max / 127.0;
            let (mut sq, mut err, mut norm) = (0i64, 0f64, 0f64);
            for &x in r {
                let x = f64::from(x);
                let c = if scale > 0.0 { (x / scale).round().clamp(-127.0, 127.0) } else { 0.0 };
                q.codes.push(c as i8);
                sq += (c as i64) * (c as i64);
                err += (x - scale * c).powi(2);
                norm += x * x;
            }
            q.scale.push(scale);
            q.codes_sq.push(sq);
            // Some margin for the rounding of these sums.
            q.error.push(err.sqrt() * (1.0 + 1e-6) + max * 1e-12 * d as f64);
            q.norm_sq.push(norm);
        }
        q
    }

    /// At most the exact [`distance`] between rows `a` and `b`.
    fn lower(&self, a: usize, b: usize, measure: VectorSimilarity) -> f64 {
        let d = self.dims;
        let dot = dot_i8(&self.codes[a * d..(a + 1) * d], &self.codes[b * d..(b + 1) * d]);
        let (sa, sb) = (self.scale[a], self.scale[b]);
        let (pa, pb) = (sa * sa * self.codes_sq[a] as f64, sb * sb * self.codes_sq[b] as f64);
        // The codes' squared distance, less its rounding (relative to its parts).
        let sq = pa + pb - 2.0 * sa * sb * f64::from(dot) - 8.0 * f64::EPSILON * (pa + pb);
        // The triangle inequality: the rows are within their errors of their codes.
        let euclid = (sq.max(0.0).sqrt() - self.error[a] - self.error[b]).max(0.0);
        // The exact distance's own rounding is far below these margins.
        match measure {
            VectorSimilarity::Euclidean => euclid * (1.0 - 1e-9),
            // `1 - a·b` is half the squared distance plus `1 - (|a|² + |b|²) / 2`.
            VectorSimilarity::Cosine => {
                let gap = 1.0 - (self.norm_sq[a] + self.norm_sq[b]) / 2.0;
                (euclid * euclid / 2.0 + gap - 1e-9 - 1e-12 * d as f64).clamp(0.0, 2.0)
            }
        }
    }
}

/// The dot product of two rows of codes, exact.
fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let mut s = [0i32; 16];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..16 {
            s[i] += i32::from(x[i]) * i32::from(y[i]);
        }
    }
    s.iter().sum::<i32>() + ra.iter().zip(rb).map(|(x, y)| i32::from(*x) * i32::from(*y)).sum::<i32>()
}

/// The single-linkage hierarchy: leaves `0..n` are the rows; each inner node merges the
/// nodes that the edges of one distance connect.
struct Dendrogram {
    n: usize,
    /// Per node: its rows, the smallest of them, and (inner nodes) the merge distance.
    size: Vec<u32>,
    min: Vec<u32>,
    dist: Vec<f64>,
    /// Per node, where its children start in `kids`, and one past the last node's.
    offsets: Vec<usize>,
    /// The children of each node, by their smallest row.
    kids: Vec<u32>,
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let up = parent[parent[x as usize] as usize];
        parent[x as usize] = up;
        x = up;
    }
    x
}

impl Dendrogram {
    fn build(n: usize, mut edges: Vec<Edge>, interrupt: &dyn Fn() -> Result<()>) -> Result<Dendrogram> {
        edges.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut tree = Dendrogram {
            n,
            size: vec![1; n],
            min: (0..n as u32).collect(),
            dist: vec![0.0; n],
            offsets: vec![0; n + 1],
            kids: Vec::new(),
        };
        // Rows: union-find, and each set's node.
        let mut rows: Vec<u32> = (0..n as u32).collect();
        let mut node: Vec<u32> = (0..n as u32).collect();
        // Nodes: union-find within one distance's edges.
        let mut nodes: Vec<u32> = (0..(2 * n) as u32).collect();
        let mut touched: Vec<u32> = Vec::new();
        let (mut start, mut check) = (0, 0);
        while start < edges.len() {
            if start >= check {
                interrupt()?;
                check = start + 4096;
            }
            let d = edges[start].0;
            let end = start + edges[start..].iter().take_while(|e| e.0 == d).count();
            // The nodes each edge joins, as before this distance.
            for &(_, a, b) in &edges[start..end] {
                let (x, y) = (node[find(&mut rows, a) as usize], node[find(&mut rows, b) as usize]);
                touched.extend([x, y]);
                let (rx, ry) = (find(&mut nodes, x), find(&mut nodes, y));
                if rx != ry {
                    nodes[rx.max(ry) as usize] = rx.min(ry);
                }
            }
            touched.sort_unstable();
            touched.dedup();
            // Each group of joined nodes becomes one node, the groups and their members in
            // the order of their smallest rows.
            let mut groups: Vec<(u32, u32, u32)> =
                touched.iter().map(|&x| (find(&mut nodes, x), tree.min[x as usize], x)).collect();
            groups.sort_unstable_by_key(|g| (g.0, g.1));
            let mut runs: Vec<(usize, usize)> = Vec::new();
            for (i, g) in groups.iter().enumerate() {
                match runs.last_mut() {
                    Some(r) if groups[r.0].0 == g.0 => r.1 = i + 1,
                    _ => runs.push((i, i + 1)),
                }
            }
            runs.sort_unstable_by_key(|r| groups[r.0].1);
            let first = tree.size.len();
            for &(from, to) in &runs {
                let members = &groups[from..to];
                tree.kids.extend(members.iter().map(|g| g.2));
                tree.size.push(members.iter().map(|g| tree.size[g.2 as usize]).sum());
                tree.min.push(members[0].1);
                tree.dist.push(d);
                tree.offsets.push(tree.kids.len());
            }
            for &(_, a, b) in &edges[start..end] {
                let (ra, rb) = (find(&mut rows, a), find(&mut rows, b));
                if ra != rb {
                    rows[ra.max(rb) as usize] = ra.min(rb);
                }
            }
            for (id, &smallest) in tree.min.iter().enumerate().skip(first) {
                let r = find(&mut rows, smallest);
                node[r as usize] = id as u32;
            }
            for &x in &touched {
                nodes[x as usize] = x;
            }
            touched.clear();
            start = end;
        }
        Ok(tree)
    }

    fn kids(&self, x: u32) -> &[u32] {
        &self.kids[self.offsets[x as usize]..self.offsets[x as usize + 1]]
    }

    /// The root: the last node.
    fn root(&self) -> u32 {
        (self.size.len() - 1) as u32
    }

    /// Calls `f` with each row under node `x`.
    fn rows_under(&self, x: u32, mut f: impl FnMut(u32)) {
        let mut stack = vec![x];
        while let Some(y) = stack.pop() {
            if (y as usize) < self.n {
                f(y);
            } else {
                stack.extend(self.kids(y));
            }
        }
    }
}

/// The condensed tree: clusters of at least the minimum size, each born where its parent
/// splits into two or more of them. Cluster 0 is the root; children have larger numbers
/// than their parents.
struct Condensed {
    min_size: usize,
    n: usize,
    parent: Vec<Option<u32>>,
    /// The smallest row of each cluster.
    min: Vec<u32>,
    /// `Σ (λ_p - λ_birth)` over its rows, `λ_p` where row `p` leaves it.
    stability: Vec<f64>,
    kids: Vec<Vec<u32>>,
    /// Per row, the cluster it falls out of (or is in when its cluster ends).
    home: Vec<u32>,
}

/// `1 / distance`; infinite at 0.
fn lambda(distance: f64) -> f64 {
    if distance > 0.0 { 1.0 / distance } else { f64::INFINITY }
}

impl Condensed {
    fn build(tree: &Dendrogram, min_size: usize) -> Condensed {
        let mut c = Condensed {
            min_size,
            n: tree.n,
            parent: vec![None],
            min: vec![0],
            stability: vec![0.0],
            kids: vec![Vec::new()],
            home: vec![0; tree.n],
        };
        let mut births = vec![0.0f64];
        let mut queue = std::collections::VecDeque::from([(0u32, tree.root())]);
        while let Some((cluster, mut x)) = queue.pop_front() {
            let birth = births[cluster as usize];
            loop {
                let l = lambda(tree.dist[x as usize]);
                let kids = tree.kids(x);
                let big = kids.iter().filter(|&&k| tree.size[k as usize] as usize >= min_size).count();
                // The rows that leave the cluster here, all at λ.
                let mut leaving = 0u32;
                for &k in kids {
                    if big < 2 && tree.size[k as usize] as usize >= min_size {
                        continue;
                    }
                    leaving += tree.size[k as usize];
                    tree.rows_under(k, |p| c.home[p as usize] = cluster);
                }
                if leaving > 0 {
                    c.stability[cluster as usize] += f64::from(leaving) * (l - birth);
                }
                match big {
                    0 => break,
                    1 => x = *kids.iter().find(|&&k| tree.size[k as usize] as usize >= min_size).expect("one"),
                    _ => {
                        for &k in kids.iter().filter(|&&k| tree.size[k as usize] as usize >= min_size) {
                            let id = c.parent.len() as u32;
                            c.parent.push(Some(cluster));
                            c.min.push(tree.min[k as usize]);
                            c.stability.push(0.0);
                            c.kids.push(Vec::new());
                            c.kids[cluster as usize].push(id);
                            births.push(l);
                            queue.push_back((id, k));
                        }
                        break;
                    }
                }
            }
        }
        c
    }

    /// The label of each row: the smallest row of its chosen cluster, or `None`.
    fn labels(&self) -> Vec<Option<u32>> {
        let count = self.parent.len();
        // Excess of mass, children first: a cluster is chosen unless its children's best
        // stability is larger. The root needs the minimum size.
        let mut chosen = vec![false; count];
        let mut best = vec![0.0f64; count];
        for c in (0..count).rev() {
            let own = self.stability[c];
            let below: f64 = self.kids[c].iter().map(|&k| best[k as usize]).sum();
            if !self.kids[c].is_empty() && below > own {
                best[c] = below;
            } else {
                best[c] = own;
                chosen[c] = c > 0 || self.n >= self.min_size;
            }
        }
        // Each cluster's chosen ancestor (or itself); the first from the root wins.
        let mut owner: Vec<Option<u32>> = vec![None; count];
        for c in 0..count {
            let above = self.parent[c].and_then(|p| owner[p as usize]);
            owner[c] = above.or(chosen[c].then_some(c as u32));
        }
        self.home.iter().map(|&h| owner[h as usize].map(|c| self.min[c as usize])).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use graphbuff_core::rng::SplitMix64;

    /// The quantized bound is never above the exact distance, and close below it.
    #[test]
    fn quantized_bounds_hold() {
        let mut rng = SplitMix64::new(9);
        let mut unit = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        for (n, d, spread, offset) in [(60, 1, 1.0, 0.0), (60, 7, 1e-3, 5.0), (40, 384, 1.0, 0.0), (40, 100, 1e6, -3e6)] {
            let mut data: Vec<f32> = (0..n * d).map(|_| ((unit() - 0.5) * spread + offset) as f32).collect();
            // A zero row, a duplicate and a row that differs in one value.
            data[..d].fill(0.0);
            data.copy_within(d..2 * d, 2 * d);
            data.copy_within(d..2 * d, 3 * d);
            data[3 * d] += 0.25;
            for measure in [VectorSimilarity::Euclidean, VectorSimilarity::Cosine] {
                if measure == VectorSimilarity::Cosine {
                    data[..d].fill(1.0);
                    data.chunks_exact_mut(d).for_each(|r| {
                        crate::kmeans::normalize(r);
                    });
                }
                let rows = VectorRows::new(d, data.clone());
                let q = Quantized::new(&rows);
                let mut slack = 0f64;
                for a in 0..n {
                    let query = query(&rows, a);
                    for b in 0..n {
                        let exact = distance(row(&rows, b), &query, measure);
                        let low = q.lower(a, b, measure);
                        assert!(low <= exact, "{n}x{d} {measure:?}: rows {a}, {b}: bound {low} above {exact}");
                        slack = slack.max(exact - low);
                    }
                }
                // Close enough to save the exact distances: well below the distances' range.
                let range = match measure {
                    VectorSimilarity::Euclidean => rows.max_norm() * 2.0,
                    VectorSimilarity::Cosine => 2.0,
                };
                assert!(slack < 0.1 * range, "{n}x{d} {measure:?}: slack {slack} of {range}");
            }
        }
    }

    #[test]
    fn codes_dot_exactly() {
        let a: Vec<i8> = (0..37).map(|i| (i * 7 % 255 - 127) as i8).collect();
        let b: Vec<i8> = (0..37).map(|i| (127 - i * 11 % 255) as i8).collect();
        let want: i32 = a.iter().zip(&b).map(|(x, y)| i32::from(*x) * i32::from(*y)).sum();
        assert_eq!(dot_i8(&a, &b), want);
        assert_eq!(dot_i8(&[127; 4096], &[-127; 4096]), -127 * 127 * 4096);
    }
}

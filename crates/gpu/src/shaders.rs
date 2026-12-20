//! WGSL compute shaders.
//!
//! * Each kernel runs one invocation per node (or per node of a range), 256 per workgroup.
//! * Workgroups form a two-dimensional grid, at most 65,535 per dimension; see `idx`.
//! * WGSL has only 32-bit integers, so 64-bit counts are `(low, high)` pairs.

/// Shared by every shader: parameters and the invocation's node index.
const COMMON: &str = r"
struct Params {
    // Invocations (nodes) in this dispatch.
    n: u32,
    // Kernel-specific: the BFS level, the first node of a triangle range.
    arg: u32,
    // 1: skip entries pointing back at the node itself (self-loops under `Both`); the
    // number of centroids for k-means.
    skip_self: u32,
    // The counter slot a BFS level adds to.
    slot: u32,
}

@group(0) @binding(0) var<uniform> p: Params;

fn idx(wg: vec3<u32>, nwg: vec3<u32>, lid: vec3<u32>) -> u32 {
    return (wg.y * nwg.x + wg.x) * 256u + lid.x;
}
";

/// One hop of walk counts, pulled over one layout: `result[j] += sum(counts[i])` over
/// the entries `i` of row `j`. Counts are 64-bit; an overflow sets `flags[0]`. `main`
/// takes a row per invocation and leaves out rows longer than `HEAVY`; `heavy` takes
/// those (listed in `rows`) a workgroup each, so that a few dense nodes do not keep the
/// whole dispatch waiting on one invocation. Integer sums do not depend on the order.
const PROPAGATE: &str = r"
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read> counts: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> result: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> flags: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> rows: array<u32>;

const HEAVY: u32 = 256u;

// a + b, and whether it wrapped.
fn add64(a: vec2<u32>, b: vec2<u32>) -> vec3<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    let hi1 = a.y + b.y;
    let hi = hi1 + carry;
    return vec3<u32>(lo, hi, select(0u, 1u, hi1 < a.y || hi < hi1));
}

// The sum of the entries k0, k0 + step, ... below k1 of row j.
fn row_sum(j: u32, k0: u32, k1: u32, step: u32) -> vec3<u32> {
    var acc = vec3<u32>(0u, 0u, 0u);
    for (var k = k0; k < k1; k = k + step) {
        let i = targets[k];
        if (p.skip_self == 1u && i == j) {
            continue;
        }
        let s = add64(acc.xy, counts[i]);
        acc = vec3<u32>(s.xy, acc.z | s.z);
    }
    return acc;
}

fn store(j: u32, acc: vec3<u32>) {
    let s = add64(result[j], acc.xy);
    result[j] = s.xy;
    if ((acc.z | s.z) != 0u) {
        atomicOr(&flags[0], 1u);
    }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = idx(wg, nwg, lid);
    if (j >= p.n) {
        return;
    }
    let start = offsets[j];
    let end = offsets[j + 1u];
    if (end - start > HEAVY) {
        return;
    }
    store(j, row_sum(j, start, end, 1u));
}

var<workgroup> part: array<vec3<u32>, 256>;

@compute @workgroup_size(256)
fn heavy(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
         @builtin(local_invocation_index) li: u32) {
    let r = wg.y * nwg.x + wg.x;
    var acc = vec3<u32>(0u, 0u, 0u);
    var j = 0u;
    if (r < p.n) {
        j = rows[r];
        acc = row_sum(j, offsets[j] + li, offsets[j + 1u], 256u);
    }
    part[li] = acc;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (li < s) {
            let a = part[li];
            let b = part[li + s];
            let t = add64(a.xy, b.xy);
            part[li] = vec3<u32>(t.xy, a.z | b.z | t.z);
        }
        workgroupBarrier();
    }
    if (li == 0u && r < p.n) {
        store(j, part[0]);
    }
}
";

/// The end of a hop of a walk: nodes whose bit in `mask` is clear get count zero.
const MASK: &str = r"
@group(0) @binding(1) var<storage, read> mask: array<u32>;
@group(0) @binding(2) var<storage, read_write> counts: array<vec2<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = idx(wg, nwg, lid);
    if (j >= p.n) {
        return;
    }
    if (((mask[j / 32u] >> (j % 32u)) & 1u) == 0u) {
        counts[j] = vec2<u32>(0u, 0u);
    }
}
";

/// One BFS level, pulled over one layout: an unreached node with an entry at level
/// `arg - 1` gets level `arg`; `changed[slot]` counts such nodes.
const BFS: &str = r"
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> depth: array<u32>;
@group(0) @binding(4) var<storage, read_write> changed: array<atomic<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = idx(wg, nwg, lid);
    if (j >= p.n || depth[j] != 0xffffffffu) {
        return;
    }
    let want = p.arg - 1u;
    let end = offsets[j + 1u];
    for (var k = offsets[j]; k < end; k = k + 1u) {
        // A node set to `arg` by another invocation of this level never equals `want`.
        if (depth[targets[k]] == want) {
            depth[j] = p.arg;
            atomicAdd(&changed[p.slot], 1u);
            return;
        }
    }
}
";

/// Weakly connected components by minimum-label propagation over one outgoing layout
/// (`hook`), and pointer jumping (`jump`). Labels only decrease, and each is the index of
/// a node in the same component, so the fixed point is the smallest index of each.
const WCC: &str = r"
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> labels: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> changed: array<atomic<u32>>;

@compute @workgroup_size(256)
fn hook(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let x = idx(wg, nwg, lid);
    if (x >= p.n) {
        return;
    }
    let end = offsets[x + 1u];
    for (var k = offsets[x]; k < end; k = k + 1u) {
        let y = targets[k];
        let lx = atomicLoad(&labels[x]);
        let ly = atomicLoad(&labels[y]);
        if (ly < lx) {
            atomicMin(&labels[x], ly);
            atomicStore(&changed[0], 1u);
        } else if (lx < ly) {
            atomicMin(&labels[y], lx);
            atomicStore(&changed[0], 1u);
        }
    }
}

@compute @workgroup_size(256)
fn jump(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let x = idx(wg, nwg, lid);
    if (x >= p.n) {
        return;
    }
    let l = atomicLoad(&labels[x]);
    let ll = atomicLoad(&labels[l]);
    if (ll < l) {
        atomicMin(&labels[x], ll);
        atomicStore(&changed[0], 1u);
    }
}
";

/// Strongly connected components by forward–backward colouring, over the nodes whose
/// `comp` is still `NONE` (left). A round is: trim, colour forward, colour backward, assign.
///
/// * `trim_mark` sets bit `arg` of `has[j]` if row `j` of one layout has an entry other than
///   `j` that is left (bit 1 over the incoming layouts, bit 2 over the outgoing ones).
///   `trim` then makes each left node without both bits a component of its own, and
///   clears `has`.
/// * `init` starts `color` and `back` at the node's own index.
/// * `forward` (incoming layouts) and `forward_jump`: `color[j]` becomes the smallest left
///   node that reaches `j`. Each value is a left node reaching `j`, so jumping to
///   `color[color[j]]` keeps that true.
/// * `backward` (outgoing layouts) and `backward_jump`: `back[j]` becomes the smallest node
///   of `j`'s colour that `j` reaches through nodes of that colour.
/// * `assign`: a node with `back[j] == color[j]` reaches the smallest node of its colour,
///   which reaches it, so it is in that node's component, and that node is the smallest
///   one there.
///
/// Every pass flags or counts its changes in `counts[slot]`.
const SCC: &str = r"
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> comp: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> color: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> back: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> has: array<u32>;
@group(0) @binding(7) var<storage, read_write> counts: array<atomic<u32>>;

const NONE: u32 = 0xffffffffu;

fn left(i: u32) -> bool {
    return atomicLoad(&comp[i]) == NONE;
}

@compute @workgroup_size(256)
fn trim_mark(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = idx(wg, nwg, lid);
    if (j >= p.n || (has[j] & p.arg) != 0u || !left(j)) {
        return;
    }
    let end = offsets[j + 1u];
    for (var k = offsets[j]; k < end; k = k + 1u) {
        let i = targets[k];
        if (i != j && left(i)) {
            has[j] = has[j] | p.arg;
            return;
        }
    }
}

@compute @workgroup_size(256)
fn trim(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = idx(wg, nwg, lid);
    if (j >= p.n) {
        return;
    }
    let h = has[j];
    has[j] = 0u;
    if (h != 3u && left(j)) {
        atomicStore(&comp[j], j);
        atomicAdd(&counts[p.slot], 1u);
    }
}

@compute @workgroup_size(256)
fn init(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = idx(wg, nwg, lid);
    if (j >= p.n) {
        return;
    }
    atomicStore(&color[j], j);
    atomicStore(&back[j], j);
}

@compute @workgroup_size(256)
fn forward(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = idx(wg, nwg, lid);
    if (j >= p.n || !left(j)) {
        return;
    }
    let end = offsets[j + 1u];
    for (var k = offsets[j]; k < end; k = k + 1u) {
        let i = targets[k];
        if (left(i)) {
            let l = atomicLoad(&color[i]);
            if (l < atomicLoad(&color[j])) {
                atomicMin(&color[j], l);
                atomicStore(&counts[p.slot], 1u);
            }
        }
    }
}

@compute @workgroup_size(256)
fn forward_jump(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = idx(wg, nwg, lid);
    if (j >= p.n || !left(j)) {
        return;
    }
    let l = atomicLoad(&color[j]);
    let ll = atomicLoad(&color[l]);
    if (ll < l) {
        atomicMin(&color[j], ll);
        atomicStore(&counts[p.slot], 1u);
    }
}

@compute @workgroup_size(256)
fn backward(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = idx(wg, nwg, lid);
    if (j >= p.n || !left(j)) {
        return;
    }
    let c = atomicLoad(&color[j]);
    let end = offsets[j + 1u];
    for (var k = offsets[j]; k < end; k = k + 1u) {
        let i = targets[k];
        if (left(i) && atomicLoad(&color[i]) == c) {
            let b = atomicLoad(&back[i]);
            if (b < atomicLoad(&back[j])) {
                atomicMin(&back[j], b);
                atomicStore(&counts[p.slot], 1u);
            }
        }
    }
}

@compute @workgroup_size(256)
fn backward_jump(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = idx(wg, nwg, lid);
    if (j >= p.n || !left(j)) {
        return;
    }
    let b = atomicLoad(&back[j]);
    let bb = atomicLoad(&back[b]);
    if (bb < b) {
        atomicMin(&back[j], bb);
        atomicStore(&counts[p.slot], 1u);
    }
}

@compute @workgroup_size(256)
fn assign(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = idx(wg, nwg, lid);
    if (j >= p.n || !left(j)) {
        return;
    }
    let c = atomicLoad(&color[j]);
    if (atomicLoad(&back[j]) == c) {
        atomicStore(&comp[j], c);
        atomicAdd(&counts[p.slot], 1u);
    }
}
";

/// Triangles over oriented neighbour lists (each undirected edge at its lower-ranked
/// end): for nodes `arg .. arg + n`, every entry `v` of row `u` intersects the rows of `u`
/// and `v`; each common entry is a triangle, counted at its three nodes. A count that
/// wraps sets `flags[0]`.
const TRIANGLES: &str = r"
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> flags: array<atomic<u32>>;

fn bump(k: u32) {
    if (atomicAdd(&counts[k], 1u) == 0xffffffffu) {
        atomicOr(&flags[0], 1u);
    }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let local = idx(wg, nwg, lid);
    if (local >= p.n) {
        return;
    }
    let u = p.arg + local;
    let ue = offsets[u + 1u];
    for (var a = offsets[u]; a < ue; a = a + 1u) {
        let v = targets[a];
        var i = offsets[u];
        var j = offsets[v];
        let ve = offsets[v + 1u];
        while (i < ue && j < ve) {
            let x = targets[i];
            let y = targets[j];
            if (x < y) {
                i = i + 1u;
            } else if (x > y) {
                j = j + 1u;
            } else {
                bump(u);
                bump(v);
                bump(x);
                i = i + 1u;
                j = j + 1u;
            }
        }
    }
}
";

/// One PageRank pull over one layout, in 64-bit floats: `sum[j] += share[i]` over the
/// entries `i` of row `j`, in row order. Additions only, so the result is the CPU's bit
/// for bit (IEEE addition is correctly rounded on every device with 64-bit floats).
const PAGE_RANK: &str = r"
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read> share: array<f64>;
@group(0) @binding(4) var<storage, read_write> sum: array<f64>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = idx(wg, nwg, lid);
    if (j >= p.n) {
        return;
    }
    var s = sum[j];
    let end = offsets[j + 1u];
    for (var k = offsets[j]; k < end; k = k + 1u) {
        let i = targets[k];
        if (p.skip_self == 1u && i == j) {
            continue;
        }
        s = s + share[i];
    }
    sum[j] = s;
}
";

/// Vector scores: per row (`p.n` rows of `p.arg` values, stored column by column so that
/// neighbouring invocations read neighbouring values), the dot product with the query
/// (`p.slot` 0, cosine) or the squared distance to it (`p.slot` 1, euclidean), summed in
/// `f32` in index order.
// Writes rows into vector rows laid out column by column (see VECTORS): `p.n` values,
// `p.arg` per row, the row of each in `at`, `p.slot` rows in all.
const VECTOR_PATCH: &str = r"
@group(0) @binding(1) var<storage, read_write> rows: array<f32>;
@group(0) @binding(2) var<storage, read> at: array<u32>;
@group(0) @binding(3) var<storage, read> values: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = idx(wg, nwg, lid);
    if (j >= p.n) {
        return;
    }
    let d = p.arg;
    let r = j / d;
    let k = j - r * d;
    rows[k * p.slot + at[r]] = values[j];
}
";

const VECTORS: &str = r"
@group(0) @binding(1) var<storage, read> rows: array<f32>;
@group(0) @binding(2) var<storage, read> query: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let i = idx(wg, nwg, lid);
    if (i >= p.n) {
        return;
    }
    let d = p.arg;
    var s = 0.0;
    if (p.slot == 0u) {
        for (var k = 0u; k < d; k = k + 1u) {
            s = s + rows[k * p.n + i] * query[k];
        }
    } else {
        for (var k = 0u; k < d; k = k + 1u) {
            let x = rows[k * p.n + i] - query[k];
            s = s + x * x;
        }
    }
    out[i] = s;
}
";

/// Vector scores of rows against rows: for queries `slice.first ..` (as many as `p.n`
/// divided by the `p.skip_self` rows), the score of every row (`p.arg` values, column by
/// column, as in VECTORS) against that query row, query by query. The same operations in
/// the same order as VECTORS with that row as the query, so the same values.
const VECTOR_PAIRS: &str = r"
@group(0) @binding(1) var<storage, read> rows: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

struct Slice {
    first: u32,
    unused0: u32,
    unused1: u32,
    unused2: u32,
}

@group(0) @binding(3) var<uniform> slice: Slice;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = idx(wg, nwg, lid);
    if (j >= p.n) {
        return;
    }
    let n = p.skip_self;
    let d = p.arg;
    let q = slice.first + j / n;
    let i = j % n;
    var s = 0.0;
    if (p.slot == 0u) {
        for (var k = 0u; k < d; k = k + 1u) {
            s = s + rows[k * n + i] * rows[k * n + q];
        }
    } else {
        for (var k = 0u; k < d; k = k + 1u) {
            let x = rows[k * n + i] - rows[k * n + q];
            s = s + x * x;
        }
    }
    out[j] = s;
}
";

/// Distance-1 colouring (Jones–Plassmann) over an undirected view, in rounds of `color`
/// then `release`. `keys` holds each node's priority, compared as a 128-bit number (higher
/// first); `waiting[v]`, how many neighbours above `v` have not released it yet (`NONE`
/// once `v` has released its own).
///
/// * `init`: counts the neighbours above each node. A self-loop is never above its node.
/// * `color`: a node with nothing to wait for takes the smallest colour no neighbour above
///   it has, looked for 128 colours at a time; `counts[slot]` counts them.
/// * `release`: a node coloured in this round lowers the count of each neighbour below it.
const K1_COLORING: &str = r"
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read> keys: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> color: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> waiting: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> counts: array<atomic<u32>>;

const NONE: u32 = 0xffffffffu;

fn above(a: vec4<u32>, b: vec4<u32>) -> bool {
    if (a.x != b.x) {
        return a.x > b.x;
    }
    if (a.y != b.y) {
        return a.y > b.y;
    }
    if (a.z != b.z) {
        return a.z > b.z;
    }
    return a.w > b.w;
}

@compute @workgroup_size(256)
fn init(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let v = idx(wg, nwg, lid);
    if (v >= p.n) {
        return;
    }
    let kv = keys[v];
    var before = 0u;
    let end = offsets[v + 1u];
    for (var k = offsets[v]; k < end; k = k + 1u) {
        if (above(keys[targets[k]], kv)) {
            before = before + 1u;
        }
    }
    atomicStore(&waiting[v], before);
}

@compute @workgroup_size(256)
fn color_round(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
               @builtin(local_invocation_id) lid: vec3<u32>) {
    let v = idx(wg, nwg, lid);
    if (v >= p.n || atomicLoad(&waiting[v]) != 0u) {
        return;
    }
    let kv = keys[v];
    let start = offsets[v];
    let end = offsets[v + 1u];
    // The smallest free colour is at most the number of neighbours.
    for (var base = 0u; base <= end - start; base = base + 128u) {
        var used = array<u32, 4>(0u, 0u, 0u, 0u);
        for (var k = start; k < end; k = k + 1u) {
            let u = targets[k];
            if (above(keys[u], kv)) {
                // Colours below `base` wrap to large numbers.
                let c = atomicLoad(&color[u]) - base;
                if (c < 128u) {
                    used[c / 32u] = used[c / 32u] | (1u << (c % 32u));
                }
            }
        }
        for (var w = 0u; w < 4u; w = w + 1u) {
            if (used[w] != NONE) {
                atomicStore(&color[v], base + w * 32u + countTrailingZeros(~used[w]));
                atomicAdd(&counts[p.slot], 1u);
                return;
            }
        }
    }
}

@compute @workgroup_size(256)
fn release(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
           @builtin(local_invocation_id) lid: vec3<u32>) {
    let v = idx(wg, nwg, lid);
    // A node released in this pass may reach 0 before it has a colour.
    if (v >= p.n || atomicLoad(&waiting[v]) != 0u || atomicLoad(&color[v]) == NONE) {
        return;
    }
    let kv = keys[v];
    let end = offsets[v + 1u];
    for (var k = offsets[v]; k < end; k = k + 1u) {
        let u = targets[k];
        if (above(kv, keys[u])) {
            atomicSub(&waiting[u], 1u);
        }
    }
    atomicStore(&waiting[v], NONE);
}
";

/// Core values by h-index iteration over an undirected view, self-loops skipped: each
/// value starts at the node's degree (`degree`) and is replaced by the h-index of its
/// neighbours' values (`sweep`) until no value changes. Values only decrease and never
/// pass below the core value, so the fixed point is the core values.
///
/// * `sweep` updates in place and visits only nodes in `awake` (a neighbour changed in
///   the last sweep); a node whose value drops marks its neighbours in `next`, and sets
///   `changed[slot]`.
/// * The h-index of `v` is the largest `k` such that at least `k` neighbours have a value
///   of `k` or more: the current value if it still holds, else a binary search below it.
const K_CORE: &str = r"
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> values: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> awake: array<u32>;
@group(0) @binding(5) var<storage, read_write> next: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> changed: array<atomic<u32>>;

@compute @workgroup_size(256)
fn degree(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
          @builtin(local_invocation_id) lid: vec3<u32>) {
    let v = idx(wg, nwg, lid);
    if (v >= p.n) {
        return;
    }
    var d = 0u;
    let end = offsets[v + 1u];
    for (var k = offsets[v]; k < end; k = k + 1u) {
        if (targets[k] != v) {
            d = d + 1u;
        }
    }
    atomicStore(&values[v], d);
}

// Whether at least `want` neighbours of `v` (not `v` itself) have a value of `want` or more.
fn holds(v: u32, want: u32) -> bool {
    var c = 0u;
    let end = offsets[v + 1u];
    for (var k = offsets[v]; k < end && c < want; k = k + 1u) {
        let u = targets[k];
        if (u != v && atomicLoad(&values[u]) >= want) {
            c = c + 1u;
        }
    }
    return c >= want;
}

@compute @workgroup_size(256)
fn sweep(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
         @builtin(local_invocation_id) lid: vec3<u32>) {
    let v = idx(wg, nwg, lid);
    if (v >= p.n || awake[v] == 0u) {
        return;
    }
    let h = atomicLoad(&values[v]);
    if (holds(v, h)) {
        return;
    }
    // `holds(v, 0)` always does.
    var lo = 0u;
    var hi = h - 1u;
    while (lo < hi) {
        let mid = hi - (hi - lo) / 2u;
        if (holds(v, mid)) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    atomicStore(&values[v], lo);
    let end = offsets[v + 1u];
    for (var k = offsets[v]; k < end; k = k + 1u) {
        let u = targets[k];
        if (u != v) {
            atomicStore(&next[u], 1u);
        }
    }
    atomicStore(&changed[p.slot], 1u);
}
";

/// One colour class of label propagation over an undirected view with integer weights
/// (`weights`, in units of a power of two; see `Gpu::label_propagation_step`).
///
/// * `vote`: for nodes `nodes[arg ..][.. n]`, the label of largest summed weight among the
///   neighbours (self-loops and weight 0 left out); on a tie the node's own label if tied,
///   else the tied label of highest rank, `mix32(label ^ mix32(node ^ skip_self))` with
///   the seed's key in `skip_self` (the CPU's `tie_rank`). Each distinct label is summed at
///   its first entry in the row. Writes `(own label, new label)` to `out[2(q + slot) ..]`.
///   An invocation per row, for short rows: the time is quadratic in the row.
/// * `vote_wide`: the same for rows of up to `WIDE` entries, a workgroup each (`n` rows):
///   the row's labels and weights go to workgroup memory, each invocation sums the labels
///   first seen at its entries, and a reduction keeps the largest sum, then the highest
///   rank: the label `vote` keeps (distinct labels have distinct ranks, `mix32` being a
///   bijection).
/// * `apply`: writes the new labels and counts those that differ in `changed[0]`.
/// * `gather`: `out[q] = labels[nodes[arg + q]]`, the labels the CPU reads for long rows.
const LABEL_PROPAGATION: &str = r"
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read> weights: array<u32>;
@group(0) @binding(4) var<storage, read_write> labels: array<u32>;
@group(0) @binding(5) var<storage, read> nodes: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<u32>;
@group(0) @binding(7) var<storage, read_write> changed: array<atomic<u32>>;

// lowbias32, as the CPU's `mix32`.
fn mix32(x0: u32) -> u32 {
    var x = x0;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    return x ^ (x >> 16u);
}

const NARROW: u32 = 64u;

@compute @workgroup_size(256)
fn vote(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let q = idx(wg, nwg, lid);
    if (q >= p.n) {
        return;
    }
    let v = nodes[p.arg + q];
    let own = labels[v];
    let node_key = mix32(v ^ p.skip_self);
    let start = offsets[v];
    let len = min(offsets[v + 1u] - start, NARROW);
    // The row's labels and weights, self-loops at weight 0 (left out).
    var lab: array<u32, 64>;
    var wt: array<u32, 64>;
    for (var j = 0u; j < len; j = j + 1u) {
        let u = targets[start + j];
        lab[j] = labels[u];
        wt[j] = select(weights[start + j], 0u, u == v);
    }
    var best = own;
    var best_rank = 0u;
    var most = 0u;
    var own_sum = 0u;
    for (var j = 0u; j < len; j = j + 1u) {
        if (wt[j] == 0u) {
            continue;
        }
        let l = lab[j];
        var first = true;
        for (var k = 0u; k < j; k = k + 1u) {
            if (wt[k] != 0u && lab[k] == l) {
                first = false;
                break;
            }
        }
        if (!first) {
            continue;
        }
        var s = wt[j];
        for (var k = j + 1u; k < len; k = k + 1u) {
            if (lab[k] == l) {
                s = s + wt[k];
            }
        }
        // Every vote weighs at least 1, so the first label taken has `s > most`.
        let rank = mix32(l ^ node_key);
        if (s > most || (s == most && rank > best_rank)) {
            best = l;
            best_rank = rank;
            most = s;
        }
        if (l == own) {
            own_sum = s;
        }
    }
    // Every vote weighs at least 1: without votes, `own_sum == most == 0`.
    out[2u * (q + p.slot)] = own;
    out[2u * (q + p.slot) + 1u] = select(best, own, own_sum == most);
}

const WIDE: u32 = 1024u;

var<workgroup> row_labels: array<u32, 1024>;
var<workgroup> row_weights: array<u32, 1024>;
var<workgroup> red_sum: array<u32, 256>;
var<workgroup> red_rank: array<u32, 256>;
var<workgroup> red_label: array<u32, 256>;
var<workgroup> own_total: atomic<u32>;

// Whether candidate b goes before candidate a: a larger sum, then a higher rank.
fn before(a: u32, b: u32) -> bool {
    return red_sum[b] > red_sum[a] || (red_sum[b] == red_sum[a] && red_rank[b] > red_rank[a]);
}

@compute @workgroup_size(256)
fn vote_wide(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
             @builtin(local_invocation_index) li: u32) {
    let r = wg.y * nwg.x + wg.x;
    if (r >= p.n) {
        return;
    }
    let v = nodes[p.arg + r];
    let own = labels[v];
    let node_key = mix32(v ^ p.skip_self);
    let start = offsets[v];
    let len = min(offsets[v + 1u] - start, WIDE);
    if (li == 0u) {
        atomicStore(&own_total, 0u);
    }
    // Self-loops weigh 0, as left out.
    for (var j = li; j < len; j = j + 256u) {
        let u = targets[start + j];
        row_labels[j] = labels[u];
        row_weights[j] = select(weights[start + j], 0u, u == v);
    }
    workgroupBarrier();
    // No vote: a sum of 0 (every vote weighs at least 1).
    var sum = 0u;
    var rank = 0u;
    var label = own;
    for (var j = li; j < len; j = j + 256u) {
        let w = row_weights[j];
        if (w == 0u) {
            continue;
        }
        let l = row_labels[j];
        var first = true;
        for (var k = 0u; k < j; k = k + 1u) {
            if (row_weights[k] != 0u && row_labels[k] == l) {
                first = false;
                break;
            }
        }
        if (!first) {
            continue;
        }
        var s = w;
        for (var k = j + 1u; k < len; k = k + 1u) {
            if (row_labels[k] == l) {
                s = s + row_weights[k];
            }
        }
        let k_rank = mix32(l ^ node_key);
        if (s > sum || (s == sum && k_rank > rank)) {
            sum = s;
            rank = k_rank;
            label = l;
        }
        if (l == own) {
            atomicStore(&own_total, s);
        }
    }
    red_sum[li] = sum;
    red_rank[li] = rank;
    red_label[li] = label;
    workgroupBarrier();
    for (var half = 128u; half > 0u; half = half >> 1u) {
        if (li < half && before(li, li + half)) {
            red_sum[li] = red_sum[li + half];
            red_rank[li] = red_rank[li + half];
            red_label[li] = red_label[li + half];
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        // Without votes the label stays `own`, and `own_total == 0`.
        out[2u * (r + p.slot)] = own;
        out[2u * (r + p.slot) + 1u] = select(red_label[0], own, atomicLoad(&own_total) == red_sum[0]);
    }
}

@compute @workgroup_size(256)
fn apply(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
         @builtin(local_invocation_id) lid: vec3<u32>) {
    let q = idx(wg, nwg, lid);
    if (q >= p.n) {
        return;
    }
    let label = out[2u * q + 1u];
    if (label != out[2u * q]) {
        labels[nodes[p.arg + q]] = label;
        atomicAdd(&changed[0], 1u);
    }
}

@compute @workgroup_size(256)
fn gather(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
          @builtin(local_invocation_id) lid: vec3<u32>) {
    let q = idx(wg, nwg, lid);
    if (q >= p.n) {
        return;
    }
    out[q] = labels[nodes[p.arg + q]];
}
";

/// The nearest k-means centroids of vectors `first .. first + p.n` of `stride` vectors of
/// `p.arg` values (stored column by column, as in VECTORS), among `p.skip_self` centroids
/// (row by row), in `f32`: by the
/// largest dot product (`p.slot` 0, cosine) or the smallest squared distance (`p.slot` 1,
/// euclidean). Per vector, the best centroid (the lowest on a tie) in `best`, and in
/// `scores` the best and second-best key, a key being the squared distance or the negated
/// dot product (lower is nearer).
const KMEANS: &str = r"
@group(0) @binding(1) var<storage, read> rows: array<f32>;
@group(0) @binding(2) var<storage, read> centroids: array<f32>;
@group(0) @binding(3) var<storage, read_write> best: array<u32>;
@group(0) @binding(4) var<storage, read_write> scores: array<vec2<f32>>;

struct Slice {
    first: u32,
    stride: u32,
    unused0: u32,
    unused1: u32,
}

@group(0) @binding(5) var<uniform> slice: Slice;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {
    let local = idx(wg, nwg, lid);
    if (local >= p.n) {
        return;
    }
    let i = slice.first + local;
    let d = p.arg;
    var b = 0u;
    var first = 0.0;
    var second = 0.0;
    for (var c = 0u; c < p.skip_self; c = c + 1u) {
        var s = 0.0;
        let base = c * d;
        if (p.slot == 0u) {
            for (var k = 0u; k < d; k = k + 1u) {
                s = s + rows[k * slice.stride + i] * centroids[base + k];
            }
            s = -s;
        } else {
            for (var k = 0u; k < d; k = k + 1u) {
                let x = rows[k * slice.stride + i] - centroids[base + k];
                s = s + x * x;
            }
        }
        if (c == 0u) {
            first = s;
        } else if (s < first) {
            second = first;
            first = s;
            b = c;
        } else if (c == 1u || s < second) {
            second = s;
        }
    }
    best[i] = b;
    scores[i] = vec2<f32>(first, second);
}
";

/// Louvain's local moving, one colour class at a time (`Gpu::louvain_class`): each row of
/// `nodes` picks the community it would join, from the communities and totals before the
/// class; `scatter` writes the moves of the class before. Weights, totals and strengths are
/// whole units, so the weights to each community are exact. Gains are compared in `f32`
/// within a bound that also covers the CPU's `f64` rounding; a comparison inside it marks
/// the row unsure, and the CPU decides it again.
const LOUVAIN: &str = r"
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read> weights: array<u32>;
@group(0) @binding(4) var<storage, read_write> community: array<u32>;
@group(0) @binding(5) var<storage, read> nodes: array<u32>;
@group(0) @binding(6) var<storage, read_write> out: array<u32>;
@group(0) @binding(7) var<storage, read_write> totals: array<u32>;
// Per node: its strength in units, and its gain factor as `f32` bits.
@group(0) @binding(8) var<storage, read> node_kf: array<vec2<u32>>;
// (index, value): the first `p.arg` for `community`, the rest for `totals`.
@group(0) @binding(9) var<storage, read> pairs: array<vec2<u32>>;

const NONE: u32 = 0xffffffffu;
const NARROW: u32 = 64u;
const WIDE: u32 = 1024u;

// a - b as a float.
fn diff(a: u32, b: u32) -> f32 {
    if (a >= b) {
        return f32(a - b);
    }
    return -f32(b - a);
}

// Whether joining (weight wa, total da) gains more than (wb, db) at factor f: 1 yes, 0 no,
// 2 unsure. The gains differ by x = (wa - wb) - (da - db) f exactly. The GPU's x is within
// ~4 ulp of each term; the CPU's two gains within 2^-53 (w + 2 d f) each.
fn ahead(wa: u32, da: u32, wb: u32, db: u32, f: f32) -> u32 {
    let dw = diff(wa, wb);
    let pd = diff(da, db) * f;
    let x = dw - pd;
    let e_gpu = 1.0e-6 * (abs(dw) + abs(pd) + abs(x));
    let e_cpu = 1.0e-15 * (f32(wa) + f32(wb) + 2.0 * (f32(da) + f32(db)) * f);
    if (abs(x) <= e_gpu + e_cpu) {
        return 2u;
    }
    return select(0u, 1u, x > 0.0);
}

// Candidate a against b, both communities with weight: 1 if a goes first, 0 if b does,
// 2 unsure. Equal inputs give equal gains on the CPU: the smaller community goes first.
fn first(wa: u32, da: u32, ca: u32, wb: u32, db: u32, cb: u32, f: f32) -> u32 {
    if (wa == wb && da == db) {
        return select(0u, 1u, ca < cb);
    }
    return ahead(wa, da, wb, db, f);
}

// Writes row q's result: the community it joins (NONE to stay), whether it is unsure, its
// weight to the best other community and to its own.
fn finish(q: u32, v: u32, own: u32, bw: u32, bd: u32, bc: u32, own_w: u32, unsure0: u32, k: u32, f: f32) {
    var unsure = unsure0;
    var to = NONE;
    if (bc != NONE) {
        let sd = totals[own] - k;
        // Equal inputs: the same gain as staying, which does not move.
        if (!(bw == own_w && bd == sd)) {
            let r = ahead(bw, bd, own_w, sd, f);
            if (r == 2u) {
                unsure = 1u;
            } else if (r == 1u) {
                to = bc;
            }
        }
    }
    let o = 4u * q;
    out[o] = to;
    out[o + 1u] = unsure;
    out[o + 2u] = bw;
    out[o + 3u] = own_w;
}

@compute @workgroup_size(256)
fn decide(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
          @builtin(local_invocation_id) lid: vec3<u32>) {
    let q = idx(wg, nwg, lid);
    if (q >= p.n) {
        return;
    }
    let v = nodes[p.arg + q];
    let own = community[v];
    let kf = node_kf[v];
    let f = bitcast<f32>(kf.y);
    let start = offsets[v];
    let len = min(offsets[v + 1u] - start, NARROW);
    // The row's communities and weights, the self-loop at weight 0 (left out).
    var com: array<u32, 64>;
    var wt: array<u32, 64>;
    for (var j = 0u; j < len; j = j + 1u) {
        let u = targets[start + j];
        com[j] = community[u];
        wt[j] = select(weights[start + j], 0u, u == v);
    }
    var bw = 0u;
    var bd = 0u;
    var bc = NONE;
    var own_w = 0u;
    var unsure = 0u;
    for (var j = 0u; j < len; j = j + 1u) {
        if (wt[j] == 0u) {
            continue;
        }
        let c = com[j];
        var seen = false;
        for (var i = 0u; i < j; i = i + 1u) {
            if (wt[i] != 0u && com[i] == c) {
                seen = true;
                break;
            }
        }
        if (seen) {
            continue;
        }
        var s = wt[j];
        for (var i = j + 1u; i < len; i = i + 1u) {
            if (com[i] == c) {
                s = s + wt[i];
            }
        }
        if (c == own) {
            own_w = s;
            continue;
        }
        let d = totals[c];
        if (bc == NONE) {
            bw = s;
            bd = d;
            bc = c;
            continue;
        }
        let r = first(s, d, c, bw, bd, bc, f);
        if (r == 2u) {
            unsure = 1u;
        } else if (r == 1u) {
            bw = s;
            bd = d;
            bc = c;
        }
    }
    finish(q + p.slot, v, own, bw, bd, bc, own_w, unsure, kf.x, f);
}

var<workgroup> row_com: array<u32, 1024>;
var<workgroup> row_wt: array<u32, 1024>;
var<workgroup> red_w: array<u32, 256>;
var<workgroup> red_d: array<u32, 256>;
var<workgroup> red_c: array<u32, 256>;
var<workgroup> red_u: array<u32, 256>;
var<workgroup> own_total: atomic<u32>;

@compute @workgroup_size(256)
fn decide_wide(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
               @builtin(local_invocation_index) li: u32) {
    let r = wg.y * nwg.x + wg.x;
    if (r >= p.n) {
        return;
    }
    let v = nodes[p.arg + r];
    let own = community[v];
    let kf = node_kf[v];
    let f = bitcast<f32>(kf.y);
    let start = offsets[v];
    let len = min(offsets[v + 1u] - start, WIDE);
    if (li == 0u) {
        atomicStore(&own_total, 0u);
    }
    for (var j = li; j < len; j = j + 256u) {
        let u = targets[start + j];
        row_com[j] = community[u];
        row_wt[j] = select(weights[start + j], 0u, u == v);
    }
    workgroupBarrier();
    var bw = 0u;
    var bd = 0u;
    var bc = NONE;
    var unsure = 0u;
    for (var j = li; j < len; j = j + 256u) {
        if (row_wt[j] == 0u) {
            continue;
        }
        let c = row_com[j];
        var seen = false;
        for (var i = 0u; i < j; i = i + 1u) {
            if (row_wt[i] != 0u && row_com[i] == c) {
                seen = true;
                break;
            }
        }
        if (seen) {
            continue;
        }
        var s = row_wt[j];
        for (var i = j + 1u; i < len; i = i + 1u) {
            if (row_com[i] == c) {
                s = s + row_wt[i];
            }
        }
        if (c == own) {
            atomicStore(&own_total, s);
            continue;
        }
        let d = totals[c];
        if (bc == NONE) {
            bw = s;
            bd = d;
            bc = c;
            continue;
        }
        let x = first(s, d, c, bw, bd, bc, f);
        if (x == 2u) {
            unsure = 1u;
        } else if (x == 1u) {
            bw = s;
            bd = d;
            bc = c;
        }
    }
    red_w[li] = bw;
    red_d[li] = bd;
    red_c[li] = bc;
    red_u[li] = unsure;
    workgroupBarrier();
    // Each comparison keeps the CPU's order of the two, so any tree gives the CPU's best.
    for (var half = 128u; half > 0u; half = half >> 1u) {
        if (li < half) {
            let b = li + half;
            var u = red_u[li] | red_u[b];
            if (red_c[b] != NONE) {
                var take = red_c[li] == NONE;
                if (!take) {
                    let x = first(red_w[b], red_d[b], red_c[b], red_w[li], red_d[li], red_c[li], f);
                    if (x == 2u) {
                        u = 1u;
                    }
                    take = x == 1u;
                }
                if (take) {
                    red_w[li] = red_w[b];
                    red_d[li] = red_d[b];
                    red_c[li] = red_c[b];
                }
            }
            red_u[li] = u;
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        finish(r + p.slot, v, own, red_w[0], red_d[0], red_c[0], atomicLoad(&own_total), red_u[0], kf.x, f);
    }
}

@compute @workgroup_size(256)
fn scatter(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>,
           @builtin(local_invocation_id) lid: vec3<u32>) {
    let q = idx(wg, nwg, lid);
    if (q >= p.n) {
        return;
    }
    let x = pairs[q];
    if (q < p.arg) {
        community[x.x] = x.y;
    } else {
        totals[x.x] = x.y;
    }
}
";

pub(crate) fn k1_coloring() -> String {
    format!("{COMMON}{K1_COLORING}")
}

pub(crate) fn k_core() -> String {
    format!("{COMMON}{K_CORE}")
}

pub(crate) fn label_propagation() -> String {
    format!("{COMMON}{LABEL_PROPAGATION}")
}

pub(crate) fn louvain() -> String {
    format!("{COMMON}{LOUVAIN}")
}

pub(crate) fn kmeans() -> String {
    format!("{COMMON}{KMEANS}")
}

pub(crate) fn vectors() -> String {
    format!("{COMMON}{VECTORS}")
}

pub(crate) fn vector_pairs() -> String {
    format!("{COMMON}{VECTOR_PAIRS}")
}

pub(crate) fn vector_patch() -> String {
    format!("{COMMON}{VECTOR_PATCH}")
}

pub(crate) fn propagate() -> String {
    format!("{COMMON}{PROPAGATE}")
}

pub(crate) fn mask() -> String {
    format!("{COMMON}{MASK}")
}

pub(crate) fn bfs() -> String {
    format!("{COMMON}{BFS}")
}

pub(crate) fn wcc() -> String {
    format!("{COMMON}{WCC}")
}

pub(crate) fn scc() -> String {
    format!("{COMMON}{SCC}")
}

pub(crate) fn triangles() -> String {
    format!("{COMMON}{TRIANGLES}")
}

pub(crate) fn page_rank() -> String {
    format!("{COMMON}{PAGE_RANK}")
}

#[cfg(test)]
mod tests {
    /// Every shader parses and validates (as wgpu does before building a pipeline), with
    /// 64-bit floats for PageRank.
    #[test]
    fn shaders_validate() {
        use naga::valid::{Capabilities, ValidationFlags, Validator};
        let shaders = [
            ("propagate", super::propagate()),
            ("mask", super::mask()),
            ("bfs", super::bfs()),
            ("wcc", super::wcc()),
            ("scc", super::scc()),
            ("triangles", super::triangles()),
            ("page_rank", super::page_rank()),
            ("vectors", super::vectors()),
            ("vector_patch", super::vector_patch()),
            ("k1_coloring", super::k1_coloring()),
            ("k_core", super::k_core()),
            ("label_propagation", super::label_propagation()),
            ("louvain", super::louvain()),
            ("kmeans", super::kmeans()),
        ];
        for (name, src) in shaders {
            let module =
                naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&src)));
            Validator::new(ValidationFlags::all(), Capabilities::FLOAT64)
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&src)));
        }
    }
}

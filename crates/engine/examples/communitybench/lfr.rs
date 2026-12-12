//! A seeded generator of LFR benchmark graphs (Lancichinetti, Fortunato and Radicchi,
//! 2008): undirected, unweighted, simple, with planted communities that do not overlap.
//!
//! * Degrees: a discrete power law of exponent `t1` up to `maxk`, its smallest degree
//!   chosen so that the expected mean is `k`.
//! * Community sizes: a discrete power law of exponent `t2` in `[minc, maxc]`, adjusted to
//!   add up to `n`.
//! * Each node has `(1 - mu)` of its degree inside its community, rounded at random, and
//!   joins a random community larger than that internal degree.
//! * Edges: stub matching inside each community, then between communities. A pair that
//!   would make a self-loop, a parallel edge, or (between communities) an internal edge is
//!   rewired by swapping with an edge already placed; the few stubs left after that are
//!   dropped.
//! * Every draw comes from one `SplitMix64` seeded with `seed`: the graph depends on the
//!   parameters alone.

use std::collections::HashSet;

use graphbuff_core::rng::SplitMix64;

/// The generator's parameters, named as in the reference implementation.
#[derive(Clone, Debug, PartialEq)]
pub struct LfrParams {
    /// Nodes.
    pub n: usize,
    /// Mean degree.
    pub k: f64,
    /// Largest degree.
    pub maxk: usize,
    /// Mixing: the share of each node's edges that leave its community.
    pub mu: f64,
    /// Exponent of the degree distribution.
    pub t1: f64,
    /// Exponent of the community-size distribution.
    pub t2: f64,
    /// Smallest community.
    pub minc: usize,
    /// Largest community.
    pub maxc: usize,
    pub seed: u64,
}

impl LfrParams {
    /// The standard setting `n=1000 k=20 maxk=50 t1=2 t2=1 minc=20 maxc=100` at `mu`.
    pub fn standard(mu: f64, seed: u64) -> LfrParams {
        LfrParams { n: 1000, k: 20.0, maxk: 50, mu, t1: 2.0, t2: 1.0, minc: 20, maxc: 100, seed }
    }
}

/// A generated graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lfr {
    /// Per node, its community: `0..communities`.
    pub community: Vec<u32>,
    /// The edges, each once, with `a < b`.
    pub edges: Vec<(u32, u32)>,
}

impl Lfr {
    pub fn nodes(&self) -> usize {
        self.community.len()
    }

    pub fn mean_degree(&self) -> f64 {
        2.0 * self.edges.len() as f64 / self.nodes() as f64
    }

    /// The share of edges between communities: the graph's actual mixing.
    pub fn mixing(&self) -> f64 {
        let external = self.edges.iter().filter(|&&(a, b)| self.community[a as usize] != self.community[b as usize]);
        external.count() as f64 / self.edges.len().max(1) as f64
    }

    /// The size of each community.
    pub fn community_sizes(&self) -> Vec<usize> {
        let mut sizes = vec![0; self.community.iter().max().map_or(0, |&c| c as usize + 1)];
        for &c in &self.community {
            sizes[c as usize] += 1;
        }
        sizes
    }
}

/// Generates the graph of `p`, or says which parameter is out of range.
pub fn generate(p: &LfrParams) -> Result<Lfr, String> {
    check(p)?;
    let mut rng = SplitMix64::new(p.seed);

    // Degrees, and the internal part of each.
    let degrees = DegreeLaw::new(p.k, p.maxk, p.t1);
    let mut degree: Vec<usize> = (0..p.n).map(|_| degrees.sample(&mut rng)).collect();
    let mut internal: Vec<usize> = degree
        .iter()
        .map(|&d| {
            let x = (1.0 - p.mu) * d as f64;
            x.floor() as usize + usize::from(uniform(&mut rng) < x - x.floor())
        })
        .collect();

    let sizes = community_sizes(p, &mut rng);
    let community = assign(&sizes, &mut internal, &mut rng);

    // Even stub counts: inside each community, then between them.
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); sizes.len()];
    for (v, &c) in community.iter().enumerate() {
        members[c as usize].push(v as u32);
    }
    for (c, m) in members.iter().enumerate() {
        if m.iter().map(|&v| internal[v as usize]).sum::<usize>() % 2 == 1 {
            // One more internal stub at a node that has room, else one fewer.
            let v = m[rng.below(m.len())] as usize;
            if internal[v] < degree[v] && internal[v] + 1 < sizes[c] {
                internal[v] += 1;
            } else if let Some(&w) = m.iter().find(|&&w| internal[w as usize] > 0) {
                internal[w as usize] -= 1;
            }
        }
    }
    if (0..p.n).map(|v| degree[v] - internal[v]).sum::<usize>() % 2 == 1 {
        // One more external stub, at the first node from a random one below maxk.
        let start = rng.below(p.n);
        if let Some(v) = (0..p.n).map(|i| (start + i) % p.n).find(|&v| degree[v] < p.maxk) {
            degree[v] += 1;
        }
    }

    let mut placed = HashSet::new();
    let mut edges = Vec::new();
    for m in &members {
        let mut stubs: Vec<u32> = m.iter().flat_map(|&v| std::iter::repeat_n(v, internal[v as usize])).collect();
        edges.extend(wire(&mut stubs, &|_, _| true, &mut placed, &mut rng));
    }
    let mut stubs: Vec<u32> =
        (0..p.n as u32).flat_map(|v| std::iter::repeat_n(v, degree[v as usize] - internal[v as usize])).collect();
    let apart = |a: u32, b: u32| community[a as usize] != community[b as usize];
    edges.extend(wire(&mut stubs, &apart, &mut placed, &mut rng));
    Ok(Lfr { community, edges })
}

fn check(p: &LfrParams) -> Result<(), String> {
    let fail = |m: &str| Err(format!("LFR: {m}"));
    if p.n < 2 {
        return fail("needs n >= 2");
    }
    if !(0.0..=1.0).contains(&p.mu) {
        return fail("needs 0 <= mu <= 1");
    }
    if !(p.k >= 1.0 && p.k <= p.maxk as f64 && p.maxk < p.n) {
        return fail("needs 1 <= k <= maxk < n");
    }
    if !(1 <= p.minc && p.minc <= p.maxc && p.maxc <= p.n) {
        return fail("needs 1 <= minc <= maxc <= n");
    }
    if p.minc == p.maxc && !p.n.is_multiple_of(p.minc) {
        return fail("with minc = maxc, n must be a multiple of it");
    }
    if !(p.t1.is_finite() && p.t2.is_finite()) {
        return fail("needs finite exponents t1 and t2");
    }
    Ok(())
}

/// A uniform draw in `[0, 1)` from the top 53 bits.
fn uniform(rng: &mut SplitMix64) -> f64 {
    (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

fn shuffle<T>(v: &mut [T], rng: &mut SplitMix64) {
    for i in (1..v.len()).rev() {
        v.swap(i, rng.below(i + 1));
    }
}

/// A discrete power law: `P(x) ∝ x^-exponent` on `lo..=hi`.
struct PowerLaw {
    lo: usize,
    /// Cumulative probabilities of `lo, lo + 1, …, hi`; the last is 1.
    cumulative: Vec<f64>,
}

impl PowerLaw {
    fn new(lo: usize, hi: usize, exponent: f64) -> PowerLaw {
        let weights: Vec<f64> = (lo..=hi).map(|x| (x as f64).powf(-exponent)).collect();
        let total: f64 = weights.iter().sum();
        let mut acc = 0.0;
        let mut cumulative: Vec<f64> = weights
            .iter()
            .map(|w| {
                acc += w;
                acc / total
            })
            .collect();
        *cumulative.last_mut().expect("lo <= hi") = 1.0;
        PowerLaw { lo, cumulative }
    }

    fn mean(&self) -> f64 {
        let mut prev = 0.0;
        self.cumulative
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let p = c - prev;
                prev = c;
                p * (self.lo + i) as f64
            })
            .sum()
    }

    fn sample(&self, rng: &mut SplitMix64) -> usize {
        let u = uniform(rng);
        self.lo + self.cumulative.partition_point(|&c| c <= u).min(self.cumulative.len() - 1)
    }
}

/// Degrees: the power law of exponent `t1` on `[d, maxk]` with probability `q`, else on
/// `[d + 1, maxk]`, with `d` and `q` such that the mean is `k`.
struct DegreeLaw {
    low: PowerLaw,
    high: PowerLaw,
    q: f64,
}

impl DegreeLaw {
    fn new(k: f64, maxk: usize, t1: f64) -> DegreeLaw {
        let mut d = 1;
        while d < maxk && PowerLaw::new(d + 1, maxk, t1).mean() <= k {
            d += 1;
        }
        let low = PowerLaw::new(d, maxk, t1);
        let high = PowerLaw::new((d + 1).min(maxk), maxk, t1);
        let (ml, mh) = (low.mean(), high.mean());
        let q = if mh > ml { ((mh - k) / (mh - ml)).clamp(0.0, 1.0) } else { 1.0 };
        DegreeLaw { low, high, q }
    }

    fn sample(&self, rng: &mut SplitMix64) -> usize {
        if uniform(rng) < self.q { self.low.sample(rng) } else { self.high.sample(rng) }
    }
}

/// Community sizes from the power law of exponent `t2` on `[minc, maxc]` until they reach
/// `n`, then moved one at a time, at random, until they add up to `n`.
fn community_sizes(p: &LfrParams, rng: &mut SplitMix64) -> Vec<usize> {
    let law = PowerLaw::new(p.minc, p.maxc, p.t2);
    let mut sizes = Vec::new();
    let mut sum = 0;
    while sum < p.n {
        let s = law.sample(rng);
        sizes.push(s);
        sum += s;
    }
    loop {
        let (pick, step): (Vec<usize>, isize) = match sum.cmp(&p.n) {
            std::cmp::Ordering::Equal => return sizes,
            std::cmp::Ordering::Greater => ((0..sizes.len()).filter(|&c| sizes[c] > p.minc).collect(), -1),
            std::cmp::Ordering::Less => ((0..sizes.len()).filter(|&c| sizes[c] < p.maxc).collect(), 1),
        };
        if pick.is_empty() {
            // Every community at a bound: start another (or drop the last) and go on.
            if step > 0 {
                sizes.push(p.minc);
                sum += p.minc;
            } else {
                sum -= sizes.pop().expect("sum > n > 0");
            }
            continue;
        }
        let c = pick[rng.below(pick.len())];
        sizes[c] = sizes[c].wrapping_add_signed(step);
        sum = sum.wrapping_add_signed(step);
    }
}

/// Puts every node in a community larger than its internal degree, largest internal
/// degrees first, each into one of the communities with room, drawn in proportion to the
/// room left. A node that fits none has its internal degree cut to fit the largest one
/// with room.
fn assign(sizes: &[usize], internal: &mut [usize], rng: &mut SplitMix64) -> Vec<u32> {
    let mut order: Vec<usize> = (0..internal.len()).collect();
    order.sort_by_key(|&v| (std::cmp::Reverse(internal[v]), v));
    let mut room = sizes.to_vec();
    let mut community = vec![0u32; internal.len()];
    for v in order {
        let fits: Vec<usize> = (0..sizes.len()).filter(|&c| room[c] > 0 && sizes[c] > internal[v]).collect();
        let c = if fits.is_empty() {
            let c = (0..sizes.len())
                .filter(|&c| room[c] > 0)
                .max_by_key(|&c| (sizes[c], std::cmp::Reverse(c)))
                .expect("sizes add up to n");
            internal[v] = sizes[c] - 1;
            c
        } else {
            let total: usize = fits.iter().map(|&c| room[c]).sum();
            let mut r = rng.below(total);
            *fits
                .iter()
                .find(|&&c| {
                    let hit = r < room[c];
                    r = r.saturating_sub(room[c]);
                    hit
                })
                .expect("r < total")
        };
        room[c] -= 1;
        community[v] = c as u32;
    }
    community
}

/// Pairs `stubs` (a node once per stub) into new edges allowed by `ok`, not self-loops and
/// not in `placed`, which it extends: random matching for a few rounds, then each pair
/// left is joined by swapping with a random edge of this call, `(a, b)` and `(u, v)`
/// becoming `(u, a)` and `(v, b)`. Pairs that no swap fits are dropped.
fn wire(
    stubs: &mut Vec<u32>,
    ok: &dyn Fn(u32, u32) -> bool,
    placed: &mut HashSet<(u32, u32)>,
    rng: &mut SplitMix64,
) -> Vec<(u32, u32)> {
    let key = |a: u32, b: u32| (a.min(b), a.max(b));
    let fits = |a: u32, b: u32, placed: &HashSet<(u32, u32)>| a != b && ok(a, b) && !placed.contains(&key(a, b));
    let mut edges = Vec::new();
    for _ in 0..8 {
        if stubs.len() < 2 {
            break;
        }
        shuffle(stubs, rng);
        let mut left = Vec::new();
        for pair in stubs.chunks(2) {
            match *pair {
                [a, b] if fits(a, b, placed) => {
                    placed.insert(key(a, b));
                    edges.push(key(a, b));
                }
                _ => left.extend_from_slice(pair),
            }
        }
        *stubs = left;
    }
    while stubs.len() >= 2 && !edges.is_empty() {
        let (u, v) = (stubs.pop().expect("len >= 2"), stubs.pop().expect("len >= 2"));
        for _ in 0..100 {
            let i = rng.below(edges.len());
            let (mut a, mut b) = edges[i];
            if rng.next_u64() & 1 == 1 {
                std::mem::swap(&mut a, &mut b);
            }
            if fits(u, a, placed) && fits(v, b, placed) && key(u, a) != key(v, b) {
                placed.remove(&key(a, b));
                placed.insert(key(u, a));
                placed.insert(key(v, b));
                edges[i] = key(u, a);
                edges.push(key(v, b));
                break;
            }
        }
    }
    edges
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_graphs_have_the_asked_shape() {
        for mu in [0.1, 0.3, 0.5, 0.8] {
            let p = LfrParams::standard(mu, 7);
            let g = generate(&p).unwrap();
            assert_eq!(g.nodes(), 1000);
            assert!((g.mean_degree() - 20.0).abs() < 1.0, "mu {mu}: mean degree {}", g.mean_degree());
            assert!((g.mixing() - mu).abs() < 0.02, "mu {mu}: mixing {}", g.mixing());
            let sizes = g.community_sizes();
            assert_eq!(sizes.iter().sum::<usize>(), 1000);
            assert!(sizes.iter().all(|&s| (20..=100).contains(&s)), "mu {mu}: sizes {sizes:?}");
            // A simple graph.
            let mut seen = HashSet::new();
            for &(a, b) in &g.edges {
                assert!(a < b && (b as usize) < g.nodes(), "{a} {b}");
                assert!(seen.insert((a, b)), "parallel edge {a} {b}");
            }
            let max_degree = degrees(&g).into_iter().max().unwrap();
            assert!(max_degree <= 50, "mu {mu}: degree {max_degree}");
        }
    }

    #[test]
    fn degrees_follow_the_power_law() {
        // With t1 = 2 most nodes are near the smallest degree, a few near maxk.
        let g = generate(&LfrParams { n: 5000, ..LfrParams::standard(0.3, 1) }).unwrap();
        let mut d = degrees(&g);
        d.sort_unstable();
        let median = d[d.len() / 2];
        assert!((10..20).contains(&median), "median degree {median}");
        assert!(*d.last().unwrap() >= 45, "max degree {}", d.last().unwrap());
    }

    #[test]
    fn the_same_seed_gives_the_same_graph() {
        let p = LfrParams::standard(0.4, 11);
        assert_eq!(generate(&p).unwrap(), generate(&p).unwrap());
        let q = LfrParams { seed: 12, ..p.clone() };
        assert_ne!(generate(&p).unwrap(), generate(&q).unwrap());
    }

    #[test]
    fn bad_parameters_are_refused() {
        let p = LfrParams::standard(0.2, 1);
        assert!(generate(&LfrParams { mu: 1.5, ..p.clone() }).is_err());
        assert!(generate(&LfrParams { maxk: 2000, ..p.clone() }).is_err());
        assert!(generate(&LfrParams { minc: 200, ..p.clone() }).is_err());
        assert!(generate(&LfrParams { minc: 30, maxc: 30, ..p }).is_err());
    }

    fn degrees(g: &Lfr) -> Vec<usize> {
        let mut d = vec![0; g.nodes()];
        for &(a, b) in &g.edges {
            d[a as usize] += 1;
            d[b as usize] += 1;
        }
        d
    }
}

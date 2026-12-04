//! Matrix products for the reduced precisions on the CPU: `y = act(x · Wᵀ + b)` with `W`
//! kept as int8 (one scale per output row) or as f16, and the bias and activation applied
//! to each tile as it is computed.
//!
//! - int8: `x` is quantized per row (per token) to int8 with a symmetric scale, and the
//!   products are summed in i32: with AVX-512 VNNI (`vpdpbusd`, 64 products per
//!   instruction) or AVX2 (`vpmaddubsw` on the magnitudes, then `vpmaddwd`). The sums are
//!   exact; the error is the rounding of `x` and `W` to 8 bits.
//! - f16: the weights are widened to f32 as they are read (F16C) and multiplied in f32
//!   (FMA); the error is the rounding of `W` to f16.
//!
//! The weights are packed in panels of `P` output columns (the vector width) so that the
//! inner loop reads them in order, and each task computes `MR` rows × one panel. Without
//! the instructions there is a portable version, which the tests compare against; the
//! embedder does not use it (it runs such a model in f32 instead, see
//! [`Isa::for_int8`]).

use burn::tensor::f16;
use rayon::prelude::*;

/// The instructions a kernel uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    /// Plain Rust (for tests, and the reference the others are checked against).
    Portable,
    /// x86-64 AVX2 (and FMA and F16C for f16).
    Avx2,
    /// x86-64 AVX-512 (F and BW, and VNNI for int8).
    Avx512,
}

impl Isa {
    /// The best int8 kernel this CPU runs; `None` without AVX2.
    pub fn for_int8() -> Option<Isa> {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni") {
                return Some(Isa::Avx512);
            }
            if is_x86_feature_detected!("avx2") {
                return Some(Isa::Avx2);
            }
        }
        None
    }

    /// The best f16 kernel this CPU runs; `None` without AVX2, FMA and F16C.
    pub fn for_f16() -> Option<Isa> {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f") {
                return Some(Isa::Avx512);
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
                return Some(Isa::Avx2);
            }
        }
        None
    }

    /// Whether this CPU runs the `format` kernel of `self`.
    pub fn runs(self, format: Format) -> bool {
        let best = match format {
            Format::Int8 => Isa::for_int8(),
            Format::F16 => Isa::for_f16(),
        };
        match self {
            Isa::Portable => true,
            Isa::Avx2 => best.is_some(),
            Isa::Avx512 => best == Some(Isa::Avx512),
        }
    }

    /// Output columns per panel and rows per tile.
    fn shape(self, format: Format) -> (usize, usize) {
        match (self, format) {
            (Isa::Avx512, Format::Int8) => (16, 8),
            (Isa::Avx512, Format::F16) => (32, 8),
            (_, Format::Int8) => (8, 4),
            (_, Format::F16) => (16, 4),
        }
    }
}

/// How the weights are kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Int8,
    F16,
}

/// What is applied to each output after the bias.
#[derive(Clone, Copy)]
pub enum Act<'a> {
    None,
    /// `x · Φ(x)` (erf), as BERT's `gelu`.
    Gelu,
    /// `x · σ(x)`.
    Silu,
    /// Times the same element of this `[rows, outputs]` matrix (SwiGLU's gate).
    Mul(&'a [f32]),
}

enum Weights {
    /// Panels of `P` columns × `kp / 4` groups × (`P` × 4 bytes): column `c`'s inputs
    /// `4g..4g + 4` together, as the dot-product instructions take them.
    Int8 {
        w: Vec<i8>,
        /// Per output: the scale of its row.
        scale: Vec<f32>,
        /// Per output: 128 × the sum of its row (VNNI multiplies `x + 128` as unsigned).
        sum128: Vec<i32>,
        kp: usize,
    },
    /// Panels of `P` columns × `k` inputs × `P` (f16 bits).
    F16 { w: Vec<u16> },
}

/// A projection `out × in` packed for one kernel.
pub struct Packed {
    n: usize,
    k: usize,
    isa: Isa,
    weights: Weights,
    /// int8: per input, the factor `1 / s` that the input is multiplied by before it is
    /// quantized (the weights were multiplied by `s`), see [`Packed::smoothed`].
    smooth: Option<Vec<f32>>,
    /// Padded to the panels, zeros past `n`.
    bias: Option<Vec<f32>>,
}

/// An input of `rows` rows prepared for a [`Packed`] product (quantized for int8), by
/// [`Packed::prepare`].
#[derive(Default)]
pub struct Input {
    rows: usize,
    data: InputData,
}

#[derive(Default)]
enum InputData {
    #[default]
    None,
    /// Rows of `kp` bytes (`i8`, or `u8` = `i8` + 128 for VNNI) and a scale per row.
    Int8 { q: Vec<u8>, scale: Vec<f32> },
    F32(Vec<f32>),
}

fn round_up(n: usize, to: usize) -> usize {
    n.div_ceil(to) * to
}

impl Packed {
    /// `w` (`n` rows of `k`, row-major: Hugging Face's `[out, in]`) and `bias` packed in
    /// `format` for the `isa` kernel. int8 rows get the scale `max |w| / 127`.
    pub fn new(w: &[f32], n: usize, k: usize, bias: Option<&[f32]>, format: Format, isa: Isa) -> Packed {
        assert_eq!(w.len(), n * k, "weights of {n} × {k}");
        let (p, _) = isa.shape(format);
        let np = round_up(n, p);
        let weights = match format {
            Format::Int8 => {
                let kp = round_up(k, 4);
                let mut packed = vec![0i8; np * kp];
                let mut scale = vec![0f32; np];
                let mut sum128 = vec![0i32; np];
                for (row, wr) in w.chunks_exact(k).enumerate() {
                    let max = wr.iter().fold(0f32, |m, x| m.max(x.abs()));
                    let s = max / 127.0;
                    let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
                    scale[row] = s;
                    let (panel, c) = (row / p, row % p);
                    let base = panel * p * kp;
                    let mut sum = 0i32;
                    for (i, &x) in wr.iter().enumerate() {
                        let q = (x * inv).round().clamp(-127.0, 127.0) as i8;
                        sum += q as i32;
                        packed[base + (i / 4) * p * 4 + c * 4 + i % 4] = q;
                    }
                    sum128[row] = 128 * sum;
                }
                Weights::Int8 { w: packed, scale, sum128, kp }
            }
            Format::F16 => {
                let mut packed = vec![0u16; np * k];
                for (row, wr) in w.chunks_exact(k).enumerate() {
                    let (panel, c) = (row / p, row % p);
                    for (i, &x) in wr.iter().enumerate() {
                        packed[panel * p * k + i * p + c] = f16::from_f32(x).to_bits();
                    }
                }
                Weights::F16 { w: packed }
            }
        };
        let bias = bias.map(|b| {
            assert_eq!(b.len(), n, "bias of {n}");
            let mut v = b.to_vec();
            v.resize(np, 0.0);
            v
        });
        Packed { n, k, isa, weights, bias, smooth: None }
    }

    /// `w` packed as int8 with its inputs rescaled: `x · Wᵀ = (x / s) · (W · s)ᵀ`, per
    /// input `s` (SmoothQuant). Inputs with a wider range than the weights they meet get
    /// `s > 1`, which moves part of their range into the weights, where each row has its
    /// own scale. Products that share an input must share `s`.
    pub fn smoothed(w: &[f32], n: usize, k: usize, bias: Option<&[f32]>, s: &[f32], isa: Isa) -> Packed {
        assert_eq!(s.len(), k, "a factor per input");
        let scaled: Vec<f32> = w.chunks_exact(k).flat_map(|row| row.iter().zip(s).map(|(w, s)| w * s)).collect();
        let mut p = Packed::new(&scaled, n, k, bias, Format::Int8, isa);
        p.smooth = Some(s.iter().map(|s| 1.0 / s).collect());
        p
    }

    pub fn format(&self) -> Format {
        match self.weights {
            Weights::Int8 { .. } => Format::Int8,
            Weights::F16 { .. } => Format::F16,
        }
    }

    /// Outputs (rows of `W`).
    pub fn outputs(&self) -> usize {
        self.n
    }

    /// Inputs (columns of `W`).
    pub fn inputs(&self) -> usize {
        self.k
    }

    /// The bytes the weights take.
    pub fn bytes(&self) -> usize {
        let b = self.bias.as_ref().map_or(0, |b| 4 * b.len());
        b + match &self.weights {
            Weights::Int8 { w, scale, sum128, .. } => w.len() + 4 * scale.len() + 4 * sum128.len(),
            Weights::F16 { w } => 2 * w.len(),
        }
    }

    /// `x` (`rows` × `inputs()`, row-major) as this product's input, in `into` (whose
    /// buffers are reused). One input serves every product with the same format, kernel
    /// and inputs.
    pub fn prepare(&self, x: &[f32], rows: usize, into: &mut Input) {
        let k = self.k;
        assert_eq!(x.len(), rows * k, "input of {rows} × {k}");
        let (_, mr) = self.isa.shape(self.format());
        let rp = round_up(rows.max(1), mr);
        into.rows = rows;
        match &self.weights {
            Weights::Int8 { kp, .. } => {
                let kp = *kp;
                // VNNI multiplies unsigned bytes: x + 128 (and the sums are corrected).
                let offset: u8 = if self.isa == Isa::Avx512 { 128 } else { 0 };
                if !matches!(into.data, InputData::Int8 { .. }) {
                    into.data = InputData::Int8 { q: Vec::new(), scale: Vec::new() };
                }
                let InputData::Int8 { q, scale } = &mut into.data else { unreachable!() };
                q.clear();
                q.resize(rp * kp, offset);
                scale.clear();
                scale.resize(rp, 0.0);
                let (isa, smooth) = (self.isa, self.smooth.as_deref());
                q.par_chunks_mut(kp).zip(scale.par_iter_mut()).zip(x.par_chunks(k)).with_min_len(8).for_each_init(
                    || vec![0f32; if smooth.is_some() { k } else { 0 }],
                    |buf, ((q, s), x)| {
                        let x = match smooth {
                            Some(f) => {
                                for ((b, x), f) in buf.iter_mut().zip(x).zip(f) {
                                    *b = x * f;
                                }
                                &buf[..]
                            }
                            None => x,
                        };
                        *s = quantize_row(isa, x, &mut q[..k], offset);
                    },
                );
            }
            Weights::F16 { .. } => {
                if !matches!(into.data, InputData::F32(_)) {
                    into.data = InputData::F32(Vec::new());
                }
                let InputData::F32(v) = &mut into.data else { unreachable!() };
                v.clear();
                v.extend_from_slice(x);
                v.resize(rp * k, 0.0);
            }
        }
    }

    /// `act(x · Wᵀ + b)` into `out` (`x.rows` × `outputs()`), on the current rayon pool.
    pub fn forward(&self, x: &Input, act: Act<'_>, out: &mut [f32]) {
        let (m, n) = (x.rows, self.n);
        assert_eq!(out.len(), m * n, "output of {m} × {n}");
        if let Act::Mul(g) = act {
            assert_eq!(g.len(), m * n, "gate of {m} × {n}");
        }
        if m == 0 || n == 0 {
            return;
        }
        let (p, mr) = self.isa.shape(self.format());
        let panels = n.div_ceil(p);
        // About 256 rows per task, in whole tiles, and enough tasks for the threads.
        let blocks = m.div_ceil(mr);
        let per = (256 / mr).clamp(1, blocks.div_ceil(rayon::current_num_threads()).max(1));
        let chunks = blocks.div_ceil(per);
        let tile = Tile { m, n, out: SyncPtr(out.as_mut_ptr()), act, bias: self.bias.as_deref() };
        (0..chunks * panels).into_par_iter().for_each(|t| {
            let (chunk, panel) = (t / panels, t % panels);
            let rows = chunk * per * mr..((chunk + 1) * per).min(blocks) * mr;
            self.run(x, panel, rows, &tile);
        });
    }

    fn run(&self, x: &Input, panel: usize, rows: std::ops::Range<usize>, tile: &Tile<'_>) {
        match (&self.weights, &x.data) {
            (Weights::Int8 { w, scale, sum128, kp }, InputData::Int8 { q, scale: xs }) => {
                let job = Int8Job { w, ws: scale, sum128, kp: *kp, x: q, xs };
                match self.isa {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: packed for this kernel, which is only chosen when the CPU has it.
                    Isa::Avx512 => unsafe { x86::int8_avx512(&job, panel, rows, tile) },
                    #[cfg(target_arch = "x86_64")]
                    Isa::Avx2 => unsafe { x86::int8_avx2(&job, panel, rows, tile) },
                    _ => int8_portable(&job, panel, rows, tile),
                }
            }
            (Weights::F16 { w }, InputData::F32(xv)) => {
                let job = F16Job { w, k: self.k, x: xv };
                match self.isa {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: as above.
                    Isa::Avx512 => unsafe { x86::f16_avx512(&job, panel, rows, tile) },
                    #[cfg(target_arch = "x86_64")]
                    Isa::Avx2 => unsafe { x86::f16_avx2(&job, panel, rows, tile) },
                    _ => f16_portable(&job, panel, rows, tile),
                }
            }
            _ => unreachable!("an input prepared for another format"),
        }
    }
}

struct Int8Job<'a> {
    w: &'a [i8],
    ws: &'a [f32],
    // Only the VNNI kernel (x86-64) offsets its inputs.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    sum128: &'a [i32],
    kp: usize,
    x: &'a [u8],
    xs: &'a [f32],
}

struct F16Job<'a> {
    w: &'a [u16],
    k: usize,
    x: &'a [f32],
}

#[derive(Clone, Copy)]
struct SyncPtr(*mut f32);
// SAFETY: the tasks write disjoint tiles of the output.
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

/// Where a tile goes, and what is applied to it on the way.
struct Tile<'a> {
    m: usize,
    n: usize,
    out: SyncPtr,
    act: Act<'a>,
    bias: Option<&'a [f32]>,
}

impl Tile<'_> {
    /// Adds the bias to the `MR` × `P` products at rows `r0..`, columns `c0..`, applies
    /// the activation and stores the part inside the output. Inlined into each kernel, so
    /// that it is compiled with the kernel's instructions.
    #[inline(always)]
    fn finish<const P: usize, const MR: usize>(&self, vals: &mut [[f32; P]; MR], r0: usize, c0: usize) {
        let rows = MR.min(self.m.saturating_sub(r0));
        let cols = P.min(self.n - c0);
        for (r, v) in vals.iter_mut().enumerate().take(rows) {
            if let Some(b) = self.bias {
                let b: &[f32; P] = b[c0..c0 + P].try_into().unwrap();
                for c in 0..P {
                    v[c] += b[c];
                }
            }
            match self.act {
                Act::None => {}
                Act::Gelu => v.iter_mut().for_each(|x| *x = gelu(*x)),
                Act::Silu => v.iter_mut().for_each(|x| *x = silu(*x)),
                Act::Mul(g) => {
                    let g = &g[(r0 + r) * self.n + c0..][..cols];
                    for c in 0..cols {
                        v[c] *= g[c];
                    }
                }
            }
            // SAFETY: inside the output (`rows`, `cols`), and no other task writes this tile.
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), self.out.0.add((r0 + r) * self.n + c0), cols) };
        }
    }
}

/// `x` quantized to int8 (`+ offset`) into `q`; returns the scale, `max |x| / 127`.
fn quantize_row(isa: Isa, x: &[f32], q: &mut [u8], offset: u8) -> f32 {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn avx2(x: &[f32], q: &mut [u8], offset: u8) -> f32 {
        quantize(x, q, offset)
    }
    match isa {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the kernels that take int8 input need AVX2 at least.
        Isa::Avx2 | Isa::Avx512 => unsafe { avx2(x, q, offset) },
        _ => quantize(x, q, offset),
    }
}

#[inline(always)]
fn quantize(x: &[f32], q: &mut [u8], offset: u8) -> f32 {
    let mut lanes = [0f32; 16];
    let (chunks, rest) = x.as_chunks::<16>();
    for c in chunks {
        for (m, v) in lanes.iter_mut().zip(c) {
            let a = v.abs();
            *m = if a > *m { a } else { *m };
        }
    }
    let max = rest.iter().chain(&lanes).fold(0f32, |m, v| m.max(v.abs()));
    let s = max / 127.0;
    let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
    for (d, &v) in q.iter_mut().zip(x) {
        // |v · inv| ≤ 127 (up to rounding, which the cast saturates).
        *d = ((v * inv).round_ties_even() as i32).clamp(-127, 127) as i8 as u8;
        *d = d.wrapping_add(offset);
    }
    s
}

/// `eˣ` (`e⁻⁸⁶` below that), to about 2e-7 relative, branch-free (so that it vectorizes): `2ⁿ · e^r` with
/// `n` rounded by adding 1.5 · 2²³, which leaves it in the low bits of the mantissa.
#[inline(always)]
pub(crate) fn exp(x: f32) -> f32 {
    const ROUND: f32 = 12_582_912.0;
    // Comparisons rather than `clamp`, which keeps NaN and so does not vectorize.
    // e⁻⁸⁶ and the polynomial stay normal floats (subnormals are slow).
    let x = if x < -86.0 { -86.0 } else { x };
    let x = if x > 88.0 { 88.0 } else { x };
    let t = x * std::f32::consts::LOG2_E + ROUND;
    let n = t - ROUND;
    let r = x - n * 0.693_145_75 - n * 1.428_606_8e-6;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    p * f32::from_bits(t.to_bits().wrapping_sub(ROUND.to_bits()).wrapping_add(127) << 23)
}

/// `erf(x)`, to about 2e-7 (Abramowitz and Stegun 7.1.26).
#[inline(always)]
fn erf(x: f32) -> f32 {
    // Past 4, erf is 1 in f32; stopping there keeps `exp(-a²)` away from subnormals.
    let a = x.abs();
    let a = if a > 4.0 { 4.0 } else { a };
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let y = t * (0.254_829_6 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152_1 + t * 1.061_405_4))));
    let e = 1.0 - y * exp(-a * a);
    e.copysign(x)
}

#[inline(always)]
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}

fn int8_portable(j: &Int8Job<'_>, panel: usize, rows: std::ops::Range<usize>, tile: &Tile<'_>) {
    const P: usize = 8;
    const MR: usize = 4;
    let w = &j.w[panel * P * j.kp..][..P * j.kp];
    for r0 in rows.step_by(MR) {
        let mut vals = [[0f32; P]; MR];
        for (r, v) in vals.iter_mut().enumerate() {
            let x = &j.x[(r0 + r) * j.kp..][..j.kp];
            for (c, out) in v.iter_mut().enumerate() {
                let mut acc = 0i32;
                for g in 0..j.kp / 4 {
                    for t in 0..4 {
                        acc += x[4 * g + t] as i8 as i32 * w[g * P * 4 + c * 4 + t] as i32;
                    }
                }
                *out = acc as f32 * j.ws[panel * P + c] * j.xs[r0 + r];
            }
        }
        tile.finish(&mut vals, r0, panel * P);
    }
}

fn f16_portable(j: &F16Job<'_>, panel: usize, rows: std::ops::Range<usize>, tile: &Tile<'_>) {
    const P: usize = 16;
    const MR: usize = 4;
    let w = &j.w[panel * P * j.k..][..P * j.k];
    for r0 in rows.step_by(MR) {
        let mut vals = [[0f32; P]; MR];
        for (r, v) in vals.iter_mut().enumerate() {
            let x = &j.x[(r0 + r) * j.k..][..j.k];
            for (i, &xi) in x.iter().enumerate() {
                for c in 0..P {
                    v[c] = xi.mul_add(f16::from_bits(w[i * P + c]).to_f32(), v[c]);
                }
            }
        }
        tile.finish(&mut vals, r0, panel * P);
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::ops::Range;

    use super::{F16Job, Int8Job, Tile};

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn int8_avx512(j: &Int8Job<'_>, panel: usize, rows: Range<usize>, tile: &Tile<'_>) {
        const P: usize = 16;
        const MR: usize = 8;
        let kp = j.kp;
        // SAFETY: the panel, rows and scales are inside the packed buffers (padded to
        // whole panels and tiles), and loads are unaligned.
        unsafe {
            let w = j.w.as_ptr().add(panel * P * kp);
            let ws = _mm512_loadu_ps(j.ws.as_ptr().add(panel * P));
            let sum128 = _mm512_loadu_si512(j.sum128.as_ptr().add(panel * P).cast());
            for r0 in rows.step_by(MR) {
                let x = j.x.as_ptr().add(r0 * kp);
                let mut acc = [_mm512_setzero_si512(); MR];
                for g in 0..kp / 4 {
                    let wv = _mm512_loadu_si512(w.add(g * P * 4).cast());
                    for (r, a) in acc.iter_mut().enumerate() {
                        let xb = _mm512_set1_epi32(x.add(r * kp + g * 4).cast::<i32>().read_unaligned());
                        *a = _mm512_dpbusd_epi32(*a, xb, wv);
                    }
                }
                let mut vals = [[0f32; P]; MR];
                for (r, a) in acc.iter().enumerate() {
                    let v = _mm512_cvtepi32_ps(_mm512_sub_epi32(*a, sum128));
                    let v = _mm512_mul_ps(v, _mm512_mul_ps(ws, _mm512_set1_ps(*j.xs.get_unchecked(r0 + r))));
                    _mm512_storeu_ps(vals[r].as_mut_ptr(), v);
                }
                tile.finish(&mut vals, r0, panel * P);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn int8_avx2(j: &Int8Job<'_>, panel: usize, rows: Range<usize>, tile: &Tile<'_>) {
        const P: usize = 8;
        const MR: usize = 4;
        let kp = j.kp;
        // SAFETY: as in `int8_avx512`.
        unsafe {
            let w = j.w.as_ptr().add(panel * P * kp);
            let ws = _mm256_loadu_ps(j.ws.as_ptr().add(panel * P));
            let ones = _mm256_set1_epi16(1);
            for r0 in rows.step_by(MR) {
                let x = j.x.as_ptr().add(r0 * kp);
                let mut acc = [_mm256_setzero_si256(); MR];
                for g in 0..kp / 4 {
                    let wv = _mm256_loadu_si256(w.add(g * P * 4).cast());
                    for (r, a) in acc.iter_mut().enumerate() {
                        let xb = _mm256_set1_epi32(x.add(r * kp + g * 4).cast::<i32>().read_unaligned());
                        // |x| (unsigned) × (w with the sign of x): pairs fit i16, as
                        // neither is -128.
                        let p = _mm256_maddubs_epi16(_mm256_abs_epi8(xb), _mm256_sign_epi8(wv, xb));
                        *a = _mm256_add_epi32(*a, _mm256_madd_epi16(p, ones));
                    }
                }
                let mut vals = [[0f32; P]; MR];
                for (r, a) in acc.iter().enumerate() {
                    let v = _mm256_cvtepi32_ps(*a);
                    let v = _mm256_mul_ps(v, _mm256_mul_ps(ws, _mm256_set1_ps(*j.xs.get_unchecked(r0 + r))));
                    _mm256_storeu_ps(vals[r].as_mut_ptr(), v);
                }
                tile.finish(&mut vals, r0, panel * P);
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn f16_avx512(j: &F16Job<'_>, panel: usize, rows: Range<usize>, tile: &Tile<'_>) {
        const P: usize = 32;
        const MR: usize = 8;
        let k = j.k;
        // SAFETY: as in `int8_avx512`.
        unsafe {
            let w = j.w.as_ptr().add(panel * P * k);
            for r0 in rows.step_by(MR) {
                let x = j.x.as_ptr().add(r0 * k);
                let mut lo = [_mm512_setzero_ps(); MR];
                let mut hi = [_mm512_setzero_ps(); MR];
                for i in 0..k {
                    let w0 = _mm512_cvtph_ps(_mm256_loadu_si256(w.add(i * P).cast()));
                    let w1 = _mm512_cvtph_ps(_mm256_loadu_si256(w.add(i * P + 16).cast()));
                    for r in 0..MR {
                        let xb = _mm512_set1_ps(*x.add(r * k + i));
                        lo[r] = _mm512_fmadd_ps(xb, w0, lo[r]);
                        hi[r] = _mm512_fmadd_ps(xb, w1, hi[r]);
                    }
                }
                let mut vals = [[0f32; P]; MR];
                for r in 0..MR {
                    _mm512_storeu_ps(vals[r].as_mut_ptr(), lo[r]);
                    _mm512_storeu_ps(vals[r].as_mut_ptr().add(16), hi[r]);
                }
                tile.finish(&mut vals, r0, panel * P);
            }
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn f16_avx2(j: &F16Job<'_>, panel: usize, rows: Range<usize>, tile: &Tile<'_>) {
        const P: usize = 16;
        const MR: usize = 4;
        let k = j.k;
        // SAFETY: as in `int8_avx512`.
        unsafe {
            let w = j.w.as_ptr().add(panel * P * k);
            for r0 in rows.step_by(MR) {
                let x = j.x.as_ptr().add(r0 * k);
                let mut lo = [_mm256_setzero_ps(); MR];
                let mut hi = [_mm256_setzero_ps(); MR];
                for i in 0..k {
                    let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(i * P).cast()));
                    let w1 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(i * P + 8).cast()));
                    for r in 0..MR {
                        let xb = _mm256_set1_ps(*x.add(r * k + i));
                        lo[r] = _mm256_fmadd_ps(xb, w0, lo[r]);
                        hi[r] = _mm256_fmadd_ps(xb, w1, hi[r]);
                    }
                }
                let mut vals = [[0f32; P]; MR];
                for r in 0..MR {
                    _mm256_storeu_ps(vals[r].as_mut_ptr(), lo[r]);
                    _mm256_storeu_ps(vals[r].as_mut_ptr().add(8), hi[r]);
                }
                tile.finish(&mut vals, r0, panel * P);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values in about [-1, 1].
    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s % 20_001) as f32 / 10_000.0 - 1.0
            })
            .collect()
    }

    fn reference(x: &[f32], w: &[f32], b: &[f32], m: usize, n: usize, k: usize, act: Act<'_>) -> Vec<f64> {
        let mut out = vec![0f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut y = b[c] as f64 + (0..k).map(|i| x[r * k + i] as f64 * w[c * k + i] as f64).sum::<f64>();
                y = match act {
                    Act::None => y,
                    Act::Gelu => 0.5 * y * (1.0 + libm_erf(y / 2f64.sqrt())),
                    Act::Silu => y / (1.0 + (-y).exp()),
                    Act::Mul(g) => y * g[r * n + c] as f64,
                };
                out[r * n + c] = y;
            }
        }
        out
    }

    /// erf in f64 (Abramowitz and Stegun 7.1.26 is too coarse for a reference: a series).
    fn libm_erf(x: f64) -> f64 {
        // erf(x) = 2/√π Σ (-1)ⁿ x^(2n+1) / (n! (2n+1)), fine for |x| < 6 in f64.
        if x.abs() > 5.0 {
            return x.signum();
        }
        let mut sum = 0.0;
        let mut term = x;
        for n in 0..200 {
            sum += term / (2 * n + 1) as f64;
            term *= -x * x / (n + 1) as f64;
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    }

    #[test]
    fn activations() {
        for i in -800..=800 {
            let x = i as f32 / 100.0;
            let (g, s) = (gelu(x) as f64, silu(x) as f64);
            let xd = x as f64;
            assert!((g - 0.5 * xd * (1.0 + libm_erf(xd / 2f64.sqrt()))).abs() < 1e-6, "gelu({x})");
            assert!((s - xd / (1.0 + (-xd).exp())).abs() < 1e-6 * xd.abs().max(1.0), "silu({x})");
            assert!(((exp(x) as f64) / xd.exp() - 1.0).abs() < 1e-6, "exp({x})");
        }
        assert_eq!(exp(-200.0), exp(-86.0));
        assert!(exp(-86.0).is_normal() && erf(4.0) == 1.0 && erf(-30.0) == -1.0);
        assert!(gelu(-100.0).abs() < 1e-30 && gelu(100.0) == 100.0 && silu(-100.0).abs() < 1e-30);
    }

    /// Every kernel this CPU has against f64 products of the rounded weights; odd sizes,
    /// so that rows and columns end inside tiles.
    #[test]
    fn kernels_match_a_reference() {
        let (m, n, k) = (13, 45, 70);
        let x = values(m * k, 1);
        let w = values(n * k, 2);
        let b = values(n, 3);
        let g = values(m * n, 4);
        for format in [Format::Int8, Format::F16] {
            for isa in [Isa::Portable, Isa::Avx2, Isa::Avx512] {
                if !isa.runs(format) {
                    continue;
                }
                let p = Packed::new(&w, n, k, Some(&b), format, isa);
                let mut input = Input::default();
                p.prepare(&x, m, &mut input);
                for act in [Act::None, Act::Gelu, Act::Silu, Act::Mul(&g)] {
                    let mut out = vec![f32::NAN; m * n];
                    pool().install(|| p.forward(&input, act, &mut out));
                    let want = reference(&x, &w, &b, m, n, k, act);
                    // int8: about √k · (½ step of x) · (½ step of w) per product.
                    let tol = if format == Format::Int8 { 0.08 } else { 2e-3 };
                    for (i, (&o, &e)) in out.iter().zip(&want).enumerate() {
                        assert!((o as f64 - e).abs() < tol, "{format:?} {isa:?} [{}, {}]: {o} vs {e}", i / n, i % n);
                    }
                }
            }
        }
    }

    /// The SIMD kernels give the portable kernel's sums (int8: exactly the same integer
    /// sums, so the same values up to the order of the f32 scaling).
    #[test]
    fn simd_kernels_agree_with_the_portable_one() {
        let (m, n, k) = (37, 70, 389);
        let x = values(m * k, 5);
        let w = values(n * k, 6);
        for format in [Format::Int8, Format::F16] {
            let portable = Packed::new(&w, n, k, None, format, Isa::Portable);
            let mut want = vec![0f32; m * n];
            let mut input = Input::default();
            portable.prepare(&x, m, &mut input);
            portable.forward(&input, Act::None, &mut want);
            for isa in [Isa::Avx2, Isa::Avx512] {
                if !isa.runs(format) {
                    continue;
                }
                let p = Packed::new(&w, n, k, None, format, isa);
                let mut out = vec![0f32; m * n];
                let mut input = Input::default();
                p.prepare(&x, m, &mut input);
                pool().install(|| p.forward(&input, Act::None, &mut out));
                for (o, e) in out.iter().zip(&want) {
                    assert!((o - e).abs() <= 1e-5 * e.abs().max(1.0), "{format:?} {isa:?}: {o} vs {e}");
                }
            }
        }
    }

    /// Smoothing changes the rounding, not the product.
    #[test]
    fn smoothed_products() {
        let (m, n, k) = (9, 20, 33);
        let mut x = values(m * k, 8);
        // An input with a wide range, as layer norms give some channels.
        for r in 0..m {
            x[r * k + 3] *= 40.0;
        }
        let w = values(n * k, 9);
        let s: Vec<f32> = (0..k).map(|i| if i == 3 { 6.0 } else { 0.8 }).collect();
        let want = reference(&x, &w, &vec![0.0; n], m, n, k, Act::None);
        let err = |p: &Packed| {
            let mut input = Input::default();
            p.prepare(&x, m, &mut input);
            let mut out = vec![0f32; m * n];
            p.forward(&input, Act::None, &mut out);
            out.iter().zip(&want).map(|(o, e)| (*o as f64 - e).abs()).fold(0.0, f64::max)
        };
        let plain = err(&Packed::new(&w, n, k, None, Format::Int8, Isa::Portable));
        let smoothed = err(&Packed::smoothed(&w, n, k, None, &s, Isa::Portable));
        assert!(smoothed < 0.6 * plain, "smoothed {smoothed}, plain {plain}");
    }

    #[test]
    fn zero_rows_and_zero_inputs() {
        let w = values(16, 7);
        for format in [Format::Int8, Format::F16] {
            let p = Packed::new(&w, 4, 4, Some(&[1.0, 2.0, 3.0, 4.0]), format, Isa::Portable);
            let mut input = Input::default();
            p.prepare(&[], 0, &mut input);
            p.forward(&input, Act::None, &mut []);
            let mut out = vec![0.0; 4];
            p.prepare(&[0.0; 4], 1, &mut input);
            p.forward(&input, Act::None, &mut out);
            assert_eq!(out, [1.0, 2.0, 3.0, 4.0]);
        }
    }

    fn pool() -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap()
    }
}

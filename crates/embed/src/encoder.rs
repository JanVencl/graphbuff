//! Encoder models in Burn, with weights read from a Hugging Face `model.safetensors` (F32,
//! F16 or BF16), one tensor at a time so the whole file is never in memory.
//!
//! ## Architectures
//!
//! * BERT: `BertModel` key names, with or without a `bert.` prefix.
//! * XLM-RoBERTa: the same names, possibly with a `roberta.` prefix; positions start after
//!   the padding id.
//! * nomic-bert (`NomicBertModel`): one `Wqkv` projection, rotary positions, SwiGLU, no
//!   biases.
//!
//! ## Forward pass
//!
//! 1. Embeddings: word + token type [+ position], gathered on the host, then LayerNorm.
//! 2. N layers of: self-attention (rotary on queries and keys), add & norm, feed-forward
//!    (GELU or SwiGLU), add & norm.
//! 3. Pooling: mean over the mask, or the first token.
//! 4. Optional L2 normalization.
//!
//! Results match `transformers` to about 1e-6 (`tests/golden.rs`).
//!
//! ## Precision
//!
//! In f32 (the default) every weight is an f32 tensor. Reduced precisions ([`Precision`])
//! change only the large products and the word embeddings:
//!
//! * CPU: the attention and feed-forward projections are [`Packed`] as int8 or f16 and run
//!   on the host by [`crate::kernels`], with bias and GELU or SwiGLU applied per tile.
//!   * The whole encoder stack then runs on the host: layer norms, rotary positions and
//!     attention in f32, each text only as long as its own tokens.
//!   * Pooling and the optional heads stay f32 tensors.
//!   * For int8, inputs of projections behind a layer norm are smoothed with that norm's
//!     weights (no calibration data).
//!   * Word embeddings are kept as int8 rows (one scale each) or f16.
//! * GPU with f16 shaders (`f16` only): projection weights are f16 tensors and their
//!   products run in f16; the rest stays f32.
//!
//! ## Heads and rotary scaling
//!
//! * Optional heads on the last hidden states (bge-m3): `sparse_linear` (hidden → 1), whose
//!   ReLU is each token's lexical weight; `colbert_linear` (hidden → n), a vector per token
//!   after the first.
//! * With rotary scaling (nomic-bert's dynamic NTK), a text longer than the trained length
//!   gets a larger rotary base computed from its own length, not the padded batch's, so a
//!   vector never depends on the texts batched with it.

use std::path::Path;

use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};

use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData, activation, bf16, f16};
use rayon::prelude::*;
use graphbuff::json::{self, Json};

use crate::kernels::{Act, Format, Input, Isa, Packed};
use crate::manifest::{Architecture, Pooling, Precision};
use crate::registry::{FeedForward, ModelConfig, Positions};
use crate::tokenize::Padded;

/// A projection: a Burn tensor (f32, or f16 on a GPU), or packed for the host kernels.
// A model has a few dozen: boxing either variant would save nothing worth the indirection.
#[allow(clippy::large_enum_variant)]
enum Linear {
    Dense {
        /// `[in, out]` (Hugging Face stores `[out, in]`).
        w: Tensor<2>,
        b: Option<Tensor<1>>,
    },
    Host(Packed),
}

impl Linear {
    fn outputs(&self) -> usize {
        match self {
            Linear::Dense { w, .. } => w.dims()[1],
            Linear::Host(p) => p.outputs(),
        }
    }

    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let Linear::Dense { w, b: bias } = self else { unreachable!("packed projections run in Encoder::host_layers") };
        let [b, t, i] = x.dims();
        let out = w.dims()[1];
        let x = x.reshape([b * t, i]);
        // f16 weights (on a GPU): the product in f16, the result back in f32.
        let y = match w.dtype() {
            DType::F16 => x.cast(FloatDType::F16).matmul(w.clone()).cast(FloatDType::F32),
            _ => x.matmul(w.clone()),
        };
        let y = match bias {
            Some(bias) => y + bias.clone().unsqueeze::<2>(),
            None => y,
        };
        y.reshape([b, t, out])
    }

    fn packed(&self) -> &Packed {
        match self {
            Linear::Host(p) => p,
            Linear::Dense { .. } => unreachable!("an f32 projection in a packed model"),
        }
    }
}

struct LayerNorm {
    w: Tensor<1>,
    b: Tensor<1>,
    eps: f64,
    /// `w` and `b` on the host, for the packed models.
    host: (Vec<f32>, Vec<f32>),
}

impl LayerNorm {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let mean = x.clone().mean_dim(2);
        let xc = x - mean;
        let var = xc.clone().powf_scalar(2.0).mean_dim(2);
        xc / (var + self.eps).sqrt() * self.w.clone().unsqueeze::<3>() + self.b.clone().unsqueeze::<3>()
    }

    /// The rows of `x` (plus those of `add`, if given) normalized, in place, on the host.
    fn host(&self, x: &mut [f32], add: Option<&[f32]>) {
        let (w, b) = &self.host;
        let h = w.len();
        let eps = self.eps as f32;
        x.par_chunks_mut(h).enumerate().with_min_len(16).for_each(|(r, row)| {
            if let Some(a) = add {
                for (x, a) in row.iter_mut().zip(&a[r * h..][..h]) {
                    *x += a;
                }
            }
            let mean = sum(row) / h as f32;
            let mut sq = [0f32; 8];
            let (chunks, rest) = row.as_chunks::<8>();
            let tail: f32 = rest.iter().map(|x| (x - mean) * (x - mean)).sum();
            for c in chunks {
                for (s, x) in sq.iter_mut().zip(c) {
                    *s += (x - mean) * (x - mean);
                }
            }
            let inv = 1.0 / ((sq.iter().sum::<f32>() + tail) / h as f32 + eps).sqrt();
            for ((x, w), b) in row.iter_mut().zip(w).zip(b) {
                *x = (*x - mean) * inv * w + b;
            }
        });
    }
}

/// The sum of `v`, in eight lanes (so that it vectorizes).
fn sum(v: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let (chunks, rest) = v.as_chunks::<8>();
    let tail: f32 = rest.iter().sum();
    for c in chunks {
        for (s, x) in lanes.iter_mut().zip(c) {
            *s += x;
        }
    }
    lanes.iter().sum::<f32>() + tail
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    lanes.iter().sum::<f32>() + tail
}

// One per layer: boxing the larger variant would save nothing worth an indirection.
#[allow(clippy::large_enum_variant)]
enum Ffn {
    Gelu { inner: Linear, out: Linear },
    SwiGlu { up: Linear, gate: Linear, down: Linear },
}

impl Ffn {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        match self {
            Ffn::Gelu { inner, out } => out.forward(activation::gelu(inner.forward(x))),
            Ffn::SwiGlu { up, gate, down } => down.forward(up.forward(x.clone()) * activation::silu(gate.forward(x))),
        }
    }
}

struct Layer {
    q: Linear,
    k: Linear,
    v: Linear,
    attn_out: Linear,
    attn_norm: LayerNorm,
    ffn: Ffn,
    out_norm: LayerNorm,
}

/// The buffers of a forward pass on the host, reused from layer to layer.
#[derive(Default)]
struct Scratch {
    input: Input,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ctx: Vec<f32>,
    y: Vec<f32>,
    hidden: Vec<f32>,
    gate: Vec<f32>,
}

/// `act(x · Wᵀ + b)` of the prepared `input` (`rows` rows) into `out`.
fn product(p: &Packed, input: &Input, rows: usize, act: Act<'_>, out: &mut Vec<f32>) {
    // Every element is written.
    out.resize(rows * p.outputs(), 0.0);
    out.truncate(rows * p.outputs());
    p.forward(input, act, out);
}

/// `x` (`[rows, width, heads × dims]`) with each head's halves rotated by the angles of
/// `cos` and `sin` (`[tables, width, dims]`: one table for all rows, or one per row), as
/// [`rotate`] does.
fn rotate_host(x: &mut [f32], (cos, sin, tables): &(Vec<f32>, Vec<f32>, usize), width: usize, heads: usize, dims: usize) {
    let half = dims / 2;
    x.par_chunks_mut(dims).enumerate().with_min_len(64).for_each(|(n, v)| {
        let token = n / heads;
        let table = if *tables == 1 { 0 } else { token / width };
        let at = (table * width + token % width) * dims;
        let (c, s) = (&cos[at..][..dims], &sin[at..][..dims]);
        for d in 0..half {
            let (a, b) = (v[d], v[d + half]);
            v[d] = a * c[d] - b * s[d];
            v[d + half] = b * c[d + half] + a * s[d + half];
        }
    });
}

/// Scaled dot-product attention on the host, each row over its own `lens[row]` tokens
/// (padding is neither attended to nor computed: its outputs are 0). `q`, `k`, `v` and
/// the result are `[rows, width, heads × dims]`.
#[allow(clippy::too_many_arguments)]
fn attention_host(q: &[f32], k: &[f32], v: &[f32], ctx: &mut Vec<f32>, lens: &[usize], width: usize, heads: usize, dims: usize) {
    let h = heads * dims;
    let scale = 1.0 / (dims as f32).sqrt();
    let parts: Vec<(usize, usize, Vec<f32>)> = (0..lens.len() * heads)
        .into_par_iter()
        .map(|task| {
            let (r, head) = (task / heads, task % heads);
            let len = lens[r];
            let at = |i: usize| (r * width + i) * h + head * dims..(r * width + i) * h + (head + 1) * dims;
            let mut out = vec![0f32; len * dims];
            let mut p = vec![0f32; len];
            for i in 0..len {
                let qi = &q[at(i)];
                let mut max = f32::NEG_INFINITY;
                for (j, pj) in p.iter_mut().enumerate() {
                    *pj = dot(qi, &k[at(j)]) * scale;
                    max = if *pj > max { *pj } else { max };
                }
                let mut total = 0.0;
                for pj in p.iter_mut() {
                    *pj = crate::kernels::exp(*pj - max);
                    total += *pj;
                }
                let o = &mut out[i * dims..][..dims];
                for (j, pj) in p.iter().enumerate() {
                    let w = pj / total;
                    for (o, x) in o.iter_mut().zip(&v[at(j)]) {
                        *o += w * x;
                    }
                }
            }
            (r, head, out)
        })
        .collect();
    ctx.clear();
    ctx.resize(lens.len() * width * h, 0.0);
    for (r, head, out) in parts {
        for (i, o) in out.chunks_exact(dims).enumerate() {
            ctx[(r * width + i) * h + head * dims..][..dims].copy_from_slice(o);
        }
    }
}

/// A loaded encoder model.
pub struct Encoder {
    config: ModelConfig,
    device: Device,
    /// The embedding tables, row-major `[rows, hidden]`, on the host: a batch's rows are
    /// gathered and summed here and uploaded once. (The wgpu backend's `select` fails in
    /// Burn 0.22.1, and the gather is a copy either way.) `pos` is empty for rotary
    /// positions.
    word: Table,
    pos: Vec<f32>,
    typ: Vec<f32>,
    emb_norm: LayerNorm,
    layers: Vec<Layer>,
    /// `sparse_linear`: hidden → 1.
    sparse: Option<Linear>,
    /// `colbert_linear`: hidden → `colbert_dims`.
    colbert: Option<Linear>,
    precision: Precision,
    fallback: Option<String>,
    /// The layers run on the host ([`Encoder::host_layers`]).
    packed: bool,
}

/// The heads a model has besides its encoder (model.toml's `sparse` and
/// `multi_vector`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Heads {
    pub sparse: bool,
    pub multi_vector: bool,
}

/// How a model's projections run, from its precision, the device and the CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Compute {
    F32,
    /// f16 weight tensors and f16 products: a GPU with f16 shaders.
    GpuF16,
    /// Packed for the host kernels: the CPU.
    Host(Format, Isa),
}

impl Compute {
    fn precision(self) -> Precision {
        match self {
            Compute::F32 => Precision::F32,
            Compute::GpuF16 | Compute::Host(Format::F16, _) => Precision::F16,
            Compute::Host(Format::Int8, _) => Precision::Int8,
        }
    }
}

/// How `requested` runs on `device` (a GPU if `gpu`), and why it runs in f32 instead if it
/// can't run as asked.
fn plan(requested: Precision, gpu: bool, device: &Device) -> (Compute, Option<String>) {
    let instead = |why: &str| (Compute::F32, Some(format!("precision {requested} is not available ({why}), so it runs in f32")));
    match (requested, gpu) {
        (Precision::F32, _) => (Compute::F32, None),
        (Precision::F16, false) => match Isa::for_f16() {
            Some(isa) => (Compute::Host(Format::F16, isa), None),
            None => instead("the CPU lacks AVX2, FMA or F16C"),
        },
        (Precision::Int8, false) => match Isa::for_int8() {
            Some(isa) => (Compute::Host(Format::Int8, isa), None),
            None => instead("the CPU lacks AVX2"),
        },
        (Precision::F16, true) if device.supports_dtype(FloatDType::F16) => (Compute::GpuF16, None),
        (Precision::F16, true) => instead("the GPU has no f16 shaders"),
        (Precision::Int8, true) => instead("int8 runs on the CPU only"),
    }
}

/// A word embedding table, row-major `[rows, hidden]`.
enum Table {
    F32(Vec<f32>),
    F16(Vec<f16>),
    /// Each row as int8 with its scale (`max |row| / 127`).
    Int8 { q: Vec<i8>, scale: Vec<f32> },
}

impl Table {
    /// Row `i` of `h` values: the table's own, or widened into `buf`.
    fn row<'a>(&'a self, i: usize, h: usize, buf: &'a mut [f32]) -> &'a [f32] {
        match self {
            Table::F32(v) => &v[i * h..][..h],
            Table::F16(v) => {
                for (d, x) in buf.iter_mut().zip(&v[i * h..][..h]) {
                    *d = x.to_f32();
                }
                buf
            }
            Table::Int8 { q, scale } => {
                let s = scale[i];
                for (d, &x) in buf.iter_mut().zip(&q[i * h..][..h]) {
                    *d = x as f32 * s;
                }
                buf
            }
        }
    }
}

/// The tensors of a `model.safetensors`, read one at a time from the file.
struct TensorFile {
    file: std::fs::File,
    /// Where the data starts (after the header).
    data: u64,
    tensors: BTreeMap<String, Entry>,
}

struct Entry {
    dtype: String,
    shape: Vec<usize>,
    /// Byte range in the data.
    start: u64,
    end: u64,
}

impl TensorFile {
    fn open(path: &Path) -> Result<TensorFile, String> {
        let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let size = file.metadata().map_err(|e| e.to_string())?.len();
        let mut len = [0u8; 8];
        file.read_exact(&mut len).map_err(|_| "not a safetensors file (too short)")?;
        let len = u64::from_le_bytes(len);
        if len > 100 << 20 || len + 8 > size {
            return Err("not a safetensors file (bad header length)".into());
        }
        let mut header = vec![0u8; len as usize];
        file.read_exact(&mut header).map_err(|e| e.to_string())?;
        let header = std::str::from_utf8(&header).map_err(|_| "the safetensors header is not UTF-8")?;
        let Ok(Json::Object(o)) = json::parse(header) else { return Err("the safetensors header is not a JSON object".into()) };
        let available = size - 8 - len;
        let mut tensors = BTreeMap::new();
        for (name, v) in o {
            if name == "__metadata__" {
                continue;
            }
            let bad = || format!("the safetensors header has a bad entry for `{name}`");
            let Json::Object(e) = v else { return Err(bad()) };
            let int = |j: &Json| match j {
                Json::Int(n) if *n >= 0 => Some(*n as u64),
                _ => None,
            };
            let (Some(Json::String(dtype)), Some(Json::Array(shape)), Some(Json::Array(offsets))) =
                (e.get("dtype"), e.get("shape"), e.get("data_offsets"))
            else {
                return Err(bad());
            };
            let shape: Vec<usize> = shape.iter().map(|d| int(d).map(|d| d as usize)).collect::<Option<_>>().ok_or_else(bad)?;
            let [start, end] = &offsets[..] else { return Err(bad()) };
            let (Some(start), Some(end)) = (int(start), int(end)) else { return Err(bad()) };
            let width = match dtype.as_str() {
                "F32" => Some(4),
                "F16" | "BF16" => Some(2),
                _ => None,
            };
            let count = shape.iter().try_fold(1u64, |n, &d| n.checked_mul(d as u64));
            if start > end || end > available || width.is_some_and(|w| count.and_then(|c| c.checked_mul(w)) != Some(end - start)) {
                return Err(bad());
            }
            tensors.insert(name, Entry { dtype: dtype.clone(), shape, start, end });
        }
        Ok(TensorFile { file, data: 8 + len, tensors })
    }

    /// The tensor `name`, with or without a `bert.` or `roberta.` prefix.
    fn find(&self, name: &str) -> Option<&Entry> {
        ["", "bert.", "roberta."].iter().find_map(|p| self.tensors.get(&format!("{p}{name}")))
    }

    /// The values of `name` (as f32) in order, a chunk at a time.
    fn read(&self, name: &str, e: &Entry, mut f: impl FnMut(&[f32])) -> Result<(), String> {
        let width = match e.dtype.as_str() {
            "F32" => 4,
            "F16" | "BF16" => 2,
            other => return Err(format!("`{name}` is {other}; only F32, F16 and BF16 weights are supported")),
        };
        let mut file = &self.file;
        file.seek(SeekFrom::Start(self.data + e.start)).map_err(|e| e.to_string())?;
        let mut left = (e.end - e.start) as usize;
        let mut bytes = vec![0u8; left.min(1 << 20)];
        let mut values = Vec::with_capacity(bytes.len() / width);
        while left > 0 {
            let n = left.min(bytes.len());
            file.read_exact(&mut bytes[..n]).map_err(|err| format!("reading `{name}`: {err}"))?;
            values.clear();
            match e.dtype.as_str() {
                "F32" => values.extend(bytes[..n].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c))),
                "F16" => values.extend(bytes[..n].as_chunks::<2>().0.iter().map(|c| f16::from_le_bytes(*c).to_f32())),
                _ => values.extend(bytes[..n].as_chunks::<2>().0.iter().map(|c| bf16::from_le_bytes(*c).to_f32())),
            }
            f(&values);
            left -= n;
        }
        Ok(())
    }
}

struct Weights<'a> {
    file: TensorFile,
    device: &'a Device,
    compute: Compute,
}

impl Weights<'_> {
    fn tensor<const D: usize>(&self, name: &str, shape: [usize; D]) -> Result<Tensor<D>, String> {
        Ok(self.upload(self.host(name, shape)?, shape))
    }

    fn upload<const D: usize>(&self, data: Vec<f32>, shape: [usize; D]) -> Tensor<D> {
        Tensor::from_data(TensorData::new(data, shape.to_vec()), self.device)
    }

    /// The entry `name`, checked to have `shape`.
    fn entry(&self, name: &str, shape: &[usize]) -> Result<&Entry, String> {
        let e = self.file.find(name).ok_or_else(|| format!("the weights have no `{name}`"))?;
        if e.shape != shape {
            return Err(format!("`{name}` has shape {:?}, expected {shape:?}", e.shape));
        }
        Ok(e)
    }

    /// The weights `name`, checked to have `shape`, as host floats (half-precision
    /// weights widened).
    fn host<const D: usize>(&self, name: &str, shape: [usize; D]) -> Result<Vec<f32>, String> {
        let e = self.entry(name, &shape)?;
        let mut out = Vec::with_capacity(shape.iter().product());
        self.file.read(name, e, |v| out.extend_from_slice(v))?;
        Ok(out)
    }

    /// The word embedding table `name` (`[rows, h]`) in the precision of the model.
    fn table(&self, name: &str, rows: usize, h: usize) -> Result<Table, String> {
        let e = self.entry(name, &[rows, h])?;
        let (mut half, mut q, mut scale) = (Vec::new(), Vec::new(), Vec::new());
        let mut row = Vec::with_capacity(h);
        let mut take = |v: &[f32]| match self.compute {
            Compute::F32 => unreachable!(),
            Compute::GpuF16 | Compute::Host(Format::F16, _) => half.extend(v.iter().map(|&x| f16::from_f32(x))),
            Compute::Host(Format::Int8, _) => {
                for &x in v {
                    row.push(x);
                    if row.len() == h {
                        let s = row.iter().fold(0f32, |m, x| m.max(x.abs())) / 127.0;
                        let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
                        q.extend(row.iter().map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8));
                        scale.push(s);
                        row.clear();
                    }
                }
            }
        };
        match self.compute {
            Compute::F32 => return Ok(Table::F32(self.host(name, [rows, h])?)),
            _ => self.file.read(name, e, &mut take)?,
        }
        Ok(match self.compute {
            Compute::Host(Format::Int8, _) => Table::Int8 { q, scale },
            _ => Table::F16(half),
        })
    }

    /// The shape of the weights `name`.
    fn shape(&self, name: &str) -> Result<Vec<usize>, String> {
        self.file.find(name).map(|e| e.shape.clone()).ok_or_else(|| format!("the weights have no `{name}`"))
    }

    fn bias(&self, name: &str, size: usize, has: bool) -> Result<Option<Vec<f32>>, String> {
        has.then(|| self.host(name, [size])).transpose()
    }

    /// A projection of the model's body, in its precision.
    fn linear(&self, prefix: &str, input: usize, output: usize, bias: bool) -> Result<Linear, String> {
        let w = self.host(&format!("{prefix}.weight"), [output, input])?;
        let b = self.bias(&format!("{prefix}.bias"), output, bias)?;
        Ok(self.projection(w, b, input, output))
    }

    /// Projections that take the same input, the output of `norm`: `(prefix, outputs)`.
    fn linears(&self, parts: &[(&str, usize)], input: usize, bias: bool, norm: &LayerNorm) -> Result<Vec<Linear>, String> {
        let parts = parts
            .iter()
            .map(|&(prefix, output)| {
                let w = self.host(&format!("{prefix}.weight"), [output, input])?;
                Ok((w, self.bias(&format!("{prefix}.bias"), output, bias)?, output))
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(self.projections(parts, input, norm))
    }

    /// `parts` (weights `[output, input]`, bias, outputs), which take the same input, the
    /// output of `norm`, as projections in the model's precision. In int8 their input is
    /// smoothed: a layer norm's output ranges over about `|γ| + |β|` per channel, and
    /// where that is wide (outlier channels) quantizing the tokens per row loses the
    /// small channels. The factor per input channel is `√(range / max |w|)`, taken over
    /// all the parts (SmoothQuant with α = ½, the range estimated from the norm rather
    /// than measured).
    fn projections(&self, parts: Vec<(Vec<f32>, Option<Vec<f32>>, usize)>, input: usize, norm: &LayerNorm) -> Vec<Linear> {
        let Compute::Host(Format::Int8, isa) = self.compute else {
            return parts.into_iter().map(|(w, b, output)| self.projection(w, b, input, output)).collect();
        };
        let (gamma, beta) = &norm.host;
        let mut wmax = vec![0f32; input];
        for (w, _, _) in &parts {
            for row in w.chunks_exact(input) {
                for (m, x) in wmax.iter_mut().zip(row) {
                    *m = m.max(x.abs());
                }
            }
        }
        let s: Vec<f32> = (0..input)
            .map(|c| {
                let range = gamma[c].abs() + beta[c].abs();
                if range > 0.0 && wmax[c] > 0.0 { (range / wmax[c]).sqrt() } else { 1.0 }
            })
            .collect();
        parts
            .into_iter()
            .map(|(w, b, output)| Linear::Host(Packed::smoothed(&w, output, input, b.as_deref(), &s, isa)))
            .collect()
    }

    /// `w` (`[output, input]`) and `b` as a projection in the model's precision.
    fn projection(&self, w: Vec<f32>, b: Option<Vec<f32>>, input: usize, output: usize) -> Linear {
        match self.compute {
            Compute::F32 => Linear::Dense { w: self.upload(w, [output, input]).transpose(), b: b.map(|b| self.upload(b, [output])) },
            Compute::GpuF16 => {
                let half: Vec<f16> = w.iter().map(|&x| f16::from_f32(x)).collect();
                let w = Tensor::from_data(TensorData::new(half, [output, input]), (self.device, DType::F16));
                Linear::Dense { w: w.transpose(), b: b.map(|b| self.upload(b, [output])) }
            }
            Compute::Host(format, isa) => Linear::Host(Packed::new(&w, output, input, b.as_deref(), format, isa)),
        }
    }

    /// A head's projection: always f32 (they are small, and their outputs are the result).
    fn head(&self, prefix: &str, input: usize, output: usize) -> Result<Linear, String> {
        Ok(Linear::Dense {
            w: self.tensor(&format!("{prefix}.weight"), [output, input])?.transpose(),
            b: Some(self.tensor(&format!("{prefix}.bias"), [output])?),
        })
    }

    /// The `parts` equal projections that `prefix` stacks (nomic-bert's `Wqkv`: query,
    /// key and value), each `input` → `output`, which take the output of `norm`.
    fn split_linear(&self, prefix: &str, parts: usize, input: usize, output: usize, bias: bool, norm: &LayerNorm) -> Result<Vec<Linear>, String> {
        let w = self.host(&format!("{prefix}.weight"), [parts * output, input])?;
        let b = self.bias(&format!("{prefix}.bias"), parts * output, bias)?;
        let parts = (0..parts)
            .map(|i| {
                let w = w[i * output * input..][..output * input].to_vec();
                let b = b.as_ref().map(|b| b[i * output..][..output].to_vec());
                (w, b, output)
            })
            .collect();
        Ok(self.projections(parts, input, norm))
    }

    fn norm(&self, prefix: &str, size: usize, eps: f64) -> Result<LayerNorm, String> {
        let w = self.host(&format!("{prefix}.weight"), [size])?;
        let b = self.host(&format!("{prefix}.bias"), [size])?;
        Ok(LayerNorm { w: self.upload(w.clone(), [size]), b: self.upload(b.clone(), [size]), eps, host: (w, b) })
    }
}

/// The layers of a BERT or XLM-RoBERTa model, after the embeddings' `norm`.
fn bert_layers(w: &Weights<'_>, c: &ModelConfig, norm: &LayerNorm) -> Result<Vec<Layer>, String> {
    let (h, ff, eps) = (c.hidden_size, c.intermediate_size, c.layer_norm_eps);
    let mut layers: Vec<Layer> = Vec::with_capacity(c.num_hidden_layers);
    for i in 0..c.num_hidden_layers {
        let p = format!("encoder.layer.{i}");
        let input = layers.last().map_or(norm, |l| &l.out_norm);
        let names = ["query", "key", "value"].map(|n| format!("{p}.attention.self.{n}"));
        let [q, k, v]: [Linear; 3] = w
            .linears(&names.each_ref().map(|n| (n.as_str(), h)), h, true, input)?
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        let attn_out = w.linear(&format!("{p}.attention.output.dense"), h, h, true)?;
        let attn_norm = w.norm(&format!("{p}.attention.output.LayerNorm"), h, eps)?;
        let inner = w.linears(&[(&format!("{p}.intermediate.dense"), ff)], h, true, &attn_norm)?.remove(0);
        let out = w.linear(&format!("{p}.output.dense"), ff, h, true)?;
        let out_norm = w.norm(&format!("{p}.output.LayerNorm"), h, eps)?;
        layers.push(Layer { q, k, v, attn_out, attn_norm, ffn: Ffn::Gelu { inner, out }, out_norm });
    }
    Ok(layers)
}

/// The layers of a nomic-bert model, after the embeddings' `norm`.
fn nomic_layers(w: &Weights<'_>, c: &ModelConfig, norm: &LayerNorm) -> Result<Vec<Layer>, String> {
    let (h, ff, eps) = (c.hidden_size, c.intermediate_size, c.layer_norm_eps);
    let mut layers: Vec<Layer> = Vec::with_capacity(c.num_hidden_layers);
    for i in 0..c.num_hidden_layers {
        let p = format!("encoder.layers.{i}");
        let input = layers.last().map_or(norm, |l| &l.out_norm);
        let [q, k, v]: [Linear; 3] = w
            .split_linear(&format!("{p}.attn.Wqkv"), 3, h, h, c.attention_bias, input)?
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        let attn_out = w.linear(&format!("{p}.attn.out_proj"), h, h, c.attention_bias)?;
        let attn_norm = w.norm(&format!("{p}.norm1"), h, eps)?;
        let [up, gate]: [Linear; 2] = w
            .linears(&[(&format!("{p}.mlp.fc11"), ff), (&format!("{p}.mlp.fc12"), ff)], h, c.ffn_in_bias, &attn_norm)?
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        let down = w.linear(&format!("{p}.mlp.fc2"), ff, h, c.ffn_out_bias)?;
        let out_norm = w.norm(&format!("{p}.norm2"), h, eps)?;
        layers.push(Layer { q, k, v, attn_out, attn_norm, ffn: Ffn::SwiGlu { up, gate, down }, out_norm });
    }
    Ok(layers)
}

/// `cos` and `sin` of the rotary angles for positions `0..width`, one table per base
/// (`[bases, 1, width, dims]`), with each half repeated (as GPT-NeoX and nomic-bert rotate
/// the halves). In f32, as PyTorch computes them.
fn rotary_tables(bases: &[f64], width: usize, dims: usize, device: &Device) -> (Tensor<4>, Tensor<4>) {
    let (cos, sin) = rotary_values(bases, width, dims);
    let t = |v: Vec<f32>| Tensor::<4>::from_data(TensorData::new(v, [bases.len(), 1, width, dims]), device);
    (t(cos), t(sin))
}

/// The values of [`rotary_tables`], on the host.
fn rotary_values(bases: &[f64], width: usize, dims: usize) -> (Vec<f32>, Vec<f32>) {
    let half = dims / 2;
    let n = bases.len() * width * dims;
    let (mut cos, mut sin) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for &base in bases {
        let inv: Vec<f32> = (0..half).map(|j| 1.0 / (base as f32).powf((2 * j) as f32 / dims as f32)).collect();
        for p in 0..width {
            for j in 0..dims {
                let angle = p as f32 * inv[j % half];
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
    }
    (cos, sin)
}

/// The rotary base of each row of `batch` (from its own length), or one base if they all
/// have the same; `None` for learned positions.
fn row_bases(positions: &Positions, batch: &Padded, dims: usize) -> Option<Vec<f64>> {
    let bases: Vec<f64> = batch
        .mask
        .chunks_exact(batch.width.max(1))
        .map(|row| positions.rotary_base(row.iter().filter(|&&m| m > 0.0).count(), dims))
        .collect::<Option<_>>()?;
    match bases.first() {
        Some(&b) if bases.iter().all(|&x| x == b) => Some(vec![b]),
        Some(_) => Some(bases),
        None => positions.rotary_base(0, dims).map(|b| vec![b]),
    }
}

/// `x` (`[batch, heads, tokens, dims]`) rotated by the angles of `cos` and `sin`.
fn rotate(x: Tensor<4>, cos: &Tensor<4>, sin: &Tensor<4>) -> Tensor<4> {
    let half = x.dims()[3] / 2;
    let first = x.clone().narrow(3, 0, half);
    let second = x.clone().narrow(3, half, half);
    let turned = Tensor::cat(vec![second.neg(), first], 3);
    x * cos.clone() + turned * sin.clone()
}

impl Encoder {
    /// Loads `model.safetensors` from `file` onto `device` (a GPU if `gpu`), with
    /// `heads`, in `precision` if the device can run it (else in f32: see
    /// [`Encoder::fallback`]).
    pub fn load(
        file: &Path,
        config: &ModelConfig,
        heads: Heads,
        device: &Device,
        precision: Precision,
        gpu: bool,
    ) -> Result<Encoder, String> {
        let (compute, fallback) = plan(precision, gpu, device);
        let file = TensorFile::open(file).map_err(|e| format!("{}: {e}", file.display()))?;
        let w = Weights { file, device, compute };
        let c = config;
        let h = c.hidden_size;
        let (layers, emb_norm) = match c.architecture {
            Architecture::Bert | Architecture::XlmRoberta => {
                let norm = w.norm("embeddings.LayerNorm", h, c.layer_norm_eps)?;
                (bert_layers(&w, c, &norm)?, norm)
            }
            Architecture::NomicBert => {
                let norm = w.norm("emb_ln", h, c.layer_norm_eps)?;
                (nomic_layers(&w, c, &norm)?, norm)
            }
        };
        let pos = match c.positions {
            Positions::Learned { .. } => w.host("embeddings.position_embeddings.weight", [c.max_position_embeddings, h])?,
            Positions::Rotary { .. } => Vec::new(),
        };
        let sparse = heads.sparse.then(|| w.head("sparse_linear", h, 1)).transpose()?;
        let colbert = match heads.multi_vector {
            false => None,
            true => {
                let out = match w.shape("colbert_linear.weight")?[..] {
                    [out, i] if i == h => out,
                    ref s => return Err(format!("`colbert_linear.weight` has shape {s:?}, expected [n, {h}]")),
                };
                Some(w.head("colbert_linear", h, out)?)
            }
        };
        Ok(Encoder {
            sparse,
            colbert,
            word: w.table("embeddings.word_embeddings.weight", c.vocab_size, h)?,
            pos,
            typ: w.host("embeddings.token_type_embeddings.weight", [c.type_vocab_size, h])?,
            emb_norm,
            layers,
            config: config.clone(),
            device: device.clone(),
            precision: compute.precision(),
            fallback,
            packed: matches!(compute, Compute::Host(..)),
        })
    }

    /// The precision it runs in.
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// Why it runs in f32 rather than the precision asked for, if so.
    pub fn fallback(&self) -> Option<&str> {
        self.fallback.as_deref()
    }

    /// About the most memory a forward pass of `rows` × `width` tokens holds at once:
    /// the hidden states and their copies, the feed-forward layer, and the attention
    /// scores (`heads × width²` per row), in f32.
    pub fn activation_bytes(&self, rows: usize, width: usize) -> usize {
        let c = &self.config;
        let ffn = match c.feed_forward {
            FeedForward::Gelu => 2,
            FeedForward::SwiGlu => 3,
        };
        let per_token = 6 * c.hidden_size + ffn * c.intermediate_size + 2 * c.num_attention_heads * width;
        4usize.saturating_mul(rows).saturating_mul(width).saturating_mul(per_token)
    }

    /// The vectors of a padded batch, one per row.
    pub fn embed(&self, batch: &Padded, pooling: Pooling, normalize: bool) -> Result<Vec<Vec<f32>>, String> {
        let (b, t, h) = (batch.rows, batch.width, self.config.hidden_size);
        let (x, mask) = self.hidden(batch)?;
        let pooled = match pooling {
            Pooling::Mean => {
                let m = mask.reshape([b, t, 1]);
                let summed = (x * m.clone()).sum_dim(1).reshape([b, h]);
                summed / m.sum_dim(1).reshape([b, 1]).clamp_min(1e-9)
            }
            Pooling::Cls => x.narrow(1, 0, 1).reshape([b, h]),
        };
        let pooled = if normalize {
            let norm = pooled.clone().powf_scalar(2.0).sum_dim(1).sqrt().clamp_min(1e-12);
            pooled / norm
        } else {
            pooled
        };
        let flat: Vec<f32> = pooled.into_data().try_to_vec().map_err(|e| format!("reading the result: {e:?}"))?;
        Ok(flat.chunks_exact(h).map(<[f32]>::to_vec).collect())
    }

    /// Whether it has `sparse_linear` and `colbert_linear`.
    pub fn heads(&self) -> Heads {
        Heads { sparse: self.sparse.is_some(), multi_vector: self.colbert.is_some() }
    }

    /// Each token's lexical weight, `relu(sparse_linear(h))`, per row for its tokens
    /// (padding left out). Fails without the head.
    pub fn sparse(&self, batch: &Padded) -> Result<Vec<Vec<f32>>, String> {
        let head = self.sparse.as_ref().ok_or("the model has no sparse head (`sparse_linear`)")?;
        let (x, _) = self.hidden(batch)?;
        let w = activation::relu(head.forward(x));
        let flat: Vec<f32> = w.into_data().try_to_vec().map_err(|e| format!("reading the result: {e:?}"))?;
        Ok(rows_of(batch, &flat, 1).map(|(_, r)| r.to_vec()).collect())
    }

    /// A vector per token after the first (`colbert_linear(h[1..])`), up to the row's last
    /// token, L2-normalized if `normalize`. Fails without the head.
    pub fn multi(&self, batch: &Padded, normalize: bool) -> Result<Vec<Vec<Vec<f32>>>, String> {
        let head = self.colbert.as_ref().ok_or("the model has no multi-vector head (`colbert_linear`)")?;
        let out = head.outputs();
        let (x, _) = self.hidden(batch)?;
        let flat: Vec<f32> = head.forward(x).into_data().try_to_vec().map_err(|e| format!("reading the result: {e:?}"))?;
        Ok(rows_of(batch, &flat, out)
            .map(|(_, r)| {
                r.chunks_exact(out)
                    .skip(1)
                    .map(|v| {
                        let mut v = v.to_vec();
                        if normalize {
                            let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
                            v.iter_mut().for_each(|x| *x /= n);
                        }
                        v
                    })
                    .collect()
            })
            .collect())
    }

    /// The last hidden states of a padded batch, `[rows, width, hidden]`, and its mask.
    fn hidden(&self, batch: &Padded) -> Result<(Tensor<3>, Tensor<2>), String> {
        let (b, t, h) = (batch.rows, batch.width, self.config.hidden_size);
        if t > self.config.max_tokens {
            return Err(format!("{t} tokens is more than the model's {}", self.config.max_tokens));
        }
        let vocab = self.config.vocab_size as i64;
        if let Some(bad) = batch.ids.iter().find(|&&i| i < 0 || i >= vocab) {
            return Err(format!("token id {bad} is outside the model's vocabulary of {vocab}"));
        }
        if let Some(bad) = batch.type_ids.iter().find(|&&i| i < 0 || i >= self.config.type_vocab_size as i64) {
            return Err(format!("token type id {bad} is outside the model's {}", self.config.type_vocab_size));
        }
        let dev = &self.device;
        let heads = self.config.num_attention_heads;
        let hd = h / heads;
        // word + token type + position, in that order (as transformers adds them). With
        // padding only at the end, token i of a row is at position i (padding gets
        // positions too, but nothing attends to it or pools it).
        let offset = match self.config.positions {
            Positions::Learned { offset } => Some(offset),
            Positions::Rotary { .. } => None,
        };
        let mut x = vec![0f32; b * t * h];
        let mut row = vec![0f32; h];
        for (n, out) in x.chunks_exact_mut(h).enumerate() {
            let (id, ty) = (batch.ids[n] as usize, batch.type_ids[n] as usize);
            let (word, typ) = (self.word.row(id, h, &mut row), &self.typ[ty * h..][..h]);
            for k in 0..h {
                out[k] = word[k] + typ[k];
            }
            if let Some(offset) = offset {
                let pos = &self.pos[(offset + n % t) * h..][..h];
                for k in 0..h {
                    out[k] += pos[k];
                }
            }
        }
        let mask = Tensor::<2>::from_data(TensorData::new(batch.mask.clone(), [b, t]), dev);
        if self.packed {
            self.host_layers(&mut x, batch);
            return Ok((Tensor::<3>::from_data(TensorData::new(x, [b, t, h]), dev), mask));
        }
        let x = Tensor::<3>::from_data(TensorData::new(x, [b, t, h]), dev);
        let mut x = self.emb_norm.forward(x);

        // Added to the attention scores: 0 for tokens, very negative for padding.
        let bias = (mask.clone().neg() + 1.0).mul_scalar(-1e9).reshape([b, 1, 1, t]);
        let scale = 1.0 / (hd as f64).sqrt();
        let rotary = row_bases(&self.config.positions, batch, hd).map(|bases| rotary_tables(&bases, t, hd, dev));
        let split = |y: Tensor<3>| y.reshape([b, t, heads, hd]).swap_dims(1, 2);
        for l in &self.layers {
            let mut q = split(l.q.forward(x.clone()));
            let mut k = split(l.k.forward(x.clone()));
            let v = split(l.v.forward(x.clone()));
            if let Some((cos, sin)) = &rotary {
                q = rotate(q, cos, sin);
                k = rotate(k, cos, sin);
            }
            let scores = q.matmul(k.transpose()).mul_scalar(scale) + bias.clone();
            let ctx = activation::softmax(scores, 3).matmul(v).swap_dims(1, 2).reshape([b, t, h]);
            x = l.attn_norm.forward(l.attn_out.forward(ctx) + x);
            let ff = l.ffn.forward(x.clone());
            x = l.out_norm.forward(ff + x);
        }
        Ok((x, mask))
    }

    /// The layer norm of the embeddings `x` (`[rows, width, hidden]` of `batch`) and the
    /// layers, on the host with the packed projections.
    fn host_layers(&self, x: &mut [f32], batch: &Padded) {
        let (b, t, h) = (batch.rows, batch.width, self.config.hidden_size);
        let m = b * t;
        let heads = self.config.num_attention_heads;
        let hd = h / heads;
        let lens: Vec<usize> = batch.mask.chunks_exact(t.max(1)).map(|r| r.iter().filter(|&&v| v > 0.0).count()).collect();
        let rotary = row_bases(&self.config.positions, batch, hd).map(|bases| {
            let (cos, sin) = rotary_values(&bases, t, hd);
            (cos, sin, bases.len())
        });
        let mut s = Scratch::default();
        self.emb_norm.host(x, None);
        for l in &self.layers {
            let q = l.q.packed();
            q.prepare(x, m, &mut s.input);
            product(q, &s.input, m, Act::None, &mut s.q);
            product(l.k.packed(), &s.input, m, Act::None, &mut s.k);
            product(l.v.packed(), &s.input, m, Act::None, &mut s.v);
            if let Some(rotary) = &rotary {
                rotate_host(&mut s.q, rotary, t, heads, hd);
                rotate_host(&mut s.k, rotary, t, heads, hd);
            }
            attention_host(&s.q, &s.k, &s.v, &mut s.ctx, &lens, t, heads, hd);
            let out = l.attn_out.packed();
            out.prepare(&s.ctx, m, &mut s.input);
            product(out, &s.input, m, Act::None, &mut s.y);
            l.attn_norm.host(x, Some(&s.y));
            match &l.ffn {
                Ffn::Gelu { inner, out } => {
                    let (inner, out) = (inner.packed(), out.packed());
                    inner.prepare(x, m, &mut s.input);
                    product(inner, &s.input, m, Act::Gelu, &mut s.hidden);
                    out.prepare(&s.hidden, m, &mut s.input);
                    product(out, &s.input, m, Act::None, &mut s.y);
                }
                Ffn::SwiGlu { up, gate, down } => {
                    let (up, gate, down) = (up.packed(), gate.packed(), down.packed());
                    gate.prepare(x, m, &mut s.input);
                    product(gate, &s.input, m, Act::Silu, &mut s.gate);
                    product(up, &s.input, m, Act::Mul(&s.gate), &mut s.hidden);
                    down.prepare(&s.hidden, m, &mut s.input);
                    product(down, &s.input, m, Act::None, &mut s.y);
                }
            }
            l.out_norm.host(x, Some(&s.y));
        }
    }
}

/// The rows of `flat` (`[rows, width, per]`, as `batch` is padded), each cut to its
/// tokens: `(row, its tokens × per values)`.
fn rows_of<'a>(batch: &'a Padded, flat: &'a [f32], per: usize) -> impl Iterator<Item = (usize, &'a [f32])> + 'a {
    let width = batch.width;
    (0..batch.rows).map(move |r| {
        let len = batch.mask[r * width..][..width].iter().filter(|&&m| m > 0.0).count();
        (r, &flat[r * width * per..][..len * per])
    })
}

//! Per-model benchmark: load time, texts/s at batch sizes 1, 32 and 128, and memory. Run
//! once per model and precision.
//!
//! * Memory is the resident set after loading and the process's peak, which includes the
//!   largest batch's activations.
//! * Input: 256 sentences of 8 to 40 words (about 10 to 50 tokens), embedded as documents;
//!   a batch of 1 is one text per call.
//!
//! ```text
//! cargo run --release -p graphbuff-embed --example precisionbench -- --model path/to/model/minilm
//! cargo run --release -p graphbuff-embed --example precisionbench -- --model ... --precision int8
//! cargo run --release -p graphbuff-embed --example precisionbench --features gpu -- --model ... --device gpu
//! ```
//!
//! Options:
//!
//! * `--model DIR`: default is the tiny test fixture.
//! * `--precision f32|f16|int8`: default is the model's `model.toml`.
//! * `--device cpu|gpu`
//! * `--threads N`: 0 means half the cores.
//! * `--seconds S`: time per batch size, default 3.
//! * `--batches 1,32,128`

use std::path::PathBuf;
use std::time::Instant;

use graphbuff::{EmbedOptions, Embedder};
use graphbuff_embed::{DeviceKind, EmbedderConfig, LocalEmbedder, ModelSpec, Registry};

const WORDS: &[&str] = &[
    "graph", "databases", "store", "nodes", "and", "relationships", "between", "them", "while", "a", "vector",
    "index", "finds", "similar", "embeddings", "quickly", "the", "model", "turns", "text", "into", "numbers",
    "people", "who", "know", "each", "other", "live", "in", "cities", "near", "rivers", "of", "Europe",
];

/// `n` different sentences of 8 to 40 words.
fn texts(n: usize) -> Vec<String> {
    (0..n)
        .map(|i| {
            let words = 8 + (i * 13) % 33;
            let mut s: String =
                (0..words).map(|j| WORDS[(i * 7 + j * 5 + j * j) % WORDS.len()]).collect::<Vec<_>>().join(" ");
            s.push('.');
            s
        })
        .collect()
}

/// The process's `VmHWM` (peak resident set) or `VmRSS` (resident now) in MiB (Linux;
/// 0 elsewhere).
fn status_mib(key: &str) -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with(key)).map(str::to_string))
        .and_then(|l| l.split_whitespace().nth(1).and_then(|kb| kb.parse::<f64>().ok()))
        .map_or(0.0, |kb| kb / 1024.0)
}

fn main() {
    let mut model = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny-bert");
    let mut precision: Option<String> = None;
    let mut device = DeviceKind::Cpu;
    let mut threads = 0;
    let mut seconds = 3.0;
    let mut batches = vec![1, 32, 128];
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || it.next().unwrap_or_else(|| panic!("{arg} needs a value"));
        match arg.as_str() {
            "--model" => model = PathBuf::from(value()),
            "--precision" => precision = Some(value()),
            "--device" => {
                device = match value().as_str() {
                    "cpu" => DeviceKind::Cpu,
                    "gpu" => DeviceKind::Gpu,
                    d => panic!("--device cpu|gpu, not {d}"),
                }
            }
            "--threads" => threads = value().parse().expect("--threads N"),
            "--seconds" => seconds = value().parse().expect("--seconds S"),
            "--batches" => batches = value().split(',').map(|b| b.parse().expect("--batches 1,32,128")).collect(),
            other => panic!("unknown argument {other} (see the file's docs)"),
        }
    }
    let name = model.file_name().and_then(|n| n.to_str()).unwrap_or("model").to_string();
    let mut spec = ModelSpec::read(&name, &model).unwrap();
    if let Some(p) = &precision {
        spec.manifest.precision = Some(p.parse().unwrap());
    }
    let max_batch = batches.iter().copied().max().unwrap_or(1);
    let config = EmbedderConfig { batch_size: max_batch, threads, device, ..Default::default() };
    let e = LocalEmbedder::new(Registry::from_specs([spec]), config).unwrap();
    let opts = EmbedOptions::default();
    let none = || Ok(());
    let before = status_mib("VmRSS:");
    let t = Instant::now();
    e.embed(None, &["warm up"], &opts, &none).unwrap();
    let load = t.elapsed().as_secs_f64();
    let ts = texts(256);
    let refs: Vec<&str> = ts.iter().map(String::as_str).collect();
    let tokens: usize = refs.iter().map(|t| e.token_ids(None, t, &opts).unwrap().len()).sum();
    println!(
        "model {name}, precision {}, device {device:?}, {} thread(s); texts of {:.0} tokens on average",
        precision.as_deref().unwrap_or("(model.toml)"),
        if threads == 0 { std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).max(1)) } else { threads },
        tokens as f64 / refs.len() as f64
    );
    println!(
        "load + first text: {:.0} ms; resident {before:.0} MiB before, {:.0} MiB after (peak so far {:.0} MiB)",
        load * 1e3,
        status_mib("VmRSS:"),
        status_mib("VmHWM:")
    );
    for &batch in &batches {
        // One untimed pass over the texts, then whole passes until `seconds` are up.
        let pass = |chunk: usize| {
            for c in refs.chunks(chunk) {
                e.embed(None, c, &opts, &none).unwrap();
            }
        };
        pass(batch);
        let t = Instant::now();
        let mut n = 0;
        while t.elapsed().as_secs_f64() < seconds {
            pass(batch);
            n += refs.len();
        }
        println!("batch {batch:>4}: {:>8.1} texts/s", n as f64 / t.elapsed().as_secs_f64());
    }
    println!("peak resident: {:.0} MiB", status_mib("VmHWM:"));
}

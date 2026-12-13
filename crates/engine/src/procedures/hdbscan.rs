//! `algo.hdbscan`: density-based clusters of the nodes' vectors, with noise, from
//! [`graphbuff_ann::hdbscan::clusters`].
//!
//! * Vectors are read in node-id order by [`node_vectors::read`], as for `algo.kmeans`.
//! * `label`: the smallest node id in the cluster, or with `consecutiveIds` 0, 1, 2, … in
//!   that order; -1 for noise.
//! * Core distances come from the k-NN of [`graphbuff_ann::knn::top_k`] (on the GPU with
//!   the GPU backend); the rest runs on the CPU.

use graphbuff_ann::hdbscan;
use graphbuff_core::{Error, Result, Value, VectorRows};

use super::modes::{self, NodeOutput};
use super::{AlgoConfig, ProcedureContext, ProcedureType, node_vectors, per_node};

const NAME: &str = "algo.hdbscan";

fn bad<T>(m: String) -> Result<T> {
    Err(Error::Semantic(format!("{NAME}: {m}")))
}

pub(super) fn algo_hdbscan(ctx: &ProcedureContext<'_>, config: &Value) -> Result<NodeOutput> {
    let cfg = AlgoConfig::parse_nodes(
        NAME,
        config,
        &[
            ("nodeProperty", ProcedureType::String, Value::Null),
            ("minClusterSize", ProcedureType::Integer, Value::Int(5)),
            ("samples", ProcedureType::Integer, Value::Int(10)),
            ("similarity", ProcedureType::String, Value::String("EUCLIDEAN".into())),
            ("consecutiveIds", ProcedureType::Boolean, Value::Bool(false)),
        ],
    )?;
    let Some(key) = cfg.get("nodeProperty").as_str() else { return bad("`nodeProperty` is required".into()) };
    let (min_size, samples) = (cfg.int("minClusterSize"), cfg.int("samples"));
    if min_size < 2 {
        return bad(format!("`minClusterSize` must be at least 2, not {min_size}"));
    }
    if samples < 1 {
        return bad(format!("`samples` must be at least 1, not {samples}"));
    }
    let similarity = node_vectors::similarity(cfg.get("similarity")).or_else(bad)?;
    let consecutive = cfg.flag("consecutiveIds");
    let csr = ctx.subgraph(&cfg.labels)?;
    ctx.check_interrupt()?;
    let (vectors, d) = node_vectors::read(ctx, NAME, &cfg.labels, key, similarity, &csr)?;
    let found = if d == 0 {
        Vec::new()
    } else {
        let rows = VectorRows::new(d, vectors);
        let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
        let (min_size, samples) = (usize::try_from(min_size).unwrap_or(usize::MAX), usize::try_from(samples).unwrap_or(usize::MAX));
        hdbscan::clusters(&*ctx.kernels(), &rows, similarity, samples, min_size, threads, &|| ctx.check_interrupt())?
    };
    ctx.check_interrupt()?;
    // Clusters are numbered by their smallest node, first seen in node order.
    let mut number: Vec<Option<i64>> = vec![None; found.len()];
    let mut seen = 0;
    let labels: Vec<i64> = found
        .iter()
        .map(|c| match c {
            None => -1,
            Some(c) => *number[*c as usize].get_or_insert_with(|| {
                seen += 1;
                if consecutive { seen - 1 } else { csr.node_id(*c).0 as i64 }
            }),
        })
        .collect();
    let rows = per_node(&csr, |i| Value::Int(labels[i]));
    let summary = move || {
        let clustered: Vec<i64> = labels.iter().copied().filter(|&l| l >= 0).collect();
        let (count, distribution) = modes::size_distribution(&clustered);
        let noise = (labels.len() - clustered.len()) as i64;
        vec![Value::Int(labels.len() as i64), count, Value::Int(noise), distribution]
    };
    Ok(NodeOutput::new(rows, summary))
}

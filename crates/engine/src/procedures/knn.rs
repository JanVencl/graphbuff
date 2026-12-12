//! `algo.knn`, `algo.knn.stats` and `algo.knn.write`: the k-nearest-neighbour graph of the
//! nodes' vectors, from [`graphbuff_ann::knn::top_k`].
//!
//! * Vectors are read in node-id order by [`node_vectors::read`], as for `algo.kmeans`.
//! * The stream form yields `node1, node2, similarity` per neighbour: by `node1` in node-id
//!   order, then nearest first, the smaller node id first on a tie.
//! * The write form creates one relationship per row, from `node1` to `node2`, with the
//!   similarity in property `writeProperty`.

use std::collections::BTreeMap;

use graphbuff_ann::knn::{self, Neighbours};
use graphbuff_core::clock::Instant;
use graphbuff_core::{Csr, Error, Result, Value, VectorRows};

use super::modes::{self, millis, write_config};
use super::{AlgoConfig, ProcedureContext, ProcedureRows, ProcedureSignature, ProcedureType, Procedures, node_vectors};

const NAME: &str = "algo.knn";

/// The columns of the stats form before `computeMillis`.
const SUMMARY: [&str; 4] = ["nodesCompared", "nodePairsConsidered", "similarityPairs", "similarityDistribution"];

const SETTINGS: &str = "nodeLabels, nodeProperty, topK (10), similarityCutoff (0), similarity ('COSINE' or 'EUCLIDEAN')";

fn bad<T>(m: String) -> Result<T> {
    Err(Error::Semantic(format!("{NAME}: {m}")))
}

/// Registers `algo.knn`, `algo.knn.stats` and `algo.knn.write`.
pub(super) fn register(p: &mut Procedures) {
    let config = || Value::map(BTreeMap::new());
    let stream = ProcedureSignature::new(NAME, super::NONE, ["node1", "node2", "similarity"])
        .optional("config", config())
        .description(&format!(
            "The exact k-nearest-neighbour graph of the nodes' vectors in nodeProperty (required; lists of numbers \
             of one dimension): for each node, the topK others of highest similarity at least similarityCutoff, \
             nearest first, the smaller node id first on a tie. similarity: cosine (1 + cos) / 2, or Euclidean \
             1 / (1 + d²). Config: {SETTINGS}."
        ));
    let stats_columns = || SUMMARY.into_iter().chain(["computeMillis"]);
    let stats = ProcedureSignature::new(&format!("{NAME}.stats"), super::NONE, stats_columns())
        .optional("config", config())
        .description(&format!(
            "The summary of {NAME} without changing the graph: {}, and computeMillis. Config as {NAME}.",
            SUMMARY.join(", ")
        ));
    let write = ProcedureSignature::new(
        &format!("{NAME}.write"),
        super::NONE,
        stats_columns().chain(["writeMillis", "relationshipsWritten"]),
    )
    .optional("config", config())
    .writes()
    .description(&format!(
        "Runs {NAME} and creates a relationship of type writeRelationshipType (required) from node1 to node2 per \
         row, with the similarity in property writeProperty (required); yields the columns of {NAME}.stats, \
         writeMillis and relationshipsWritten. Config as {NAME}, with writeRelationshipType and writeProperty."
    ));
    p.register(stream, |ctx, args| {
        let (csr, found) = compute(ctx, &args[0])?;
        Ok(stream_rows(&csr, &found))
    })
    .expect("built-in procedures are valid");
    p.register(stats, |ctx, args| {
        let started = Instant::now();
        let (csr, found) = compute(ctx, &args[0])?;
        let mut row = summary(&csr, &found);
        row.push(millis(started));
        Ok(vec![row])
    })
    .expect("built-in procedures are valid");
    p.register(write, |ctx, args| {
        let (config, [rel_type, property]) = write_config(NAME, &args[0], ["writeRelationshipType", "writeProperty"])?;
        let started = Instant::now();
        let (csr, found) = compute(ctx, &config)?;
        let mut row = summary(&csr, &found);
        row.push(millis(started));
        let started = Instant::now();
        let nodes = csr.nodes();
        for (i, neighbours) in found.iter() {
            for nb in neighbours {
                let props = BTreeMap::from([(property.clone(), Value::Float(nb.similarity))]);
                ctx.create_relationship(nodes[i], nodes[nb.index as usize], &rel_type, props)?;
            }
        }
        ctx.check_interrupt()?;
        row.extend([millis(started), Value::Int(found.pairs() as i64)]);
        Ok(vec![row])
    })
    .expect("built-in procedures are valid");
}

/// The neighbours of the nodes of the subgraph `config` chooses, by node index.
fn compute(ctx: &ProcedureContext<'_>, config: &Value) -> Result<(std::sync::Arc<Csr>, Neighbours)> {
    let cfg = AlgoConfig::parse_nodes(
        NAME,
        config,
        &[
            ("nodeProperty", ProcedureType::String, Value::Null),
            ("topK", ProcedureType::Integer, Value::Int(10)),
            ("similarityCutoff", ProcedureType::Float, Value::Float(0.0)),
            ("similarity", ProcedureType::String, Value::String("COSINE".into())),
        ],
    )?;
    let Some(key) = cfg.get("nodeProperty").as_str() else { return bad("`nodeProperty` is required".into()) };
    let (k, cutoff) = (cfg.int("topK"), cfg.float("similarityCutoff"));
    if k < 1 {
        return bad(format!("`topK` must be at least 1, not {k}"));
    }
    if !(0.0..=1.0).contains(&cutoff) {
        return bad(format!("`similarityCutoff` must be from 0 to 1, not {cutoff}"));
    }
    let similarity = node_vectors::similarity(cfg.get("similarity")).or_else(bad)?;
    let csr = ctx.subgraph(&cfg.labels)?;
    ctx.check_interrupt()?;
    let (vectors, d) = node_vectors::read(ctx, NAME, &cfg.labels, key, similarity, &csr)?;
    if d == 0 {
        return Ok((csr, Neighbours::default()));
    }
    let rows = VectorRows::new(d, vectors);
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get());
    let k = usize::try_from(k).unwrap_or(usize::MAX);
    let found = knn::top_k(&*ctx.kernels(), &rows, similarity, k, cutoff, threads, &|| ctx.check_interrupt())?;
    Ok((csr, found))
}

fn stream_rows(csr: &Csr, found: &Neighbours) -> ProcedureRows {
    let nodes = csr.nodes();
    found
        .iter()
        .flat_map(|(i, neighbours)| {
            neighbours.iter().map(move |nb| {
                vec![Value::Node(nodes[i]), Value::Node(nodes[nb.index as usize]), Value::Float(nb.similarity)]
            })
        })
        .collect()
}

/// The stats columns before `computeMillis`.
fn summary(csr: &Csr, found: &Neighbours) -> Vec<Value> {
    let n = csr.node_count() as i64;
    let similarities: Vec<f64> = found.iter().flat_map(|(_, nb)| nb.iter().map(|x| x.similarity)).collect();
    vec![
        Value::Int(n),
        Value::Int(n * (n - 1).max(0)),
        Value::Int(found.pairs() as i64),
        modes::value_distribution(&similarities),
    ]
}

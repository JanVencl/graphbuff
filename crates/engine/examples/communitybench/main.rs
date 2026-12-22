//! Community detection quality: `algo.louvain`, `algo.leiden` and `algo.labelPropagation`,
//! with `algo.wcc` as a baseline, against ground-truth communities.
//!
//! * Graphs: an LFR sweep over `mu` at fixed `n` and seed ([`lfr`]), or a SNAP edge list
//!   and community file given by path ([`snap`]).
//! * Per algorithm: the number of communities, the modularity (`algo.modularity` on the
//!   written ids), the NMI against the ground truth ([`nmi`]) and the time of the
//!   `.write` call (`computeMillis` and the whole call). An `algo.wcc.stats` call first
//!   builds the graph export, so no algorithm's time includes it.
//! * LFR graphs also get a `ground truth` row: the planted communities.
//! * NMI over SNAP graphs uses only the nodes in exactly one ground-truth community.
//! * Output: plain tables, or with `--json` one JSON document.
//!
//! ```text
//! cargo run --release -p graphbuff --example communitybench
//! cargo run --release -p graphbuff --example communitybench -- --n 10000 --mu 0.2,0.4,0.6 --seed 3
//! cargo run --release -p graphbuff --example communitybench -- \
//!     --snap com-dblp.ungraph.txt com-dblp.top5000.cmty.txt --json
//! ```

mod lfr;
mod nmi;
mod snap;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Instant;

use graphbuff::{Database, GraphStore, MemoryGraph, ResultValue, Value};
use serde_json::json;

use lfr::LfrParams;

/// The algorithms compared, and the property each writes.
const ALGORITHMS: [(&str, &str); 4] = [
    ("algo.louvain", "c_louvain"),
    ("algo.leiden", "c_leiden"),
    ("algo.labelPropagation", "c_lpa"),
    ("algo.wcc", "c_wcc"),
];

const GROUND_TRUTH: &str = "ground truth";

struct Config {
    lfr: LfrParams,
    mus: Vec<f64>,
    snap: Option<(PathBuf, PathBuf)>,
    dir: Option<PathBuf>,
    json: bool,
}

/// One algorithm's result on one graph.
#[derive(Clone, Debug)]
struct Row {
    algorithm: String,
    communities: usize,
    modularity: f64,
    nmi: f64,
    compute_ms: Option<f64>,
    total_ms: Option<f64>,
}

/// The results on one graph.
#[derive(Clone, Debug)]
struct Report {
    title: String,
    /// The graph's source and settings, for `--json`.
    source: serde_json::Value,
    nodes: usize,
    edges: u64,
    /// The nodes NMI is computed on.
    evaluated: usize,
    truth_communities: usize,
    mixing: Option<f64>,
    rows: Vec<Row>,
}

type Error = Box<dyn std::error::Error>;

fn main() {
    let cfg = parse_args();
    let reports = match &cfg.snap {
        Some((edges, communities)) => run_snap(&cfg, edges, communities).map(|r| vec![r]),
        None => run_lfr(&cfg),
    };
    let reports = reports.unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1)
    });
    if cfg.json {
        println!("{}", serde_json::to_string_pretty(&to_json(&reports)).expect("JSON values serialize"));
    } else if cfg.snap.is_none() && reports.len() > 1 {
        print_summary(&reports);
    }
}

/// The LFR sweep: one graph per `mu`, in memory.
fn run_lfr(cfg: &Config) -> Result<Vec<Report>, Error> {
    let mut reports = Vec::new();
    for &mu in &cfg.mus {
        let p = LfrParams { mu, ..cfg.lfr.clone() };
        let g = lfr::generate(&p)?;
        let mut store = MemoryGraph::new();
        store.begin()?;
        let ids = (0..g.nodes())
            .map(|v| {
                let props = BTreeMap::from([
                    ("id".to_string(), Value::Int(v as i64)),
                    ("truth".to_string(), Value::Int(i64::from(g.community[v]))),
                ]);
                store.create_node(&["N".into()], props)
            })
            .collect::<graphbuff::Result<Vec<_>>>()?;
        for &(a, b) in &g.edges {
            store.create_relationship(ids[a as usize], ids[b as usize], "E", BTreeMap::new())?;
        }
        store.commit()?;
        let db = Database::with_store(store);
        let truth: BTreeMap<i64, i64> = (0..g.nodes()).map(|v| (v as i64, i64::from(g.community[v]))).collect();
        let report = Report {
            title: format!(
                "LFR n={} k={} maxk={} mu={mu:.2} t1={} t2={} minc={} maxc={} seed={}",
                p.n, p.k, p.maxk, p.t1, p.t2, p.minc, p.maxc, p.seed
            ),
            source: json!({
                "kind": "lfr", "n": p.n, "k": p.k, "maxk": p.maxk, "mu": mu, "t1": p.t1, "t2": p.t2,
                "minc": p.minc, "maxc": p.maxc, "seed": p.seed, "meanDegree": g.mean_degree(),
            }),
            nodes: g.nodes(),
            edges: g.edges.len() as u64,
            evaluated: truth.len(),
            truth_communities: g.community_sizes().len(),
            mixing: Some(g.mixing()),
            rows: evaluate(&db, &truth, true)?,
        };
        if !cfg.json {
            print_report(&report);
        }
        reports.push(report);
    }
    Ok(reports)
}

/// A SNAP network, loaded through the bulk import into a persistent store in a scratch
/// directory that is removed afterwards.
fn run_snap(cfg: &Config, edges: &std::path::Path, communities: &std::path::Path) -> Result<Report, Error> {
    let dir = cfg
        .dir
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join(format!("graphbuff-communitybench-{}", std::process::id())));
    if dir.exists() {
        return Err(format!("{} exists already; give a new directory with --dir", dir.display()).into());
    }
    let outcome = (|| -> Result<Report, Error> {
        let t = Instant::now();
        let loaded = snap::load(edges, &dir)?;
        let (unique, coverage) = snap::unique_membership(&loaded.nodes, &snap::read_communities(communities)?);
        if !cfg.json {
            eprintln!("loaded {} in {:.1?}", edges.display(), t.elapsed());
        }
        let db = Database::with_store(loaded.store);
        let truth: BTreeMap<i64, i64> = unique.iter().map(|(&v, &c)| (v as i64, c as i64)).collect();
        let name = |p: &std::path::Path| {
            p.file_name().map_or_else(|| p.display().to_string(), |f| f.to_string_lossy().into_owned())
        };
        let report = Report {
            title: format!("SNAP {} / {}", name(edges), name(communities)),
            source: json!({
                "kind": "snap", "edges": name(edges), "communities": name(communities),
                "communitiesInFile": coverage.communities, "coveredNodes": coverage.covered,
            }),
            nodes: loaded.nodes.len(),
            edges: loaded.edges,
            evaluated: coverage.unique,
            truth_communities: truth.values().collect::<BTreeSet<_>>().len(),
            mixing: None,
            rows: evaluate(&db, &truth, false)?,
        };
        if !cfg.json {
            print_report(&report);
        }
        Ok(report)
    })();
    let _ = std::fs::remove_dir_all(&dir);
    outcome
}

/// Runs every algorithm's `.write` form on `db`, whose nodes are `(:N {id})` (and `truth`
/// with `planted`), and compares the written ids with `truth`: node id → community.
fn evaluate<S: GraphStore>(db: &Database<S>, truth: &BTreeMap<i64, i64>, planted: bool) -> Result<Vec<Row>, Error> {
    let mut rows = Vec::new();
    let mut score = |algorithm: &str, prop: &str, compute_ms, total_ms| -> Result<(), Error> {
        let partition = partition(db, prop)?;
        let (a, b): (Vec<i64>, Vec<i64>) = truth
            .iter()
            .map(|(id, &t)| Ok((t, *partition.get(id).ok_or_else(|| format!("node {id} has no {prop}"))?)))
            .collect::<Result<Vec<_>, Error>>()?
            .into_iter()
            .unzip();
        let q =
            format!("CALL algo.modularity({{communityProperty: '{prop}'}}) YIELD modularity RETURN sum(modularity)");
        rows.push(Row {
            algorithm: algorithm.to_string(),
            communities: partition.values().collect::<BTreeSet<_>>().len(),
            modularity: number(&db.execute(&q)?.rows[0][0])?,
            nmi: nmi::nmi(&a, &b),
            compute_ms,
            total_ms,
        });
        Ok(())
    };
    if planted {
        score(GROUND_TRUTH, "truth", None, None)?;
    }
    // The first `algo.*` call builds the graph export, which later calls reuse: build it
    // here so that no algorithm's time includes it.
    db.execute("CALL algo.wcc.stats({}) YIELD computeMillis RETURN computeMillis")?;
    for (algorithm, prop) in ALGORITHMS {
        let q = format!("CALL {algorithm}.write({{writeProperty: '{prop}'}}) YIELD computeMillis RETURN computeMillis");
        let t = Instant::now();
        let out = db.execute(&q)?;
        let total = t.elapsed().as_secs_f64() * 1000.0;
        score(algorithm, prop, Some(number(&out.rows[0][0])?), Some(total))?;
    }
    Ok(rows)
}

/// Node id → the integer in property `prop`, over every `:N` node that has it.
fn partition<S: GraphStore>(db: &Database<S>, prop: &str) -> Result<BTreeMap<i64, i64>, Error> {
    let rows = db.execute(&format!("MATCH (n:N) WHERE n.{prop} IS NOT NULL RETURN n.id, n.{prop}"))?.rows;
    rows.iter()
        .map(|r| match (&r[0], &r[1]) {
            (ResultValue::Int(id), ResultValue::Int(c)) => Ok((*id, *c)),
            other => Err(format!("unexpected id and {prop}: {other:?}").into()),
        })
        .collect()
}

fn number(v: &ResultValue) -> Result<f64, Error> {
    match v {
        ResultValue::Int(i) => Ok(*i as f64),
        ResultValue::Float(f) => Ok(*f),
        other => Err(format!("expected a number, not {other:?}").into()),
    }
}

fn print_report(r: &Report) {
    println!("== {}", r.title);
    let mixing = r.mixing.map(|m| format!(", mixing {m:.3}")).unwrap_or_default();
    println!("  {} nodes, {} edges{mixing}", r.nodes, r.edges);
    match (r.source["communitiesInFile"].as_u64(), r.source["coveredNodes"].as_u64()) {
        (Some(all), Some(covered)) => println!(
            "  {all} ground-truth communities with {covered} of the nodes; NMI over the {} in exactly one \
             (in {} communities)",
            r.evaluated, r.truth_communities
        ),
        _ => println!("  {} planted communities; NMI over all {} nodes", r.truth_communities, r.evaluated),
    }
    println!(
        "  {:<24} {:>11} {:>10} {:>8} {:>11} {:>10}",
        "algorithm", "communities", "modularity", "NMI", "compute ms", "total ms"
    );
    let ms = |t: Option<f64>| t.map(|t| format!("{t:.1}")).unwrap_or_default();
    for row in &r.rows {
        println!(
            "  {:<24} {:>11} {:>10.4} {:>8.4} {:>11} {:>10}",
            row.algorithm,
            row.communities,
            row.modularity,
            row.nmi,
            ms(row.compute_ms),
            ms(row.total_ms)
        );
    }
    println!();
}

/// NMI and modularity of every algorithm at each `mu` of the sweep.
fn print_summary(reports: &[Report]) {
    let names: Vec<&str> = reports[0].rows.iter().map(|r| r.algorithm.as_str()).collect();
    for (what, pick) in [("NMI", (|r: &Row| r.nmi) as fn(&Row) -> f64), ("modularity", |r: &Row| r.modularity)] {
        println!("== {what} by mu");
        print!("  {:<6}", "mu");
        names.iter().for_each(|n| print!(" {n:>22}"));
        println!();
        for r in reports {
            print!("  {:<6.2}", r.source["mu"].as_f64().unwrap_or(f64::NAN));
            r.rows.iter().for_each(|row| print!(" {:>22.4}", pick(row)));
            println!();
        }
        println!();
    }
}

fn to_json(reports: &[Report]) -> serde_json::Value {
    let graphs: Vec<serde_json::Value> = reports
        .iter()
        .map(|r| {
            let rows: Vec<serde_json::Value> = r
                .rows
                .iter()
                .map(|row| {
                    json!({
                        "algorithm": row.algorithm, "communities": row.communities, "modularity": row.modularity,
                        "nmi": row.nmi, "computeMillis": row.compute_ms, "totalMillis": row.total_ms,
                    })
                })
                .collect();
            json!({
                "title": r.title, "source": r.source, "nodes": r.nodes, "edges": r.edges,
                "evaluatedNodes": r.evaluated, "groundTruthCommunities": r.truth_communities,
                "mixing": r.mixing, "results": rows,
            })
        })
        .collect();
    json!({ "graphs": graphs })
}

const USAGE: &str = "\
usage: communitybench [--quick] [--json] [--n N] [--k K] [--maxk N] [--mu M,M,…] [--t1 X] [--t2 X]
                      [--minc N] [--maxc N] [--seed N]
       communitybench --snap EDGES COMMUNITIES [--dir DIR] [--json]";

fn parse_args() -> Config {
    parse(std::env::args().skip(1)).unwrap_or_else(|err| {
        if !err.is_empty() {
            eprintln!("error: {err}");
        }
        eprintln!("{USAGE}");
        std::process::exit(if err.is_empty() { 0 } else { 2 })
    })
}

/// The configuration from the arguments; `Err("")` for `--help`.
fn parse(args: impl IntoIterator<Item = String>) -> Result<Config, String> {
    let mut cfg = Config {
        lfr: LfrParams::standard(0.0, 1),
        mus: (1..=8).map(|i| f64::from(i) / 10.0).collect(),
        snap: None,
        dir: None,
        json: false,
    };
    let mut args = args.into_iter();
    let mut mus_given = false;
    let mut quick = false;
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{a} needs a value"));
        fn num<T: std::str::FromStr>(a: &str, v: String) -> Result<T, String> {
            v.replace('_', "").parse().map_err(|_| format!("{a}: `{v}` is not a number"))
        }
        let p = &mut cfg.lfr;
        match a.as_str() {
            "--n" => p.n = num(&a, value()?)?,
            "--k" => p.k = num(&a, value()?)?,
            "--maxk" => p.maxk = num(&a, value()?)?,
            "--t1" => p.t1 = num(&a, value()?)?,
            "--t2" => p.t2 = num(&a, value()?)?,
            "--minc" => p.minc = num(&a, value()?)?,
            "--maxc" => p.maxc = num(&a, value()?)?,
            "--seed" => p.seed = num(&a, value()?)?,
            "--mu" => {
                cfg.mus = value()?.split(',').map(|m| num(&a, m.trim().to_string())).collect::<Result<_, _>>()?;
                mus_given = true;
            }
            "--snap" => cfg.snap = Some((value()?.into(), value()?.into())),
            "--dir" => cfg.dir = Some(value()?.into()),
            "--quick" => quick = true,
            "--json" => cfg.json = true,
            "-h" | "--help" => return Err(String::new()),
            other => return Err(format!("unknown argument {other}")),
        }
    }
    if quick && !mus_given {
        cfg.mus = vec![0.1, 0.4, 0.7];
    }
    if cfg.mus.is_empty() {
        return Err("--mu needs at least one value".into());
    }
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small(mus: &str) -> Config {
        let args = ["--n", "300", "--k", "10", "--maxk", "25", "--minc", "10", "--maxc", "50", "--mu", mus, "--json"];
        parse(args.iter().map(|s| s.to_string())).unwrap()
    }

    #[test]
    fn a_small_sweep() {
        let reports = run_lfr(&small("0.1,0.6")).unwrap();
        assert_eq!(reports.len(), 2);
        for r in &reports {
            assert_eq!(r.nodes, 300);
            assert_eq!(r.evaluated, 300);
            let names: Vec<&str> = r.rows.iter().map(|row| row.algorithm.as_str()).collect();
            assert_eq!(names, [GROUND_TRUTH, "algo.louvain", "algo.leiden", "algo.labelPropagation", "algo.wcc"]);
            assert_eq!(r.rows[0].nmi, 1.0);
            assert_eq!(r.rows[0].communities, r.truth_communities);
            for row in &r.rows {
                assert!((0.0..=1.0 + 1e-9).contains(&row.nmi), "{row:?}");
                assert!(row.modularity > -0.5 && row.modularity < 1.0, "{row:?}");
            }
        }
        // Well-separated communities are found; WCC finds one component.
        let louvain = &reports[0].rows[1];
        assert!(louvain.nmi > 0.8, "{louvain:?}");
        assert_eq!(reports[0].rows[4].communities, 1);
        let json = to_json(&reports);
        assert_eq!(json["graphs"][1]["source"]["mu"], 0.6);
        assert_eq!(json["graphs"][0]["results"].as_array().unwrap().len(), 5);
    }

    #[test]
    fn a_snap_pair_through_the_bulk_import() {
        let dir = std::env::temp_dir().join(format!("graphbuff-communitybench-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Two triangles joined by one edge; node 3 is in both communities, 7 in none.
        let edges = dir.join("g.ungraph.txt");
        std::fs::write(
            &edges,
            "# Undirected graph\n# FromNodeId\tToNodeId\n1\t2\n1\t3\n2\t3\n3\t4\n4\t5\n4\t6\n5\t6\n6\t7\n",
        )
        .unwrap();
        let communities = dir.join("g.cmty.txt");
        std::fs::write(&communities, "1\t2\t3\n3\t4\t5\t6\n").unwrap();
        let mut cfg = small("0.1");
        cfg.dir = Some(dir.join("work"));
        let r = run_snap(&cfg, &edges, &communities).unwrap();
        assert!(!dir.join("work").exists());
        assert_eq!((r.nodes, r.edges, r.evaluated, r.truth_communities), (7, 8, 5, 2));
        assert_eq!((r.source["communitiesInFile"].as_u64(), r.source["coveredNodes"].as_u64()), (Some(2), Some(6)));
        assert_eq!(r.rows.len(), 4);
        let wcc = &r.rows[3];
        assert_eq!((wcc.communities, wcc.nmi), (1, 0.0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn arguments() {
        let cfg = parse(["--quick".to_string()]).unwrap();
        assert_eq!(cfg.mus, [0.1, 0.4, 0.7]);
        assert_eq!(cfg.lfr, LfrParams::standard(0.0, 1));
        assert!(parse(["--mu".to_string()]).is_err());
        assert!(parse(["--bogus".to_string()]).is_err());
    }
}

//! SNAP networks with ground-truth communities, such as `com-dblp.ungraph.txt` and
//! `com-dblp.top5000.cmty.txt` (<https://snap.stanford.edu/data/com-DBLP.html>).
//!
//! * Edge list: one `a b` pair of integer node ids per line, separated by whitespace;
//!   empty lines and lines starting with `#` are skipped.
//! * [`load`] writes it out as `neo4j-admin` CSV files and loads those with the engine's
//!   bulk import ([`import_csv`]) into a new persistent store: `(:N {id})` nodes and `:E`
//!   relationships, one per line.
//! * Community file: one community per line, its node ids separated by whitespace.
//! * SNAP's communities overlap. [`unique_membership`] keeps the nodes of the graph that
//!   are in exactly one community: the nodes that NMI is computed on.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use graphbuff::{IdType, ImportFiles, ImportOptions, PersistentGraph, PersistentOptions, import_csv};

/// What [`load`] read.
pub struct Loaded {
    pub store: PersistentGraph,
    /// The node ids, ascending.
    pub nodes: Vec<u64>,
    pub edges: u64,
}

/// Loads the edge list at `edges` into a new store in `dir`, which must not exist or be
/// empty. The CSV files go to `dir/csv`, the store to `dir/store`.
pub fn load(edges: &Path, dir: &Path) -> Result<Loaded, String> {
    let csv = dir.join("csv");
    std::fs::create_dir_all(&csv).map_err(|e| format!("{}: {e}", csv.display()))?;
    let (nodes_csv, rels_csv) = (csv.join("nodes.csv"), csv.join("relationships.csv"));

    let input = BufReader::new(File::open(edges).map_err(io(edges))?);
    let mut rels = BufWriter::new(File::create(&rels_csv).map_err(io(&rels_csv))?);
    writeln!(rels, ":START_ID,:END_ID").map_err(io(&rels_csv))?;
    let mut nodes = Vec::new();
    let mut count = 0u64;
    for (i, line) in input.lines().enumerate() {
        let line = line.map_err(io(edges))?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let ids: Vec<u64> =
            line.split_whitespace().map(str::parse).collect::<Result<_, _>>().map_err(|_| bad(edges, i))?;
        let [a, b] = ids[..] else { return Err(bad(edges, i)) };
        writeln!(rels, "{a},{b}").map_err(io(&rels_csv))?;
        nodes.extend([a, b]);
        count += 1;
    }
    rels.flush().map_err(io(&rels_csv))?;
    nodes.sort_unstable();
    nodes.dedup();
    let mut out = BufWriter::new(File::create(&nodes_csv).map_err(io(&nodes_csv))?);
    writeln!(out, "id:ID").map_err(io(&nodes_csv))?;
    for id in &nodes {
        writeln!(out, "{id}").map_err(io(&nodes_csv))?;
    }
    out.flush().map_err(io(&nodes_csv))?;

    let opts = ImportOptions {
        nodes: vec![ImportFiles { labels: vec!["N".into()], files: vec![nodes_csv] }],
        relationships: vec![ImportFiles { labels: vec!["E".into()], files: vec![rels_csv] }],
        id_type: IdType::Integer,
        ..ImportOptions::default()
    };
    let store_dir = dir.join("store");
    let err = |e: graphbuff::Error| format!("import into {}: {e}", store_dir.display());
    let mut loader = PersistentGraph::bulk_loader(PersistentOptions::new(&store_dir)).map_err(err)?;
    import_csv(&mut loader, &opts).map_err(err)?;
    loader.finish().map_err(err)?;
    let store = PersistentGraph::open(PersistentOptions::new(&store_dir)).map_err(err)?;
    Ok(Loaded { store, nodes, edges: count })
}

/// An I/O error, with the path.
fn io(path: &Path) -> impl Fn(std::io::Error) -> String + '_ {
    move |e| format!("{}: {e}", path.display())
}

fn bad(path: &Path, line: usize) -> String {
    format!("{} line {}: expected two integer node ids", path.display(), line + 1)
}

/// The communities in the file at `path`, each a list of node ids, in file order.
pub fn read_communities(path: &Path) -> Result<Vec<Vec<u64>>, String> {
    let input = BufReader::new(File::open(path).map_err(|e| format!("{}: {e}", path.display()))?);
    let mut out = Vec::new();
    for (i, line) in input.lines().enumerate() {
        let line = line.map_err(|e| format!("{}: {e}", path.display()))?;
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let ids = line.split_whitespace().map(str::parse).collect::<Result<Vec<u64>, _>>();
        out.push(ids.map_err(|_| format!("{} line {}: expected integer node ids", path.display(), i + 1))?);
    }
    Ok(out)
}

/// How the ground truth covers the graph.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Coverage {
    /// Communities in the file.
    pub communities: usize,
    /// Nodes of the graph in at least one community.
    pub covered: usize,
    /// Nodes of the graph in exactly one community: the nodes NMI is computed on.
    pub unique: usize,
}

/// Per node of `nodes` (ascending) that is in exactly one of `communities`, that
/// community's index. A node listed twice in one community counts once there; ids not in
/// `nodes` are ignored.
pub fn unique_membership(nodes: &[u64], communities: &[Vec<u64>]) -> (BTreeMap<u64, usize>, Coverage) {
    // Per node: (communities it is in, the last one).
    let mut seen: BTreeMap<u64, (usize, usize)> = BTreeMap::new();
    for (c, members) in communities.iter().enumerate() {
        for &v in members {
            if nodes.binary_search(&v).is_err() {
                continue;
            }
            let e = seen.entry(v).or_insert((0, usize::MAX));
            if e.1 != c {
                *e = (e.0 + 1, c);
            }
        }
    }
    let unique: BTreeMap<u64, usize> = seen.iter().filter(|(_, (k, _))| *k == 1).map(|(&v, &(_, c))| (v, c)).collect();
    let coverage = Coverage { communities: communities.len(), covered: seen.len(), unique: unique.len() };
    (unique, coverage)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nodes_in_two_communities_are_left_out() {
        let nodes = [1, 2, 3, 4, 5, 6];
        // 3 is in two communities; 9 is not in the graph; 6 in none; 2 twice in one.
        let communities = vec![vec![1, 2, 2, 3], vec![3, 4, 9], vec![5]];
        let (unique, cov) = unique_membership(&nodes, &communities);
        assert_eq!(unique, BTreeMap::from([(1, 0), (2, 0), (4, 1), (5, 2)]));
        assert_eq!(cov, Coverage { communities: 3, covered: 5, unique: 4 });
    }
}

//! Value-heavy query benchmark: queries that move strings, lists and maps through
//! operators (projection, `collect`, `UNWIND`, map literals, sorting on strings).
//!
//! ```text
//! cargo run --release -p graphbuff --example valuebench [-- --people N --reps N]
//!     [--store memory|persistent] [--query TEXT]
//! ```
//!
//! `--store` runs one store only; `--query` runs only the queries whose label contains TEXT.

use std::time::Instant;

use graphbuff::{BoxedStore, Database, PersistentOptions, StorageMode};

fn text_arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn arg(name: &str, default: usize) -> usize {
    text_arg(name).and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Median wall time of `reps` runs of `q`, in milliseconds.
fn time(db: &Database<BoxedStore>, q: &str, reps: usize) -> f64 {
    db.execute(q).unwrap_or_else(|e| panic!("{q}: {e}")); // warm up
    let mut runs: Vec<f64> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            db.execute(q).unwrap();
            t.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    runs.sort_by(f64::total_cmp);
    runs[runs.len() / 2]
}

fn bench(name: &str, db: Database<BoxedStore>, people: usize, reps: usize) {
    println!("## {name}, {people} people, median of {reps}");
    db.execute(&format!(
        "UNWIND range(1, {people}) AS i
         CREATE (:P {{name: 'person-number-' + toString(i) + '-with-a-longer-name',
                     city: 'city-' + toString(i % 100),
                     tags: ['tag-a-' + toString(i % 7), 'tag-b-' + toString(i % 11), 'tag-c-' + toString(i % 13),
                            'tag-d-' + toString(i % 17), 'tag-e-' + toString(i % 19)]}})"
    ))
    .unwrap();
    let queries = [
        ("property projection", "MATCH (p:P) RETURN p.name, p.city, p.tags".to_string()),
        ("projection through WITH", "MATCH (p:P) WITH p.name AS n, p.tags AS t WITH n, t, n AS n2, t AS t2 WITH n, t, n2, t2 RETURN n, t, n2, t2".to_string()),
        ("collect per group", "MATCH (p:P) RETURN p.city, collect(p.name) AS names, collect(p.tags) AS tags".to_string()),
        ("UNWIND carrying a list", "MATCH (p:P) WHERE p.city = 'city-1' WITH collect(p.name) AS names UNWIND names AS n RETURN n, names".to_string()),
        ("UNWIND tags", "MATCH (p:P) UNWIND p.tags AS t RETURN t, count(*)".to_string()),
        ("map literals", "MATCH (p:P) WITH {name: p.name, city: p.city, tags: p.tags} AS m WITH m, m AS m2 RETURN m, m2.name".to_string()),
        ("ORDER BY string", "MATCH (p:P) RETURN p.name, p.tags ORDER BY p.name DESC".to_string()),
        ("DISTINCT lists", "MATCH (p:P) RETURN DISTINCT p.tags".to_string()),
    ];
    let only = text_arg("--query");
    for (label, q) in queries.iter().filter(|(label, _)| only.as_deref().is_none_or(|o| label.contains(o))) {
        println!("{label:<26} {:9.1} ms", time(&db, q, reps));
    }
    println!();
}

fn main() {
    let people = arg("--people", 50_000);
    let reps = arg("--reps", 5);
    let store = text_arg("--store");
    let run = |name: &str| store.as_deref().is_none_or(|s| s == name);
    if run("memory") {
        bench("memory", Database::open(StorageMode::InMemory).unwrap(), people, reps);
    }
    if !run("persistent") {
        return;
    }
    let dir = std::env::temp_dir().join(format!("graphbuff-valuebench-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let db = Database::open(StorageMode::Persistent(PersistentOptions::new(&dir))).unwrap();
    bench("persistent", db, people, reps);
    let _ = std::fs::remove_dir_all(&dir);
}

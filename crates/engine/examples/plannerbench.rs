//! Planner rewrite benchmark: degree lookups, stored counts, index-ordered `ORDER BY …
//! LIMIT` and pruning variable-length expansion, on a synthetic link graph.
//!
//! ```text
//! cargo run --release -p graphbuff --example plannerbench [nodes] [links per node]
//! ```
//!
//! Each query runs as written (rewritten by the planner) and in an equivalent form the
//! planner does not rewrite (a `WHERE true` in a subquery, a named relationship, a sort
//! key that is not a plain property), and both must return the same rows.

use std::time::{Duration, Instant};

use graphbuff::{Database, ResultValue};

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn run(db: &Database, q: &str) -> (f64, Vec<Vec<ResultValue>>) {
    let t = Instant::now();
    let r = db.execute(q).unwrap_or_else(|e| panic!("{q}: {e}"));
    (ms(t.elapsed()), r.rows)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let nodes: i64 = args.next().and_then(|a| a.parse().ok()).unwrap_or(200_000);
    let links: i64 = args.next().and_then(|a| a.parse().ok()).unwrap_or(7);
    let db = Database::in_memory();
    let t = Instant::now();
    db.execute("CREATE INDEX article_title FOR (a:Article) ON (a.title)").unwrap();
    db.execute(&format!("UNWIND range(0, {nodes} - 1) AS i CREATE (:Article {{id: i, title: 'T' + toString(i * 7919 % {nodes})}})"))
        .unwrap();
    db.execute("CREATE INDEX article_id FOR (a:Article) ON (a.id)").unwrap();
    // Skewed targets: a few hubs get many links, many articles get none.
    db.execute(&format!(
        "UNWIND range(0, {nodes} * {links} - 1) AS k
         WITH k % {nodes} AS x, toInteger({nodes} * ((k * 104729 % 10007) / 10007.0) ^ 3) AS y
         MATCH (a:Article {{id: x}}), (b:Article {{id: y}})
         CREATE (a)-[:LINKS_TO]->(b)"
    ))
    .unwrap();
    println!("## {nodes} articles, {} links, built in {:.0} ms", db.relationship_count(), ms(t.elapsed()));
    println!("{:<44} {:>12} {:>12} {:>8}", "query", "rewritten", "as before", "speedup");
    let cases = [
        (
            "no outgoing links (NOT pattern)",
            "MATCH (m:Article) WHERE NOT (m)-[:LINKS_TO]->() RETURN count(*)",
            "MATCH (m:Article) WHERE NOT EXISTS { MATCH (m)-[:LINKS_TO]->() WHERE true } RETURN count(*)",
        ),
        (
            "in-degree distribution (size(pattern))",
            "MATCH (m:Article) WITH size([(m)<-[:LINKS_TO]-() | 1]) AS d RETURN d, count(*) ORDER BY d DESC LIMIT 5",
            "MATCH (m:Article) WITH size([(m)<-[:LINKS_TO]-() WHERE true | 1]) AS d RETURN d, count(*) ORDER BY d DESC LIMIT 5",
        ),
        (
            "top in-degree (grouped count)",
            "MATCH (m:Article)<-[:LINKS_TO]-() RETURN m.title, count(*) AS c ORDER BY c DESC, m.title LIMIT 5",
            "MATCH (m:Article)<-[r:LINKS_TO]-() RETURN m.title, count(r) AS c ORDER BY c DESC, m.title LIMIT 5",
        ),
        (
            "all nodes count",
            "MATCH (n) RETURN count(n)",
            "MATCH (n) WHERE true RETURN count(n)",
        ),
        (
            "unlabeled relationship count",
            "MATCH ()-[r]->() RETURN count(r)",
            "MATCH ()-[r]->() WHERE true RETURN count(r)",
        ),
        (
            "ORDER BY title LIMIT 20",
            "MATCH (n:Article) RETURN n.title ORDER BY n.title LIMIT 20",
            "MATCH (n:Article) RETURN n.title ORDER BY n.title + '' LIMIT 20",
        ),
        (
            "ORDER BY title DESC SKIP 10 LIMIT 20",
            "MATCH (n:Article) RETURN n.title ORDER BY n.title DESC SKIP 10 LIMIT 20",
            "MATCH (n:Article) RETURN n.title ORDER BY n.title + '' DESC SKIP 10 LIMIT 20",
        ),
        (
            "*1..3 distinct ends from one node",
            "MATCH (a:Article {id: 1})-[:LINKS_TO*1..3]->(c) RETURN count(DISTINCT c)",
            "MATCH (a:Article {id: 1})-[rs:LINKS_TO*1..3]->(c) RETURN count(DISTINCT c)",
        ),
    ];
    for (name, fast, slow) in cases {
        // Warm up both (plans of subqueries, caches), then time one run each.
        run(&db, fast);
        let (t_fast, a) = run(&db, fast);
        let (t_slow, b) = run(&db, slow);
        assert_eq!(a, b, "{name}: the rewritten query returned other rows");
        println!("{name:<44} {t_fast:>9.1} ms {t_slow:>9.1} ms {:>7.0}x", t_slow / t_fast.max(0.001));
    }
}

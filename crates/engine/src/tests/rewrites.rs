//! The planner's rewrites ([`crate::plan`]'s `rewrite` module) give the same results as
//! the plans without them, and show in `EXPLAIN`.

use std::collections::BTreeMap;

use crate::context::{Executor, StoreRef};
use crate::plan::REWRITES_DISABLED;
use crate::exec::RawResult as QueryResult;
use crate::result::ResultValue;
use crate::{Database, GraphStore};
use graphbuff_core::Value;

/// Self-loops (`a`, `g`), parallel relationships (`a`→`b`), several types, a node with no
/// relationships (`z`), nodes without `n` or `name`, ties of an integer and a float (1 and
/// 1.0) and integers above 2^53 that approximate alike.
const GRAPH: &str = "
    CREATE (a:P {name: 'a', n: 3}), (b:P {name: 'b', n: 1}), (c:P {name: 'c'}),
           (d:P {name: 'd', n: 1}), (e:Q {name: 'e', n: 2}), (f:P {n: 5}),
           (g:P:Q {name: 'g', n: 1.0}), (h:P {name: 'h', n: 9007199254740993}),
           (i:P {name: 'i', n: 9007199254740992}), (z:P {name: 'z', n: -4}),
           (a)-[:T]->(b), (a)-[:T]->(b), (b)-[:T]->(c), (c)-[:T]->(a), (a)-[:T]->(a),
           (a)-[:U]->(c), (b)-[:U]->(b), (d)-[:T]->(e), (e)-[:T]->(d), (e)-[:U]->(g),
           (g)-[:T]->(g), (h)-[:T]->(i), (i)-[:U]->(h), (f)-[:T]->(c);
    CREATE INDEX p_n FOR (p:P) ON (p.n);
    CREATE INDEX p_name FOR (p:P) ON (p.name)";

fn db(graph: &str) -> Database {
    let db = Database::in_memory();
    for stmt in graphbuff_cypher::split_statements(graph).unwrap() {
        db.execute(stmt).unwrap();
    }
    db
}

/// Runs `q` with the rewrites on and off (and through the clause-by-clause executor).
fn both(db: &Database, q: &str) -> (QueryResult, QueryResult, QueryResult) {
    let ast = graphbuff_cypher::parse(q).unwrap_or_else(|e| panic!("`{q}`: {e}"));
    let params = BTreeMap::new();
    db.read(|s| {
        let run = |off: bool| {
            REWRITES_DISABLED.with(|d| d.set(off));
            let r = Executor::new(StoreRef::Read(s), &params).run(&ast);
            REWRITES_DISABLED.with(|d| d.set(false));
            r.unwrap_or_else(|e| panic!("`{q}` (rewrites {}): {e}", if off { "off" } else { "on" }))
        };
        let legacy = Executor::new(StoreRef::Read(s), &params).run_legacy(&ast).unwrap_or_else(|e| panic!("`{q}` legacy: {e}"));
        (run(false), run(true), legacy)
    })
}

/// A value with list order made irrelevant (for `collect` without `ORDER BY`).
fn canonical(v: &Value) -> String {
    match v {
        Value::List(items) => {
            let mut parts: Vec<String> = items.iter().map(canonical).collect();
            parts.sort();
            format!("[{}]", parts.join(", "))
        }
        other => format!("{other:?}"),
    }
}

fn sorted(rows: &[Vec<Value>]) -> Vec<String> {
    let mut out: Vec<String> = rows.iter().map(|r| r.iter().map(canonical).collect::<Vec<_>>().join(" | ")).collect();
    out.sort();
    out
}

/// The same rows: in the same order if `ordered`, else as multisets.
fn check(db: &Database, q: &str, ordered: bool) {
    let (on, off, legacy) = both(db, q);
    assert_eq!(on.columns, off.columns, "`{q}`");
    if ordered {
        assert_eq!(on.rows, off.rows, "`{q}`");
    } else {
        assert_eq!(sorted(&on.rows), sorted(&off.rows), "`{q}`");
    }
    if !q.contains("LIMIT") {
        assert_eq!(sorted(&on.rows), sorted(&legacy.rows), "`{q}` against the legacy executor");
    }
}

fn explain(db: &Database, q: &str) -> String {
    db.explain(q).unwrap_or_else(|e| panic!("EXPLAIN `{q}`: {e}")).to_string()
}

fn assert_plan(db: &Database, q: &str, has: &str) {
    let plan = explain(db, q);
    assert!(plan.contains(has), "`{q}` should plan `{has}`:\n{plan}");
}

fn assert_no_plan(db: &Database, q: &str, lacks: &str) {
    let plan = explain(db, q);
    assert!(!plan.contains(lacks), "`{q}` should not plan `{lacks}`:\n{plan}");
}

#[test]
fn degree_lookups_match_pattern_evaluation() {
    let db = db(GRAPH);
    let queries = [
        "MATCH (m) WHERE NOT (m)-[:T]->() RETURN m.name",
        "MATCH (m) WHERE (m)-[:T]->() RETURN m.name",
        "MATCH (m) WHERE (m)<-[:T]-() AND NOT (m)-[:U]->() RETURN m.name",
        "MATCH (m) WHERE (m)--() RETURN count(*)",
        "MATCH (m) WHERE NOT (m)--() RETURN m.name",
        "MATCH (m) WHERE (m)-[:T|U]-() RETURN m.name",
        "MATCH (m) WHERE (m)-[:NOPE]->() RETURN m.name",
        "MATCH (m) WHERE ()-[:T]->(m) RETURN m.name",
        "MATCH (m) WHERE exists((m)-[:U]->()) RETURN m.name",
        "MATCH (m) WHERE EXISTS { (m)-[:T]->() } RETURN m.name",
        "MATCH (m) WHERE EXISTS { MATCH (m)<-[r:T]-(x) } RETURN m.name",
        "MATCH (m) RETURN m.name, COUNT { (m)-[:T]->() } AS out, COUNT { (m)-[:T]-() } AS both",
        "MATCH (m) RETURN m.name, size([(m)-[:T]->() | 1]) AS a, size([(m)<-[r]-(x) | x.name]) AS b",
        "MATCH (m) RETURN size([(m)-[:T]-() | m.name]) AS d, count(*) ORDER BY d",
        "MATCH (m) WITH m, size([(m)-->() | 1]) AS d WHERE d > 1 RETURN m.name, d",
        "MATCH (m) WITH m WHERE NOT (m)-[:U]->() RETURN m.name",
        "OPTIONAL MATCH (m:Nope) RETURN exists((m)-->()) AS p, COUNT { (m)-->() } AS c",
        "MATCH (m) OPTIONAL MATCH (m)-[:U]->(x) RETURN m.name, exists((x)-[:T]->()) AS e",
        // Not rewritten (constrained far node, self-loop, variable length, labels on m),
        // compared all the same.
        "MATCH (m) WHERE (m)-[:T]->(:Q) RETURN m.name",
        "MATCH (m) WHERE (m)-[:T]->(m) RETURN m.name",
        "MATCH (m) WHERE (m)-[:T*2]->() RETURN m.name",
        "MATCH (m) WHERE (m:P)-[:T]->() RETURN m.name",
        "MATCH (m), (x:Q) WHERE (m)-[:U]->(x) RETURN m.name, x.name",
    ];
    for q in queries {
        check(&db, q, false);
    }
    assert_plan(&db, "MATCH (m) WHERE NOT (m)-[:T]->() RETURN m", "Filter with GetDegree (m)-[:T]->()");
    assert_plan(&db, "MATCH (m) WHERE EXISTS { ()-[:T|U]->(m) } RETURN m", "GetDegree (m)<-[:T|U]-()");
    assert_plan(&db, "MATCH (m) RETURN size([(m)--() | 1]) AS d", "Project d with GetDegree (m)--()");
    assert_plan(&db, "MATCH (m) RETURN COUNT { (m)-->() } AS d", "GetDegree (m)-->()");
    assert_no_plan(&db, "MATCH (m) WHERE (m)-[:T]->(:Q) RETURN m", "GetDegree");
    assert_no_plan(&db, "MATCH (m) WHERE (m)-[:T]->(m) RETURN m", "GetDegree");
    assert_no_plan(&db, "MATCH (m) RETURN size([(m)-->() | 1 / 0]) AS d", "GetDegree");
}

#[test]
fn grouped_counts_use_degrees() {
    let db = db(GRAPH);
    let queries = [
        "MATCH (m:P)<-[:T]-() RETURN m.name, count(*)",
        "MATCH (m:P)-[:T]->() RETURN m.name AS name, count(*) AS c ORDER BY c DESC, name",
        "MATCH (m)-[:T|U]-() RETURN m.name, count(m), count(DISTINCT m), min(m.n)",
        "MATCH (m)-->() RETURN count(*)",
        "MATCH (m:P)-[:T]->() WHERE m.n > 1 RETURN m.n, count(*)",
        "MATCH (m)<-[:T]-() WITH m, count(*) AS c ORDER BY c DESC LIMIT 3 RETURN m.name, c",
        "MATCH (q:Q) MATCH (m)-[:T]->() WHERE m.n >= q.n RETURN q.name, count(*)",
        // Not rewritten: the far node or relationship is used.
        "MATCH (m)-[r:T]->() RETURN m.name, count(r)",
        "MATCH (m)-[:T]->(x) RETURN m.name, count(x)",
        "MATCH (m)-[:T]->() RETURN m.name, collect(m.n)",
    ];
    for q in queries {
        check(&db, q, q.contains("ORDER BY"));
    }
    assert_plan(&db, "MATCH (m:P)<-[:T]-() RETURN m.name, count(*)", "Filter with GetDegree (m)<-[:T]-()");
    assert_no_plan(&db, "MATCH (m:P)<-[:T]-() RETURN m.name, count(*)", "Expand");
    assert_no_plan(&db, "MATCH (m)-[:T]->() RETURN m.name, collect(m.n)", "GetDegree");
}

#[test]
fn counts_come_from_the_count_store() {
    let db = db(GRAPH);
    let queries = [
        "MATCH (n) RETURN count(n)",
        "MATCH (n) RETURN count(*) AS c, count(DISTINCT n) AS d",
        "MATCH (n:P) RETURN count(n)",
        "MATCH (n:Nope) RETURN count(n)",
        "MATCH ()-[r]->() RETURN count(r)",
        "MATCH ()-[r:T]->() RETURN count(r)",
        "MATCH ()-[r:T|U|T]->() RETURN count(r), count(DISTINCT r)",
        "MATCH (a)<-[r:U]-(b) RETURN count(*), count(a)",
        "MATCH ()-[r:NOPE]->() RETURN count(r)",
        // Not rewritten: undirected (rows per direction), labels at an end.
        "MATCH ()-[r]-() RETURN count(r)",
        "MATCH (:P)-[r]->() RETURN count(r)",
        "MATCH (n:P:Q) RETURN count(n)",
    ];
    for q in queries {
        check(&db, q, false);
    }
    assert_plan(&db, "MATCH (n) RETURN count(n)", "NodeCountFromCountStore () AS count(n)");
    assert_plan(&db, "MATCH (n:P) RETURN count(n) AS c", "NodeCountFromCountStore (:P) AS c");
    assert_plan(&db, "MATCH ()-[r]->() RETURN count(r)", "RelationshipCountFromCountStore ()-->()");
    assert_plan(&db, "MATCH ()-[r:U|T]->() RETURN count(r)", "RelationshipCountFromCountStore ()-[:T|U]->()");
    assert_no_plan(&db, "MATCH ()-[r]-() RETURN count(r)", "CountStore");
    // Inside a transaction, the counts include its changes.
    let mut tx = db.begin().unwrap();
    tx.execute("CREATE (:P)-[:T]->(:Q)").unwrap();
    for (q, want) in [("MATCH (n) RETURN count(n)", 12), ("MATCH ()-[r:T]->() RETURN count(r)", 11)] {
        assert_eq!(tx.execute(q).unwrap().rows[0][0], ResultValue::Int(want), "{q}");
    }
    tx.rollback();
}

#[test]
fn order_by_reads_the_index_in_order() {
    let db = db(GRAPH);
    let mut queries: Vec<String> = Vec::new();
    for key in ["n.n", "n.name"] {
        for dir in ["", " DESC"] {
            for (skip, limit) in [("", 1), ("", 3), (" SKIP 2", 4), ("", 20), (" SKIP 8", 3)] {
                queries.push(format!("MATCH (n:P) RETURN n.name, n.n ORDER BY {key}{dir}{skip} LIMIT {limit}"));
            }
        }
    }
    queries.extend(
        [
            "MATCH (n:P) RETURN n.n AS v ORDER BY v LIMIT 5",
            "MATCH (n:P) RETURN n ORDER BY n.n DESC LIMIT 5",
            "MATCH (n:P) WHERE n.name <> 'b' RETURN n.name ORDER BY n.n LIMIT 6",
            "MATCH (n:P:Q) RETURN n.name ORDER BY n.n LIMIT 2",
            "MATCH (n:P {name: 'a'}) RETURN n.name ORDER BY n.n LIMIT 2",
            "MATCH (n:Q) RETURN n.name ORDER BY n.n LIMIT 2",
        ]
        .map(String::from),
    );
    for q in &queries {
        check(&db, q, true);
    }
    assert_plan(&db, "MATCH (n:P) RETURN n ORDER BY n.n LIMIT 3", "NodeIndexScan (n:P) on :P(n) ASC");
    assert_plan(&db, "MATCH (n:P) RETURN n.name AS t ORDER BY t DESC LIMIT 3", "NodeIndexScan (n:P) on :P(name) DESC");
    assert_no_plan(&db, "MATCH (n:P) RETURN n ORDER BY n.n LIMIT 3", "Top");
    assert_no_plan(&db, "MATCH (n:Q) RETURN n ORDER BY n.n LIMIT 3", "NodeIndexScan");
    assert_no_plan(&db, "MATCH (n:P) RETURN n ORDER BY n.n, n.name LIMIT 3", "NodeIndexScan");

    // Values the index does not order like ORDER BY: sorted instead, same rows.
    for extra in ["CREATE (:P {n: 'x'})", "CREATE (:P {n: true})", "CREATE (:P {n: 0.0 / 0.0})", "CREATE (:P {n: [1]})"] {
        let db = self::db(GRAPH);
        db.execute(extra).unwrap();
        for dir in ["", " DESC"] {
            check(&db, &format!("MATCH (n:P) RETURN n.name, n.n ORDER BY n.n{dir} LIMIT 20"), true);
            check(&db, &format!("MATCH (n:P) RETURN n.name, n.n ORDER BY n.n{dir} LIMIT 2"), true);
        }
    }

    // Inside a transaction, the order includes its changes.
    let mut tx = db.begin().unwrap();
    tx.execute("CREATE (:P {name: 'new', n: -100})").unwrap();
    let rows = tx.execute("MATCH (n:P) RETURN n.name ORDER BY n.n LIMIT 1").unwrap().rows;
    assert_eq!(rows, vec![vec![ResultValue::String("new".into())]]);
    tx.rollback();
}

#[test]
fn distinct_ends_prune_variable_length_expansion() {
    let db = db(GRAPH);
    let mut queries: Vec<String> = Vec::new();
    for rel in ["[:T*1..3]", "[*0..2]", "[:T*2..3]", "[:T*3]", "[*2..4]", "[:T|U*2..]", "[*]", "[:T*0]"] {
        for dir in [("-", "->"), ("<-", "-"), ("-", "-")] {
            let p = format!("(a){}{rel}{}(c)", dir.0, dir.1);
            queries.push(format!("MATCH {p} RETURN DISTINCT a.name, c.name"));
            queries.push(format!("MATCH {p} RETURN a.name, count(DISTINCT c) AS n"));
            queries.push(format!("MATCH (a:P {{name: 'a'}}) MATCH {p} RETURN count(DISTINCT c)"));
        }
    }
    queries.extend(
        [
            "MATCH (a {name: 'b'})-[:T*1..3]->(c:Q) RETURN DISTINCT c.name",
            "MATCH (a {name: 'd'})-[*2..3]-(c) WHERE c.name <> 'x' RETURN collect(DISTINCT c.name) AS l",
            "MATCH (a)-[:T*1..2 {x: 1}]->(c) RETURN DISTINCT c",
            "MATCH (a)-[:T*1..3]->(c) WITH DISTINCT c RETURN c.name",
            "MATCH (a)-[:T*1..3]->(c) RETURN a.name, min(c.name), max(c.n)",
            // Not pruned: the rows or relationships are used.
            "MATCH (a)-[:T*1..3]->(c) RETURN a.name, count(c)",
            "MATCH (a)-[rs:T*1..3]->(c) RETURN DISTINCT c.name, size(rs)",
            "MATCH p = (a)-[:T*1..3]->(c) RETURN DISTINCT length(p)",
        ]
        .map(String::from),
    );
    for q in &queries {
        check(&db, q, false);
    }
    assert_plan(&db, "MATCH (a)-[:T*1..3]->(c) RETURN count(DISTINCT c)", "VarLengthExpand(Pruning)");
    assert_plan(&db, "MATCH (a)-[:T*1..3]->(c) RETURN DISTINCT c", "VarLengthExpand(Pruning)");
    assert_no_plan(&db, "MATCH (a)-[:T*1..3]->(c) RETURN count(c)", "Pruning");
    assert_no_plan(&db, "MATCH (a)-[rs:T*1..3]->(c) RETURN DISTINCT c, rs", "Pruning");
}

/// Graphs where a node is reached by walks of a length in range but by no path that
/// repeats no relationship: the pruning expansion must not report them.
#[test]
fn pruning_respects_relationship_uniqueness() {
    let graphs = [
        // A single edge: `a-b-a` walks back over the same relationship.
        "CREATE (a {name: 'a'})-[:T]->(b {name: 'b'})",
        // A 2-cycle behind a path: s→a, a→b, b→a.
        "CREATE (s {name: 's'})-[:T]->(a {name: 'a'})-[:T]->(b {name: 'b'}), (b)-[:T]->(a)",
        // A self-loop at the start, and at a middle node.
        "CREATE (s {name: 's'})-[:T]->(s), (s)-[:T]->(a {name: 'a'})-[:T]->(a), (a)-[:T]->(b {name: 'b'})",
        // Parallel relationships and a triangle.
        "CREATE (a {name: 'a'})-[:T]->(b {name: 'b'}), (a)-[:T]->(b), (b)-[:T]->(c {name: 'c'}), (c)-[:T]->(a)",
        // A star: every far node is two hops away only through the hub.
        "CREATE (h {name: 'h'}), (h)-[:T]->({name: 'x'}), (h)-[:T]->({name: 'y'}), ({name: 'w'})-[:T]->(h)",
    ];
    for g in graphs {
        let db = db(g);
        for min in 0..=4 {
            for max in [Some(min), Some(min + 1), Some(min + 2), None] {
                let range = match max {
                    Some(m) => format!("{min}..{m}"),
                    None => format!("{min}.."),
                };
                for (l, r) in [("-", "->"), ("<-", "-"), ("-", "-")] {
                    let q = format!("MATCH (a){l}[:T*{range}]{r}(c) RETURN a.name, collect(DISTINCT c.name) AS l");
                    let (on, off, legacy) = both(&db, &q);
                    let canon = |r: &QueryResult| {
                        let mut rows: Vec<String> = r
                            .rows
                            .iter()
                            .map(|row| {
                                let mut l: Vec<String> = match &row[1] {
                                    Value::List(l) => l.iter().map(|v| format!("{v:?}")).collect(),
                                    o => vec![format!("{o:?}")],
                                };
                                l.sort();
                                format!("{:?} {l:?}", row[0])
                            })
                            .collect();
                        rows.sort();
                        rows
                    };
                    assert_eq!(canon(&on), canon(&off), "`{q}` on `{g}`");
                    assert_eq!(canon(&on), canon(&legacy), "`{q}` on `{g}` (legacy)");
                }
            }
        }
    }
}

#[test]
fn counts_are_exact_for_stores() {
    // The count store must agree with a scan for every store a database can use.
    let db = db(GRAPH);
    db.read(|s| {
        assert_eq!(s.node_count(), s.all_nodes().count());
        assert_eq!(s.relationship_count(), s.all_relationships().count());
    });
}

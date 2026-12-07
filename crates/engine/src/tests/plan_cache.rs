//! Statements run by their text keep their plans ([`crate::plan_cache`]) while what the
//! plans were made from stays the same.

use std::collections::BTreeMap;
use std::sync::Arc;

use graphbuff_core::Value;

use crate::{DEFAULT_DATABASE, Database, DatabaseManager, ProcedureSignature, QueryOptions, QueryResult};

fn params(k: i64) -> BTreeMap<String, Value> {
    BTreeMap::from([("k".to_string(), Value::Int(k))])
}

/// The plans kept for `text` (it is parsed and kept if it was not yet), with their
/// `EXPLAIN` text: those for read queries (which may run as kernels) first, then those
/// for statements that write or run in a transaction.
fn kept(db: &Database, text: &str) -> Vec<(usize, String)> {
    let p = db.plans.prepare(text).unwrap();
    let mut plans = p.kept();
    plans.sort_by_key(|(k, _)| k.kernels.is_none());
    plans.into_iter().map(|(k, e)| (Arc::as_ptr(&k) as usize, e)).collect()
}

/// The `EXPLAIN` text of the plan kept for `text` in transactions.
fn kept_in_transactions(db: &Database, text: &str) -> String {
    let p = db.plans.prepare(text).unwrap();
    p.kept().into_iter().find(|(k, _)| k.kernels.is_none()).map(|(_, e)| e).unwrap_or_default()
}

fn rows(r: &QueryResult) -> Vec<String> {
    r.rows.iter().map(|row| row.iter().map(|v| format!("{v:?}")).collect::<Vec<_>>().join(", ")).collect()
}

#[test]
fn a_statement_run_again_reuses_its_plan() {
    let db = Database::in_memory();
    db.execute("UNWIND range(1, 100) AS i CREATE (:P {k: i, v: i * 10})").unwrap();
    let q = "MATCH (n:P {k: $k}) RETURN n.v";
    assert_eq!(rows(&db.execute_with_params(q, &params(3)).unwrap()), ["Int(30)"]);
    let first = kept(&db, q);
    assert_eq!(first.len(), 1, "{first:?}");
    // Other parameters, the same plan.
    for k in [4, 99, 1000] {
        db.execute_with_params(q, &params(k)).unwrap();
    }
    assert_eq!(kept(&db, q), first);
    assert_eq!(rows(&db.execute_with_params(q, &params(99)).unwrap()), ["Int(990)"]);
    // In a transaction too, against the transaction's own state.
    let mut tx = db.begin().unwrap();
    tx.execute("CREATE (:P {k: 1000, v: 1})").unwrap();
    assert_eq!(rows(&tx.execute_with_params(q, &params(1000)).unwrap()), ["Int(1)"]);
    tx.rollback();
    assert_eq!(rows(&db.execute_with_params(q, &params(1000)).unwrap()), Vec::<String>::new());
    // A query that does not parse is not kept; one that does not plan is not either.
    let before = db.plans.len();
    assert!(db.execute("MATCH (n RETURN n").is_err());
    assert!(db.execute("MATCH (n) RETURN m").is_err());
    assert_eq!(db.plans.len(), before + 1);
    assert!(kept(&db, "MATCH (n) RETURN m").is_empty());
}

#[test]
fn indexes_made_or_dropped_replace_the_plan() {
    let db = Database::in_memory();
    db.execute("UNWIND range(1, 100) AS i CREATE (:P {k: i})").unwrap();
    let q = "MATCH (n:P {k: $k}) RETURN n.k";
    db.execute_with_params(q, &params(7)).unwrap();
    let scan = kept(&db, q);
    assert!(!scan[0].1.contains("IndexSeek"), "{}", scan[0].1);
    db.execute("CREATE INDEX p_k FOR (p:P) ON (p.k)").unwrap();
    assert_eq!(rows(&db.execute_with_params(q, &params(7)).unwrap()), ["Int(7)"]);
    let seek = kept(&db, q);
    assert_ne!(seek[0].0, scan[0].0);
    assert!(seek[0].1.contains("NodeIndexSeek"), "{}", seek[0].1);
    db.execute("DROP INDEX p_k").unwrap();
    assert_eq!(rows(&db.execute_with_params(q, &params(8)).unwrap()), ["Int(8)"]);
    assert!(!kept(&db, q)[0].1.contains("IndexSeek"));
    // An index made in a transaction that is rolled back: the plan made in it is not
    // used after.
    let mut tx = db.begin().unwrap();
    tx.execute("CREATE INDEX p_k2 FOR (p:P) ON (p.k)").unwrap();
    tx.execute_with_params(q, &params(9)).unwrap();
    assert!(kept_in_transactions(&db, q).contains("NodeIndexSeek"));
    tx.rollback();
    assert_eq!(rows(&db.execute_with_params(q, &params(9)).unwrap()), ["Int(9)"]);
    assert!(!kept(&db, q)[0].1.contains("IndexSeek"));
    let mut tx = db.begin().unwrap();
    assert_eq!(rows(&tx.execute_with_params(q, &params(9)).unwrap()), ["Int(9)"]);
    assert!(!kept_in_transactions(&db, q).contains("IndexSeek"));
    tx.rollback();
    // Text indexes keep no statistics: only the index definitions tell.
    db.execute("MATCH (n:P) SET n.s = 'v' + toString(n.k)").unwrap();
    let q = "MATCH (n:P) WHERE n.s CONTAINS $s RETURN count(n)";
    let s = BTreeMap::from([("s".to_string(), Value::from("99"))]);
    assert_eq!(rows(&db.execute_with_params(q, &s).unwrap()), ["Int(1)"]);
    assert!(!kept(&db, q)[0].1.contains("Index"), "{}", kept(&db, q)[0].1);
    db.execute("CREATE TEXT INDEX p_s FOR (p:P) ON (p.s)").unwrap();
    assert_eq!(rows(&db.execute_with_params(q, &s).unwrap()), ["Int(1)"]);
    assert!(kept(&db, q)[0].1.contains("Index"), "{}", kept(&db, q)[0].1);
    db.execute("DROP INDEX p_s").unwrap();
    assert_eq!(rows(&db.execute_with_params(q, &s).unwrap()), ["Int(1)"]);
    assert!(!kept(&db, q)[0].1.contains("Index"), "{}", kept(&db, q)[0].1);
}

#[test]
fn plans_follow_large_changes_in_the_statistics() {
    let db = Database::in_memory();
    db.execute("UNWIND range(1, 100) AS i CREATE (:A {k: i})").unwrap();
    db.execute("UNWIND range(1, 1000) AS i CREATE (:B {k: i})").unwrap();
    // The smaller label starts the match.
    let q = "MATCH (a:A), (b:B) WHERE a.k = b.k AND a.k = $k RETURN count(*)";
    assert_eq!(rows(&db.execute_with_params(q, &params(5)).unwrap()), ["Int(1)"]);
    let first = kept(&db, q);
    // Within a factor of two: the same plan.
    db.execute("UNWIND range(101, 150) AS i CREATE (:A {k: i})").unwrap();
    db.execute_with_params(q, &params(5)).unwrap();
    assert_eq!(kept(&db, q)[0].0, first[0].0);
    // Then :A grows past :B: a new plan.
    db.execute("UNWIND range(151, 5000) AS i CREATE (:A {k: i})").unwrap();
    assert_eq!(rows(&db.execute_with_params(q, &params(500)).unwrap()), ["Int(1)"]);
    let second = kept(&db, q);
    assert_ne!(second[0].0, first[0].0);
    assert_ne!(second[0].1, first[0].1, "the plan should start from :B now");
    // Deleting brings the first shape back.
    db.execute("MATCH (a:A) WHERE a.k > 100 DETACH DELETE a").unwrap();
    db.execute_with_params(q, &params(5)).unwrap();
    assert_eq!(kept(&db, q)[0].1, first[0].1);
}

#[test]
fn plans_that_read_parameters_or_weigh_kernels_are_not_kept() {
    let db = Database::in_memory();
    db.execute("UNWIND range(1, 10) AS i CREATE (:Person {age: i})").unwrap();
    db.register_procedure(ProcedureSignature::new("test.echo", [""; 0], ["y"]).optional("x", 1), |_, args| {
        Ok(vec![vec![args[0].clone()]])
    })
    .unwrap();
    // Standalone, its argument comes from the parameter of the same name, or the
    // default when there is none: the plan depends on which parameters are given.
    let q = "CALL test.echo";
    assert_eq!(rows(&db.execute(q).unwrap()), ["Int(1)"]);
    assert_eq!(rows(&db.execute_with_params(q, &BTreeMap::from([("x".to_string(), Value::Int(5))])).unwrap()), ["Int(5)"]);
    assert_eq!(rows(&db.execute(q).unwrap()), ["Int(1)"]);
    assert!(kept(&db, q).is_empty());
    // With its argument written out, the plan is kept.
    let q = "CALL test.echo($x)";
    assert_eq!(rows(&db.execute_with_params(q, &BTreeMap::from([("x".to_string(), Value::Int(5))])).unwrap()), ["Int(5)"]);
    assert_eq!(kept(&db, q).len(), 1);
    // Registering a procedure makes a new registry: plans are made again.
    let before = kept(&db, q)[0].0;
    db.register_procedure(ProcedureSignature::new("test.other", ["x"], ["y"]), |_, a| Ok(vec![vec![a[0].clone()]])).unwrap();
    db.execute_with_params(q, &BTreeMap::from([("x".to_string(), Value::Int(6))])).unwrap();
    assert_ne!(kept(&db, q)[0].0, before);
    // A query that could run as kernels weighs what the kernel cache holds.
    db.set_kernel_mode(crate::KernelMode::Always);
    let q = "MATCH (p:Person) WHERE p.age > 3 RETURN count(p)";
    assert_eq!(rows(&db.execute(q).unwrap()), ["Int(7)"]);
    assert!(kept(&db, q).is_empty());
    // The kernel mode is part of what a plan is kept for.
    db.set_kernel_mode(crate::KernelMode::Off);
    assert_eq!(rows(&db.execute(q).unwrap()), ["Int(7)"]);
    assert_eq!(kept(&db, q).len(), 1);
}

#[test]
fn the_cache_keeps_a_bounded_number_of_statements() {
    let db = Database::in_memory();
    for i in 0..700 {
        db.execute(&format!("RETURN {i} AS x")).unwrap();
    }
    assert_eq!(db.plans.len(), 512);
    // The most recent ones stay.
    let before = kept(&db, "RETURN 699 AS x");
    assert_eq!(before.len(), 1);
    // Long statements are not kept.
    let long = format!("RETURN '{}' AS x", "y".repeat(20_000));
    db.execute(&long).unwrap();
    assert_eq!(db.plans.len(), 512);
}

/// Kept plans give the same results as plans made for each run.
#[test]
fn kept_plans_give_the_same_results() {
    let db = Database::in_memory();
    db.execute(
        "UNWIND range(1, 60) AS i CREATE (n:N {i: i, m: i % 7, s: 'n' + toString(i)})
         WITH n, i WHERE i > 1 MATCH (p:N {i: i - 1}) CREATE (p)-[:NEXT {w: i % 3}]->(n)",
    )
    .unwrap();
    db.execute("CREATE INDEX n_i FOR (n:N) ON (n.i)").unwrap();
    let queries = [
        "MATCH (n:N {i: $k}) RETURN n.s",
        "MATCH (n:N) WHERE n.i > $k AND n.m = 2 RETURN n.i ORDER BY n.i",
        "MATCH (a:N {i: $k})-[:NEXT*1..3]->(b) RETURN b.i ORDER BY b.i",
        "MATCH (a:N)-[r:NEXT {w: 1}]->(b) WHERE a.i < $k RETURN count(*)",
        "MATCH (n:N) WHERE n.m = $k % 7 WITH n.m AS m, count(*) AS c RETURN m, c",
        "MATCH (n:N) WHERE EXISTS { MATCH (n)-[:NEXT]->(:N {m: 0}) } AND n.i < $k RETURN n.i ORDER BY n.i",
        "MATCH (n:N) OPTIONAL MATCH (n)-[:NEXT]->(m:N {m: 3}) WITH n, m WHERE n.i <= $k RETURN n.i, m.i ORDER BY n.i",
        "UNWIND range(1, $k) AS x CALL { WITH x MATCH (n:N {i: x}) RETURN n.s AS s } RETURN collect(s)",
        "MATCH p = shortestPath((a:N {i: 1})-[:NEXT*]->(b:N {i: $k})) RETURN length(p)",
        "MATCH (n:N {i: $k}) SET n.seen = coalesce(n.seen, 0) + 1 RETURN n.seen",
    ];
    for q in queries {
        let ast = crate::cypher::parse(q).unwrap();
        for k in [3, 10, 25, 40] {
            // By text (kept plans), then from the parsed query (planned each time).
            let kept = rows(&db.execute_with_params(q, &params(k)).unwrap());
            let fresh = db.execute_query(&ast, &params(k)).unwrap();
            if q.contains("SET") {
                assert_eq!(kept.len(), fresh.rows.len(), "{q}");
            } else {
                assert_eq!(kept, rows(&fresh), "{q} with k = {k}");
            }
        }
    }
}

#[test]
fn a_managers_statements_keep_a_plan_per_database() {
    let mgr = DatabaseManager::in_memory();
    let mut session = mgr.session();
    session.execute("CREATE DATABASE other").unwrap();
    let a = mgr.database(DEFAULT_DATABASE).unwrap();
    let b = mgr.database("other").unwrap();
    a.execute("UNWIND range(1, 100) AS i CREATE (:P {k: i})").unwrap();
    b.execute("UNWIND range(1, 100) AS i CREATE (:P {k: i * 2})").unwrap();
    a.execute("CREATE INDEX p_k FOR (p:P) ON (p.k)").unwrap();
    let q = "MATCH (n:P {k: $k}) RETURN n.k";
    let options = QueryOptions::default();
    let p = mgr.prepare(q).unwrap();
    assert!(Arc::ptr_eq(&p.0, &mgr.prepare(q).unwrap().0));
    // Each database plans for its own indexes and data.
    assert_eq!(rows(&session.execute_prepared(&p, &params(3), &options).unwrap()), ["Int(3)"]);
    assert_eq!(rows(&b.execute_prepared(&p, &params(3), &options).unwrap()), Vec::<String>::new());
    assert_eq!(rows(&b.execute_prepared(&p, &params(4), &options).unwrap()), ["Int(4)"]);
    let plans = |p: &crate::PreparedStatement| {
        let mut plans: Vec<_> = p.0.kept().into_iter().map(|(k, e)| (Arc::as_ptr(&k) as usize, e.contains("NodeIndexSeek"))).collect();
        plans.sort_by_key(|&(_, seek)| seek);
        plans
    };
    let first = plans(&p);
    assert_eq!(first.iter().map(|&(_, seek)| seek).collect::<Vec<_>>(), [false, true], "{first:?}");
    // Run again, by the session's text path too: the same plans.
    for k in [5, 6] {
        session.execute_with_params(q, &params(k)).unwrap();
        b.execute_prepared(&p, &params(k), &options).unwrap();
    }
    assert_eq!(plans(&p), first);
    // `USE` picks the database the statement runs on.
    let used = "USE other MATCH (n:P {k: $k}) RETURN n.k";
    assert_eq!(rows(&session.execute_with_params(used, &params(3)).unwrap()), Vec::<String>::new());
    assert_eq!(rows(&session.execute_with_params(used, &params(8)).unwrap()), ["Int(8)"]);
    // A database dropped and made again under the same name is another database.
    drop(b);
    session.execute("DROP DATABASE other").unwrap();
    session.execute("CREATE DATABASE other").unwrap();
    let b = mgr.database("other").unwrap();
    assert_eq!(rows(&b.execute_prepared(&p, &params(4), &options).unwrap()), Vec::<String>::new());
    assert_eq!(rows(&session.execute_with_params(used, &params(4)).unwrap()), Vec::<String>::new());
    // Commands are not kept (some hold passwords), and a database runs only queries.
    let before = mgr.plans.len();
    let show = mgr.prepare("SHOW DATABASES").unwrap();
    assert!(!Arc::ptr_eq(&show.0, &mgr.prepare("SHOW DATABASES").unwrap().0));
    session.execute("CREATE DATABASE third").unwrap();
    assert_eq!(mgr.plans.len(), before);
    assert!(a.execute_prepared(&show, &BTreeMap::new(), &options).is_err());
    assert_eq!(session.execute_prepared(&show, &BTreeMap::new(), &options).unwrap().rows.len(), 3);
    // A single database's text paths take no `USE`, as before.
    let e = a.execute(used).unwrap_err().to_string();
    assert!(e.contains("USE needs a DatabaseManager session"), "{e}");
}

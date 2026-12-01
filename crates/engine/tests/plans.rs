//! Query plans: the operator trees `EXPLAIN` shows, their row estimates, and the
//! choices behind them (joins, index seeks, part order, where filters run).

use graphbuff::{Database, Result};

/// `Database::explain` without the row estimates, for comparing plan shapes.
fn shape(db: &Database, q: &str) -> Result<String> {
    let plan = db.explain(q)?;
    Ok(plan
        .lines()
        .map(|l| format!("{}
", l.find(" (~").map_or(l, |i| &l[..i])))
        .collect())
}

#[test]
fn explain_shows_the_operator_tree() {
    let db = Database::in_memory();
    let plan = shape(&db, "MATCH (p:Person)-[:KNOWS]->(f) WITH p, count(f) AS n WHERE n > 1 RETURN DISTINCT p.name ORDER BY p.name SKIP 1 LIMIT 3")
        .unwrap();
    let expected = "\
Select
  Limit 3
    Skip 1
      Top 1 + 3 by p.name
        Distinct
          Project p.name
            Filter
              Select
                Aggregate p, n
                  Expand(All) (p)-[:KNOWS]->(f)
                    NodeByLabelScan (p:Person)
                      Start
";
    assert_eq!(plan, expected);
    let union = shape(&db, "RETURN 1 AS x UNION ALL RETURN 2 AS x").unwrap();
    assert_eq!(
        union,
        "UnionAll\n  Select\n    Project x\n      Start\n  Select\n    Project x\n      Start\n"
    );
    assert!(shape(&db, "RETURN 1 AS x MATCH (n)").is_err());
}

#[test]
fn independent_parts_become_joins() {
    let db = Database::in_memory();
    let lines = |q: &str| -> Vec<String> {
        shape(&db, q).unwrap().lines().map(|l| l.trim().to_string()).collect()
    };
    assert_eq!(
        lines("MATCH (a:A), (b:B) WHERE a.k = b.k + 1 AND b.x > 0 RETURN a"),
        vec![
            "Select",
            "Project a",
            "HashJoin a.k = …",
            "Filter", // b.x > 0, while the build side is made
            "NodeByLabelScan (b:B)",
            "NodeByLabelScan (a:A)",
            "Start",
        ]
    );
    assert_eq!(
        lines("MATCH (a:A), (b:B) RETURN a"),
        vec!["Select", "Project a", "CartesianProduct", "NodeByLabelScan (b:B)", "NodeByLabelScan (a:A)", "Start"]
    );
    // Connected parts stay a nested loop.
    assert!(!lines("MATCH (a:A), (a)-->(b) RETURN a").iter().any(|l| l.contains("Join") || l.contains("Cartesian")));
    // A part with an index seek on the other side's value stays an index nested loop.
    db.execute("CREATE INDEX FOR (b:B) ON (b.k)").unwrap();
    let seek = lines("MATCH (a:A), (b:B) WHERE b.k = a.k RETURN a");
    assert!(seek.iter().any(|l| l.starts_with("NodeIndexSeek (b:B)")), "{seek:?}");
    assert!(!seek.iter().any(|l| l.contains("HashJoin")), "{seek:?}");
}

#[test]
fn comparisons_and_prefixes_use_index_range_seeks() {
    let db = Database::in_memory();
    db.execute("CREATE INDEX FOR (p:P) ON (p.age)").unwrap();
    db.execute("CREATE INDEX FOR (p:P) ON (p.name)").unwrap();
    let start = |q: &str| -> String {
        let plan = shape(&db, q).unwrap();
        plan.lines().rev().nth(1).expect("a start step").trim().to_string()
    };
    assert_eq!(
        start("MATCH (p:P) WHERE p.age > 3 AND 9 >= p.age RETURN p"),
        "NodeIndexSeek (p:P) on :P(age) > | :P(age) <="
    );
    assert_eq!(
        start("MATCH (p:P) WHERE p.name STARTS WITH 'A' RETURN p"),
        "NodeIndexSeek (p:P) on :P(name) STARTS WITH"
    );
    // No index on the property: a label scan.
    assert_eq!(start("MATCH (p:P) WHERE p.x > 3 RETURN p"), "NodeByLabelScan (p:P)");

    db.execute("UNWIND range(1, 30) AS i CREATE (:P {age: i, name: 'n' + toString(i)})")
        .unwrap();
    let count = |q: &str| db.execute(q).unwrap().rows[0][0].to_string();
    assert_eq!(count("MATCH (p:P) WHERE p.age > 3 AND 9 >= p.age RETURN count(p)"), "6");
    assert_eq!(count("MATCH (p:P) WHERE p.age >= 29.5 RETURN count(p)"), "1");
    assert_eq!(count("MATCH (p:P) WHERE p.name STARTS WITH 'n2' RETURN count(p)"), "11");
    assert_eq!(count("MATCH (p:P) WHERE p.name > 'n3' RETURN count(p)"), "7");
}

#[test]
fn parts_and_directions_follow_the_estimates() {
    let db = Database::in_memory();
    db.execute("CREATE (h:Hub) WITH h UNWIND range(1, 50) AS i CREATE (h)-[:R]->(:Leaf {i: i})")
        .unwrap();
    db.execute("UNWIND range(1, 200) AS i CREATE (:Other)").unwrap();
    let lines = |q: &str| -> Vec<String> {
        shape(&db, q).unwrap().lines().map(|l| l.trim().to_string()).collect()
    };
    // The small part first, though it is written second; the Leaf part then only
    // checks the bound node.
    let plan = lines("MATCH (x:Leaf), (h:Hub)-[:R]->(x) RETURN x");
    assert_eq!(
        plan[plan.len() - 4..],
        ["Argument (x:Leaf)", "Expand(All) (h)-[:R]->(x)", "NodeByLabelScan (h:Hub)", "Start"],
        "{plan:?}"
    );
    // From the single Hub rather than the 50 leaves, whichever way it is written.
    let plan = lines("MATCH (x:Leaf)<-[:R]-(h:Hub) RETURN x");
    assert_eq!(plan[plan.len() - 2], "NodeByLabelScan (h:Hub)", "{plan:?}");
    // An unlabelled end (250 nodes) loses to a labelled one (50).
    let plan = lines("MATCH (n)-[:R]->(x:Leaf) RETURN x");
    assert_eq!(plan[plan.len() - 2], "NodeByLabelScan (x:Leaf)", "{plan:?}");
    // A bound end still starts the part.
    let plan = lines("MATCH (x:Leaf {i: 1}) MATCH (h)-[:R]->(x) RETURN h");
    assert!(plan.contains(&"Argument (x)".to_string()), "{plan:?}");
}

#[test]
fn explain_estimates_rows_from_statistics() {
    let db = Database::in_memory();
    db.execute("UNWIND range(0, 99) AS i CREATE (:A {k: i % 10})").unwrap();
    db.execute("UNWIND range(0, 9) AS i CREATE (:B {i: i})").unwrap();
    db.execute("MATCH (a:A), (b:B) WHERE a.k * 2 = b.i * 2 AND a.k < 5 CREATE (a)-[:R]->(b)")
        .unwrap();
    db.execute("CREATE INDEX FOR (a:A) ON (a.k)").unwrap();
    // 110 nodes, 100 :A (10 distinct k), 10 :B, 50 :R relationships.
    let rows = |q: &str, step: &str| -> String {
        let plan = db.explain(q).unwrap();
        let line = plan
            .lines()
            .find(|l| l.trim_start().starts_with(step))
            .unwrap_or_else(|| panic!("no {step} in\n{plan}"));
        let est = &line[line.find("(~").expect("an estimate") + 2..];
        est[..est.find(' ').unwrap()].to_string()
    };
    assert_eq!(rows("MATCH (a:A) RETURN a", "NodeByLabelScan"), "100");
    assert_eq!(rows("MATCH (n) RETURN n", "AllNodesScan"), "110");
    // = seek: entries / distinct values.
    assert_eq!(rows("MATCH (a:A {k: 3}) RETURN a", "NodeIndexSeek"), "10");
    // Range seek: 30% of the entries; the WHERE filter then keeps half.
    assert_eq!(rows("MATCH (a:A) WHERE a.k > 5 RETURN a", "NodeIndexSeek"), "30");
    assert_eq!(rows("MATCH (a:A) WHERE a.k > 5 RETURN a", "Filter"), "15");
    // From the 10 :B nodes, 50/110 :R per node, 100/110 of targets labelled :A.
    assert_eq!(rows("MATCH (b:B)<-[:R]-(a:A) RETURN a", "NodeByLabelScan"), "10");
    assert_eq!(rows("MATCH (b:B)<-[:R]-(a:A) RETURN a", "Expand"), "4.1");
}

#[test]
fn where_conjuncts_run_right_after_their_variables_are_bound() {
    let db = Database::in_memory();
    let plan = shape(&db, 
            "UNWIND [1] AS x MATCH (p:Person)-[r]->(q)-->(z) \
             WHERE x > 0 AND z.age > 1 AND p.age > 2 AND type(r) = 'K' AND (q)-->(p) RETURN z",
        )
        .unwrap();
    // `x > 0` before the scan; `p.age > 2` after it; `type(r)` and the pattern
    // predicate after the first expansion; `z.age > 1` at the end.
    let order: Vec<&str> = plan.lines().map(str::trim).collect();
    assert_eq!(
        order,
        vec![
            "Select",
            "Project z",
            "Filter",
            "Expand(All) (q)-->(z)",
            "Filter",
            "Filter",
            "Expand(All) (p)-[r]->(q)",
            "Filter",
            "NodeByLabelScan (p:Person)",
            "Filter",
            "Unwind AS x",
            "Start",
        ],
        "{plan}"
    );
}

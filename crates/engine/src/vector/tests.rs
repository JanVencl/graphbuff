use super::*;

fn flat(e: &VectorIndex) -> &Matrix {
    match e {
        VectorIndex::Flat(m) => m,
        _ => panic!("an exact index"),
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

/// The filter values of every entity index `name` holds, by id (as text), and the index.
fn filters_by_id(db: &crate::Database, name: &str) -> (BTreeMap<u64, String>, std::sync::Arc<VectorIndex>) {
    let e = db.vector_cache.entry(name).expect("built");
    let (rows, columns) = match &*e {
        VectorIndex::Flat(m) => (&m.row_of, &m.filters),
        VectorIndex::Approximate(a) => (&a.slot_of, &a.filters),
        _ => panic!("a dense index"),
    };
    let shown = rows
        .iter()
        .map(|(&id, &r)| {
            let values: Vec<String> = filters_at(columns, r).iter().map(|v| v.to_string()).collect();
            (id, values.join(" "))
        })
        .collect();
    (shown, e)
}

/// What the index `name` should hold, read from the graph.
fn expected_filters(db: &crate::Database) -> BTreeMap<u64, String> {
    let r = db
        .execute("MATCH (n:V) WHERE size(n.e) = 2 RETURN id(n), n.tenant, n.year")
        .unwrap();
    r.rows
        .iter()
        .map(|row| {
            let shown = |v: &crate::ResultValue| match v.to_string() {
                s if s.starts_with('[') => "null".to_string(),
                s => s,
            };
            (row[0].to_string().parse().unwrap(), format!("{} {}", shown(&row[1]), shown(&row[2])))
        })
        .collect()
}

#[test]
fn filter_columns_follow_commits() {
    for hnsw in [false, true] {
        let db = crate::Database::in_memory();
        let q = "CALL db.index.vector.queryNodes('v', 1, [1, 0]) YIELD node RETURN node.k";
        db.execute(&format!(
            "CREATE VECTOR INDEX v FOR (n:V) ON n.e WITH [n.tenant, n.year] \
             OPTIONS {{indexConfig: {{`vector.dimensions`: 2, `vector.hnsw.enabled`: {hnsw}}}}}"
        ))
        .unwrap();
        db.execute(
            "UNWIND range(1, 100) AS i CREATE (:V {k: i, e: [0.1 * i, 1], tenant: 't' + toString(i % 7), year: 2000 + i % 5})",
        )
        .unwrap();
        let check = |what: &str| {
            db.execute(q).unwrap();
            let (got, e) = filters_by_id(&db, "v");
            assert_eq!(got, expected_filters(&db), "hnsw {hnsw}: {what}");
            e
        };
        let built = check("built");

        // Only filter values change: neither the rows nor the graph do.
        db.execute("MATCH (n:V) WHERE n.k <= 30 SET n.tenant = 'moved', n.year = null").unwrap();
        let after = check("filter values changed");
        match (&*built, &*after) {
            (VectorIndex::Flat(a), VectorIndex::Flat(b)) => assert_eq!(a.rows.id(), b.rows.id()),
            (VectorIndex::Approximate(a), VectorIndex::Approximate(b)) => {
                assert_eq!((a.graph.slots(), b.graph.slots(), b.graph.removed()), (100, 100, 0));
            }
            _ => panic!("the kind of index changed"),
        }
        drop((built, after));

        for (what, change) in [
            ("values that are not kept", "MATCH (n:V) WHERE n.k = 50 SET n.tenant = [1, 2]"),
            ("vector and filters", "MATCH (n:V) WHERE n.k = 51 SET n.e = [9, 9], n.year = 1.5"),
            ("entities gone", "MATCH (n:V) WHERE n.k % 10 = 0 DETACH DELETE n"),
            ("entities that left the index", "MATCH (n:V) WHERE n.k % 10 = 1 REMOVE n:V"),
            ("vectors no longer indexed", "MATCH (n:V) WHERE n.k % 10 = 2 SET n.e = [1]"),
            ("a few new ones", "UNWIND range(101, 110) AS i CREATE (:V {k: i, e: [1, i], tenant: date('2026-01-01')})"),
            ("many new ones", "UNWIND range(200, 400) AS i CREATE (:V {k: i, e: [i, 1], year: i % 2 = 0})"),
            ("most vectors replaced", "MATCH (n:V) WHERE size(n.e) = 2 SET n.e = [n.e[1], n.e[0] + 1]"),
            ("again", "MATCH (n:V) WHERE size(n.e) = 2 SET n.e = [n.e[1], n.e[0] + 1], n.tenant = n.k"),
            ("most gone", "MATCH (n:V) WHERE n.k > 120 DETACH DELETE n"),
        ] {
            db.execute(change).unwrap_or_else(|e| panic!("{change}: {e}"));
            check(what);
        }
    }
}

#[test]
fn relationship_filter_columns() {
    let db = crate::Database::in_memory();
    db.execute(
        "CREATE VECTOR INDEX v FOR ()-[r:NEAR]-() ON r.e WITH [r.since] OPTIONS {indexConfig: {`vector.dimensions`: 2}}",
    )
    .unwrap();
    db.execute("CREATE (a)-[:NEAR {e: [1, 0], since: 1}]->(b), (b)-[:NEAR {e: [0, 1]}]->(a), (a)-[:FAR {e: [0, 1], since: 3}]->(b)")
        .unwrap();
    let q = "CALL db.index.vector.queryRelationships('v', 1, [1, 0]) YIELD score RETURN score";
    db.execute(q).unwrap();
    let values = |db: &crate::Database| filters_by_id(db, "v").0.into_values().collect::<Vec<_>>();
    assert_eq!(values(&db), ["1", "null"]);
    db.execute("MATCH ()-[r:NEAR]->() SET r.since = coalesce(r.since, 1) + 1").unwrap();
    db.execute(q).unwrap();
    assert_eq!(values(&db), ["2", "2"]);
}

/// `test.nearest(index, k, q, filter)`: a filtered search, where `filter` is a list of
/// `[filter property's number, operator, value]`.
fn with_filtered_search() -> crate::Database {
    use crate::filter_column::Compare;
    let db = crate::Database::in_memory();
    db.register_procedure(
        crate::ProcedureSignature::new("test.nearest", ["index", "k", "q", "filter"], ["id", "score"]),
        |ctx, args| {
            let [Value::String(name), Value::Int(k), q, Value::List(filter)] = args else { panic!("{args:?}") };
            let def = ctx.store().indexes().into_iter().find(|d| *d.name == **name).expect("an index");
            let filter: Vec<Predicate> = filter
                .iter()
                .map(|p| {
                    let Value::List(p) = p else { panic!("{p:?}") };
                    let [Value::Int(column), Value::String(op), v] = &p[..] else { panic!("{p:?}") };
                    let (c, v) = (*column as usize, v.clone());
                    match (op.as_ref(), v) {
                        ("=", v) => Predicate::equal(c, v),
                        ("IN", Value::List(list)) => Predicate::one_of(c, graphbuff_core::take_items(list)),
                        ("<", v) => Predicate::compare(c, Compare::Lt, v),
                        ("<=", v) => Predicate::compare(c, Compare::Le, v),
                        (">", v) => Predicate::compare(c, Compare::Gt, v),
                        (">=", v) => Predicate::compare(c, Compare::Ge, v),
                        (op, v) => panic!("{op} {v:?}"),
                    }
                })
                .collect();
            let q = query_vector("test", &def, q)?.expect("a vector");
            Ok(nearest(ctx, &def, &q, *k as usize, &filter)?
                .0
                .into_iter()
                .map(|(score, id)| vec![Value::Int(id as i64), Value::Float(score)])
                .collect())
        },
    )
    .unwrap();
    db
}

fn shown(r: crate::QueryResult) -> Vec<String> {
    r.rows.iter().map(|row| row.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ")).collect()
}

/// The queries of a filtered search, through the index and as a scan of the graph.
fn filtered(index: &str, function: &str, k: usize, q: &str, filter: &[(usize, &str, &str)]) -> (String, String) {
    let names = ["tenant", "year"];
    let list: Vec<String> = filter.iter().map(|(c, op, v)| format!("[{c}, '{op}', {v}]")).collect();
    let conditions: Vec<String> = filter.iter().map(|(c, op, v)| format!("n.{} {op} {v}", names[*c])).collect();
    (
        format!("CALL test.nearest('{index}', {k}, {q}, [{}]) YIELD id, score RETURN id, score", list.join(", ")),
        format!(
            "MATCH (n:V) WHERE {} WITH n, vector.similarity.{function}(n.e, {q}) AS score \
             RETURN id(n), score ORDER BY score DESC, id(n) LIMIT {k}",
            conditions.join(" AND ")
        ),
    )
}

const FILTERS: [&[(usize, &str, &str)]; 11] = [
    &[(0, "=", "3")],
    &[(0, "=", "3.0")],
    &[(0, "=", "'none'")],
    &[(0, "=", "null")],
    &[(0, "IN", "[1, 2, null, 'x']")],
    &[(0, "IN", "[]")],
    &[(1, ">=", "date('2020-06-01')")],
    &[(1, ">", "date('2000-01-01')"), (1, "<=", "date('2021-01-01')")],
    &[(0, "<", "2"), (1, "<", "date('2019-01-01')")],
    &[(1, "<", "2020")],
    &[(0, ">=", "0")],
];

#[test]
fn filtered_exact_search() {
    for function in ["cosine", "euclidean"] {
        let db = with_filtered_search();
        db.execute(&format!(
            "CREATE VECTOR INDEX v FOR (n:V) ON n.e WITH [n.tenant, n.year] OPTIONS {{indexConfig: \
             {{`vector.dimensions`: 3, `vector.similarity_function`: '{function}'}}}}"
        ))
        .unwrap();
        // Coarse coordinates, so that many scores are equal.
        db.execute(
            "UNWIND range(1, 4000) AS i CREATE (n:V {e: [i * 7 % 5 - 2, i * 13 % 7 - 3.0, i * 31 % 3 + 1]}) \
             SET n.tenant = CASE i % 11 WHEN 0 THEN null WHEN 1 THEN 'x' WHEN 2 THEN 1.0 ELSE i % 5 END, \
             n.year = CASE i % 9 WHEN 0 THEN i ELSE date({year: 2015 + i % 8, month: 1 + i % 12}) END",
        )
        .unwrap();
        let check = |what: &str| {
            for filter in FILTERS {
                for k in [1, 10, 300, 5000] {
                    let (search, scan) = filtered("v", function, k, "[1, 0.5, -2]", filter);
                    assert_eq!(shown(db.execute(&search).unwrap()), shown(db.execute(&scan).unwrap()), "{what}: {search}");
                }
            }
        };
        check("built");
        db.execute("MATCH (n:V) WHERE id(n) % 3 = 0 SET n.tenant = 3, n.year = date('2020-07-01')").unwrap();
        db.execute("MATCH (n:V) WHERE id(n) % 10 = 0 DETACH DELETE n").unwrap();
        check("after commits");
        // Inside a transaction, its own writes count.
        let mut tx = db.begin().unwrap();
        tx.execute("MATCH (n:V) WHERE id(n) % 4 = 1 SET n.tenant = 1").unwrap();
        for filter in FILTERS {
            let (search, scan) = filtered("v", function, 10, "[1, 0.5, -2]", filter);
            assert_eq!(shown(tx.execute(&search).unwrap()), shown(tx.execute(&scan).unwrap()), "in a transaction: {search}");
        }
    }
}

#[test]
fn filtered_approximate_search() {
    let db = with_filtered_search();
    let dims = 16;
    db.execute(&format!(
        "CREATE VECTOR INDEX v FOR (n:V) ON n.e WITH [n.tenant, n.year] OPTIONS {{indexConfig: \
         {{`vector.dimensions`: {dims}, `vector.hnsw.enabled`: true}}}}"
    ))
    .unwrap();
    let mut seed = 7u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 40) as f64 / (1u64 << 24) as f64 * 2.0 - 1.0
    };
    // Forty clusters. `tenant` is independent of the vectors, `year` is the cluster: a
    // filter on it selects vectors far from (or only near) the query.
    let n = 6000;
    let centers: Vec<Vec<f64>> = (0..40).map(|_| (0..dims).map(|_| next()).collect()).collect();
    let mut vector = |c: usize| -> Vec<String> { centers[c].iter().map(|x| format!("{:.4}", x + 0.3 * next())).collect() };
    let values: Vec<String> =
        (0..n).map(|i| format!("{{e: [{}], tenant: {}, year: {}}}", vector(i % 40).join(", "), i / 40 % 100, i % 40)).collect();
    db.execute(&format!("UNWIND [{}] AS p CREATE (n:V) SET n = p", values.join(", "))).unwrap();
    let queries: Vec<String> = (0..10).map(|c| format!("[{}]", vector(c).join(", "))).collect();

    let mut through_graph = 0;
    for (filter, least) in [
        (&[(0, "=", "5")][..], 0.95),
        (&[(0, "<", "10")], 0.95),
        (&[(0, "<", "50")], 0.95),
        (&[(0, "<", "90")], 0.95),
        (&[(1, "=", "3")], 0.95),
        (&[(1, "=", "39")], 0.95),
        (&[(1, "<", "20")], 0.95),
        (&[(1, ">=", "20")], 0.95),
        (&[(1, ">=", "4"), (0, "<", "95")], 0.95),
        (&[(0, "=", "1000")], 1.0),
    ] {
        for k in [1, 10, 100] {
            let (mut hits, mut total) = (0, 0);
            for q in &queries {
                let (search, scan) = filtered("v", "cosine", k, q, filter);
                let (got, want) = (shown(db.execute(&search).unwrap()), shown(db.execute(&scan).unwrap()));
                assert_eq!(got.len(), want.len(), "{filter:?}, k = {k}");
                total += want.len();
                // Entity and score: the scores are exact.
                hits += got.iter().filter(|r| want.contains(r)).count();
            }
            assert!(hits as f64 >= least * total as f64, "{filter:?}, k = {k}: {hits} of {total}");
        }
        let entry = db.vector_cache.entry("v").unwrap();
        let VectorIndex::Approximate(a) = &*entry else { panic!("an approximate index") };
        let predicates: Vec<Predicate> = filter
            .iter()
            .map(|(c, op, v)| {
                use crate::filter_column::Compare;
                let v = Value::Int(v.parse().unwrap());
                match *op {
                    "=" => Predicate::equal(*c, v),
                    "<" => Predicate::compare(*c, Compare::Lt, v),
                    _ => Predicate::compare(*c, Compare::Ge, v),
                }
            })
            .collect();
        let s = Selection::new(&a.filters, &predicates, &|| Ok(())).unwrap();
        let q: Vec<f64> = queries[0].trim_matches(['[', ']']).split(", ").map(|x| x.parse().unwrap()).collect();
        // Few matches are always scored one by one.
        let graph = a.candidates_where(&q, 10, search_width(10), &s, &|| Ok(())).unwrap().is_some();
        assert!(!graph || s.count() * 4 > n, "{filter:?}");
        through_graph += usize::from(graph);
    }
    assert!(through_graph >= 2, "the graph was searched for {through_graph} filters");

    // A graph search that reaches fewer than `k` of the matches does not answer.
    let entry = db.vector_cache.entry("v").unwrap();
    let VectorIndex::Approximate(a) = &*entry else { panic!("an approximate index") };
    let mut a = a.clone();
    let all = Selection::new(&a.filters, &[Predicate::one_of(0, (0..100).map(Value::Int).collect())], &|| Ok(())).unwrap();
    let q = vec![1.0; dims];
    let found = |a: &Approximate, k| a.candidates_where(&q, k, 600, &all, &|| Ok(())).unwrap().map(|c| c.len());
    assert_eq!(found(&a, 150), Some(600));
    a.graph.cut_off(100);
    assert_eq!(found(&a, 150), None);
    assert!(found(&a, 1).is_some_and(|n| (1..=100).contains(&n)));
}

/// A query cancelled while it searches a graph stops there.
#[test]
fn graph_searches_are_interrupted() {
    let db = crate::Database::in_memory();
    db.execute("CREATE VECTOR INDEX v FOR (n:V) ON n.e WITH [n.p] OPTIONS {indexConfig: {`vector.dimensions`: 4, `vector.hnsw.enabled`: true}}")
        .unwrap();
    db.execute("UNWIND range(1, 5000) AS i CREATE (:V {p: i % 10, e: [sin(i), cos(i * 3), sin(i * 7), cos(i * 11)]})").unwrap();
    let cancel = crate::CancelHandle::new();
    let (handle, errors) = (cancel.clone(), std::sync::Arc::new(std::sync::Mutex::new(Vec::new())));
    let seen = errors.clone();
    db.register_procedure(crate::ProcedureSignature::new("test.stopped", [""; 0], ["x"]), move |ctx, _| {
        let def = ctx.store().indexes().remove(0);
        let search = || nearest(ctx, &def, &VectorQuery::Dense(vec![1.0, 0.0, 0.0, 0.0]), 10, &[]);
        assert_eq!(search()?.1, Some(Method::Graph));
        handle.cancel();
        seen.lock().unwrap().push(search().err());
        Ok(Vec::new())
    })
    .unwrap();
    let options = crate::QueryOptions::default().with_cancel(cancel);
    let _ = db.execute_with_options("CALL test.stopped()", &Default::default(), &options);
    assert!(matches!(errors.lock().unwrap()[..], [Some(Error::Cancelled(_))]), "{errors:?}");
    // A filtered one too.
    let entry = db.vector_cache.entry("v").unwrap();
    let VectorIndex::Approximate(a) = &*entry else { panic!("an approximate index") };
    let s = Selection::new(&a.filters, &[Predicate::one_of(0, (0..9).map(Value::Int).collect())], &|| Ok(())).unwrap();
    let search = |interrupt: &dyn Fn() -> Result<()>| a.candidates_where(&[1.0, 0.0, 0.0, 0.0], 10, 200, &s, interrupt);
    assert!(search(&|| Ok(())).unwrap().is_some());
    assert!(search(&|| Err(Error::Cancelled("stopped".into()))).is_err());
}

/// How the distances a filtered graph search measures grow: see
/// [`FILTERED_SEARCH_FACTOR`].
#[test]
#[ignore = "prints measurements"]
fn filtered_search_cost_measured() {
    for (n, dims, clusters) in [(20_000, 32, 0), (20_000, 32, 200), (50_000, 64, 500), (100_000, 128, 1000), (50_000, 384, 500), (50_000, 384, 0)] {
        let mut seed = 11u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        let centers: Vec<Vec<f32>> = (0..clusters).map(|_| (0..dims).map(|_| next()).collect()).collect();
        let mut vector = |i: usize| -> Vec<f32> {
            let spread = if clusters == 0 { 1.0 } else { 0.3 };
            let v: Vec<f32> = (0..dims)
                .map(|d| centers.get(i % clusters.max(1)).map_or(0.0, |c| c[d]) + spread * next())
                .collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter().map(|x| x / norm).collect()
        };
        let mut g = Graph::new(dims, Metric::Cosine, 16, 100);
        for i in 0..n {
            let v = vector(i);
            g.insert(&v);
        }
        let queries: Vec<Vec<f32>> = (0..10).map(&mut vector).collect();
        for every in [1u32, 2, 4, 10, 30, 100] {
            let mut factors: Vec<f64> = queries
                .iter()
                .map(|q| {
                    let (mut lo, mut hi) = (0, 2 * n);
                    while hi - lo > 1 {
                        let mid = (lo + hi) / 2;
                        // Slots in a scrambled order, so that clusters do not line up.
                        let passes = |s: u32| (s.wrapping_mul(2_654_435_761) >> 8).is_multiple_of(every);
                        let bounds = crate::hnsw::Bounds { budget: mid, interrupt: &|| Ok(()) };
                        if g.search_where(q, 10, 200, passes, bounds).unwrap().is_some() { hi = mid } else { lo = mid }
                    }
                    hi as f64 / (200.0 * f64::from(every))
                })
                .collect();
            factors.sort_by(f64::total_cmp);
            // The time of the graph search, and of scoring every vector that passes.
            let passes = |s: u32| (s.wrapping_mul(2_654_435_761) >> 8).is_multiple_of(every);
            let t = std::time::Instant::now();
            for q in &queries {
                g.search_where(q, 10, 200, passes, crate::hnsw::Bounds { budget: usize::MAX, interrupt: &|| Ok(()) }).unwrap();
            }
            let graph = t.elapsed().as_secs_f64() * 1e5;
            let t = std::time::Instant::now();
            for q in &queries {
                let q: Vec<f64> = q.iter().map(|x| f64::from(*x)).collect();
                let rows = (0..n as u32).filter(|s| passes(*s)).map(|s| (u64::from(s), g.vector(s)));
                RowQuery::new(Similarity::Cosine, &q).scores(rows, &|| Ok(())).unwrap();
            }
            let scan = t.elapsed().as_secs_f64() * 1e5;
            let matches = n as f64 / f64::from(every);
            println!(
                "{n} x {dims}, {clusters} clusters, 1 in {every}: factor {:.1} to {:.1}, median {:.1}; graph {graph:.0} us, scan {scan:.0} us, {}",
                factors[0],
                factors[9],
                factors[5],
                if filtered_search_cost(200, n, matches as usize) >= matches { "scan chosen" } else { "graph chosen" },
            );
        }
    }
}

#[test]
fn scores_are_normalized() {
    let c = Similarity::Cosine;
    assert!(close(c.score(&[1.0, 0.0], &[2.0, 0.0]).unwrap(), 1.0));
    assert!(close(c.score(&[1.0, 0.0], &[0.0, 3.0]).unwrap(), 0.5));
    assert!(close(c.score(&[1.0, 0.0], &[-1.0, 0.0]).unwrap(), 0.0));
    assert_eq!(c.score(&[0.0, 0.0], &[1.0, 0.0]), None);
    let e = Similarity::Euclidean;
    assert!(close(e.score(&[1.0, 2.0], &[1.0, 2.0]).unwrap(), 1.0));
    assert!(close(e.score(&[0.0, 0.0], &[3.0, 4.0]).unwrap(), 1.0 / 26.0));
}

#[test]
fn commits_patch_the_matrix() {
    let db = crate::Database::in_memory();
    let q = "CALL db.index.vector.queryNodes('v', 2, [1, 0]) YIELD node RETURN node.k";
    db.execute("CREATE VECTOR INDEX v FOR (n:V) ON n.e OPTIONS {indexConfig: {`vector.dimensions`: 2}}").unwrap();
    db.execute("UNWIND range(1, 100) AS i CREATE (:V {k: i, e: [0, 1]})").unwrap();
    db.execute(q).unwrap();
    let first = db.vector_cache.entry("v").map(|e| flat(&e).rows.clone()).expect("built");
    assert_eq!(first.len(), 100 + 16);
    // Two commits, then a query: the rows they changed are written in place.
    db.execute("MATCH (n:V {k: 7}) SET n.e = [1, 0]").unwrap();
    db.execute("CREATE (:V {k: 0, e: [1, 0.1]})").unwrap();
    let r = db.execute(q).unwrap();
    assert_eq!(r.rows.iter().map(|r| r[0].to_string()).collect::<Vec<_>>(), ["7", "0"]);
    let patched = db.vector_cache.entry("v").map(|e| flat(&e).rows.clone()).expect("kept");
    assert_eq!(patched.len(), first.len());
    let since: Vec<(u64, Vec<u32>)> = patched.changed_since().map(|(id, rows)| (id, rows.to_vec())).collect();
    assert_eq!(since, [(first.id(), vec![6, 100])]);
    // A commit that changes no indexed entity leaves the rows as they are.
    db.execute("CREATE (:W {e: [1, 0]})").unwrap();
    db.execute(q).unwrap();
    assert_eq!(db.vector_cache.entry("v").map(|e| flat(&e).rows.clone()).unwrap().id(), patched.id());
    // More new entities than free rows: laid out anew.
    db.execute("UNWIND range(1, 40) AS i CREATE (:V {k: 1000 + i, e: [0, 1]})").unwrap();
    db.execute(q).unwrap();
    let grown = db.vector_cache.entry("v").map(|e| flat(&e).rows.clone()).unwrap();
    assert_eq!(grown.len(), 141 + 141 / 8);
    assert_eq!(grown.changed_since().count(), 0);
    // A dropped index's matrix goes with it.
    db.execute("DROP INDEX v").unwrap();
    assert!(db.vector_cache.entry("v").map(|e| flat(&e).rows.clone()).is_none());
}

/// `NodeRows` gives, for each node an index keeps, the row `row_of` makes of its property:
/// flat and approximate indexes, cosine and euclidean, only the indexes of the property,
/// similarity and labels asked for, and none inside a transaction.
#[test]
fn node_rows_are_the_rows_of_the_properties() {
    let db = crate::Database::in_memory();
    db.register_procedure(
        crate::ProcedureSignature::new("test.rows", ["labels", "key", "cosine"], ["id", "row", "own"]),
        |ctx, args| {
            let [Value::List(labels), Value::String(key), Value::Bool(cosine)] = args else { panic!("{args:?}") };
            let labels: Vec<String> = labels.iter().map(|l| l.as_str().unwrap().to_string()).collect();
            let similarity = if *cosine { Similarity::Cosine } else { Similarity::Euclidean };
            let rows = NodeRows::find(ctx, &labels, key, similarity)?;
            let mut out = Vec::new();
            for id in ctx.store().all_nodes() {
                let id = id?;
                let Some(row) = rows.get(id.0) else { continue };
                let value = ctx.store().node_property(id, key)?.unwrap();
                let Value::List(items) = value else { panic!() };
                let v: Vec<f64> = items.iter().map(|x| x.as_float().unwrap()).collect();
                let own = row_of(&v, similarity);
                let as_value = |r: &[f32]| Value::list(r.iter().map(|x| Value::Float(f64::from(*x))).collect());
                out.push(vec![Value::Int(id.0 as i64), as_value(row), as_value(&own)]);
            }
            Ok(out)
        },
    )
    .unwrap();
    db.execute(
        "UNWIND range(0, 59) AS i CREATE (n:A {v: [i * 0.37 + 1, 1.0e-3 * i - 2, i % 7, 1.0 / (i + 3)]}) \
         WITH n, i WHERE i % 3 = 0 SET n:B",
    )
    .unwrap();
    db.execute("CREATE (:A {v: [1, 2]}), (:A {v: 'not a vector'}), (:A {v: [0, 0, 0, 0]}), (:C {v: [1, 2, 3, 4]})").unwrap();
    let rows = |q: &str| db.execute(q).unwrap().rows;
    let count = |labels: &str, cosine: bool| {
        let got = rows(&format!("CALL test.rows({labels}, 'v', {cosine}) YIELD id, row, own RETURN id, row = own"));
        assert!(got.iter().all(|r| r[1] == crate::ResultValue::Bool(true)), "{labels}, cosine {cosine}");
        got.len()
    };
    assert_eq!(count("[]", false), 0);
    db.execute("CREATE VECTOR INDEX flat FOR (n:A) ON n.v OPTIONS {indexConfig: {`vector.dimensions`: 4, `vector.similarity_function`: 'euclidean'}}")
        .unwrap();
    // The zero vector is kept for euclidean, not for cosine.
    assert_eq!((count("[]", false), count("['A']", false), count("['B']", false), count("[]", true)), (61, 61, 0, 0));
    db.execute(
        "CREATE VECTOR INDEX near FOR (n:B) ON n.v \
         OPTIONS {indexConfig: {`vector.dimensions`: 4, `vector.similarity_function`: 'cosine', `vector.hnsw.enabled`: true}}",
    )
    .unwrap();
    assert_eq!((count("[]", true), count("['B']", true), count("['A', 'C']", true)), (20, 20, 0));
    assert_eq!(rows("CALL test.rows([], 'w', false) YIELD id RETURN count(*)")[0][0], crate::ResultValue::Int(0));
    let mut tx = db.begin().unwrap();
    let r = tx.execute("CALL test.rows([], 'v', false) YIELD id RETURN count(*)").unwrap();
    assert_eq!(r.rows[0][0], crate::ResultValue::Int(0));
    tx.rollback();
}

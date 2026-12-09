use super::*;

fn single(src: &str) -> Vec<Clause> {
    let q = parse(src).unwrap_or_else(|e| panic!("{src}: {e}"));
    assert_eq!(q.parts.len(), 1);
    q.parts.into_iter().next().unwrap().clauses
}

#[test]
fn match_return() {
    let c = single(
        "MATCH (a:Person {name: 'Ann'})-[r:KNOWS|LIKES*1..3]->(b) WHERE b.age > 30 RETURN a.name AS n, b",
    );
    assert_eq!(c.len(), 2);
    let Clause::Match {
        patterns,
        where_,
        search: None,
        optional,
    } = &c[0]
    else {
        panic!()
    };
    assert!(!optional);
    assert!(where_.is_some());
    let p = &patterns[0];
    assert_eq!(p.start.labels, vec!["Person"]);
    let (rel, end) = &p.chain[0];
    assert_eq!(rel.types, vec!["KNOWS", "LIKES"]);
    assert_eq!(rel.direction, RelDirection::Right);
    assert_eq!(
        rel.length,
        Some(VarLength {
            min: 1,
            max: Some(3)
        })
    );
    assert_eq!(end.var.as_deref(), Some("b"));
    let Clause::Return(proj) = &c[1] else {
        panic!()
    };
    assert_eq!(proj.items[0].alias, "n");
    assert_eq!(proj.items[1].alias, "b");
}

#[test]
fn default_alias_is_source_text() {
    let c = single("RETURN 1 + 2, count(*)");
    let Clause::Return(proj) = &c[0] else {
        panic!()
    };
    assert_eq!(proj.items[0].alias, "1 + 2");
    assert_eq!(proj.items[1].alias, "count(*)");
    assert_eq!(proj.items[1].expr, Expr::CountStar);
}

#[test]
fn precedence() {
    let e = parse_expression("1 + 2 * 3 = 7 AND NOT false").unwrap();
    let Expr::Binary(BinaryOp::And, l, r) = e else {
        panic!()
    };
    assert!(matches!(*l, Expr::Binary(BinaryOp::Eq, _, _)));
    assert!(matches!(*r, Expr::Unary(UnaryOp::Not, _)));
}

#[test]
fn search_clause() {
    let search = |src: &str| match single(src).remove(0) {
        Clause::Match { search, where_, optional, .. } => (*search.unwrap_or_else(|| panic!("{src}")), where_, optional),
        c => panic!("{src}: {c:?}"),
    };
    let (s, where_, optional) = search(
        "MATCH (d:Doc) SEARCH d IN (VECTOR INDEX `my docs` FOR $q WHERE d.a = 1 AND d.b IN [2] LIMIT 5 + 5) \
         SCORE AS score WHERE score > 0.5 RETURN d",
    );
    assert_eq!((s.var.as_str(), s.index.as_str(), s.score.as_deref()), ("d", "my docs", Some("score")));
    assert_eq!(s.query, Expr::Param("q".into()));
    assert!(matches!(s.filter, Some(Expr::Binary(BinaryOp::And, _, _))));
    assert!(matches!(s.limit, Expr::Binary(BinaryOp::Add, _, _)));
    assert!(where_.is_some() && !optional);
    // After the WHERE, in an OPTIONAL MATCH, in a subquery, without a filter or a score.
    let (s, where_, optional) = search(
        "OPTIONAL MATCH ()-[r:NEAR]->() WHERE r.x = 1 search r in (vector index v for [1, 2] limit 3) RETURN r",
    );
    assert!(s.filter.is_none() && s.score.is_none() && where_.is_some() && optional);
    parse("RETURN EXISTS { MATCH (d) SEARCH d IN (VECTOR INDEX v FOR [1] LIMIT 1) }").unwrap();
    // The words are still names everywhere else.
    for ok in [
        "MATCH (search:Search {score: 1})-[vector:SEARCH]->(score) WHERE search.index = score.vector RETURN search AS score",
        "WITH 1 AS search RETURN search",
        "MATCH (search) SEARCH search IN (VECTOR INDEX search FOR [1] LIMIT 1) SCORE AS score RETURN score",
    ] {
        parse(ok).unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
    for bad in [
        "MATCH (d) SEARCH d IN (VECTOR INDEX v FOR $q) RETURN d",
        "MATCH (d) SEARCH d IN (VECTOR INDEX v LIMIT 3) RETURN d",
        "MATCH (d) SEARCH d IN (VECTOR INDEX $v FOR $q LIMIT 3) RETURN d",
        "MATCH (d) SEARCH d IN (VECTOR INDEX v FOR $q LIMIT 3 WHERE d.a = 1) RETURN d",
        "MATCH (d) SEARCH d IN (VECTOR INDEX v FOR $q SKIP 1 LIMIT 3) RETURN d",
        "MATCH (d) SEARCH d IN (INDEX v FOR $q LIMIT 3) RETURN d",
        "MATCH (d) SEARCH d IN VECTOR INDEX v FOR $q LIMIT 3 RETURN d",
        "MATCH (d) SEARCH d IN (VECTOR INDEX v FOR $q LIMIT 3) SCORE score RETURN d",
        "MATCH (d) SEARCH d IN (VECTOR INDEX v FOR $q LIMIT 3) SEARCH d IN (VECTOR INDEX v FOR $q LIMIT 3) RETURN d",
        "SEARCH d IN (VECTOR INDEX v FOR $q LIMIT 3) RETURN d",
    ] {
        assert!(parse(bad).is_err(), "{bad}");
    }
    let err = parse("MATCH (d) SEARCH d IN (FULLTEXT INDEX v FOR 'x' LIMIT 3) RETURN d").unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "{err}");
}

#[test]
fn chained_comparison() {
    let e = parse_expression("1 < x <= 5").unwrap();
    assert!(matches!(e, Expr::Binary(BinaryOp::And, _, _)));
}

#[test]
fn pattern_predicate_vs_parens() {
    assert!(matches!(
        parse_expression("(a)-[:R]->(b)").unwrap(),
        Expr::PatternPredicate(_)
    ));
    assert!(matches!(
        parse_expression("(a) - 1").unwrap(),
        Expr::Binary(BinaryOp::Sub, _, _)
    ));
    assert!(matches!(
        parse_expression("(a.x + 1)").unwrap(),
        Expr::Binary(BinaryOp::Add, _, _)
    ));
}

/// Found by the `parse_statement` fuzz target: every `(` and `[` is tried as a pattern
/// first, and repeating that at each level made these take time exponential in the
/// nesting depth.
#[test]
fn nested_attempts_take_reasonable_time() {
    let start = std::time::Instant::now();
    for src in [
        include_str!("../../../../fuzz/seeds/parse_statement/timeout-0.cypher"),
        include_str!("../../../../fuzz/seeds/parse_statement/timeout-1.cypher"),
        include_str!("../../../../fuzz/seeds/parse_statement/timeout-2.cypher"),
    ] {
        assert!(matches!(parse_statement(src), Err(Error::Syntax { .. })), "{src}");
    }
    for (open, atom, close) in [
        ("({x: ", "1", "})"),
        ("({x: ", "1", "}) - 1"),
        ("[({x: ", "1", "})]"),
        ("[({x: ", "1", "})-->()]"),
        ("[p = ({x: ", "1", "})-->() | 1]"),
        ("[y IN z WHERE ({x: ", "1", "}) | 1]"),
        ("[()-->() WHERE ({x: ", "1", "}) | 1]"),
    ] {
        let src = format!("{}{atom}{}", open.repeat(24), close.repeat(24));
        assert!(parse_expression(&src).is_ok(), "{src}");
        // The same cut off, so that every attempt fails.
        assert!(parse_expression(&format!("{}{atom}", open.repeat(24))).is_err());
    }
    assert!(start.elapsed() < std::time::Duration::from_secs(10), "{:?}", start.elapsed());
}

/// Found by the `parse_statement` fuzz target: deep enough nesting overflowed the stack.
/// Each way the parser recurses stops at the limit with a syntax error.
#[test]
fn deep_nesting_is_refused() {
    let src = include_str!("../../../../fuzz/seeds/parse_statement/crash-stack-overflow.cypher");
    assert!(matches!(parse_statement(src), Err(Error::Syntax { .. })));
    let check = |make: &dyn Fn(usize) -> String| {
        assert!(parse_statement(&make(MAX_DEPTH - 8)).is_ok(), "{}", make(2));
        let e = parse_statement(&make(100_000)).unwrap_err();
        assert!(e.to_string().contains("nests more than"), "{}: {e}", make(2));
    };
    for (open, atom, close) in [
        ("[", "1", "]"),
        ("(", "1", ")"),
        ("{x: ", "1", "}"),
        ("NOT ", "true", ""),
        ("-", "1", ""),
        ("+", "1", ""),
        ("[x IN ", "[1]", " | x]"),
    ] {
        check(&|n| format!("RETURN {}{atom}{}", open.repeat(n), close.repeat(n)));
    }
    check(&|n| format!("MATCH (a:{}A{}) RETURN a", "(".repeat(n), ")".repeat(n)));
    check(&|n| format!("MATCH (a:{}A) RETURN a", "!".repeat(n)));
    check(&|n| format!("{}RETURN 1{}", "CALL { ".repeat(n), " }".repeat(n)));
}

/// A chain of operators is parsed in a loop, but makes a tree one level deeper per
/// operator, which later steps walk recursively: past `MAX_TREE_DEPTH` it is refused.
#[test]
fn long_operator_chains_are_refused() {
    let refused = |src: &str| {
        let e = parse_statement(src).unwrap_err();
        assert!(e.to_string().contains("levels deep"), "{e}");
    };
    let chains: [(&str, &str, &str); 9] = [
        ("RETURN 1", "+1", ""),
        ("RETURN 1", " * 1", ""),
        ("RETURN true", " AND true", ""),
        ("RETURN true", " OR true", ""),
        ("RETURN 1", " < 1", ""),
        ("RETURN 1", " IS NULL", ""),
        ("RETURN 1", " IN [1]", ""),
        ("WITH {a: 1} AS m RETURN m", ".a", ""),
        ("RETURN [1]", "[0]", ""),
    ];
    for (start, step, end) in chains {
        let make = |n: usize| format!("{start}{}{end}", step.repeat(n));
        assert!(parse_statement(&make(MAX_TREE_DEPTH - 20)).is_ok(), "{}", make(2));
        refused(&make(MAX_TREE_DEPTH + 1));
        // Far past the limit: before it, this overflowed the stack when dropped.
        refused(&make(200_000));
    }
    // Chains inside brackets inside chains add up.
    let inner = format!("(1{})", "+1".repeat(MAX_TREE_DEPTH / 2));
    assert!(parse_statement(&format!("RETURN {inner}")).is_ok());
    refused(&format!("RETURN {inner}{}", "+1".repeat(MAX_TREE_DEPTH / 2)));
    // As the last operand it only adds one level.
    assert!(parse_statement(&format!("RETURN 1{} + {inner}", "+1".repeat(MAX_TREE_DEPTH / 2))).is_ok());
    refused(&format!("RETURN [{inner}{}]", "[0]".repeat(MAX_TREE_DEPTH / 2)));
    // Side by side they do not.
    let wide = format!("RETURN [{}]", vec![inner.as_str(); 100].join(", "));
    assert!(parse_statement(&wide).is_ok());
    let many = format!("RETURN [{}]", vec!["a + b"; 10_000].join(", "));
    assert!(parse_statement(&many).is_ok());
    let columns: Vec<String> = (0..5_000).map(|i| format!("{i} + 1 AS c{i}")).collect();
    assert!(parse_statement(&format!("RETURN {}", columns.join(", "))).is_ok());
}

/// Going back from an attempt gives the same expression as parsing it directly.
#[test]
fn nested_attempts_parse_the_same() {
    let e = parse_expression("[({x: [(a)-->(b) | 1]}), ({x: (c)-->(d)})]").unwrap();
    let Expr::List(items) = e else { panic!("{e:?}") };
    let x = |e: &Expr| match e {
        Expr::Map(m) => m[0].1.clone(),
        e => panic!("{e:?}"),
    };
    assert!(matches!(x(&items[0]), Expr::Subquery { kind: SubqueryKind::Collect, .. }));
    assert!(matches!(x(&items[1]), Expr::PatternPredicate(_)));
}

#[test]
fn comprehension_and_quantifier() {
    assert!(matches!(
        parse_expression("[x IN range(1, 5) WHERE x % 2 = 0 | x * x]").unwrap(),
        Expr::ListComprehension { .. }
    ));
    assert!(matches!(
        parse_expression("all(x IN [1,2] WHERE x > 0)").unwrap(),
        Expr::Quantified { .. }
    ));
    assert!(matches!(
        parse_expression("reduce(s = 0, x IN [1, 2] | s + x)").unwrap(),
        Expr::Reduce { .. }
    ));
}

#[test]
fn writes() {
    let c = single(
        "MERGE (p:Person {name: $name}) ON CREATE SET p.created = 1 ON MATCH SET p += {seen: true}, p:Seen \
         WITH p REMOVE p.tmp, p:Old DETACH DELETE p",
    );
    assert_eq!(c.len(), 4);
    let Clause::Merge {
        on_create,
        on_match,
        ..
    } = &c[0]
    else {
        panic!()
    };
    assert_eq!(on_create.len(), 1);
    assert_eq!(on_match.len(), 2);
}

#[test]
fn index_commands() {
    let c = single("CREATE INDEX person_name IF NOT EXISTS FOR (p:Person) ON (p.name)");
    assert_eq!(
        c[0],
        Clause::CreateIndex {
            name: Some("person_name".into()),
            entity: IndexEntity::Node,
            labels: vec!["Person".into()],
            properties: vec!["name".into()],
            filters: vec![],
            if_not_exists: true,
            kind: IndexType::Range,
            options: None,
        }
    );
    let c = single("CREATE INDEX ON :Person(age)");
    assert!(
        matches!(&c[0], Clause::CreateIndex { name: None, properties, .. } if properties == &["age"])
    );
    assert_eq!(
        single("CREATE INDEX FOR (p:Person) ON (p.first, p.last)")[0],
        Clause::CreateIndex {
            name: None,
            entity: IndexEntity::Node,
            labels: vec!["Person".into()],
            properties: vec!["first".into(), "last".into()],
            filters: vec![],
            if_not_exists: false,
            kind: IndexType::Range,
            options: None,
        }
    );
    for q in [
        "CREATE INDEX since FOR ()-[r:KNOWS]-() ON (r.since)",
        "CREATE INDEX since FOR ()-[r:KNOWS]->() ON (r.since)",
        "CREATE INDEX since FOR ()<-[r:KNOWS]-() ON (r.since)",
    ] {
        assert_eq!(
            single(q)[0],
            Clause::CreateIndex {
                name: Some("since".into()),
                entity: IndexEntity::Relationship,
                labels: vec!["KNOWS".into()],
                properties: vec!["since".into()],
                filters: vec![],
                if_not_exists: false,
                kind: IndexType::Range,
                options: None,
            },
            "{q}"
        );
    }
    for bad in [
        "CREATE INDEX FOR ()-[:KNOWS]-() ON (r.since)",
        "CREATE INDEX FOR ()-[r]-() ON (r.since)",
        "CREATE INDEX FOR ()-[r:A|B]-() ON (r.since)",
        "CREATE INDEX FOR ()-[r:A*]-() ON (r.since)",
        "CREATE INDEX FOR (p:P) ON (p.a, q.b)",
    ] {
        assert!(parse(bad).is_err(), "{bad}");
    }
    assert!(matches!(
        &single("DROP INDEX ON :Person(first, last)")[0],
        Clause::DropIndex { target: IndexTarget::On { properties, .. }, .. } if properties.len() == 2
    ));
    let c = single("CREATE RANGE INDEX FOR (n:L) ON (n.k)");
    assert!(matches!(&c[0], Clause::CreateIndex { name: None, .. }));
    for q in [
        "CREATE VECTOR INDEX emb IF NOT EXISTS FOR (d:Doc) ON d.embedding OPTIONS {indexConfig: {`vector.dimensions`: 3}}",
        "CREATE VECTOR INDEX emb FOR (d:Doc) ON (d.embedding) OPTIONS $opts",
    ] {
        assert!(
            matches!(&single(q)[0], Clause::CreateIndex { kind: IndexType::Vector, options: Some(_), properties, .. } if properties == &["embedding"]),
            "{q}"
        );
    }
    assert!(matches!(
        &single("CREATE VECTOR INDEX FOR ()-[r:SIMILAR]-() ON r.v")[0],
        Clause::CreateIndex { kind: IndexType::Vector, entity: IndexEntity::Relationship, options: None, .. }
    ));
    for (q, want) in [
        ("CREATE VECTOR INDEX FOR (d:Doc) ON d.e WITH [d.tenant] OPTIONS {}", vec!["tenant"]),
        ("CREATE VECTOR INDEX FOR (d:Doc) ON (d.e) WITH [d.tenant, d.`the year`] OPTIONS $o", vec!["tenant", "the year"]),
        ("CREATE VECTOR INDEX FOR ()-[r:SIMILAR]-() ON (r.v) WITH [r.since]", vec!["since"]),
    ] {
        assert!(
            matches!(&single(q)[0], Clause::CreateIndex { properties, filters, .. } if properties.len() == 1 && *filters == want),
            "{q}"
        );
    }
    for bad in [
        "CREATE VECTOR INDEX FOR (d:Doc) ON d.e WITH []",
        "CREATE VECTOR INDEX FOR (d:Doc) ON d.e WITH [x.tenant]",
        "CREATE VECTOR INDEX FOR (d:Doc) ON d.e WITH d.tenant",
        "CREATE VECTOR INDEX FOR (d:Doc) ON d.e WITH [d.tenant",
        "CREATE VECTOR INDEX FOR (d:Doc) ON d.e OPTIONS {} WITH [d.tenant]",
        "CREATE INDEX FOR (d:Doc) ON (d.e) WITH [d.tenant]",
        "CREATE FULLTEXT INDEX FOR (d:Doc) ON EACH [d.e] WITH [d.tenant]",
    ] {
        assert!(parse(bad).is_err(), "{bad}");
    }
    assert!(matches!(
        &single("CREATE POINT INDEX places IF NOT EXISTS FOR (p:Place) ON (p.location)")[0],
        Clause::CreateIndex { name: Some(n), kind: IndexType::Point, entity: IndexEntity::Node, labels, properties, if_not_exists: true, .. }
            if n == "places" && labels == &["Place"] && properties == &["location"]
    ));
    assert!(matches!(
        &single("CREATE POINT INDEX FOR ()-[r:ROUTE]-() ON (r.waypoint) OPTIONS {indexConfig: {}}")[0],
        Clause::CreateIndex { kind: IndexType::Point, entity: IndexEntity::Relationship, options: Some(_), .. }
    ));
    assert!(matches!(
        &single("CREATE TEXT INDEX titles IF NOT EXISTS FOR (m:Movie) ON (m.title)")[0],
        Clause::CreateIndex { name: Some(n), kind: IndexType::Text, entity: IndexEntity::Node, labels, properties, if_not_exists: true, .. }
            if n == "titles" && labels == &["Movie"] && properties == &["title"]
    ));
    assert!(matches!(
        &single("CREATE TEXT INDEX FOR ()-[r:REVIEWED]-() ON (r.summary)")[0],
        Clause::CreateIndex { kind: IndexType::Text, entity: IndexEntity::Relationship, .. }
    ));
    assert!(matches!(
        &single("CREATE LOOKUP INDEX node_labels IF NOT EXISTS FOR (n) ON EACH labels(n)")[0],
        Clause::CreateIndex { name: Some(n), kind: IndexType::Lookup, entity: IndexEntity::Node, labels, properties, if_not_exists: true, options: None, .. }
            if n == "node_labels" && labels.is_empty() && properties.is_empty()
    ));
    for q in ["CREATE LOOKUP INDEX FOR ()-[r]-() ON EACH type(r)", "CREATE LOOKUP INDEX FOR ()-[r]->() ON TYPE(r) OPTIONS {}"] {
        assert!(
            matches!(&single(q)[0], Clause::CreateIndex { kind: IndexType::Lookup, entity: IndexEntity::Relationship, .. }),
            "{q}"
        );
    }
    let c = single("CREATE FULLTEXT INDEX titles IF NOT EXISTS FOR (n:Movie|Book) ON EACH [n.title, n.tagline] OPTIONS {indexConfig: {}}");
    assert!(matches!(
        &c[0],
        Clause::CreateIndex { name: Some(n), entity: IndexEntity::Node, labels, properties, if_not_exists: true, kind: IndexType::Fulltext, options: Some(_), .. }
            if n == "titles" && labels == &["Movie", "Book"] && properties == &["title", "tagline"]
    ));
    assert!(matches!(
        &single("CREATE FULLTEXT INDEX FOR ()-[r:REVIEWED|RATED]-() ON EACH [r.summary]")[0],
        Clause::CreateIndex { kind: IndexType::Fulltext, entity: IndexEntity::Relationship, labels, .. } if labels.len() == 2
    ));
    for bad in [
        "CREATE FULLTEXT INDEX FOR (n:Movie) ON (n.title)",
        "CREATE FULLTEXT INDEX FOR (n:Movie) ON EACH n.title",
        "CREATE FULLTEXT INDEX FOR (n:Movie) ON EACH [n.title",
        "CREATE FULLTEXT INDEX ON :Movie(title)",
        "CREATE FULLTEXT INDEX FOR ()-[r]-() ON EACH [r.title]",
        "CREATE INDEX FOR (n:A|B) ON (n.title)",
        "CREATE TEXT INDEX FOR (n:A|B) ON (n.title)",
        "CREATE TEXT INDEX ON :Movie(title)",
        "CREATE LOOKUP INDEX FOR (n:Movie) ON EACH labels(n)",
        "CREATE LOOKUP INDEX FOR (n) ON labels(n)",
        "CREATE LOOKUP INDEX FOR (n) ON EACH labels(m)",
        "CREATE LOOKUP INDEX FOR (n) ON EACH type(n)",
        "CREATE LOOKUP INDEX FOR ()-[r:T]-() ON EACH type(r)",
        "CREATE LOOKUP INDEX FOR ()-[r]-() ON EACH labels(r)",
        "CREATE POINT INDEX ON :Place(location)",
        "CREATE POINT INDEX FOR (n:A|B) ON (n.location)",
        "CREATE POINT INDEX FOR ()-[r:A|B]-() ON (r.location)",
    ] {
        assert!(parse(bad).is_err(), "{bad}");
    }
    for bad in [
        "CREATE VECTOR INDEX ON :Doc(embedding)",
        "CREATE VECTOR INDEX FOR (d:Doc) ON d.a, d.b",
        "CREATE VECTOR INDEX FOR (d:Doc) ON d.a OPTIONS 3",
    ] {
        assert!(parse(bad).is_err(), "{bad}");
    }
    assert_eq!(
        single("DROP INDEX person_name IF EXISTS")[0],
        Clause::DropIndex {
            target: IndexTarget::Name("person_name".into()),
            if_exists: true
        }
    );
    assert!(matches!(
        single("DROP INDEX ON :Person(age)")[0],
        Clause::DropIndex { .. }
    ));
    assert_eq!(single("SHOW INDEXES")[0], Clause::ShowIndexes);
    assert_eq!(single("SHOW CONSTRAINTS")[0], Clause::ShowConstraints);
    assert_eq!(
        single("CREATE CONSTRAINT person_name IF NOT EXISTS FOR (p:Person) REQUIRE p.name IS UNIQUE")[0],
        Clause::CreateConstraint {
            name: Some("person_name".into()),
            entity: IndexEntity::Node,
            kind: ConstraintKind::Unique,
            label: "Person".into(),
            properties: vec!["name".into()],
            if_not_exists: true,
        }
    );
    assert!(matches!(
        &single("CREATE CONSTRAINT FOR (p:P) REQUIRE (p.a, p.b) IS NODE KEY")[0],
        Clause::CreateConstraint { name: None, kind: ConstraintKind::Key, properties, .. } if properties.len() == 2
    ));
    assert!(matches!(
        single("CREATE CONSTRAINT ON (p:P) ASSERT p.a IS NOT NULL")[0],
        Clause::CreateConstraint { kind: ConstraintKind::NotNull, .. }
    ));
    let constraint = |q: &str| match single(q).remove(0) {
        Clause::CreateConstraint { entity, kind, label, properties, .. } => (entity, kind, label, properties),
        other => panic!("{other:?}"),
    };
    let rel = IndexEntity::Relationship;
    assert_eq!(
        constraint("CREATE CONSTRAINT FOR ()-[r:KNOWS]->() REQUIRE r.since IS UNIQUE"),
        (rel, ConstraintKind::Unique, "KNOWS".into(), vec!["since".into()])
    );
    assert_eq!(constraint("CREATE CONSTRAINT FOR ()<-[r:R]-() REQUIRE (r.a, r.b) IS RELATIONSHIP KEY").1, ConstraintKind::Key);
    assert_eq!(constraint("CREATE CONSTRAINT FOR ()-[r:R]-() REQUIRE r.a IS REL UNIQUE").1, ConstraintKind::Unique);
    assert_eq!(constraint("CREATE CONSTRAINT FOR (n:N) REQUIRE n.a IS NODE UNIQUE").1, ConstraintKind::Unique);
    assert_eq!(constraint("CREATE CONSTRAINT FOR ()-[r:R]-() REQUIRE r.a IS NOT NULL").1, ConstraintKind::NotNull);
    let typed = |q: &str| match constraint(q).1 {
        ConstraintKind::Typed(t) => t.to_string(),
        other => panic!("{other:?}"),
    };
    assert_eq!(typed("CREATE CONSTRAINT FOR (n:N) REQUIRE n.a IS :: INTEGER"), "INTEGER");
    assert_eq!(typed("CREATE CONSTRAINT FOR (n:N) REQUIRE n.a :: INT | FLOAT"), "INTEGER | FLOAT");
    assert_eq!(typed("CREATE CONSTRAINT FOR (n:N) REQUIRE n.a IS TYPED ANY<STRING | LIST<STRING NOT NULL>>"), "STRING | LIST<STRING NOT NULL>");
    assert_eq!(
        typed("CREATE CONSTRAINT FOR ()-[r:R]-() REQUIRE r.a IS :: TIMESTAMP WITH TIME ZONE | LOCAL TIME | SIGNED INTEGER"),
        "INTEGER | LOCAL TIME | ZONED DATETIME"
    );
    assert_eq!(
        single("DROP CONSTRAINT c IF EXISTS")[0],
        Clause::DropConstraint { name: "c".into(), if_exists: true }
    );
    for bad in [
        "CREATE CONSTRAINT FOR (p:P) REQUIRE q.a IS UNIQUE",
        "CREATE CONSTRAINT FOR (p:P) REQUIRE p.a IS",
        "CREATE CONSTRAINT FOR (p:P) REQUIRE p.a, p.b IS UNIQUE",
        "CREATE CONSTRAINT FOR ()-[r]-() REQUIRE r.a IS UNIQUE",
        "CREATE CONSTRAINT FOR ()-[r:A|B]-() REQUIRE r.a IS UNIQUE",
        "CREATE CONSTRAINT FOR ()-[r:R]-() REQUIRE r.a IS NODE KEY",
        "CREATE CONSTRAINT FOR (p:P) REQUIRE p.a IS RELATIONSHIP KEY",
        "CREATE CONSTRAINT FOR (p:P) REQUIRE p.a IS :: INTEGER NOT NULL",
        "CREATE CONSTRAINT FOR (p:P) REQUIRE p.a IS :: LIST<INTEGER>",
        "CREATE CONSTRAINT FOR (p:P) REQUIRE p.a IS :: MAP",
    ] {
        assert!(parse(bad).is_err(), "{bad}");
    }
    assert!(matches!(
        parse("CREATE INDEX FOR (n:L) ON (m.k)"),
        Err(Error::Syntax { .. })
    ));
}

#[test]
fn union() {
    let q = parse("RETURN 1 AS x UNION ALL RETURN 2 AS x;").unwrap();
    assert_eq!(q.parts.len(), 2);
    assert!(q.union_all);
    assert!(parse("RETURN 1 AS x UNION RETURN 2 AS x UNION ALL RETURN 3 AS x").is_err());
}

#[test]
fn database_commands() {
    let db = |s: &str| match parse_statement(s).unwrap() {
        Statement::Database(c) => c,
        other => panic!("not a database command: {other:?}"),
    };
    let name = |s: &str| DbName::Name(s.into());
    assert_eq!(
        db("CREATE DATABASE movies"),
        DatabaseCommand::Create {
            name: name("movies"),
            existing: ExistingDatabase::Fail,
            options: None
        }
    );
    assert!(matches!(
        db("create or replace database `my-db` OPTIONS {storage: 'memory'} WAIT;"),
        DatabaseCommand::Create {
            name: DbName::Name(n),
            existing: ExistingDatabase::Replace,
            options: Some(Expr::Map(_))
        } if n == "my-db"
    ));
    assert!(matches!(
        db("CREATE DATABASE a.b.c IF NOT EXISTS OPTIONS $opts NOWAIT"),
        DatabaseCommand::Create {
            name: DbName::Name(n),
            existing: ExistingDatabase::Keep,
            options: Some(Expr::Param(_))
        } if n == "a.b.c"
    ));
    assert!(matches!(
        parse_statement("CREATE OR REPLACE DATABASE x IF NOT EXISTS"),
        Err(Error::Syntax { .. })
    ));
    assert_eq!(
        db("DROP DATABASE $n IF EXISTS DESTROY DATA"),
        DatabaseCommand::Drop {
            name: DbName::Param("n".into()),
            if_exists: true,
            dump: false,
        }
    );
    assert_eq!(
        db("DROP DATABASE x DUMP DATA NOWAIT"),
        DatabaseCommand::Drop { name: name("x"), if_exists: false, dump: true }
    );
    assert_eq!(
        db("ALTER DATABASE x IF EXISTS SET ACCESS READ ONLY WAIT"),
        DatabaseCommand::Alter { name: name("x"), if_exists: true, read_only: true }
    );
    assert_eq!(
        db("ALTER DATABASE x SET ACCESS READ WRITE"),
        DatabaseCommand::Alter { name: name("x"), if_exists: false, read_only: false }
    );
    assert_eq!(
        db("ALTER DATABASE x IF EXISTS SET OPTION storage 'persistent' SET OPTION cacheBytes $c WAIT"),
        DatabaseCommand::AlterOptions {
            name: name("x"),
            if_exists: true,
            options: vec![
                ("storage".into(), Expr::Literal(Value::String("persistent".into()))),
                ("cacheBytes".into(), Expr::Param("c".into())),
            ],
        }
    );
    assert_eq!(
        db("CREATE ALIAS films IF NOT EXISTS FOR DATABASE movies"),
        DatabaseCommand::CreateAlias { alias: name("films"), target: name("movies"), existing: ExistingDatabase::Keep }
    );
    assert_eq!(
        db("CREATE OR REPLACE ALIAS a.b FOR DATABASE $db"),
        DatabaseCommand::CreateAlias {
            alias: name("a.b"),
            target: DbName::Param("db".into()),
            existing: ExistingDatabase::Replace
        }
    );
    assert_eq!(
        db("ALTER ALIAS films IF EXISTS SET DATABASE TARGET other"),
        DatabaseCommand::AlterAlias { alias: name("films"), if_exists: true, target: name("other") }
    );
    assert_eq!(
        db("DROP ALIAS films IF EXISTS FOR DATABASE"),
        DatabaseCommand::DropAlias { alias: name("films"), if_exists: true }
    );
    assert_eq!(db("SHOW ALIASES FOR DATABASES"), DatabaseCommand::ShowAliases(None));
    assert_eq!(db("SHOW ALIAS films FOR DATABASE"), DatabaseCommand::ShowAliases(Some(name("films"))));
    for (q, unsupported) in [
        ("ALTER DATABASE x SET TOPOLOGY 1 PRIMARY", true),
        ("ALTER DATABASE x REMOVE OPTION txLogEnrichment", true),
        ("ALTER DATABASE x SET ACCESS READ", false),
        ("ALTER DATABASE x SET OPTION storage 'hybrid' SET ACCESS READ ONLY", true),
        ("ALTER DATABASE x SET OPTION storage 'a' SET OPTION storage 'b'", false),
        ("ALTER DATABASE x SET OPTION storage", false),
        ("CREATE ALIAS a FOR DATABASE b AT 'neo4j+s://x'", true),
        ("CREATE OR REPLACE ALIAS a IF NOT EXISTS FOR DATABASE b", false),
        ("DROP ALIAS a", false),
    ] {
        match parse_statement(q) {
            Err(Error::Unsupported(_)) if unsupported => {}
            Err(Error::Syntax { .. }) if !unsupported => {}
            other => panic!("{q}: {other:?}"),
        }
    }
    assert_eq!(
        db("SHOW DATABASES"),
        DatabaseCommand::Show(ShowDatabases::All)
    );
    assert_eq!(
        db("SHOW DATABASE;"),
        DatabaseCommand::Show(ShowDatabases::All)
    );
    assert_eq!(
        db("SHOW DATABASE x"),
        DatabaseCommand::Show(ShowDatabases::Named(name("x")))
    );
    assert_eq!(
        db("SHOW DEFAULT DATABASE"),
        DatabaseCommand::Show(ShowDatabases::Default)
    );

    assert_eq!(
        parse_statement("USE movies;").unwrap(),
        Statement::Use(name("movies"))
    );
    assert!(matches!(
        parse_statement("USE movies MATCH (n) RETURN n").unwrap(),
        Statement::Query {
            use_db: Some(_),
            ..
        }
    ));
    // A plain CREATE is still a pattern; single-database parsing rejects commands.
    assert!(matches!(
        parse_statement("CREATE (n)").unwrap(),
        Statement::Query { use_db: None, .. }
    ));
    assert!(matches!(
        parse("CREATE DATABASE x"),
        Err(Error::Unsupported(_))
    ));
    assert!(matches!(
        parse("USE x RETURN 1"),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn user_commands() {
    let user = |s: &str| match parse_statement(s).unwrap() {
        Statement::User(c) => c,
        other => panic!("not a user command: {other:?}"),
    };
    let name = |s: &str| DbName::Name(s.into());
    let lit = |s: &str| Secret::Literal(s.into());
    assert_eq!(user("SHOW USERS"), UserCommand::ShowUsers);
    assert_eq!(user("show current user;"), UserCommand::ShowCurrentUser);
    assert_eq!(user("SHOW ROLES"), UserCommand::ShowRoles);
    assert_eq!(
        user("CREATE USER alice SET PASSWORD 'secret' CHANGE NOT REQUIRED"),
        UserCommand::Create {
            name: name("alice"),
            existing: ExistingUser::Fail,
            password: lit("secret")
        }
    );
    assert_eq!(
        user("CREATE OR REPLACE USER `a.b@c` SET PLAINTEXT PASSWORD $pw SET STATUS ACTIVE"),
        UserCommand::Create {
            name: name("a.b@c"),
            existing: ExistingUser::Replace,
            password: Secret::Param("pw".into())
        }
    );
    assert_eq!(
        user("CREATE USER $u IF NOT EXISTS SET PASSWORD 'x'"),
        UserCommand::Create {
            name: DbName::Param("u".into()),
            existing: ExistingUser::Keep,
            password: lit("x")
        }
    );
    assert_eq!(
        user("ALTER USER bob IF EXISTS SET PASSWORD 'new'"),
        UserCommand::Alter {
            name: name("bob"),
            if_exists: true,
            password: Some(lit("new"))
        }
    );
    assert_eq!(
        user("ALTER USER bob SET PASSWORD CHANGE NOT REQUIRED"),
        UserCommand::Alter {
            name: name("bob"),
            if_exists: false,
            password: None
        }
    );
    assert_eq!(
        user("ALTER CURRENT USER SET PASSWORD FROM 'a' TO $b"),
        UserCommand::AlterCurrent {
            old: lit("a"),
            new: Secret::Param("b".into())
        }
    );
    assert_eq!(
        user("RENAME USER a IF EXISTS TO b"),
        UserCommand::Rename {
            from: name("a"),
            to: name("b"),
            if_exists: true
        }
    );
    assert_eq!(
        user("DROP USER a IF EXISTS"),
        UserCommand::Drop {
            name: name("a"),
            if_exists: true
        }
    );
    assert_eq!(
        user("GRANT ROLES reader, editor TO a, $b"),
        UserCommand::Grant {
            roles: vec![name("reader"), name("editor")],
            database: None,
            users: vec![name("a"), DbName::Param("b".into())]
        }
    );
    assert_eq!(
        user("REVOKE ROLE admin FROM a"),
        UserCommand::Revoke {
            roles: vec![name("admin")],
            database: None,
            users: vec![name("a")]
        }
    );
    assert_eq!(
        user("GRANT ROLE reader ON DATABASE movies.v2 TO a"),
        UserCommand::Grant { roles: vec![name("reader")], database: Some(name("movies.v2")), users: vec![name("a")] }
    );
    assert_eq!(
        user("REVOKE ROLE editor ON DATABASE $db FROM a"),
        UserCommand::Revoke {
            roles: vec![name("editor")],
            database: Some(DbName::Param("db".into())),
            users: vec![name("a")]
        }
    );
    assert_eq!(
        user("GRANT ROLE reader ON DATABASES * TO a"),
        UserCommand::Grant { roles: vec![name("reader")], database: None, users: vec![name("a")] }
    );
    for bad in ["GRANT ROLE reader ON GRAPH g TO a", "GRANT ROLE reader ON DATABASE TO a", "GRANT ROLE reader ON DATABASES g TO a"] {
        assert!(parse_statement(bad).is_err(), "{bad}");
    }
    for unsupported in [
        "CREATE USER a SET PASSWORD 'x' CHANGE REQUIRED",
        "CREATE USER a SET ENCRYPTED PASSWORD 'x'",
        "ALTER USER a SET STATUS SUSPENDED",
        "ALTER USER a SET HOME DATABASE db",
        "SHOW ROLES WITH USERS",
    ] {
        assert!(matches!(parse_statement(unsupported), Err(Error::Unsupported(_))), "{unsupported}");
    }
    for bad in [
        "CREATE USER a",
        "CREATE OR REPLACE USER a IF NOT EXISTS SET PASSWORD 'x'",
        "ALTER USER a",
        "GRANT ROLE r",
        "DROP USER a extra",
        "SHOW USERS YIELD user",
    ] {
        assert!(matches!(parse_statement(bad), Err(Error::Syntax { .. })), "{bad}");
    }
    // API tokens.
    assert_eq!(user("SHOW TOKENS"), UserCommand::ShowTokens);
    let token = |user, write, databases: &[&str], expires| UserCommand::CreateToken {
        name: name("laptop"),
        user,
        write,
        databases: databases.iter().map(|d| name(d)).collect(),
        expires,
    };
    assert_eq!(user("CREATE TOKEN laptop"), token(None, false, &[], None));
    assert_eq!(
        user("create token laptop for user ann access write on database movies, other.v2 expires in 30 days;"),
        token(Some(name("ann")), true, &["movies", "other.v2"], Some(TokenExpiry::Hours(720)))
    );
    assert_eq!(
        user("CREATE TOKEN laptop EXPIRES NEVER ON DATABASES movies ACCESS READ FOR USER $u"),
        token(Some(DbName::Param("u".into())), false, &["movies"], Some(TokenExpiry::Never))
    );
    assert_eq!(user("CREATE TOKEN laptop EXPIRES IN 1 HOUR"), token(None, false, &[], Some(TokenExpiry::Hours(1))));
    assert_eq!(
        user("DROP TOKEN `my laptop` FOR USER ann IF EXISTS"),
        UserCommand::DropToken { name: name("my laptop"), user: Some(name("ann")), if_exists: true }
    );
    for bad in [
        "CREATE TOKEN",
        "CREATE TOKEN a ACCESS ADMIN",
        "CREATE TOKEN a ACCESS READ ACCESS WRITE",
        "CREATE TOKEN a EXPIRES IN 0 DAYS",
        "CREATE TOKEN a EXPIRES IN 3651 DAYS",
        "CREATE TOKEN a EXPIRES IN 9223372036854775807 DAYS",
        "CREATE TOKEN a EXPIRES IN 5",
        "CREATE TOKEN a ON DATABASE",
        "CREATE TOKEN a FOR ann",
        "DROP TOKEN",
        "SHOW TOKENS YIELD name",
    ] {
        assert!(matches!(parse_statement(bad), Err(Error::Syntax { .. })), "{bad}");
    }
    // Patterns and database commands are unaffected.
    assert!(matches!(parse_statement("CREATE (token:Token)").unwrap(), Statement::Query { .. }));
    assert!(matches!(parse_statement("CREATE (user:User)").unwrap(), Statement::Query { .. }));
    assert!(matches!(
        parse_statement("CREATE OR REPLACE DATABASE users").unwrap(),
        Statement::Database(_)
    ));
    assert!(matches!(parse("SHOW USERS"), Err(Error::Unsupported(_))));
    // Literal passwords stay out of debug output.
    assert!(!format!("{:?}", user("CREATE USER a SET PASSWORD 'hunter2'")).contains("hunter2"));
}

#[test]
fn errors_have_offsets() {
    let err = parse("MATCH (n RETURN n").unwrap_err();
    assert!(matches!(err, Error::Syntax { offset: 9, .. }), "{err:?}");
}

#[test]
fn transaction_commands() {
    let tx = |src: &str| match parse_statement(src).unwrap() {
        Statement::Transaction(c) => c,
        other => panic!("{src}: {other:?}"),
    };
    let c = tx("SHOW TRANSACTIONS");
    assert!(!c.terminate && c.ids.is_empty() && c.tail == ShowTail::default());
    let c = tx("show transaction 'a', $b");
    assert_eq!(c.ids, vec![Expr::Literal(Value::String("a".into())), Expr::Param("b".into())]);
    let c = tx("SHOW TRANSACTIONS WHERE username = 'ann'");
    assert!(c.tail.where_.is_some() && c.tail.yields.is_none());
    let c = tx("SHOW TRANSACTIONS YIELD transactionId AS id, status ORDER BY id LIMIT 2 WHERE status = 'Idle' RETURN id");
    let y = c.tail.yields.unwrap();
    assert_eq!((y.items.len(), y.order_by.len(), y.limit.is_some(), y.where_.is_some()), (2, 1, true, true));
    assert!(c.tail.returns.is_some());
    assert!(tx("SHOW TRANSACTIONS YIELD *").tail.yields.unwrap().star);
    let c = tx("TERMINATE TRANSACTIONS 'neo4j-transaction-1' YIELD message");
    assert!(c.terminate && c.ids.len() == 1);
    assert!(matches!(parse_statement("TERMINATE TRANSACTIONS"), Err(Error::Syntax { .. })));
    assert!(matches!(parse_statement("SHOW TRANSACTIONS RETURN 1"), Err(Error::Syntax { .. })));
    assert!(matches!(parse("SHOW TRANSACTIONS"), Err(Error::Unsupported(_))));
}

#[test]
fn connection_and_lock_commands() {
    let conn = |src: &str| match parse_statement(src).unwrap() {
        Statement::Connection(c) => c,
        other => panic!("{src}: {other:?}"),
    };
    let c = conn("SHOW CONNECTIONS");
    assert!(c.action == ConnectionAction::Show && c.ids.is_empty() && c.tail == ShowTail::default());
    let c = conn("show connection 'bolt-1', $ids WHERE username = 'ann'");
    assert_eq!(c.ids.len(), 2);
    assert!(c.tail.where_.is_some());
    let c = conn("SHOW CONNECTION HISTORY YIELD connectionId, username ORDER BY connectionId LIMIT 5");
    assert!(c.action == ConnectionAction::History && c.ids.is_empty());
    let c = conn("SHOW CONNECTIONS HISTORY 'http-3'");
    assert!(c.action == ConnectionAction::History && c.ids.len() == 1);
    let c = conn("TERMINATE CONNECTION 'bolt-2' YIELD message");
    assert!(c.action == ConnectionAction::Terminate && c.ids.len() == 1);
    assert_eq!(c.name(), "TERMINATE CONNECTIONS");
    assert!(matches!(parse_statement("TERMINATE CONNECTIONS"), Err(Error::Syntax { .. })));
    assert!(matches!(parse("SHOW CONNECTIONS"), Err(Error::Unsupported(_))));

    let locks = |src: &str| match parse_statement(src).unwrap() {
        Statement::Locks(c) => c,
        other => panic!("{src}: {other:?}"),
    };
    assert!(locks("SHOW LOCKS").databases.is_empty());
    let c = locks("SHOW LOCKS 'movies' YIELD database, lockedNodes WHERE size(lockedNodes) > 0 RETURN database");
    assert_eq!(c.databases.len(), 1);
    assert!(c.tail.returns.is_some());
    assert!(matches!(parse("SHOW LOCKS"), Err(Error::Unsupported(_))));
}

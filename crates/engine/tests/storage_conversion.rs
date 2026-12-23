//! `ALTER DATABASE … SET OPTION`: converting a database to another storage kind, and
//! changing the settings of its kind.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use graphbuff::{DatabaseManager, Error, Session, StorageKind};

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "graphbuff-convert-{}-{}-{name}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(s: &mut Session, q: &str) -> Vec<String> {
    s.execute(q)
        .unwrap_or_else(|e| panic!("`{q}` failed: {e}"))
        .rows
        .iter()
        .map(|r| r.iter().map(ToString::to_string).collect::<Vec<_>>().join(", "))
        .collect()
}

fn updates(s: &mut Session, q: &str) -> usize {
    s.execute(q).unwrap_or_else(|e| panic!("`{q}` failed: {e}")).stats.system_updates
}

/// Everything a conversion must keep, as text: nodes, relationships, schema, and what
/// the indexes answer.
fn contents(s: &mut Session) -> Vec<String> {
    let mut out = Vec::new();
    for q in [
        "MATCH (n) RETURN n.key, labels(n), properties(n) ORDER BY n.key",
        "MATCH (a)-[r]->(b) RETURN a.key, type(r), properties(r), b.key ORDER BY a.key, b.key, type(r)",
        "MATCH (n {key: 6})-[r]->() RETURN ts.toJson(n.prices), ts.toJson(r.rate)",
        "SHOW INDEXES",
        "SHOW CONSTRAINTS",
        "MATCH (p:Person) WHERE p.name STARTS WITH 'A' RETURN p.key ORDER BY p.key",
        "MATCH (p:Person) WHERE p.name CONTAINS 'o' RETURN p.key ORDER BY p.key",
        "CALL db.index.fulltext.queryNodes('person_ft', 'ann') YIELD node RETURN node.key",
        "CALL db.index.vector.queryNodes('person_emb', 2, [1.0, 0.0, 0.0]) YIELD node RETURN node.key",
        "MATCH ()-[r:KNOWS]->() WHERE r.since = 2001 RETURN count(r)",
    ] {
        out.push(format!("{q}:"));
        out.extend(run(s, q));
    }
    out
}

fn fill(s: &mut Session) {
    for q in [
        "CREATE (a:Person:Admin {key: 1, name: 'Ann', born: date('1980-05-01'), tags: ['x', 'y'], score: 1.5,
                 at: datetime('2024-01-02T03:04:05+01:00'), loc: point({latitude: 50.08, longitude: 14.42}),
                 dur: duration('P1DT2H'), emb: [1.0, 0.0, 0.0]}),
                (b:Person {key: 2, name: 'Bob', emb: [0.0, 1.0, 0.0]}),
                (c {key: 3, anon: true}),
                (gone:Person {key: 99, name: 'Gone'}),
                (d:`Odd Label` {key: 4, `odd key`: 'v'}),
                (e {key: 6, prices: ts.create(range(1, 20000), [x IN range(1, 20000) | sqrt(x)], {unit: 's'})}),
                (e)-[:SENT {rate: ts.create(range(1, 3000), [x IN range(1, 3000) | sqrt(x)], {unit: 's'})}]->(c),
                (a)-[:KNOWS {since: 2001}]->(b), (b)-[:KNOWS {since: 1999}]->(a),
                (a)-[:`HAS ODD`]->(c), (c)-[:SELF]->(c), (gone)-[:KNOWS]->(a)",
        // Ids with gaps: the copy gives them out anew.
        "MATCH (g {key: 99}) DETACH DELETE g",
        "CREATE INDEX person_name FOR (n:Person) ON (n.name)",
        "CREATE INDEX FOR ()-[r:KNOWS]-() ON (r.since)",
        "CREATE INDEX pair FOR (n:Person) ON (n.name, n.key)",
        "CREATE TEXT INDEX person_name_text FOR (n:Person) ON (n.name)",
        "CREATE POINT INDEX person_loc FOR (n:Person) ON (n.loc)",
        "CREATE VECTOR INDEX person_emb FOR (n:Person) ON n.emb
         OPTIONS {indexConfig: {`vector.dimensions`: 3, `vector.similarity_function`: 'cosine'}}",
        "CREATE FULLTEXT INDEX person_ft FOR (n:Person|Admin) ON EACH [n.name]",
        "CREATE CONSTRAINT person_key FOR (n:Person) REQUIRE n.key IS UNIQUE",
        "CREATE CONSTRAINT FOR (n:Admin) REQUIRE n.name IS NOT NULL",
        "CREATE CONSTRAINT FOR (n:Person) REQUIRE n.score IS :: FLOAT",
        "CREATE CONSTRAINT FOR ()-[r:KNOWS]-() REQUIRE r.since IS :: INTEGER",
    ] {
        run(s, q);
    }
}

fn storage_of(mgr: &DatabaseManager, name: &str) -> StorageKind {
    mgr.databases().into_iter().find(|d| d.name == name).unwrap().storage
}

#[test]
fn hybrid_to_persistent_and_back() {
    let dir = TempDir::new("roundtrip");
    let db_dir = dir.0.join("databases").join("g");
    let before;
    {
        let mgr = DatabaseManager::open(&dir.0).unwrap();
        let mut s = mgr.session();
        run(&mut s, "CREATE DATABASE g OPTIONS {storage: 'hybrid'}");
        run(&mut s, "USE g");
        fill(&mut s);
        before = contents(&mut s);
        run(&mut s, "ALTER DATABASE g SET ACCESS READ ONLY");

        assert_eq!(updates(&mut s, "ALTER DATABASE g SET OPTION storage 'persistent'"), 1);
        assert!(matches!(storage_of(&mgr, "g"), StorageKind::Persistent { .. }));
        assert!(db_dir.join("meta").is_file() && !db_dir.join("graph.snapshot").exists());
        assert_eq!(contents(&mut s), before);
        assert_eq!(run(&mut s, "SHOW DATABASE g")[0].split(", ").nth(6), Some("\"read-only\""), "access is kept");
        match s.execute("CREATE (:N)") {
            Err(Error::Forbidden(_)) => {}
            other => panic!("still read-only: {other:?}"),
        }
        assert_eq!(updates(&mut s, "ALTER DATABASE g SET OPTION storage 'persistent'"), 0, "nothing to do");
        run(&mut s, "ALTER DATABASE g SET ACCESS READ WRITE");
    }
    // Restarted, it opens as persistent, takes writes and enforces its constraints.
    {
        let mgr = DatabaseManager::open(&dir.0).unwrap();
        let mut s = mgr.session();
        run(&mut s, "USE g");
        assert!(matches!(storage_of(&mgr, "g"), StorageKind::Persistent { .. }));
        assert_eq!(contents(&mut s), before);
        assert!(s.execute("CREATE (:Person {key: 1})").is_err(), "unique constraint");
        run(&mut s, "CREATE (:Person {key: 5, name: 'Al'})");
        run(&mut s, "MATCH (n {key: 5}) DELETE n");

        // Settings of the same kind: reopened, not copied.
        assert_eq!(updates(&mut s, "ALTER DATABASE g SET OPTION cacheBytes 1048576 SET OPTION sync 'os'"), 1);
        match storage_of(&mgr, "g") {
            StorageKind::Persistent { cache_bytes, sync, .. } => {
                assert_eq!((cache_bytes, sync), (1 << 20, graphbuff::SyncPolicy::OsBuffered));
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(contents(&mut s), before);

        assert_eq!(updates(&mut s, "ALTER DATABASE g SET OPTION storage 'hybrid'"), 1);
        assert!(matches!(storage_of(&mgr, "g"), StorageKind::Hybrid { .. }));
        assert!(db_dir.join("graph.snapshot").is_file() && !db_dir.join("meta").exists());
        assert_eq!(contents(&mut s), before);
    }
    let mgr = DatabaseManager::open(&dir.0).unwrap();
    let mut s = mgr.session();
    run(&mut s, "USE g");
    assert!(matches!(storage_of(&mgr, "g"), StorageKind::Hybrid { .. }));
    assert_eq!(contents(&mut s), before);
    let catalog = fs::read_to_string(dir.0.join("catalog")).unwrap();
    assert!(catalog.contains("database g hybrid"), "{catalog}");
}

#[test]
fn memory_and_default_databases_become_durable() {
    let dir = TempDir::new("memory");
    {
        let mgr = DatabaseManager::open(&dir.0).unwrap();
        let mut s = mgr.session();
        run(&mut s, "CREATE DATABASE m OPTIONS {storage: 'memory'}");
        run(&mut s, "USE m CREATE (:N {v: 1})-[:R]->(:N {v: 2})");
        run(&mut s, "ALTER DATABASE m SET OPTION storage 'persistent'");
        run(&mut s, "CREATE (:Root {v: 0})");
        run(&mut s, "ALTER DATABASE graphbuff SET OPTION storage 'persistent' SET OPTION cacheBytes 2097152");
        assert_eq!(run(&mut s, "MATCH (n:Root) RETURN n.v"), ["0"]);
    }
    let mgr = DatabaseManager::open(&dir.0).unwrap();
    let mut s = mgr.session();
    assert_eq!(run(&mut s, "USE m MATCH (a)-[:R]->(b) RETURN a.v, b.v"), ["1, 2"]);
    match storage_of(&mgr, "graphbuff") {
        StorageKind::Persistent { cache_bytes, .. } => assert_eq!(cache_bytes, 2 << 20),
        other => panic!("{other:?}"),
    }
    assert_eq!(run(&mut s, "MATCH (n:Root) RETURN n.v"), ["0"]);
}

#[test]
fn refused_conversions() {
    let dir = TempDir::new("refused");
    let mgr = DatabaseManager::open(&dir.0).unwrap();
    let mut s = mgr.session();
    run(&mut s, "CREATE DATABASE h OPTIONS {storage: 'hybrid'}");
    for (q, needle) in [
        ("ALTER DATABASE h SET OPTION storage 'memory'", "memory"),
        ("ALTER DATABASE h SET OPTION storage 'tape'", "unknown storage"),
        ("ALTER DATABASE h SET OPTION colour 'red'", "unknown database option"),
        ("ALTER DATABASE h SET OPTION cacheBytes 1024", "only applies to persistent"),
        ("ALTER DATABASE h SET OPTION storage 'persistent' SET OPTION sync 'never'", "sync"),
        ("ALTER DATABASE nope SET OPTION storage 'persistent'", "does not exist"),
        ("ALTER DATABASE system SET OPTION storage 'persistent'", "system"),
    ] {
        match s.execute(q) {
            Err(e) => assert!(e.to_string().contains(needle), "`{q}`: {e}"),
            Ok(_) => panic!("`{q}` should fail"),
        }
    }
    assert!(matches!(storage_of(&mgr, "h"), StorageKind::Hybrid { .. }));
    assert_eq!(updates(&mut s, "ALTER DATABASE nope IF EXISTS SET OPTION storage 'persistent'"), 0);
    // A temporary directory of a failed attempt is not left behind.
    let leftovers: Vec<_> = fs::read_dir(dir.0.join("databases"))
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with('.'))
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");

    // Without a data directory there is nowhere to convert to.
    let mem = DatabaseManager::in_memory();
    let mut s = mem.session();
    run(&mut s, "CREATE (:N)");
    assert!(s.execute("ALTER DATABASE graphbuff SET OPTION storage 'hybrid'").is_err());
    assert_eq!(run(&mut s, "MATCH (n) RETURN count(n)"), ["1"]);
}

/// A transaction open when the conversion starts commits first and is in the copy; the
/// database refuses writes until it is converted.
#[test]
fn conversion_waits_for_an_open_transaction() {
    let dir = TempDir::new("waits");
    let mgr = DatabaseManager::open(&dir.0).unwrap();
    let mut s = mgr.session();
    run(&mut s, "CREATE DATABASE g OPTIONS {storage: 'hybrid'}");
    run(&mut s, "USE g CREATE (:N {v: 1})");
    std::thread::scope(|scope| {
        let db = mgr.database("g").unwrap();
        let mut tx = db.begin().unwrap();
        tx.execute("CREATE (:N {v: 2})").unwrap();
        let converting = scope.spawn(|| mgr.session().execute("ALTER DATABASE g SET OPTION storage 'persistent'"));
        std::thread::sleep(Duration::from_millis(300));
        assert!(!converting.is_finished(), "the conversion waits for the transaction");
        assert!(db.is_read_only(), "writes are refused while the database is converted");
        tx.commit().unwrap();
        drop(db);
        assert_eq!(converting.join().unwrap().unwrap().stats.system_updates, 1);
    });
    assert!(matches!(storage_of(&mgr, "g"), StorageKind::Persistent { .. }));
    assert_eq!(run(&mut s, "USE g MATCH (n:N) RETURN n.v ORDER BY n.v"), ["1", "2"]);
    run(&mut s, "USE g CREATE (:N {v: 3})");
}

use super::*;

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!(
            "graphbuff-dense-{}-{name}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&d);
        Dir(d)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn none() -> BTreeMap<String, Value> {
    BTreeMap::new()
}

fn props_of(g: &dyn GraphStore, label: &str) -> Vec<(u64, BTreeMap<String, Value>)> {
    g.nodes_with_label(label)
        .map(|n| {
            let n = n.unwrap();
            (n.0, g.node_properties(n).unwrap())
        })
        .collect()
}

#[test]
fn snapshots_keep_reading_their_commit() {
    let dir = Dir::new("snapshots");
    // A tiny cache, so snapshot reads also go through evictions and disk reads.
    let mut g = PersistentGraph::open(PersistentOptions::new(&dir.0).cache_bytes(16 * 8192)).unwrap();
    g.create_index(IndexDef::node("ix", "N", "i")).unwrap();
    g.begin().unwrap();
    let mut ids = Vec::new();
    for i in 0..3000 {
        let mut p = none();
        p.insert("i".into(), Value::Int(i));
        p.insert("pad".into(), Value::string("x".repeat(50)));
        ids.push(g.create_node(&["N".into()], p).unwrap());
    }
    for w in ids.windows(2) {
        g.create_relationship(w[0], w[1], "NEXT", none()).unwrap();
    }
    g.commit().unwrap();
    let first = g.snapshot().unwrap();
    let before = props_of(&*first, "N");
    let degree = first.degree(ids[10], Direction::Both, &[]).unwrap();

    // Changes in an open transaction are invisible to a snapshot taken meanwhile.
    g.begin().unwrap();
    for &n in ids.iter().step_by(3) {
        g.set_node_property(n, "i", Value::Int(-1)).unwrap();
    }
    g.delete_node(ids[10], true).unwrap();
    let during = g.snapshot().unwrap();
    assert_eq!(props_of(&*during, "N"), before);
    g.commit().unwrap();
    let second = g.snapshot().unwrap();
    let after = props_of(&*second, "N");
    assert_ne!(after, before);
    assert_eq!(after.len(), 2999);

    // Two more commits, one rolled back.
    g.begin().unwrap();
    for &n in &ids[100..200] {
        g.add_label(n, "M").unwrap();
    }
    g.commit().unwrap();
    g.begin().unwrap();
    g.set_node_property(ids[0], "i", Value::Int(77)).unwrap();
    g.rollback();

    for s in [&first, &during] {
        assert_eq!(props_of(&**s, "N"), before);
        assert_eq!(s.node_count(), 3000);
        assert_eq!(s.degree(ids[10], Direction::Both, &[]).unwrap(), degree);
        assert_eq!(s.index_seek("N", "i", &Value::Int(9)).unwrap(), Some(vec![ids[9]]));
        assert_eq!(s.label_count("M"), 0);
    }
    assert_eq!(props_of(&*second, "N"), after);
    assert_eq!(second.index_seek("N", "i", &Value::Int(9)).unwrap(), Some(vec![]));
    assert_eq!(g.label_count("M"), 100);

    assert!(g.lock_pager().history_pages() > 0);
    drop((first, during, second));
    assert_eq!(g.lock_pager().history_pages(), 0);
}

#[test]
fn snapshots_read_concurrently_while_the_store_commits() {
    let dir = Dir::new("concurrent");
    // A small cache, so readers miss, load and evict pages while others hit.
    let mut g = PersistentGraph::open(PersistentOptions::new(&dir.0).cache_bytes(32 * 8192)).unwrap();
    g.create_index(IndexDef::node("ix", "N", "i")).unwrap();
    g.begin().unwrap();
    let mut ids = Vec::new();
    for i in 0..2000 {
        let mut p = none();
        p.insert("i".into(), Value::Int(i));
        p.insert("pad".into(), Value::string("x".repeat(40)));
        ids.push(g.create_node(&["N".into()], p).unwrap());
    }
    for (i, &n) in ids.iter().enumerate() {
        g.create_relationship(n, ids[(i * 7 + 1) % ids.len()], "R", none()).unwrap();
    }
    g.commit().unwrap();
    let snap = g.snapshot().unwrap();
    let expected = props_of(&*snap, "N");
    let degrees: Vec<usize> = ids.iter().map(|&n| snap.degree(n, Direction::Both, &[]).unwrap()).collect();

    std::thread::scope(|sc| {
        let readers: Vec<_> = (0..4)
            .map(|t| {
                let s = snap.clone();
                let (expected, degrees, ids) = (&expected, &degrees, &ids);
                sc.spawn(move || {
                    for round in 0..3 {
                        assert_eq!(&props_of(&*s, "N"), expected, "reader {t}, round {round}");
                        for (k, &n) in ids.iter().enumerate().skip(t).step_by(4) {
                            assert_eq!(s.degree(n, Direction::Both, &[]).unwrap(), degrees[k]);
                            let i = Value::Int(k as i64);
                            assert_eq!(s.index_seek("N", "i", &i).unwrap(), Some(vec![n]));
                        }
                    }
                })
            })
            .collect();
        // The store keeps committing changes the snapshot must not see.
        for (k, &n) in ids.iter().enumerate().step_by(5) {
            g.begin().unwrap();
            g.set_node_property(n, "i", Value::Int(-(k as i64))).unwrap();
            g.create_relationship(n, ids[0], "R", none()).unwrap();
            g.commit().unwrap();
        }
        for r in readers {
            r.join().unwrap();
        }
    });

    assert_eq!(props_of(&*snap, "N"), expected);
    assert_eq!(g.node_property(ids[5], "i").unwrap(), Some(Value::Int(-5)));
    {
        let p = g.lock_pager();
        assert!(p.cached_pages() <= p.capacity(), "{} > {}", p.cached_pages(), p.capacity());
    }
    drop(snap);
    assert_eq!(g.lock_pager().history_pages(), 0);
}

fn is_dense(g: &PersistentGraph, n: NodeId) -> bool {
    g.reader(|r| Ok(r.node(n)?.unwrap().dense)).unwrap()
}

fn group_count(g: &PersistentGraph, n: NodeId) -> usize {
    g.reader(|r| {
        let rec = r.node(n)?.unwrap();
        Ok(r.groups(&rec)?.len())
    })
    .unwrap()
}

fn degrees(g: &PersistentGraph, n: NodeId, types: &[String]) -> [usize; 3] {
    [Direction::Outgoing, Direction::Incoming, Direction::Both]
        .map(|d| g.degree(n, d, types).unwrap())
}

fn sorted_expand(g: &PersistentGraph, n: NodeId, d: Direction, types: &[String]) -> Vec<(u64, u64)> {
    let mut v: Vec<_> = g
        .expand_all(n, d, types)
        .unwrap()
        .iter()
        .map(|e| (e.rel.0, e.other.0))
        .collect();
    v.sort();
    v
}

/// A hub with 6 `A` out, 3 `B` in and 2 `A` self-loops, plus a leaf per relationship.
fn hub(g: &mut PersistentGraph) -> NodeId {
    let h = g.create_node(&["Hub".into()], none()).unwrap();
    for i in 0..9 {
        let leaf = g.create_node(&[], none()).unwrap();
        if i < 6 {
            g.create_relationship(h, leaf, "A", none()).unwrap();
        } else {
            g.create_relationship(leaf, h, "B", none()).unwrap();
        }
    }
    g.create_relationship(h, h, "A", none()).unwrap();
    g.create_relationship(h, h, "A", none()).unwrap();
    h
}

#[test]
fn node_turns_dense_past_the_threshold() {
    let dir = Dir::new("threshold");
    let mut g = PersistentGraph::open(PersistentOptions::new(&dir.0).dense_threshold(4)).unwrap();
    let h = g.create_node(&[], none()).unwrap();
    let mut sparse = None;
    for i in 0..5 {
        let leaf = g.create_node(&[], none()).unwrap();
        g.create_relationship(h, leaf, if i % 2 == 0 { "A" } else { "B" }, none())
            .unwrap();
        if i == 3 {
            assert!(!is_dense(&g, h), "4 relationships: still sparse");
            sparse = Some(sorted_expand(&g, h, Direction::Both, &[]));
        }
    }
    assert!(is_dense(&g, h), "5 relationships: dense");
    assert_eq!(group_count(&g, h), 2);
    let all = sorted_expand(&g, h, Direction::Both, &[]);
    assert_eq!(all.len(), 5);
    assert!(sparse.unwrap().iter().all(|e| all.contains(e)));
    assert_eq!(degrees(&g, h, &["A".into()]), [3, 0, 3]);
    assert_eq!(degrees(&g, h, &["B".into()]), [2, 0, 2]);
    assert_eq!(degrees(&g, h, &[]), [5, 0, 5]);
    // Creation order is kept within a group.
    let a: Vec<u64> = g
        .expand_all(h, Direction::Outgoing, &["A".into()])
        .unwrap()
        .iter()
        .map(|e| e.rel.0)
        .collect();
    assert_eq!(a, vec![0, 2, 4]);
}

#[test]
fn dense_degrees_count_self_loops_once_for_both() {
    let dir = Dir::new("loops");
    let mut g = PersistentGraph::open(PersistentOptions::new(&dir.0).dense_threshold(3)).unwrap();
    let h = hub(&mut g);
    assert!(is_dense(&g, h));
    assert_eq!(degrees(&g, h, &[]), [8, 5, 11]);
    assert_eq!(degrees(&g, h, &["A".into()]), [8, 2, 8]);
    assert_eq!(degrees(&g, h, &["B".into()]), [0, 3, 3]);
    assert_eq!(degrees(&g, h, &["A".into(), "B".into()]), [8, 5, 11]);
    for d in [Direction::Outgoing, Direction::Incoming, Direction::Both] {
        assert_eq!(sorted_expand(&g, h, d, &[]).len(), g.degree(h, d, &[]).unwrap());
    }
}

#[test]
fn emptied_groups_are_freed_and_reused() {
    let dir = Dir::new("groups");
    let mut g = PersistentGraph::open(PersistentOptions::new(&dir.0).dense_threshold(0)).unwrap();
    let h = hub(&mut g);
    assert_eq!(group_count(&g, h), 2);
    let b: Vec<RelId> = g
        .expand_all(h, Direction::Incoming, &["B".into()])
        .unwrap()
        .iter()
        .map(|e| e.rel)
        .collect();
    for r in b {
        g.delete_relationship(r).unwrap();
    }
    assert_eq!(group_count(&g, h), 1, "group B is gone");
    let next = g.meta.groups.next;
    let leaf = g.create_node(&[], none()).unwrap();
    g.create_relationship(leaf, h, "C", none()).unwrap();
    assert_eq!(group_count(&g, h), 2);
    // Deleting the B relationships freed four groups (the hub's and each leaf's, as
    // every node is dense here); both new C groups reuse freed records.
    assert_ne!(g.meta.groups.free, 0);
    assert_eq!(g.meta.groups.next, next);

    // Detaching the hub frees all of its groups and leaves the leaves consistent.
    g.delete_node(h, true).unwrap();
    assert_eq!(g.relationship_count(), 0);
    for n in g.all_nodes().map(Result::unwrap).collect::<Vec<_>>() {
        assert_eq!(degrees(&g, n, &[]), [0, 0, 0]);
        assert_eq!(group_count(&g, n), 0);
    }
}

#[test]
fn densifying_rolls_back_exactly() {
    let dir = Dir::new("rollback");
    let mut g = PersistentGraph::open(PersistentOptions::new(&dir.0).dense_threshold(8)).unwrap();
    let h = g.create_node(&[], none()).unwrap();
    for _ in 0..8 {
        let leaf = g.create_node(&[], none()).unwrap();
        g.create_relationship(h, leaf, "A", none()).unwrap();
    }
    let before = sorted_expand(&g, h, Direction::Both, &[]);
    let meta = g.meta.clone();

    g.begin().unwrap();
    let leaf = g.create_node(&[], none()).unwrap();
    g.create_relationship(leaf, h, "B", none()).unwrap();
    assert!(is_dense(&g, h));
    g.rollback();

    assert!(!is_dense(&g, h));
    assert_eq!(g.meta, meta);
    assert_eq!(sorted_expand(&g, h, Direction::Both, &[]), before);
    assert_eq!(degrees(&g, h, &[]), [8, 0, 8]);
}

#[test]
fn dense_nodes_survive_a_crash() {
    let dir = Dir::new("crash");
    let opts = PersistentOptions::new(&dir.0).dense_threshold(3);
    let (h, expected) = {
        let mut g = PersistentGraph::open(opts.clone()).unwrap();
        let h = hub(&mut g);
        let e = sorted_expand(&g, h, Direction::Both, &[]);
        g.abandon();
        (h, e)
    };
    let g = PersistentGraph::open(opts).unwrap();
    assert!(is_dense(&g, h));
    assert_eq!(sorted_expand(&g, h, Direction::Both, &[]), expected);
    assert_eq!(degrees(&g, h, &[]), [8, 5, 11]);
}

fn props(k: &str, v: Value) -> BTreeMap<String, Value> {
    BTreeMap::from([(k.to_string(), v)])
}

fn unique(name: &str, label: &str, prop: &str) -> ConstraintDef {
    ConstraintDef {
        name: name.into(),
        entity: IndexEntity::Node,
        kind: crate::ConstraintKind::Unique,
        label: label.into(),
        properties: vec![prop.into()],
    }
}

#[test]
fn constraints_are_durable_and_transactional() {
    let dir = Dir::new("constraints");
    {
        let mut g = PersistentGraph::open(PersistentOptions::new(&dir.0)).unwrap();
        g.create_constraint(unique("a", "P", "x")).unwrap();
        assert!(g.create_constraint(unique("a", "P", "y")).is_err(), "name taken");
        assert!(g.create_constraint(unique("b", "P", "x")).is_err(), "equivalent");
        g.begin().unwrap();
        g.create_constraint(unique("b", "P", "y")).unwrap();
        assert!(g.drop_constraint("a").unwrap());
        g.rollback();
        assert_eq!(g.constraints(), vec![unique("a", "P", "x")]);
        g.create_constraint(unique("c", "Q", "z")).unwrap();
        g.abandon(); // no checkpoint: the log alone must restore them
    }
    {
        let mut g = PersistentGraph::open(PersistentOptions::new(&dir.0)).unwrap();
        assert_eq!(g.constraints(), vec![unique("a", "P", "x"), unique("c", "Q", "z")]);
        assert!(g.drop_constraint("c").unwrap());
        assert!(!g.drop_constraint("c").unwrap());
    } // closing checkpoints
    let g = PersistentGraph::open(PersistentOptions::new(&dir.0)).unwrap();
    assert_eq!(g.constraints(), vec![unique("a", "P", "x")]);
}

#[test]
fn relationship_and_composite_indexes_survive_reopening() {
    let dir = Dir::new("rel-composite-index");
    let xy = ["x".to_string(), "y".to_string()];
    let w = ["w".to_string()];
    let long = "z".repeat(5000);
    let (a, r);
    {
        let mut g = PersistentGraph::open(PersistentOptions::new(&dir.0)).unwrap();
        a = g.create_node(&["P".into()], props("x", Value::Int(1))).unwrap();
        g.set_node_property(a, "y", Value::string(long.clone())).unwrap();
        let b = g.create_node(&["P".into()], props("x", Value::Int(1))).unwrap();
        r = g.create_relationship(a, b, "R", props("w", Value::Int(5))).unwrap();
        g.create_index(IndexDef::relationship("r_w", "R", "w")).unwrap();
        g.create_index(IndexDef {
            name: "p_xy".into(),
            entity: IndexEntity::Node,
            label: "P".into(),
            properties: xy.to_vec(),
            extra_labels: Vec::new(),
            kind: Default::default(),
            embedding_model: None,
        })
        .unwrap();
        g.create_relationship(b, a, "R", props("w", Value::Int(6))).unwrap();
        g.checkpoint().unwrap();
        g.set_relationship_property(r, "w", Value::Int(7)).unwrap(); // in the log only
    }
    let g = PersistentGraph::open(PersistentOptions::new(&dir.0)).unwrap();
    assert_eq!(g.indexes().len(), 2);
    let rel = |v: i64| {
        g.schema_index_seek(IndexEntity::Relationship, "R", &w, &[Value::Int(v)]).unwrap().unwrap()
    };
    assert!(rel(5).is_empty());
    assert_eq!(rel(7), vec![r.0]);
    let range = ValueRange::Between {
        lower: Bound::Included(Value::Int(6)),
        upper: Bound::Unbounded,
    };
    let found = g.schema_index_range(IndexEntity::Relationship, "R", "w", &range).unwrap().unwrap();
    assert_eq!(found.len(), 2);
    let pair = |y: Value| {
        g.schema_index_seek(IndexEntity::Node, "P", &xy, &[Value::Int(1), y]).unwrap().unwrap()
    };
    assert_eq!(pair(Value::string(long.clone())), vec![a.0]);
    assert!(pair(Value::string(format!("{long}!"))).is_empty());
    assert_eq!(
        g.schema_index_stats(IndexEntity::Node, "P", &xy),
        Some(IndexStats { entries: 1, distinct: 1 })
    );
}

#[test]
fn rejects_an_older_format() {
    let dir = Dir::new("older-format");
    {
        let mut g = PersistentGraph::open(PersistentOptions::new(&dir.0)).unwrap();
        g.create_node(&[], none()).unwrap();
    } // closing checkpoints
    let meta_path = dir.0.join(META_FILE);
    let mut bytes = fs::read(&meta_path).unwrap();
    bytes[..8].copy_from_slice(b"GBMETA11");
    fs::write(&meta_path, &bytes).unwrap();
    let e = PersistentGraph::open(PersistentOptions::new(&dir.0)).expect_err("rejected");
    assert!(e.to_string().contains("no longer supported"), "{e}");

    bytes[..8].copy_from_slice(META_MAGIC);
    fs::write(&meta_path, &bytes).unwrap();
    fs::write(dir.0.join(WAL_FILE), b"GBPWALv9").unwrap();
    let e = PersistentGraph::open(PersistentOptions::new(&dir.0)).expect_err("rejected");
    assert!(e.to_string().contains("no longer supported"), "{e}");
}

#[test]
fn string_and_number_keys_sort_like_their_values() {
    let long = "m".repeat(KEY_STRING_PREFIX + 10);
    let mut all: Vec<String> = ["", "a", "a\u{0}", "a\u{0}b", "ab", "b", "\u{0}"]
        .iter()
        .map(|w| w.to_string())
        .collect();
    all.push(long.clone());
    all.push(format!("{long}z"));
    all.push("m".repeat(KEY_STRING_PREFIX));
    for a in &all {
        for b in &all {
            let (ka, kb) = (sort_key(&Value::from(a.as_str())), sort_key(&Value::from(b.as_str())));
            // Keys never contradict the string order (cut strings may tie).
            if a < b {
                assert!(ka <= kb, "{a:?} < {b:?}");
            }
        }
    }
    for (x, y) in [(-1.5, -1.0), (-1.0, 0.0), (0.0, 1e-9), (1.0, 2.0), (2.0, f64::INFINITY)] {
        assert!(sortable_f64(x) < sortable_f64(y), "{x} < {y}");
    }
}

/// Creates `n` padded `:N` nodes in one transaction.
fn create_padded(g: &mut PersistentGraph, n: i64) -> Result<()> {
    g.begin()?;
    let created = (0..n).try_for_each(|i| {
        let mut p = none();
        p.insert("i".into(), Value::Int(i));
        p.insert("pad".into(), Value::string("x".repeat(200)));
        g.create_node(&["N".into()], p).map(|_| ())
    });
    match created {
        Ok(()) => g.commit(),
        Err(e) => {
            g.rollback();
            Err(e)
        }
    }
}

#[test]
fn transaction_size_cap() {
    let dir = Dir::new("txcap");
    // 16-page cache, 64-page (512 KiB) cap.
    let opts = PersistentOptions::new(&dir.0).cache_bytes(0).max_transaction_bytes(64 * 8192);
    let mut g = PersistentGraph::open(opts.clone()).unwrap();
    g.create_index(IndexDef::node("ix", "N", "i")).unwrap();
    create_padded(&mut g, 100).unwrap();

    // About 250 bytes a node: 5000 nodes need far more than 64 pages.
    let err = create_padded(&mut g, 5000).unwrap_err();
    assert!(matches!(err, Error::TransactionTooLarge(_)), "{err}");
    assert!(err.to_string().contains("64 pages"), "{err}");
    // Rolled back exactly, and the cache is back within its capacity.
    assert_eq!(g.node_count(), 100);
    assert_eq!(g.index_seek("N", "i", &Value::Int(99)).unwrap().map(|v| v.len()), Some(1));
    {
        let p = g.pager_mut();
        assert!(p.cached_pages() <= p.capacity(), "{} > {}", p.cached_pages(), p.capacity());
    }
    // A write outside an explicit transaction is a transaction of its own, capped too.
    let big = Value::list((0..100_000).map(Value::Int).collect());
    let ids: Vec<NodeId> = g.nodes_with_label("N").map(|n| n.unwrap()).collect();
    let err = g.set_node_property(ids[0], "big", big).unwrap_err();
    assert!(matches!(err, Error::TransactionTooLarge(_)), "{err}");
    assert_eq!(g.node_property(ids[0], "big").unwrap(), None);

    // Smaller transactions are fine, and so is the same work in a store without a cap.
    for _ in 0..10 {
        create_padded(&mut g, 500).unwrap();
    }
    assert_eq!(g.node_count(), 5100);
    drop(g);
    let mut g = PersistentGraph::open(opts.max_transaction_bytes(0)).unwrap();
    assert_eq!(g.node_count(), 5100);
    create_padded(&mut g, 5000).unwrap();
    assert_eq!(g.node_count(), 10_100);
}

#[test]
fn labels_and_properties_read_from_small_and_large_blobs() {
    let dir = Dir::new("blobs");
    let mut g = PersistentGraph::open(PersistentOptions::new(&dir.0)).unwrap();
    // One blob fits a block, the others span two and many.
    let labels: Vec<String> = ["A", "B", "C"].map(String::from).to_vec();
    let mut ids = Vec::new();
    for len in [1, 150, 5000] {
        let mut p = props("s", Value::string("x".repeat(len)));
        p.insert("i".into(), Value::Int(len as i64));
        ids.push(g.create_node(&labels, p.clone()).unwrap());
        let r = g.create_relationship(ids[0], *ids.last().unwrap(), "T", p).unwrap();
        assert_eq!(g.relationship_property(r, "s").unwrap(), Some(Value::string("x".repeat(len))));
        assert_eq!(g.relationship_properties(r).unwrap().len(), 2);
    }
    let bare = g.create_node(&[], none()).unwrap();
    for (&n, len) in ids.iter().zip([1, 150, 5000]) {
        assert_eq!(g.node_labels(n).unwrap(), labels);
        assert!(g.node_has_label(n, "B").unwrap());
        assert!(!g.node_has_label(n, "Z").unwrap());
        assert_eq!(g.node_property(n, "i").unwrap(), Some(Value::Int(len)));
        assert_eq!(g.node_property(n, "s").unwrap(), Some(Value::string("x".repeat(len as usize))));
        assert_eq!(g.node_property(n, "none").unwrap(), None);
        assert_eq!(g.node_properties(n).unwrap().len(), 2);
    }
    assert!(g.node_labels(bare).unwrap().is_empty());
    assert!(!g.node_has_label(bare, "A").unwrap());
    assert_eq!(g.node_property(bare, "i").unwrap(), None);
}

#[test]
fn a_page_read_on_a_miss_is_not_cached_after_a_newer_image_was_written() {
    let dir = Dir::new("missed");
    // 32 pages: a reader's miss waits beside the cache until 4 have been read.
    let mut g = PersistentGraph::open(PersistentOptions::new(&dir.0).cache_bytes(32 * 8192)).unwrap();
    g.begin().unwrap();
    let mut ids = Vec::new();
    for i in 0..3000 {
        ids.push(g.create_node(&[], props("pad", Value::string(format!("{i:0>200}")))).unwrap());
    }
    g.commit().unwrap();
    g.lock_pager().flush_all().unwrap();
    let n = ids[0];
    let (page, _) = locate(NODES, n.0, NODE_REC);
    // Push the node's page out of the cache.
    let blob_pages = (0..200u64).map(|p| PageKey { file: BLOBS, page: p });
    for k in blob_pages.clone().take(64) {
        g.lock_pager().read(k, |_| ()).unwrap();
    }

    // A snapshot reader misses the page and keeps its image to cache later.
    let snap = g.persistent_snapshot();
    PageReader::new(&g.pager, Some(snap.at)).read(page, |_| ()).unwrap();
    assert!(!g.pager.missed.lock().unwrap().is_empty());

    // The store changes the page, writes it to its file and evicts it.
    let m = g.create_node(&[], none()).unwrap();
    g.create_relationship(n, m, "R", none()).unwrap();
    g.lock_pager().flush_all().unwrap();
    for k in blob_pages.skip(64).take(64) {
        g.lock_pager().read(k, |_| ()).unwrap();
    }

    // Caching the reader's older image now would bring back the page as it was.
    g.pager.cache_missed(&mut g.lock_pager()).unwrap();
    assert_eq!(g.degree(n, Direction::Outgoing, &[]).unwrap(), 1);
    assert_eq!(snap.degree(n, Direction::Outgoing, &[]).unwrap(), 0);
}

/// An export read from the relationship records equals one read by walking every node's
/// lists: on the store and on a snapshot, with deleted relationships and nodes, self-loops,
/// dense nodes, and with few and many types.
#[test]
fn csr_from_relationship_records_matches_the_walk() {
    for types in [2usize, 6] {
        let dir = Dir::new(&format!("csr-records-{types}"));
        let mut g = PersistentGraph::open(PersistentOptions::new(&dir.0).cache_bytes(16 * 8192).dense_threshold(8))
            .unwrap();
        let mut rng = crate::rng::SplitMix64::new(0xC5A + types as u64);
        let mut below = |n: usize| (rng.next_u64() % n as u64) as usize;
        let names: Vec<String> = (0..types).map(|t| format!("T{t}")).collect();
        g.begin().unwrap();
        let nodes: Vec<NodeId> = (0..300).map(|_| g.create_node(&[], none()).unwrap()).collect();
        let mut rels = Vec::new();
        for k in 0..3000 {
            // Node 0 is dense; every tenth relationship is a self-loop.
            let a = if k % 7 == 0 { nodes[0] } else { nodes[below(nodes.len())] };
            let b = if k % 10 == 0 { a } else { nodes[below(nodes.len())] };
            rels.push(g.create_relationship(a, b, &names[below(types)], none()).unwrap());
        }
        g.commit().unwrap();
        g.begin().unwrap();
        for r in rels.iter().step_by(5) {
            g.delete_relationship(*r).unwrap();
        }
        for n in nodes.iter().skip(1).step_by(37) {
            g.delete_node(*n, true).unwrap();
        }
        g.commit().unwrap();
        let snap = g.snapshot().unwrap();
        // Later writes stay out of the snapshot's export.
        g.begin().unwrap();
        g.create_relationship(nodes[2], nodes[3], "T0", none()).unwrap();
        g.commit().unwrap();
        for store in [&g as &dyn GraphStore, &*snap] {
            let fast = crate::Csr::build(store).unwrap();
            let walked = crate::Csr::build_from(store, None).unwrap();
            assert!(store.relationship_records().is_some());
            assert_eq!(fast, walked, "{types} types");
            assert_eq!(fast.relationship_count(), store.relationship_count());
        }
        assert_ne!(crate::Csr::build(&g).unwrap(), crate::Csr::build(&*snap).unwrap());
    }
}

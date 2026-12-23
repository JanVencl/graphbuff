//! Points added to stored series ([`GraphStore::append_series`]) and removed from them
//! ([`GraphStore::delete_series_range`]) in all storage modes.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use graphbuff::{
    Appended, BoxedStore, Entity, Error, GraphStore, HybridGraph, HybridOptions, MemoryGraph,
    NodeId, PersistentGraph, PersistentOptions, RelId, Series, SeriesBuilder, SyncPolicy, Tz,
    Value,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let dir =
            std::env::temp_dir().join(format!("graphbuff-append-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        TempDir(dir)
    }

    fn hybrid(&self) -> HybridGraph {
        let options = HybridOptions::new(&self.0)
            .sync(SyncPolicy::OsBuffered)
            .checkpoint_after_bytes(0);
        HybridGraph::open(options).unwrap()
    }

    fn persistent(&self) -> PersistentGraph {
        // A tiny cache, so that pages are written and read again.
        let options = PersistentOptions::new(&self.0)
            .sync(SyncPolicy::OsBuffered)
            .cache_bytes(20 * 8192);
        PersistentGraph::open(options.checkpoint_after_bytes(1 << 20)).unwrap()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }

    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

/// A series with columns `names`, in which `value` gives the values at each of `times`.
fn series(
    names: &[&str],
    times: impl IntoIterator<Item = i64>,
    mut value: impl FnMut(i64) -> f64,
) -> Arc<Series> {
    let mut b = SeriesBuilder::new(names.iter().copied()).unwrap();
    for t in times {
        let values: Vec<f64> = names.iter().map(|_| value(t)).collect();
        b.push(t, &values).unwrap();
    }
    Arc::new(b.finish().unwrap())
}

fn stores(dir: &TempDir) -> Vec<BoxedStore> {
    let sub = |name: &str| dir.0.join(name);
    vec![
        Box::new(MemoryGraph::new()),
        Box::new(HybridGraph::open(HybridOptions::new(sub("h"))).unwrap()),
        Box::new(PersistentGraph::open(PersistentOptions::new(sub("p"))).unwrap()),
    ]
}

fn property(g: &dyn GraphStore, entity: Entity, key: &str) -> Option<Value> {
    match entity {
        Entity::Node(id) => g.node_property(id, key).unwrap(),
        Entity::Relationship(id) => g.relationship_property(id, key).unwrap(),
    }
}

fn set(g: &mut dyn GraphStore, entity: Entity, key: &str, value: Value) -> graphbuff::Result<()> {
    match entity {
        Entity::Node(id) => g.set_node_property(id, key, value),
        Entity::Relationship(id) => g.set_relationship_property(id, key, value),
    }
}

#[test]
fn creates_extends_and_corrects() {
    let dir = TempDir::new("basic");
    for mut g in stores(&dir) {
        let a = g.create_node(&["A".into()], BTreeMap::new()).unwrap();
        let r = g.create_relationship(a, a, "R", BTreeMap::new()).unwrap();
        for entity in [Entity::Node(a), Entity::Relationship(r)] {
            g.append_series(entity, "s", &series(&["x"], 0..3, |t| t as f64))
                .unwrap();
            let before = g.snapshot().unwrap();
            // A later point, a new value at the time of another, and a gap that hides none.
            g.append_series(entity, "s", &series(&["x"], [5], |_| 5.0))
                .unwrap();
            g.append_series(entity, "s", &series(&["x"], [1], |_| 9.0))
                .unwrap();
            g.append_series(entity, "s", &series(&["x"], [2], |_| f64::NAN))
                .unwrap();
            let want = |t: i64| if t == 1 { 9.0 } else { t as f64 };
            assert_eq!(
                property(&*g, entity, "s"),
                Some(series(&["x"], [0, 1, 2, 5], want).into())
            );
            // A snapshot keeps the series that it was taken with.
            assert_eq!(
                property(&*before, entity, "s"),
                Some(series(&["x"], 0..3, |t| t as f64).into())
            );
            // A new column.
            g.append_series(entity, "s", &series(&["y"], [6], |_| 1.0))
                .unwrap();
            let Some(Value::Series(s)) = property(&*g, entity, "s") else {
                panic!()
            };
            assert_eq!((s.names().len(), s.len()), (2, 5));
            assert!(s.get(0).unwrap().value(1).is_nan() && s.get(4).unwrap().value(0).is_nan());
        }
    }
}

#[test]
fn failures_change_nothing() {
    let dir = TempDir::new("failures");
    for mut g in stores(&dir) {
        let props = BTreeMap::from([("i".to_string(), Value::Int(1))]);
        let a = g.create_node(&[], props).unwrap();
        let one = series(&["x"], [1], |_| 1.0);
        let e = g.append_series(Entity::Node(a), "i", &one).unwrap_err();
        assert!(matches!(e, Error::Type(_)), "{e}");
        assert_eq!(
            e.to_string(),
            format!("TypeError: property `i` of node {a} is not a SERIES but INTEGER")
        );
        assert_eq!(g.node_property(a, "i").unwrap(), Some(Value::Int(1)));
        assert!(
            g.append_series(Entity::Node(NodeId(77)), "s", &one)
                .is_err()
        );
        assert!(
            g.append_series(Entity::Relationship(RelId(0)), "s", &one)
                .is_err()
        );

        let zoned = |zone| {
            let mut b = SeriesBuilder::new(["x"]).unwrap().zone(Tz::find(zone));
            b.push(0, &[0.0]).unwrap();
            Arc::new(b.finish().unwrap())
        };
        g.append_series(Entity::Node(a), "z", &zoned("Europe/Prague"))
            .unwrap();
        assert!(
            g.append_series(Entity::Node(a), "z", &zoned("Asia/Tokyo"))
                .is_err()
        );
        g.append_series(Entity::Node(a), "z", &one).unwrap();
        let Some(Value::Series(s)) = g.node_property(a, "z").unwrap() else {
            panic!()
        };
        assert_eq!((s.len(), s.zone()), (2, Tz::find("Europe/Prague")));
    }
}

#[test]
fn removes_a_range() {
    let dir = TempDir::new("range");
    for mut g in stores(&dir) {
        let a = g.create_node(&[], BTreeMap::new()).unwrap();
        let r = g.create_relationship(a, a, "R", BTreeMap::new()).unwrap();
        for entity in [Entity::Node(a), Entity::Relationship(r)] {
            let mut cut = |key: &str, from, to| g.delete_series_range(entity, key, from, to);
            assert_eq!(cut("s", None, None).unwrap(), 0);
            g.append_series(entity, "s", &series(&["x", "y"], 0..10, |t| t as f64))
                .unwrap();
            let before = g.snapshot().unwrap();
            let mut cut = |from, to| g.delete_series_range(entity, "s", from, to).unwrap();
            assert_eq!(cut(Some(3), Some(5)), 2);
            assert_eq!((cut(Some(3), Some(5)), cut(Some(7), Some(2))), (0, 0));
            assert_eq!((cut(None, Some(1)), cut(Some(9), None)), (1, 1));
            let want = series(&["x", "y"], [1, 2, 5, 6, 7, 8], |t| t as f64);
            assert_eq!(property(&*g, entity, "s"), Some(want.into()));
            // The columns stay when all points go.
            assert_eq!(g.delete_series_range(entity, "s", None, None).unwrap(), 6);
            let none = series(&["x", "y"], [], |_| 0.0);
            assert_eq!(property(&*g, entity, "s"), Some(none.into()));
            let all = series(&["x", "y"], 0..10, |t| t as f64);
            assert_eq!(property(&*before, entity, "s"), Some(all.into()));

            set(&mut *g, entity, "i", Value::Int(1)).unwrap();
            let e = g.delete_series_range(entity, "i", None, None).unwrap_err();
            assert!(e.to_string().contains("is not a SERIES but INTEGER"), "{e}");
        }
        for gone in [Entity::Node(NodeId(77)), Entity::Relationship(RelId(77))] {
            assert_eq!(g.delete_series_range(gone, "s", None, None).unwrap(), 0);
        }
    }
}

/// What listens to property writes hears of an append as it does of a SET.
#[test]
fn is_reported_as_a_change() {
    let dir = TempDir::new("changes");
    for mut g in stores(&dir) {
        let a = g.create_node(&[], BTreeMap::new()).unwrap();
        let r = g.create_relationship(a, a, "R", BTreeMap::new()).unwrap();
        g.take_changes();
        g.begin().unwrap();
        for entity in [Entity::Node(a), Entity::Relationship(r)] {
            g.append_series(entity, "s", &series(&["x"], [1], |_| 1.0))
                .unwrap();
        }
        let pending = g.pending_changes();
        assert_eq!((pending.nodes, pending.rels), (vec![a.0], vec![r.0]));
        g.commit().unwrap();
        let changes = g.take_changes();
        assert!(!changes.changes_structure());
        assert_eq!((changes.nodes, changes.rels), (vec![a.0], vec![r.0]));
        // The same of a removal, if there was something to remove.
        for (from, changed) in [(5, 0), (1, 1)] {
            for entity in [Entity::Node(a), Entity::Relationship(r)] {
                g.delete_series_range(entity, "s", Some(from), None)
                    .unwrap();
            }
            let changes = g.take_changes();
            assert_eq!(
                (changes.nodes.len(), changes.rels.len()),
                (changed, changed)
            );
        }
        assert!(g.property_keys().contains(&"s".to_string()));
    }
}

/// The log of an append has the new points only, however long the series is.
#[test]
fn hybrid_logs_the_new_points() {
    let dir = TempDir::new("log");
    let mut g = dir.hybrid();
    let mut costs = Vec::new();
    for points in [1_000, 100_000] {
        let a = g.create_node(&[], BTreeMap::new()).unwrap();
        g.set_node_property(
            a,
            "s",
            series(&["x", "y"], 0..points, |t| t as f64 / 7.0).into(),
        )
        .unwrap();
        for added in [1, 100] {
            let before = g.wal_size();
            let new = series(&["x", "y"], points + added..points + 2 * added, |t| {
                t as f64 / 7.0
            });
            g.append_series(Entity::Node(a), "s", &new).unwrap();
            costs.push(g.wal_size() - before);
        }
        let before = g.wal_size();
        g.delete_series_range(Entity::Node(a), "s", Some(100), Some(points / 2))
            .unwrap();
        assert!(g.wal_size() - before < 80);
        // Nothing to remove, nothing to log.
        let before = g.wal_size();
        g.delete_series_range(Entity::Node(a), "s", Some(100), Some(points / 2))
            .unwrap();
        assert_eq!(g.wal_size(), before);
    }
    // The values differ, and with them what they compress to.
    assert!(costs[0] < 150 && costs[2] < 150, "{costs:?}");
    assert!(costs[1] < 1000 && costs[3] < 1000, "{costs:?}");
}

/// A crash that leaves any part of the last record brings back the state before it.
#[test]
fn hybrid_log_cut_at_every_byte() {
    let dir = TempDir::new("cut");
    let (n, sizes, states);
    {
        let mut g = dir.hybrid();
        n = g.create_node(&[], BTreeMap::new()).unwrap();
        g.append_series(Entity::Node(n), "s", &series(&["x"], 0..5, |t| t as f64))
            .unwrap();
        let (mut at, mut values) = (vec![g.wal_size()], vec![g.node_property(n, "s").unwrap()]);
        // One append, a removal, then a transaction of several.
        g.append_series(Entity::Node(n), "s", &series(&["x"], 5..9, |t| t as f64))
            .unwrap();
        at.push(g.wal_size());
        values.push(g.node_property(n, "s").unwrap());
        g.delete_series_range(Entity::Node(n), "s", Some(1), Some(3))
            .unwrap();
        at.push(g.wal_size());
        values.push(g.node_property(n, "s").unwrap());
        g.begin().unwrap();
        for t in [20, 3] {
            g.append_series(Entity::Node(n), "s", &series(&["x"], [t], |_| -1.0))
                .unwrap();
            g.delete_series_range(Entity::Node(n), "s", None, Some(1))
                .unwrap();
            g.delete_series_range(Entity::Node(n), "s", Some(t + 1), None)
                .unwrap();
        }
        g.commit().unwrap();
        at.push(g.wal_size());
        values.push(g.node_property(n, "s").unwrap());
        (sizes, states) = (at, values);
    }
    let wal = dir.0.join("graph.wal");
    let whole = fs::read(&wal).unwrap();
    for cut in sizes[0]..=sizes[3] {
        fs::write(&wal, &whole[..cut as usize]).unwrap();
        let g = dir.hybrid();
        let commits = sizes.iter().rposition(|&s| s <= cut).unwrap();
        assert_eq!(
            g.node_property(n, "s").unwrap(),
            states[commits],
            "cut at byte {cut}"
        );
        assert_eq!(g.wal_size(), sizes[commits]);
    }
}

/// A store as an older version left it opens, and is then in the new format.
#[test]
fn hybrid_opens_the_format_before() {
    let dir = TempDir::new("format-9");
    let n;
    {
        let mut g = dir.hybrid();
        n = g.create_node(&[], BTreeMap::new()).unwrap();
        g.checkpoint().unwrap();
        g.set_node_property(n, "i", Value::Int(1)).unwrap();
    }
    let patch = |file: &str, magic: &[u8; 8]| {
        let mut bytes = fs::read(dir.0.join(file)).unwrap();
        bytes[..8].copy_from_slice(magic);
        if file == "graph.snapshot" {
            // Its checksum covers the magic.
            let end = bytes.len() - 4;
            let crc = crc32(&bytes[..end]);
            bytes[end..].copy_from_slice(&crc.to_le_bytes());
        }
        fs::write(dir.0.join(file), bytes).unwrap();
    };
    let magic = |file: &str| fs::read(dir.0.join(file)).unwrap()[..8].to_vec();
    patch("graph.snapshot", b"GBSNAPv9");
    patch("graph.wal", b"GBWAL_v9");
    // A torn record at the end is cut off as usual.
    let mut torn = fs::read(dir.0.join("graph.wal")).unwrap();
    torn.extend_from_slice(&[9, 0, 0, 0, 1]);
    fs::write(dir.0.join("graph.wal"), torn).unwrap();
    {
        let mut g = dir.hybrid();
        assert_eq!(g.node_property(n, "i").unwrap(), Some(Value::Int(1)));
        assert_eq!(
            (magic("graph.wal"), magic("graph.snapshot")),
            (b"GBWAL_10".to_vec(), b"GBSNAPv9".to_vec())
        );
        g.append_series(Entity::Node(n), "s", &series(&["x"], [1], |_| 1.0))
            .unwrap();
    }
    {
        let mut g = dir.hybrid();
        assert!(g.node_property(n, "s").unwrap().is_some());
        g.checkpoint().unwrap();
        assert_eq!(magic("graph.snapshot"), b"GBSNAP10");
    }
    // A format to come, and one no longer read.
    for (magic, says) in [(b"GBWAL_11", "newer"), (b"GBWAL_v8", "older")] {
        patch("graph.wal", magic);
        let e = HybridGraph::open(HybridOptions::new(&dir.0))
            .unwrap_err()
            .to_string();
        assert!(e.contains(says), "{e}");
    }
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// What a property holds, in the plainest form.
#[derive(Clone, Debug, PartialEq)]
enum Plain {
    Int(i64),
    /// Columns, and per time a value in each.
    Series(Vec<String>, BTreeMap<i64, Vec<Option<f64>>>),
}

impl Plain {
    fn of(value: &Value) -> Plain {
        match value {
            Value::Int(i) => Plain::Int(*i),
            Value::Series(s) => {
                assert_eq!(s.points().count(), s.len());
                let point = |p: graphbuff::SeriesPoint<'_>| {
                    (
                        p.time(),
                        p.values().map(|v| (!v.is_nan()).then_some(v)).collect(),
                    )
                };
                Plain::Series(
                    s.names().iter().map(|n| n.to_string()).collect(),
                    s.points().map(point).collect(),
                )
            }
            other => panic!("{other:?}"),
        }
    }

    fn append(old: Option<&Plain>, points: &Plain) -> Option<Plain> {
        let Plain::Series(new_names, new) = points else {
            panic!()
        };
        let (mut names, mut all) = match old {
            None => return Some(points.clone()),
            Some(Plain::Int(_)) => return None,
            Some(Plain::Series(names, all)) => (names.clone(), all.clone()),
        };
        names.extend(
            new_names
                .iter()
                .filter(|n| !names.contains(n))
                .cloned()
                .collect::<Vec<_>>(),
        );
        all.values_mut().for_each(|v| v.resize(names.len(), None));
        for (time, values) in new {
            let at = all.entry(*time).or_insert_with(|| vec![None; names.len()]);
            for (name, value) in new_names.iter().zip(values) {
                let place = names.iter().position(|n| n == name).unwrap();
                at[place] = value.or(at[place]);
            }
        }
        Some(Plain::Series(names, all))
    }
}

/// The properties of each entity, by its number in the list of entities.
type Model = BTreeMap<(usize, String), Plain>;

/// Random appends, sets, removals, deletions, rollbacks, crashes and checkpoints: all stores
/// hold what a plain model does.
fn random(seed: u64, rounds: usize) {
    let dir = TempDir::new(&format!("random-{seed}"));
    let (hybrid, persistent) = (TempDir(dir.0.join("h")), TempDir(dir.0.join("p")));
    let rng = &mut Rng(seed);
    let mut memory = MemoryGraph::new();
    let mut hybrid_store = hybrid.hybrid();
    let mut persistent_store = persistent.persistent();
    let mut entities: Vec<(Entity, bool)> = Vec::new();
    let mut model = Model::new();
    const KEYS: [&str; 3] = ["s", "t", "i"];
    const NAMES: [&[&str]; 4] = [&["a"], &["a", "b"], &["b", "a"], &["c"]];

    for round in 0..rounds {
        let mut stores: [&mut dyn GraphStore; 3] =
            [&mut memory, &mut hybrid_store, &mut persistent_store];
        let saved = (entities.clone(), model.clone());
        let snapshots: Vec<_> = stores.iter().map(|g| g.snapshot().unwrap()).collect();
        stores.iter_mut().for_each(|g| g.begin().unwrap());
        for _ in 0..1 + rng.below(6) {
            if entities.len() < 4 || rng.chance(3) {
                let ids: Vec<NodeId> = stores
                    .iter_mut()
                    .map(|g| g.create_node(&["N".into()], BTreeMap::new()).unwrap())
                    .collect();
                assert!(ids.iter().all(|id| *id == ids[0]));
                let rels: Vec<RelId> = stores
                    .iter_mut()
                    .map(|g| {
                        g.create_relationship(ids[0], ids[0], "R", BTreeMap::new())
                            .unwrap()
                    })
                    .collect();
                assert!(rels.iter().all(|id| *id == rels[0]));
                entities.push((Entity::Node(ids[0]), true));
                entities.push((Entity::Relationship(rels[0]), true));
            }
            let e = rng.below(entities.len() as u64) as usize;
            let (entity, live) = entities[e];
            let key = KEYS[rng.below(3) as usize];
            let place = (e, key.to_string());
            match rng.below(100) {
                0..15 => {
                    // Mostly a part, now and then all.
                    let times: Vec<i64> = match model.get(&place) {
                        Some(Plain::Series(_, all)) => all.keys().copied().collect(),
                        _ => vec![0],
                    };
                    let mut end = || {
                        let at = rng.below(times.len() as u64 + 1) as usize;
                        let time = times.get(at).copied().unwrap_or(1 << 40);
                        rng.chance(85).then_some(time)
                    };
                    let (from, to) = (end(), end());
                    let ranges = from.zip(to).is_none_or(|(from, to)| from < to);
                    let mut removed = Some(0);
                    match model.get_mut(&place) {
                        Some(Plain::Series(_, all)) => {
                            let before = all.len();
                            let (from, to) = (from.unwrap_or(i64::MIN), to.unwrap_or(i64::MAX));
                            all.retain(|t, _| !ranges || *t < from || *t >= to);
                            removed = Some(before - all.len());
                        }
                        Some(Plain::Int(_)) => removed = None,
                        None => {}
                    }
                    for g in &mut stores {
                        let done = g.delete_series_range(entity, key, from, to);
                        assert_eq!(done.ok(), removed, "{from:?} {to:?}");
                    }
                }
                15..70 => {
                    let last = match model.get(&place) {
                        Some(Plain::Series(_, all)) => all.last_key_value().map_or(0, |(t, _)| *t),
                        _ => 0,
                    };
                    // Mostly later points; else from anywhere before.
                    let from = if rng.chance(70) {
                        last + 1
                    } else {
                        rng.below(last as u64 + 2) as i64
                    };
                    let count = [1, 1, 1, 10, 200, 1500, 3000][rng.below(7) as usize];
                    let step = 1 + rng.below(3) as i64;
                    // Values that compress, and some that do not.
                    let noisy = rng.chance(30);
                    let points = series(
                        NAMES[rng.below(4) as usize],
                        (0..count).map(|i| from + i * step),
                        |_| match rng.below(10) {
                            0 => f64::NAN,
                            _ if noisy => rng.below(u64::MAX) as f64 / 3.0,
                            _ => rng.below(50) as f64,
                        },
                    );
                    let new = Plain::append(
                        model.get(&place),
                        &Plain::of(&Value::Series(points.clone())),
                    );
                    let mut want = Appended::default();
                    for t in points.times() {
                        match model.get(&place) {
                            Some(Plain::Series(_, all)) if all.contains_key(&t) => {
                                want.replaced += 1
                            }
                            _ => want.added += 1,
                        }
                    }
                    let want = (live && new.is_some()).then_some(want);
                    for g in &mut stores {
                        assert_eq!(g.append_series(entity, key, &points).ok(), want);
                    }
                    if let Some(new) = new.filter(|_| live) {
                        model.insert(place, new);
                    }
                }
                70..80 => {
                    let from = rng.below(100) as i64;
                    let value = match rng.below(3) {
                        0 => Value::Int(from),
                        1 => Value::Null,
                        _ => {
                            series(&["a"], from..from + rng.below(4000) as i64, |t| t as f64).into()
                        }
                    };
                    for g in &mut stores {
                        assert_eq!(set(*g, entity, key, value.clone()).is_ok(), live);
                    }
                    if live && value.is_null() {
                        model.remove(&place);
                    } else if live {
                        model.insert(place, Plain::of(&value));
                    }
                }
                80..90 => {
                    // Copies a series to another property, or sets it to itself.
                    let to = KEYS[rng.below(3) as usize];
                    if let Some(value) = model.get(&place).cloned().filter(|_| live) {
                        for g in &mut stores {
                            let v = property(*g, entity, key).unwrap();
                            set(*g, entity, to, v).unwrap();
                        }
                        model.insert((e, to.to_string()), value);
                    }
                }
                90..95 => {
                    for g in &mut stores {
                        let done = match entity {
                            Entity::Node(id) => g.delete_node(id, true).unwrap(),
                            Entity::Relationship(id) => g.delete_relationship(id).unwrap(),
                        };
                        assert_eq!(done, live);
                    }
                    let gone: Vec<usize> = match entity {
                        // Its relationship is the next entity.
                        Entity::Node(_) => vec![e, e + 1],
                        Entity::Relationship(_) => vec![e],
                    };
                    gone.iter().for_each(|&g| entities[g].1 = false);
                    model.retain(|(of, _), _| !gone.contains(of));
                }
                _ => {
                    for g in &mut stores {
                        if let (Entity::Node(id), true) = (entity, live) {
                            let label = format!("L{}", round % 3);
                            g.add_label(id, &label).unwrap();
                        }
                    }
                }
            }
        }
        if rng.chance(25) {
            stores.iter_mut().for_each(|g| g.rollback());
            (entities, model) = saved.clone();
        } else {
            stores.iter_mut().for_each(|g| g.commit().unwrap());
        }
        if round % 4 == 0 {
            for g in &snapshots {
                compare(&**g, &saved.0, &saved.1);
            }
        }
        drop(snapshots);
        match rng.below(12) {
            0 => hybrid_store.checkpoint().unwrap(),
            1 => persistent_store.checkpoint().unwrap(),
            2 => {
                drop(hybrid_store);
                hybrid_store = hybrid.hybrid();
            }
            3 => {
                persistent_store.abandon(); // a crash
                persistent_store = persistent.persistent();
            }
            4 => {
                drop(persistent_store);
                persistent_store = persistent.persistent();
            }
            _ => {}
        }
        compare(&memory, &entities, &model);
        compare(&hybrid_store, &entities, &model);
        compare(&persistent_store, &entities, &model);
        if round % 10 == 0 {
            let report = persistent_store.check().unwrap();
            assert!(
                report.is_consistent() && report.warnings.is_empty(),
                "{report}"
            );
        }
    }
}

fn compare(g: &dyn GraphStore, entities: &[(Entity, bool)], model: &Model) {
    for (e, (entity, live)) in entities.iter().enumerate() {
        let props = match *entity {
            Entity::Node(id) => g.node_properties(id).unwrap(),
            Entity::Relationship(id) => g.relationship_properties(id).unwrap(),
        };
        assert!(*live || props.is_empty());
        let props: BTreeMap<_, _> = props
            .iter()
            .map(|(k, v)| ((e, k.clone()), Plain::of(v)))
            .collect();
        let want: BTreeMap<_, _> = model
            .range((e, String::new())..(e + 1, String::new()))
            .collect();
        assert!(props.iter().eq(want), "{} {entity:?}", g.describe());
        for ((_, key), value) in &props {
            assert!(property(g, *entity, key).is_some());
            let Plain::Series(names, all) = value else {
                assert!(g.series_range(*entity, key, None, None).is_err());
                continue;
            };
            let times: Vec<i64> = all.keys().copied().collect();
            let Some(&last) = times.last() else { continue };
            let (a, b) = (times[times.len() / 3], times[times.len() / 2]);
            for (from, to) in [
                (None, Some(a)),
                (Some(a), Some(b + 1)),
                (Some(b), Some(b)),
                (Some(last), None),
                (Some(last + 1), None),
            ] {
                let part = g.series_range(*entity, key, from, to).unwrap().unwrap();
                let within = |t: i64| from.is_none_or(|f| t >= f) && to.is_none_or(|e| t < e);
                let want = all.iter().filter(|(t, _)| within(**t));
                let want =
                    Plain::Series(names.clone(), want.map(|(t, v)| (*t, v.clone())).collect());
                assert!(Plain::of(&Value::Series(part)) == want, "{from:?} {to:?}");
            }
        }
    }
}

#[test]
fn random_changes_match_a_plain_model() {
    std::thread::scope(|scope| {
        for seed in 1..=4 {
            scope.spawn(move || random(seed * 7919, 120));
        }
    });
}

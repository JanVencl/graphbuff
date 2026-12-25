use super::*;
use crate::SeriesBuilder;
use crate::codec::frame;

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let d =
            std::env::temp_dir().join(format!("graphbuff-series-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        Dir(d)
    }

    fn open(&self) -> PersistentGraph {
        PersistentGraph::open(PersistentOptions::new(&self.0).checkpoint_after_bytes(0)).unwrap()
    }

    fn copy(&self, name: &str) -> Dir {
        let to = Dir::new(name);
        fs::create_dir_all(&to.0).unwrap();
        for name in files() {
            if self.0.join(name).exists() {
                fs::copy(self.0.join(name), to.0.join(name)).unwrap();
            }
        }
        to
    }

    fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap_or_default()
    }

    fn write(&self, name: &str, bytes: &[u8]) {
        fs::write(self.0.join(name), bytes).unwrap();
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn files() -> impl Iterator<Item = &'static str> {
    FILE_NAMES.into_iter().chain([META_FILE, WAL_FILE])
}

/// Values that hardly compress: about 8 bytes each.
fn noise(t: i64) -> f64 {
    let x = (t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (x ^ (x >> 29)) as f64 / 7.0
}

fn series(times: impl IntoIterator<Item = i64>, value: impl Fn(i64) -> f64) -> Arc<Series> {
    let mut b = SeriesBuilder::new(["v"]).unwrap();
    for t in times {
        b.push(t, &[value(t)]).unwrap();
    }
    Arc::new(b.finish().unwrap())
}

fn node(g: &mut PersistentGraph) -> NodeId {
    let props = BTreeMap::from([("name".to_string(), Value::string("n"))]);
    g.create_node(&["N".into()], props).unwrap()
}

fn append(g: &mut PersistentGraph, n: NodeId, points: &Arc<Series>) {
    g.append_series(Entity::Node(n), "s", points).unwrap();
}

fn whole(g: &dyn GraphStore, n: NodeId) -> Series {
    match g.node_property(n, "s").unwrap() {
        Some(Value::Series(s)) => (*s).clone(),
        other => panic!("{other:?}"),
    }
}

fn long(g: &PersistentGraph, n: NodeId) -> LongSeries {
    let k = g.meta.keys.get("s").unwrap();
    let stored = g.reader(|r| {
        let rec = r.node(n)?.unwrap();
        r.stored_node_property(&rec, k)
    });
    match stored.unwrap() {
        Some(Stored::Long(s)) => *s,
        other => panic!("{other:?}"),
    }
}

fn pages(g: &PersistentGraph, s: &LongSeries) -> Vec<PageRef> {
    g.reader(|r| r.series_pages(s, None, None)).unwrap()
}

#[track_caller]
fn consistent(g: &PersistentGraph) {
    let r = g.check().unwrap();
    assert!(r.is_consistent() && r.warnings.is_empty(), "{r}");
}

/// Runs `f` and gives the number of bytes it logs.
fn logged(g: &mut PersistentGraph, f: impl FnOnce(&mut PersistentGraph)) -> u64 {
    let before = g.wal_size();
    f(g);
    g.wal_size() - before
}

#[test]
fn an_append_costs_the_same_at_any_length() {
    let dir = Dir::new("cost");
    let mut g = dir.open();
    for len in [1_000, 20_000, 300_000] {
        let n = node(&mut g);
        g.set_node_property(n, "s", series(0..len, noise).into())
            .unwrap();
        let mut most = 0;
        for i in 0..200 {
            most = most.max(logged(&mut g, |g| append(g, n, &series([len + i], noise))));
        }
        // At most the blob, the tail, a new tail, and a leaf of the tree.
        assert!(most < 5 * PAGE_SIZE as u64, "{most} bytes at {len} points");
        let one = logged(&mut g, |g| append(g, n, &series([len + 200], noise)));
        assert!(one < 3 * PAGE_SIZE as u64, "{one} bytes at {len} points");
        // A late point changes the page it falls into.
        let late = logged(&mut g, |g| append(g, n, &series([len / 2], |_| 1.0)));
        assert!(late < 5 * PAGE_SIZE as u64, "{late} bytes at {len} points");
        // Another property does not touch the series.
        let other = logged(&mut g, |g| {
            g.set_node_property(n, "name", Value::Int(1)).unwrap()
        });
        assert!(
            other < 2 * PAGE_SIZE as u64,
            "{other} bytes at {len} points"
        );
        let want = series(0..=len + 200, |t| if t == len / 2 { 1.0 } else { noise(t) });
        assert_eq!(whole(&g, n), *want);
    }
    consistent(&g);
}

/// Reads touch only the pages they need: the others can be damaged.
#[test]
fn reads_touch_only_their_pages() {
    let dir = Dir::new("ranges");
    let mut g = dir.open();
    let all = series((0..60_000).map(|t| t * 10), noise);
    let n = node(&mut g);
    g.set_node_property(n, "s", all.clone().into()).unwrap();
    let s = long(&g, n);
    assert!(matches!(s.closed, Closed::Tree(_)));
    let pages = pages(&g, &s);
    let range = |g: &PersistentGraph, from, to| g.series_range(Entity::Node(n), "s", from, to);
    let edges = pages.iter().flat_map(|p| [p.first, p.last]).step_by(7);
    let edges = edges
        .chain([-5, 0, 599_990, 600_000])
        .flat_map(|t| [t - 1, t, t + 1]);
    for from in edges {
        for to in [from - 3, from + 1, from + 900, from + 30_000] {
            let got = range(&g, Some(from), Some(to)).unwrap().unwrap();
            assert_eq!(
                *got,
                all.slice(all.range(Some(from), Some(to))),
                "{from}..{to}"
            );
        }
        assert_eq!(
            *range(&g, None, Some(from)).unwrap().unwrap(),
            all.slice(all.range(None, Some(from)))
        );
        assert_eq!(
            *range(&g, Some(from), None).unwrap().unwrap(),
            all.slice(all.range(Some(from), None))
        );
    }
    assert_eq!(range(&g, None, None).unwrap().unwrap(), all);
    assert!(
        g.series_range(Entity::Node(n), "none", None, None)
            .unwrap()
            .is_none()
    );
    assert!(g.series_range(Entity::Node(n), "name", None, None).is_err());

    drop(g);
    let hurt = pages[pages.len() / 2];
    let mut bytes = dir.read("series.db");
    bytes[hurt.page as usize * PAGE_SIZE + 5000] ^= 1;
    dir.write("series.db", &bytes);
    let mut g = dir.open();
    assert_eq!(
        g.node_property(n, "name").unwrap(),
        Some(Value::string("n"))
    );
    assert!(
        range(&g, Some(hurt.last + 1), None).is_ok() && range(&g, None, Some(hurt.first)).is_ok()
    );
    append(&mut g, n, &series([1_000_000], noise));
    g.add_label(n, "M").unwrap();
    for e in [
        g.node_property(n, "s").unwrap_err(),
        range(&g, Some(hurt.first), Some(hurt.first + 1)).unwrap_err(),
        g.append_series(Entity::Node(n), "s", &series([hurt.first], noise))
            .unwrap_err(),
    ] {
        assert!(e.to_string().contains("damaged"), "{e}");
    }
    // The damage does not keep the series from being replaced.
    g.set_node_property(n, "s", all.clone().into()).unwrap();
    assert_eq!(whole(&g, n), *all);
    consistent(&g);
}

#[test]
fn check_names_the_damaged_property() {
    let dir = Dir::new("damage");
    let mut g = dir.open();
    let _ = node(&mut g);
    let n = node(&mut g);
    let r = g.create_relationship(n, n, "R", BTreeMap::new()).unwrap();
    append(&mut g, n, &series(0..5000, noise));
    g.append_series(Entity::Relationship(r), "t", &series(0..5000, noise))
        .unwrap();
    let pages = pages(&g, &long(&g, n));
    drop(g);
    let good = dir.read("series.db");
    let report = |page: u64, change: &dyn Fn(&mut [u8])| {
        let mut bytes = good.clone();
        change(&mut bytes[page as usize * PAGE_SIZE..][..PAGE_SIZE]);
        dir.write("series.db", &bytes);
        let g = dir.open();
        let r = g.check().unwrap();
        g.abandon();
        assert!(!r.is_consistent());
        r.errors.join("\n")
    };
    let page = pages[1].page;
    for at in [0, 4, 6, 9, HEADER, 4000] {
        let e = report(page, &|b| b[at] ^= 0x10);
        assert!(e.contains(&format!("node {n}, property `s`: ")), "{e}");
        assert!(
            e.contains(&format!("series page {page} is missing or damaged")),
            "{e}"
        );
    }
    assert!(report(page, &|b| b.fill(0)).contains("missing or damaged"));
    // A whole page in the place of another.
    let other = good[pages[0].page as usize * PAGE_SIZE..][..PAGE_SIZE].to_vec();
    assert!(
        report(page, &|b| b.copy_from_slice(&other)).contains("other points than its entry says")
    );
    // The last page belongs to the relationship.
    let last = good.len() as u64 / PAGE_SIZE as u64 - 1;
    assert!(report(last, &|b| b.fill(0)).contains(&format!("relationship {r}, property `t`: ")));
    // A file cut short.
    dir.write("series.db", &good[..PAGE_SIZE * 2]);
    assert!(!dir.open().check().unwrap().is_consistent());
}

#[test]
fn space_is_used_again() {
    let dir = Dir::new("space");
    let mut g = dir.open();
    let points = series(0..50_000, noise);
    let mut most = 0;
    for round in 0..6 {
        let n = node(&mut g);
        let r = g.create_relationship(n, n, "R", BTreeMap::new()).unwrap();
        append(&mut g, n, &points);
        g.set_node_property(n, "s", points.clone().into()).unwrap();
        g.append_series(Entity::Relationship(r), "s", &points)
            .unwrap();
        match round % 3 {
            0 => {
                g.set_node_property(n, "s", Value::Null).unwrap();
                g.set_relationship_property(r, "s", Value::Int(1)).unwrap();
            }
            1 => assert!(g.delete_node(n, true).unwrap()),
            _ => {
                g.delete_relationship(r).unwrap();
                // Another column changes all pages.
                let mut b = SeriesBuilder::new(["w"]).unwrap();
                b.push(5, &[1.0]).unwrap();
                append(&mut g, n, &Arc::new(b.finish().unwrap()));
                assert_eq!(whole(&g, n).names().len(), 2);
                g.delete_node(n, true).unwrap();
            }
        }
        consistent(&g);
        most = if round < 3 {
            most.max(g.meta.series.next)
        } else {
            most
        };
        assert!(
            g.meta.series.next <= most,
            "{} pages after {most}",
            g.meta.series.next
        );
    }
}

/// Removes the points from `from` up to `to` and gives their number.
fn cut(g: &mut PersistentGraph, n: NodeId, from: Option<i64>, to: Option<i64>) -> usize {
    g.delete_series_range(Entity::Node(n), "s", from, to)
        .unwrap()
}

#[test]
fn a_removal_changes_the_pages_of_its_range() {
    let dir = Dir::new("cut");
    let mut g = dir.open();
    for len in [20_000, 300_000] {
        let n = node(&mut g);
        append(&mut g, n, &series(0..len, noise));
        let before = pages(&g, &long(&g, n)).len();
        // Within a page, over a border, from the start, to the end, nothing.
        for (from, to) in [
            (Some(len / 2), Some(len / 2 + 5)),
            (Some(len / 3), Some(len / 3 + 1500)),
            (None, Some(1200)),
            (Some(len - 700), None),
            (Some(len / 2), Some(len / 2 + 5)),
        ] {
            let bytes = logged(&mut g, |g| {
                cut(g, n, from, to);
            });
            assert!(
                bytes < 9 * PAGE_SIZE as u64,
                "{bytes} bytes at {len} points"
            );
        }
        let gone = |t: i64| {
            (len / 2..len / 2 + 5).contains(&t)
                || (len / 3..len / 3 + 1500).contains(&t)
                || t < 1200
                || t >= len - 700
        };
        let left = series((0..len).filter(|t| !gone(*t)), noise);
        assert_eq!(whole(&g, n), *left);
        assert!(pages(&g, &long(&g, n)).len() < before);
        consistent(&g);
    }
}

/// The oldest points go as new ones come: the store does not grow.
#[test]
fn a_moving_window_stays_as_large() {
    let dir = Dir::new("window");
    let mut g = dir.open();
    let n = node(&mut g);
    append(&mut g, n, &series(0..20_000, noise));
    let mut most = 0;
    for round in 1..60 {
        let at = round * 5_000;
        append(&mut g, n, &series(at + 15_000..at + 20_000, noise));
        assert_eq!(cut(&mut g, n, None, Some(at)), 5_000);
        if round < 5 {
            most = g.meta.series.next;
        }
        assert!(g.meta.series.next <= most);
    }
    assert_eq!(whole(&g, n), *series(295_000..315_000, noise));
    assert!(matches!(long(&g, n).closed, Closed::Tree(_)));
    consistent(&g);

    // The end goes, page by page: the last page is another each time.
    for to in (296_000..315_000).rev().step_by(700) {
        cut(&mut g, n, Some(to), None);
        assert_eq!(long(&g, n).tail.last, to - 1);
    }
    let s = long(&g, n);
    assert!(matches!(s.closed, Closed::Listed(_)), "{s:?}");
    consistent(&g);
    append(&mut g, n, &series(400_000..420_000, noise));
    consistent(&g);
    // All goes, and the space with it. Columns stay.
    assert!(cut(&mut g, n, None, None) > 20_000);
    assert_eq!(whole(&g, n), *series([], noise));
    let free = g.meta.series.next;
    append(&mut g, n, &series(0..20_000, noise));
    assert_eq!(g.meta.series.next, free);
    consistent(&g);
}

#[test]
fn snapshots_keep_their_series() {
    let dir = Dir::new("snapshots");
    let mut g = dir.open();
    let n = node(&mut g);
    let first = series(0..40_000, noise);
    append(&mut g, n, &first);
    let old = g.snapshot().unwrap();
    append(&mut g, n, &series([5, 40_000], |_| 0.0));
    let grown = g.snapshot().unwrap();
    let want = whole(&g, n);
    assert_eq!(cut(&mut g, n, Some(1_000), Some(39_000)), 38_000);
    // The pages of both are freed, and used for other points.
    g.set_node_property(n, "s", series(0..40_000, |t| noise(-t)).into())
        .unwrap();
    g.checkpoint().unwrap();
    g.delete_node(n, true).unwrap();
    let m = node(&mut g);
    append(&mut g, m, &series(0..60_000, |t| noise(t + 9)));
    assert_eq!(whole(&*old, n), *first);
    assert_eq!(whole(&*grown, n), want);
    assert!(old.check().unwrap().is_consistent() && grown.check().unwrap().is_consistent());
    let out = Dir::new("snapshots-backup");
    grown.backup(&out.0).unwrap();
    let copy = out.open();
    assert_eq!(whole(&copy, n), want);
    consistent(&copy);
}

#[test]
fn bulk_import_writes_long_series() {
    let dir = Dir::new("bulk");
    let props = |len| BTreeMap::from([("s".to_string(), Value::Series(series(0..len, noise)))]);
    let mut loader = PersistentGraph::bulk_loader(PersistentOptions::new(&dir.0)).unwrap();
    for len in [10, 3_000, 30_000] {
        let n = loader.create_node(&["N".into()], props(len)).unwrap();
        loader
            .create_relationship(n, n, "R", props(len + 1))
            .unwrap();
    }
    loader.finish().unwrap();
    let mut g = dir.open();
    assert!(g.meta.series.next > 60);
    for (i, len) in [10, 3_000, 30_000].into_iter().enumerate() {
        assert_eq!(whole(&g, NodeId(i as u64)), *series(0..len, noise));
        assert_eq!(
            g.relationship_properties(RelId(i as u64)).unwrap(),
            props(len + 1)
        );
    }
    append(&mut g, NodeId(2), &series([30_000], noise));
    consistent(&g);
}

/// Points that come late, one by one, leave pages about as full as those of any B-tree.
#[test]
fn late_points_keep_pages_filled() {
    let dir = Dir::new("late");
    let mut g = dir.open();
    let n = node(&mut g);
    append(&mut g, n, &series((0..5_000).map(|t| t * 1000), noise));
    let mut x = 1u64;
    let mut late = std::collections::BTreeSet::new();
    g.begin().unwrap();
    for i in 0..5_000 {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // Half of them in one place.
        let t = if i % 2 == 0 {
            2_000_000 + (x >> 40) as i64 % 9999
        } else {
            (x >> 40) as i64 % 5_000_000
        };
        append(&mut g, n, &series([t], |t| noise(t + 1)));
        late.insert(t);
    }
    g.commit().unwrap();
    let s = whole(&g, n);
    assert!(
        late.iter()
            .all(|&t| s.get(s.position(t).unwrap()).unwrap().value(0) == noise(t + 1))
    );
    let m = node(&mut g);
    g.set_node_property(m, "s", s.into()).unwrap();
    let (used, needed) = (pages(&g, &long(&g, n)).len(), pages(&g, &long(&g, m)).len());
    assert!(used <= 2 * needed, "{used} pages, {needed} needed");
    consistent(&g);
}

#[test]
fn wide_series_stay_inline() {
    let dir = Dir::new("wide");
    let mut g = dir.open();
    for (columns, paged) in [(MAX_COLUMNS, true), (MAX_COLUMNS + 1, false)] {
        let mut b = SeriesBuilder::new((0..columns).map(|c| format!("c{c}"))).unwrap();
        for t in 0..100 {
            let values: Vec<f64> = (0..columns).map(|c| noise(t * 1000 + c as i64)).collect();
            b.push(t, &values).unwrap();
        }
        let wide = b.finish().unwrap();
        let n = node(&mut g);
        g.set_node_property(n, "s", wide.clone().into()).unwrap();
        assert_eq!(whole(&g, n), wide);
        assert_eq!(g.meta.series.next > 1, paged || columns > MAX_COLUMNS);
        append(&mut g, n, &Arc::new(wide.slice(10..20)));
        assert_eq!(whole(&g, n), wide);
    }
    consistent(&g);
}

/// The check of a query stops reading and writing long series, and the rollback after it
/// leaves nothing behind.
#[test]
fn long_reads_and_writes_can_be_stopped() {
    let dir = Dir::new("stop");
    let mut g = dir.open();
    let n = node(&mut g);
    let points = series(0..100_000, noise);
    append(&mut g, n, &points);
    let stop_after = |calls: usize| {
        let left = std::cell::Cell::new(calls);
        interrupt::enter(move || match left.get() {
            0 => Err(Error::Cancelled("stop".into())),
            n => {
                left.set(n - 1);
                Ok(())
            }
        })
    };
    for calls in [0, 1, 20, 90] {
        let guard = stop_after(calls);
        assert!(matches!(g.node_property(n, "s"), Err(Error::Cancelled(_))));
        drop(guard);
        let guard = stop_after(calls);
        assert!(matches!(
            g.set_node_property(n, "s", points.clone().into()),
            Err(Error::Cancelled(_))
        ));
        drop(guard);
    }
    let guard = stop_after(5);
    assert!(
        g.series_range(Entity::Node(n), "s", Some(500), Some(600))
            .is_ok()
    );
    drop(guard);
    assert_eq!(whole(&g, n), *points);
    consistent(&g);
}

#[test]
fn a_transaction_over_its_size_cap_changes_nothing() {
    let dir = Dir::new("cap");
    let mut g = PersistentGraph::open(
        PersistentOptions::new(&dir.0).max_transaction_bytes(20 * PAGE_SIZE as u64),
    )
    .unwrap();
    let n = node(&mut g);
    append(&mut g, n, &series(0..5_000, noise));
    let e = g
        .append_series(Entity::Node(n), "s", &series(5_000..100_000, noise))
        .unwrap_err();
    assert!(matches!(e, Error::TransactionTooLarge(_)), "{e}");
    assert_eq!(whole(&g, n), *series(0..5_000, noise));
    consistent(&g);
}

/// What a store holds that the crash tests change.
fn state(g: &PersistentGraph) -> Vec<(u64, BTreeMap<String, Value>)> {
    g.all_nodes()
        .map(|n| n.unwrap())
        .map(|n| (n.0, g.node_properties(n).unwrap()))
        .collect()
}

/// Opens what a crash left in `dir` twice, as the first one writes too.
#[track_caller]
fn recovers(dir: &Dir, want: &[(u64, BTreeMap<String, Value>)], what: &str) {
    for _ in 0..2 {
        let g = dir.open();
        assert!(state(&g) == want, "{what}: another state");
        consistent(&g);
        g.abandon();
        assert_eq!(&dir.read(META_FILE)[..8], META_MAGIC);
        assert_eq!(dir.read(WAL_FILE), WAL_MAGIC);
    }
}

/// Tries each state that a crash can leave while `before` becomes `after`: data files partly
/// written, then `meta` replaced, then the log emptied and its header written.
fn crash_between(name: &str, before: &Dir, after: &Dir, want: &[(u64, BTreeMap<String, Value>)]) {
    let crashed = before.copy(&format!("{name}-crashed"));
    for (f, name) in FILE_NAMES.into_iter().enumerate() {
        let (old, new) = (before.read(name), after.read(name));
        let changed: Vec<usize> = (0..new.len().div_ceil(PAGE_SIZE))
            .filter(|p| new.get(p * PAGE_SIZE..) != old.get(p * PAGE_SIZE..))
            .collect();
        // After some of its pages, the last one of them torn.
        for (i, &page) in changed
            .iter()
            .enumerate()
            .step_by((changed.len() / 6).max(1))
        {
            let mut torn = old.clone();
            let end = page * PAGE_SIZE + [0, 1, 700, PAGE_SIZE - 1][i % 4];
            let end = end.min(new.len());
            torn.resize(torn.len().max(end), 0);
            torn[..end].copy_from_slice(&new[..end]);
            // Opening writes to all files.
            for (i, name) in files().enumerate() {
                crashed.write(
                    name,
                    &if i < f {
                        after.read(name)
                    } else {
                        before.read(name)
                    },
                );
            }
            crashed.write(name, &torn);
            recovers(&crashed, want, &format!("{name} up to byte {end}"));
        }
    }
    let restore = |meta: &Dir, log: &[u8]| {
        for name in FILE_NAMES {
            crashed.write(name, &after.read(name));
        }
        crashed.write(META_FILE, &meta.read(META_FILE));
        crashed.write(WAL_FILE, log);
    };
    let log = before.read(WAL_FILE);
    restore(before, &log);
    crashed.write(META_TMP, &after.read(META_FILE)[..20]);
    recovers(&crashed, want, "meta.tmp half written");
    restore(after, &log);
    recovers(&crashed, want, "meta replaced");
    for len in 0..=8 {
        restore(after, &WAL_MAGIC[..len]);
        recovers(&crashed, want, "log emptied");
    }
}

/// A store with series of all kinds, changed since its last checkpoint. Not checkpointed.
fn busy(dir: &Dir) -> Vec<(u64, BTreeMap<String, Value>)> {
    let mut g = dir.open();
    let ids: Vec<NodeId> = (0..5).map(|_| node(&mut g)).collect();
    for (i, &n) in ids.iter().enumerate() {
        append(
            &mut g,
            n,
            &series(0..[10, 3_000, 20_000, 9_000, 200][i], noise),
        );
    }
    g.checkpoint().unwrap();
    append(&mut g, ids[0], &series(10..5_000, noise));
    append(&mut g, ids[1], &series([7, 3_000], |_| 1.0));
    g.set_node_property(ids[2], "s", series(0..12_000, |t| noise(-t)).into())
        .unwrap();
    g.delete_node(ids[3], false).unwrap();
    cut(&mut g, ids[2], Some(500), Some(9_000));
    append(&mut g, ids[4], &series((0..8_000).map(|t| 3 * t), noise));
    let state = state(&g);
    g.abandon();
    state
}

#[test]
fn a_crash_at_any_step_of_a_checkpoint_loses_nothing() {
    let before = Dir::new("checkpoint");
    let want = busy(&before);
    let after = before.copy("checkpoint-after");
    after.open().checkpoint().unwrap();
    crash_between("checkpoint", &before, &after, &want);
}

/// A log cut anywhere gives the commits that it holds whole.
#[test]
fn a_crash_while_logging_leaves_whole_commits() {
    let dir = Dir::new("log");
    let mut g = dir.open();
    let n = node(&mut g);
    append(&mut g, n, &series(0..2_000, noise));
    g.checkpoint().unwrap();
    let mut commits = vec![(g.wal_size() as usize, state(&g))];
    append(&mut g, n, &series([2_000], noise));
    commits.push((g.wal_size() as usize, state(&g)));
    append(&mut g, n, &series([50, 5_000], |_| 2.0));
    commits.push((g.wal_size() as usize, state(&g)));
    cut(&mut g, n, Some(10), Some(1_500));
    commits.push((g.wal_size() as usize, state(&g)));
    g.abandon();
    let log = dir.read(WAL_FILE);
    let ends: Vec<usize> = commits.iter().map(|c| c.0).collect();
    let near = |cut: &usize| ends.iter().any(|e| e.abs_diff(*cut) < 12);
    for cut in (ends[0]..=ends[3]).filter(|cut| cut % 997 == 0 || near(cut)) {
        let crashed = dir.copy("log-cut");
        crashed.write(WAL_FILE, &log[..cut]);
        let (_, want) = commits.iter().rfind(|c| c.0 <= cut).unwrap();
        recovers(&crashed, want, &format!("log cut at byte {cut}"));
    }
}

/// Makes a store in format 12 of the one in `dir`, which has no series in pages yet.
fn downgrade(dir: &Dir) {
    let version_12 = |meta: &Meta| {
        assert_eq!(meta.series, PageAlloc::default());
        let mut e = Encoder::new();
        meta.encode(&mut e);
        e.buf.truncate(e.buf.len() - 16);
        e.buf
    };
    let (meta, _) = load_meta(&dir.0.join(META_FILE)).unwrap();
    let mut bytes = META_MAGIC_12.to_vec();
    bytes.extend(version_12(&meta));
    bytes.extend(crc32(&bytes).to_le_bytes());
    dir.write(META_FILE, &bytes);
    let log = dir.read(WAL_FILE);
    let mut bytes = WAL_MAGIC_12.to_vec();
    for (_, record) in Records::new(&log, 8) {
        let mut d = Decoder::new(record, "record");
        let mut old = version_12(&Meta::decode(&mut d, Version::V13).unwrap());
        old.extend(&record[d.position()..]);
        bytes.extend(frame(&old).unwrap());
    }
    dir.write(WAL_FILE, &bytes);
    fs::remove_file(dir.0.join("series.db")).unwrap();
}

/// Sets a property to a series in the blob, however long, as format 12 did.
fn set_inline(g: &mut PersistentGraph, n: NodeId, s: &Arc<Series>) {
    let written = g.writer(|t| {
        let mut rec = t.node(n.0)?;
        let mut data = t.rd().node_data(&rec)?;
        let k = t.m.keys.intern("s");
        data.props.insert(k, Stored::Value(s.clone().into()));
        rec.blob = t.write_blob(rec.blob, &encode_node(&data)?)?;
        t.write_node_rec(n.0, Some(&rec))
    });
    written.unwrap();
}

#[test]
fn a_store_in_format_12_is_converted() {
    let dir = Dir::new("format-12");
    let mut g = dir.open();
    let (a, b, c) = (node(&mut g), node(&mut g), node(&mut g));
    set_inline(&mut g, a, &series(0..3_000, noise));
    g.checkpoint().unwrap();
    set_inline(&mut g, b, &series(0..20_000, noise));
    set_inline(&mut g, c, &series(0..3, noise));
    let want = state(&g);
    g.abandon();
    downgrade(&dir);
    let after = dir.copy("format-12-after");
    after.open().abandon();
    assert_eq!(&after.read(META_FILE)[..8], META_MAGIC);
    crash_between("format-12", &dir, &after, &want);

    // Without a log to apply, and without `meta`, as a crash soon after its creation leaves it.
    let mut g = after.open();
    assert_eq!(g.meta.series, PageAlloc::default());
    // A series moves out when something of its node is written.
    g.add_label(a, "M").unwrap();
    assert_eq!(long(&g, a).points, 3_000);
    append(&mut g, b, &series([20_000], noise));
    assert_eq!(whole(&g, b), *series(0..=20_000, noise));
    append(&mut g, c, &series([3], noise));
    consistent(&g);
    let want = state(&g);
    drop(g);
    recovers(&after, &want, "converted");

    let empty = Dir::new("format-12-empty");
    drop(empty.open());
    downgrade(&empty);
    recovers(&empty, &[], "an empty store");
    drop(empty.open());
    downgrade(&empty);
    fs::remove_file(empty.0.join(META_FILE)).unwrap();
    recovers(&empty, &[], "a store without metadata");
}

#[test]
fn other_formats_are_refused() {
    let dir = Dir::new("formats");
    drop(dir.open());
    for (file, magic, says) in [
        (META_FILE, b"GBMETA14", "newer graphbuff version"),
        (META_FILE, b"GBMETA11", "older graphbuff version"),
        (META_FILE, b"whatever", "not a graphbuff metadata file"),
        (WAL_FILE, b"GBPWAL14", "newer graphbuff version"),
        (WAL_FILE, b"GBPWAL11", "older graphbuff version"),
    ] {
        let good = dir.read(file);
        let mut bytes = good.clone();
        bytes[..8].copy_from_slice(magic);
        dir.write(file, &bytes);
        let e = PersistentGraph::open(PersistentOptions::new(&dir.0))
            .unwrap_err()
            .to_string();
        assert!(e.contains(says), "{e}");
        dir.write(file, &good);
    }
    dir.open();
}

/// An outline reads no page of a long series, and an excerpt its first page and the last.
#[test]
fn outlines_and_excerpts_read_few_pages() {
    let dir = Dir::new("outlines");
    let mut g = dir.open();
    let n = node(&mut g);
    let entity = Entity::Node(n);
    let same_as_loaded = |g: &PersistentGraph, all: &Series| {
        let outlines = g.outlines(entity).unwrap();
        let loaded = g.node_properties(n).unwrap().into_iter();
        let loaded: BTreeMap<_, Outline> = loaded.map(|(k, v)| (k, v.into())).collect();
        assert_eq!(outlines, loaded);
        let part = g.series_excerpt(entity, "s").unwrap().unwrap();
        let start = part.first_time().map(|t| all.position(t).unwrap());
        let start = start.unwrap_or(0);
        assert_eq!(*part, all.slice(start..start + part.len()));
        part.len()
    };
    for len in [0, 1, 100, 1_000, 60_000] {
        let all = series(0..len, noise);
        g.set_node_property(n, "s", all.clone().into()).unwrap();
        let points = same_as_loaded(&g, &all);
        assert!(points as i64 >= len.min(500), "{points} of {len}");
    }
    // With a tail of few points, they are those of the first page.
    let ends = pages(&g, &long(&g, n));
    let [.., before, _] = ends[..] else { panic!() };
    cut(&mut g, n, Some(before.last + 2), None);
    assert_eq!(long(&g, n).tail.first, long(&g, n).tail.last);
    let all = whole(&g, n);
    assert!(same_as_loaded(&g, &all) > 500);
    assert!(g.series_excerpt(entity, "name").unwrap().is_none());
    assert!(g.series_excerpt(entity, "none").unwrap().is_none());
    assert!(g.outlines(Entity::Node(NodeId(99))).unwrap().is_empty());

    let (outlines, pages) = (g.outlines(entity).unwrap(), pages(&g, &long(&g, n)));
    drop(g);
    let damage = |pages: &[PageRef]| {
        let mut bytes = dir.read("series.db");
        for p in pages {
            bytes[p.page as usize * PAGE_SIZE + 5] ^= 1;
        }
        dir.write("series.db", &bytes);
    };
    damage(&pages[1..pages.len() - 1]);
    let g = dir.open();
    assert!(g.node_property(n, "s").is_err());
    assert!(g.series_excerpt(entity, "s").unwrap().unwrap().len() > 500);
    drop(g);
    damage(&[pages[0], pages[pages.len() - 1]]);
    let g = dir.open();
    assert!(g.series_excerpt(entity, "s").is_err());
    assert_eq!(g.outlines(entity).unwrap(), outlines);
}

#[test]
fn damaged_descriptors_are_errors() {
    let dir = Dir::new("descriptor");
    let mut g = dir.open();
    let n = node(&mut g);
    for len in [3_000, 30_000] {
        g.set_node_property(n, "s", series(0..len, noise).into())
            .unwrap();
        let stored = Stored::Long(Box::new(long(&g, n)));
        let mut e = Encoder::new();
        stored.encode(&mut e).unwrap();
        let good = e.buf;
        assert_eq!(
            Stored::decode(&mut Decoder::new(&good, "test")).unwrap(),
            stored
        );
        let mut skipped = Decoder::new(&good, "test");
        Stored::skip(&mut skipped).unwrap();
        assert!(skipped.is_empty());
        for cut in 0..good.len() {
            assert!(Stored::decode(&mut Decoder::new(&good[..cut], "test")).is_err());
            assert!(Stored::skip(&mut Decoder::new(&good[..cut], "test")).is_err());
        }
        // Any other byte gives an error, or a descriptor whose pages do not match.
        for at in 0..good.len() {
            let mut bad = good.clone();
            bad[at] ^= 0x41;
            if let Ok(Stored::Long(s)) = Stored::decode(&mut Decoder::new(&bad, "test")) {
                let _ = g.reader(|r| r.series_between(&s, None, None));
                let _ = g.reader(|r| r.series_between(&s, Some(100), Some(200)));
            }
        }
    }
}

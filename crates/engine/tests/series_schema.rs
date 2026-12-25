//! What [`Database::schema`] tells of series.

use std::collections::BTreeMap;

use graphbuff::{
    Database, EntitySchema, GraphStore, PersistentGraph, PersistentOptions, SeriesBuilder,
    SeriesSchema, Tz, Value,
};

const SECOND: i64 = 1_000_000_000;

/// `points` points, `step` seconds apart from `first` on.
fn series(columns: &[&str], zone: Option<&str>, first: i64, step: i64, points: i64) -> Value {
    let mut b = SeriesBuilder::new(columns.iter().copied())
        .unwrap()
        .zone(zone.and_then(Tz::find));
    for i in 0..points {
        let values = vec![((i * 7919) % 1000) as f64 / 7.0; columns.len()];
        b.push((first + i * step) * SECOND, &values).unwrap();
    }
    b.finish().unwrap().into()
}

fn create<S: GraphStore + 'static>(db: &Database<S>, query: &str, s: Value) {
    let params = BTreeMap::from([("s".to_string(), s)]);
    db.execute_with_params(query, &params).unwrap();
}

fn find<'a>(entities: &'a [EntitySchema], name: &str, key: &str) -> Option<&'a SeriesSchema> {
    let entity = entities.iter().find(|e| e.name == name).unwrap();
    let property = entity.properties.iter().find(|p| p.name == key).unwrap();
    assert_eq!(
        property.series.is_some(),
        property.types.contains(&"Series")
    );
    property.series.as_ref()
}

#[test]
fn what_series_have_in_common() {
    let db = Database::in_memory();
    let prague = Some("Europe/Prague");
    let day = 86_400;
    create(
        &db,
        "CREATE (:A {p: $s})-[:R {p: $s}]->(:B {p: 1})",
        series(&["x", "y"], prague, 0, 60, 500),
    );
    create(
        &db,
        "CREATE (:A {p: $s})",
        series(&["y", "z"], None, -day, 60, 2000),
    );
    create(
        &db,
        "CREATE (:A {p: $s}), (:E {p: $s})",
        series(&["y"], prague, 0, 60, 0),
    );
    create(&db, "CREATE (:A {p: 'none'})", Value::Null);
    let s = db.schema(1000, &Default::default()).unwrap();
    assert_eq!(
        find(&s.labels, "A", "p"),
        Some(&SeriesSchema {
            count: 3,
            columns: vec![("x".into(), 1), ("y".into(), 3), ("z".into(), 1)],
            zones: vec![prague.and_then(Tz::find), None],
            points: 500,
            ends: Some((-day * SECOND, (1999 * 60 - day).max(499 * 60) * SECOND)),
            every: vec!["1m".into()],
        })
    );
    assert_eq!(find(&s.relationship_types, "R", "p").unwrap().points, 500);
    assert_eq!(find(&s.labels, "B", "p"), None);
    let empty = find(&s.labels, "E", "p").unwrap();
    assert_eq!((empty.points, empty.ends, &empty.every), (0, None, &vec![]));
    let a = s.labels.iter().find(|l| l.name == "A").unwrap();
    assert_eq!(a.properties[0].types, ["Series", "String"]);
}

#[test]
fn distances_between_points() {
    let every = |times: &[i64], zone: &str| {
        let db = Database::in_memory();
        let mut b = SeriesBuilder::new(["v"]).unwrap().zone(Tz::find(zone));
        for &t in times {
            b.push(t, &[1.0]).unwrap();
        }
        create(&db, "CREATE (:A {p: $s})", b.finish().unwrap().into());
        let s = db.schema(1000, &Default::default()).unwrap();
        find(&s.labels, "A", "p").unwrap().every.join("|")
    };
    let seconds = |times: &[i64]| -> Vec<i64> { times.iter().map(|t| t * SECOND).collect() };
    let day = 86_400;
    assert_eq!(
        every(
            &seconds(&[0, day, 2 * day, 5 * day, 6 * day, 7 * day]),
            "UTC"
        ),
        "1d"
    );
    // Not regular: about the middle distance.
    for (times, want) in [
        (vec![0, 3, 7, 10, 60], "~3s"),
        (vec![0, 100, 205, 300], "~2m"),
        (vec![0, 85_000, 170_001, 255_000], "~1d"),
        (vec![0, 5 * day + 1, 9 * day], "~4d"),
        (vec![7, 9], "~2s"),
        (vec![5], ""),
    ] {
        assert_eq!(every(&seconds(&times), "UTC"), want, "{times:?}");
    }
    assert_eq!(every(&[1, 2, 4, 100], "UTC"), "~2ns");
    assert_eq!(
        every(&[i64::MIN, 0, i64::MAX], "UTC").chars().next(),
        Some('~')
    );
}

/// The points of long series in persistent storage are not read, but for a few pages of the
/// first ones.
#[test]
fn long_series_are_not_read() {
    let dir = std::env::temp_dir().join(format!("graphbuff-series-schema-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let open =
        || Database::with_store(PersistentGraph::open(PersistentOptions::new(&dir)).unwrap());
    let db = open();
    for i in 0..10 {
        create(
            &db,
            &format!("CREATE (:A {{i: {i}, p: $s}})"),
            series(&["x"], None, i, 60, 20_000),
        );
    }
    let schema = db.schema(1000, &Default::default()).unwrap();
    assert_eq!(find(&schema.labels, "A", "p").unwrap().points, 20_000);
    drop(db);
    // The first half has the series that a part is read of.
    let file = dir.join("series.db");
    let mut bytes = std::fs::read(&file).unwrap();
    let half = bytes.len() / 2;
    bytes[half..].fill(0xAA);
    std::fs::write(&file, &bytes).unwrap();
    let db = open();
    assert!(db.execute("MATCH (a:A {i: 9}) RETURN a.p").is_err());
    assert_eq!(db.schema(1000, &Default::default()).unwrap(), schema);
    db.execute("CALL db.schema.nodeTypeProperties()").unwrap();
    drop(db);
    std::fs::remove_dir_all(&dir).unwrap();
}

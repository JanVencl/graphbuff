use super::*;

#[test]
fn negotiates_the_newest_common_version() {
    let p = |v: &[[u8; 4]]| v.concat();
    let v = |major, minor| Some(Handshake::Version(major, minor));
    assert_eq!(negotiate(&p(&[[0, 8, 8, 5], [0, 2, 4, 4], [0, 0, 0, 0], [0, 0, 0, 0]])), v(5, 8));
    assert_eq!(negotiate(&p(&[[0, 4, 9, 5], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])), v(5, 8));
    assert_eq!(negotiate(&p(&[[0, 2, 4, 4], [0, 0, 2, 5], [0, 0, 0, 0], [0, 0, 0, 0]])), v(4, 4));
    // 5.5 is never served: 5.5–5.4 gives 5.4, 5.5 alone nothing.
    assert_eq!(negotiate(&p(&[[0, 1, 5, 5], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])), v(5, 4));
    assert_eq!(negotiate(&p(&[[0, 0, 5, 5], [0, 0, 3, 4], [0, 0, 0, 0], [0, 0, 0, 0]])), None);
    assert_eq!(negotiate(&p(&[[0, 0, 6, 5], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])), v(5, 6));
    assert_eq!(negotiate(&p(&[[0, 0, 4, 4], [0, 0, 3, 4], [0, 0, 0, 0], [0, 0, 0, 0]])), v(4, 4));
    assert_eq!(negotiate(&p(&[[0, 0, 3, 4], [0, 0, 0, 3], [0, 0, 0, 0], [0, 0, 0, 0]])), None);
    assert_eq!(negotiate(&p(&[[0, 0, 0, 0]; 4])), None);
    // The manifest, in the client's order of preference.
    assert_eq!(negotiate(&p(&[[0, 0, 1, 0xFF], [0, 0, 2, 5], [0, 0, 0, 0], [0, 0, 0, 0]])), Some(Handshake::Manifest));
    assert_eq!(negotiate(&p(&[[0, 0, 2, 5], [0, 0, 1, 0xFF], [0, 0, 0, 0], [0, 0, 0, 0]])), v(5, 2));
    assert_eq!(negotiate(&p(&[[0, 0, 2, 0xFF], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])), None);
    assert_eq!(
        manifest(),
        [0, 0, 1, 0xFF, 3, 0, 2, 8, 5, 0, 4, 4, 5, 0, 0, 4, 4, 0]
    );
    assert!(served(5, 8) && served(5, 6) && served(5, 0) && served(4, 4));
    assert!(!served(5, 5) && !served(5, 9) && !served(4, 3) && !served(6, 0));
    assert_eq!(gql_status("Neo.ClientError.Statement.SyntaxError").0, "42001");
    assert_eq!(classification("Neo.TransientError.General.MemoryPoolOutOfMemoryError"), "TRANSIENT_ERROR");
}

#[test]
fn temporals_round_trip() {
    let values = [
        Temporal::Date(-719_528),
        Temporal::LocalTime(3_600_000_000_123),
        Temporal::Time {
            nanos: 1,
            offset: -3600,
        },
        Temporal::LocalDateTime {
            days: -1,
            nanos: 5,
        },
        Temporal::DateTime {
            days: 20_000,
            nanos: 3_600 * NANOS_PER_SECOND + 7,
            offset: 7200,
            zone: None,
        },
        Temporal::in_zone(17_000, 3_600 * NANOS_PER_SECOND, graphbuff::Tz::find("Europe/Stockholm").unwrap(), None)
            .unwrap(),
        Temporal::Duration(temporal::Duration::from_nanos(14, -3, -1_500_000_000).unwrap()),
    ];
    for utc in [true, false] {
        let enc = Encoder {
            element_ids: true,
            utc,
        };
        for t in values {
            let PackValue::Struct { tag, fields } = enc.temporal(&t) else {
                panic!()
            };
            let back = structure_value(tag, &fields).unwrap_or_else(|f| panic!("{}", f.message));
            assert_eq!(back, Value::Temporal(t), "utc={utc}");
        }
    }
}

#[test]
fn invalid_temporals_are_refused() {
    assert!(structure_value(DATE, &[PackValue::Int(i64::MAX)]).is_err());
    assert!(structure_value(LOCAL_TIME, &[PackValue::Int(NANOS_PER_DAY)]).is_err());
    assert!(structure_value(TIME, &[PackValue::Int(0), PackValue::Int(19 * 3600)]).is_err());
    assert!(structure_value(DATE_TIME_ZONE_ID, &[]).is_err());
    // Found by the `bolt_message` fuzz target: taking the absolute value of this offset
    // overflowed.
    for tag in [TIME, DATE_TIME] {
        let n = if tag == TIME { 1 } else { 2 };
        let mut fields = vec![PackValue::Int(0); n];
        fields.push(PackValue::Int(i64::MIN));
        assert!(structure_value(tag, &fields).is_err());
    }
    let seed = include_bytes!("../../../../fuzz/seeds/bolt_message/crash-offset-min.bin");
    let Ok(PackValue::Struct { fields, .. }) = crate::packstream::decode(seed) else { panic!() };
    assert!(fields.into_iter().any(|f| to_value(f).is_err()));
}

#[test]
fn series_are_maps() {
    let mut b = graphbuff::SeriesBuilder::new(["v"]).unwrap().zone(graphbuff::Tz::find("Europe/Prague"));
    b.push(0, &[1.5]).unwrap();
    b.push(1, &[f64::NAN]).unwrap();
    let enc = Encoder { element_ids: true, utc: true };
    let PackValue::Map(m) = enc.value(&Value::from(b.finish().unwrap())) else { panic!() };
    let fields: BTreeMap<String, PackValue> = m.into_iter().collect();
    let time = |nanos| enc.temporal(&Temporal::from_epoch_nanos(nanos).unwrap());
    let columns = [("v".to_string(), PackValue::List(vec![PackValue::Float(1.5), PackValue::Null]))];
    assert_eq!(fields["times"], PackValue::List(vec![time(0), time(1)]));
    assert_eq!(fields["columns"], PackValue::Map(columns.into_iter().collect()));
    assert_eq!(fields["zone"], PackValue::str("Europe/Prague"));
}

#[test]
fn long_records_can_be_stopped() {
    const LEN: usize = 3000;
    let mut b = graphbuff::SeriesBuilder::new(["v"]).unwrap();
    (0..LEN as i64).for_each(|i| b.push(i, &[1.0]).unwrap());
    let series = std::sync::Arc::new(b.finish().unwrap());
    let enc = Encoder {
        element_ids: true,
        utc: true,
    };
    let _checks = graphbuff::checks::enter(|| Err(Error::Cancelled("stop".into())));
    for v in [
        ResultValue::Series(series.clone()),
        ResultValue::List(vec![ResultValue::Series(series)]),
        ResultValue::List(vec![ResultValue::Int(1); LEN]),
    ] {
        assert!(matches!(
            enc.write_result(&mut Vec::new(), &v),
            Err(Error::Cancelled(_))
        ));
    }
    assert!(
        enc.write_result(
            &mut Vec::new(),
            &ResultValue::List(vec![ResultValue::Int(1); 100])
        )
        .is_ok()
    );
}

#[test]
fn records_are_written_as_their_values_encode() {
    let db = graphbuff::Database::in_memory();
    let long: String = "é".repeat(40_000);
    let mut b = graphbuff::SeriesBuilder::new(["z", "a"])
        .unwrap()
        .zone(graphbuff::Tz::find("Europe/Prague"));
    b.push(0, &[1.5, 2.5]).unwrap();
    b.push(1, &[f64::NAN, 3.5]).unwrap();
    let series = Value::from(b.finish().unwrap());
    let params = BTreeMap::from([("long".to_string(), Value::string(long)), ("series".to_string(), series)]);
    db.execute_with_params(
        "CREATE (a:A:B {name: 'x', n: -129, big: 2^40, f: 1.5, l: range(1, 20), s: $long,
                 d: date('2020-01-02'), p: point({x: 1, y: 2}), m: [70000, -5000000000], ts: $series})
                -[:R {w: 2, at: datetime('2021-03-04T05:06:07+02:00')}]->(:C)",
        &params,
    )
    .unwrap();
    let queries = [
        "MATCH (a)-[r]->(b) RETURN a, r, b",
        "MATCH p = (a)-[r]->(b) RETURN p, [a, r], {node: a, rel: r, items: [1, 'y', null, true, 2.5]}",
        "RETURN null, true, false, 0, -16, -17, 127, 128, 32767, 32768, 2147483648, -9223372036854775807 - 1",
        "RETURN range(1, 300), 'é', $long, {k1: 1, k2: 2, k3: 3, k4: 4, k5: 5, k6: 6, k7: 7, k8: 8,
                k9: 9, k10: 10, k11: 11, k12: 12, k13: 13, k14: 14, k15: 15, k16: 16}",
        "RETURN date('2020-01-02'), localtime('12:00'), time('12:00+01:00'), localdatetime('2020-01-02T03:04'),
                datetime('2020-01-02T03:04[Europe/Stockholm]'), duration('P1Y2DT3S'),
                point({x: 1, y: 2}), point({x: 1, y: 2, z: 3}), point({latitude: 1, longitude: 2})",
        "RETURN $series, [$series]",
        "MATCH p = (a)-[r]->(b)<-[r2]-(a) RETURN p",
        "MATCH (a)-[r]->(b) MATCH p = (b)<-[r]-(a) RETURN p",
    ];
    let mut checked = 0;
    for q in queries {
        let r = db.execute_with_params(q, &params).unwrap();
        for row in &r.rows {
            for element_ids in [true, false] {
                for utc in [true, false] {
                    let enc = Encoder { element_ids, utc };
                    let mut want = Vec::new();
                    crate::packstream::encode(
                        &mut want,
                        &PackValue::Struct {
                            tag: RECORD,
                            fields: vec![PackValue::List(row.iter().map(|v| enc.result(v)).collect())],
                        },
                    );
                    let mut got = Vec::new();
                    crate::packstream::encode_struct_header(&mut got, RECORD, 1);
                    crate::packstream::encode_list_header(&mut got, row.len());
                    for v in row {
                        enc.write_result(&mut got, v).unwrap();
                    }
                    assert!(got == want, "{q} (element ids {element_ids}, utc {utc}): {row:?}");
                    checked += 1;
                }
            }
        }
    }
    assert!(checked >= 24, "{checked}");
}

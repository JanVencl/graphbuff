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

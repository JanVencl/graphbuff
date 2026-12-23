//! Values between PackStream and the engine: result encoding by protocol version, decoding of parameters.

use graphbuff::checks::{check, checked};

use super::*;

/// Encodes result values for one protocol version.
pub(super) struct Encoder {
    /// Bolt 5: nodes and relationships carry string element ids too.
    pub(super) element_ids: bool,
    /// Date-times as UTC instants (`I`), not local seconds (`F`).
    pub(super) utc: bool,
}

pub(super) fn structure(tag: u8, fields: Vec<PackValue>) -> PackValue {
    PackValue::Struct { tag, fields }
}

impl Encoder {
    pub(super) fn result(&self, v: &ResultValue) -> PackValue {
        match v {
            ResultValue::Null => PackValue::Null,
            ResultValue::Bool(b) => PackValue::Bool(*b),
            ResultValue::Int(i) => PackValue::Int(*i),
            ResultValue::Float(f) => PackValue::Float(*f),
            ResultValue::String(s) => PackValue::String(s.as_ref().to_owned()),
            ResultValue::List(items) => PackValue::List(items.iter().map(|x| self.result(x)).collect()),
            ResultValue::Map(m) => PackValue::Map(m.iter().map(|(k, x)| (k.clone(), self.result(x))).collect()),
            ResultValue::Node(n) => self.node(n),
            ResultValue::Relationship(r) => self.relationship(r),
            ResultValue::Path(p) => self.path(p),
            ResultValue::Temporal(t) => self.temporal(t),
            ResultValue::Point(p) => point(p),
            ResultValue::Series(s) => self.series(s),
        }
    }

    pub(super) fn value(&self, v: &Value) -> PackValue {
        match v {
            Value::Null => PackValue::Null,
            Value::Bool(b) => PackValue::Bool(*b),
            Value::Int(i) => PackValue::Int(*i),
            Value::Float(f) => PackValue::Float(*f),
            Value::String(s) => PackValue::String(s.as_ref().to_owned()),
            Value::List(items) => PackValue::List(items.iter().map(|x| self.value(x)).collect()),
            Value::Map(m) => self.props(m),
            Value::Temporal(t) => self.temporal(t),
            Value::Point(p) => point(p),
            Value::Series(s) => self.series(s),
            // Not storable as properties, so never part of a materialized result's.
            Value::Node(_) | Value::Rel(_) | Value::Path(_) => PackValue::Null,
        }
    }

    pub(super) fn props(&self, m: &BTreeMap<String, Value>) -> PackValue {
        PackValue::Map(m.iter().map(|(k, x)| (k.clone(), self.value(x))).collect())
    }

    /// A series as a map: `times` (date-times in UTC), `columns` (a list of floats per
    /// column name, null for a gap) and `zone` if it has one. PackStream has no such type.
    fn series(&self, s: &Series) -> PackValue {
        let value = |v: f64| if v.is_nan() { PackValue::Null } else { PackValue::Float(v) };
        let columns = s
            .names()
            .iter()
            .enumerate()
            .map(|(c, name)| (name.to_string(), PackValue::List(s.values(c).map(value).collect())))
            .collect();
        let mut fields = vec![
            ("times".to_string(), PackValue::List(s.times().map(|t| self.series_time(t)).collect())),
            ("columns".to_string(), PackValue::Map(columns)),
        ];
        if let Some(z) = s.zone() {
            fields.push(("zone".to_string(), PackValue::str(z.name())));
        }
        PackValue::Map(fields.into_iter().collect())
    }

    /// A time of a series, in UTC.
    fn series_time(&self, t: i64) -> PackValue {
        // Every `i64` of nanoseconds is a date-time.
        Temporal::from_epoch_nanos(t.into()).map_or(PackValue::Null, |t| self.temporal(&t))
    }

    pub(super) fn node(&self, n: &NodeData) -> PackValue {
        let mut fields = vec![
            PackValue::Int(n.id.0 as i64),
            PackValue::List(n.labels.iter().cloned().map(PackValue::String).collect()),
            self.props(&n.properties),
        ];
        if self.element_ids {
            fields.push(PackValue::String(node_element_id(n.id.0)));
        }
        structure(NODE, fields)
    }

    pub(super) fn relationship(&self, r: &RelData) -> PackValue {
        let mut fields = vec![
            PackValue::Int(r.id.0 as i64),
            PackValue::Int(r.start.0 as i64),
            PackValue::Int(r.end.0 as i64),
            PackValue::String(r.rel_type.clone()),
            self.props(&r.properties),
        ];
        if self.element_ids {
            fields.push(PackValue::String(rel_element_id(r.id.0)));
            fields.push(PackValue::String(node_element_id(r.start.0)));
            fields.push(PackValue::String(node_element_id(r.end.0)));
        }
        structure(RELATIONSHIP, fields)
    }

    /// A path as its distinct nodes, distinct relationships (without endpoints) and a
    /// sequence of indices: for each step, the relationship (1-based, negative when
    /// walked against its direction) and the node it leads to.
    pub(super) fn path(&self, p: &PathData) -> PackValue {
        let mut nodes: Vec<&NodeData> = Vec::new();
        let mut rels: Vec<&RelData> = Vec::new();
        let mut indices = Vec::new();
        if let Some(first) = p.nodes.first() {
            nodes.push(first);
        }
        for (i, r) in p.relationships.iter().enumerate() {
            let (Some(from), Some(to)) = (p.nodes.get(i), p.nodes.get(i + 1)) else {
                break;
            };
            let ri = match rels.iter().position(|x| x.id == r.id) {
                Some(k) => k as i64 + 1,
                None => {
                    rels.push(r);
                    rels.len() as i64
                }
            };
            let forward = r.start == from.id && r.end == to.id;
            indices.push(PackValue::Int(if forward { ri } else { -ri }));
            let ni = match nodes.iter().position(|m| m.id == to.id) {
                Some(k) => k as i64,
                None => {
                    nodes.push(to);
                    nodes.len() as i64 - 1
                }
            };
            indices.push(PackValue::Int(ni));
        }
        let rels = rels
            .into_iter()
            .map(|r| {
                let mut fields = vec![
                    PackValue::Int(r.id.0 as i64),
                    PackValue::String(r.rel_type.clone()),
                    self.props(&r.properties),
                ];
                if self.element_ids {
                    fields.push(PackValue::String(rel_element_id(r.id.0)));
                }
                structure(UNBOUND_RELATIONSHIP, fields)
            })
            .collect();
        structure(
            PATH,
            vec![
                PackValue::List(nodes.into_iter().map(|n| self.node(n)).collect()),
                PackValue::List(rels),
                PackValue::List(indices),
            ],
        )
    }

    pub(super) fn temporal(&self, t: &Temporal) -> PackValue {
        let split = |ns: i128| {
            (
                PackValue::Int(ns.div_euclid(NANOS_PER_SECOND as i128) as i64),
                PackValue::Int(ns.rem_euclid(NANOS_PER_SECOND as i128) as i64),
            )
        };
        let local = |days: i64, nanos: i64| days as i128 * NANOS_PER_DAY as i128 + nanos as i128;
        match *t {
            Temporal::Date(d) => structure(DATE, vec![PackValue::Int(d)]),
            Temporal::LocalTime(n) => structure(LOCAL_TIME, vec![PackValue::Int(n)]),
            Temporal::Time { nanos, offset } => {
                structure(TIME, vec![PackValue::Int(nanos), PackValue::Int(offset as i64)])
            }
            Temporal::LocalDateTime { days, nanos } => {
                let (s, n) = split(local(days, nanos));
                structure(LOCAL_DATE_TIME, vec![s, n])
            }
            Temporal::DateTime { days, nanos, offset, zone: Some(z) } => {
                let mut ns = local(days, nanos);
                let tag = if self.utc {
                    ns -= offset as i128 * NANOS_PER_SECOND as i128;
                    DATE_TIME_ZONE_ID
                } else {
                    DATE_TIME_ZONE_ID_LEGACY
                };
                let (s, n) = split(ns);
                structure(tag, vec![s, n, PackValue::str(z.name())])
            }
            Temporal::DateTime { days, nanos, offset, zone: None } => {
                let mut ns = local(days, nanos);
                let tag = if self.utc {
                    ns -= offset as i128 * NANOS_PER_SECOND as i128;
                    DATE_TIME
                } else {
                    DATE_TIME_LEGACY
                };
                let (s, n) = split(ns);
                structure(tag, vec![s, n, PackValue::Int(offset as i64)])
            }
            Temporal::Duration(d) => structure(
                DURATION,
                vec![
                    PackValue::Int(d.months),
                    PackValue::Int(d.days),
                    PackValue::Int(d.seconds),
                    PackValue::Int(d.nanos as i64),
                ],
            ),
        }
    }
}

/// Writing values straight into a message, without making their [`PackValue`] first: the
/// same bytes as encoding what [`Encoder::result`] and [`Encoder::value`] make. Fails if the
/// query that hands over the row must stop.
impl Encoder {
    pub(super) fn write_result(&self, out: &mut Vec<u8>, v: &ResultValue) -> graphbuff::Result<()> {
        match v {
            ResultValue::Null => packstream::encode(out, &PackValue::Null),
            ResultValue::Bool(b) => packstream::encode(out, &PackValue::Bool(*b)),
            ResultValue::Int(i) => packstream::encode_int(out, *i),
            ResultValue::Float(f) => packstream::encode_float(out, *f),
            ResultValue::String(s) => packstream::encode_str(out, s),
            ResultValue::List(items) => {
                packstream::encode_list_header(out, items.len());
                for x in checked(items, &check) {
                    self.write_result(out, x?)?;
                }
            }
            ResultValue::Map(m) => {
                packstream::encode_map_header(out, m.len());
                for (k, x) in m {
                    packstream::encode_str(out, k);
                    self.write_result(out, x)?;
                }
            }
            ResultValue::Node(n) => self.write_node(out, n)?,
            ResultValue::Relationship(r) => self.write_relationship(out, r)?,
            ResultValue::Series(s) => self.write_series(out, s)?,
            // Rare, or small.
            ResultValue::Path(_) | ResultValue::Temporal(_) | ResultValue::Point(_) => {
                packstream::encode(out, &self.result(v))
            }
        }
        Ok(())
    }

    fn write_value(&self, out: &mut Vec<u8>, v: &Value) -> graphbuff::Result<()> {
        match v {
            Value::Int(i) => packstream::encode_int(out, *i),
            Value::Float(f) => packstream::encode_float(out, *f),
            Value::String(s) => packstream::encode_str(out, s),
            Value::List(items) => {
                packstream::encode_list_header(out, items.len());
                for x in checked(items.iter(), &check) {
                    self.write_value(out, x?)?;
                }
            }
            Value::Map(m) => self.write_props(out, m)?,
            Value::Series(s) => self.write_series(out, s)?,
            _ => packstream::encode(out, &self.value(v)),
        }
        Ok(())
    }

    fn write_props(&self, out: &mut Vec<u8>, m: &BTreeMap<String, Value>) -> graphbuff::Result<()> {
        packstream::encode_map_header(out, m.len());
        for (k, x) in m {
            packstream::encode_str(out, k);
            self.write_value(out, x)?;
        }
        Ok(())
    }

    fn write_series(&self, out: &mut Vec<u8>, s: &Series) -> graphbuff::Result<()> {
        packstream::encode_map_header(out, 2 + usize::from(s.zone().is_some()));
        packstream::encode_str(out, "columns");
        packstream::encode_map_header(out, s.names().len());
        // By name, as a map has them.
        let mut columns: Vec<usize> = (0..s.names().len()).collect();
        columns.sort_by_key(|&c| &s.names()[c]);
        for c in columns {
            packstream::encode_str(out, &s.names()[c]);
            packstream::encode_list_header(out, s.len());
            for v in checked(s.values(c), &check) {
                let v = v?;
                match v.is_nan() {
                    true => packstream::encode(out, &PackValue::Null),
                    false => packstream::encode_float(out, v),
                }
            }
        }
        packstream::encode_str(out, "times");
        packstream::encode_list_header(out, s.len());
        for t in checked(s.times(), &check) {
            packstream::encode(out, &self.series_time(t?));
        }
        if let Some(z) = s.zone() {
            packstream::encode_str(out, "zone");
            packstream::encode_str(out, z.name());
        }
        Ok(())
    }

    fn write_node(&self, out: &mut Vec<u8>, n: &NodeData) -> graphbuff::Result<()> {
        packstream::encode_struct_header(out, NODE, if self.element_ids { 4 } else { 3 });
        packstream::encode_int(out, n.id.0 as i64);
        packstream::encode_list_header(out, n.labels.len());
        for l in &n.labels {
            packstream::encode_str(out, l);
        }
        self.write_props(out, &n.properties)?;
        if self.element_ids {
            write_element_id(out, 'n', n.id.0);
        }
        Ok(())
    }

    fn write_relationship(&self, out: &mut Vec<u8>, r: &RelData) -> graphbuff::Result<()> {
        packstream::encode_struct_header(out, RELATIONSHIP, if self.element_ids { 8 } else { 5 });
        packstream::encode_int(out, r.id.0 as i64);
        packstream::encode_int(out, r.start.0 as i64);
        packstream::encode_int(out, r.end.0 as i64);
        packstream::encode_str(out, &r.rel_type);
        self.write_props(out, &r.properties)?;
        if self.element_ids {
            write_element_id(out, 'r', r.id.0);
            write_element_id(out, 'n', r.start.0);
            write_element_id(out, 'n', r.end.0);
        }
        Ok(())
    }
}

/// [`node_element_id`] (`kind` `n`) or [`rel_element_id`] (`r`), written without
/// allocating.
fn write_element_id(out: &mut Vec<u8>, kind: char, id: u64) {
    use std::io::Write as _;
    let mut buf = [0u8; 24];
    let len = {
        let mut rest = &mut buf[..];
        write!(rest, "{kind}:{id}").expect("24 bytes hold a u64");
        24 - rest.len()
    };
    packstream::encode_str(out, std::str::from_utf8(&buf[..len]).expect("ASCII"));
}

pub(super) fn point(p: &Point) -> PackValue {
    let mut fields = vec![PackValue::Int(p.crs().srid())];
    fields.extend(p.coords().iter().map(|c| PackValue::Float(*c)));
    structure(if fields.len() == 4 { POINT_3D } else { POINT_2D }, fields)
}

/// A parameter value sent by a client.
pub(super) fn to_value(v: PackValue) -> Result<Value, Failure> {
    Ok(match v {
        PackValue::Null => Value::Null,
        PackValue::Bool(b) => Value::Bool(b),
        PackValue::Int(i) => Value::Int(i),
        PackValue::Float(f) => Value::Float(f),
        PackValue::String(s) => Value::string(s),
        PackValue::Bytes(_) => {
            return Err(Failure::new(NOT_SUPPORTED, "byte array parameters are not supported"));
        }
        PackValue::List(items) => Value::list(items.into_iter().map(to_value).collect::<Result<_, _>>()?),
        PackValue::Map(m) => Value::map(
            m.into_iter()
                .map(|(k, x)| Ok((k, to_value(x)?)))
                .collect::<Result<_, Failure>>()?,
        ),
        PackValue::Struct { tag, fields } => structure_value(tag, &fields)?,
    })
}

pub(super) fn structure_value(tag: u8, fields: &[PackValue]) -> Result<Value, Failure> {
    let bad = |what: &str| Failure::new(TYPE_ERROR, format!("invalid {what} parameter"));
    let ints = |n: usize, what: &str| -> Result<Vec<i64>, Failure> {
        if fields.len() != n {
            return Err(bad(what));
        }
        fields
            .iter()
            .map(|f| match f {
                PackValue::Int(i) => Ok(*i),
                _ => Err(bad(what)),
            })
            .collect()
    };
    let check_offset = |o: i64, what: &str| -> Result<i32, Failure> {
        if o.unsigned_abs() <= 18 * 3600 { Ok(o as i32) } else { Err(bad(what)) }
    };
    // Days and time of day from nanoseconds since the epoch, with the year in range.
    let local = |ns: i128, what: &str| -> Result<(i64, i64), Failure> {
        let days = i64::try_from(ns.div_euclid(NANOS_PER_DAY as i128)).map_err(|_| bad(what))?;
        check_days(days).ok_or_else(|| bad(what))?;
        Ok((days, ns.rem_euclid(NANOS_PER_DAY as i128) as i64))
    };
    let epoch = |s: i64, n: i64| s as i128 * NANOS_PER_SECOND as i128 + n as i128;
    let t = match tag {
        DATE => {
            let v = ints(1, "date")?;
            Temporal::Date(check_days(v[0]).ok_or_else(|| bad("date"))?)
        }
        LOCAL_TIME => {
            let v = ints(1, "local time")?;
            Temporal::LocalTime(time_of_day(v[0]).ok_or_else(|| bad("local time"))?)
        }
        TIME => {
            let v = ints(2, "time")?;
            Temporal::Time {
                nanos: time_of_day(v[0]).ok_or_else(|| bad("time"))?,
                offset: check_offset(v[1], "time")?,
            }
        }
        LOCAL_DATE_TIME => {
            let v = ints(2, "local date-time")?;
            let (days, nanos) = local(epoch(v[0], v[1]), "local date-time")?;
            Temporal::LocalDateTime { days, nanos }
        }
        DATE_TIME | DATE_TIME_LEGACY => {
            let v = ints(3, "date-time")?;
            let offset = check_offset(v[2], "date-time")?;
            let mut ns = epoch(v[0], v[1]);
            if tag == DATE_TIME {
                ns += offset as i128 * NANOS_PER_SECOND as i128; // UTC to local
            }
            let (days, nanos) = local(ns, "date-time")?;
            Temporal::DateTime { days, nanos, offset, zone: None }
        }
        DURATION => {
            let v = ints(4, "duration")?;
            let d = temporal::Duration::from_nanos(v[0], v[1], epoch(v[2], v[3])).map_err(|_| bad("duration"))?;
            Temporal::Duration(d)
        }
        DATE_TIME_ZONE_ID | DATE_TIME_ZONE_ID_LEGACY => {
            let (Some(PackValue::Int(s)), Some(PackValue::Int(n)), Some(PackValue::String(name)), 3) =
                (fields.first(), fields.get(1), fields.get(2), fields.len())
            else {
                return Err(bad("date-time"));
            };
            let zone = graphbuff::Tz::find(name)
                .ok_or_else(|| Failure::new(TYPE_ERROR, format!("unknown time zone `{name}`")))?;
            let ns = epoch(*s, *n);
            if tag == DATE_TIME_ZONE_ID {
                Temporal::at_instant_in(ns, zone).map_err(|_| bad("date-time"))?
            } else {
                let (days, nanos) = local(ns, "date-time")?;
                Temporal::in_zone(days, nanos, zone, None).map_err(|_| bad("date-time"))?
            }
        }
        POINT_2D | POINT_3D => {
            let dims = if tag == POINT_2D { 2 } else { 3 };
            let (Some(PackValue::Int(srid)), coords) = (fields.first(), &fields[1.min(fields.len())..]) else {
                return Err(bad("point"));
            };
            let coords: Vec<f64> = coords
                .iter()
                .map(|c| match c {
                    PackValue::Float(f) => Ok(*f),
                    PackValue::Int(i) => Ok(*i as f64),
                    _ => Err(bad("point")),
                })
                .collect::<Result<_, _>>()?;
            let crs = Crs::from_srid(*srid).filter(|c| c.dims() == dims).ok_or_else(|| bad("point"))?;
            if coords.len() != dims {
                return Err(bad("point"));
            }
            let p = Point::new(crs, &coords).map_err(|e| Failure::from_error(&e))?;
            return Ok(Value::Point(p));
        }
        NODE | RELATIONSHIP | UNBOUND_RELATIONSHIP | PATH => {
            return Err(Failure::new(TYPE_ERROR, "nodes, relationships and paths cannot be parameters"));
        }
        other => return Err(Failure::new(TYPE_ERROR, format!("unknown structure 0x{other:02X} in the parameters"))),
    };
    Ok(Value::Temporal(t))
}

pub(super) fn time_of_day(nanos: i64) -> Option<i64> {
    (0..NANOS_PER_DAY).contains(&nanos).then_some(nanos)
}

/// `days` if its year is within the supported range.
pub(super) fn check_days(days: i64) -> Option<i64> {
    let lowest = temporal::days_from_civil(-temporal::MAX_YEAR, 1, 1);
    let highest = temporal::days_from_civil(temporal::MAX_YEAR, 12, 31);
    (lowest..=highest).contains(&days).then_some(days)
}

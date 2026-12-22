//! Little-endian binary encoding for snapshots and the write-ahead log.
//!
//! * Fixed-width integers, length-prefixed strings and sequences, one tag byte per
//!   [`Value`].
//! * Every decode is bounds-checked and returns [`Error::Storage`] on bad input, never
//!   panics.

use std::collections::BTreeMap;

use crate::spatial::{Crs, Point};
use crate::{Error, NodeId, Path, RelId, Result, Series, SeriesBuilder, Temporal, Tz, Value};

#[derive(Default)]
pub(crate) struct Encoder {
    pub buf: Vec<u8>,
}

impl Encoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn len(&mut self, n: usize) {
        self.u64(n as u64);
    }

    pub fn bool(&mut self, v: bool) {
        self.u8(v as u8);
    }

    pub fn str(&mut self, s: &str) {
        self.len(s.len());
        self.buf.extend_from_slice(s.as_bytes());
    }

    pub fn strings(&mut self, items: &[String]) {
        self.len(items.len());
        for s in items {
            self.str(s);
        }
    }

    pub fn props(&mut self, props: &BTreeMap<String, Value>) {
        self.len(props.len());
        for (k, v) in props {
            self.str(k);
            self.value(v);
        }
    }

    pub fn value(&mut self, v: &Value) {
        match v {
            Value::Null => self.u8(0),
            Value::Bool(b) => {
                self.u8(1);
                self.bool(*b);
            }
            Value::Int(i) => {
                self.u8(2);
                self.u64(*i as u64);
            }
            Value::Float(f) => {
                self.u8(3);
                self.u64(f.to_bits());
            }
            Value::String(s) => {
                self.u8(4);
                self.str(s);
            }
            Value::List(items) => {
                self.u8(5);
                self.len(items.len());
                for i in items.iter() {
                    self.value(i);
                }
            }
            Value::Map(m) => {
                self.u8(6);
                self.props(m);
            }
            Value::Node(id) => {
                self.u8(7);
                self.u64(id.0);
            }
            Value::Rel(id) => {
                self.u8(8);
                self.u64(id.0);
            }
            Value::Path(p) => {
                self.u8(9);
                self.len(p.nodes.len());
                for n in &p.nodes {
                    self.u64(n.0);
                }
                self.len(p.rels.len());
                for r in &p.rels {
                    self.u64(r.0);
                }
            }
            Value::Temporal(t) => {
                self.u8(10);
                match *t {
                    Temporal::Date(d) => {
                        self.u8(1);
                        self.u64(d as u64);
                    }
                    Temporal::LocalTime(n) => {
                        self.u8(2);
                        self.u64(n as u64);
                    }
                    Temporal::Time { nanos, offset } => {
                        self.u8(3);
                        self.u64(nanos as u64);
                        self.u32(offset as u32);
                    }
                    Temporal::LocalDateTime { days, nanos } => {
                        self.u8(4);
                        self.u64(days as u64);
                        self.u64(nanos as u64);
                    }
                    Temporal::DateTime { days, nanos, offset, zone: None } => {
                        self.u8(5);
                        self.u64(days as u64);
                        self.u64(nanos as u64);
                        self.u32(offset as u32);
                    }
                    // The zone by name, so that the stored value outlives the order of
                    // zones in the database.
                    Temporal::DateTime { days, nanos, offset, zone: Some(z) } => {
                        self.u8(7);
                        self.u64(days as u64);
                        self.u64(nanos as u64);
                        self.u32(offset as u32);
                        self.str(z.name());
                    }
                    Temporal::Duration(d) => {
                        self.u8(6);
                        self.u64(d.months as u64);
                        self.u64(d.days as u64);
                        self.u64(d.seconds as u64);
                        self.u32(d.nanos as u32);
                    }
                }
            }
            Value::Point(p) => {
                self.u8(11);
                self.u8(p.crs().code());
                for c in p.coords() {
                    self.u64(c.to_bits());
                }
            }
            Value::Series(s) => {
                self.u8(12);
                self.series(s);
            }
        }
    }

    /// Column names, zone name (empty: none), number of points, times, then the values
    /// column by column, all uncompressed.
    fn series(&mut self, s: &Series) {
        self.len(s.names().len());
        for name in s.names() {
            self.str(name);
        }
        self.str(s.zone().map_or("", |z| z.name()));
        self.len(s.len());
        for t in s.times() {
            self.u64(t as u64);
        }
        for c in 0..s.names().len() {
            for v in s.values(c) {
                self.u64(v.to_bits());
            }
        }
    }
}

pub(crate) struct Decoder<'a> {
    buf: &'a [u8],
    pos: usize,
    /// Names what is being decoded, for error messages.
    what: What<'a>,
}

/// What a [`Decoder`] decodes, named only when an error needs it.
#[derive(Clone, Copy)]
enum What<'a> {
    Name(&'a str),
    /// A kind of numbered item, such as `"node blob"` and its number.
    Numbered(&'static str, u64),
}

impl std::fmt::Display for What<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            What::Name(s) => f.write_str(s),
            What::Numbered(kind, n) => write!(f, "{kind} {n}"),
        }
    }
}

impl<'a> Decoder<'a> {
    pub fn new(buf: &'a [u8], what: &'a str) -> Self {
        Decoder {
            buf,
            pos: 0,
            what: What::Name(what),
        }
    }

    /// A decoder of item `n` of a kind (`"node blob"`), named so only in errors.
    pub fn numbered(buf: &'a [u8], kind: &'static str, n: u64) -> Self {
        Decoder {
            buf,
            pos: 0,
            what: What::Numbered(kind, n),
        }
    }

    pub fn corrupt(&self, msg: impl std::fmt::Display) -> Error {
        Error::Storage(format!(
            "{} is corrupt at byte {}: {msg}",
            self.what, self.pos
        ))
    }

    pub fn is_empty(&self) -> bool {
        self.pos == self.buf.len()
    }

    /// The next `n` raw bytes.
    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        self.take(n)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.buf.len() - self.pos < n {
            return Err(self.corrupt("unexpected end of data"));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    /// A sequence length. Each element takes at least `min_size` bytes, so a length that
    /// cannot fit in the remaining input is rejected before anything is allocated.
    pub fn len(&mut self, min_size: usize) -> Result<usize> {
        let n = self.u64()?;
        let remaining = (self.buf.len() - self.pos) as u64;
        if n.saturating_mul(min_size.max(1) as u64) > remaining {
            return Err(self.corrupt(format!("length {n} exceeds the remaining data")));
        }
        Ok(n as usize)
    }

    pub fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            b => Err(self.corrupt(format!("invalid boolean {b}"))),
        }
    }

    pub fn str(&mut self) -> Result<String> {
        let n = self.len(1)?;
        let bytes = self.take(n)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| self.corrupt("invalid UTF-8"))
    }

    /// A string as a shared value: validated in place and allocated once.
    pub fn shared_str(&mut self) -> Result<std::sync::Arc<str>> {
        self.str_ref().map(Into::into)
    }

    /// A string, borrowed from the input.
    fn str_ref(&mut self) -> Result<&'a str> {
        let n = self.len(1)?;
        let bytes = self.take(n)?;
        std::str::from_utf8(bytes).map_err(|_| self.corrupt("invalid UTF-8"))
    }

    pub fn strings(&mut self) -> Result<Vec<String>> {
        let n = self.len(8)?;
        (0..n).map(|_| self.str()).collect()
    }

    pub fn props(&mut self) -> Result<BTreeMap<String, Value>> {
        let n = self.len(9)?;
        let mut out = BTreeMap::new();
        for _ in 0..n {
            let k = self.str()?;
            let v = self.value()?;
            out.insert(k, v);
        }
        Ok(out)
    }

    fn temporal(&mut self) -> Result<Temporal> {
        use crate::temporal::{Duration, MAX_YEAR, NANOS_PER_DAY, NANOS_PER_SECOND, days_from_civil};
        // Compared as ranges: arithmetic on an unchecked value may overflow.
        let days = |d: &Self, v: u64| -> Result<i64> {
            let v = v as i64;
            if (days_from_civil(-MAX_YEAR, 1, 1)..=days_from_civil(MAX_YEAR, 12, 31)).contains(&v) {
                Ok(v)
            } else {
                Err(d.corrupt(format!("date out of range ({v} days)")))
            }
        };
        let nanos = |d: &Self, v: u64| -> Result<i64> {
            let v = v as i64;
            if (0..NANOS_PER_DAY).contains(&v) {
                Ok(v)
            } else {
                Err(d.corrupt(format!("time of day out of range ({v} ns)")))
            }
        };
        let offset = |d: &Self, v: u32| -> Result<i32> {
            let o = v as i32;
            if (-18 * 3600..=18 * 3600).contains(&o) {
                Ok(o)
            } else {
                Err(d.corrupt(format!("UTC offset out of range ({o} s)")))
            }
        };
        Ok(match self.u8()? {
            1 => {
                let d = self.u64()?;
                Temporal::Date(days(self, d)?)
            }
            2 => {
                let n = self.u64()?;
                Temporal::LocalTime(nanos(self, n)?)
            }
            3 => {
                let (n, o) = (self.u64()?, self.u32()?);
                Temporal::Time {
                    nanos: nanos(self, n)?,
                    offset: offset(self, o)?,
                }
            }
            4 => {
                let (d, n) = (self.u64()?, self.u64()?);
                Temporal::LocalDateTime {
                    days: days(self, d)?,
                    nanos: nanos(self, n)?,
                }
            }
            5 => {
                let (d, n, o) = (self.u64()?, self.u64()?, self.u32()?);
                Temporal::DateTime {
                    days: days(self, d)?,
                    nanos: nanos(self, n)?,
                    offset: offset(self, o)?,
                    zone: None,
                }
            }
            7 => {
                let (d, n, o) = (self.u64()?, self.u64()?, self.u32()?);
                let name = self.str()?;
                let zone = crate::tz::Tz::find(&name).ok_or_else(|| self.corrupt(format!("unknown time zone `{name}`")))?;
                Temporal::DateTime {
                    days: days(self, d)?,
                    nanos: nanos(self, n)?,
                    offset: offset(self, o)?,
                    zone: Some(zone),
                }
            }
            6 => {
                let (months, d, seconds, n) = (self.u64()?, self.u64()?, self.u64()?, self.u32()?);
                if n as i64 >= NANOS_PER_SECOND {
                    return Err(self.corrupt(format!("duration nanoseconds out of range ({n})")));
                }
                Temporal::Duration(Duration {
                    months: months as i64,
                    days: d as i64,
                    seconds: seconds as i64,
                    nanos: n as i32,
                })
            }
            k => return Err(self.corrupt(format!("unknown temporal kind {k}"))),
        })
    }

    pub fn value(&mut self) -> Result<Value> {
        Ok(match self.u8()? {
            0 => Value::Null,
            1 => Value::Bool(self.bool()?),
            2 => Value::Int(self.u64()? as i64),
            3 => Value::Float(f64::from_bits(self.u64()?)),
            4 => Value::String(self.shared_str()?),
            5 => {
                let n = self.len(1)?;
                Value::list((0..n).map(|_| self.value()).collect::<Result<_>>()?)
            }
            6 => Value::map(self.props()?),
            7 => Value::Node(NodeId(self.u64()?)),
            8 => Value::Rel(RelId(self.u64()?)),
            9 => {
                let n = self.len(8)?;
                let nodes = (0..n)
                    .map(|_| self.u64().map(NodeId))
                    .collect::<Result<_>>()?;
                let n = self.len(8)?;
                let rels = (0..n)
                    .map(|_| self.u64().map(RelId))
                    .collect::<Result<_>>()?;
                Value::Path(Path { nodes, rels })
            }
            10 => Value::Temporal(self.temporal()?),
            11 => Value::Point(self.point()?),
            12 => Value::from(self.series()?),
            t => return Err(self.corrupt(format!("unknown value tag {t}"))),
        })
    }

    /// Reads past one value, checking it exactly as [`Decoder::value`] does, but without
    /// building it.
    pub fn skip_value(&mut self) -> Result<()> {
        match self.u8()? {
            0 => {}
            1 => {
                self.bool()?;
            }
            2 | 3 | 7 | 8 => {
                self.u64()?;
            }
            4 => {
                self.str_ref()?;
            }
            5 => {
                let n = self.len(1)?;
                for _ in 0..n {
                    self.skip_value()?;
                }
            }
            6 => {
                let n = self.len(9)?;
                for _ in 0..n {
                    self.str_ref()?;
                    self.skip_value()?;
                }
            }
            9 => {
                for _ in 0..2 {
                    let n = self.len(8)?;
                    self.take(n * 8)?;
                }
            }
            10 => {
                self.temporal()?;
            }
            11 => {
                self.point()?;
            }
            12 => {
                self.series()?;
            }
            t => return Err(self.corrupt(format!("unknown value tag {t}"))),
        }
        Ok(())
    }

    fn series(&mut self) -> Result<Series> {
        let n = self.len(8)?;
        let names = (0..n).map(|_| self.shared_str()).collect::<Result<Vec<_>>>()?;
        let zone = match self.str_ref()? {
            "" => None,
            name => Some(Tz::find(name).ok_or_else(|| self.corrupt(format!("unknown time zone `{name}`")))?),
        };
        let mut b = SeriesBuilder::new(names).map_err(|e| self.corrupt(e))?.zone(zone);
        // `len` has checked that the times and every column fit in the input.
        let points = self.len(n.saturating_add(1).saturating_mul(8))?;
        let times = self.take(points * 8)?;
        let columns = (0..n).map(|_| self.take(points * 8)).collect::<Result<Vec<_>>>()?;
        let word = |bytes: &[u8], i: usize| u64::from_le_bytes(bytes[i * 8..][..8].try_into().unwrap());
        let mut values = vec![0.0; n];
        let mut last = None;
        for i in 0..points {
            let time = word(times, i) as i64;
            if last.is_some_and(|last| last >= time) {
                return Err(self.corrupt("series times are not ascending"));
            }
            last = Some(time);
            for (v, column) in values.iter_mut().zip(&columns) {
                *v = f64::from_bits(word(column, i));
            }
            b.push(time, &values)?;
        }
        b.finish()
    }

    fn point(&mut self) -> Result<Point> {
        let code = self.u8()?;
        let crs =
            Crs::from_code(code).ok_or_else(|| self.corrupt(format!("unknown coordinate reference system {code}")))?;
        let mut coords = [0.0; 3];
        for c in &mut coords[..crs.dims()] {
            *c = f64::from_bits(self.u64()?);
        }
        Point::new(crs, &coords[..crs.dims()]).map_err(|e| self.corrupt(format!("invalid point: {e}")))
    }
}

/// Tables for [`crc32`]: `[0]` is the byte-at-a-time table; `[k]` advances a byte's CRC
/// by `k` more zero bytes, so eight bytes are folded in with eight lookups at once.
const CRC_TABLES: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut i = 0;
    while i < 256 {
        let mut k = 1;
        while k < 8 {
            let prev = t[k - 1][i];
            t[k][i] = (prev >> 8) ^ t[0][(prev & 0xFF) as usize];
            k += 1;
        }
        i += 1;
    }
    t
};

/// CRC-32 (IEEE 802.3, reflected, polynomial 0xEDB88320), eight bytes at a time
/// ("slicing-by-8").
pub(crate) fn crc32(data: &[u8]) -> u32 {
    let t = &CRC_TABLES;
    let mut crc = !0u32;
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let lo = u32::from_le_bytes([c[0], c[1], c[2], c[3]]) ^ crc;
        let hi = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        crc = t[7][(lo & 0xFF) as usize]
            ^ t[6][((lo >> 8) & 0xFF) as usize]
            ^ t[5][((lo >> 16) & 0xFF) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][(hi & 0xFF) as usize]
            ^ t[2][((hi >> 8) & 0xFF) as usize]
            ^ t[1][((hi >> 16) & 0xFF) as usize]
            ^ t[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        crc = t[0][((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

/// The bytes a log record's header takes: the payload's length (u32 LE), then its
/// CRC-32 (u32 LE).
pub(crate) const FRAME_HEADER: usize = 8;

/// Frames a log record built after [`FRAME_HEADER`] bytes of room at the start of
/// `buf`, writing the header there, so the payload need not be copied after one.
/// `false` if the payload is too long for a record.
pub(crate) fn frame_in_place(buf: &mut [u8]) -> bool {
    let (head, payload) = buf.split_at_mut(FRAME_HEADER);
    let Ok(len) = u32::try_from(payload.len()) else {
        return false;
    };
    head[..4].copy_from_slice(&len.to_le_bytes());
    head[4..].copy_from_slice(&crc32(payload).to_le_bytes());
    true
}

/// Frames a log record: the payload's length (u32 LE), its CRC-32 (u32 LE), then the
/// payload, as [`Records`] reads it back. `None` if the payload is too long for a record.
#[cfg(test)]
pub(crate) fn frame(payload: &[u8]) -> Option<Vec<u8>> {
    let mut buf = vec![0; FRAME_HEADER];
    buf.extend_from_slice(payload);
    frame_in_place(&mut buf).then_some(buf)
}

/// The log records [`frame`] wrote, from byte `start` of a log: `(offset, payload)` for
/// each complete record, stopping at the first torn one (cut short or failing its CRC),
/// as a crash in the middle of an append leaves it.
pub(crate) struct Records<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Records<'a> {
    pub(crate) fn new(bytes: &'a [u8], start: usize) -> Self {
        Records { bytes, pos: start }
    }

    /// The end of the last record read: once iteration has stopped, the length of the
    /// log's valid prefix.
    pub(crate) fn end(&self) -> usize {
        self.pos
    }
}

impl<'a> Iterator for Records<'a> {
    type Item = (usize, &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        let rest = self.bytes.get(self.pos..)?;
        let header = rest.get(..8)?;
        let len = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
        let crc = u32::from_le_bytes(header[4..].try_into().unwrap());
        let payload = rest.get(8..8usize.checked_add(len)?)?;
        if crc32(payload) != crc {
            return None;
        }
        let at = self.pos;
        self.pos += 8 + len;
        Some((at, payload))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_stop_at_a_torn_tail() {
        let mut log = b"MAGIC".to_vec();
        log.extend(frame(b"one").unwrap());
        log.extend(frame(b"").unwrap());
        log.extend(frame(b"three").unwrap());
        let whole = log.len();
        let read = |log: &[u8]| {
            let mut r = Records::new(log, 5);
            let got: Vec<(usize, Vec<u8>)> = r.by_ref().map(|(at, p)| (at, p.to_vec())).collect();
            (got, r.end())
        };
        let (got, end) = read(&log);
        assert_eq!(got, [(5, b"one".to_vec()), (16, vec![]), (24, b"three".to_vec())]);
        assert_eq!(end, whole);
        // Cut anywhere inside the last record: the first two remain.
        for cut in 24..whole {
            assert_eq!(read(&log[..cut]).1, 24, "cut at {cut}");
        }
        // A flipped payload byte fails the CRC.
        log[whole - 1] ^= 1;
        assert_eq!(read(&log), (got[..2].to_vec(), 24));
        // A length past the end of the log, even one that would overflow.
        let mut huge = b"MAGIC".to_vec();
        huge.extend(u32::MAX.to_le_bytes());
        huge.extend([0; 4]);
        assert_eq!(read(&huge), (vec![], 5));
    }

    #[test]
    fn crc32_known_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
        // Eight bytes at a time agrees with one bit at a time, at every length and
        // alignment of the tail.
        let bitwise = |data: &[u8]| {
            let mut crc = !0u32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
                }
            }
            !crc
        };
        let data: Vec<u8> = (0..300u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        for len in 0..data.len() {
            assert_eq!(crc32(&data[..len]), bitwise(&data[..len]), "length {len}");
            assert_eq!(crc32(&data[len..]), bitwise(&data[len..]), "from {len}");
        }
    }

    #[test]
    fn values_round_trip() {
        let mut m = BTreeMap::new();
        m.insert("k".to_string(), Value::list(vec![1.into(), "x".into()]));
        let values = vec![
            Value::Null,
            true.into(),
            (-7i64).into(),
            Value::Float(-0.5),
            "héllo".into(),
            Value::map(m),
            Value::Node(NodeId(3)),
            Value::Rel(RelId(4)),
            Value::Path(Path {
                nodes: vec![NodeId(1), NodeId(2)],
                rels: vec![RelId(9)],
            }),
        ];
        let mut e = Encoder::new();
        for v in &values {
            e.value(v);
        }
        let mut d = Decoder::new(&e.buf, "test");
        for v in &values {
            assert_eq!(&d.value().unwrap(), v);
        }
        assert!(d.is_empty());
    }

    #[test]
    fn skipping_reads_what_decoding_reads() {
        let mut m = BTreeMap::new();
        m.insert("k".to_string(), Value::list(vec![1.into(), "x".into(), Value::Float(2.5)]));
        let values = vec![
            Value::Null,
            false.into(),
            "héllo".into(),
            Value::map(m),
            Value::Path(Path {
                nodes: vec![NodeId(1), NodeId(2)],
                rels: vec![RelId(9)],
            }),
            Value::Temporal(Temporal::Date(19_000)),
            Value::Point(Point::new(Crs::Cartesian3D, &[1.0, 2.0, 3.0]).unwrap()),
            Value::Rel(RelId(4)),
        ];
        for v in &values {
            let mut e = Encoder::new();
            e.value(v);
            let mut d = Decoder::new(&e.buf, "test");
            d.skip_value().unwrap();
            assert!(d.is_empty(), "{v}");
        }

        // A value that does not decode does not skip either.
        let mut e = Encoder::new();
        e.value(&Value::list(vec!["ok".into(), "xy".into()]));
        let bad = e.buf.len() - 1;
        e.buf[bad] = 0xff;
        assert!(Decoder::new(&e.buf, "test").value().is_err());
        assert!(Decoder::new(&e.buf, "test").skip_value().is_err());
    }

    #[test]
    fn truncated_input_is_an_error() {
        let mut e = Encoder::new();
        e.str("hello");
        let mut d = Decoder::new(&e.buf[..6], "test");
        assert!(matches!(d.str(), Err(Error::Storage(_))));
    }

    fn series(points: usize, zone: Option<Tz>) -> Series {
        let mut b = SeriesBuilder::new(["open", "close"]).unwrap().zone(zone);
        for i in 0..points {
            let gap = if i % 3 == 0 { f64::NAN } else { -0.0 };
            b.push(i as i64 * 1_000 - 5_000, &[i as f64, gap]).unwrap();
        }
        b.finish().unwrap()
    }

    #[test]
    fn series_round_trip() {
        for points in [0, 1, 1024, 2500] {
            let v = Value::from(series(points, Tz::find("Europe/Prague")));
            let mut e = Encoder::new();
            e.value(&v);
            let mut d = Decoder::new(&e.buf, "test");
            assert_eq!(d.value().unwrap(), v);
            assert!(d.is_empty());
            let mut d = Decoder::new(&e.buf, "test");
            d.skip_value().unwrap();
            assert!(d.is_empty());
        }
    }

    #[test]
    fn corrupt_series_are_errors() {
        let mut e = Encoder::new();
        e.value(&Value::from(series(3, None)));
        let good = e.buf;
        for cut in 0..good.len() {
            assert!(matches!(Decoder::new(&good[..cut], "test").value(), Err(Error::Storage(_))), "cut at {cut}");
        }
        // The first of three times, moved after the second.
        let times = good.len() - 3 * 3 * 8;
        let mut bad = good.clone();
        bad[times..times + 8].copy_from_slice(&i64::MAX.to_le_bytes());
        assert!(matches!(Decoder::new(&bad, "test").value(), Err(Error::Storage(_))));
        // No columns, and more points than there is input.
        for (columns, points) in [(0u64, 0u64), (0, u64::MAX), (u64::MAX, 0)] {
            let mut e = Encoder::new();
            e.u8(12);
            e.u64(columns);
            e.str("");
            e.u64(points);
            assert!(matches!(Decoder::new(&e.buf, "test").value(), Err(Error::Storage(_))));
        }
    }

    /// Found by the `storage` fuzz target: a UTC offset of `i32::MIN` overflowed the check
    /// of its range.
    #[test]
    fn temporal_values_are_range_checked() {
        use crate::temporal::{MAX_YEAR, days_from_civil};
        let datetime = |days: i64, offset: i32| {
            let mut e = Encoder::new();
            e.value(&Value::Temporal(Temporal::DateTime { days, nanos: 0, offset, zone: None }));
            Decoder::new(&e.buf, "test").value()
        };
        for offset in [-18 * 3600, 0, 18 * 3600] {
            assert!(datetime(0, offset).is_ok(), "{offset}");
        }
        for offset in [i32::MIN, -18 * 3600 - 1, 18 * 3600 + 1, i32::MAX] {
            assert!(matches!(datetime(0, offset), Err(Error::Storage(_))), "{offset}");
        }
        let (first, last) = (days_from_civil(-MAX_YEAR, 1, 1), days_from_civil(MAX_YEAR, 12, 31));
        for days in [first, 0, last] {
            assert!(datetime(days, 0).is_ok(), "{days}");
        }
        for days in [i64::MIN, first - 1, last + 1, i64::MAX] {
            assert!(matches!(datetime(days, 0), Err(Error::Storage(_))), "{days}");
        }
    }
}

//! Little-endian binary encoding for snapshots and the write-ahead log.
//!
//! * Fixed-width integers, length-prefixed strings and sequences, one tag byte per
//!   [`Value`].
//! * Every decode is bounds-checked and returns [`Error::Storage`] on bad input, never
//!   panics.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::interrupt::{self, Check};
use crate::series::compress::{BLOCK_HEADER, Block, write_times, write_values};
use crate::series::{CHUNK_POINTS, Chunk, check_names};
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

    pub fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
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
                let written = self.series(s, &|| Ok(()));
                debug_assert!(written.is_ok(), "only a check fails");
            }
        }
    }

    /// [`Self::value`], which stops in a long series when this thread's
    /// [`check`](interrupt::check) fails. What is written is then of no use.
    pub fn checked_value(&mut self, v: &Value) -> Result<()> {
        match v {
            Value::Series(s) => self.series(s, &interrupt::check)?,
            v => self.value(v),
        }
        Ok(())
    }

    /// Column names, zone name (empty: none), number of chunks, then the chunks as the
    /// series has them. Equal series split into other chunks give other bytes.
    ///
    /// (Tag 12, only read: names, zone name, number of points, times, then the values column
    /// by column, all uncompressed.)
    fn series(&mut self, s: &Series, check: Check<'_>) -> Result<()> {
        self.u8(13);
        self.series_head(s.names(), s.zone());
        self.len(s.chunks().len());
        for chunk in s.chunks() {
            check()?;
            self.chunk(chunk, s.names().len());
        }
        Ok(())
    }

    /// The column names and the time zone of a series.
    pub fn series_head(&mut self, names: &[Arc<str>], zone: Option<Tz>) {
        self.len(names.len());
        for name in names {
            self.str(name);
        }
        self.str(zone.map_or("", |z| z.name()));
    }

    /// Number of points (`u16`), a block of the times, then one per column (see
    /// [`compress`](crate::series::compress)). Needs nothing outside it to be decoded but
    /// the number of columns.
    pub fn chunk(&mut self, chunk: &Chunk, columns: usize) {
        self.u16(chunk.len() as u16);
        write_times(chunk.times(), &mut self.buf);
        for c in 0..columns {
            write_values(chunk.column(c), &mut self.buf);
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

    /// How many bytes were read.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Reads past the next byte if it is `tag`.
    pub fn skip_tag(&mut self, tag: u8) -> bool {
        let is = self.buf.get(self.pos) == Some(&tag);
        self.pos += usize::from(is);
        is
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

    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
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
            12 => Value::from(self.uncompressed_series()?),
            13 => Value::from(self.series()?),
            t => return Err(self.corrupt(format!("unknown value tag {t}"))),
        })
    }

    /// Reads past one value, checking it as [`Decoder::value`] does, but without building
    /// it. Of a series, the compressed points are not checked, only their lengths.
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
                self.uncompressed_series()?;
            }
            13 => self.skip_series()?,
            t => return Err(self.corrupt(format!("unknown value tag {t}"))),
        }
        Ok(())
    }

    /// A series' column names and time zone.
    pub fn series_head(&mut self) -> Result<SeriesHead> {
        let n = self.len(8)?;
        let names = (0..n)
            .map(|_| self.shared_str())
            .collect::<Result<Arc<[_]>>>()?;
        check_names(&names).map_err(|e| self.corrupt(e))?;
        let zone = match self.str_ref()? {
            "" => None,
            name => Some(Tz::find(name).ok_or_else(|| self.corrupt(format!("unknown time zone `{name}`")))?),
        };
        Ok((names, zone))
    }

    /// The number of chunks of a series with `columns` columns.
    fn chunk_count(&mut self, columns: usize) -> Result<usize> {
        // The number of points, and the headers of the blocks.
        self.len(
            columns
                .saturating_add(1)
                .saturating_mul(BLOCK_HEADER)
                .saturating_add(2),
        )
    }

    fn series(&mut self) -> Result<Series> {
        let (names, zone) = self.series_head()?;
        let mut chunks: Vec<Arc<Chunk>> = Vec::new();
        for _ in 0..self.chunk_count(names.len())? {
            interrupt::check()?;
            let chunk = self.chunk(names.len())?;
            if chunks
                .last()
                .is_some_and(|last| last.last_time() >= chunk.first_time())
            {
                return Err(self.corrupt("series times are not ascending"));
            }
            chunks.push(Arc::new(chunk));
        }
        Ok(Series::from_chunks(names, zone, chunks))
    }

    /// A chunk of a series with `columns` columns ([`Encoder::chunk`]).
    pub fn chunk(&mut self, columns: usize) -> Result<Chunk> {
        let points = self.chunk_points()?;
        let times = self
            .block(points)?
            .times(points)
            .map_err(|e| self.corrupt(e))?;
        let columns = (0..columns)
            .map(|_| {
                self.block(points)?
                    .values(points)
                    .map_err(|e| self.corrupt(e))
            })
            .collect::<Result<_>>()?;
        Ok(Chunk::new(times, columns))
    }

    /// Reads past a series, block by block.
    fn skip_series(&mut self) -> Result<()> {
        let (names, _) = self.series_head()?;
        for _ in 0..self.chunk_count(names.len())? {
            let points = self.chunk_points()?;
            for _ in 0..=names.len() {
                self.block(points)?;
            }
        }
        Ok(())
    }

    fn chunk_points(&mut self) -> Result<usize> {
        let points = self.u16()?.into();
        match (1..=CHUNK_POINTS).contains(&points) {
            true => Ok(points),
            false => Err(self.corrupt(format!("series chunk of {points} points"))),
        }
    }

    /// The times or one column of a chunk of `points` points.
    fn block(&mut self, points: usize) -> Result<Block<'a>> {
        let (encoding, len) = Block::header(self.take(BLOCK_HEADER)?.try_into().unwrap());
        let data = self.take(len)?;
        Block::new(encoding, data, points).map_err(|e| self.corrupt(e))
    }

    /// A series as it was stored before compression (tag 12, see [`Encoder::series`]).
    fn uncompressed_series(&mut self) -> Result<Series> {
        let (names, zone) = self.series_head()?;
        let n = names.len();
        let mut b = SeriesBuilder::new(names.iter().cloned())
            .map_err(|e| self.corrupt(e))?
            .zone(zone);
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

/// A value as a property holds it (see [`crate::fuzzing`]). What decodes must also be
/// skipped, to the same end, and be the same when written and read again.
#[cfg(feature = "fuzzing")]
pub(crate) fn fuzz_value(bytes: &[u8]) {
    let mut d = Decoder::new(bytes, "value");
    let mut skipped = Decoder::new(bytes, "value");
    let (value, skip) = (d.value(), skipped.skip_value());
    let Ok(value) = value else { return };
    assert!(skip.is_ok() && skipped.pos == d.pos);
    // Compared as bytes, in which a NaN is equal to itself.
    let encode = |v: &Value| {
        let mut e = Encoder::new();
        e.value(v);
        e.buf
    };
    let written = encode(&value);
    let again = Decoder::new(&written, "value")
        .value()
        .expect("a written value");
    assert!(encode(&again) == written);
}

/// A series' column names and time zone.
pub(crate) type SeriesHead = (Arc<[Arc<str>]>, Option<Tz>);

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
    use crate::rng::SplitMix64;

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

    /// `s` under tag 12, as stores held series before compression.
    fn uncompressed(s: &Series) -> Vec<u8> {
        let mut e = Encoder::new();
        e.u8(12);
        e.len(s.names().len());
        for name in s.names() {
            e.str(name);
        }
        e.str(s.zone().map_or("", |z| z.name()));
        e.len(s.len());
        for t in s.times() {
            e.u64(t as u64);
        }
        for c in 0..s.names().len() {
            for v in s.values(c) {
                e.u64(v.to_bits());
            }
        }
        e.buf
    }

    fn compressed(s: &Series) -> Vec<u8> {
        let mut e = Encoder::new();
        e.value(&Value::from(s.clone()));
        assert_eq!(e.buf[0], 13);
        e.buf
    }

    /// Everything a series holds, values by their bits, which `==` does not tell apart.
    type Exact = (Vec<Arc<str>>, Option<Tz>, Vec<i64>, Vec<Vec<u64>>);

    fn exact(s: &Series) -> Exact {
        let column = |c| s.values(c).map(f64::to_bits).collect();
        (
            s.names().to_vec(),
            s.zone(),
            s.times().collect(),
            (0..s.names().len()).map(column).collect(),
        )
    }

    /// Decodes and skips `s` in both encodings.
    #[track_caller]
    fn check_series(s: &Series) {
        for buf in [compressed(s), uncompressed(s)] {
            let mut d = Decoder::new(&buf, "test");
            let Value::Series(back) = d.value().unwrap() else {
                panic!("not a series")
            };
            assert!(d.is_empty());
            assert!(
                exact(&back) == exact(s),
                "tag {}: {back} is not {s}",
                buf[0]
            );
            let mut d = Decoder::new(&buf, "test");
            d.skip_value().unwrap();
            assert!(d.is_empty());
        }
    }

    #[test]
    fn series_round_trip() {
        for points in [0, 1, 2, 1023, 1024, 1025, 2500] {
            check_series(&series(points, Tz::find("Europe/Prague")));
        }
    }

    #[test]
    fn random_series_round_trip() {
        let mut rng = SplitMix64::new(5);
        for columns in [1, 2, 7] {
            let names: Vec<String> = (0..columns).map(|c| format!("sloupec č. {c}")).collect();
            for points in [3, 1500, 5000] {
                let mut b = SeriesBuilder::new(names.clone()).unwrap();
                for _ in 0..points {
                    let values: Vec<f64> = (0..columns)
                        .map(|c| match c % 3 {
                            0 => f64::from_bits(rng.next_u64()),
                            1 => rng.below(100_000) as f64 / 100.0,
                            _ => [f64::NAN, 1.0, -0.0][rng.below(3)],
                        })
                        .collect();
                    b.push(rng.next_u64() as i64, &values).unwrap();
                }
                check_series(&b.finish().unwrap());
            }
        }
    }

    #[test]
    fn extreme_series_round_trip() {
        let specials = [
            f64::from_bits(0x7FF0_0000_0000_0001),
            f64::from_bits(0xFFFF_FFFF_FFFF_FFFF),
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::from_bits(1),
            0.0,
        ];
        let mut b = SeriesBuilder::new(["v"]).unwrap();
        for (t, v) in [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX]
            .into_iter()
            .zip(specials)
        {
            b.push(t, &[v]).unwrap();
        }
        check_series(&b.finish().unwrap());
        // Enough points that the times are compressed, with a step past `i64::MAX`.
        let mut b = SeriesBuilder::new(["v"]).unwrap();
        for i in 0..500 {
            b.push(i64::MIN + i, &[specials[i as usize % 7]]).unwrap();
            b.push(i64::MAX - i, &[specials[i as usize % 7]]).unwrap();
        }
        check_series(&b.finish().unwrap());
    }

    /// Chunks are stored as they are: a slice keeps its short ones.
    #[test]
    fn slices_round_trip() {
        let cut = series(3000, None).slice(10..2060);
        check_series(&cut);
        let buf = compressed(&cut);
        let Value::Series(back) = Decoder::new(&buf, "test").value().unwrap() else {
            panic!("not a series")
        };
        let lens = |s: &Series| s.chunks().iter().map(|c| c.len()).collect::<Vec<_>>();
        assert_eq!(lens(&back), [1014, 1024, 12]);
    }

    /// Bytes that a build before compression wrote.
    #[test]
    fn uncompressed_series_still_decode() {
        #[rustfmt::skip]
        let stored = [
            12, // the tag
            2, 0, 0, 0, 0, 0, 0, 0, // two columns, "a" and "bc"
            1, 0, 0, 0, 0, 0, 0, 0, 97,
            2, 0, 0, 0, 0, 0, 0, 0, 98, 99,
            13, 0, 0, 0, 0, 0, 0, 0, 69, 117, 114, 111, 112, 101, 47, 80, 114, 97, 103, 117, 101, // Europe/Prague
            2, 0, 0, 0, 0, 0, 0, 0, // two points
            255, 255, 255, 255, 255, 255, 255, 255,
            0, 0, 42, 54, 254, 156, 151, 23,
            0, 0, 0, 0, 0, 0, 248, 63, // a
            0, 0, 0, 0, 0, 0, 0, 128,
            0, 0, 0, 0, 0, 0, 248, 127, // bc
            0, 0, 0, 0, 0, 0, 240, 127,
        ];
        let mut b = SeriesBuilder::new(["a", "bc"])
            .unwrap()
            .zone(Tz::find("Europe/Prague"));
        b.push(-1, &[1.5, f64::NAN]).unwrap();
        b.push(1_700_000_000_000_000_000, &[-0.0, f64::INFINITY])
            .unwrap();
        let s = b.finish().unwrap();
        let mut d = Decoder::new(&stored, "test");
        let Value::Series(back) = d.value().unwrap() else {
            panic!("not a series")
        };
        assert!(d.is_empty());
        assert_eq!(exact(&back), exact(&s));
        let mut d = Decoder::new(&stored, "test");
        d.skip_value().unwrap();
        assert!(d.is_empty());
    }

    /// The stored form of a small series, byte by byte, and that the seed of the `storage`
    /// fuzz target decodes. Stores hold these bytes: they must not change.
    #[test]
    fn the_stored_form_of_a_series() {
        let mut b = SeriesBuilder::new(["v"]).unwrap();
        for (i, v) in [2.0, 2.0, 3.0, 2.0].into_iter().enumerate() {
            b.push(i as i64 * 60, &[v]).unwrap();
        }
        let s = b.finish().unwrap();
        let stored = compressed(&s);
        #[rustfmt::skip]
        let expected = [
            13, // the tag
            1, 0, 0, 0, 0, 0, 0, 0, // one column, "v"
            1, 0, 0, 0, 0, 0, 0, 0, 118,
            0, 0, 0, 0, 0, 0, 0, 0, // no time zone
            1, 0, 0, 0, 0, 0, 0, 0, // one chunk
            4, 0, // of four points
            1, 19, 0, // times as changes of their steps, 19 bytes
            0, 0, 0, 0, 0, 0, 0, 0, // the first time
            0, 0, 0, 0, 0, 0, 0, 60, // the unit
            2, 2, // the widths
            0b1010_0000, // 10 10: a step of 1 more than 0; 0 0: no change twice
            1, 11, 0, // values as their XOR with the one before, 11 bytes
            64, 0, 0, 0, 0, 0, 0, 0, // 2.0
            0b0110_1100, 0b0000_0011, 0b0100_0000, // 0: the same; 11 01100 000000 1: a new window; 10 1
        ];
        assert_eq!(stored, expected);
        check_series(&s);

        let seed = include_bytes!("../../../fuzz/seeds/storage/value-series.bin");
        let mut d = Decoder::new(&seed[1..], "test");
        let Value::Series(s) = d.value().unwrap() else { panic!("not a series") };
        assert!(d.is_empty());
        assert_eq!((seed[1], s.len(), s.chunks().len()), (13, 120, 2));
        assert!(compressed(&s) == seed[1..]);
    }

    #[test]
    fn corrupt_series_are_errors() {
        let error = |buf: &[u8]| match Decoder::new(buf, "test").value() {
            Err(Error::Storage(e)) => e,
            other => panic!("{other:?}"),
        };
        for s in [series(3, None), series(300, None)] {
            for good in [compressed(&s), uncompressed(&s)] {
                for cut in 0..good.len() {
                    error(&good[..cut]);
                    assert!(matches!(
                        Decoder::new(&good[..cut], "test").skip_value(),
                        Err(Error::Storage(_))
                    ));
                }
            }
        }
        // The first of three uncompressed times, moved after the second.
        let mut bad = uncompressed(&series(3, None));
        let times = bad.len() - 3 * 3 * 8;
        bad[times..times + 8].copy_from_slice(&i64::MAX.to_le_bytes());
        assert!(error(&bad).contains("ascending"));
        // No columns, and more points or chunks than there is input.
        for tag in [12, 13] {
            for (columns, count) in [(0u64, 0u64), (0, u64::MAX), (u64::MAX, 0)] {
                let mut e = Encoder::new();
                e.u8(tag);
                e.u64(columns);
                e.str("");
                e.u64(count);
                error(&e.buf);
            }
        }

        // Chunks of one column: the number of points as stored, then the chunk's times.
        let chunks = |chunks: &[(u16, &[i64])]| {
            let mut e = Encoder::new();
            e.u8(13);
            e.len(1);
            e.str("v");
            e.str("");
            e.len(chunks.len());
            for (points, times) in chunks {
                e.u16(*points);
                write_times(times, &mut e.buf);
                write_values(&vec![0.0; times.len()], &mut e.buf);
            }
            e.buf
        };
        let long: Vec<i64> = (0..1025).collect();
        assert!(
            Decoder::new(&chunks(&[(2, &[1, 2]), (1, &[3])]), "test")
                .value()
                .is_ok()
        );
        assert!(
            error(&chunks(&[(2, &[1, 2]), (1, &[2])])).contains("ascending"),
            "chunks that overlap"
        );
        assert!(error(&chunks(&[(0, &[1])])).contains("chunk of 0 points"));
        assert!(error(&chunks(&[(1025, &long)])).contains("chunk of 1025 points"));
        assert!(error(&chunks(&[(1, &[1, 2])])).contains("wrong length"));
    }

    /// No change of one byte panics, and what still decodes is a valid series.
    #[test]
    fn changed_series_decode_or_fail() {
        let mut rng = SplitMix64::new(6);
        let mut b = SeriesBuilder::new(["price", "noise"]).unwrap();
        let mut time = 0;
        for i in 0..200 {
            time += 1 + rng.below(1000) as i64;
            b.push(time, &[rng.below(500) as f64 / 100.0, i as f64])
                .unwrap();
        }
        let good = compressed(&b.finish().unwrap());
        for at in 1..good.len() {
            for _ in 0..8 {
                let mut bad = good.clone();
                bad[at] ^= 1 + rng.below(255) as u8;
                match Decoder::new(&bad, "test").value() {
                    Ok(Value::Series(s)) => {
                        assert!(s.times().is_sorted_by(|a, b| a < b));
                        assert!(Decoder::new(&bad, "test").skip_value().is_ok());
                    }
                    Err(Error::Storage(_)) => {}
                    other => panic!("byte {at}: {other:?}"),
                }
            }
        }
    }

    /// Sizes and speeds of stored series, against the uncompressed encoding. In release:
    /// `cargo test --release -p graphbuff-core series_sizes -- --ignored --nocapture`.
    #[test]
    #[ignore = "prints measurements"]
    fn series_sizes() {
        use std::hint::black_box;
        use std::time::Instant;
        const POINTS: usize = 102_400;
        const MINUTE: i64 = 60_000_000_000;
        const START: i64 = 1_700_000_000_000_000_000;
        let mut rng = SplitMix64::new(7);
        let mut unit = move || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        fn normal(unit: &mut impl FnMut() -> f64) -> f64 {
            (-2.0 * (1.0 - unit()).ln()).sqrt() * (std::f64::consts::TAU * unit()).cos()
        }
        let cents = |v: f64| (v * 100.0).round() / 100.0;
        let regular = |i: usize| START + i as i64 * MINUTE;
        let build = |names: &[&str], point: &mut dyn FnMut(usize) -> (i64, Vec<f64>)| {
            let mut b = SeriesBuilder::new(names.iter().copied()).unwrap();
            for i in 0..POINTS {
                let (time, values) = point(i);
                b.push(time, &values).unwrap();
            }
            b.finish().unwrap()
        };

        // A random walk per price: each minute moves by a normal step of deviation `sd`;
        // high and low are up to `sd` beyond open and close, the volume a skewed integer.
        let mut ohlcv = |start: f64, sd: f64| {
            let mut last = start;
            build(&["open", "high", "low", "close", "volume"], &mut |i| {
                let open = last;
                let close = cents(open + normal(&mut unit) * sd);
                let high = cents(open.max(close) + unit() * sd);
                let low = cents(open.min(close) - unit() * sd);
                last = close;
                (
                    regular(i),
                    vec![open, high, low, close, (unit() * unit() * 20_000.0).round()],
                )
            })
        };
        let mut all = vec![("OHLCV, price 150, sd 0.05", ohlcv(150.0, 0.05))];
        all.push(("OHLCV, price 60000, sd 30", ohlcv(60_000.0, 30.0)));
        // A daily wave of 5 degrees and a small random walk.
        let mut walk = 20.0;
        let mut sensor = |round: bool| {
            build(&["v"], &mut |i| {
                walk += normal(&mut unit) * 0.002;
                let v = walk + 5.0 * (i as f64 / 1440.0 * std::f64::consts::TAU).sin();
                (
                    regular(i),
                    vec![if round { (v * 10.0).round() / 10.0 } else { v }],
                )
            })
        };
        all.push(("sensor, 1 decimal", sensor(true)));
        all.push(("sensor, full precision", sensor(false)));
        // Exponential steps of 5 s on average, in whole units; the value is always 1.
        for (name, unit_nanos) in [
            ("irregular times, ms", 1_000_000),
            ("irregular times, ns", 1),
        ] {
            let mut time = START;
            all.push((
                name,
                build(&["v"], &mut |_| {
                    time += (1 + (-(1.0 - unit()).ln() * 5e9) as i64 / unit_nanos) * unit_nanos;
                    (time, vec![1.0])
                }),
            ));
        }
        all.push((
            "uniform floats in 0..1",
            build(&["v"], &mut |i| (regular(i), vec![unit()])),
        ));
        let mut any = SplitMix64::new(8);
        all.push((
            "floats of random bits",
            build(&["v"], &mut |i| {
                (regular(i), vec![f64::from_bits(any.next_u64())])
            }),
        ));

        // The best of some runs, as MB/s of uncompressed points.
        let speed = |bytes: usize, run: &mut dyn FnMut()| {
            let best = (0..15)
                .map(|_| {
                    let start = Instant::now();
                    run();
                    start.elapsed()
                })
                .min()
                .unwrap();
            bytes as f64 / 1e6 / best.as_secs_f64()
        };
        println!(
            "| {:26} | tag 12 B/pt | tag 13 B/pt | encode MB/s (12) | decode MB/s (12) | skip µs |",
            "data"
        );
        for (name, s) in &all {
            check_series(s);
            let (old, new) = (uncompressed(s), compressed(s));
            let v = Value::from(s.clone());
            let raw = s.len() * 8 * (1 + s.names().len());
            let encode = speed(raw, &mut || {
                let mut e = Encoder::new();
                e.value(&v);
                black_box(e.buf);
            });
            let encode_old = speed(raw, &mut || drop(black_box(uncompressed(s))));
            let decode = |buf: &[u8]| {
                speed(raw, &mut || {
                    drop(black_box(Decoder::new(buf, "test").value().unwrap()))
                })
            };
            let skip = raw as f64
                / speed(raw, &mut || {
                    Decoder::new(black_box(&new), "test").skip_value().unwrap()
                });
            let per_point = |b: &[u8]| b.len() as f64 / s.len() as f64;
            println!(
                "| {name:26} | {:11.2} | {:11.2} | {encode:9.0} ({encode_old:4.0}) | {:9.0} ({:4.0}) | {skip:7.1} |",
                per_point(&old),
                per_point(&new),
                decode(&new),
                decode(&old),
            );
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

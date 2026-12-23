//! Record layouts and encodings: node, relationship and group records, property blobs and index keys.

use super::*;

/// Relationship links store `id + 1`, so that `0` means "none".
///
/// A dense node keeps its first group id in `first_out` and zero in the other links; its
/// degrees are the totals over its groups.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct NodeRec {
    pub(super) dense: bool,
    pub(super) blob: u64,
    pub(super) first_out: u64,
    pub(super) last_out: u64,
    pub(super) first_in: u64,
    pub(super) last_in: u64,
    pub(super) out_deg: u32,
    pub(super) in_deg: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RelRec {
    pub(super) rel_type: Token,
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) prev_out: u64,
    pub(super) next_out: u64,
    pub(super) prev_in: u64,
    pub(super) next_in: u64,
    pub(super) blob: u64,
}

pub(super) fn get64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

pub(super) fn get32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

pub(super) fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

pub(super) fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// Page and byte offset of fixed-size record `id`.
pub(super) fn locate(file: u8, id: u64, size: usize) -> (PageKey, usize) {
    let per = (PAGE_SIZE / size) as u64;
    (
        PageKey {
            file,
            page: id / per,
        },
        (id % per) as usize * size,
    )
}

impl NodeRec {
    pub(super) fn decode(b: &[u8]) -> Option<NodeRec> {
        (b[0] & 1 == 1).then(|| NodeRec {
            dense: b[0] & 2 == 2,
            blob: get64(b, 8),
            first_out: get64(b, 16),
            last_out: get64(b, 24),
            first_in: get64(b, 32),
            last_in: get64(b, 40),
            out_deg: get32(b, 48),
            in_deg: get32(b, 52),
        })
    }

    pub(super) fn encode(&self, b: &mut [u8]) {
        b.fill(0);
        b[0] = 1 | if self.dense { 2 } else { 0 };
        put64(b, 8, self.blob);
        put64(b, 16, self.first_out);
        put64(b, 24, self.last_out);
        put64(b, 32, self.first_in);
        put64(b, 40, self.last_in);
        put32(b, 48, self.out_deg);
        put32(b, 52, self.in_deg);
    }
}

impl RelRec {
    pub(super) fn decode(b: &[u8]) -> Option<RelRec> {
        (b[0] & 1 == 1).then(|| RelRec {
            rel_type: get32(b, 4),
            start: get64(b, 8),
            end: get64(b, 16),
            prev_out: get64(b, 24),
            next_out: get64(b, 32),
            prev_in: get64(b, 40),
            next_in: get64(b, 48),
            blob: get64(b, 56),
        })
    }

    pub(super) fn encode(&self, b: &mut [u8]) {
        b.fill(0);
        b[0] = 1;
        put32(b, 4, self.rel_type);
        put64(b, 8, self.start);
        put64(b, 16, self.end);
        put64(b, 24, self.prev_out);
        put64(b, 32, self.next_out);
        put64(b, 40, self.prev_in);
        put64(b, 48, self.next_in);
        put64(b, 56, self.blob);
    }
}

/// A relationship group of a dense node: its relationships of one type, as an outgoing
/// and an incoming list threaded through the relationship records. Group ids start at 1,
/// so `0` means "none". A free record holds the next free id at byte 8.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct GroupRec {
    pub(super) rel_type: Token,
    /// Next group of the same node (higher type token).
    pub(super) next: u64,
    pub(super) first_out: u64,
    pub(super) last_out: u64,
    pub(super) first_in: u64,
    pub(super) last_in: u64,
    pub(super) out_deg: u32,
    pub(super) in_deg: u32,
    /// Self-loops among the outgoing relationships (each is incoming as well).
    pub(super) loops: u32,
}

impl GroupRec {
    pub(super) fn decode(b: &[u8]) -> Option<GroupRec> {
        (b[0] & 1 == 1).then(|| GroupRec {
            rel_type: get32(b, 4),
            next: get64(b, 8),
            first_out: get64(b, 16),
            last_out: get64(b, 24),
            first_in: get64(b, 32),
            last_in: get64(b, 40),
            out_deg: get32(b, 48),
            in_deg: get32(b, 52),
            loops: get32(b, 56),
        })
    }

    pub(super) fn encode(&self, b: &mut [u8]) {
        b.fill(0);
        b[0] = 1;
        put32(b, 4, self.rel_type);
        put64(b, 8, self.next);
        put64(b, 16, self.first_out);
        put64(b, 24, self.last_out);
        put64(b, 32, self.first_in);
        put64(b, 40, self.last_in);
        put32(b, 48, self.out_deg);
        put32(b, 52, self.in_deg);
        put32(b, 56, self.loops);
    }

    pub(super) fn matches(&self, wanted: &Option<Vec<Token>>) -> bool {
        wanted.as_ref().is_none_or(|t| t.contains(&self.rel_type))
    }

    pub(super) fn degree(&self, dir: Direction) -> usize {
        (match dir {
            Direction::Outgoing => self.out_deg,
            Direction::Incoming => self.in_deg,
            Direction::Both => self.out_deg + self.in_deg - self.loops,
        }) as usize
    }
}

/// Who holds the head and tail of one of a node's adjacency lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Owner {
    /// A sparse node: its own record.
    Node(u64),
    /// A dense node: its group for one type.
    Group { node: u64, group: u64 },
}

pub(super) fn add_degree(d: &mut u32, delta: i32) -> Result<()> {
    *d = d
        .checked_add_signed(delta)
        .ok_or_else(|| corrupt("relationship degree out of range"))?;
    Ok(())
}

pub(super) type Props = BTreeMap<Token, Stored>;

/// The contents of a node's blob.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct NodeData {
    pub(super) labels: Vec<Token>,
    pub(super) props: Props,
}

pub(super) fn encode_props(e: &mut Encoder, props: &Props) -> Result<()> {
    e.len(props.len());
    for (k, v) in props {
        e.u32(*k);
        v.encode(e)?;
    }
    Ok(())
}

pub(super) fn encode_node(nd: &NodeData) -> Result<Vec<u8>> {
    if nd.labels.is_empty() && nd.props.is_empty() {
        return Ok(Vec::new());
    }
    let mut e = Encoder::new();
    e.len(nd.labels.len());
    for &l in &nd.labels {
        e.u32(l);
    }
    encode_props(&mut e, &nd.props)?;
    Ok(e.buf)
}

pub(super) fn encode_rel_props(props: &Props) -> Result<Vec<u8>> {
    if props.is_empty() {
        return Ok(Vec::new());
    }
    let mut e = Encoder::new();
    encode_props(&mut e, props)?;
    Ok(e.buf)
}

pub(super) fn decode_token(d: &mut Decoder, table: &Interner) -> Result<Token> {
    let t = d.u32()?;
    if (t as usize) < table.names.len() {
        Ok(t)
    } else {
        Err(d.corrupt(format!("token {t} is out of range")))
    }
}

/// The labels at the start of a node blob.
pub(super) fn decode_labels(d: &mut Decoder, labels: &Interner) -> Result<Vec<Token>> {
    let n = d.len(4)?;
    (0..n).map(|_| decode_token(d, labels)).collect()
}

pub(super) fn decode_props(d: &mut Decoder, keys: &Interner) -> Result<Props> {
    let n = d.len(5)?;
    let mut props = Props::new();
    for _ in 0..n {
        let k = decode_token(d, keys)?;
        props.insert(k, Stored::decode(d)?);
    }
    Ok(props)
}

/// Property `key` of encoded properties (the last, should it repeat), decoding only that
/// value. The others are read past ([`Stored::skip`]).
pub(super) fn decode_prop(d: &mut Decoder, keys: &Interner, key: Token) -> Result<Option<Stored>> {
    let n = d.len(5)?;
    let mut found = None;
    for _ in 0..n {
        if decode_token(d, keys)? == key {
            found = Some(Stored::decode(d)?);
        } else {
            Stored::skip(d)?;
        }
    }
    Ok(found)
}

/// Label index key: `label u32 BE | node u64 BE`, so a label's nodes are contiguous and
/// in id order.
pub(super) fn label_key(label: Token, node: u64) -> [u8; 12] {
    let mut k = [0u8; 12];
    k[..4].copy_from_slice(&label.to_be_bytes());
    k[4..].copy_from_slice(&node.to_be_bytes());
    k
}

/// Property index key prefix of a value: its Cypher-equality normal form, encoded. The
/// encoding is self-delimiting, so no value's prefix is a prefix of another's. Long
/// values are shortened to a marker, a prefix and a checksum (`lossy`); seeks then
/// re-check their candidates.
/// Kinds of values in index keys; numbers and strings are stored in their sort order.
pub(super) const KEY_NUMBER: u8 = 0x10;
pub(super) const KEY_STRING: u8 = 0x20;
pub(super) const KEY_OTHER: u8 = 0x30;
/// Bytes of a string that its sort key covers; longer strings share a key prefix.
pub(super) const KEY_STRING_PREFIX: usize = 128;

/// Bytes that sort like the `f64`.
pub(super) fn sortable_f64(f: f64) -> [u8; 8] {
    let b = f.to_bits();
    let b = if b >> 63 == 1 { !b } else { b | (1 << 63) };
    b.to_be_bytes()
}

/// The sort part of a string's key: its first bytes with `0x00` escaped as `00 FF`, then
/// `00 00`, or `00 01` if the string was cut. Shorter strings sort first, so cut keys
/// still sort like their strings (equal prefixes tie, and callers re-check).
pub(super) fn push_string_key(s: &str, terminate: bool, out: &mut Vec<u8>) {
    let bytes = s.as_bytes();
    let cut = bytes.len() > KEY_STRING_PREFIX;
    for &b in &bytes[..bytes.len().min(KEY_STRING_PREFIX)] {
        out.push(b);
        if b == 0 {
            out.push(0xFF);
        }
    }
    if terminate {
        out.extend_from_slice(&[0, u8::from(cut)]);
    }
}

/// The part of a (normalized) value's key that sorts: numbers by value (as `f64`, so
/// integers beyond 2^53 share keys with neighbours), strings by their first bytes.
pub(super) fn sort_key(v: &Value) -> Vec<u8> {
    match v {
        Value::Int(i) => [&[KEY_NUMBER][..], &sortable_f64(*i as f64)].concat(),
        Value::Float(f) => [&[KEY_NUMBER][..], &sortable_f64(*f)].concat(),
        Value::String(s) => {
            let mut k = vec![KEY_STRING];
            push_string_key(s, true, &mut k);
            k
        }
        _ => vec![KEY_OTHER],
    }
}

/// The key of a property value in an index: its sort key, then the exact value (or, for
/// a long value, a lossy prefix plus checksum). The node id follows in an entry key.
/// Returns whether the exact part is lossy, so a seek must re-check candidates.
pub(super) fn value_key(v: &Value) -> (Vec<u8>, bool) {
    let v = index_key(v);
    let mut k = sort_key(&v);
    let mut e = Encoder::new();
    e.value(&v);
    if e.buf.len() <= MAX_INLINE_VALUE {
        k.extend_from_slice(&e.buf);
        return (k, false);
    }
    k.push(0xFE); // not a value tag
    k.extend_from_slice(&e.buf[..200]);
    k.extend_from_slice(&crc32(&e.buf).to_le_bytes());
    k.extend_from_slice(&(e.buf.len() as u32).to_le_bytes());
    (k, true)
}

/// The keys a range seek scans: `start..end` covers every entry whose value is in the
/// range, plus entries with equal sort keys. `None` if nothing can match.
pub(super) fn range_keys(range: &ValueRange) -> Option<(Vec<u8>, Option<Vec<u8>>)> {
    match range {
        ValueRange::Prefix(p) => {
            let mut start = vec![KEY_STRING];
            push_string_key(p, false, &mut start);
            let end = btree::successor(&start);
            Some((start, end))
        }
        ValueRange::Between { lower, upper } => {
            let numeric = range.numeric()?;
            let value = |b: &Bound<Value>| match b {
                Bound::Included(v) | Bound::Excluded(v) => Some(index_key(v)),
                Bound::Unbounded => None,
            };
            let kind = [if numeric { KEY_NUMBER } else { KEY_STRING }];
            let start = value(lower).map_or_else(|| kind.to_vec(), |v| sort_key(&v));
            let end = match value(upper) {
                Some(v) => btree::successor(&sort_key(&v)),
                None => btree::successor(&kind),
            };
            Some((start, end))
        }
    }
}

pub(super) fn label_key_node(k: &[u8]) -> u64 {
    u64::from_be_bytes(k[4..12].try_into().unwrap())
}

/// The key of a combination of property values in a composite index: each value's exact
/// encoding in turn, or, when it is long, a marker, a prefix, a checksum and the length
/// (fixed size, so the parts stay self-delimiting). Each part is limited so that the
/// whole key fits a B+tree key. Returns whether a part is lossy.
pub(super) fn tuple_key(values: &[&Value]) -> (Vec<u8>, bool) {
    let budget = (MAX_KEY - 8) / values.len().max(1) - 9;
    let mut k = Vec::new();
    let mut lossy = false;
    for v in values {
        let mut e = Encoder::new();
        e.value(&index_key(v));
        if e.buf.len() <= budget {
            k.extend_from_slice(&e.buf);
        } else {
            lossy = true;
            k.push(0xFE); // not a value tag
            k.extend_from_slice(&e.buf[..budget - 8]);
            k.extend_from_slice(&crc32(&e.buf).to_le_bytes());
            k.extend_from_slice(&(e.buf.len() as u32).to_le_bytes());
        }
    }
    (k, lossy)
}

/// The key prefix an index uses for `values` (one per property), and whether it is lossy.
pub(super) fn index_value_key(values: &[&Value]) -> (Vec<u8>, bool) {
    match values {
        [v] => value_key(v),
        _ => tuple_key(values),
    }
}

/// The entry key of an entity with `props` in `ix`, or `None` if it lacks a property or
/// has a value indexes skip.
pub(super) fn ix_entry(ix: &IndexMeta, props: &Props, id: u64) -> Option<Vec<u8>> {
    let mut values = Vec::with_capacity(ix.keys.len());
    for k in &ix.keys {
        values.push(props.get(k)?.value().filter(|v| is_indexed(v))?);
    }
    let (mut k, _) = index_value_key(&values);
    k.extend_from_slice(&id.to_be_bytes());
    debug_assert!(k.len() <= MAX_KEY);
    Some(k)
}

pub(super) fn corrupt(what: impl std::fmt::Display) -> Error {
    Error::Storage(format!("persistent store is corrupt: {what}"))
}

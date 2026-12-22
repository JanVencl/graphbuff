//! Compression of a chunk's times and values into blocks.
//!
//! * A block holds the times, or one column, of one [`Chunk`](super::Chunk). It decodes
//!   without any other block.
//! * Layout: encoding `u8`, length `u16` (LE), then that many bytes. Bits are written from
//!   the highest of a byte to the lowest, and the last byte is filled up with zeros.
//! * The number of points is not in the block: whoever stores it passes it to the decoder.
//! * No block has more data than its times or values take uncompressed (8 bytes each).
//!   Those that would are stored as they are ([`RAW`]).
//! * Every bit pattern survives, whatever the times and values are.
//!
//! ## Times ([`DELTAS`])
//!
//! * The first time (64 bits), the unit (64 bits), two widths `a` and `b` (8 bits each).
//! * Then per further time, the change of the step from the time before, zigzag encoded:
//!   `0` for none, `10` and `a` bits, or `11` and `b` bits.
//! * A step is counted in units: the unit is the greatest common divisor of the chunk's
//!   steps. The step before the first one counts as 0.
//!
//! ## Values ([`XOR_LAST`], [`XOR_NEAR`])
//!
//! * The first value (64 bits), then per further value its XOR with an earlier one, as in
//!   Facebook's Gorilla.
//! * `XOR_LAST` compares with the value before. `XOR_NEAR` starts each value with 7 bits
//!   that say which of the last 128 it compares with (0: the one before); this suits
//!   decimals such as prices, which differ in most bits unless they are equal.
//! * `0`: the same bits. `10`: the XOR's bits inside the window of the last `11`. `11`:
//!   a new window as its leading zeros (5 bits) and its width less 1 (6 bits), then the
//!   bits inside it. The first window is the whole word.

/// The times or values as they are, 8 bytes (LE) each.
const RAW: u8 = 0;
/// Times as changes of their steps.
const DELTAS: u8 = 1;
/// Values as their XOR with the value before.
const XOR_LAST: u8 = 1;
/// Values as their XOR with one of the last 128.
const XOR_NEAR: u8 = 2;

/// The bits that say which earlier value [`XOR_NEAR`] compares with.
const NEAR_BITS: u32 = 7;
/// The bytes before each block's data: its encoding and length.
pub(crate) const BLOCK_HEADER: usize = 3;

/// Appends the block of `times`: strictly ascending, 1 to `CHUNK_POINTS` of them.
pub(crate) fn write_times(times: &[i64], out: &mut Vec<u8>) {
    write_block(
        out,
        times.iter().map(|&t| t as u64),
        &[(DELTAS, &|bits| write_deltas(times, bits))],
    );
}

/// Appends the block of `values`: 1 to `CHUNK_POINTS` of them.
pub(crate) fn write_values(values: &[f64], out: &mut Vec<u8>) {
    write_block(
        out,
        values.iter().map(|v| v.to_bits()),
        &[
            (XOR_LAST, &|bits| write_xor(values, 0, bits)),
            (XOR_NEAR, &|bits| write_xor(values, NEAR_BITS, bits)),
        ],
    );
}

/// An encoding's tag and what writes its data.
type Encoding<'a> = (u8, &'a dyn Fn(&mut BitWriter));

/// Appends the block of `words` in the shortest of `encodings`, or raw if none is shorter
/// than that.
fn write_block(
    out: &mut Vec<u8>,
    words: impl ExactSizeIterator<Item = u64>,
    encodings: &[Encoding],
) {
    let (mut best, mut best_len) = (None, words.len() * 8);
    for (tag, write) in encodings {
        let mut bits = BitWriter::default();
        write(&mut bits);
        let data = bits.finish();
        if data.len() < best_len {
            best_len = data.len();
            best = Some((*tag, data));
        }
    }
    let header = |tag: u8| {
        let [low, high] = (best_len as u16).to_le_bytes();
        [tag, low, high]
    };
    match best {
        Some((tag, data)) => {
            out.extend_from_slice(&header(tag));
            out.extend_from_slice(&data);
        }
        None => {
            out.extend_from_slice(&header(RAW));
            out.extend(words.flat_map(u64::to_le_bytes));
        }
    }
}

fn write_deltas(times: &[i64], out: &mut BitWriter) {
    // Up to 2^64 - 1, which the wrapped difference gives as a `u64`.
    let step = |w: &[i64]| w[1].wrapping_sub(w[0]) as u64;
    let unit = times.windows(2).map(step).fold(0, gcd).max(1);
    let mut last = 0u64;
    let changes: Vec<u64> = times
        .windows(2)
        .map(|w| {
            let steps = step(w) / unit;
            let change = steps.wrapping_sub(last) as i64;
            last = steps;
            ((change << 1) ^ (change >> 63)) as u64
        })
        .collect();
    let (a, b) = widths(&changes);
    out.write(times[0] as u64, 64);
    out.write(unit, 64);
    out.write(a.into(), 8);
    out.write(b.into(), 8);
    for change in changes {
        match width(change) {
            0 => out.write(0b0, 1),
            w if w <= a => {
                out.write(0b10, 2);
                out.write(change, a);
            }
            _ => {
                out.write(0b11, 2);
                out.write(change, b);
            }
        }
    }
}

/// The bits `v` takes; 0 for 0.
fn width(v: u64) -> u32 {
    64 - v.leading_zeros()
}

/// The two widths that store `changes` in the fewest bits: the second fits all of them.
fn widths(changes: &[u64]) -> (u32, u32) {
    let mut count = [0usize; 65];
    for &c in changes {
        count[width(c) as usize] += 1;
    }
    let b = count.iter().rposition(|&n| n > 0).unwrap_or(0);
    let nonzero = changes.len() - count[0];
    let (mut a, mut most, mut fit) = (b, 0, 0);
    for (w, n) in count.iter().enumerate().take(b).skip(1) {
        fit += n;
        // The bits saved by storing those of up to `w` bits in `w` rather than `b`.
        if fit * (b - w) > most {
            (a, most) = (w, fit * (b - w));
        }
        if fit == nonzero {
            break;
        }
    }
    (a as u32, b as u32)
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The bits a new window costs more than the last one, apart from those inside it.
const WINDOW_BITS: u32 = 11;

/// The values, each compared with one of the last `2^near`.
fn write_xor(values: &[f64], near: u32, out: &mut BitWriter) {
    // The last value with the same lowest bits, by those bits. Values that share them
    // share the end of their mantissa, so their XOR is short or 0.
    let mut seen = [None; 256];
    let slot = |v: u64| (v & 0xFF) as usize;
    let first = values[0].to_bits();
    out.write(first, 64);
    let (mut lead, mut len) = (0, 64);
    for i in 1..values.len() {
        let v = values[i].to_bits();
        let mut back = 1;
        if near > 0 {
            seen[slot(values[i - 1].to_bits())] = Some(i - 1);
            if let Some(at) = seen[slot(v)].filter(|at| i - at <= 1 << near) {
                back = i - at;
            }
            out.write(back as u64 - 1, near);
        }
        let xor = v ^ values[i - back].to_bits();
        if xor == 0 {
            out.write(0b0, 1);
            continue;
        }
        let (zeros, tail) = (xor.leading_zeros().min(31), xor.trailing_zeros());
        let new_len = 64 - zeros - tail;
        if zeros >= lead && tail >= 64 - lead - len && len <= new_len + WINDOW_BITS {
            out.write(0b10, 2);
        } else {
            (lead, len) = (zeros, new_len);
            out.write(0b11, 2);
            out.write(lead.into(), 5);
            out.write(u64::from(len) - 1, 6);
        }
        out.write(xor >> (64 - lead - len), len);
    }
}

/// A block read from storage, its data not yet looked at.
#[derive(Clone, Copy)]
pub(crate) struct Block<'a> {
    encoding: u8,
    data: &'a [u8],
}

/// Why a block does not decode.
type Bad = &'static str;

impl<'a> Block<'a> {
    /// The encoding and the length of the data, from the bytes in front of it.
    pub(crate) fn header([encoding, low, high]: [u8; BLOCK_HEADER]) -> (u8, usize) {
        (encoding, u16::from_le_bytes([low, high]).into())
    }

    /// A block of `points` times or values. Refuses data of a length its encoding cannot
    /// have.
    pub(crate) fn new(encoding: u8, data: &'a [u8], points: usize) -> Result<Block<'a>, Bad> {
        // At least the first word and a bit for each other one.
        let fits = match encoding {
            RAW => data.len() == points * 8,
            _ => data.len() < points * 8 && data.len() * 8 >= 64 + points - 1,
        };
        match fits {
            true => Ok(Block { encoding, data }),
            false => Err("series block of a wrong length"),
        }
    }

    fn raw(&self) -> impl Iterator<Item = u64> + 'a {
        self.data
            .as_chunks()
            .0
            .iter()
            .map(|&b| u64::from_le_bytes(b))
    }

    /// The `points` times, strictly ascending.
    pub(crate) fn times(&self, points: usize) -> Result<Vec<i64>, Bad> {
        match self.encoding {
            RAW => {
                let times: Vec<i64> = self.raw().map(|t| t as i64).collect();
                match times.is_sorted_by(|a, b| a < b) {
                    true => Ok(times),
                    false => Err("series times are not ascending"),
                }
            }
            DELTAS => read_deltas(BitReader::new(self.data), points),
            _ => Err("unknown encoding of series times"),
        }
    }

    /// The `points` values.
    pub(crate) fn values(&self, points: usize) -> Result<Vec<f64>, Bad> {
        match self.encoding {
            RAW => Ok(self.raw().map(f64::from_bits).collect()),
            XOR_LAST => read_xor(BitReader::new(self.data), points, 0),
            XOR_NEAR => read_xor(BitReader::new(self.data), points, NEAR_BITS),
            _ => Err("unknown encoding of series values"),
        }
    }
}

fn read_deltas(mut bits: BitReader, points: usize) -> Result<Vec<i64>, Bad> {
    let mut time = bits.read(64)? as i64;
    let unit = bits.read(64)?;
    let (a, b) = (bits.read(8)? as u32, bits.read(8)? as u32);
    if a.max(b) > 64 {
        return Err("series time width out of range");
    }
    let mut times = Vec::with_capacity(points);
    times.push(time);
    let mut steps = 0u64;
    for _ in 1..points {
        if bits.read(1)? == 1 {
            let width = if bits.read(1)? == 0 { a } else { b };
            let change = bits.read(width)?;
            steps = steps.wrapping_add((change >> 1) ^ (change & 1).wrapping_neg());
        }
        let step = steps
            .checked_mul(unit)
            .filter(|&s| s > 0)
            .ok_or("series times are not ascending")?;
        time = time
            .checked_add_unsigned(step)
            .ok_or("series time out of range")?;
        times.push(time);
    }
    bits.finish()?;
    Ok(times)
}

fn read_xor(mut bits: BitReader, points: usize, near: u32) -> Result<Vec<f64>, Bad> {
    let mut last = bits.read(64)?;
    let mut values = Vec::with_capacity(points);
    values.push(f64::from_bits(last));
    let (mut lead, mut len) = (0, 64);
    for i in 1..points {
        if near > 0 {
            let back = bits.read(near)? as usize + 1;
            let at = i
                .checked_sub(back)
                .ok_or("series value refers to one before the first")?;
            last = values[at].to_bits();
        }
        if bits.read(1)? == 1 {
            if bits.read(1)? == 1 {
                lead = bits.read(5)? as u32;
                len = bits.read(6)? as u32 + 1;
                if lead + len > 64 {
                    return Err("series value window out of range");
                }
            }
            last ^= bits.read(len)? << (64 - lead - len);
        }
        values.push(f64::from_bits(last));
    }
    bits.finish()?;
    Ok(values)
}

#[derive(Default)]
struct BitWriter {
    out: Vec<u8>,
    /// The bits not yet in `out`: the lowest `used`. Those above them are left over.
    word: u64,
    /// Below 64.
    used: u32,
}

impl BitWriter {
    /// Appends the lowest `n` bits of `v` (up to 64), which has no others set.
    fn write(&mut self, v: u64, n: u32) {
        debug_assert!(width(v) <= n);
        let free = 64 - self.used;
        if n < free {
            self.word = (self.word << n) | v;
            self.used += n;
        } else {
            let over = n - free;
            let full = self.word.checked_shl(free).unwrap_or(0) | (v >> over);
            self.out.extend_from_slice(&full.to_be_bytes());
            self.word = v;
            self.used = over;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.used > 0 {
            let word = (self.word << (64 - self.used)).to_be_bytes();
            self.out
                .extend_from_slice(&word[..self.used.div_ceil(8) as usize]);
        }
        self.out
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    /// In bits.
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0 }
    }

    /// The next `n` bits, up to 64.
    #[inline]
    fn read(&mut self, n: u32) -> Result<u64, Bad> {
        // One unaligned word holds any 57 bits.
        if n > 57 {
            let high = self.read(n - 32)?;
            return Ok((high << 32) | self.read(32)?);
        }
        let end = self.pos + n as usize;
        if end > self.data.len() * 8 {
            return Err("series block ends early");
        }
        if n == 0 {
            return Ok(0);
        }
        let rest = &self.data[self.pos / 8..];
        let word = match rest.first_chunk() {
            Some(word) => u64::from_be_bytes(*word),
            None => {
                let mut word = [0; 8];
                word[..rest.len()].copy_from_slice(rest);
                u64::from_be_bytes(word)
            }
        };
        let v = (word << (self.pos % 8)) >> (64 - n);
        self.pos = end;
        Ok(v)
    }

    /// Checks that only the zeros that fill up the last byte are left.
    fn finish(mut self) -> Result<(), Bad> {
        let left = self.data.len() * 8 - self.pos;
        match left < 8 && self.read(left as u32)? == 0 {
            true => Ok(()),
            false => Err("series block has data left over"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    /// Encodes and decodes; gives the encoding and the length of the data.
    #[track_caller]
    fn times(times: &[i64]) -> (u8, usize) {
        let mut out = Vec::new();
        write_times(times, &mut out);
        let block = read(&out, times.len()).unwrap();
        assert_eq!(block.times(times.len()).unwrap(), times);
        (block.encoding, block.data.len())
    }

    #[track_caller]
    fn values(values: &[f64]) -> (u8, usize) {
        let mut out = Vec::new();
        write_values(values, &mut out);
        let block = read(&out, values.len()).unwrap();
        let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&block.values(values.len()).unwrap()), bits(values));
        (block.encoding, block.data.len())
    }

    fn read(out: &[u8], points: usize) -> Result<Block<'_>, Bad> {
        let (header, data) = out.split_first_chunk().unwrap();
        let (encoding, len) = Block::header(*header);
        assert_eq!(len, data.len());
        Block::new(encoding, data, points)
    }

    #[test]
    fn bits_round_trip() {
        let mut rng = SplitMix64::new(1);
        let items: Vec<(u64, u32)> = (0..5000)
            .map(|_| {
                let n = rng.below(65) as u32;
                (rng.next_u64().checked_shr(64 - n).unwrap_or(0), n)
            })
            .collect();
        let mut w = BitWriter::default();
        for &(v, n) in &items {
            w.write(v, n);
        }
        let data = w.finish();
        assert_eq!(
            data.len(),
            items
                .iter()
                .map(|i| i.1 as usize)
                .sum::<usize>()
                .div_ceil(8)
        );
        let mut r = BitReader::new(&data);
        for (v, n) in items {
            assert_eq!(r.read(n), Ok(v));
        }
        r.finish().unwrap();
    }

    #[test]
    fn regular_times_take_a_bit_each() {
        for step in [1, 1_000, 60_000_000_000, 86_400_000_000_000] {
            let t: Vec<i64> = (0..1024).map(|i| -5 * step + i * step).collect();
            // 18 bytes in front, 3 or 4 bits for the first step.
            assert_eq!(times(&t), (DELTAS, 18 + 129), "{step}");
        }
        // A daily break costs little: its width is not that of the other steps.
        let t: Vec<i64> = (0..1024)
            .map(|i| (i + i / 390 * 1050) * 60_000_000_000)
            .collect();
        let (encoding, len) = times(&t);
        assert!(encoding == DELTAS && len < 160, "{len}");
    }

    #[test]
    fn extreme_times() {
        assert_eq!(times(&[i64::MIN]), (RAW, 8));
        for t in [
            &[i64::MIN, i64::MAX][..],
            &[i64::MIN, i64::MIN + 1, i64::MAX],
            &[i64::MIN, i64::MAX - 1, i64::MAX],
            &[i64::MIN, -1, 0, 1, i64::MAX],
        ] {
            times(t);
        }
        // Both widths, with the largest step at either end; compressed, not raw.
        for shift in [0, 1000] {
            let t: Vec<i64> = (0..1000)
                .map(|i| {
                    if i < shift {
                        i64::MIN + i
                    } else {
                        i64::MAX - 999 + i
                    }
                })
                .collect();
            assert_eq!(times(&t).0, DELTAS);
        }
        let mut t: Vec<i64> = (0..500).map(|i| i64::MIN + i).collect();
        t.extend((0..500).map(|i| i64::MAX - 499 + i));
        assert_eq!(times(&t).0, DELTAS);
    }

    #[test]
    fn random_times() {
        let mut rng = SplitMix64::new(2);
        for bits in 1..64 {
            for len in [1, 2, 3, 17, 1024] {
                let mut t: Vec<i64> = (0..len)
                    .map(|_| rng.next_u64() as i64 >> (64 - bits))
                    .collect();
                t.sort_unstable();
                t.dedup();
                assert!(times(&t).1 <= t.len() * 8);
            }
        }
    }

    #[test]
    fn special_values() {
        let special = [
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -f64::NAN,
            f64::from_bits(0x7FF0_0000_0000_0001),
            f64::from_bits(0xFFFF_FFFF_FFFF_FFFF),
            f64::from_bits(1),
            -f64::MIN_POSITIVE / 2.0,
            f64::MIN,
            f64::MAX,
            1.0,
        ];
        values(&special);
        for v in special {
            assert_eq!(values(&[v]), (RAW, 8));
            assert_eq!(values(&[v; 1024]), (XOR_LAST, 8 + 128));
        }
        let mut rng = SplitMix64::new(3);
        let mixed: Vec<f64> = (0..1024)
            .map(|_| special[rng.below(special.len())])
            .collect();
        assert_eq!(values(&mixed).0, XOR_NEAR);
    }

    #[test]
    fn random_values() {
        let mut rng = SplitMix64::new(4);
        for len in [1, 2, 127, 128, 129, 130, 1023, 1024] {
            let any: Vec<f64> = (0..len).map(|_| f64::from_bits(rng.next_u64())).collect();
            assert_eq!(values(&any), (RAW, len * 8));
            let decimals: Vec<f64> = (0..len).map(|_| rng.below(300) as f64 / 100.0).collect();
            let integers: Vec<f64> = (0..len).map(|_| rng.below(5000) as f64).collect();
            for v in [decimals, integers] {
                assert!(values(&v).1 <= len * 8);
            }
        }
    }

    /// A value 128 before is found, one 129 before is not.
    #[test]
    fn the_nearest_values_are_the_last_128() {
        for (period, near) in [(128, true), (129, false)] {
            // Different in their lowest 8 bits, so that no value hides another.
            let v: Vec<f64> = (0..1024u64)
                .map(|i| f64::from_bits((i % period).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
                .collect();
            assert_eq!(values(&v).1 < 1024 * 3, near, "{period}");
        }
    }

    fn block(
        encoding: u8,
        points: usize,
        write: impl Fn(&mut BitWriter),
    ) -> (Result<Vec<i64>, Bad>, Result<Vec<f64>, Bad>) {
        let mut bits = BitWriter::default();
        write(&mut bits);
        let data = bits.finish();
        // Longer blocks than `new` lets through, so as to reach the checks behind it.
        let block = Block {
            encoding,
            data: &data,
        };
        (block.times(points), block.values(points))
    }

    #[test]
    fn bad_times_are_errors() {
        // Three times: one from `first`, a step of `unit`, and the same step again.
        let deltas = |first: i64, unit: u64, a: u64, change: u64| {
            block(DELTAS, 3, |w| {
                w.write(first as u64, 64);
                w.write(unit, 64);
                w.write(a, 8);
                w.write(64, 8);
                w.write(0b11, 2);
                w.write(change, 64);
                w.write(0, 1);
            })
            .0
        };
        assert_eq!(deltas(5, 10, 0, 2), Ok(vec![5, 15, 25]));
        assert!(
            deltas(5, 0, 0, 2).unwrap_err().contains("ascending"),
            "no unit"
        );
        assert!(
            deltas(5, 10, 0, 0).unwrap_err().contains("ascending"),
            "no step"
        );
        assert!(
            deltas(5, 1 << 40, 0, 2 << 40)
                .unwrap_err()
                .contains("ascending"),
            "a step past 2^64"
        );
        assert!(
            deltas(5, 10, 0, 1).unwrap_err().contains("ascending"),
            "a step of -1, that is 2^64 - 1"
        );
        assert!(
            deltas(i64::MAX - 15, 10, 0, 2)
                .unwrap_err()
                .contains("out of range"),
            "past the last time"
        );
        assert!(deltas(5, 10, 65, 2).unwrap_err().contains("width"));
        let raw = |t: [i64; 2]| {
            let data = t.map(i64::to_le_bytes).concat();
            Block::new(RAW, &data, 2).unwrap().times(2)
        };
        assert_eq!(raw([1, 2]), Ok(vec![1, 2]));
        assert!(raw([2, 2]).is_err() && raw([2, 1]).is_err());
    }

    #[test]
    fn bad_values_are_errors() {
        let window = |lead, len| {
            block(XOR_LAST, 2, |w| {
                w.write(0, 64);
                w.write(0b11, 2);
                w.write(lead, 5);
                w.write(len, 6);
                w.write(0, 64);
            })
            .1
        };
        assert!(window(1, 63).unwrap_err().contains("window"));
        assert!(window(31, 32).unwrap_err().contains("left over"));
        let near = |back| {
            block(XOR_NEAR, 2, |w| {
                w.write(7, 64);
                w.write(back, NEAR_BITS);
                w.write(0, 1);
            })
            .1
        };
        assert_eq!(near(0), Ok(vec![f64::from_bits(7); 2]));
        assert!(near(1).unwrap_err().contains("before the first"));
        let (times, values) = block(9, 2, |_| {});
        assert!(times.is_err() && values.is_err());
        // Ones in place of the zeros at the end.
        assert!(
            block(XOR_LAST, 2, |w| (w.write(7, 64), w.write(0b01, 2)).0)
                .1
                .unwrap_err()
                .contains("left over")
        );
        assert!(
            block(XOR_LAST, 3, |w| w.write(7, 64))
                .1
                .unwrap_err()
                .contains("ends early")
        );
    }

    #[test]
    fn block_lengths_are_checked() {
        for (encoding, len, points, fits) in [
            (RAW, 16, 2, true),
            (RAW, 15, 2, false),
            (RAW, 24, 2, false),
            (XOR_LAST, 9, 2, true),
            (XOR_LAST, 8, 2, false),
            (XOR_LAST, 16, 2, false),
            (XOR_LAST, 8 + 127, 1024, false),
            (XOR_LAST, 8 + 128, 1024, true),
        ] {
            assert_eq!(
                Block::new(encoding, &[0; 9000][..len], points).is_ok(),
                fits,
                "{encoding} {len} {points}"
            );
        }
    }
}

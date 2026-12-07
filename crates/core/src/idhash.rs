//! A fast hasher for keys the store makes itself: page numbers, node and
//! relationship ids, tokens.
//!
//! The standard `HashMap` hashes with SipHash, which keeps a map fast when a
//! client chooses its keys (a client could otherwise pick keys that all fall
//! in one bucket). Ids are handed out by the store, not chosen by a client, so
//! maps keyed by them do not need that. For them SipHash is most of the cost
//! of a lookup: hashing a page key took more instructions than finding the
//! page. [`IdHasher`] takes a multiply per word. Keep maps keyed by strings or
//! by query values on the standard hasher.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// Hashes integers with a rotate, xor and multiply per word (as `FxHash`
/// does), then folds the well-mixed high half into the low half, which picks
/// the bucket. Without the fold, keys that differ only above their low bits
/// (ids in steps of 1024, say) would share buckets.
#[derive(Default, Clone, Copy)]
pub struct IdHasher(u64);

const K: u64 = 0xf135_7aea_2e62_a9c5;

impl IdHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(26) ^ word).wrapping_mul(K);
    }
}

impl Hasher for IdHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut last = [0u8; 8];
            last[..rest.len()].copy_from_slice(rest);
            self.add(u64::from_le_bytes(last) ^ ((rest.len() as u64) << 59));
        }
    }

    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.add(n as u64);
    }

    #[inline]
    fn write_u16(&mut self, n: u16) {
        self.add(n as u64);
    }

    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.add(n as u64);
    }

    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.add(n);
    }

    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.add(n as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}

pub type BuildIdHasher = BuildHasherDefault<IdHasher>;

/// A `HashMap` for keys the store makes itself; see the module docs.
pub type IdMap<K, V> = HashMap<K, V, BuildIdHasher>;

/// A `HashSet` for keys the store makes itself; see the module docs.
pub type IdSet<K> = HashSet<K, BuildIdHasher>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::{BuildHasher, Hash};

    fn hash<T: Hash>(t: T) -> u64 {
        BuildIdHasher::default().hash_one(t)
    }

    /// Bucket indexes are the hash's low bits: keys in a run, and keys in
    /// steps of a power of two, should spread over them.
    #[test]
    fn ids_spread_over_buckets() {
        for step in [1u64, 2, 8, 1024, 1 << 20, 1 << 32] {
            let buckets = 1 << 12;
            let mut used = vec![0u32; buckets];
            for i in 0..buckets as u64 {
                used[(hash(i * step) as usize) & (buckets - 1)] += 1;
            }
            let empty = used.iter().filter(|&&n| n == 0).count();
            // Random placement leaves about 1/e (37%) of the buckets empty.
            assert!(empty < buckets / 2, "step {step}: {empty} of {buckets} buckets empty");
            assert!(*used.iter().max().unwrap() < 12, "step {step}: {:?}", used.iter().max());
        }
    }

    #[test]
    fn byte_strings_of_different_lengths_differ() {
        let a = hash([0u8; 3].as_slice());
        let b = hash([0u8; 4].as_slice());
        assert_ne!(a, b);
        let mut h = IdHasher::default();
        h.write(&[0; 3]);
        let mut g = IdHasher::default();
        g.write(&[0; 4]);
        assert_ne!(h.finish(), g.finish());
    }

    #[test]
    fn maps_work() {
        let mut m: IdMap<(u8, u64), u64> = IdMap::default();
        for i in 0..10_000u64 {
            m.insert(((i % 3) as u8, i), i);
        }
        assert_eq!(m.len(), 10_000);
        assert!((0..10_000u64).all(|i| m[&((i % 3) as u8, i)] == i));
    }
}

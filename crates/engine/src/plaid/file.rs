//! Keeping the centroids of a compressed multi-vector index in a file, so that they need
//! not be trained again, nor every token vector assigned to its nearest, when the
//! database is opened.
//!
//! The file holds the centroids and residual values, and per token vector the centroid it
//! was assigned and a hash of what it was kept as (its norm and residual codes), but not the
//! codes: those are made again from the vectors read from the store, against the centroid
//! the file gives. A vector whose codes then hash the same is kept exactly as it was;
//! another, or one the file does not have, is assigned its nearest centroid again. Any
//! centroid gives correct results (the error of each vector is worked out from the vector
//! itself), so a file of another state can only make the cells of a few vectors worse.
//!
//! ```text
//! "GBPLAID1" | key | dims u32, bits u8, centroids u32, trained u64
//! per centroid: dims f32 | per code: its value f32
//! rows u64 | per row: token key u64, centroid u16, hash u64
//! checksum u64
//! ```
//!
//! The hash, the checksum and the writing are those of saved HNSW graphs (`hnsw/file.rs`).
//! A file that is not exactly as expected is ignored.

use std::collections::HashMap;
use std::io;
use std::path::Path;

use crate::hnsw::file::{Hash, Reader, read_checked, save_atomically};

use super::Codebook;

const MAGIC: &[u8; 8] = b"GBPLAID1";

/// A hash of a token vector as a compressed index keeps it.
pub(crate) fn row_hash(norm: f32, codes: &[u8]) -> u64 {
    let mut h = Hash::new();
    h.word(u64::from(norm.to_bits()));
    h.bytes(codes);
    h.finish(codes.len() as u64)
}

/// What a file holds.
pub(crate) struct Saved {
    pub book: Codebook,
    /// The token vectors the centroids were trained on.
    pub trained: u64,
    /// By token key: the centroid of the token vector, and the [`row_hash`] of it.
    pub rows: HashMap<u64, (u16, u64)>,
}

/// Writes `book`, trained on `trained` token vectors, and `rows` (token key, centroid,
/// [`row_hash`]) into `path`. `key` says what index it is of.
pub(crate) fn save(path: &Path, key: &[u8], book: &Codebook, trained: u64, rows: &[(u64, u16, u64)]) -> io::Result<()> {
    save_atomically(path, |w| {
        w.bytes(MAGIC)?;
        w.u32(key.len() as u32)?;
        w.bytes(key)?;
        w.u32(book.d as u32)?;
        w.bytes(&[book.bits])?;
        w.u32(book.len() as u32)?;
        w.u64(trained)?;
        for x in book.centroids.iter().chain(&book.weights) {
            w.u32(x.to_bits())?;
        }
        w.u64(rows.len() as u64)?;
        for &(token, centroid, hash) in rows {
            w.u64(token)?;
            w.u16(centroid)?;
            w.u64(hash)?;
        }
        Ok(())
    })
}

/// The contents of the file `path`, if it is of `key`, `dims` and `bits` and not damaged.
pub(crate) fn load(path: &Path, key: &[u8], dims: usize, bits: u8) -> Option<Saved> {
    let content = read_checked(path)?;
    let r = &mut Reader(&content);
    if r.bytes(8)? != MAGIC {
        return None;
    }
    let len = r.u32()?;
    let len = r.count(u64::from(len), 1)?;
    if r.bytes(len)? != key || r.u32()? as usize != dims || r.u8()? != bits {
        return None;
    }
    let count = r.u32()?;
    if count == 0 || count > graphbuff_core::CompressionConfig::MAX_CENTROIDS {
        return None;
    }
    let trained = r.u64()?;
    let levels = 1usize << bits;
    let values = r.count(u64::from(count).checked_mul(dims as u64)?.checked_add(levels as u64)?, 4)?;
    let mut floats = Vec::with_capacity(values);
    for _ in 0..values {
        let x = f32::from_bits(r.u32()?);
        if !x.is_finite() {
            return None;
        }
        floats.push(x);
    }
    let weights = floats.split_off(values - levels);
    if !weights.is_sorted() {
        return None;
    }
    let book = Codebook::from_parts(dims, bits, floats, weights);
    let n = r.u64()?;
    let n = r.count(n, 18)?;
    let mut rows = HashMap::with_capacity(n);
    for _ in 0..n {
        let (token, centroid, hash) = (r.u64()?, r.u16()?, r.u64()?);
        if u32::from(centroid) >= count || rows.insert(token, (centroid, hash)).is_some() {
            return None;
        }
    }
    r.is_empty().then_some(Saved { book, trained, rows })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_damage() {
        let path = std::env::temp_dir().join(format!("graphbuff-plaid-{}.cells", std::process::id()));
        let d = 6;
        let units: Vec<f32> = (0..300)
            .flat_map(|i| {
                let mut v: Vec<f32> = (0..d).map(|j| ((i * 7 + j * 13) % 11) as f32 - 5.0).collect();
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1.0);
                v.iter_mut().for_each(|x| *x /= n);
                v
            })
            .collect();
        let book = Codebook::train(&units, d, 8, 2, &|| Ok(())).unwrap();
        let rows = vec![(1, 0, 11), (2 << 20 | 3, 7, 22), (u64::MAX - 1, 3, 33)];
        save(&path, b"key", &book, 300, &rows).unwrap();
        assert!(!path.with_extension("tmp").exists());
        let saved = load(&path, b"key", d, 2).expect("loads");
        assert_eq!((saved.book.centroids(), &saved.book.weights[..]), (book.centroids(), &book.weights[..]));
        assert_eq!(saved.book.cutoffs, book.cutoffs);
        assert_eq!(saved.trained, 300);
        assert_eq!(saved.rows, rows.iter().map(|&(k, c, h)| (k, (c, h))).collect());
        // Of another index, other dimensions or bits.
        assert!(load(&path, b"other", d, 2).is_none());
        assert!(load(&path, b"key", d + 1, 2).is_none());
        assert!(load(&path, b"key", d, 4).is_none());
        // Damaged anywhere, cut short, or a centroid out of range.
        let bytes = std::fs::read(&path).unwrap();
        for at in [0, 9, 40, bytes.len() / 2, bytes.len() - 9, bytes.len() - 1] {
            let mut bad = bytes.clone();
            bad[at] ^= 0x10;
            std::fs::write(&path, &bad).unwrap();
            assert!(load(&path, b"key", d, 2).is_none(), "byte {at}");
        }
        std::fs::write(&path, &bytes[..bytes.len() - 20]).unwrap();
        assert!(load(&path, b"key", d, 2).is_none());
        save(&path, b"key", &book, 300, &[(1, 8, 0)]).unwrap();
        assert!(load(&path, b"key", d, 2).is_none(), "centroid 8 of 8");
        save(&path, b"key", &book, 300, &[(1, 0, 0), (1, 1, 0)]).unwrap();
        assert!(load(&path, b"key", d, 2).is_none(), "a token twice");
        let _ = std::fs::remove_file(&path);
    }
}

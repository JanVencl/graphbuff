//! Entry points for the fuzz targets in `fuzz/` (feature `fuzzing`).
//!
//! Each decodes bytes as a store reads them from disk after the checksum matched. Any input
//! must give a value or an error, never a panic.

/// The first byte picks the format, the rest is its body: a hybrid snapshot, a hybrid
/// write-ahead log record (applied to an empty graph), persistent metadata, a persistent
/// record or B-tree page, or one property value.
pub fn storage(data: &[u8]) {
    let Some((&which, rest)) = data.split_first() else { return };
    match which % 5 {
        0 => crate::hybrid::fuzz_snapshot(rest),
        1 => crate::hybrid::fuzz_wal_record(rest),
        2 => crate::persistent::fuzz_meta(rest),
        3 => crate::persistent::fuzz_page(rest),
        _ => crate::codec::fuzz_value(rest),
    }
}

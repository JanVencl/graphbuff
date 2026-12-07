//! The handshake: version negotiation and the manifest (Bolt 5.7+).

use super::*;

/// What the client's proposals ask for: a version, or the manifest.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Handshake {
    Version(u8, u8),
    Manifest,
}

/// The newest version served of the 5.x range `lowest..=minor`.
pub(super) fn best_v5(lowest: u8, minor: u8) -> Option<u8> {
    let mut best = minor.min(MAX_V5_MINOR);
    if best == SKIPPED_V5_MINOR {
        best -= 1;
    }
    (best >= lowest).then_some(best)
}

/// What a client and the server agree on, from the client's four proposals (in its order
/// of preference).
pub(super) fn negotiate(proposals: &[u8]) -> Option<Handshake> {
    for slot in proposals.as_chunks::<4>().0 {
        if *slot == MANIFEST_V1 {
            return Some(Handshake::Manifest);
        }
        let [_, range, minor, major] = *slot;
        let lowest = minor.saturating_sub(range);
        match major {
            5 => {
                if let Some(m) = best_v5(lowest, minor) {
                    return Some(Handshake::Version(5, m));
                }
            }
            4 if minor >= 4 && lowest <= 4 => return Some(Handshake::Version(4, 4)),
            _ => {}
        }
    }
    None
}

/// Whether `(major, minor)` is a version served.
pub(super) fn served(major: u8, minor: u8) -> bool {
    matches!((major, minor), (4, 4)) || (major == 5 && minor <= MAX_V5_MINOR && minor != SKIPPED_V5_MINOR)
}

/// The server's manifest: `00 00 01 FF`, the number of version ranges (a varint), the
/// ranges, and the capabilities (a varint; none).
pub(super) fn manifest() -> Vec<u8> {
    let mut out = MANIFEST_V1.to_vec();
    out.push(MANIFEST_VERSIONS.len() as u8);
    for v in MANIFEST_VERSIONS {
        out.extend(v);
    }
    out.push(0);
    out
}

/// Reads a varint (7 bits per byte, least significant first, high bit set on all but
/// the last byte).
pub(super) fn read_varint(stream: &mut Stream, keep_going: &dyn Fn() -> bool) -> io::Result<Option<u64>> {
    let mut value = 0u64;
    for shift in (0..64).step_by(7) {
        let mut b = [0u8];
        if !read_full(stream, &mut b, keep_going)? {
            return Ok(None);
        }
        value |= u64::from(b[0] & 0x7F) << shift;
        if b[0] & 0x80 == 0 {
            return Ok(Some(value));
        }
    }
    Err(io::Error::new(ErrorKind::InvalidData, "varint too long"))
}

/// Reads exactly `buf.len()` bytes. Read timeouts are retried while `keep_going` says
/// so; `Ok(false)` means it said stop.
pub(super) fn read_full(stream: &mut impl Read, buf: &mut [u8], keep_going: &dyn Fn() -> bool) -> io::Result<bool> {
    let mut filled = 0;
    while filled < buf.len() {
        match stream.read(&mut buf[filled..]) {
            Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
            Ok(n) => filled += n,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                if !keep_going() {
                    return Ok(false);
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

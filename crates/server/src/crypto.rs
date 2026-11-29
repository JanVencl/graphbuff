//! The little cryptography the server needs besides Argon2id (password hashes, from the
//! `argon2` crate): SHA-256 and HMAC-SHA256 (from `sha2` and `hmac`; the cache of verified
//! logins, API tokens, OAuth state), base64 (from `base64`; HTTP Basic authentication, PHC
//! hash strings), constant-time comparison (from `subtle`), random salts and secrets.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD_NO_PAD;
use hmac::{KeyInit, Mac};
use sha2::Digest;
use subtle::ConstantTimeEq;

/// A SHA-256 hash in progress.
#[derive(Clone)]
pub(crate) struct Sha256(sha2::Sha256);

impl Sha256 {
    pub(crate) fn new() -> Self {
        Sha256(sha2::Sha256::new())
    }

    pub(crate) fn update(&mut self, data: &[u8]) {
        self.0.update(data);
    }

    pub(crate) fn finish(self) -> [u8; 32] {
        self.0.finalize().into()
    }
}

/// HMAC-SHA256 (RFC 2104) of `data` with a 32-byte `key`.
pub(crate) fn hmac_sha256(key: &[u8; 32], data: &[u8]) -> [u8; 32] {
    let mut mac = hmac::Hmac::<sha2::Sha256>::new_from_slice(key).expect("HMAC takes keys of any length");
    mac.update(data);
    mac.finalize().into_bytes().into()
}

pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    sha2::Sha256::digest(data).into()
}

/// Compares in constant time (for equal lengths; with `subtle`), so timing reveals no
/// matching prefix. Different lengths are unequal at once.
pub(crate) fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    a.ct_eq(b).into()
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Encodes standard base64 without padding (as PHC strings use it).
pub(crate) fn base64_encode(data: &[u8]) -> String {
    STANDARD_NO_PAD.encode(data)
}

/// Decodes standard base64 (with or without padding). Any number of trailing `=` is
/// ignored; anything else outside the alphabet (whitespace too), a single leftover
/// character or nonzero leftover bits is refused.
pub(crate) fn base64_decode(s: &str) -> Option<Vec<u8>> {
    STANDARD_NO_PAD.decode(s.trim_end_matches('=')).ok()
}

/// Reads `hex` digits (lowercase, as [`hex`] writes them) into `N` bytes.
pub(crate) fn unhex<const N: usize>(s: &str) -> Option<[u8; N]> {
    let digit = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let s = s.as_bytes();
    if s.len() != 2 * N {
        return None;
    }
    let mut out = [0u8; N];
    for (o, [hi, lo]) in out.iter_mut().zip(s.as_chunks::<2>().0) {
        *o = digit(*hi)? << 4 | digit(*lo)?;
    }
    Some(out)
}

/// Random bytes for secrets, from the operating system's generator.
pub(crate) fn secret_bytes<const N: usize>() -> std::io::Result<[u8; N]> {
    let mut out = [0u8; N];
    fill_secret(&mut out)?;
    Ok(out)
}

#[cfg(unix)]
fn fill_secret(out: &mut [u8]) -> std::io::Result<()> {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")?.read_exact(out)
}

#[cfg(windows)]
fn fill_secret(out: &mut [u8]) -> std::io::Result<()> {
    const USE_SYSTEM_PREFERRED_RNG: u32 = 2;

    #[link(name = "bcrypt")]
    unsafe extern "system" {
        fn BCryptGenRandom(algorithm: *mut std::ffi::c_void, buffer: *mut u8, length: u32, flags: u32) -> i32;
    }

    let len = u32::try_from(out.len()).map_err(std::io::Error::other)?;
    // SAFETY: the buffer is valid for `len` bytes; no algorithm handle with this flag.
    let status = unsafe { BCryptGenRandom(std::ptr::null_mut(), out.as_mut_ptr(), len, USE_SYSTEM_PREFERRED_RNG) };
    if status == 0 {
        Ok(())
    } else {
        Err(std::io::Error::other(format!("BCryptGenRandom failed ({status:#x})")))
    }
}

#[cfg(not(any(unix, windows)))]
fn fill_secret(_: &mut [u8]) -> std::io::Result<()> {
    Err(std::io::Error::other("no source of random secrets on this platform"))
}

/// Unpredictable bytes for salts: the process's random hash keys (from the operating
/// system), a counter and the clock, hashed with SHA-256. Salts need to be unique, not
/// secret; this is not meant for keys.
pub(crate) fn random_bytes() -> [u8; 32] {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let mut h = Sha256::new();
    for salt in 0..4u64 {
        let mut k = RandomState::new().build_hasher();
        k.write_u64(salt);
        k.write_u64(n);
        h.update(&k.finish().to_le_bytes());
    }
    h.update(&n.to_le_bytes());
    h.update(&nanos.to_le_bytes());
    h.update(&std::process::id().to_le_bytes());
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmac_vectors() {
        // RFC 4231, test case 2 (a short key is padded with zeros either way).
        let mut key = [0u8; 32];
        key[..4].copy_from_slice(b"Jefe");
        assert_eq!(
            hex(&hmac_sha256(&key, b"what do ya want for nothing?")),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }

    #[test]
    fn sha256_vectors() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Fed in uneven pieces across block boundaries.
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8).collect();
        let mut h = Sha256::new();
        for piece in data.chunks(37) {
            h.update(piece);
        }
        assert_eq!(h.finish(), sha256(&data));
        let million_a = vec![b'a'; 1_000_000];
        assert_eq!(
            hex(&sha256(&million_a)),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn base64_and_salts() {
        assert_eq!(base64_decode("YWxpY2U6c2VjcmV0").unwrap(), b"alice:secret");
        assert_eq!(base64_decode("YQ==").unwrap(), b"a");
        assert_eq!(base64_decode("YWI=").unwrap(), b"ab");
        assert_eq!(base64_decode("YWI").unwrap(), b"ab");
        assert_eq!(base64_decode("").unwrap(), b"");
        assert!(base64_decode("Y").is_none());
        assert!(base64_decode("YW!=").is_none());
        // As the hand-written decoder did: any trailing `=`, no whitespace, no `=` inside,
        // no nonzero leftover bits.
        assert_eq!(base64_decode("YQ=").unwrap(), b"a");
        assert_eq!(base64_decode("YWJj====").unwrap(), b"abc");
        assert_eq!(base64_decode("=").unwrap(), b"");
        for bad in ["YQ ", " YQ", "Y Q", "YWxp\nY2U", "YQ==YQ", "YR", "YWJ", "Y-_/", "YWI\0"] {
            assert!(base64_decode(bad).is_none(), "{bad:?}");
        }
        for (data, text) in [(&b""[..], ""), (b"a", "YQ"), (b"ab", "YWI"), (b"abc", "YWJj"), (b"alice:secret", "YWxpY2U6c2VjcmV0")] {
            assert_eq!(base64_encode(data), text);
            assert_eq!(base64_decode(text).unwrap(), data);
        }
        assert_ne!(random_bytes(), random_bytes());
        let (a, b) = (secret_bytes::<32>().unwrap(), secret_bytes::<32>().unwrap());
        assert!(a != b && a != [0; 32] && b != [0; 32]);
        assert_eq!(unhex::<32>(&hex(&a)), Some(a));
        for bad in ["", "0", "0g", "0A", "000", "é"] {
            assert_eq!(unhex::<1>(bad), None, "{bad}");
        }
        assert!(same_bytes(b"abc", b"abc"));
        assert!(!same_bytes(b"abc", b"abd"));
        assert!(!same_bytes(b"abc", b"ab"));
        assert!(!same_bytes(b"ab", b"abc"));
        assert!(same_bytes(b"", b""));
        assert!(!same_bytes(b"", b"a"));
    }
}

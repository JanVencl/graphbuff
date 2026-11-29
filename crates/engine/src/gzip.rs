//! Reading gzip files (RFC 1952) for `LOAD CSV`, with the `flate2` crate. The file streams:
//! only a window of it is in memory. Several members one after the other (as `cat a.gz
//! b.gz` makes) read as one, and zero bytes after the last member are ignored; each
//! member's CRC-32 and length are checked.

use std::io::{self, BufRead, Read};

/// Whether `bytes` start like a gzip file.
pub(crate) fn is_gzip(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0x1f, 0x8b])
}

/// The decompressed bytes of a gzip stream.
pub(crate) struct GzDecoder<R: BufRead> {
    /// The member being read; `None` once the stream has ended.
    member: Option<flate2::bufread::GzDecoder<R>>,
}

impl<R: BufRead> GzDecoder<R> {
    pub(crate) fn new(input: R) -> Self {
        GzDecoder {
            member: Some(flate2::bufread::GzDecoder::new(input)),
        }
    }
}

impl<R: BufRead> Read for GzDecoder<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        while let Some(member) = &mut self.member {
            let n = member.read(buf).map_err(bad)?;
            if n > 0 || buf.is_empty() {
                return Ok(n);
            }
            // The member ended (and its checksum matched): another one, or the end.
            let mut input = self.member.take().expect("a member").into_inner();
            if !only_zeros_left(&mut input)? {
                self.member = Some(flate2::bufread::GzDecoder::new(input));
            }
        }
        Ok(0)
    }
}

/// Whether nothing, or only zero padding, is left in `input` (consuming the padding).
fn only_zeros_left(input: &mut impl BufRead) -> io::Result<bool> {
    loop {
        let buf = input.fill_buf()?;
        match buf.first() {
            None => return Ok(true),
            Some(0) => {
                let n = buf.iter().take_while(|&&b| b == 0).count();
                input.consume(n);
            }
            Some(_) => return Ok(false),
        }
    }
}

/// A decoding error as `LOAD CSV` reports it: `gzip: …`, invalid data.
fn bad(e: io::Error) -> io::Error {
    let msg = match e.kind() {
        io::ErrorKind::UnexpectedEof => "the file ends too early".to_string(),
        _ => e.to_string(),
    };
    io::Error::new(io::ErrorKind::InvalidData, format!("gzip: {msg}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gunzip(bytes: &[u8]) -> io::Result<Vec<u8>> {
        let mut out = Vec::new();
        GzDecoder::new(bytes).read_to_end(&mut out)?;
        Ok(out)
    }

    /// `printf 'name,age\nAnn,31\nBob,42\n' | gzip -9n` (fixed Huffman codes).
    const SMALL: &[u8] = &[
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0xff, 0xcb, 0x4b, 0xcc, 0x4d, 0xd5, 0x49, 0x4c, 0x4f,
        0xe5, 0x72, 0xcc, 0xcb, 0xd3, 0x31, 0x36, 0xe4, 0x72, 0xca, 0x4f, 0xd2, 0x31, 0x31, 0xe2, 0x02, 0x00, 0x56,
        0x83, 0x28, 0xf8, 0x17, 0x00, 0x00, 0x00,
    ];

    /// CRC-32 (IEEE, as gzip uses it), for the hand-made streams below.
    fn crc32(data: &[u8]) -> u32 {
        let mut crc = !0u32;
        for &b in data {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
            }
        }
        !crc
    }

    #[test]
    fn fixed_and_multi_member() {
        assert_eq!(gunzip(SMALL).unwrap(), b"name,age\nAnn,31\nBob,42\n");
        let two = [SMALL, SMALL].concat();
        assert_eq!(gunzip(&two).unwrap(), b"name,age\nAnn,31\nBob,42\nname,age\nAnn,31\nBob,42\n");
        let mut damaged = SMALL.to_vec();
        damaged[SMALL.len() - 6] ^= 1;
        assert!(gunzip(&damaged).is_err());
        assert!(gunzip(&SMALL[..20]).is_err());
        assert!(gunzip(b"plain text").is_err());
    }

    #[test]
    fn stored_blocks() {
        // A stored block by hand: header, BFINAL=1 BTYPE=00, LEN/NLEN, data, trailer.
        let data = b"hello, stored";
        let mut gz = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0xff, 0x01];
        gz.extend_from_slice(&(data.len() as u16).to_le_bytes());
        gz.extend_from_slice(&(!(data.len() as u16)).to_le_bytes());
        gz.extend_from_slice(data);
        gz.extend_from_slice(&crc32(data).to_le_bytes());
        gz.extend_from_slice(&(data.len() as u32).to_le_bytes());
        assert_eq!(gunzip(&gz).unwrap(), data);
    }

    #[test]
    fn padding_and_errors() {
        // Zero bytes after the last member are padding (as tape archives add); anything
        // else after a member must be another member.
        let padded = [SMALL, &[0; 700]].concat();
        assert_eq!(gunzip(&padded).unwrap(), b"name,age\nAnn,31\nBob,42\n");
        let padded_two = [SMALL, &[0, 0], SMALL, &[0]].concat();
        assert_eq!(gunzip(&padded_two).unwrap().len(), 2 * 23);
        assert!(gunzip(&[SMALL, b"x"].concat()).is_err());
        assert!(gunzip(&[SMALL, &[0, 0x1f]].concat()).is_err());
        for bad in [&b""[..], &SMALL[..2], &SMALL[..SMALL.len() - 1]] {
            let e = gunzip(bad).unwrap_err();
            assert_eq!((e.kind(), e.to_string()), (io::ErrorKind::InvalidData, "gzip: the file ends too early".into()));
        }
        // Reserved header flags must be zero (RFC 1952, 2.3.1.2).
        let mut reserved = SMALL.to_vec();
        reserved[3] |= 0x20;
        assert!(gunzip(&reserved).is_err());
        let mut damaged = SMALL.to_vec();
        damaged[SMALL.len() - 6] ^= 1;
        let e = gunzip(&damaged).unwrap_err();
        assert!(e.kind() == io::ErrorKind::InvalidData && e.to_string().starts_with("gzip: "), "{e}");
    }
}

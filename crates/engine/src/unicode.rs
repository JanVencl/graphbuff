//! Unicode normalization (UAX #15): NFC, NFD, NFKC and NFKD, for `normalize()` and
//! `IS NORMALIZED`, by the `unicode-normalization` crate.

use unicode_normalization::UnicodeNormalization;

/// A Unicode normalization form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalForm {
    Nfc,
    Nfd,
    Nfkc,
    Nfkd,
}

impl NormalForm {
    /// The form named `name` (`NFC`, `NFD`, `NFKC` or `NFKD`, any case).
    pub fn parse(name: &str) -> Option<NormalForm> {
        Some(match name.to_ascii_uppercase().as_str() {
            "NFC" => NormalForm::Nfc,
            "NFD" => NormalForm::Nfd,
            "NFKC" => NormalForm::Nfkc,
            "NFKD" => NormalForm::Nfkd,
            _ => return None,
        })
    }
}

/// `s` in normal form `form`.
pub fn normalize(s: &str, form: NormalForm) -> String {
    // Fast path: ASCII is in every normal form.
    if s.is_ascii() {
        return s.to_string();
    }
    match form {
        NormalForm::Nfc => s.nfc().collect(),
        NormalForm::Nfd => s.nfd().collect(),
        NormalForm::Nfkc => s.nfkc().collect(),
        NormalForm::Nfkd => s.nfkd().collect(),
    }
}

/// Whether `s` is in normal form `form`.
pub fn is_normalized(s: &str, form: NormalForm) -> bool {
    use unicode_normalization::{is_nfc, is_nfd, is_nfkc, is_nfkd};
    s.is_ascii()
        || match form {
            NormalForm::Nfc => is_nfc(s),
            NormalForm::Nfd => is_nfd(s),
            NormalForm::Nfkc => is_nfkc(s),
            NormalForm::Nfkd => is_nfkd(s),
        }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basics() {
        assert_eq!(normalize("\u{212B}", NormalForm::Nfc), "\u{C5}");
        assert_eq!(normalize("\u{C5}", NormalForm::Nfd), "A\u{30A}");
        assert_eq!(normalize("\u{FE64}", NormalForm::Nfkc), "<");
        assert_eq!(normalize("\u{FE64}", NormalForm::Nfc), "\u{FE64}");
        assert_eq!(normalize("\u{FB01}", NormalForm::Nfkd), "fi");
        assert_eq!(normalize("\u{D55C}", NormalForm::Nfd), "\u{1112}\u{1161}\u{11AB}");
        assert_eq!(normalize("\u{1112}\u{1161}\u{11AB}", NormalForm::Nfc), "\u{D55C}");
        // Canonical ordering: dot below (220) before dot above (230).
        assert_eq!(normalize("q\u{307}\u{323}", NormalForm::Nfd), "q\u{323}\u{307}");
        assert_eq!(normalize("s\u{323}\u{307}", NormalForm::Nfc), "\u{1E69}");
        assert!(is_normalized("\u{C5}", NormalForm::Nfc));
        assert!(!is_normalized("\u{C5}", NormalForm::Nfd));
        // New in Unicode 18: subscript w, a compatibility decomposition.
        assert_eq!(normalize("\u{209D}", NormalForm::Nfkc), "w");
        assert!(!is_normalized("\u{209D}", NormalForm::Nfkd));
        assert!(unicode_normalization::UNICODE_VERSION >= (18, 0, 0));
    }

    /// Checks every line of the Unicode conformance test file, if `NORMALIZATION_TEST`
    /// names it (https://www.unicode.org/Public/<version>/ucd/NormalizationTest.txt).
    #[test]
    fn conformance() {
        let Ok(path) = std::env::var("NORMALIZATION_TEST") else {
            return;
        };
        let text = std::fs::read_to_string(path).expect("NormalizationTest.txt");
        let mut listed = std::collections::HashSet::new();
        let mut part1 = false;
        let mut checked = 0;
        for line in text.lines() {
            if line.starts_with("@Part") {
                part1 = line.starts_with("@Part1");
                continue;
            }
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let cols: Vec<String> = line
                .split(';')
                .take(5)
                .map(|f| {
                    f.split_whitespace()
                        .map(|h| char::from_u32(u32::from_str_radix(h, 16).unwrap()).unwrap())
                        .collect()
                })
                .collect();
            let [c1, c2, c3, c4, c5] = &cols[..] else { panic!("{line}") };
            for x in [c1, c2, c3] {
                assert_eq!(&normalize(x, NormalForm::Nfc), c2, "NFC {line}");
                assert_eq!(&normalize(x, NormalForm::Nfd), c3, "NFD {line}");
            }
            for x in [c4, c5] {
                assert_eq!(&normalize(x, NormalForm::Nfc), c4, "NFC {line}");
                assert_eq!(&normalize(x, NormalForm::Nfd), c5, "NFD {line}");
            }
            for x in [c1, c2, c3, c4, c5] {
                assert_eq!(&normalize(x, NormalForm::Nfkc), c4, "NFKC {line}");
                assert_eq!(&normalize(x, NormalForm::Nfkd), c5, "NFKD {line}");
            }
            if part1 {
                listed.insert(c1.chars().next().unwrap());
            }
            checked += 1;
        }
        // Every char not in part 1 is unchanged by every form.
        for c in (0..=0x10FFFFu32).filter_map(char::from_u32).filter(|c| !listed.contains(c)) {
            let s = c.to_string();
            for form in [NormalForm::Nfc, NormalForm::Nfd, NormalForm::Nfkc, NormalForm::Nfkd] {
                assert_eq!(normalize(&s, form), s, "{form:?} U+{:04X}", c as u32);
            }
        }
        assert!(checked > 10_000);
    }
}

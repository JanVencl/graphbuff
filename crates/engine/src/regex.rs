//! Regular expressions for Cypher's `=~`: Java's syntax, matched with the `regex` crate.
//!
//! The syntax is the common subset of Java's (which Cypher uses): literals, `.`, classes
//! `[a-z]` / `[^…]`, `\d \w \s` and their negations, escapes, groups `(…)`, `(?:…)`,
//! `(?<name>…)`, alternation `|`, quantifiers `* + ? {n} {n,} {n,m}` (lazy forms too),
//! anchors `^ $ \A \z \Z`, word boundaries `\b \B`, quoting `\Q…\E`, and the flags `i`,
//! `s`, `m` (`(?i)`, `(?i:…)`, `(?-i)`). Lookaround, backreferences and possessive
//! quantifiers are rejected.
//!
//! A pattern is parsed here (so the syntax and the error messages are Java's), then written
//! out in the `regex` crate's syntax, which matches in time linear in the input, whatever
//! the pattern. `=~` asks whether the *whole* string matches.
//!
//! Where the two differ, the translation keeps Java's meaning: `\d \w \s` and `\b` are
//! ASCII, `.` leaves out all of Java's line terminators. Two assertions need a look ahead
//! that the `regex` crate does not have, and are close but not the same: without `m`, `$`
//! and `\Z` match only at the end (Java also allows a final line break after them, which
//! a whole-string match can only use if the pattern goes on to read it); with `m`, `^`
//! also matches at the very end after a line break, and `$` not between `\r` and `\n`.

use graphbuff_core::{Error, Result};

/// A compiled regular expression.
#[derive(Debug, Clone)]
pub(crate) struct Regex {
    re: regex::Regex,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Assertion {
    /// `^`: start of input (or of a line, with `m`).
    LineStart { multiline: bool },
    /// `$`: end of input or before a final line break (or end of a line, with `m`).
    LineEnd { multiline: bool },
    /// `\A`
    InputStart,
    /// `\z`
    InputEnd,
    /// `\Z`: end of input, or before a final line break.
    InputEndOrNewline,
    WordBoundary,
    NotWordBoundary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClassItem {
    Range(char, char),
    Digit(bool),
    Word(bool),
    Space(bool),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Class {
    items: Vec<ClassItem>,
    negated: bool,
    ignore_case: bool,
}

impl Class {
    fn single(c: char, ignore_case: bool) -> Class {
        Class {
            items: vec![ClassItem::Range(c, c)],
            negated: false,
            ignore_case,
        }
    }
}

#[derive(Debug, Clone)]
enum Node {
    Empty,
    Class(Class),
    /// `.`; `true` if it also matches line breaks (flag `s`).
    Any(bool),
    Assert(Assertion),
    Concat(Vec<Node>),
    Alt(Vec<Node>),
    Repeat {
        node: Box<Node>,
        min: u32,
        max: Option<u32>,
    },
}

/// Largest repetition count accepted.
const MAX_REPEAT: u32 = 1000;
/// Most memory a compiled pattern may take.
const MAX_SIZE: usize = 10 << 20;

#[derive(Debug, Clone, Copy, Default)]
struct Flags {
    ignore_case: bool,
    dot_all: bool,
    multiline: bool,
}

struct Parser<'p> {
    chars: Vec<char>,
    pos: usize,
    src: &'p str,
}

impl Parser<'_> {
    fn err<T>(&self, msg: &str) -> Result<T> {
        Err(Error::Runtime(format!("invalid regular expression `{}`: {msg}", self.src)))
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    /// Alternatives up to `)` or the end. `flags` may be changed by inline flags, which
    /// last until the end of the enclosing group.
    fn alternation(&mut self, flags: &mut Flags) -> Result<Node> {
        let mut alts = vec![self.sequence(flags)?];
        while self.eat('|') {
            alts.push(self.sequence(flags)?);
        }
        Ok(if alts.len() == 1 { alts.pop().expect("one") } else { Node::Alt(alts) })
    }

    fn sequence(&mut self, flags: &mut Flags) -> Result<Node> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let atom = match self.atom(flags)? {
                Some(a) => a,
                None => continue, // inline flags, or an empty `\Q\E`
            };
            items.push(self.quantified(atom)?);
        }
        Ok(match items.len() {
            0 => Node::Empty,
            1 => items.pop().expect("one"),
            _ => Node::Concat(items),
        })
    }

    fn quantified(&mut self, atom: Node) -> Result<Node> {
        let (min, max) = match self.peek() {
            Some('{') => match self.counted()? {
                Some(b) => b,
                None => return Ok(atom),
            },
            Some(c @ ('*' | '+' | '?')) => {
                self.pos += 1;
                match c {
                    '*' => (0, None),
                    '+' => (1, None),
                    _ => (0, Some(1)),
                }
            }
            _ => return Ok(atom),
        };
        if matches!(atom, Node::Assert(_)) {
            return self.err("a quantifier cannot follow an anchor");
        }
        if self.eat('+') {
            return self.err("possessive quantifiers are not supported");
        }
        self.eat('?'); // lazy: the same for a whole-string match
        if self.peek().is_some_and(|c| matches!(c, '*' | '+' | '?')) {
            return self.err("a quantifier cannot follow another one");
        }
        Ok(Node::Repeat {
            node: Box::new(atom),
            min,
            max,
        })
    }

    /// `{n}`, `{n,}`, `{n,m}` at the current position (consumed), or `None` if the brace
    /// does not start one (it is then a literal `{`).
    fn counted(&mut self) -> Result<Option<(u32, Option<u32>)>> {
        let start = self.pos;
        self.pos += 1;
        let num = |p: &mut Self| -> Option<u32> {
            let s = p.pos;
            while p.peek().is_some_and(|c| c.is_ascii_digit()) {
                p.pos += 1;
            }
            p.chars[s..p.pos].iter().collect::<String>().parse().ok()
        };
        let Some(min) = num(self) else {
            self.pos = start;
            return Ok(None);
        };
        let max = if self.eat(',') { num(self) } else { Some(min) };
        if !self.eat('}') {
            self.pos = start;
            return Ok(None);
        }
        if min > MAX_REPEAT || max.is_some_and(|m| m > MAX_REPEAT) {
            return self.err("repetition count is too large");
        }
        if max.is_some_and(|m| m < min) {
            return self.err("repetition range is out of order");
        }
        Ok(Some((min, max)))
    }

    fn atom(&mut self, flags: &mut Flags) -> Result<Option<Node>> {
        let c = self.peek().expect("caller checked");
        self.pos += 1;
        Ok(Some(match c {
            '.' => Node::Any(flags.dot_all),
            '^' => Node::Assert(Assertion::LineStart {
                multiline: flags.multiline,
            }),
            '$' => Node::Assert(Assertion::LineEnd {
                multiline: flags.multiline,
            }),
            '[' => Node::Class(self.class(flags)?),
            '(' => return self.group(flags),
            '\\' => return self.escape(flags),
            '*' | '+' | '?' => return self.err("a quantifier needs something to repeat"),
            '{' => {
                self.pos -= 1;
                if self.counted()?.is_some() {
                    return self.err("a quantifier needs something to repeat");
                }
                self.pos += 1;
                Node::Class(Class::single('{', flags.ignore_case))
            }
            c => Node::Class(Class::single(c, flags.ignore_case)),
        }))
    }

    /// After `(`.
    fn group(&mut self, flags: &mut Flags) -> Result<Option<Node>> {
        let mut inner = *flags;
        if self.eat('?') {
            match self.peek() {
                Some(':') => self.pos += 1,
                Some('<') if !matches!(self.chars.get(self.pos + 1), Some('=' | '!')) => {
                    self.pos += 1;
                    while self.peek().is_some_and(|c| c.is_ascii_alphanumeric()) {
                        self.pos += 1;
                    }
                    if !self.eat('>') {
                        return self.err("unterminated group name");
                    }
                }
                Some('=' | '!' | '<' | '>') => {
                    return self.err("lookaround and atomic groups are not supported");
                }
                _ => {
                    // Flags: `(?i)` (rest of the enclosing group) or `(?i:…)`.
                    let mut on = true;
                    let mut f = *flags;
                    loop {
                        match self.peek() {
                            Some('-') => on = false,
                            Some('i') => f.ignore_case = on,
                            Some('s') => f.dot_all = on,
                            Some('m') => f.multiline = on,
                            Some('u' | 'U' | 'd') => {}
                            Some(')') => {
                                self.pos += 1;
                                *flags = f;
                                return Ok(None);
                            }
                            Some(':') => {
                                self.pos += 1;
                                inner = f;
                                break;
                            }
                            _ => return self.err("unknown group flag"),
                        }
                        self.pos += 1;
                    }
                }
            }
        }
        let node = self.alternation(&mut inner)?;
        if !self.eat(')') {
            return self.err("missing ')'");
        }
        Ok(Some(node))
    }

    /// After `\` outside a class.
    fn escape(&mut self, flags: &Flags) -> Result<Option<Node>> {
        let Some(c) = self.peek() else {
            return self.err("trailing backslash");
        };
        self.pos += 1;
        let assert = |a| Ok(Some(Node::Assert(a)));
        match c {
            'A' => return assert(Assertion::InputStart),
            'z' => return assert(Assertion::InputEnd),
            'Z' => return assert(Assertion::InputEndOrNewline),
            'b' => return assert(Assertion::WordBoundary),
            'B' => return assert(Assertion::NotWordBoundary),
            'Q' => {
                let mut lits = Vec::new();
                while self.pos < self.chars.len() {
                    if self.chars[self.pos] == '\\' && self.chars.get(self.pos + 1) == Some(&'E') {
                        self.pos += 2;
                        break;
                    }
                    lits.push(Node::Class(Class::single(self.chars[self.pos], flags.ignore_case)));
                    self.pos += 1;
                }
                return Ok(match lits.len() {
                    0 => None,
                    1 => lits.pop(),
                    _ => Some(Node::Concat(lits)),
                });
            }
            '1'..='9' | 'k' => return self.err("backreferences are not supported"),
            _ => {}
        }
        self.pos -= 1;
        let item = self.class_escape()?;
        Ok(Some(Node::Class(Class {
            items: vec![item],
            negated: false,
            ignore_case: flags.ignore_case,
        })))
    }

    /// An escape that stands for characters (after `\`, at the escaped character).
    fn class_escape(&mut self) -> Result<ClassItem> {
        let Some(c) = self.peek() else {
            return self.err("trailing backslash");
        };
        self.pos += 1;
        let ch = |c| Ok(ClassItem::Range(c, c));
        match c {
            'd' => Ok(ClassItem::Digit(false)),
            'D' => Ok(ClassItem::Digit(true)),
            'w' => Ok(ClassItem::Word(false)),
            'W' => Ok(ClassItem::Word(true)),
            's' => Ok(ClassItem::Space(false)),
            'S' => Ok(ClassItem::Space(true)),
            't' => ch('\t'),
            'n' => ch('\n'),
            'r' => ch('\r'),
            'f' => ch('\u{c}'),
            'e' => ch('\u{1b}'),
            'a' => ch('\u{7}'),
            '0' => {
                let mut v = 0u32;
                let mut n = 0;
                while n < 3 && self.peek().is_some_and(|c| ('0'..='7').contains(&c)) {
                    v = v * 8 + self.peek().and_then(|c| c.to_digit(8)).expect("octal digit");
                    self.pos += 1;
                    n += 1;
                }
                if n == 0 {
                    return self.err("octal escape needs digits");
                }
                ch(char::from_u32(v).expect("small octal"))
            }
            'x' | 'u' => {
                let digits: String = if c == 'x' && self.eat('{') {
                    let s = self.pos;
                    while self.peek().is_some_and(|c| c != '}') {
                        self.pos += 1;
                    }
                    let d = self.chars[s..self.pos].iter().collect();
                    if !self.eat('}') {
                        return self.err("unterminated \\x{…}");
                    }
                    d
                } else {
                    let n = if c == 'x' { 2 } else { 4 };
                    let end = (self.pos + n).min(self.chars.len());
                    let d = self.chars[self.pos..end].iter().collect();
                    self.pos = end;
                    d
                };
                match u32::from_str_radix(&digits, 16).ok().and_then(char::from_u32) {
                    Some(c) => ch(c),
                    None => self.err("invalid hexadecimal escape"),
                }
            }
            c if c.is_ascii_alphanumeric() => self.err(&format!("unsupported escape \\{c}")),
            c => ch(c),
        }
    }

    /// After `[`.
    fn class(&mut self, flags: &Flags) -> Result<Class> {
        let negated = self.eat('^');
        let mut items = Vec::new();
        let mut first = true;
        loop {
            let Some(c) = self.peek() else {
                return self.err("missing ']'");
            };
            if c == ']' && !first {
                self.pos += 1;
                break;
            }
            first = false;
            if c == '[' || (c == '&' && self.chars.get(self.pos + 1) == Some(&'&')) {
                return self.err("nested classes and class intersections are not supported");
            }
            let lo = self.class_atom()?;
            // A range `a-z`, unless the `-` is last.
            if self.peek() == Some('-') && self.chars.get(self.pos + 1).is_some_and(|&c| c != ']') {
                self.pos += 1;
                let hi = self.class_atom()?;
                match (lo, hi) {
                    (ClassItem::Range(a, _), ClassItem::Range(b, _)) if a <= b => items.push(ClassItem::Range(a, b)),
                    (ClassItem::Range(..), ClassItem::Range(..)) => return self.err("class range is out of order"),
                    _ => return self.err("a class range needs single characters"),
                }
            } else {
                items.push(lo);
            }
        }
        Ok(Class {
            items,
            negated,
            ignore_case: flags.ignore_case,
        })
    }

    fn class_atom(&mut self) -> Result<ClassItem> {
        let c = self.peek().expect("caller checked");
        self.pos += 1;
        if c == '\\' {
            return self.class_escape();
        }
        Ok(ClassItem::Range(c, c))
    }
}

impl Regex {
    pub fn new(src: &str) -> Result<Regex> {
        let mut p = Parser {
            chars: src.chars().collect(),
            pos: 0,
            src,
        };
        let mut flags = Flags::default();
        let node = p.alternation(&mut flags)?;
        if p.pos < p.chars.len() {
            return p.err("unbalanced ')'");
        }
        let mut pattern = String::from("\\A(?:");
        emit(&node, &mut pattern);
        pattern.push_str(")\\z");
        match regex::RegexBuilder::new(&pattern).size_limit(MAX_SIZE).nest_limit(1000).build() {
            Ok(re) => Ok(Regex { re }),
            // The translation is valid syntax: only the limits can fail.
            Err(_) => p.err("pattern is too large"),
        }
    }

    /// Whether the whole of `s` matches.
    pub fn is_full_match(&self, s: &str) -> bool {
        self.re.is_match(s)
    }
}

/// Characters that Java's `\w`, `\d` and `\s` stand for (ASCII), and the line terminators
/// that `.` does not match without `s`.
const WORD: &str = "0-9A-Za-z_";
const DIGIT: &str = "0-9";
const SPACE: &str = "\\t\\n\\x0B\\x0C\\r ";
const LINE_TERMINATORS: &str = "\\n\\r\\x{85}\\x{2028}\\x{2029}";

/// Writes `node` in the `regex` crate's syntax.
fn emit(node: &Node, out: &mut String) {
    use std::fmt::Write;
    match node {
        Node::Empty => out.push_str("(?:)"),
        Node::Class(c) => {
            out.push_str(if c.ignore_case { "(?i:[" } else { "[" });
            if c.negated {
                out.push('^');
            }
            for item in &c.items {
                let (set, neg) = match *item {
                    ClassItem::Range(a, b) => {
                        let _ = write!(out, "\\x{{{:X}}}-\\x{{{:X}}}", a as u32, b as u32);
                        continue;
                    }
                    ClassItem::Digit(neg) => (DIGIT, neg),
                    ClassItem::Word(neg) => (WORD, neg),
                    ClassItem::Space(neg) => (SPACE, neg),
                };
                if neg {
                    let _ = write!(out, "[^{set}]");
                } else {
                    out.push_str(set);
                }
            }
            out.push_str(if c.ignore_case { "])" } else { "]" });
        }
        Node::Any(true) => out.push_str("(?s:.)"),
        Node::Any(false) => {
            let _ = write!(out, "[^{LINE_TERMINATORS}]");
        }
        Node::Assert(a) => out.push_str(match a {
            Assertion::InputStart | Assertion::LineStart { multiline: false } => "\\A",
            Assertion::LineStart { multiline: true } => "(?m:^)",
            Assertion::InputEnd | Assertion::InputEndOrNewline | Assertion::LineEnd { multiline: false } => "\\z",
            Assertion::LineEnd { multiline: true } => "(?mR:$)",
            Assertion::WordBoundary => "(?-u:\\b)",
            Assertion::NotWordBoundary => "(?-u:\\B)",
        }),
        Node::Concat(items) => {
            for n in items {
                emit(n, out);
            }
        }
        Node::Alt(alts) => {
            out.push_str("(?:");
            for (i, n) in alts.iter().enumerate() {
                if i > 0 {
                    out.push('|');
                }
                emit(n, out);
            }
            out.push(')');
        }
        Node::Repeat { node, min, max } => {
            out.push_str("(?:");
            emit(node, out);
            let _ = match max {
                Some(m) => write!(out, "){{{min},{m}}}"),
                None => write!(out, "){{{min},}}"),
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Regex;

    fn m(re: &str, s: &str) -> bool {
        Regex::new(re).unwrap_or_else(|e| panic!("{re}: {e}")).is_full_match(s)
    }

    #[test]
    fn whole_string_matches() {
        assert!(m("abc", "abc"));
        assert!(!m("abc", "abcd"));
        assert!(!m("b", "abc"));
        assert!(m(".*b.*", "abc"));
        assert!(m("", ""));
        assert!(!m("", "a"));
        assert!(m("a|ab|abc", "abc"));
        assert!(m("(a|b)*c", "ababbc"));
        assert!(m("a+b?c*", "aaac"));
        assert!(!m("a+", ""));
        assert!(m("a{2,3}", "aaa"));
        assert!(!m("a{2,3}", "aaaa"));
        assert!(m("a{2}", "aa"));
        assert!(m("a{2,}", "aaaaa"));
        assert!(m("a{,2}", "a{,2}"), "not a quantifier: literal braces");
        assert!(m("(?:ab)+", "ababab"));
        assert!(m("(?<x>ab)+?", "abab"));
        assert!(m("(a*)*b", "aaab"));
        assert!(m("(a|)+", "aa"));
    }

    #[test]
    fn classes_and_escapes() {
        assert!(m("[a-c]+", "abcab"));
        assert!(!m("[a-c]+", "abd"));
        assert!(m("[^a-c]+", "xyz"));
        assert!(m("[-a]+", "-a-"));
        assert!(m("[a-]+", "-a-"));
        assert!(m("[]a]+", "]a"));
        assert!(m("\\d{3}-\\d{4}", "555-1234"));
        assert!(m("\\w+@\\w+\\.com", "ann_1@acme.com"));
        assert!(!m("\\w+", "a b"));
        assert!(m("\\s*\\S+\\s*", "  x  "));
        assert!(m("[\\d.]+", "3.14"));
        assert!(m("a\\.b", "a.b"));
        assert!(!m("a\\.b", "axb"));
        assert!(m("\\Q.*\\E", ".*"));
        assert!(!m("\\Q.*\\E", "ab"));
        assert!(m("\\x41\\u0042\\t", "AB\t"));
        assert!(m("[\\D]", "x"));
        assert!(!m(".", "\n"));
        assert!(m("(?s).", "\n"));
    }

    #[test]
    fn flags_and_anchors() {
        assert!(m("(?i)ann.*", "ANNA"));
        assert!(m("(?i)[a-c]+", "ABC"));
        assert!(!m("ann.*", "ANNA"));
        assert!(m("a(?i:b)c", "aBc"));
        assert!(!m("a(?i:b)c", "aBC"));
        assert!(m("(?i)a(?-i)b", "Ab"));
        assert!(!m("(?i)a(?-i)b", "AB"));
        assert!(m("^abc$", "abc"));
        assert!(m("\\Aab\\z", "ab"));
        assert!(m("a\\bb|a b", "a b"));
        assert!(m("\\bab\\b", "ab"));
        assert!(m("(?m)a$\\n^b", "a\nb"));
        assert!(!m("a$\\n^b", "a\nb"));
        // Without `m`, `$` matches only at the very end (Java also allows a final line
        // break after it, which the `regex` crate cannot look ahead for).
        assert!(!m("ab$\\n", "ab\n"));
        assert!(!m("ab$", "ab\n"));
        // Java's line terminators, and ASCII `\d \w \s \b`.
        assert!(!m("a.b", "a\u{2028}b") && m("(?s)a.b", "a\u{2028}b"));
        assert!(!m("\\d", "\u{663}") && !m("\\w", "é") && !m("\\s", "\u{a0}"));
        assert!(m("\\D\\W\\S", "\u{663}é\u{a0}"));
        assert!(!m("é\\b", "é") && m("a\\bé", "aé"));
        assert!(m("[^\\d]x", "ax") && !m("[^\\d]x", "1x") && m("[\\D1]", "1"));
    }

    #[test]
    fn rejects_what_it_cannot_do() {
        for re in ["(", ")", "[a", "a**", "*a", "(?=a)", "(?!a)", "(?<=a)", "(a)\\1", "a++", "[a&&b]", "a{5,2}", "\\", "\\y", "a{100000}"] {
            assert!(Regex::new(re).is_err(), "{re}");
        }
    }

    #[test]
    fn linear_time_on_pathological_patterns() {
        let s = "a".repeat(5000);
        assert!(!m("(a*)*b", &s));
        assert!(m("(a|aa)*", &s));
    }
}

//! Recursive-descent parser producing the [`crate::ast`] tree.
//!
//! Operator precedence, lowest to highest:
//!
//! 1. `OR`
//! 2. `XOR`
//! 3. `AND`
//! 4. `NOT`
//! 5. comparison: `= <> < > <= >= =~`
//! 6. string, list and null predicates: `IN`, `STARTS WITH`, `ENDS WITH`, `CONTAINS`,
//!    `IS [NOT] NULL`
//! 7. `+ -`
//! 8. `* / %`
//! 9. `^`
//! 10. unary `- +`
//! 11. postfix: `.prop`, `[i]`, `[a..b]`, `:Label`
//! 12. atoms

use std::collections::HashSet;

use graphbuff_core::{Error, Result, Value};

use crate::ast::*;
use crate::lexer::{Tok, Token, tokenize};

mod clauses;
mod expressions;
mod patterns;
mod schema;
mod statements;
#[cfg(test)]
mod tests;

/// Parses a single graph query (an optional trailing `;` is allowed).
///
/// Database commands and `USE` are rejected, because they need a session that can
/// switch databases. Use [`parse_statement`] to accept them.
pub fn parse(src: &str) -> Result<Query> {
    match parse_statement(src)? {
        Statement::Query { use_db: None, query } => Ok(query),
        other => Err(other.not_a_plain_query()),
    }
}

impl Statement {
    /// The graph query this statement is, when it is one [`parse`] accepts (no `USE`);
    /// otherwise the error [`parse`] gives for it.
    pub fn plain_query(&self) -> Result<&Query> {
        match self {
            Statement::Query { use_db: None, query } => Ok(query),
            other => Err(other.not_a_plain_query()),
        }
    }

    fn not_a_plain_query(&self) -> Error {
        match self {
            Statement::Query { .. } | Statement::Use(_) => Error::Unsupported(
                "USE needs a DatabaseManager session; a single Database has no other databases".into(),
            ),
            Statement::Database(cmd) => Error::Unsupported(format!(
                "{} needs a DatabaseManager session; a single Database cannot manage databases",
                cmd.name()
            )),
            Statement::User(cmd) => Error::Unsupported(format!(
                "{} needs graphbuff-server with user accounts",
                cmd.name()
            )),
            Statement::Transaction(cmd) => Error::Unsupported(format!("{} needs graphbuff-server", cmd.name())),
            Statement::Settings(_) => Error::Unsupported("SHOW SETTINGS needs graphbuff-server".into()),
            Statement::Connection(cmd) => Error::Unsupported(format!("{} needs graphbuff-server", cmd.name())),
            Statement::Locks(_) => Error::Unsupported("SHOW LOCKS needs graphbuff-server".into()),
        }
    }
}

/// Parses one statement: a graph query (optionally prefixed with `USE db`), `USE db`
/// on its own, or a database command such as `CREATE OR REPLACE DATABASE`.
pub fn parse_statement(src: &str) -> Result<Statement> {
    Parser::new(src)?.parse_statement()
}

/// Parses a standalone expression. Mostly useful for tests and tooling.
pub fn parse_expression(src: &str) -> Result<Expr> {
    let mut p = Parser::new(src)?;
    let e = p.parse_expr()?;
    if *p.peek() != Tok::Eof {
        return p.err(format!("unexpected {}", p.describe()));
    }
    Ok(e)
}

/// The words [`Parser::parse_ident_atom`] treats specially, lower-case; matched in any case.
const KEYWORDS: &[&str] = &[
    "true", "false", "null", "case", "count", "all", "any", "none", "single", "reduce", "exists",
    "collect",
];

/// The Unicode normal form keyword `word` (`NFC`, `NFD`, `NFKC`, `NFKD`, any case), upper-cased.
fn normal_form(word: &str) -> Option<&'static str> {
    ["NFC", "NFD", "NFKC", "NFKD"]
        .into_iter()
        .find(|f| f.eq_ignore_ascii_case(word))
}

struct Parser<'a> {
    src: &'a str,
    toks: Vec<Token>,
    pos: usize,
    /// In the `WHERE` of a list or pattern comprehension, where `|` starts the mapping
    /// expression: `x:A|B` there stops before the `|` (parenthesize to use it).
    pipe_ends_where: bool,
    /// Attempts given up, with the token they started at and `pipe_ends_where` there: they
    /// would fail again. Attempts nest (a pattern's properties hold expressions), and a
    /// failed one's tokens are parsed again as something else, so repeating the attempts
    /// inside it would take time exponential in the nesting depth.
    given_up: HashSet<(Attempt, usize, bool)>,
    /// How deep the parse is in [`Parser::nested`] calls: atoms, `NOT`, signs, label
    /// expressions and clauses, which are where the parser recurses.
    depth: usize,
    /// The depth of the tree of what was parsed last: an atom, a chain of operators, or
    /// anything else that went through [`Parser::nested`] or [`Parser::deeper`].
    tree_depth: usize,
    /// The deepest tree finished inside the innermost [`Parser::nested`] call so far.
    deepest: usize,
}

/// How deep [`Parser::nested`] calls may go. Each level of an expression is a dozen or so
/// stack frames here (about 5 KiB in a release build, 25 KiB in a debug one), and
/// planning and running the query walk it recursively again, so without a limit a deep
/// enough query (`[[[[…`) overflows the stack.
const MAX_DEPTH: usize = 128;

/// How deep the tree of an expression may be. A chain of operators (`1 + 1 + …`,
/// `a AND b AND …`, `m.a.b…`) is parsed in a loop, but makes a tree one level deeper per
/// operator, which planning, running and even dropping the query then walk recursively:
/// about 1 KiB of stack per level in a release build. Brackets add to it too, so chains
/// inside brackets inside chains count in full.
const MAX_TREE_DEPTH: usize = 1000;

/// What [`Parser`] parses tentatively, going back to its start if it is something else.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Attempt {
    /// `(`: a pattern predicate, or else a parenthesized expression.
    PatternPredicate,
    /// `[`: a pattern comprehension, or else a list.
    PatternComprehension,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Result<Self> {
        Ok(Parser {
            src,
            toks: tokenize(src)?,
            pos: 0,
            pipe_ends_where: false,
            given_up: HashSet::new(),
            depth: 0,
            tree_depth: 0,
            deepest: 0,
        })
    }

    /// Runs `f` one nesting level deeper, failing if that is deeper than [`MAX_DEPTH`].
    fn nested<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if self.depth >= MAX_DEPTH {
            return self.err(format!("the query nests more than {MAX_DEPTH} levels deep"));
        }
        self.depth += 1;
        let outer = std::mem::replace(&mut self.deepest, 0);
        let r = f(self);
        self.depth -= 1;
        let tree = self.deepest + 1;
        self.deepest = outer.max(tree);
        self.tree_depth = tree;
        if tree > MAX_TREE_DEPTH {
            return self.too_deep();
        }
        r
    }

    /// The depth of a tree that joins trees `left` and `right` deep. Called by each step
    /// of a chain of operators, with `right` 0 for a step that has no right-hand side
    /// (`IS NULL`, `.prop`). The chain checks it against [`MAX_TREE_DEPTH`] before its
    /// next step, and [`Parser::nested`] at the end of the enclosing atom: one check per
    /// loop keeps the parser's stack frames small, which is what bounds its own nesting.
    fn grow(&mut self, left: usize, right: usize) -> usize {
        let tree = left.max(right) + 1;
        self.tree_depth = tree;
        self.deepest = self.deepest.max(tree);
        tree
    }

    fn too_deep<T>(&self) -> Result<T> {
        self.err(format!("the expression is more than {MAX_TREE_DEPTH} levels deep"))
    }

    // ---- token helpers ----------------------------------------------------------------

    fn peek(&self) -> &Tok {
        &self.toks[self.pos].tok
    }

    fn peek_at(&self, n: usize) -> &Tok {
        &self.toks[(self.pos + n).min(self.toks.len() - 1)].tok
    }

    fn offset(&self) -> usize {
        self.toks[self.pos].start
    }

    fn advance(&mut self) -> &Token {
        let i = self.pos;
        if self.pos < self.toks.len() - 1 {
            self.pos += 1;
        }
        &self.toks[i]
    }

    fn prev_end(&self) -> usize {
        if self.pos == 0 {
            0
        } else {
            self.toks[self.pos - 1].end
        }
    }

    fn describe(&self) -> String {
        let t = &self.toks[self.pos];
        if t.tok == Tok::Eof {
            "end of input".to_string()
        } else {
            format!("'{}'", &self.src[t.start..t.end])
        }
    }

    fn err<T>(&self, msg: impl Into<String>) -> Result<T> {
        Err(Error::syntax(msg, self.offset()))
    }

    fn kw_at(&self, n: usize, kw: &str) -> bool {
        matches!(self.peek_at(n), Tok::Ident(s) if s.eq_ignore_ascii_case(kw))
    }

    fn is_kw(&self, kw: &str) -> bool {
        self.kw_at(0, kw)
    }

    fn eat_kw(&mut self, kw: &str) -> bool {
        if self.is_kw(kw) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect_kw(&mut self, kw: &str) -> Result<()> {
        if self.eat_kw(kw) {
            Ok(())
        } else {
            self.err(format!("expected {kw}, found {}", self.describe()))
        }
    }

    fn eat(&mut self, t: &Tok) -> bool {
        if self.peek() == t {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, t: Tok, what: &str) -> Result<()> {
        if self.eat(&t) {
            Ok(())
        } else {
            self.err(format!("expected {what}, found {}", self.describe()))
        }
    }

    fn at_ident(&self) -> bool {
        matches!(self.peek(), Tok::Ident(_) | Tok::QuotedIdent(_))
    }

    fn ident(&mut self) -> Result<String> {
        match self.peek().clone() {
            Tok::Ident(s) | Tok::QuotedIdent(s) => {
                self.advance();
                Ok(s)
            }
            _ => self.err(format!("expected a name, found {}", self.describe())),
        }
    }
}

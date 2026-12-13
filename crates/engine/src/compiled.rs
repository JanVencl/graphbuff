//! Expressions resolved against one row layout, for operators that evaluate the same
//! expression on every row.
//!
//! * A variable becomes its slot in the row, and `var.key` reads the slot without
//!   cloning it.
//! * Literals, parameters, unary and binary operators and `IS NULL` are evaluated here
//!   with the same functions as [`Executor::eval`].
//! * Anything else is left to [`Executor::eval`], in an [`Env`] made only when needed.

use graphbuff_core::{Error, Result, Value};
use graphbuff_cypher::ast::{BinaryOp, Expr, UnaryOp};

use crate::context::{Env, Executor, Scope};
use crate::eval::{eval_unary, to_tri};

/// Where a row's values are, by name.
#[derive(Clone, Copy)]
pub(crate) enum Layout<'s> {
    /// One value per name of the scope.
    Plain(&'s Scope),
    /// A projected row: the values of `scope` (which shadow) and then a row of `src`.
    Projected { scope: &'s Scope, src: &'s Scope },
}

impl<'s> Layout<'s> {
    /// The layout of an operator's input: `hidden` is the source scope behind a
    /// projection, if there is one.
    pub fn of(scope: &'s Scope, hidden: Option<&'s Scope>) -> Layout<'s> {
        match hidden {
            Some(src) => Layout::Projected { scope, src },
            None => Layout::Plain(scope),
        }
    }

    /// The slot of `name`, as [`Env::lookup`] finds it in [`Layout::env`].
    fn slot(&self, name: &str) -> Option<usize> {
        match self {
            Layout::Plain(scope) => scope.get(name),
            Layout::Projected { scope, src } => scope.get(name).or_else(|| src.get(name).map(|i| scope.len() + i)),
        }
    }

    /// The environment [`Executor::eval`] would evaluate in, over `row`.
    pub fn env<'r>(&self, row: &'r [Value]) -> Env<'r>
    where
        's: 'r,
    {
        match *self {
            Layout::Plain(scope) => Env::new(scope, row),
            Layout::Projected { scope, src } => Env::projected(scope, src, row),
        }
    }
}

pub(crate) enum Compiled<'e> {
    /// A variable in a slot.
    Slot(usize),
    /// `var.key` with `var` in a slot.
    Property(usize, &'e str),
    Literal(&'e Value),
    Param(&'e str),
    Unary(UnaryOp, Box<Compiled<'e>>),
    Binary(BinaryOp, Box<Compiled<'e>>, Box<Compiled<'e>>),
    IsNull(Box<Compiled<'e>>, bool),
    /// Evaluated by [`Executor::eval`].
    General(&'e Expr),
}

impl<'e> Compiled<'e> {
    pub fn new(e: &'e Expr, layout: Layout<'_>) -> Compiled<'e> {
        match e {
            Expr::Var(name) => match layout.slot(name) {
                Some(i) => Compiled::Slot(i),
                None => Compiled::General(e),
            },
            Expr::Property(target, key) => match &**target {
                Expr::Var(name) => match layout.slot(name) {
                    Some(i) => Compiled::Property(i, key),
                    None => Compiled::General(e),
                },
                _ => Compiled::General(e),
            },
            Expr::Literal(v) => Compiled::Literal(v),
            Expr::Param(p) => Compiled::Param(p),
            Expr::Unary(op, inner) => Compiled::Unary(*op, Box::new(Compiled::new(inner, layout))),
            Expr::Binary(op, l, r) => {
                Compiled::Binary(*op, Box::new(Compiled::new(l, layout)), Box::new(Compiled::new(r, layout)))
            }
            Expr::IsNull { expr, negated } => Compiled::IsNull(Box::new(Compiled::new(expr, layout)), *negated),
            _ => Compiled::General(e),
        }
    }
}

impl Executor<'_> {
    /// The value of `c` on `row`, which has the layout `c` was compiled for.
    pub(crate) fn eval_compiled(&self, c: &Compiled<'_>, layout: Layout<'_>, row: &[Value]) -> Result<Value> {
        match c {
            Compiled::Slot(i) => slot(row, *i).cloned(),
            Compiled::Property(i, key) => self.property_of(slot(row, *i)?, key),
            Compiled::Literal(v) => Ok((*v).clone()),
            Compiled::Param(p) => {
                self.params.get(*p).cloned().ok_or_else(|| Error::Semantic(format!("expected parameter ${p} to be provided")))
            }
            Compiled::Unary(op, inner) => eval_unary(*op, self.eval_compiled(inner, layout, row)?),
            Compiled::Binary(op, l, r) => self.binary(
                *op,
                || self.eval_compiled(l, layout, row),
                || self.eval_compiled(r, layout, row),
            ),
            Compiled::IsNull(inner, negated) => Ok(Value::Bool(self.eval_compiled(inner, layout, row)?.is_null() != *negated)),
            Compiled::General(e) => self.eval(e, &layout.env(row)),
        }
    }

    /// Whether `c` is true on `row` (`WHERE` semantics: null is not true).
    pub(crate) fn compiled_predicate(&self, c: &Compiled<'_>, layout: Layout<'_>, row: &[Value]) -> Result<bool> {
        Ok(to_tri(self.eval_compiled(c, layout, row)?, "WHERE")? == Some(true))
    }
}

fn slot(row: &[Value], i: usize) -> Result<&Value> {
    row.get(i).ok_or_else(|| Error::Runtime("a row is shorter than its scope".into()))
}

//! Seek hints: property constraints from a pattern's inline maps and from `WHERE` that
//! the planner can turn into index seeks, and the checks on them.

use std::sync::Arc;
use std::collections::{BTreeMap, HashSet};

use graphbuff_core::{Error, Result, Value};
use graphbuff_cypher::ast::{BinaryOp, Expr, NodePattern};

use crate::context::{Env, Executor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SeekKind {
    /// `n.key = expr`
    Eq,
    /// `n.key IN expr`
    In,
    /// `n.key < expr` (and `expr > n.key`)
    Lt,
    /// `n.key <= expr`
    Le,
    /// `n.key > expr`
    Gt,
    /// `n.key >= expr`
    Ge,
    /// `n.key STARTS WITH expr` (a range or a text index)
    StartsWith,
    /// `n.key ENDS WITH expr`. Text indexes only.
    EndsWith,
    /// `n.key CONTAINS expr`. Text indexes only.
    Contains,
    /// `point.distance(n.key, center) < radius` (or `<=`, either way round): `expr` is
    /// `[center, radius]`. Point indexes only.
    Near,
    /// `point.withinBBox(n.key, lowerLeft, upperRight)`: `expr` is `[lowerLeft,
    /// upperRight]`. Point indexes only.
    WithinBBox,
}

impl SeekKind {
    pub(crate) fn text(self) -> &'static str {
        match self {
            SeekKind::Eq => "=",
            SeekKind::In => "IN",
            SeekKind::Lt => "<",
            SeekKind::Le => "<=",
            SeekKind::Gt => ">",
            SeekKind::Ge => ">=",
            SeekKind::StartsWith => "STARTS WITH",
            SeekKind::EndsWith => "ENDS WITH",
            SeekKind::Contains => "CONTAINS",
            SeekKind::Near => "point.distance <",
            SeekKind::WithinBBox => "point.withinBBox",
        }
    }

    /// Seeks only a point index answers.
    pub(crate) fn is_spatial(self) -> bool {
        matches!(self, SeekKind::Near | SeekKind::WithinBBox)
    }

    /// String seeks a text index answers (`STARTS WITH` also a range index).
    pub(crate) fn is_textual(self) -> bool {
        matches!(self, SeekKind::StartsWith | SeekKind::EndsWith | SeekKind::Contains)
    }
}

/// A `WHERE` conjunct that constrains a node or relationship property: `var.key = expr`, `var.key IN
/// expr`, a comparison (`var.key < expr`, either way round), `var.key STARTS WITH | ENDS
/// WITH | CONTAINS expr`, or
/// a spatial one ([`SeekKind::Near`], [`SeekKind::WithinBBox`]).
#[derive(Debug, Clone)]
pub(crate) struct SeekHint {
    pub var: String,
    pub key: String,
    pub kind: SeekKind,
    pub expr: Expr,
}

/// Extracts index-usable conjuncts from a `WHERE` clause. The `WHERE` is still evaluated
/// in full afterwards, so hints only narrow the candidates and never change results.
pub(crate) fn extract_hints(where_: Option<&Expr>, node_vars: &HashSet<&str>) -> Vec<SeekHint> {
    fn conjuncts<'e>(e: &'e Expr, out: &mut Vec<&'e Expr>) {
        match e {
            Expr::Binary(BinaryOp::And, a, b) => {
                conjuncts(a, out);
                conjuncts(b, out);
            }
            other => out.push(other),
        }
    }
    fn refs_var(e: &Expr, var: &str) -> bool {
        let mut found = false;
        e.walk(&mut |x| found |= matches!(x, Expr::Var(v) if v == var));
        found
    }
    let as_prop = |e: &Expr| -> Option<(String, String)> {
        match e {
            Expr::Property(t, key) => match t.as_ref() {
                Expr::Var(v) if node_vars.contains(v.as_str()) => Some((v.clone(), key.clone())),
                _ => None,
            },
            _ => None,
        }
    };
    let mut parts = Vec::new();
    if let Some(w) = where_ {
        conjuncts(w, &mut parts);
    }
    let mut hints = Vec::new();
    for c in parts {
        if let Some(h) = spatial_hint(c, &as_prop, &refs_var) {
            hints.push(h);
        }
        let Expr::Binary(op, a, b) = c else { continue };
        use SeekKind as K;
        let candidates: Vec<(&Expr, &Expr, SeekKind)> = match op {
            BinaryOp::Eq => vec![(a, b, K::Eq), (b, a, K::Eq)],
            BinaryOp::In => vec![(a, b, K::In)],
            BinaryOp::Lt => vec![(a, b, K::Lt), (b, a, K::Gt)],
            BinaryOp::Le => vec![(a, b, K::Le), (b, a, K::Ge)],
            BinaryOp::Gt => vec![(a, b, K::Gt), (b, a, K::Lt)],
            BinaryOp::Ge => vec![(a, b, K::Ge), (b, a, K::Le)],
            BinaryOp::StartsWith => vec![(a, b, K::StartsWith)],
            BinaryOp::EndsWith => vec![(a, b, K::EndsWith)],
            BinaryOp::Contains => vec![(a, b, K::Contains)],
            _ => Vec::new(),
        };
        for (prop, other, kind) in candidates {
            if let Some((var, key)) = as_prop(prop)
                && !refs_var(other, &var)
            {
                hints.push(SeekHint {
                    var,
                    key,
                    kind,
                    expr: other.clone(),
                });
            }
        }
    }
    hints
}

/// A spatial seek hint from conjunct `c`: `point.distance(var.key, center) < radius` (or
/// `<=`, or `radius > …`, `>=`; the point arguments either way round) or
/// `point.withinBBox(var.key, lowerLeft, upperRight)`, where the other arguments do not
/// use `var`.
fn spatial_hint(
    c: &Expr,
    as_prop: &dyn Fn(&Expr) -> Option<(String, String)>,
    refs_var: &dyn Fn(&Expr, &str) -> bool,
) -> Option<SeekHint> {
    let call = |e: &Expr, want: &str, n: usize| -> Option<Vec<Expr>> {
        match e {
            Expr::Function { name, distinct: false, args } if name == want && args.len() == n => Some(args.clone()),
            _ => None,
        }
    };
    if let Some(args) = call(c, "point.withinbbox", 3) {
        let (var, key) = as_prop(&args[0])?;
        if refs_var(&args[1], &var) || refs_var(&args[2], &var) {
            return None;
        }
        return Some(SeekHint {
            var,
            key,
            kind: SeekKind::WithinBBox,
            expr: Expr::List(vec![args[1].clone(), args[2].clone()]),
        });
    }
    let Expr::Binary(op, a, b) = c else { return None };
    let (distance, radius) = match op {
        BinaryOp::Lt | BinaryOp::Le => (a, b),
        BinaryOp::Gt | BinaryOp::Ge => (b, a),
        _ => return None,
    };
    let args = call(distance, "point.distance", 2)?;
    let ((var, key), center) = match (as_prop(&args[0]), as_prop(&args[1])) {
        (Some(p), _) if !refs_var(&args[1], &p.0) => (p, &args[1]),
        (_, Some(p)) if !refs_var(&args[0], &p.0) => (p, &args[0]),
        _ => return None,
    };
    if refs_var(radius, &var) {
        return None;
    }
    Some(SeekHint {
        var,
        key,
        kind: SeekKind::Near,
        expr: Expr::List(vec![center.clone(), (**radius).clone()]),
    })
}

impl Executor<'_> {
    /// Equality-style constraints on `np`'s properties: inline map entries and `WHERE` hints.
    pub(crate) fn seek_sources(&self, np: &NodePattern, hints: &[SeekHint]) -> Vec<(String, SeekKind, Expr)> {
        self.seek_sources_of(&np.props, &np.var, hints)
    }

    /// Index-usable constraints on the properties of a node or relationship pattern with
    /// property map `props` and variable `var`.
    pub(crate) fn seek_sources_of(
        &self,
        props: &Option<Expr>,
        var: &Option<String>,
        hints: &[SeekHint],
    ) -> Vec<(String, SeekKind, Expr)> {
        let mut out = Vec::new();
        match props {
            Some(Expr::Map(items)) => {
                for (k, e) in items {
                    out.push((k.clone(), SeekKind::Eq, e.clone()));
                }
            }
            Some(Expr::Param(p)) => {
                // The plan holds the parameter's values.
                self.plan_not_reusable();
                if let Some(Value::Map(m)) = self.params.get(p) {
                    for (k, v) in m.iter() {
                        out.push((k.clone(), SeekKind::Eq, Expr::Literal(v.clone())));
                    }
                }
            }
            _ => {}
        }
        if let Some(var) = var {
            for h in hints.iter().filter(|h| h.var == *var) {
                out.push((h.key.clone(), h.kind, h.expr.clone()));
            }
        }
        out
    }

    /// Whether every variable `e` uses is bound (so it can be evaluated before the scan).
    pub(crate) fn deps_bound(e: &Expr, is_bound: &dyn Fn(&str) -> bool) -> bool {
        let mut ok = true;
        e.walk(&mut |x| match x {
            Expr::Var(v) => ok &= is_bound(v),
            Expr::PatternPredicate(_) | Expr::Subquery { .. } | Expr::AggregateRef(_) => ok = false,
            _ => {}
        });
        ok
    }

    /// Evaluates a property map expression (map literal or parameter).
    pub(crate) fn eval_map(
        &self,
        expr: &graphbuff_cypher::ast::Expr,
        env: &Env,
    ) -> Result<BTreeMap<String, Value>> {
        match self.eval(expr, env)? {
            Value::Map(m) => Ok(Arc::unwrap_or_clone(m)),
            Value::Null => Ok(BTreeMap::new()),
            other => Err(Error::Type(format!(
                "expected a map of properties, got {}",
                other.type_name()
            ))),
        }
    }
}

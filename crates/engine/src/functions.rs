//! Built-in scalar functions: [`Executor::call_function`] hands a call to the module of
//! its kind, and each of those answers `None` for a name that is not its own.

use graphbuff_core::interrupt::{CHECK_EVERY, discard, release};
use graphbuff_core::{Error, Result, Value};
use graphbuff_cypher::ast::IS_NORMALIZED;

use crate::context::Executor;

mod apoc;
mod graph;
mod list;
mod math;
mod options;
mod scalar;
mod series;
mod spatial;
mod string;
mod temporal;

pub(crate) use series::{
    Collector, GatherKind, Gatherer, Rollups, append, arithmetic, create_rollup, delete_range,
    drop_rollup, list_rollups, negated,
};
use temporal::temporal_kind;

#[cfg(feature = "fuzzing")]
pub(crate) use series::fuzz_json;

fn arity(name: &str, args: &[Value], min: usize, max: usize) -> Result<()> {
    if args.len() < min || args.len() > max {
        let expected = if min == max {
            format!("{min}")
        } else {
            format!("{min} to {max}")
        };
        return Err(Error::Semantic(format!(
            "{name}() expects {expected} argument(s), got {}",
            args.len()
        )));
    }
    Ok(())
}

fn wrong_type(name: &str, v: &Value) -> Error {
    Error::Type(format!("{name}() does not accept {}", v.type_name()))
}

fn int_arg(name: &str, v: &Value) -> Result<i64> {
    match v {
        Value::Int(i) => Ok(*i),
        Value::Float(f) if f.fract() == 0.0 => Ok(*f as i64),
        o => Err(wrong_type(name, o)),
    }
}

fn num_fn(name: &str, v: &Value, f: impl Fn(f64) -> f64) -> Result<Value> {
    match v {
        Value::Null => Ok(Value::Null),
        Value::Int(_) | Value::Float(_) => Ok(Value::Float(f(v.as_float().unwrap()))),
        o => Err(wrong_type(name, o)),
    }
}

fn str_fn(name: &str, v: &Value, f: impl Fn(&str) -> String) -> Result<Value> {
    match v {
        Value::Null => Ok(Value::Null),
        Value::String(s) => Ok(Value::string(f(s))),
        o => Err(wrong_type(name, o)),
    }
}

/// A list argument; `None` for null.
fn list_arg<'v>(name: &str, v: &'v Value) -> Result<Option<&'v [Value]>> {
    match v {
        Value::Null => Ok(None),
        Value::List(l) => Ok(Some(l)),
        o => Err(wrong_type(name, o)),
    }
}

/// Namespaces whose unknown members still pass the planner's check, so that calling one
/// fails with "function `…` is not supported" rather than "unknown function". The names in
/// them are Neo4j's. In `ts.` (time series), which is graphbuff's own, an unknown member is
/// unknown, so a query with one fails before it runs.
const RESERVED_NAMESPACES: &[&str] = &["apoc.", "point.", "vector."];

/// Functions the parser makes for syntax rather than for users to call (`x IS NORMALIZED`
/// becomes `is normalized`). [`crate::catalog::FUNCTIONS`] lists only what users can call,
/// so these are kept out of it and `SHOW FUNCTIONS`.
const INTERNAL_FUNCTIONS: &[&str] = &[IS_NORMALIZED, GET_DEGREE, NODE_COUNT, RELATIONSHIP_COUNT];

/// Internal: `get degree(node, direction, types)`, the planner's rewrite of a pattern that
/// only counts or tests a node's relationships (`'OUTGOING'`, `'INCOMING'` or `'BOTH'`;
/// no types for any type). `0` for `null`.
pub(crate) const GET_DEGREE: &str = "get degree";
/// Internal: `node count([label])`, the store's count of nodes (with the label).
pub(crate) const NODE_COUNT: &str = "node count";
/// Internal: `relationship count([types])`, the store's count of relationships (of the
/// types).
pub(crate) const RELATIONSHIP_COUNT: &str = "relationship count";

/// Whether `name` (lower-cased, as the parser gives it) is a scalar function that
/// [`Executor::call_function`] takes: a user-callable built-in in
/// [`crate::catalog::FUNCTIONS`] (so a new one must be listed there), an internal function
/// in [`INTERNAL_FUNCTIONS`], or a member of a reserved or temporal namespace. Aggregates
/// and `exists` are not, as `call_function` does not evaluate them.
pub(crate) fn is_function(name: &str) -> bool {
    if name == "exists" || graphbuff_cypher::ast::AGGREGATE_FUNCTIONS.contains(&name) {
        return false;
    }
    INTERNAL_FUNCTIONS.contains(&name)
        || crate::catalog::FUNCTIONS.iter().any(|(n, ..)| n.eq_ignore_ascii_case(name))
        || RESERVED_NAMESPACES.iter().any(|ns| name.starts_with(ns))
        || name.split_once('.').is_some_and(|(base, _)| temporal_kind(base).is_some())
}

impl Executor<'_> {
    pub fn call_function(&self, name: &str, args: Vec<Value>) -> Result<Value> {
        let result = self.answer(name, &args);
        // Freeing a long list, such as all points of a series as maps, takes long too.
        for arg in args {
            if let Value::List(items) = arg
                && items.len() > CHECK_EVERY
            {
                match &result {
                    Ok(_) => release(items, &|| self.check_now())?,
                    Err(e) => discard(items, e),
                }
            }
        }
        result
    }

    fn check_now(&self) -> Result<()> {
        self.interrupt.as_ref().map_or(Ok(()), |i| i.check_now())
    }

    fn answer(&self, name: &str, args: &[Value]) -> Result<Value> {
        if let Some(v) = self.temporal_function(name, args)? {
            return Ok(v);
        }
        if let Some(v) = spatial::spatial_function(name, args)? {
            return Ok(v);
        }
        let output = match name {
            "vector.embed" => Some(crate::embed::Output::Dense),
            "vector.embedsparse" => Some(crate::embed::Output::Sparse),
            "vector.embedmulti" => Some(crate::embed::Output::Multi),
            _ => None,
        };
        let interrupt = || self.check_now();
        if let Some(output) = output {
            return crate::embed::embed_function(self.embedder.as_ref(), output, args, &interrupt);
        }
        if let Some(v) = crate::vector::vector_function(name, args)? {
            return Ok(v);
        }
        if let Some(v) = series::series_function(name, args, &interrupt)? {
            return Ok(v);
        }
        if name == "ts.range" {
            return self.series_range(args);
        }
        if let Some(v) = self.graph_function(name, args)? {
            return Ok(v);
        }
        let groups = [
            list::list_function,
            string::string_function,
            scalar::scalar_function,
            math::math_function,
            apoc::apoc_function,
        ];
        for group in groups {
            if let Some(v) = group(name, args)? {
                return Ok(v);
            }
        }
        Err(Error::Semantic(format!("unknown function '{name}'")))
    }
}

#[cfg(test)]
mod tests {
    use super::is_function;
    use graphbuff_cypher::ast::AGGREGATE_FUNCTIONS;

    #[test]
    fn is_function_matches_the_catalogue() {
        for (name, ..) in crate::catalog::FUNCTIONS {
            let lower = name.to_ascii_lowercase();
            let scalar = lower != "exists" && !AGGREGATE_FUNCTIONS.contains(&lower.as_str());
            assert_eq!(is_function(&lower), scalar, "{name}");
        }
        // Internal functions are callable but not listed for users.
        for name in super::INTERNAL_FUNCTIONS {
            assert!(is_function(name), "{name}");
            assert!(
                !crate::catalog::FUNCTIONS.iter().any(|(n, ..)| n.eq_ignore_ascii_case(name)),
                "{name} is internal and must not be in SHOW FUNCTIONS"
            );
        }
        // Reserved and temporal namespaces pass, to fail as unsupported when called.
        for name in ["apoc.nope", "point.nope", "vector.nope", "date.nope", "duration.nope"] {
            assert!(is_function(name), "{name}");
        }
        for name in [
            "nope",
            "nope.date",
            "ts.nope",
            "count",
            "exists",
            "",
        ] {
            assert!(!is_function(name), "{name}");
        }
    }

    /// Every function that passes the planner's check reaches the module that answers it:
    /// called with no arguments, it may fail on its arguments, but is never unknown.
    #[test]
    fn every_function_is_answered() {
        let db = crate::Database::in_memory();
        let params = std::collections::BTreeMap::new();
        db.read(|s| {
            let ex = crate::context::Executor::new(crate::context::StoreRef::Read(s), &params);
            let names = crate::catalog::FUNCTIONS.iter().map(|(n, ..)| n.to_ascii_lowercase());
            for name in names.chain(super::INTERNAL_FUNCTIONS.iter().map(|n| n.to_string())) {
                if !is_function(&name) || name.starts_with("vector.embed") {
                    continue; // aggregates; the embedding functions need a model
                }
                if let Err(e) = ex.call_function(&name, Vec::new()) {
                    assert!(!e.to_string().contains("unknown function"), "{name}: {e}");
                }
            }
        });
    }
}

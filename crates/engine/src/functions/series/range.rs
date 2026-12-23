//! Reading a part of a stored series: `ts.range`, and `ts.slice` of a property.
//!
//! * Both ask the store for the points between two times ([`GraphStore::series_range`]). So
//!   persistent storage reads only the pages that have some of them.
//! * They give what [`reshape::slice`](super::reshape) gives for the whole series.
//!
//! [`GraphStore::series_range`]: graphbuff_core::GraphStore::series_range

use graphbuff_core::{Entity, Error, Result, Value};
use graphbuff_cypher::ast::Expr;

use super::super::arity;
use super::reader::{bounds, stored_zone};
use crate::context::{Env, Executor};

impl Executor<'_> {
    /// `ts.range(entity, key, from, to, options)`.
    pub(in crate::functions) fn series_range(&self, args: &[Value]) -> Result<Value> {
        const NAME: &str = "ts.range";
        arity(NAME, args, 3, 5)?;
        let wrong = |what: &str, expected: &str, got: &Value| {
            Err(Error::Type(format!(
                "{NAME}(): {what} must be {expected}, not {}",
                got.type_name()
            )))
        };
        let entity = match &args[0] {
            Value::Null => None,
            Value::Node(id) => Some(Entity::Node(*id)),
            Value::Rel(id) => Some(Entity::Relationship(*id)),
            o => return wrong("the entity", "a node or a relationship", o),
        };
        let key = match &args[1] {
            Value::Null => None,
            Value::String(key) => Some(&**key),
            o => return wrong("the property key", "a string", o),
        };
        self.check_not_deleted(&args[0])?;
        self.stored_range(NAME, entity.zip(key), &args[2..])
    }

    /// `ts.slice(entity.key, …)` with the arguments `args`, without reading the whole series.
    /// `None` if it must be evaluated as any other call: the first argument is no property of a
    /// node or relationship, or there is an error, which that then gives.
    pub(crate) fn slice_of_property(&self, args: &[Expr], env: &Env) -> Result<Option<Value>> {
        let [Expr::Property(target, key), rest @ ..] = args else {
            return Ok(None);
        };
        // It may be evaluated once more, so only what costs nothing.
        if !matches!(**target, Expr::Var(_)) || !(1..=3).contains(&rest.len()) {
            return Ok(None);
        }
        let target = self.eval(target, env)?;
        let entity = match target {
            Value::Node(id) => Entity::Node(id),
            Value::Rel(id) => Entity::Relationship(id),
            _ => return Ok(None),
        };
        self.check_not_deleted(&target)?;
        let rest = rest.iter().map(|a| self.eval(a, env));
        let rest = rest.collect::<Result<Vec<_>>>()?;
        match self.stored_range("ts.slice", Some((entity, key)), &rest) {
            Err(Error::Type(_) | Error::Runtime(_)) => Ok(None),
            part => part.map(Some),
        }
    }

    /// The points of the series in `property` between the times in `args`: from, to and options.
    /// Null if there is no such property.
    fn stored_range(
        &self,
        name: &'static str,
        property: Option<(Entity, &str)>,
        args: &[Value],
    ) -> Result<Value> {
        let arg = |i: usize| args.get(i).unwrap_or(&Value::Null);
        let (from, to) = bounds(name, [arg(0), arg(1), arg(2)], || match property {
            Some((entity, key)) => stored_zone(self.store(), entity, key),
            None => Ok(None),
        })?;
        let Some((entity, key)) = property else {
            return Ok(Value::Null);
        };
        self.check_now()?;
        let points = self.store().series_range(entity, key, from, to)?;
        Ok(points.map_or(Value::Null, Value::Series))
    }
}

//! Functions of graph entities: `id`, `labels`, `type`, `keys`, `properties`, `degree`, …

use std::collections::BTreeMap;

use graphbuff_core::{Direction, Result, Value};

use super::{arity, wrong_type};
use crate::context::Executor;

impl Executor<'_> {
    /// Graph functions; `None` if `name` is not one of them.
    pub(super) fn graph_function(&self, name: &str, args: &[Value]) -> Result<Option<Value>> {
        let a0 = args.first().unwrap_or(&Value::Null);
        let store = self.store();
        Ok(Some(match name {
            "id" => {
                arity(name, args, 1, 1)?;
                match a0 {
                    Value::Null => Value::Null,
                    Value::Node(id) => Value::Int(id.0 as i64),
                    Value::Rel(id) => Value::Int(id.0 as i64),
                    o => return Err(wrong_type(name, o)),
                }
            }
            "elementid" => {
                arity(name, args, 1, 1)?;
                match a0 {
                    Value::Null => Value::Null,
                    Value::Node(id) => Value::string(format!("n:{id}")),
                    Value::Rel(id) => Value::string(format!("r:{id}")),
                    o => return Err(wrong_type(name, o)),
                }
            }
            "labels" => {
                arity(name, args, 1, 1)?;
                match a0 {
                    Value::Null => Value::Null,
                    Value::Node(id) => {
                        self.check_not_deleted(a0)?;
                        Value::from(store.node_labels(*id)?)
                    }
                    o => return Err(wrong_type(name, o)),
                }
            }
            "type" => {
                arity(name, args, 1, 1)?;
                match a0 {
                    Value::Null => Value::Null,
                    Value::Rel(id) => match store.relationship_type(*id)? {
                        Some(t) => Value::string(t),
                        // A relationship deleted by this query keeps its type.
                        None => self.deleted_rels.get(id).cloned().map_or(Value::Null, Value::from),
                    },
                    o => return Err(wrong_type(name, o)),
                }
            }
            "keys" | "properties" => {
                arity(name, args, 1, 1)?;
                self.check_not_deleted(a0)?;
                let props: BTreeMap<String, Value> = match a0 {
                    Value::Null => return Ok(Some(Value::Null)),
                    Value::Node(id) => store.node_properties(*id)?,
                    Value::Rel(id) => store.relationship_properties(*id)?,
                    Value::Map(m) => (**m).clone(),
                    o => return Err(wrong_type(name, o)),
                };
                if name == "keys" { Value::list(props.into_keys().map(Value::from).collect()) } else { Value::map(props) }
            }
            "startnode" | "endnode" => {
                arity(name, args, 1, 1)?;
                match a0 {
                    Value::Null => Value::Null,
                    Value::Rel(id) => store
                        .relationship_endpoints(*id)?
                        .map_or(Value::Null, |(s, e)| Value::Node(if name == "startnode" { s } else { e })),
                    o => return Err(wrong_type(name, o)),
                }
            }
            "nodes" | "relationships" | "rels" => {
                arity(name, args, 1, 1)?;
                match a0 {
                    Value::Null => Value::Null,
                    Value::Path(p) if name == "nodes" => Value::list(p.nodes.iter().copied().map(Value::Node).collect()),
                    Value::Path(p) => Value::list(p.rels.iter().copied().map(Value::Rel).collect()),
                    o => return Err(wrong_type(name, o)),
                }
            }
            "degree" | "indegree" | "outdegree" => {
                arity(name, args, 1, 1)?;
                let dir = match name {
                    "indegree" => Direction::Incoming,
                    "outdegree" => Direction::Outgoing,
                    _ => Direction::Both,
                };
                match a0 {
                    Value::Null => Value::Null,
                    Value::Node(id) => Value::Int(store.degree(*id, dir, &[])? as i64),
                    o => return Err(wrong_type(name, o)),
                }
            }
            _ => return Ok(None),
        }))
    }
}

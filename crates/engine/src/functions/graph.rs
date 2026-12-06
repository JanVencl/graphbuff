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
            // Planner rewrites (see `plan::rewrite`): a node's relationships of some types
            // in one direction, for patterns that only count them; `null` has none.
            super::GET_DEGREE => {
                arity(name, args, 3, 3)?;
                let dir = match &args[1] {
                    Value::String(d) if &**d == "OUTGOING" => Direction::Outgoing,
                    Value::String(d) if &**d == "INCOMING" => Direction::Incoming,
                    _ => Direction::Both,
                };
                let types: Vec<String> = match &args[2] {
                    Value::List(l) => l.iter().filter_map(|t| t.as_str().map(str::to_string)).collect(),
                    _ => Vec::new(),
                };
                match a0 {
                    Value::Null => Value::Int(0),
                    Value::Node(id) => Value::Int(store.degree(*id, dir, &types)? as i64),
                    o => {
                        return Err(graphbuff_core::Error::Type(format!(
                            "a pattern needs a node, got a {}",
                            o.type_name()
                        )));
                    }
                }
            }
            // The store's counts: all nodes, or those with a label.
            super::NODE_COUNT => {
                arity(name, args, 0, 1)?;
                match a0 {
                    Value::String(l) => Value::Int(store.label_count(l) as i64),
                    _ => Value::Int(store.node_count() as i64),
                }
            }
            // The store's counts: all relationships, or those of some types.
            super::RELATIONSHIP_COUNT => {
                arity(name, args, 0, 1)?;
                let mut types: Vec<&str> = match a0 {
                    Value::List(l) => l.iter().filter_map(Value::as_str).collect(),
                    _ => Vec::new(),
                };
                types.sort_unstable();
                types.dedup();
                if types.is_empty() {
                    Value::Int(store.relationship_count() as i64)
                } else {
                    Value::Int(types.iter().map(|t| store.relationship_type_count(t)).sum::<usize>() as i64)
                }
            }
            _ => return Ok(None),
        }))
    }
}

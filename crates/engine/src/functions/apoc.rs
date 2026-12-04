//! `apoc`-style basics: a few of the APOC library's collection, text and map functions.

use std::sync::Arc;
use std::collections::BTreeMap;

use graphbuff_core::{Error, Result, Value};

use super::{arity, list_arg, wrong_type};
use crate::ops::{cypher_eq, order_cmp};

/// The `apoc.*` functions built in; `None` if `name` is not in the `apoc` namespace, and an
/// error for the others there.
pub(super) fn apoc_function(name: &str, args: &[Value]) -> Result<Option<Value>> {
    let a0 = args.first().unwrap_or(&Value::Null);
    Ok(Some(match name {
        "apoc.coll.sum" | "apoc.coll.avg" => {
            arity(name, args, 1, 1)?;
            let Some(l) = list_arg(name, a0)? else {
                return Ok(Some(Value::Null));
            };
            let nums: Vec<f64> = l
                .iter()
                .filter(|v| !v.is_null())
                .map(|v| v.as_float().ok_or_else(|| wrong_type(name, v)))
                .collect::<Result<_>>()?;
            if name == "apoc.coll.sum" {
                Value::Float(nums.iter().sum())
            } else if nums.is_empty() {
                Value::Null
            } else {
                Value::Float(nums.iter().sum::<f64>() / nums.len() as f64)
            }
        }
        "apoc.coll.min" | "apoc.coll.max" => {
            arity(name, args, 1, 1)?;
            let Some(l) = list_arg(name, a0)? else {
                return Ok(Some(Value::Null));
            };
            let it = l.iter().filter(|v| !v.is_null());
            let pick = if name == "apoc.coll.min" { it.min_by(|a, b| order_cmp(a, b)) } else { it.max_by(|a, b| order_cmp(a, b)) };
            pick.cloned().unwrap_or(Value::Null)
        }
        "apoc.coll.toset" => {
            arity(name, args, 1, 1)?;
            let Some(l) = list_arg(name, a0)? else {
                return Ok(Some(Value::Null));
            };
            let mut out: Vec<Value> = Vec::new();
            for v in l {
                if !out.iter().any(|o| o == v) {
                    out.push(v.clone());
                }
            }
            Value::list(out)
        }
        "apoc.coll.sort" => {
            arity(name, args, 1, 1)?;
            let Some(l) = list_arg(name, a0)? else {
                return Ok(Some(Value::Null));
            };
            let mut l = l.to_vec();
            l.sort_by(order_cmp);
            Value::list(l)
        }
        "apoc.coll.flatten" => {
            arity(name, args, 1, 2)?;
            let deep = matches!(args.get(1), Some(Value::Bool(true)));
            fn flatten(l: Vec<Value>, deep: bool, out: &mut Vec<Value>) {
                for v in l {
                    match v {
                        Value::List(inner) if deep => flatten(Arc::unwrap_or_clone(inner), deep, out),
                        Value::List(inner) => out.extend(Arc::unwrap_or_clone(inner)),
                        v => out.push(v),
                    }
                }
            }
            let Some(l) = list_arg(name, a0)? else {
                return Ok(Some(Value::Null));
            };
            let mut out = Vec::new();
            flatten(l.to_vec(), deep, &mut out);
            Value::list(out)
        }
        "apoc.coll.contains" | "apoc.coll.indexof" => {
            arity(name, args, 2, 2)?;
            let Some(l) = list_arg(name, a0)? else {
                return Ok(Some(if name == "apoc.coll.contains" { Value::Bool(false) } else { Value::Int(-1) }));
            };
            let pos = l.iter().position(|v| cypher_eq(v, &args[1]) == Some(true));
            if name == "apoc.coll.contains" {
                Value::Bool(pos.is_some())
            } else {
                Value::Int(pos.map_or(-1, |p| p as i64))
            }
        }
        "apoc.text.join" => {
            arity(name, args, 2, 2)?;
            let (Some(l), Value::String(sep)) = (list_arg(name, a0)?, &args[1]) else {
                return Ok(Some(Value::Null));
            };
            let parts: Vec<String> = l
                .iter()
                .filter(|v| !v.is_null())
                .map(|v| match v {
                    Value::String(s) => Ok(s.as_ref().to_owned()),
                    o => Err(wrong_type(name, o)),
                })
                .collect::<Result<_>>()?;
            Value::string(parts.join(sep))
        }
        "apoc.map.merge" => {
            arity(name, args, 2, 2)?;
            let mut out = BTreeMap::new();
            for a in args {
                match a {
                    Value::Null => {}
                    Value::Map(m) => out.extend(m.iter().map(|(k, v)| (k.clone(), v.clone()))),
                    o => return Err(wrong_type(name, o)),
                }
            }
            Value::map(out)
        }
        "apoc.map.frompairs" => {
            arity(name, args, 1, 1)?;
            let Some(l) = list_arg(name, a0)? else {
                return Ok(Some(Value::Null));
            };
            let mut out = BTreeMap::new();
            for pair in l {
                match pair {
                    Value::List(kv) if kv.len() == 2 => match &kv[0] {
                        Value::String(k) => {
                            out.insert(k.to_string(), kv[1].clone());
                        }
                        o => return Err(wrong_type(name, o)),
                    },
                    o => {
                        return Err(Error::Type(format!(
                            "apoc.map.fromPairs() expects [key, value] pairs, got {}",
                            o.type_name()
                        )));
                    }
                }
            }
            Value::map(out)
        }
        n if n.starts_with("apoc.") => {
            return Err(Error::Unsupported(format!(
                "function `{name}` is not supported (only a few apoc-style basics are built in)"
            )));
        }
        _ => return Ok(None),
    }))
}

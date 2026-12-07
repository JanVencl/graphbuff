//! The JSON API: routes and request decoding.

use std::collections::BTreeMap;
use std::io;
use std::fmt::Write;
use std::sync::Arc;
use std::time::{Duration, Instant};

use graphbuff::{CancelHandle, DatabaseManager, Error, PreparedStatement, QueryOptions, QueryResult, ResultValue, RowSink, Value};

use graphbuff::cypher::ast::{ConnectionAction, DatabaseCommand, DbName, Query, QueryMode, Statement, UserCommand};

use crate::crypto;
use crate::http::{self, Out, Request, Response};
use crate::log::Log;
use crate::throttle::{self, Throttle};
use crate::json::{self, Json, encode_result, to_value, write_str};
use crate::tx::{Transactions, TxError};
use crate::running::Stop;
use crate::users::{self, Access, Principal, Users};

mod admin;
mod ctx;
mod query;
mod statement;
mod transactions;

use admin::*;
pub(crate) use ctx::*;
use query::*;
pub(crate) use statement::*;
pub(crate) use transactions::*;

pub(crate) fn handle(ctx: &Ctx, req: &Request, peer: &str, out: &mut Out<'_>) -> Response {
    let segments: Vec<String> = req
        .path
        .split('/')
        .filter(|s| !s.is_empty())
        .map(percent_decode)
        .collect();
    let segments: Vec<&str> = segments.iter().map(String::as_str).collect();

    // The health check stays open so that load balancers need no token.
    let who = if segments.as_slice() == ["health"] {
        Principal::Open
    } else {
        let user = login_name(req).unwrap_or_default();
        let sent = req.header("authorization").is_some();
        match ctx.throttled_login("http", peer, &user, sent, || authenticate(ctx, req)) {
            Ok(who) => who,
            Err(LoginError::Locked(wait)) => {
                return error(429, "TooManyRequests", &LoginError::locked_message(wait))
                    .with_header("Retry-After", throttle::seconds(wait).to_string());
            }
            Err(LoginError::Wrong) => {
                let challenge = if ctx.users.is_some() {
                    r#"Basic realm="graphbuff", charset="UTF-8""#
                } else {
                    "Bearer"
                };
                return error(401, "Unauthorized", "missing or wrong credentials")
                    .with_header("WWW-Authenticate", challenge);
            }
        }
    };
    // An expired API token logs in, but has no access: it is not a guess to lock out.
    let Some(access) = ctx.access(&who) else {
        return error(401, "Unauthorized", no_access(&who));
    };
    let me = Client { who: &who, access, peer };
    let ctx = &(ctx, me);
    let method = req.method.as_str();
    match segments.as_slice() {
        ["health"] => match method {
            "GET" => Response::json(200, r#"{"status":"ok"}"#.into()),
            _ => not_allowed("GET"),
        },
        ["metrics"] => match method {
            "GET" => metrics(ctx),
            _ => not_allowed("GET"),
        },
        ["db"] => match method {
            "GET" => list_databases(ctx),
            _ => not_allowed("GET"),
        },
        ["query"] => match method {
            "POST" => run_query(ctx, None, req, out),
            _ => not_allowed("POST"),
        },
        ["db", name, "query"] => match method {
            "POST" => run_query(ctx, Some(name), req, out),
            _ => not_allowed("POST"),
        },
        ["tx"] => match method {
            "POST" => begin(ctx, None, req),
            _ => not_allowed("POST"),
        },
        ["db", name, "tx"] => match method {
            "POST" => begin(ctx, Some(name), req),
            _ => not_allowed("POST"),
        },
        ["tx", id] => in_transaction(ctx, None, id, req),
        ["db", name, "tx", id] => in_transaction(ctx, Some(name), id, req),
        ["tx", id, "commit"] => match method {
            "POST" => commit(ctx, None, id),
            _ => not_allowed("POST"),
        },
        ["db", name, "tx", id, "commit"] => match method {
            "POST" => commit(ctx, Some(name), id),
            _ => not_allowed("POST"),
        },
        ["db", name, "backup"] => match method {
            "POST" => backup(ctx, name, req),
            _ => not_allowed("POST"),
        },
        ["db", name, "restore"] => match method {
            "POST" => restore(ctx, name, req),
            _ => not_allowed("POST"),
        },
        ["db", name, "test-procedure"] if ctx.0.test_procedures => match method {
            "POST" => test_procedure(ctx, name, req),
            _ => not_allowed("POST"),
        },
        ["db", name, "check"] => match method {
            "POST" => check_database(ctx, name),
            _ => not_allowed("POST"),
        },
        _ => error(404, "NotFound", &format!("no such endpoint: {}", req.path)),
    }
}

/// Who sent `req`: `Authorization: Bearer <server or API token>` or `Basic <base64 user:password>`.
fn authenticate(ctx: &Ctx, req: &Request) -> Option<Principal> {
    if !ctx.auth_required() {
        return Some(Principal::Open);
    }
    let header = req.header("authorization")?.trim();
    let (scheme, value) = header.split_once(' ')?;
    let value = value.trim();
    if scheme.eq_ignore_ascii_case("bearer") {
        return ctx.bearer_login(value, None);
    }
    if scheme.eq_ignore_ascii_case("basic") {
        let decoded = String::from_utf8(crypto::base64_decode(value)?).ok()?;
        let (user, password) = decoded.split_once(':')?;
        return ctx.login(user, password);
    }
    None
}

/// The user name of `Authorization: Basic …`, or the public part of an API token, to log
/// and count failed logins.
fn login_name(req: &Request) -> Option<String> {
    let (scheme, value) = req.header("authorization")?.trim().split_once(' ')?;
    if scheme.eq_ignore_ascii_case("bearer") {
        return Some(users::bearer_name(value.trim()));
    }
    if !scheme.eq_ignore_ascii_case("basic") {
        return None;
    }
    let decoded = String::from_utf8(crypto::base64_decode(value.trim())?).ok()?;
    Some(decoded.split_once(':')?.0.to_string())
}

/// The client a request comes from, and what it may do.
#[derive(Clone, Copy)]
struct Client<'a> {
    who: &'a Principal,
    access: Access,
    /// The client's address.
    peer: &'a str,
}

/// The server context with the client of the request.
type Req<'a> = (&'a Ctx, Client<'a>);

fn percent_decode(s: &str) -> String {
    crate::http::percent_decode(s, false)
}

// ---- errors -------------------------------------------------------------------------------

pub(crate) fn error(status: u16, code: &str, message: &str) -> Response {
    Response::json(status, json::encode_error_message(code, message))
}

fn not_allowed(allow: &'static str) -> Response {
    error(405, "MethodNotAllowed", &format!("use {allow}")).with_header("Allow", allow)
}

/// Maps an engine error to a status code and an error object.
fn query_error(e: &Error) -> Response {
    let status = match e {
        Error::Syntax { .. }
        | Error::Semantic(_)
        | Error::Type(_)
        | Error::Runtime(_)
        | Error::Unsupported(_) => 400,
        Error::Constraint(_) | Error::Cancelled(_) => 409,
        Error::Storage(_) => 500,
        Error::TransactionTooLarge(_) => 413,
        Error::Timeout(_) => 408,
        Error::MemoryLimit(_) => 413,
        Error::Forbidden(_) => 403,
    };
    Response::json(status, json::encode_error(e))
}

// ---- endpoints ----------------------------------------------------------------------------

/// `GET /metrics`: the Prometheus text format, for administrators (and the token).
fn metrics(&(ctx, me): &Req) -> Response {
    if let Err(e) = check(me.access, Access::Admin, "reading metrics") {
        return query_error(&e);
    }
    Response::text(200, crate::metrics::render(ctx), "text/plain; version=0.0.4; charset=utf-8")
}

fn list_databases(&(ctx, me): &Req) -> Response {
    if let Err(e) = check(ctx.best_access(me.who), Access::Read, "listing databases") {
        return query_error(&e);
    }
    let mut body = String::from(r#"{"databases":["#);
    for (i, db) in ctx.mgr.databases().iter().enumerate() {
        if i > 0 {
            body.push(',');
        }
        body.push_str(r#"{"name":"#);
        write_str(&mut body, &db.name);
        body.push_str(r#","storage":"#);
        write_str(&mut body, db.storage.name());
        let _ = write!(
            body,
            r#","default":{},"nodes":{},"relationships":{}}}"#,
            db.default, db.nodes, db.relationships
        );
    }
    body.push_str("]}");
    Response::json(200, body)
}

/// The request body as text, if it is JSON (or has no content type) and UTF-8.
fn json_body(req: &Request) -> Result<&str, Response> {
    if let Some(ct) = req.header("content-type")
        && !ct.to_ascii_lowercase().starts_with("application/json")
    {
        return Err(error(415, "BadRequest", "send the request body as application/json"));
    }
    std::str::from_utf8(&req.body).map_err(|_| error(400, "BadRequest", "the request body is not UTF-8"))
}

/// `{"query": "...", "params": {...}, "timeoutMs": n}`; `params` and `timeoutMs` may be
/// missing or null.
#[allow(clippy::type_complexity)]
fn decode_request(text: &str) -> Result<(String, BTreeMap<String, Value>, Option<Duration>), String> {
    let Json::Object(mut obj) = json::parse(text).map_err(|e| e.to_string())? else {
        return Err("the request body must be a JSON object".into());
    };
    let query = match obj.remove("query") {
        Some(Json::String(q)) => q,
        Some(other) => return Err(format!("`query` must be a string, got {}", other.type_name())),
        None => return Err("missing `query`".into()),
    };
    let params = match obj.remove("params") {
        None | Some(Json::Null) => BTreeMap::new(),
        Some(Json::Object(m)) => m.into_iter().map(|(k, v)| (k, to_value(v))).collect(),
        Some(other) => return Err(format!("`params` must be an object, got {}", other.type_name())),
    };
    let timeout = match obj.remove("timeoutMs") {
        None | Some(Json::Null) => None,
        Some(Json::Int(ms)) if ms > 0 => Some(Duration::from_millis(ms as u64)),
        Some(_) => return Err("`timeoutMs` must be a positive integer".into()),
    };
    if let Some(k) = obj.keys().next() {
        return Err(format!("unknown field `{k}`; expected `query`, `params` and `timeoutMs`"));
    }
    Ok((query, params, timeout))
}

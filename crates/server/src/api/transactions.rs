//! Transactions over HTTP: `POST /tx`, statements in one, and commit.

use super::*;

/// The database a transaction route names (or the default one), lower-cased as the
/// catalog keys it.
fn tx_database(ctx: &Ctx, db: Option<&str>) -> String {
    db.map_or_else(|| ctx.mgr.default_database(), str::to_string)
        .to_ascii_lowercase()
}

/// `/db/{db}/tx/{id}`, percent-encoding the database name.
fn tx_path(db: &str, id: &str) -> String {
    let mut path = String::from("/db/");
    for b in db.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            path.push(b as char);
        } else {
            let _ = write!(path, "%{b:02X}");
        }
    }
    let _ = write!(path, "/tx/{id}");
    path
}

/// `POST /db/{name}/tx`: begins a transaction. The body may be empty or `{}`.
pub(super) fn begin(&(ctx, me): &Req, db: Option<&str>, req: &Request) -> Response {
    if let Err(e) = check_as(me.who, ctx.access_to(me.who, &tx_database(ctx, db)), Access::Read, "a transaction") {
        return query_error(&e);
    }
    let text = match json_body(req) {
        Ok(t) => t,
        Err(r) => return r,
    };
    if !text.trim().is_empty() {
        match json::parse(text) {
            Ok(Json::Object(m)) if m.is_empty() => {}
            Ok(Json::Object(m)) => {
                let k = m.keys().next().expect("not empty");
                return error(400, "BadRequest", &format!("unknown field `{k}`; begin takes no fields"));
            }
            Ok(_) => return error(400, "BadRequest", "the request body must be a JSON object"),
            Err(e) => return error(400, "BadRequest", &e.to_string()),
        }
    }
    let name = tx_database(ctx, db);
    let database = match ctx.mgr.database(&name) {
        Ok(d) => d,
        Err(_) => return error(404, "DatabaseNotFound", &format!("database `{name}` does not exist")),
    };
    match ctx.txs.begin(me.who, &name, database, ctx.query_timeout, me.peer) {
        Ok(id) => {
            let path = tx_path(&name, &id);
            let mut body = String::from(r#"{"transaction":{"id":"#);
            write_str(&mut body, &id);
            body.push_str(r#","database":"#);
            write_str(&mut body, &name);
            body.push_str(r#","path":"#);
            write_str(&mut body, &path);
            let _ = write!(body, r#","timeoutMs":{}}}}}"#, ctx.txs.timeout().as_millis());
            Response::json(201, body).with_header("Location", path)
        }
        Err(e) => tx_error(e, false),
    }
}

/// `POST /db/{name}/tx/{id}` runs a statement; `DELETE` rolls back.
pub(super) fn in_transaction(&(ctx, me): &Req, db: Option<&str>, id: &str, req: &Request) -> Response {
    let name = tx_database(ctx, db);
    match req.method.as_str() {
        "POST" => {}
        "DELETE" => {
            return match ctx.txs.rollback(me.who, &name, id) {
                Ok(()) => Response::json(200, r#"{"rolledBack":true}"#.into()),
                Err(e) => tx_error(e, true),
            };
        }
        _ => return not_allowed("POST, DELETE"),
    }
    let text = match json_body(req) {
        Ok(t) => t,
        Err(r) => return r,
    };
    let (query, params, timeout) = match decode_request(text) {
        Ok(v) => v,
        Err(m) => return error(400, "BadRequest", &m),
    };
    // Statements rejected here leave the transaction open.
    let parsed = match ctx.transaction_statement(me.who, &name, &query, &params) {
        Ok(q) => q,
        Err(e) => return query_error(&e),
    };
    // The transaction shows the statement it runs (see `tx`).
    let caller = Caller { protocol: "http", who: me.who, peer: me.peer, connection: "http" };
    let tracked = ctx.track(&caller, &name, &query, None, Listing::Unlisted);
    let result = ctx.txs.run(me.who, &name, id, (parsed, &query), params, ctx.query_options(timeout).timeout);
    let failure = match &result {
        Err(TxError::Failed(e)) => Some(e),
        _ => None,
    };
    tracked.end(failure, failure);
    match result {
        Ok(r) => Response::json(200, encode_result(&r)),
        Err(e) => tx_error(e, true),
    }
}

/// Parses a statement for a transaction on database `name`: a query, with no `USE` of
/// another database. `USE` alone and database commands are refused.
pub(crate) fn transaction_query(
    name: &str,
    statement: PreparedStatement,
    params: &BTreeMap<String, Value>,
) -> Result<PreparedStatement, Error> {
    match &*statement {
        Statement::Query { use_db, query } => {
            if let Some(other) = use_db {
                let other = match other {
                    DbName::Name(n) => Some(n.clone()),
                    DbName::Param(p) => match params.get(p) {
                        Some(Value::String(s)) => Some(s.as_ref().to_owned()),
                        _ => None,
                    },
                };
                if other.is_none_or(|o| !o.eq_ignore_ascii_case(name)) {
                    return Err(Error::Semantic(format!(
                        "this transaction runs on database `{name}`; USE cannot switch to another one"
                    )));
                }
            }
            if query.mode != QueryMode::Explain && query.calls_in_transactions() {
                return Err(Error::Semantic(
                    "CALL { … } IN TRANSACTIONS commits transactions of its own, so it can only run as a query of its own, not inside an explicit transaction"
                        .into(),
                ));
            }
            Ok(statement)
        }
        _ => Err(Error::Unsupported(
            "USE, database commands and user commands cannot run in a transaction".into(),
        )),
    }
}

/// `POST /db/{name}/tx/{id}/commit`.
pub(super) fn commit(&(ctx, me): &Req, db: Option<&str>, id: &str) -> Response {
    match ctx.txs.commit(me.who, &tx_database(ctx, db), id) {
        Ok(()) => Response::json(200, r#"{"committed":true}"#.into()),
        Err(e) => tx_error(e, true),
    }
}

/// An error from a transaction route. With `rolled_back`, a failure means the open
/// transaction was rolled back, which the body says with `"rolledBack":true`.
fn tx_error(e: TxError, rolled_back: bool) -> Response {
    match e {
        TxError::NotFound => error(
            404,
            "TransactionNotFound",
            "no such open transaction: it has ended or timed out, or belongs to another database",
        ),
        TxError::Closed => error(503, "Busy", "the server is shutting down"),
        TxError::Failed(e) => {
            let mut resp = query_error(&e);
            if rolled_back {
                resp.body.pop(); // the closing brace
                resp.body.push_str(r#","rolledBack":true}"#);
            }
            resp
        }
    }
}

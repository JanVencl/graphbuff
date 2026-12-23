//! `POST /query`: runs a query and streams its rows.

use graphbuff::checks::discard;

use super::*;

/// `POST /query`. Rows are written as the query produces them: a result that grows past
/// [`SPILL`] bytes goes out as a chunked `200` (see [`Rows`]).
pub(super) fn run_query(&(ctx, me): &Req, db: Option<&str>, req: &Request, out: &mut Out<'_>) -> Response {
    let text = match json_body(req) {
        Ok(t) => t,
        Err(r) => return r,
    };
    let (query, params, timeout) = match decode_request(text) {
        Ok(v) => v,
        Err(m) => return error(400, "BadRequest", &m),
    };

    let statement = match ctx.parse("http", &query) {
        Ok(s) => s,
        Err(e) => return query_error(&e),
    };
    let caller = Caller { protocol: "http", who: me.who, peer: me.peer, connection: "http" };
    let action = audit_action(&statement, &params);
    let current = db.map_or_else(|| ctx.mgr.default_database(), String::from);
    if let Some(result) = ctx.command(me.who, me.access, &statement, &params) {
        let error = result.as_ref().err();
        ctx.track(&caller, &current, &query, action, Listing::Unlisted).end(error, error);
        return match result {
            Ok(r) => Response::json(200, encode_result(&r)),
            Err(e) => query_error(&e),
        };
    }
    if let Err(e) = ctx.authorize(me.who, &statement, &current, &params) {
        ctx.track(&caller, &current, &query, action, Listing::Unlisted).end(Some(&e), Some(&e));
        return query_error(&e);
    }
    let mut session = ctx.mgr.session();
    if let Some(name) = db {
        match session.use_database(name) {
            Ok(()) => {}
            Err(Error::Semantic(m)) => return error(400, "SemanticError", &m),
            Err(_) => {
                return error(404, "DatabaseNotFound", &format!("database `{name}` does not exist"));
            }
        }
    }
    let options = ctx.query_options(timeout);
    let stop = Stop::Cancel(options.cancel.clone().expect("query_options sets one"));
    let tracked = ctx.track(&caller, session.current_database(), &query, action, Listing::Own(stop));
    let mut rows = Rows { out, json: String::new(), rows: 0, chunked: false, failed: None };
    let result = session.execute_prepared_streaming(&statement, &params, &options, &mut rows);
    // A client that left stopped the query: not the query's failure.
    let failure = match (&result, &rows.failed) {
        (Err(e), None) => Some(e),
        _ => None,
    };
    tracked.end(failure, result.as_ref().err());
    rows.finish(result)
}

/// Bytes of a result kept before it is sent as a chunked response.
const SPILL: usize = 64 * 1024;

/// Writes a result as its rows come. The JSON is built in memory up to [`SPILL`] bytes:
/// a result that ends before then (or a query that fails) is answered as usual. Past it,
/// the response starts (`200`, chunked) and the JSON goes out in chunks; a failure after
/// that ends the object with `"error"` after the rows sent.
struct Rows<'a, 'w> {
    out: &'a mut Out<'w>,
    json: String,
    rows: usize,
    /// The response has started.
    chunked: bool,
    /// Writing failed (the client left): the query stops.
    failed: Option<io::Error>,
}

impl Rows<'_, '_> {
    fn send(&mut self) -> io::Result<()> {
        if !self.chunked {
            self.chunked = true;
            http::write_chunked_head(self.out.w, "application/json; charset=utf-8", self.out.keep_alive, &self.out.headers)?;
        }
        let r = http::write_chunk(self.out.w, self.json.as_bytes());
        self.json.clear();
        r
    }

    /// The response for `result`, or (when it was written) a placeholder.
    fn finish(mut self, result: graphbuff::Result<QueryResult>) -> Response {
        if let Some(e) = self.failed.take() {
            self.out.written = Some(Err(e));
            return error(500, "Internal", "the response could not be written");
        }
        let result = match (result, self.chunked) {
            (Ok(r), false) => {
                json::write_result_tail(&mut self.json, &r.stats, r.plan.as_ref());
                return Response::json(200, self.json);
            }
            (Err(e), false) => return query_error(&e),
            (r, true) => r,
        };
        match result {
            Ok(r) => json::write_result_tail(&mut self.json, &r.stats, r.plan.as_ref()),
            Err(e) => {
                // `{"error": {...}}` without its braces, after the rows.
                let body = json::encode_error(&e);
                self.json.push_str("],");
                self.json.push_str(&body[1..]);
            }
        }
        let written = self.send().and_then(|()| http::end_chunks(self.out.w));
        self.out.written = Some(written);
        Response::json(200, String::new())
    }
}

impl RowSink for Rows<'_, '_> {
    fn columns(&mut self, columns: &[String]) -> graphbuff::Result<()> {
        json::write_result_head(&mut self.json, columns);
        Ok(())
    }

    fn row(&mut self, row: Vec<ResultValue>) -> graphbuff::Result<()> {
        let before = self.json.len();
        if self.rows > 0 {
            self.json.push(',');
        }
        if let Err(e) = json::write_row_checked(&mut self.json, &row) {
            // No part of a row before the error.
            self.json.truncate(before);
            discard(row, &e);
            return Err(e);
        }
        self.rows += 1;
        if self.json.len() >= SPILL
            && let Err(e) = self.send()
        {
            self.failed = Some(e);
            return Err(Error::Cancelled("the client left".into()));
        }
        Ok(())
    }
}

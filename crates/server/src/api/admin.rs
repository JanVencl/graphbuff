//! Backup, restore and check of a database, and procedures added for
//! compatibility tests.

use super::*;

/// The fields of a JSON object body: each of `allowed`, if present.
fn body_fields(req: &Request, allowed: &[&str]) -> Result<BTreeMap<String, Json>, Response> {
    let text = json_body(req)?;
    if text.trim().is_empty() {
        return Ok(BTreeMap::new());
    }
    match json::parse(text) {
        Ok(Json::Object(m)) => {
            if let Some(k) = m.keys().find(|k| !allowed.contains(&k.as_str())) {
                return Err(error(400, "BadRequest", &format!("unknown field `{k}`")));
            }
            Ok(m)
        }
        Ok(_) => Err(error(400, "BadRequest", "the request body must be a JSON object")),
        Err(e) => Err(error(400, "BadRequest", &e.to_string())),
    }
}

/// The backup directory named by the body's `"backup"` field: one plain name inside
/// the server's backup directory.
fn backup_path(ctx: &Ctx, fields: &BTreeMap<String, Json>) -> Result<std::path::PathBuf, Response> {
    let Some(dir) = &ctx.backup_dir else {
        return Err(error(
            400,
            "Unsupported",
            "backups are off; set backup_dir in [storage] of the server's config file",
        ));
    };
    let name = match fields.get("backup") {
        Some(Json::String(s)) => s,
        Some(other) => {
            return Err(error(400, "BadRequest", &format!("`backup` must be a string, not {}", other.type_name())));
        }
        None => return Err(error(400, "BadRequest", "give the backup's name in `backup`")),
    };
    let plain = !name.is_empty()
        && name != "."
        && name != ".."
        && name.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
    if !plain {
        return Err(error(
            400,
            "BadRequest",
            "a backup name may only hold letters, digits, `-`, `_` and `.`",
        ));
    }
    Ok(dir.join(name))
}

fn database_error(name: &str, e: &Error) -> Response {
    match e {
        Error::Runtime(m) if m.starts_with("database `") && m.ends_with("does not exist") => {
            error(404, "DatabaseNotFound", &format!("database `{name}` does not exist"))
        }
        _ => query_error(e),
    }
}

/// `POST /db/{name}/backup`: an online backup into the backup directory.
pub(super) fn backup(&(ctx, me): &Req, name: &str, req: &Request) -> Response {
    let action = format!("BACKUP DATABASE {name}");
    let audit = |failure: Option<&Error>| {
        ctx.audit("http", me.peer, me.who, &action, failure.map(|e| e as &dyn std::fmt::Display));
    };
    if let Err(e) = check(me.access, Access::Admin, "backing up") {
        audit(Some(&e));
        return query_error(&e);
    }
    let path = match body_fields(req, &["backup"]).and_then(|f| backup_path(ctx, &f)) {
        Ok(p) => p,
        Err(r) => return r,
    };
    let result = ctx.mgr.backup_database(name, &path);
    audit(result.as_ref().err());
    match result {
        Ok(info) => {
            let mut body = String::from(r#"{"backup":{"database":"#);
            write_str(&mut body, &name.to_ascii_lowercase());
            body.push_str(r#","path":"#);
            write_str(&mut body, &info.dir.display().to_string());
            body.push_str(r#","format":"#);
            write_str(&mut body, info.format);
            let _ = write!(
                body,
                r#","nodes":{},"relationships":{},"bytes":{}}}}}"#,
                info.nodes, info.relationships, info.bytes
            );
            Response::json(200, body)
        }
        Err(e) => database_error(name, &e),
    }
}

/// `POST /db/{name}/restore`: creates (or with `"overwrite": true` replaces) a database
/// from a backup in the backup directory.
pub(super) fn restore(&(ctx, me): &Req, name: &str, req: &Request) -> Response {
    let action = format!("RESTORE DATABASE {name}");
    let audit = |failure: Option<&Error>| {
        ctx.audit("http", me.peer, me.who, &action, failure.map(|e| e as &dyn std::fmt::Display));
    };
    if let Err(e) = check(me.access, Access::Admin, "restoring") {
        audit(Some(&e));
        return query_error(&e);
    }
    let fields = match body_fields(req, &["backup", "overwrite"]) {
        Ok(f) => f,
        Err(r) => return r,
    };
    let overwrite = match fields.get("overwrite") {
        None => false,
        Some(Json::Bool(b)) => *b,
        Some(other) => {
            return error(400, "BadRequest", &format!("`overwrite` must be a boolean, not {}", other.type_name()));
        }
    };
    let path = match backup_path(ctx, &fields) {
        Ok(p) => p,
        Err(r) => return r,
    };
    if !path.is_dir() {
        return error(404, "NotFound", "no backup with that name");
    }
    let result = ctx.mgr.restore_database(name, &path, overwrite);
    audit(result.as_ref().err());
    match result {
        Ok(info) => {
            let mut body = String::from(r#"{"database":{"name":"#);
            write_str(&mut body, &info.name);
            body.push_str(r#","storage":"#);
            write_str(&mut body, info.storage.name());
            let _ = write!(
                body,
                r#","nodes":{},"relationships":{}}}}}"#,
                info.nodes, info.relationships
            );
            Response::json(200, body)
        }
        Err(e) => query_error(&e),
    }
}

/// `{"name": "test.my.proc", "inputs": ["in"], "outputs": ["out"], "rows": [[1, "a"], …]}`:
/// adds a procedure to database `name` that returns, for each table row whose input
/// columns equal the arguments, its output columns. For compatibility tests only.
pub(super) fn test_procedure(&(ctx, me): &Req, name: &str, req: &Request) -> Response {
    if let Err(e) = check(me.access, Access::Admin, "adding a test procedure") {
        return query_error(&e);
    }
    let mut fields = match body_fields(req, &["name", "inputs", "types", "outputs", "rows"]) {
        Ok(f) => f,
        Err(r) => return r,
    };
    let names = |v: Option<Json>| -> Option<Vec<String>> {
        match v? {
            Json::Array(a) => a.into_iter().map(|x| if let Json::String(s) = x { Some(s) } else { None }).collect(),
            _ => None,
        }
    };
    let (Some(Json::String(proc)), Some(inputs), Some(outputs), Some(Json::Array(rows))) = (
        fields.remove("name"),
        names(fields.remove("inputs")),
        names(fields.remove("outputs")),
        fields.remove("rows"),
    ) else {
        return error(400, "BadRequest", "expected `name`, `inputs`, `outputs` (strings) and `rows` (arrays)");
    };
    let mut table: Vec<Vec<Value>> = Vec::new();
    for row in rows {
        match row {
            Json::Array(cells) if cells.len() == inputs.len() + outputs.len() => {
                table.push(cells.into_iter().map(to_value).collect());
            }
            _ => return error(400, "BadRequest", "each row needs one value per input and output"),
        }
    }
    let n_in = inputs.len();
    let same = |a: &Value, b: &Value| match (a, b) {
        (Value::Int(x), Value::Float(y)) | (Value::Float(y), Value::Int(x)) => *x as f64 == *y,
        _ => a == b,
    };
    // Optional parameter types (`INTEGER?` …), one per input.
    let types = match fields.remove("types") {
        None | Some(Json::Null) => Vec::new(),
        t => match names(t).map(|t| t.iter().map(|x| graphbuff::ProcedureType::parse(x)).collect::<Option<Vec<_>>>()) {
            Some(Some(t)) if t.len() == inputs.len() => t,
            _ => return error(400, "BadRequest", "`types` needs one known type name per input"),
        },
    };
    let signature = graphbuff::ProcedureSignature::new(&proc, inputs, outputs).input_types(types);
    let body = move |_: &graphbuff::ProcedureContext<'_>, args: &[Value]| {
        Ok(table
            .iter()
            .filter(|row| row[..n_in].iter().zip(args).all(|(a, b)| same(a, b)))
            .map(|row| row[n_in..].to_vec())
            .collect())
    };
    match ctx.mgr.database(name).and_then(|db| db.register_procedure(signature, body)) {
        Ok(()) => Response::json(200, r#"{"registered":true}"#.into()),
        Err(e) => query_error(&e),
    }
}

/// `POST /db/{name}/check`: an online consistency check of a persistent database.
pub(super) fn check_database(&(ctx, me): &Req, name: &str) -> Response {
    if let Err(e) = check(me.access, Access::Admin, "checking a database") {
        return query_error(&e);
    }
    match ctx.mgr.check_database(name) {
        Ok(r) => {
            let mut body = String::from(r#"{"check":{"#);
            let _ = write!(
                body,
                r#""consistent":{},"nodes":{},"relationships":{},"indexEntries":{},"errorCount":{},"errors":["#,
                r.is_consistent(),
                r.nodes,
                r.relationships,
                r.index_entries,
                r.error_count
            );
            for (i, e) in r.errors.iter().enumerate() {
                if i > 0 {
                    body.push(',');
                }
                write_str(&mut body, e);
            }
            body.push_str(r#"],"warnings":["#);
            for (i, w) in r.warnings.iter().enumerate() {
                if i > 0 {
                    body.push(',');
                }
                write_str(&mut body, w);
            }
            body.push_str("]}}");
            Response::json(200, body)
        }
        Err(e) => database_error(name, &e),
    }
}

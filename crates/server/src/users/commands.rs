//! Cypher user commands: `SHOW USERS`, `CREATE USER`, `ALTER USER`, `GRANT`, tokens and the rest.

use super::*;

/// The name that failed logins with a bearer credential are counted under: an API token's
/// public part, or nothing.
pub(crate) fn bearer_name(credential: &str) -> String {
    token_id(credential).map_or_else(String::new, |id| format!("{TOKEN_PREFIX}{id}"))
}

pub(crate) fn resolve(name: &DbName, params: &BTreeMap<String, Value>, what: &str) -> Result<String> {
    match name {
        DbName::Name(n) => Ok(n.clone()),
        DbName::Param(p) => match params.get(p) {
            Some(Value::String(s)) => Ok(s.as_ref().to_owned()),
            Some(_) => Err(Error::Type(format!("${p} must be a string {what}"))),
            None => Err(Error::Semantic(format!("missing parameter ${p}"))),
        },
    }
}

pub(super) fn secret(s: &Secret, params: &BTreeMap<String, Value>) -> Result<String> {
    match s {
        Secret::Literal(v) => Ok(v.clone()),
        Secret::Param(p) => resolve(&DbName::Param(p.clone()), params, "password"),
    }
}

pub(super) fn changed(n: usize) -> QueryResult {
    QueryResult {
        columns: Vec::new(),
        rows: Vec::new(),
        stats: QueryStats {
            system_updates: n,
            ..Default::default()
        },
        plan: None,
    }
}

pub(super) fn user_row(users: &Users, name: &str, roles: &[Role]) -> Vec<ResultValue> {
    let databases = users.database_roles(name).unwrap_or_default();
    let roles_of = |roles: &[Role]| ResultValue::List(roles.iter().map(|r| ResultValue::String(r.name().into())).collect());
    vec![
        ResultValue::String(name.into()),
        roles_of(roles),
        ResultValue::Bool(false),
        ResultValue::Bool(false),
        ResultValue::Null,
        ResultValue::Map(databases.iter().map(|(db, r)| (db.clone(), roles_of(r))).collect()),
    ]
}

pub(super) fn user_table(rows: Vec<Vec<ResultValue>>) -> QueryResult {
    QueryResult {
        columns: ["user", "roles", "passwordChangeRequired", "suspended", "home", "databaseRoles"]
            .map(String::from)
            .to_vec(),
        rows,
        stats: QueryStats::default(),
        plan: None,
    }
}

pub(super) fn token_row(t: &TokenInfo) -> Vec<ResultValue> {
    let time = |ms: Option<i64>| {
        ms.and_then(|ms| Temporal::from_epoch_nanos(i128::from(ms) * 1_000_000).ok())
            .map_or(ResultValue::Null, ResultValue::Temporal)
    };
    vec![
        ResultValue::String(t.name.as_str().into()),
        ResultValue::String(t.user.as_str().into()),
        ResultValue::String(t.access.name().into()),
        ResultValue::List(t.databases.iter().map(|d| ResultValue::String(d.as_str().into())).collect()),
        time(Some(t.created)),
        time(t.expires),
        time(t.last_used),
        ResultValue::String(t.id.as_str().into()),
    ]
}

pub(super) const TOKEN_COLUMNS: [&str; 8] = ["name", "user", "access", "databases", "created", "expires", "lastUsed", "id"];

/// The user whose tokens a command is about: the one it names, which needs the admin role
/// unless it is the client's own, else the client's own.
pub(super) fn token_owner(
    who: &Principal,
    access: Access,
    user: &Option<DbName>,
    params: &BTreeMap<String, Value>,
    what: &str,
) -> Result<String> {
    let own = match who {
        Principal::User(name) => Some(name),
        _ => None,
    };
    match (user, own) {
        (Some(u), _) => {
            let user = resolve(u, params, "user name")?;
            if own != Some(&user) && access < Access::Admin {
                return Err(Error::Forbidden(format!("{what} FOR USER another user needs the admin role")));
            }
            Ok(user)
        }
        (None, Some(name)) => Ok(name.clone()),
        (None, None) => Err(Error::Semantic(format!("{what} needs FOR USER: this client is not a user account"))),
    }
}

/// Runs a user command for `who`, who may do `access`.
pub(crate) fn run(
    users: &Users,
    who: &Principal,
    access: Access,
    cmd: &UserCommand,
    params: &BTreeMap<String, Value>,
) -> Result<QueryResult> {
    // An API token never manages accounts, its own user's tokens and password included.
    if matches!(who, Principal::ApiToken { .. }) && !matches!(cmd, UserCommand::ShowCurrentUser) {
        return Err(Error::Forbidden(format!("{} cannot be run with an API token; log in with the password", cmd.name())));
    }
    // These check for themselves.
    let own = matches!(
        cmd,
        UserCommand::ShowCurrentUser
            | UserCommand::AlterCurrent { .. }
            | UserCommand::CreateToken { .. }
            | UserCommand::ShowTokens
            | UserCommand::DropToken { .. }
    );
    if !own && access < Access::Admin {
        return Err(Error::Forbidden(format!("{} needs the admin role", cmd.name())));
    }
    match cmd {
        UserCommand::ShowUsers => Ok(user_table(users.list().iter().map(|(n, r)| user_row(users, n, r)).collect())),
        UserCommand::ShowCurrentUser => {
            let rows = match who {
                Principal::User(name) | Principal::ApiToken { user: name, .. } => users.roles(name).map(|r| user_row(users, name, &r)).into_iter().collect(),
                _ => Vec::new(),
            };
            Ok(user_table(rows))
        }
        UserCommand::ShowRoles => Ok(QueryResult {
            columns: vec!["role".into()],
            rows: Role::ALL.iter().map(|r| vec![ResultValue::String(r.name().into())]).collect(),
            stats: QueryStats::default(),
            plan: None,
        }),
        UserCommand::Create {
            name,
            existing,
            password,
        } => {
            let name = resolve(name, params, "user name")?;
            let created = users.create(&name, &secret(password, params)?, &[], *existing)?;
            Ok(changed(created as usize))
        }
        UserCommand::Alter {
            name,
            if_exists,
            password,
        } => {
            let name = resolve(name, params, "user name")?;
            if users.roles(&name).is_none() {
                return if *if_exists { Ok(changed(0)) } else { Err(no_user(&name)) };
            }
            match password {
                Some(p) => {
                    users.set_password(&name, &secret(p, params)?)?;
                    Ok(changed(1))
                }
                None => Ok(changed(0)),
            }
        }
        UserCommand::AlterCurrent { old, new } => {
            let Principal::User(name) = who else {
                return Err(Error::Runtime(
                    "ALTER CURRENT USER needs a user account; this client logged in with the server token or without authentication"
                        .into(),
                ));
            };
            let (old, new) = (secret(old, params)?, secret(new, params)?);
            if !users.authenticate(name, &old) {
                return Err(Error::Forbidden("the current password is wrong".into()));
            }
            if old == new {
                return Err(Error::Semantic("the new password must differ from the old one".into()));
            }
            users.set_password(name, &new)?;
            Ok(changed(1))
        }
        UserCommand::Rename { from, to, if_exists } => {
            let (from, to) = (resolve(from, params, "user name")?, resolve(to, params, "user name")?);
            match users.rename(&from, &to)? {
                true => Ok(changed(1)),
                false if *if_exists => Ok(changed(0)),
                false => Err(no_user(&from)),
            }
        }
        UserCommand::Drop { name, if_exists } => {
            let name = resolve(name, params, "user name")?;
            if *who == Principal::User(name.clone()) {
                return Err(Error::Runtime(format!("user `{name}` cannot drop their own account")));
            }
            match users.drop_user(&name)? {
                true => Ok(changed(1)),
                false if *if_exists => Ok(changed(0)),
                false => Err(no_user(&name)),
            }
        }
        UserCommand::Grant { roles, database, users: names } | UserCommand::Revoke { roles, database, users: names } => {
            let grant = matches!(cmd, UserCommand::Grant { .. });
            let roles = roles
                .iter()
                .map(|r| Role::parse(&resolve(r, params, "role name")?))
                .collect::<Result<Vec<_>>>()?;
            let names = names
                .iter()
                .map(|n| resolve(n, params, "user name"))
                .collect::<Result<Vec<_>>>()?;
            if let Some(missing) = names.iter().find(|n| users.roles(n).is_none()) {
                return Err(no_user(missing));
            }
            let database = database.as_ref().map(|d| resolve(d, params, "database name")).transpose()?;
            // Checked before anything changes (grant_on refuses it too).
            if grant && database.is_some() && roles.contains(&Role::Admin) {
                return Err(Error::Semantic(
                    "the admin role is held on every database; grant it without ON DATABASE".into(),
                ));
            }
            let mut n = 0;
            for name in &names {
                for &role in &roles {
                    let did = match (&database, grant) {
                        (None, true) => users.grant(name, role)?,
                        (None, false) => users.revoke(name, role)?,
                        (Some(db), true) => users.grant_on(name, db, role)?,
                        (Some(db), false) => users.revoke_on(name, db, role)?,
                    };
                    n += did as usize;
                }
            }
            Ok(changed(n))
        }
        UserCommand::CreateToken { name, user, write, databases, expires } => {
            let user = token_owner(who, access, user, params, cmd.name())?;
            let name = resolve(name, params, "token name")?;
            let databases =
                databases.iter().map(|d| resolve(d, params, "database name")).collect::<Result<Vec<_>>>()?;
            let token_access = if *write { TokenAccess::Write } else { TokenAccess::Read };
            let lifetime = match expires {
                None => Some(DEFAULT_TOKEN_LIFETIME),
                Some(TokenExpiry::Never) => None,
                Some(TokenExpiry::Hours(h)) => Some(Duration::from_secs(u64::from(*h) * 3600)),
            };
            let (token, info) = users.create_token(&user, &name, token_access, &databases, lifetime)?;
            let mut row = token_row(&info);
            row.push(ResultValue::String(token.into()));
            Ok(QueryResult {
                columns: TOKEN_COLUMNS.into_iter().chain(["token"]).map(String::from).collect(),
                rows: vec![row],
                ..changed(1)
            })
        }
        UserCommand::ShowTokens => {
            let list = match who {
                Principal::User(name) if access < Access::Admin => users.tokens(Some(name)),
                _ => users.tokens(None),
            };
            Ok(QueryResult {
                columns: TOKEN_COLUMNS.map(String::from).to_vec(),
                rows: list.iter().map(token_row).collect(),
                ..changed(0)
            })
        }
        UserCommand::DropToken { name, user, if_exists } => {
            let user = token_owner(who, access, user, params, cmd.name())?;
            let name = resolve(name, params, "token name")?;
            match users.drop_token(&user, &name)? {
                true => Ok(changed(1)),
                false if *if_exists => Ok(changed(0)),
                false => Err(Error::Runtime(format!("user `{user}` has no token `{name}`"))),
            }
        }
    }
}


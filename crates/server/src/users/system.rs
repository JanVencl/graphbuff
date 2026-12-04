//! The accounts in the system database: loading them, and saving each change.

use super::*;

impl Users {
    /// The accounts kept in the system database `db`
    /// ([`graphbuff::DatabaseManager::system_database`]). Prepares an empty system
    /// database (constraint and layout version); refuses one with a newer layout.
    pub fn system(db: Arc<Database<BoxedStore>>) -> Result<Users> {
        let bad = |msg: String| Error::Storage(format!("system database: {msg}"));
        db.execute("CREATE CONSTRAINT system_user_name IF NOT EXISTS FOR (u:User) REQUIRE u.name IS UNIQUE")?;
        db.execute("CREATE CONSTRAINT system_api_token_id IF NOT EXISTS FOR (t:ApiToken) REQUIRE t.id IS UNIQUE")?;
        let info = db.execute_with_params(
            "MERGE (i:SystemInfo) ON CREATE SET i.version = $version RETURN i.version",
            &BTreeMap::from([("version".to_string(), Value::Int(SYSTEM_VERSION))]),
        )?;
        match info.rows.as_slice() {
            [row] => match row.first() {
                Some(ResultValue::Int(v)) if *v <= SYSTEM_VERSION => {}
                Some(ResultValue::Int(v)) => {
                    return Err(bad(format!(
                        "its accounts have layout version {v}, written by a newer graphbuff; this one reads up to {SYSTEM_VERSION}"
                    )));
                }
                other => return Err(bad(format!("invalid layout version {other:?}"))),
            },
            rows => return Err(bad(format!("{} SystemInfo nodes, expected one", rows.len()))),
        }

        let rows = db.execute("MATCH (u:User) RETURN u.name, u.password, u.roles, u.databaseRoles, u.accountId")?.rows;
        let mut accounts = BTreeMap::new();
        for row in rows {
            let [ResultValue::String(name), ResultValue::String(hash), roles, db_roles, id] = row.as_slice() else {
                return Err(bad(format!("invalid user record {row:?}")));
            };
            let id = match id {
                ResultValue::Null => None,
                ResultValue::String(id) => Some(id.as_ref().to_owned()),
                other => return Err(bad(format!("invalid account id {other:?} of `{name}`"))),
            };
            check_name(name).map_err(|_| bad(format!("invalid user name `{name}`")))?;
            let password = PasswordHash::decode(hash).ok_or_else(|| bad(format!("invalid password hash of `{name}`")))?;
            let roles = match roles {
                ResultValue::List(list) => list
                    .iter()
                    .map(|r| match r {
                        ResultValue::String(r) => Role::parse(r).map_err(|_| bad(format!("unknown role `{r}` of `{name}`"))),
                        other => Err(bad(format!("invalid role {other:?} of `{name}`"))),
                    })
                    .collect::<Result<BTreeSet<Role>>>()?,
                ResultValue::Null => BTreeSet::new(),
                other => return Err(bad(format!("invalid roles {other:?} of `{name}`"))),
            };
            let mut databases: BTreeMap<String, BTreeSet<Role>> = BTreeMap::new();
            match db_roles {
                ResultValue::Null => {}
                ResultValue::List(list) => {
                    for r in list {
                        let parsed = match r {
                            ResultValue::String(s) => s
                                .split_once(':')
                                .and_then(|(role, db)| Some((Role::parse(role).ok()?, db)))
                                .filter(|(role, db)| *role != Role::Admin && !db.is_empty()),
                            _ => None,
                        };
                        let Some((role, db)) = parsed else {
                            return Err(bad(format!("invalid database role {r:?} of `{name}`")));
                        };
                        databases.entry(db_key(db)).or_default().insert(role);
                    }
                }
                other => return Err(bad(format!("invalid database roles {other:?} of `{name}`"))),
            }
            if accounts.insert(name.to_string(), Account { id, password, roles, databases }).is_some() {
                return Err(bad(format!("duplicate user `{name}`")));
            }
        }
        let mut data = Data { accounts, tokens: load_tokens(&db)?, grants: load_grants(&db)? };
        data.drop_orphans();
        Ok(Users {
            store: Store::System(db),
            params: HashParams::DEFAULT,
            min_password_length: MIN_PASSWORD_LENGTH,
            state: RwLock::new(State {
                data,
                verified: HashMap::new(),
            }),
            hashing: Gate::default(),
            used: Mutex::default(),
        })
    }
}

/// The API tokens in the system database, by id.
pub(super) fn load_tokens(db: &Database<BoxedStore>) -> Result<BTreeMap<String, ApiToken>> {
    let bad = |what: &str, id: &str| Error::Storage(format!("system database: invalid {what} of API token `{id}`"));
    let rows = db
        .execute(
            "MATCH (t:ApiToken) RETURN t.id, t.hash, t.name, t.user, t.accountId, t.access, \
             t.databases, t.created, t.expires, t.lastUsed, t.client, t.audience",
        )?
        .rows;
    let mut tokens = BTreeMap::new();
    for row in rows {
        let [id, hash, name, user, account, access, databases, created, expires, last_used, client, audience] =
            row.as_slice()
        else {
            return Err(bad("record", "?"));
        };
        let id = id.as_str().filter(|id| crypto::unhex::<8>(id).is_some()).ok_or_else(|| bad("id", "?"))?;
        let time = |v: &ResultValue, what: &str| match v {
            ResultValue::Null => Ok(None),
            ResultValue::Int(ms) => Ok(Some(*ms)),
            _ => Err(bad(what, id)),
        };
        let databases = match databases {
            ResultValue::List(list) => list.iter().map(|d| d.as_str().map(db_key)).collect::<Option<BTreeSet<String>>>(),
            _ => None,
        };
        let token = ApiToken {
            info: TokenInfo {
                id: id.to_string(),
                name: name.as_str().ok_or_else(|| bad("name", id))?.to_string(),
                user: user.as_str().ok_or_else(|| bad("user", id))?.to_string(),
                access: access.as_str().and_then(|a| TokenAccess::parse(a).ok()).ok_or_else(|| bad("access", id))?,
                databases: databases.ok_or_else(|| bad("databases", id))?,
                created: created.as_int().ok_or_else(|| bad("creation time", id))?,
                expires: time(expires, "expiry")?,
                last_used: time(last_used, "last use")?,
                client: client.as_str().map(String::from),
                audience: audience.as_str().map(String::from),
            },
            hash: hash.as_str().and_then(crypto::unhex::<32>).ok_or_else(|| bad("hash", id))?,
            account: account.as_str().ok_or_else(|| bad("account", id))?.to_string(),
        };
        tokens.insert(id.to_string(), token);
    }
    Ok(tokens)
}

/// An API token as the properties of its node.
pub(super) fn token_record(t: &ApiToken) -> Value {
    let s = |v: &str| Value::string(v.to_string());
    let time = |v: Option<i64>| v.map_or(Value::Null, Value::Int);
    let fields = [
        ("id", s(&t.info.id)),
        ("hash", s(&crypto::hex(&t.hash))),
        ("name", s(&t.info.name)),
        ("user", s(&t.info.user)),
        ("accountId", s(&t.account)),
        ("access", s(t.info.access.name())),
        ("databases", Value::list(t.info.databases.iter().map(|d| s(d)).collect())),
        ("created", Value::Int(t.info.created)),
        ("expires", time(t.info.expires)),
        ("lastUsed", time(t.info.last_used)),
        ("client", t.info.client.as_deref().map_or(Value::Null, s)),
        ("audience", t.info.audience.as_deref().map_or(Value::Null, s)),
    ];
    Value::map(fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

/// The OAuth grants in the system database, by family.
pub(super) fn load_grants(db: &Database<BoxedStore>) -> Result<BTreeMap<String, Grant>> {
    let bad = |what: &str, id: &str| Error::Storage(format!("system database: invalid {what} of OAuth grant `{id}`"));
    let rows = db
        .execute(
            "MATCH (g:OAuthGrant) RETURN g.family, g.user, g.accountId, g.client, g.access, g.databases, \
             g.audience, g.created, g.hash, g.usedHashes, g.expires, g.token",
        )?
        .rows;
    let mut grants = BTreeMap::new();
    for row in rows {
        let [family, user, account, client, access, databases, audience, created, hash, used, expires, token] =
            row.as_slice()
        else {
            return Err(bad("record", "?"));
        };
        let id = family.as_str().filter(|f| crypto::unhex::<8>(f).is_some()).ok_or_else(|| bad("family", "?"))?;
        let text = |v: &ResultValue, what: &str| v.as_str().map(String::from).ok_or_else(|| bad(what, id));
        let databases = match databases {
            ResultValue::List(list) => list.iter().map(|d| d.as_str().map(db_key)).collect::<Option<BTreeSet<String>>>(),
            _ => None,
        };
        // Saved before replaced tokens were remembered: none.
        let used = match used {
            ResultValue::Null => Some(Vec::new()),
            ResultValue::List(list) => list.iter().map(|h| h.as_str().and_then(crypto::unhex::<32>)).collect::<Option<Vec<_>>>(),
            _ => None,
        };
        grants.insert(
            id.to_string(),
            Grant {
                family: id.to_string(),
                user: text(user, "user")?,
                account: text(account, "account")?,
                client: text(client, "client")?,
                access: access.as_str().and_then(|a| TokenAccess::parse(a).ok()).ok_or_else(|| bad("access", id))?,
                databases: databases.ok_or_else(|| bad("databases", id))?,
                audience: text(audience, "audience")?,
                created: created.as_int().ok_or_else(|| bad("creation time", id))?,
                hash: hash.as_str().and_then(crypto::unhex::<32>).ok_or_else(|| bad("hash", id))?,
                used: used.ok_or_else(|| bad("used hashes", id))?,
                expires: expires.as_int().ok_or_else(|| bad("expiry", id))?,
                token: text(token, "token")?,
            },
        );
    }
    Ok(grants)
}

/// An OAuth grant as the properties of its node.
pub(super) fn grant_record(g: &Grant) -> Value {
    let s = |v: &str| Value::string(v.to_string());
    let fields = [
        ("family", s(&g.family)),
        ("user", s(&g.user)),
        ("accountId", s(&g.account)),
        ("client", s(&g.client)),
        ("access", s(g.access.name())),
        ("databases", Value::list(g.databases.iter().map(|d| s(d)).collect())),
        ("audience", s(&g.audience)),
        ("created", Value::Int(g.created)),
        ("hash", s(&crypto::hex(&g.hash))),
        ("usedHashes", Value::list(g.used.iter().map(|h| s(&crypto::hex(h))).collect())),
        ("expires", Value::Int(g.expires)),
        ("token", s(&g.token)),
    ];
    Value::map(fields.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

/// Writes the difference between `old` and `new` to the system database, in one
/// statement: accounts that are gone or renamed and tokens that are gone are deleted, new
/// and changed ones are written.
pub(super) fn save_system(db: &Database<BoxedStore>, old: &Data, new: &Data) -> Result<()> {
    let drop_tokens: Vec<Value> =
        old.tokens.keys().filter(|id| !new.tokens.contains_key(*id)).map(|id| Value::string(id.clone())).collect();
    let tokens: Vec<Value> =
        new.tokens.iter().filter(|(id, t)| old.tokens.get(*id) != Some(*t)).map(|(_, t)| token_record(t)).collect();
    let drop_grants: Vec<Value> =
        old.grants.keys().filter(|id| !new.grants.contains_key(*id)).map(|id| Value::string(id.clone())).collect();
    let grants: Vec<Value> =
        new.grants.iter().filter(|(id, g)| old.grants.get(*id) != Some(*g)).map(|(_, g)| grant_record(g)).collect();
    let (old, new) = (&old.accounts, &new.accounts);
    let remove: Vec<Value> = old
        .keys()
        .filter(|name| !new.contains_key(*name))
        .map(|name| Value::string(name.clone()))
        .collect();
    let upsert: Vec<Value> = new
        .iter()
        .filter(|(name, a)| {
            old.get(*name)
                .is_none_or(|o| o.id != a.id || o.roles != a.roles || o.databases != a.databases || o.password != a.password)
        })
        .map(|(name, a)| {
            Value::map(BTreeMap::from([
                ("name".to_string(), Value::string(name.clone())),
                ("accountId".to_string(), a.id.clone().map_or(Value::Null, Value::from)),
                ("password".to_string(), Value::string(a.password.encode())),
                (
                    "roles".to_string(),
                    Value::list(a.roles.iter().map(|r| Value::String(r.name().into())).collect()),
                ),
                (
                    "databaseRoles".to_string(),
                    Value::list(
                        a.databases
                            .iter()
                            .flat_map(|(db, roles)| roles.iter().map(move |r| Value::string(format!("{}:{db}", r.name()))))
                            .collect(),
                    ),
                ),
            ]))
        })
        .collect();
    if remove.is_empty()
        && upsert.is_empty()
        && drop_tokens.is_empty()
        && tokens.is_empty()
        && drop_grants.is_empty()
        && grants.is_empty()
    {
        return Ok(());
    }
    db.execute_with_params(
        "OPTIONAL MATCH (old:User) WHERE old.name IN $remove \
         DELETE old \
         WITH count(*) AS ignored \
         OPTIONAL MATCH (old:ApiToken) WHERE old.id IN $dropTokens \
         DELETE old \
         WITH count(*) AS ignored \
         OPTIONAL MATCH (old:OAuthGrant) WHERE old.family IN $dropGrants \
         DELETE old \
         WITH count(*) AS ignored \
         FOREACH (a IN $upsert | \
           MERGE (u:User {name: a.name}) \
           SET u.password = a.password, u.roles = a.roles, u.databaseRoles = a.databaseRoles, u.accountId = a.accountId) \
         FOREACH (t IN $tokens | MERGE (k:ApiToken {id: t.id}) SET k = t) \
         FOREACH (g IN $grants | MERGE (k:OAuthGrant {family: g.family}) SET k = g)",
        &BTreeMap::from([
            ("remove".to_string(), Value::list(remove)),
            ("upsert".to_string(), Value::list(upsert)),
            ("dropTokens".to_string(), Value::list(drop_tokens)),
            ("tokens".to_string(), Value::list(tokens)),
            ("dropGrants".to_string(), Value::list(drop_grants)),
            ("grants".to_string(), Value::list(grants)),
        ]),
    )
    .map_err(|e| Error::Storage(format!("saving the accounts in the system database: {e}")))?;
    Ok(())
}

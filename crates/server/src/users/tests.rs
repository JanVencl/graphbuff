use super::*;

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let dir = std::env::temp_dir().join(format!("graphbuff-users-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn password_policy() {
    let users = Users::in_memory().with_hash_params(HashParams::TESTING);
    let err = users.create("ann", "short", &[], ExistingDatabase::Fail).unwrap_err();
    assert!(err.to_string().contains("at least 8 characters"), "{err}");
    let err = users.create("annabelle", "annabelle", &[], ExistingDatabase::Fail).unwrap_err();
    assert!(err.to_string().contains("differ from the user name"), "{err}");
    // Characters, not bytes.
    assert!(users.create("ann", "ééééééé", &[], ExistingDatabase::Fail).is_err());
    users.create("ann", "éééééééé", &[], ExistingDatabase::Fail).unwrap();
    assert!(users.set_password("ann", "1234567").is_err());
    users.set_password("ann", "12345678").unwrap();
    assert!(users.authenticate("ann", "12345678"));
}

#[test]
fn the_last_administrator_stays() {
    let users = Users::in_memory().with_hash_params(HashParams::TESTING).with_min_password_length(1);
    // Without an administrator, anything goes.
    users.create("kim", "k", &[Role::Reader], ExistingDatabase::Fail).unwrap();
    assert!(!users.has_admin());
    users.create("root", "r", &[Role::Admin], ExistingDatabase::Fail).unwrap();
    assert!(users.has_admin());
    let refused = |r: Result<bool>| match r {
        Err(Error::Constraint(m)) => assert!(m.contains("no administrator"), "{m}"),
        other => panic!("{other:?}"),
    };
    refused(users.drop_user("root"));
    refused(users.revoke("root", Role::Admin));
    refused(users.create("root", "r2", &[], ExistingDatabase::Replace));
    assert!(users.has_admin() && users.authenticate("root", "r"));
    // With a second administrator, the first may go.
    users.grant("kim", Role::Admin).unwrap();
    assert!(users.revoke("root", Role::Admin).unwrap());
    assert!(users.rename("kim", "boss").unwrap());
    refused(users.drop_user("boss"));
    assert!(users.drop_user("root").unwrap());
}

#[test]
fn logins_and_their_cache() {
    let users = Users::in_memory().with_hash_params(HashParams::TESTING).with_min_password_length(1);
    assert!(users.create("alice", "pw1", &[Role::Admin], ExistingDatabase::Fail).unwrap());
    assert!(users.create("bob", "x", &[], ExistingDatabase::Fail).unwrap());
    assert!(users.create("bob", "y", &[], ExistingDatabase::Fail).is_err());
    assert!(!users.create("bob", "y", &[], ExistingDatabase::Keep).unwrap());
    assert!(users.grant("bob", Role::Reader).unwrap());
    assert!(!users.grant("bob", Role::Reader).unwrap());
    assert!(users.authenticate("alice", "pw1"));
    assert!(users.authenticate("alice", "pw1")); // from the cache
    assert!(!users.authenticate("alice", "pw2"));
    assert!(!users.authenticate("carol", "pw1"));
    assert_eq!(users.access("bob"), Some(Access::Read));
    assert_eq!(users.access("nobody"), None);
    // A new password replaces the remembered login; so does a rename.
    users.set_password("alice", "new").unwrap();
    assert!(!users.authenticate("alice", "pw1"));
    assert!(users.authenticate("alice", "new"));
    assert!(users.authenticate("bob", "x"));
    assert!(users.rename("bob", "robert").unwrap());
    assert!(!users.authenticate("bob", "x"));
    assert!(users.authenticate("robert", "x"));
    assert!(users.create("bad name", "x", &[], ExistingDatabase::Fail).is_err());
    assert!(users.create("ok", "", &[], ExistingDatabase::Fail).is_err());
}

#[test]
fn hashes_are_argon2id_phc_strings() {
    let h = PasswordHash::new("pw", HashParams::TESTING);
    let text = h.encode();
    assert!(text.starts_with("$argon2id$v=19$m=8,t=1,p=1$"), "{text}");
    // 16-byte salt and 32-byte hash, unpadded base64.
    let parts: Vec<&str> = text.split('$').collect();
    assert_eq!((parts[4].len(), parts[5].len()), (22, 43), "{text}");
    let back = PasswordHash::decode(&text).unwrap();
    assert!(back == h && back.matches("pw") && !back.matches("pW"));
    // Salted: the same password hashes differently.
    assert_ne!(PasswordHash::new("pw", HashParams::TESTING).encode(), text);

    let default = PasswordHash::new("pw", HashParams::DEFAULT);
    assert!(default.encode().starts_with("$argon2id$v=19$m=65536,t=3,p=1$"));
    assert!(default.matches("pw"));

    // Made by the reference implementation (argon2-cffi): both directions agree.
    for (password, phc) in [
        ("correct horse", "$argon2id$v=19$m=64,t=2,p=1$Z3JhcGhidWZmLXNhbHQtMQ$YKk+RR9y9LcNC5eIJtuY7yW+MxGWv2nMgMfZnbMyPXg"),
        ("pw", "$argon2id$v=19$m=65536,t=3,p=1$MDEyMzQ1Njc4OWFiY2RlZg$Gs6vDcp/gVcHT06DjWRf+cpRnCdZDQMnY77kwsQjXjo"),
    ] {
        let h = PasswordHash::decode(phc).unwrap();
        assert!(h.matches(password) && !h.matches("x"));
        assert_eq!(h.encode(), phc);
    }

    let (salt, hash) = (parts[4], parts[5]);
    for bad in [
        String::new(),
        "pbkdf2-sha256:600000:00:00".to_string(),
        format!("$argon2i$v=19$m=8,t=1,p=1${salt}${hash}"),
        format!("$argon2id$v=16$m=8,t=1,p=1${salt}${hash}"),
        format!("$argon2id$v=19$t=1,m=8,p=1${salt}${hash}"),
        format!("$argon2id$v=19$m=4,t=1,p=1${salt}${hash}"),
        format!("$argon2id$v=19$m=8,t=0,p=1${salt}${hash}"),
        format!("$argon2id$v=19$m=8,t=1,p=1$c2FsdA${hash}"),
        format!("$argon2id$v=19$m=8,t=1,p=1${salt}${hash}="),
        format!("$argon2id$v=19$m=8,t=1,p=1${salt}${hash}$"),
        format!("$argon2id$v=19$m=08,t=1,p=1${salt}${hash}"),
    ] {
        assert!(PasswordHash::decode(&bad).is_none(), "{bad} accepted");
    }
}

#[test]
fn hashes_with_other_parameters_are_replaced_at_login() {
    let mgr = graphbuff::DatabaseManager::in_memory();
    let system = mgr.system_database().unwrap();
    let cheap = HashParams { memory_kib: 16, ..HashParams::TESTING };
    let stored = |name: &str| {
        let r = system
            .execute_with_params(
                "MATCH (u:User {name: $n}) RETURN u.password",
                &BTreeMap::from([("n".to_string(), Value::String(name.into()))]),
            )
            .unwrap();
        match &r.rows[0][0] {
            ResultValue::String(s) => s.clone(),
            other => panic!("{other:?}"),
        }
    };
    let old = Users::system(Arc::clone(&system)).unwrap().with_hash_params(cheap).with_min_password_length(1);
    old.create("ann", "pw", &[], ExistingDatabase::Fail).unwrap();
    assert!(stored("ann").contains("$m=16,"));

    let users = Users::system(Arc::clone(&system)).unwrap().with_hash_params(HashParams::TESTING).with_min_password_length(1);
    assert!(!users.authenticate("ann", "wrong"));
    assert!(stored("ann").contains("$m=16,"), "a failed login changes nothing");
    assert!(users.authenticate("ann", "pw"));
    assert!(stored("ann").contains("$m=8,"), "{}", stored("ann"));
    assert!(users.authenticate("ann", "pw"));
    assert!(!users.authenticate("ann", "wrong"));
    // Saved: a fresh reader sees the new hash.
    let again = Users::system(Arc::clone(&system)).unwrap().with_hash_params(HashParams::TESTING).with_min_password_length(1);
    assert!(again.authenticate("ann", "pw"));
}

#[test]
fn accounts_persist_in_the_system_database() {
    let tmp = TempDir::new("system");
    let dir = &tmp.0;
    {
        let mgr = graphbuff::DatabaseManager::open(dir).unwrap();
        let users = Users::system(mgr.system_database().unwrap()).unwrap().with_hash_params(HashParams::TESTING).with_min_password_length(1);
        assert!(users.in_system_database());
        assert!(users.is_empty());
        users.create("alice", "pw1", &[Role::Admin], ExistingDatabase::Fail).unwrap();
        users.create("bob", "pw2", &[Role::Reader, Role::Editor], ExistingDatabase::Fail).unwrap();
        users.create("carol", "pw3", &[], ExistingDatabase::Fail).unwrap();
        assert!(users.revoke("bob", Role::Editor).unwrap());
        users.set_password("carol", "new").unwrap();
        assert!(users.rename("bob", "robert").unwrap());
        assert!(users.create("dave", "pw4", &[], ExistingDatabase::Fail).unwrap());
        assert!(users.drop_user("dave").unwrap());
        // Failing changes leave nothing behind.
        assert!(users.rename("robert", "alice").is_err());
        assert!(users.grant("nobody", Role::Admin).is_err());
        // Roles on one database, kept with the account through a rename.
        assert!(users.grant_on("carol", "Movies", Role::Editor).unwrap());
        assert!(users.grant_on("carol", "other", Role::Reader).unwrap());
        assert!(!users.grant_on("carol", "movies", Role::Editor).unwrap());
        assert!(users.grant_on("carol", "movies", Role::Admin).is_err());
        assert!(users.grant_on("robert", "gone", Role::Reader).unwrap());
        assert!(users.revoke_on("robert", "gone", Role::Reader).unwrap());
        assert!(!users.revoke_on("robert", "gone", Role::Reader).unwrap());
    }
    let mgr = graphbuff::DatabaseManager::open(dir).unwrap();
    let system = mgr.system_database().unwrap();
    let users = Users::system(Arc::clone(&system)).unwrap();
    assert_eq!(
        users.list(),
        vec![
            ("alice".into(), vec![Role::Admin]),
            ("carol".into(), vec![]),
            ("robert".into(), vec![Role::Reader]),
        ]
    );
    assert!(users.authenticate("alice", "pw1"));
    assert!(users.authenticate("robert", "pw2"));
    assert!(users.authenticate("carol", "new"));
    assert!(!users.authenticate("carol", "pw3"));
    assert_eq!(
        users.database_roles("carol").unwrap(),
        BTreeMap::from([("movies".to_string(), vec![Role::Editor]), ("other".to_string(), vec![Role::Reader])])
    );
    assert!(users.database_roles("robert").unwrap().is_empty());
    assert_eq!(users.access("carol"), Some(Access::None));
    assert_eq!(users.access_on("carol", "MOVIES"), Some(Access::Write));
    assert_eq!(users.access_on("carol", "other"), Some(Access::Read));
    assert_eq!(users.access_on("carol", "third"), Some(Access::None));
    assert_eq!(users.best_access("carol"), Some(Access::Write));
    assert_eq!(users.access_on("robert", "movies"), Some(Access::Read));
    // Opening again does not add a second constraint or SystemInfo.
    drop(users);
    Users::system(Arc::clone(&system)).unwrap();
    let info = system.execute("MATCH (i:SystemInfo) RETURN i.version").unwrap();
    assert_eq!(info.rows, vec![vec![ResultValue::Int(SYSTEM_VERSION)]]);
    // The constraint holds even for writes that bypass Users.
    assert!(system.execute("CREATE (:User {name: 'alice'})").is_err());
}

#[test]
fn tokens_are_capped_by_their_user_access_and_databases() {
    let users = Users::in_memory().with_hash_params(HashParams::TESTING).with_min_password_length(1);
    users.create("ann", "pw", &[Role::Admin], ExistingDatabase::Fail).unwrap();
    users.create("bob", "pw", &[], ExistingDatabase::Fail).unwrap();
    users.grant_on("bob", "movies", Role::Editor).unwrap();
    let make = |user: &str, name: &str, access, dbs: &[&str]| {
        let dbs: Vec<String> = dbs.iter().map(|d| d.to_string()).collect();
        let (token, info) = users.create_token(user, name, access, &dbs, None).unwrap();
        assert!(token.starts_with(&format!("gbt_{}_", info.id)) && token.len() == 85, "{token}");
        assert_eq!(token_id(&token), Some(info.id.as_str()));
        assert_eq!(
            users.authenticate_token(&token),
            Some(Principal::ApiToken { user: user.into(), id: info.id.clone() })
        );
        info.id
    };
    let all = |id: &str| {
        (
            users.token_access(id).unwrap(),
            users.token_access_on(id, "Movies").unwrap(),
            users.token_access_on(id, "other").unwrap(),
            users.token_best_access(id).unwrap(),
        )
    };
    use Access::{None as No, Read, Write};
    // Never admin, also an administrator's.
    assert_eq!(all(&make("ann", "r", TokenAccess::Read, &[])), (Read, Read, Read, Read));
    let w = make("ann", "w", TokenAccess::Write, &[]);
    assert_eq!(all(&w), (Write, Write, Write, Write));
    assert_eq!(all(&make("ann", "m", TokenAccess::Write, &["MOVIES"])), (No, Write, No, Write));
    // Never more than the user.
    assert_eq!(all(&make("bob", "w", TokenAccess::Write, &[])), (No, Write, No, Write));
    assert_eq!(all(&make("bob", "r", TokenAccess::Read, &[])), (No, Read, No, Read));
    assert_eq!(all(&make("bob", "o", TokenAccess::Write, &["other"])), (No, No, No, No));
    // A role taken away applies at once.
    users.grant("bob", Role::Admin).unwrap();
    users.revoke("ann", Role::Admin).unwrap();
    assert_eq!(all(&w), (No, No, No, No));

    // Names are per user.
    assert!(users.create_token("ann", "w", TokenAccess::Read, &[], None).is_err());
    assert!(users.create_token("ann", "a b", TokenAccess::Read, &[], None).is_err());
    assert!(users.create_token("nobody", "x", TokenAccess::Read, &[], None).is_err());
    assert_eq!(users.tokens(Some("ann")).len(), 3);
    assert_eq!(users.tokens(None).len(), 6);
    for i in users.tokens(Some("ann")).len()..MAX_TOKENS {
        users.create_token("ann", &format!("t{i}"), TokenAccess::Read, &[], None).unwrap();
    }
    assert!(users.create_token("ann", "more", TokenAccess::Read, &[], None).is_err());
}

#[test]
fn tokens_expire_and_end_with_their_account() {
    let users = Users::in_memory().with_hash_params(HashParams::TESTING).with_min_password_length(1);
    users.create("ann", "pw", &[Role::Editor], ExistingDatabase::Fail).unwrap();
    let make = |user: &str, name: &str, life| users.create_token(user, name, TokenAccess::Write, &[], life).unwrap();

    // Expired: it is who it is, but may do nothing.
    let (token, info) = make("ann", "old", Some(Duration::ZERO));
    assert!(users.authenticate_token(&token).is_some());
    assert_eq!(users.token_access(&info.id), None);
    assert_eq!(users.token_access_on(&info.id, "graphbuff"), None);
    assert_eq!(users.token_best_access(&info.id), None);
    assert_eq!(users.tokens(Some("ann"))[0].last_used, None);

    let (token, info) = make("ann", "new", Some(Duration::from_secs(3600)));
    assert!(users.token_access(&info.id).is_some());
    // Wrong secrets, and what is no token at all.
    let other = make("ann", "other", None).0;
    let mixed = format!("{}{}", &token[..21], &other[21..]);
    for bad in [mixed.as_str(), &token[..84], "gbt_", "", "pw", &token.to_uppercase(), &format!("{token}0")] {
        assert!(users.authenticate_token(bad).is_none(), "{bad}");
    }
    // A token is not a password, and a password not a token.
    assert!(!users.authenticate("ann", &token));
    assert!(users.authenticate_token(&token).is_some());
    assert!(users.tokens(Some("ann")).iter().any(|t| t.name == "new" && t.last_used.is_some()));

    // It stays with its user through a rename and a new password.
    users.rename("ann", "anna").unwrap();
    users.set_password("anna", "pw2").unwrap();
    let who = Principal::ApiToken { user: "anna".into(), id: info.id.clone() };
    assert_eq!(users.authenticate_token(&token), Some(who));
    assert_eq!(users.token_access(&info.id), Some(Access::Write));
    // Dropping it.
    assert!(users.drop_token("anna", "other").unwrap());
    assert!(!users.drop_token("anna", "other").unwrap());
    assert!(users.drop_token("nobody", "other").is_err());
    assert!(users.authenticate_token(&other).is_none());
    // Replacing or dropping the user drops their tokens, also once the name is back.
    users.create("anna", "pw", &[Role::Editor], ExistingDatabase::Replace).unwrap();
    assert!(users.authenticate_token(&token).is_none());
    assert_eq!(users.token_access(&info.id), None);
    let (token, info) = make("anna", "new", None);
    users.drop_user("anna").unwrap();
    users.create("anna", "pw", &[Role::Editor], ExistingDatabase::Fail).unwrap();
    assert!(users.authenticate_token(&token).is_none());
    assert_eq!(users.token_best_access(&info.id), None);
    assert!(users.tokens(None).is_empty());
}

#[test]
fn oauth_grants_persist_in_the_system_database() {
    let tmp = TempDir::new("grants");
    let dir = &tmp.0;
    let open = |dir: &std::path::Path| {
        let mgr = graphbuff::DatabaseManager::open(dir).unwrap();
        let system = mgr.system_database().unwrap();
        let users = Users::system(Arc::clone(&system)).unwrap().with_hash_params(HashParams::TESTING).with_min_password_length(1);
        (mgr, system, users)
    };
    let audience = "https://mcp.test/mcp";
    let (refresh, dropped, reused);
    {
        let (_mgr, system, users) = open(dir);
        users.create("ann", "pw", &[Role::Editor], ExistingDatabase::Fail).unwrap();
        let issued = users.oauth_grant("ann", "app", TokenAccess::Write, &["Movies".into()], audience).unwrap();
        assert_eq!(issued.expires_in, 3600);
        let Some(Principal::ApiToken { id, .. }) = users.authenticate_token(&issued.access_token) else { panic!() };
        assert_eq!(users.token_audience(&id).as_deref(), Some(audience));
        let next = users.oauth_refresh(&issued.refresh_token, "app").unwrap();
        assert!(users.authenticate_token(&issued.access_token).is_none(), "the old access token is gone");
        refresh = next.refresh_token;
        dropped = users.oauth_grant("ann", "app", TokenAccess::Read, &[], audience).unwrap().refresh_token;
        assert_eq!(users.oauth_revoke(&dropped), Some(("ann".into(), "app".into())));
        assert_eq!(users.oauth_revoke(&dropped), None);
        let other = users.oauth_grant("ann", "app", TokenAccess::Read, &[], audience).unwrap();
        reused = [other.refresh_token.clone(), users.oauth_refresh(&other.refresh_token, "app").unwrap().refresh_token];
        users.rename("ann", "anna").unwrap();
        let all = format!("{:?}", system.execute("MATCH (n) RETURN n").unwrap().rows);
        assert!(!all.contains(&refresh[21..]) && !all.contains(&next.access_token[21..]), "a secret is stored");
    }
    {
        let (_mgr, _system, users) = open(dir);
        assert!(users.oauth_refresh(&dropped, "app").is_err());
        let kept = users.oauth_refresh(&reused[0], "app").unwrap_err();
        assert_eq!(kept, RefreshError::Reused { user: "anna".into() }, "replaced tokens are remembered");
        assert!(users.oauth_refresh(&reused[1], "app").is_err());
        let again = users.oauth_refresh(&refresh, "app").expect("the grant survives a restart");
        assert_eq!(again.access, TokenAccess::Write);
        let Some(Principal::ApiToken { user, id }) = users.authenticate_token(&again.access_token) else { panic!() };
        assert_eq!(user, "anna");
        assert_eq!(users.token_access_on(&id, "movies"), Some(Access::Write));
        assert_eq!(users.token_access_on(&id, "other"), Some(Access::None));
        // Dropping the user ends the grant.
        users.create("root", "pw", &[Role::Admin], ExistingDatabase::Fail).unwrap();
        users.drop_user("anna").unwrap();
        assert!(users.oauth_refresh(&again.refresh_token, "app").is_err());
    }
}

#[test]
fn a_refresh_token_used_twice_is_reported() {
    let users = Users::in_memory().with_hash_params(HashParams::TESTING).with_min_password_length(1);
    users.create("ann", "pw", &[Role::Editor], ExistingDatabase::Fail).unwrap();
    let first = users.oauth_grant("ann", "app", TokenAccess::Read, &[], "https://mcp.test/mcp").unwrap();
    let second = users.oauth_refresh(&first.refresh_token, "app").unwrap();
    assert_eq!(users.oauth_refresh(&second.refresh_token, "other").unwrap_err(), RefreshError::Invalid);
    assert_eq!(users.oauth_refresh(&first.refresh_token, "app").unwrap_err(), RefreshError::Reused { user: "ann".into() });
    assert_eq!(users.oauth_refresh(&second.refresh_token, "app").unwrap_err(), RefreshError::Invalid, "the grant is gone");
    assert_eq!(users.oauth_refresh("gbr_nonsense", "app").unwrap_err(), RefreshError::Invalid);
}

#[test]
fn a_guessed_refresh_secret_leaves_the_grant_alone() {
    let users = Users::in_memory().with_hash_params(HashParams::TESTING).with_min_password_length(1);
    users.create("ann", "pw", &[Role::Editor], ExistingDatabase::Fail).unwrap();
    let first = users.oauth_grant("ann", "app", TokenAccess::Read, &[], "https://mcp.test/mcp").unwrap();
    // The family is public (in the access token's name); a stranger knows it.
    let family = &first.refresh_token[REFRESH_PREFIX.len()..REFRESH_PREFIX.len() + 16];
    let guess = format!("{REFRESH_PREFIX}{family}_{}", "0".repeat(64));
    assert_eq!(users.oauth_refresh(&guess, "app").unwrap_err(), RefreshError::Invalid);
    assert_eq!(users.oauth_revoke(&guess), None);
    let second = users.oauth_refresh(&first.refresh_token, "app").expect("the grant survives a guess");
    let third = users.oauth_refresh(&second.refresh_token, "app").unwrap();
    // Not only the token just replaced: an older one ends the grant too.
    assert_eq!(users.oauth_refresh(&first.refresh_token, "app").unwrap_err(), RefreshError::Reused { user: "ann".into() });
    assert_eq!(users.oauth_refresh(&third.refresh_token, "app").unwrap_err(), RefreshError::Invalid, "the grant is gone");
}

#[test]
fn tokens_persist_in_the_system_database() {
    let tmp = TempDir::new("tokens");
    let dir = &tmp.0;
    let open = |dir: &std::path::Path| {
        let mgr = graphbuff::DatabaseManager::open(dir).unwrap();
        let system = mgr.system_database().unwrap();
        let users = Users::system(Arc::clone(&system)).unwrap().with_hash_params(HashParams::TESTING).with_min_password_length(1);
        (mgr, system, users)
    };
    let (kept, limited, gone, other);
    {
        let (_mgr, system, users) = open(dir);
        users.create("ann", "pw", &[Role::Editor], ExistingDatabase::Fail).unwrap();
        users.create("bob", "pw", &[Role::Reader], ExistingDatabase::Fail).unwrap();
        let make = |user: &str, name: &str, access, dbs: &[String], life| {
            users.create_token(user, name, access, dbs, life).unwrap().0
        };
        kept = make("ann", "kept", TokenAccess::Write, &[], None);
        limited = make("ann", "limited", TokenAccess::Read, &["b".into(), "a".into()], Some(DEFAULT_TOKEN_LIFETIME));
        gone = make("ann", "gone", TokenAccess::Read, &[], None);
        other = make("bob", "kept", TokenAccess::Read, &[], None);
        assert!(users.drop_token("ann", "gone").unwrap());
        assert!(users.authenticate_token(&kept).is_some());
        users.rename("ann", "anna").unwrap();
        // Only hashes are stored.
        let all = format!("{:?}", system.execute("MATCH (n) RETURN n").unwrap().rows);
        assert!(all.contains(token_id(&kept).unwrap()));
        for t in [&kept, &limited, &gone, &other] {
            assert!(!all.contains(&t[21..]), "the secret is stored");
        }
    }
    {
        let (_mgr, system, users) = open(dir);
        let list = users.tokens(None);
        let names: Vec<_> = list.iter().map(|t| (t.user.as_str(), t.name.as_str(), t.access)).collect();
        assert_eq!(
            names,
            [
                ("anna", "kept", TokenAccess::Write),
                ("anna", "limited", TokenAccess::Read),
                ("bob", "kept", TokenAccess::Read)
            ]
        );
        assert!(list[0].last_used.is_some() && list[0].expires.is_none() && list[0].databases.is_empty());
        assert!(list[1].last_used.is_none());
        assert_eq!(list[1].expires, Some(list[1].created + DEFAULT_TOKEN_LIFETIME.as_millis() as i64));
        assert_eq!(list[1].databases, BTreeSet::from(["a".to_string(), "b".to_string()]));
        for t in [&kept, &limited, &other] {
            assert!(users.authenticate_token(t).is_some());
        }
        assert!(users.authenticate_token(&gone).is_none());
        // Account changes leave tokens alone.
        users.grant("bob", Role::Editor).unwrap();
        assert!(users.authenticate_token(&other).is_some());

        // A version without tokens drops and re-creates a user: it ignores the tokens,
        // and they do not come back to life.
        drop(users);
        system.execute("MATCH (u:User {name: 'bob'}) DELETE u").unwrap();
        let hash = PasswordHash::new("pw", HashParams::TESTING).encode();
        system
            .execute_with_params(
                "CREATE (:User {name: 'bob', password: $p, roles: ['admin'], databaseRoles: []})",
                &BTreeMap::from([("p".to_string(), Value::String(hash))]),
            )
            .unwrap();
    }
    let (_mgr, system, users) = open(dir);
    assert!(users.authenticate_token(&other).is_none());
    assert!(users.authenticate_token(&kept).is_some());
    users.create_token("bob", "fresh", TokenAccess::Read, &[], None).unwrap();
    assert!(users.authenticate_token(&other).is_none());
    // Dropping a user removes their tokens from the database.
    users.drop_user("anna").unwrap();
    let left = system.execute("MATCH (t:ApiToken) WHERE t.user = 'anna' RETURN count(t)").unwrap();
    assert_eq!(left.rows, vec![vec![ResultValue::Int(0)]]);
    // A damaged record is refused, not skipped.
    drop(users);
    system.execute("MATCH (t:ApiToken {name: 'fresh'}) SET t.access = 'admin'").unwrap();
    assert!(Users::system(system).is_err());
}

#[test]
fn a_newer_system_layout_is_refused() {
    let mgr = graphbuff::DatabaseManager::in_memory();
    let system = mgr.system_database().unwrap();
    Users::system(Arc::clone(&system)).unwrap();
    system.execute("MATCH (i:SystemInfo) SET i.version = 99").unwrap();
    let err = Users::system(Arc::clone(&system)).unwrap_err();
    assert!(err.to_string().contains("newer graphbuff"), "{err}");
    system.execute("MATCH (i:SystemInfo) SET i.version = 1 CREATE (:User {name: 'x', password: 'junk'})").unwrap();
    assert!(Users::system(system).is_err());
}

#[test]
fn commands_check_access() {
    let users = Users::in_memory().with_hash_params(HashParams::TESTING).with_min_password_length(1);
    let admin = Principal::User("root".into());
    let params = BTreeMap::from([("pw".to_string(), Value::String("s3cret".into()))]);
    let run_as = |who: &Principal, access, text: &str| match graphbuff::cypher::parse_statement(text).unwrap() {
        graphbuff::cypher::ast::Statement::User(cmd) => run(&users, who, access, &cmd, &params),
        _ => panic!("not a user command"),
    };
    run_as(&admin, Access::Admin, "CREATE USER root SET PASSWORD 'r'").unwrap();
    run_as(&admin, Access::Admin, "GRANT ROLE admin TO root").unwrap();
    let r = run_as(&admin, Access::Admin, "CREATE USER kim SET PASSWORD $pw").unwrap();
    assert_eq!(r.stats.system_updates, 1);
    assert!(users.authenticate("kim", "s3cret"));
    let r = run_as(&admin, Access::Admin, "GRANT ROLES reader, editor TO kim").unwrap();
    assert_eq!(r.stats.system_updates, 2);
    assert!(run_as(&admin, Access::Admin, "GRANT ROLE wizard TO kim").is_err());
    assert!(run_as(&admin, Access::Admin, "GRANT ROLE reader TO nobody").is_err());

    let kim = Principal::User("kim".into());
    assert!(matches!(
        run_as(&kim, Access::Write, "CREATE USER x SET PASSWORD 'x'"),
        Err(Error::Forbidden(_))
    ));
    let me = run_as(&kim, Access::Write, "SHOW CURRENT USER").unwrap();
    assert_eq!(me.rows[0][0], ResultValue::String("kim".into()));
    assert!(matches!(
        run_as(&kim, Access::Write, "ALTER CURRENT USER SET PASSWORD FROM 'wrong' TO 'n'"),
        Err(Error::Forbidden(_))
    ));
    run_as(&kim, Access::Write, "ALTER CURRENT USER SET PASSWORD FROM $pw TO 'n'").unwrap();
    assert!(users.authenticate("kim", "n"));

    // API tokens: one's own, or anyone's for administrators.
    let made = run_as(&kim, Access::Write, "CREATE TOKEN laptop ACCESS WRITE EXPIRES IN 2 DAYS").unwrap();
    assert_eq!(made.columns.last().unwrap(), "token");
    let info = &users.tokens(Some("kim"))[0];
    assert_eq!((info.access, info.expires), (TokenAccess::Write, Some(info.created + 2 * 24 * 3_600_000)));
    let secret = made.rows[0].last().unwrap().as_str().unwrap().to_string();
    let token = users.authenticate_token(&secret).unwrap();
    run_as(&kim, Access::Write, "CREATE TOKEN mine FOR USER kim EXPIRES NEVER").unwrap();
    assert_eq!(users.tokens(Some("kim"))[1].expires, None);
    for refused in ["CREATE TOKEN x FOR USER root", "DROP TOKEN x FOR USER root", "CREATE TOKEN x FOR USER ghost"] {
        assert!(matches!(run_as(&kim, Access::Write, refused), Err(Error::Forbidden(_))), "{refused}");
    }
    run_as(&admin, Access::Admin, "CREATE TOKEN given FOR USER kim").unwrap();
    run_as(&admin, Access::Admin, "CREATE TOKEN own").unwrap();
    assert_eq!(run_as(&kim, Access::Write, "SHOW TOKENS").unwrap().rows.len(), 3);
    let shown = run_as(&admin, Access::Admin, "SHOW TOKENS").unwrap();
    assert_eq!(shown.rows.len(), 4);
    assert!(!format!("{shown:?}").contains(&secret[21..]));
    run_as(&kim, Access::Write, "DROP TOKEN given").unwrap();
    assert!(run_as(&kim, Access::Write, "DROP TOKEN given").is_err());
    assert_eq!(run_as(&kim, Access::Write, "DROP TOKEN given IF EXISTS").unwrap().stats.system_updates, 0);
    // The server token has no user of its own.
    assert!(run_as(&Principal::Token, Access::Admin, "CREATE TOKEN x").is_err());
    run_as(&Principal::Token, Access::Admin, "CREATE TOKEN x FOR USER kim").unwrap();
    // A token manages nothing, whatever access is claimed for it.
    for refused in [
        "CREATE TOKEN y",
        "CREATE TOKEN y FOR USER kim",
        "SHOW TOKENS",
        "DROP TOKEN mine",
        "ALTER CURRENT USER SET PASSWORD FROM 'n' TO 'm'",
        "SHOW USERS",
        "CREATE USER y SET PASSWORD 'y'",
        "GRANT ROLE admin TO kim",
    ] {
        assert!(matches!(run_as(&token, Access::Admin, refused), Err(Error::Forbidden(_))), "{refused}");
    }
    let me = run_as(&token, Access::Write, "SHOW CURRENT USER").unwrap();
    assert_eq!(me.rows[0][0], ResultValue::String("kim".into()));

    let all = run_as(&admin, Access::Admin, "SHOW USERS").unwrap();
    assert_eq!(all.rows.len(), 2);
    assert!(run_as(&admin, Access::Admin, "DROP USER root").is_err());
    assert_eq!(run_as(&admin, Access::Admin, "DROP USER nobody IF EXISTS").unwrap().stats.system_updates, 0);
    run_as(&admin, Access::Admin, "REVOKE ROLE editor FROM kim").unwrap();
    assert_eq!(users.access("kim"), Some(Access::Read));
    assert!(matches!(
        run_as(&Principal::Token, Access::Admin, "ALTER CURRENT USER SET PASSWORD FROM 'a' TO 'b'"),
        Err(Error::Runtime(_))
    ));
}

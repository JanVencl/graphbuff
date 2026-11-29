//! User accounts: names, password hashes and roles, kept in the system database
//! ([`Users::system`]).
//!
//! In the system database each account is a node
//! `(:User {name, password, roles, databaseRoles})` (`password` is the encoded hash,
//! `roles` a list of role names, `databaseRoles` a list of `role:database` strings), with
//! a uniqueness constraint on `name`. A `(:SystemInfo {version})` node
//! records the layout, so a newer layout is refused rather than misread. Every change
//! is one statement, so it is applied completely or not at all, and is synced to disk
//! before it takes effect.
//!
//! Passwords are stored as Argon2id hashes with a random 16-byte salt, in the PHC string
//! format (`$argon2id$v=19$m=65536,t=3,p=1$salt$hash`), so each hash carries its own
//! cost ([`HashParams::DEFAULT`] for new ones). A hash made with other parameters is
//! replaced at the user's next successful login. A successful login is remembered (as a
//! fast salted hash) until the password changes, so clients that open many connections
//! pay the slow hash once.
//!
//! Each user has a set of roles, held everywhere or (reader and editor) on one database
//! only; on each database, the strongest role the user holds there decides what they may
//! do:
//!
//! | Role | May |
//! |------|-----|
//! | `reader` | run queries that only read, `SHOW DATABASES`, `EXPLAIN` |
//! | `editor` | also write: `CREATE`, `MERGE`, `SET`, `DELETE`, indexes and constraints |
//! | `admin`  | also create and drop databases, and manage users |
//!
//! A user with no role may only connect, run `SHOW CURRENT USER` and change their own
//! password. Once there is an administrator, no change may leave none: dropping the last
//! one, revoking their role or replacing their account is refused.
//!
//! New passwords need at least [`MIN_PASSWORD_LENGTH`] characters and must differ from
//! the user name.
//!
//! A user may also have API tokens, for programs: `gbt_<id>_<secret>`, where the secret is
//! 256 random bits, stored as a SHA-256 hash (a random secret needs no slow hash). A token
//! may do what its user may, but only up to its own cap (reading, or also writing) and
//! only on its databases, if it names some; it never administers, nor manages tokens or
//! passwords. In the system database each token is a node
//! `(:ApiToken {id, hash, name, user, accountId, access, databases, created, expires,
//! lastUsed})`. It belongs to the account whose random `accountId` it has, not to whoever
//! has the name: a user who is dropped or replaced loses their tokens. Tokens are not
//! connected to the `User` nodes, so that versions without tokens can still delete those.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::{Arc, Condvar, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use graphbuff::{BoxedStore, Database, Error, QueryResult, QueryStats, Result, ResultValue, Temporal, Value};
use graphbuff::cypher::ast::{DbName, ExistingDatabase, Secret, TokenExpiry, UserCommand};

use crate::crypto::{self, Sha256};

mod accounts;
mod commands;
mod oauth;
mod password;
mod system;
#[cfg(test)]
mod tests;
mod tokens;

use password::*;
use system::*;
use tokens::*;

pub(crate) use commands::{bearer_name, resolve, run};

/// The cost of Argon2id password hashes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HashParams {
    /// Memory in KiB (at least 8 per lane).
    pub memory_kib: u32,
    /// Passes over the memory.
    pub passes: u32,
    /// Lanes (degree of parallelism).
    pub lanes: u32,
}

impl HashParams {
    /// 64 MiB, 3 passes, 1 lane: OWASP's advice for Argon2id. About 0.1 s per hash.
    pub const DEFAULT: HashParams = HashParams { memory_kib: 64 * 1024, passes: 3, lanes: 1 };

    /// The cheapest Argon2id allows; for tests only.
    pub const TESTING: HashParams = HashParams { memory_kib: 8, passes: 1, lanes: 1 };

    fn argon2(self, out_len: usize) -> Option<argon2::Argon2<'static>> {
        let params = argon2::Params::new(self.memory_kib, self.passes, self.lanes, Some(out_len)).ok()?;
        Some(argon2::Argon2::new(argon2::Algorithm::Argon2id, argon2::Version::V0x13, params))
    }
}

const SALT_BYTES: usize = 16;

/// The layout of the accounts in the system database that this version writes and reads.
const SYSTEM_VERSION: i64 = 1;

/// A role a user may hold. Stronger roles include what weaker ones may do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    Reader,
    Editor,
    Admin,
}

impl Role {
    pub const ALL: [Role; 3] = [Role::Reader, Role::Editor, Role::Admin];

    pub fn name(self) -> &'static str {
        match self {
            Role::Reader => "reader",
            Role::Editor => "editor",
            Role::Admin => "admin",
        }
    }

    /// Parses a role name (case-insensitive).
    pub fn parse(name: &str) -> Result<Role> {
        Role::ALL
            .into_iter()
            .find(|r| r.name().eq_ignore_ascii_case(name))
            .ok_or_else(|| Error::Runtime(format!("role `{name}` does not exist; the roles are reader, editor and admin")))
    }

    fn access(self) -> Access {
        match self {
            Role::Reader => Access::Read,
            Role::Editor => Access::Write,
            Role::Admin => Access::Admin,
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// What a client may do, from its strongest role.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Access {
    /// Connect, `SHOW CURRENT USER`, change one's own password.
    None,
    Read,
    Write,
    Admin,
}

const HASH_BYTES: usize = 32;

/// The fewest characters a new password may have (NIST SP 800-63B's minimum).
pub const MIN_PASSWORD_LENGTH: usize = 8;

/// How long an API token works unless it is made with another expiry.
pub const DEFAULT_TOKEN_LIFETIME: Duration = Duration::from_secs(90 * 24 * 3600);

/// The most API tokens one user may have.
pub const MAX_TOKENS: usize = 100;

/// How often the time a token was last used is saved, in milliseconds.
const SAVE_LAST_USED: i64 = 3_600_000;

const TOKEN_PREFIX: &str = "gbt_";

/// What an API token may do at most.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenAccess {
    Read,
    /// Also write data, indexes and constraints.
    Write,
}

impl TokenAccess {
    pub fn name(self) -> &'static str {
        match self {
            TokenAccess::Read => "read",
            TokenAccess::Write => "write",
        }
    }

    /// Parses `read` or `write` (case-insensitive).
    pub fn parse(name: &str) -> Result<TokenAccess> {
        [TokenAccess::Read, TokenAccess::Write]
            .into_iter()
            .find(|a| a.name().eq_ignore_ascii_case(name))
            .ok_or_else(|| Error::Runtime(format!("a token's access is read or write, not `{name}`")))
    }

    fn access(self) -> Access {
        match self {
            TokenAccess::Read => Access::Read,
            TokenAccess::Write => Access::Write,
        }
    }
}

/// An API token of a user, without its secret. Times are milliseconds since 1970.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenInfo {
    /// The public part: the token reads `gbt_<id>_<secret>`.
    pub id: String,
    pub name: String,
    pub user: String,
    pub access: TokenAccess,
    /// The databases it works on (lowercase); empty for every one.
    pub databases: BTreeSet<String>,
    pub created: i64,
    /// When it stops working, if ever.
    pub expires: Option<i64>,
    pub last_used: Option<i64>,
    /// The OAuth client it was issued to, for a token an OAuth login made (see
    /// [`Users::oauth_grant`]); such a token works only at its [`audience`](Self::audience).
    pub client: Option<String>,
    /// The URL of the MCP endpoint an OAuth token was issued for.
    pub audience: Option<String>,
}

fn now_millis() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

fn random_hex<const N: usize>() -> Result<String> {
    let bytes = crypto::secret_bytes::<N>().map_err(|e| Error::Storage(format!("no random numbers: {e}")))?;
    Ok(crypto::hex(&bytes))
}

#[derive(Clone)]
struct Account {
    /// A random id, given when the account gets its first API token.
    id: Option<String>,
    password: PasswordHash,
    /// Roles held on every database.
    roles: BTreeSet<Role>,
    /// Roles held on one database (by lowercase name) only.
    databases: BTreeMap<String, BTreeSet<Role>>,
}

/// The key of database `name` in [`Account::databases`].
fn db_key(name: &str) -> String {
    name.to_ascii_lowercase()
}

impl Account {
    fn is_admin(&self) -> bool {
        self.roles.contains(&Role::Admin)
    }

    /// What the account may do on every database.
    fn access(&self) -> Access {
        self.roles.iter().map(|r| r.access()).max().unwrap_or(Access::None)
    }

    /// What it may do on database `db`.
    fn access_on(&self, db: &str) -> Access {
        let here = self.databases.get(&db_key(db)).into_iter().flatten();
        self.roles.iter().chain(here).map(|r| r.access()).max().unwrap_or(Access::None)
    }

    /// The most it may do on some database.
    fn best_access(&self) -> Access {
        let all = self.roles.iter().chain(self.databases.values().flatten());
        all.map(|r| r.access()).max().unwrap_or(Access::None)
    }
}

/// What is saved.
#[derive(Clone, Default)]
struct Data {
    accounts: BTreeMap<String, Account>,
    /// API tokens by id. Each belongs to an account that exists.
    tokens: BTreeMap<String, ApiToken>,
    /// OAuth grants by family id. Each has its access token in `tokens`.
    grants: BTreeMap<String, Grant>,
}

impl Data {
    /// Drops the tokens whose account is gone or was replaced, the grants whose access
    /// token is gone (dropped with DROP TOKEN, or with its account), and the access tokens
    /// of grants that are gone.
    fn drop_orphans(&mut self) {
        let accounts = &self.accounts;
        self.tokens.retain(|_, t| {
            accounts.get(&t.info.user).and_then(|a| a.id.as_ref()).is_some_and(|id| *id == t.account)
        });
        let tokens = &self.tokens;
        self.grants.retain(|_, g| tokens.get(&g.token).is_some_and(|t| t.account == g.account));
        let live: BTreeSet<&str> = self.grants.values().map(|g| g.token.as_str()).collect();
        self.tokens.retain(|id, t| t.info.client.is_none() || live.contains(id.as_str()));
    }
}

/// What an OAuth login allowed a client: a family of refresh tokens, each replacing the
/// one before, and the access token (an API token) of the latest.
#[derive(Clone, PartialEq, Eq)]
struct Grant {
    /// The public part of its refresh tokens: they read `gbr_<family>_<secret>`.
    family: String,
    user: String,
    /// The [`Account::id`] it belongs to.
    account: String,
    client: String,
    access: TokenAccess,
    databases: BTreeSet<String>,
    audience: String,
    created: i64,
    /// The SHA-256 hash of the current refresh token.
    hash: [u8; 32],
    /// The hashes of the refresh tokens it replaced, newest first, at most
    /// [`MAX_USED_REFRESH`]: one of them used again ends the grant. Other wrong secrets
    /// do not, as the family is no secret.
    used: Vec<[u8; 32]>,
    /// When the current refresh token stops working.
    expires: i64,
    /// The id of the current access token.
    token: String,
}

/// How long an OAuth access token works.
pub const OAUTH_ACCESS_LIFETIME: Duration = Duration::from_secs(3600);
/// How long a refresh token works unless it is used (and replaced).
const REFRESH_LIFETIME: Duration = Duration::from_secs(30 * 24 * 3600);
const REFRESH_PREFIX: &str = "gbr_";
/// How many replaced refresh tokens of a grant are remembered, to notice their reuse.
const MAX_USED_REFRESH: usize = 64;

/// Why a refresh token does not work.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RefreshError {
    /// Not a refresh token of a grant (any more), or not of this client.
    Invalid,
    /// An earlier refresh token of the grant of `user`, used again: the grant is ended.
    Reused { user: String },
}

/// Tokens an OAuth login or refresh gives a client.
#[derive(Debug)]
pub(crate) struct Issued {
    pub access_token: String,
    pub refresh_token: String,
    /// Seconds the access token works.
    pub expires_in: u64,
    pub access: TokenAccess,
}

fn millis(d: Duration) -> i64 {
    i64::try_from(d.as_millis()).unwrap_or(i64::MAX)
}

#[derive(Default)]
struct State {
    data: Data,
    /// Users whose password was checked: their [`PasswordHash::quick`] hash.
    verified: HashMap<String, [u8; 32]>,
}

/// Where the accounts are kept.
enum Store {
    /// Nowhere: they live as long as the [`Users`].
    Memory,
    /// The system database.
    System(Arc<Database<BoxedStore>>),
}

/// A set of user accounts. Changes are saved (see [`Store`]) before they take effect.
pub struct Users {
    store: Store,
    params: HashParams,
    min_password_length: usize,
    state: RwLock<State>,
    /// Limits the password hashes computed at once (each takes the hash's memory).
    hashing: Gate,
    /// When each API token was last used, by id; saved now and then.
    used: Mutex<HashMap<String, i64>>,
}

impl fmt::Debug for Users {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let store = match &self.store {
            Store::Memory => "memory".to_string(),
            Store::System(_) => "system database".to_string(),
        };
        f.debug_struct("Users")
            .field("store", &store)
            .field("users", &self.read().data.accounts.keys().collect::<Vec<_>>())
            .finish()
    }
}

/// Checks a user name: 1 to 64 characters, letters, digits and `_ . @ -`.
pub fn check_name(name: &str) -> Result<()> {
    let ok = !name.is_empty()
        && name.len() <= 64
        && name.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '@' | '-'));
    if ok {
        Ok(())
    } else {
        Err(Error::Semantic(format!(
            "invalid user name `{name}`: use 1 to 64 letters, digits, '_', '.', '@' and '-'"
        )))
    }
}

fn no_user(name: &str) -> Error {
    Error::Runtime(format!("user `{name}` does not exist"))
}

impl Users {
    /// Accounts that live only as long as the server.
    pub fn in_memory() -> Users {
        Users {
            store: Store::Memory,
            params: HashParams::DEFAULT,
            min_password_length: MIN_PASSWORD_LENGTH,
            state: RwLock::default(),
            hashing: Gate::default(),
            used: Mutex::default(),
        }
    }

    /// Hashes new passwords with `params` instead of [`HashParams::DEFAULT`] (cheaper
    /// ones only for tests). Hashes made with other parameters are replaced at the next
    /// successful login.
    pub fn with_hash_params(mut self, params: HashParams) -> Users {
        self.params = params;
        self
    }

    /// Lets new passwords be shorter than [`MIN_PASSWORD_LENGTH`] (at least 1); for tests.
    pub fn with_min_password_length(mut self, min: usize) -> Users {
        self.min_password_length = min.max(1);
        self
    }

    /// Whether some user holds the admin role.
    pub fn has_admin(&self) -> bool {
        self.read().data.accounts.values().any(Account::is_admin)
    }

    /// Whether the accounts are kept in the system database.
    pub fn in_system_database(&self) -> bool {
        matches!(self.store, Store::System(_))
    }

    fn read(&self) -> RwLockReadGuard<'_, State> {
        self.state.read().unwrap_or_else(|e| e.into_inner())
    }

    fn write(&self) -> RwLockWriteGuard<'_, State> {
        self.state.write().unwrap_or_else(|e| e.into_inner())
    }

    pub fn is_empty(&self) -> bool {
        self.read().data.accounts.is_empty()
    }

    /// Every user with their roles, by name.
    pub fn list(&self) -> Vec<(String, Vec<Role>)> {
        self.read()
            .data
            .accounts
            .iter()
            .map(|(n, a)| (n.clone(), a.roles.iter().copied().collect()))
            .collect()
    }

    /// The roles of `name`, if the user exists.
    pub fn roles(&self, name: &str) -> Option<Vec<Role>> {
        self.read().data.accounts.get(name).map(|a| a.roles.iter().copied().collect())
    }

    /// The roles `name` holds on database `db` only, by database, if the user exists.
    pub fn database_roles(&self, name: &str) -> Option<BTreeMap<String, Vec<Role>>> {
        let st = self.read();
        let a = st.data.accounts.get(name)?;
        Some(a.databases.iter().map(|(db, r)| (db.clone(), r.iter().copied().collect())).collect())
    }

    /// What `name` may do everywhere (its roles held on every database); `None` if there
    /// is no such user (any more).
    pub(crate) fn access(&self, name: &str) -> Option<Access> {
        let st = self.read();
        let account = st.data.accounts.get(name)?;
        Some(account.access())
    }

    /// What `name` may do on database `db`: its strongest role held everywhere or there.
    pub(crate) fn access_on(&self, name: &str, db: &str) -> Option<Access> {
        let st = self.read();
        let account = st.data.accounts.get(name)?;
        Some(account.access_on(db))
    }

    /// The most `name` may do on some database.
    pub(crate) fn best_access(&self, name: &str) -> Option<Access> {
        let st = self.read();
        let account = st.data.accounts.get(name)?;
        Some(account.best_access())
    }

    /// Applies `change` to a copy of the accounts and tokens, drops the tokens of accounts
    /// that are gone, saves the copy, then makes it current. Returns what `change`
    /// returned.
    fn change<T>(&self, change: impl FnOnce(&mut Data) -> Result<T>) -> Result<T> {
        let mut st = self.write();
        let mut data = st.data.clone();
        let out = change(&mut data)?;
        data.drop_orphans();
        let has_admin = |d: &Data| d.accounts.values().any(Account::is_admin);
        if has_admin(&st.data) && !has_admin(&data) {
            return Err(Error::Constraint(
                "this would leave no administrator; give another user the admin role first".into(),
            ));
        }
        match &self.store {
            Store::Memory => {}
            Store::System(db) => save_system(db, &st.data, &data)?,
        }
        let State { data: old, verified } = &mut *st;
        verified.retain(|name, _| {
            matches!((old.accounts.get(name), data.accounts.get(name)), (Some(a), Some(b)) if a.password == b.password)
        });
        st.data = data;
        Ok(out)
    }
}

// ---- Cypher user commands -----------------------------------------------------------------

/// Who sent a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Principal {
    /// Authentication is off: anyone may do anything.
    Open,
    /// The server token: an administrator that is not a user account.
    Token,
    User(String),
    /// An API token of `user`.
    ApiToken { user: String, id: String },
}

impl Principal {
    /// The name in logs: a user's, with the id of the API token they used; `token` for the
    /// server token, and nothing without authentication.
    pub(crate) fn label(&self) -> String {
        match self {
            Principal::Open => String::new(),
            Principal::Token => "token".into(),
            Principal::User(name) => name.clone(),
            Principal::ApiToken { user, id } => format!("{user}[{TOKEN_PREFIX}{id}]"),
        }
    }
}

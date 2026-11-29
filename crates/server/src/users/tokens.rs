//! API tokens: their ids, records and access, and creating, listing and dropping them.

use super::*;

impl TokenInfo {
    pub(super) fn expired(&self, now: i64) -> bool {
        self.expires.is_some_and(|e| e <= now)
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct ApiToken {
    pub(super) info: TokenInfo,
    /// The SHA-256 hash of the whole token.
    pub(super) hash: [u8; 32],
    /// The [`Account::id`] it belongs to.
    pub(super) account: String,
}

/// The id of a well-formed API token (whether it exists or not); `None` for other text.
/// The id is not secret.
pub(crate) fn token_id(token: &str) -> Option<&str> {
    let (id, secret) = token.strip_prefix(TOKEN_PREFIX)?.split_once('_')?;
    crypto::unhex::<8>(id)?;
    crypto::unhex::<32>(secret)?;
    Some(id)
}

pub(super) fn check_token_name(name: &str) -> Result<()> {
    check_name(name).map_err(|_| {
        Error::Semantic(format!("invalid token name `{name}`: use 1 to 64 letters, digits, '_', '.', '@' and '-'"))
    })
}

impl Users {
    /// Who the API token `token` belongs to: its principal, also if it has expired (it
    /// may then do nothing, see [`Users::token_access`]), or `None` if there is no such
    /// token.
    pub(crate) fn authenticate_token(&self, token: &str) -> Option<Principal> {
        let id = token_id(token)?;
        let now = now_millis();
        let (who, saved) = {
            let st = self.read();
            let t = st.data.tokens.get(id)?;
            if !crypto::same_bytes(&crypto::sha256(token.as_bytes()), &t.hash) {
                return None;
            }
            let who = Principal::ApiToken { user: t.info.user.clone(), id: id.to_string() };
            if t.info.expired(now) {
                return Some(who);
            }
            (who, t.info.last_used)
        };
        self.used.lock().unwrap_or_else(|e| e.into_inner()).insert(id.to_string(), now);
        if saved.is_none_or(|s| now - s >= SAVE_LAST_USED) {
            // Only for information: a login does not fail because this could not be saved.
            let _ = self.change(|d| {
                if let Some(t) = d.tokens.get_mut(id) {
                    t.info.last_used = Some(now);
                }
                Ok(())
            });
        }
        Some(who)
    }

    /// The endpoint an OAuth access token works at; `None` for other tokens (and for no
    /// such token).
    pub(crate) fn token_audience(&self, id: &str) -> Option<String> {
        self.read().data.tokens.get(id).and_then(|t| t.info.audience.clone())
    }
}

impl Users {
    /// What `pick` says of a token that has not expired and its account: `None` for no
    /// such token (any more).
    pub(super) fn token<T>(&self, id: &str, pick: impl FnOnce(&TokenInfo, &Account) -> T) -> Option<T> {
        let st = self.read();
        let t = st.data.tokens.get(id).filter(|t| !t.info.expired(now_millis()))?;
        let account = st.data.accounts.get(&t.info.user)?;
        Some(pick(&t.info, account))
    }

    /// What API token `id` may do everywhere: nothing if it is limited to some databases.
    pub(crate) fn token_access(&self, id: &str) -> Option<Access> {
        self.token(id, |t, account| match t.databases.is_empty() {
            true => account.access().min(t.access.access()),
            false => Access::None,
        })
    }

    /// What API token `id` may do on database `db`.
    pub(crate) fn token_access_on(&self, id: &str, db: &str) -> Option<Access> {
        self.token(id, |t, account| match t.databases.is_empty() || t.databases.contains(&db_key(db)) {
            true => account.access_on(db).min(t.access.access()),
            false => Access::None,
        })
    }

    /// The most API token `id` may do on some database.
    pub(crate) fn token_best_access(&self, id: &str) -> Option<Access> {
        self.token(id, |t, account| {
            let most = match t.databases.is_empty() {
                true => account.best_access(),
                false => t.databases.iter().map(|db| account.access_on(db)).max().unwrap_or(Access::None),
            };
            most.min(t.access.access())
        })
    }

    /// Makes an API token of `user` and returns it: the only time its secret is known.
    /// It may do what `user` may, up to `access`, on `databases` (every one if empty), for
    /// `lifetime` (`None`: until it is dropped).
    pub fn create_token(
        &self,
        user: &str,
        name: &str,
        access: TokenAccess,
        databases: &[String],
        lifetime: Option<Duration>,
    ) -> Result<(String, TokenInfo)> {
        check_token_name(name)?;
        let id = random_hex::<8>()?;
        let token = format!("{TOKEN_PREFIX}{id}_{}", random_hex::<32>()?);
        let new_account = random_hex::<16>()?;
        let created = now_millis();
        let info = TokenInfo {
            id: id.clone(),
            name: name.to_string(),
            user: user.to_string(),
            access,
            databases: databases.iter().map(|d| db_key(d)).collect(),
            created,
            expires: lifetime.map(|l| created.saturating_add(i64::try_from(l.as_millis()).unwrap_or(i64::MAX))),
            last_used: None,
            client: None,
            audience: None,
        };
        let hash = crypto::sha256(token.as_bytes());
        self.change(|d| {
            let account = d.accounts.get_mut(user).ok_or_else(|| no_user(user))?;
            let of_user = || d.tokens.values().filter(|t| t.info.user == user);
            if of_user().any(|t| t.info.name == name) {
                return Err(Error::Runtime(format!("user `{user}` already has a token `{name}`")));
            }
            if of_user().count() >= MAX_TOKENS {
                return Err(Error::Runtime(format!("user `{user}` already has {MAX_TOKENS} tokens; drop some first")));
            }
            let account = account.id.get_or_insert(new_account).clone();
            d.tokens.insert(id, ApiToken { info: info.clone(), hash, account });
            Ok(())
        })?;
        Ok((token, info))
    }

    /// The API tokens of `user` (`None`: of every user), by user and name.
    pub fn tokens(&self, user: Option<&str>) -> Vec<TokenInfo> {
        let mut list: Vec<TokenInfo> = {
            let st = self.read();
            let wanted = st.data.tokens.values().filter(|t| user.is_none_or(|u| t.info.user == u));
            wanted.map(|t| t.info.clone()).collect()
        };
        let used = self.used.lock().unwrap_or_else(|e| e.into_inner());
        for t in &mut list {
            t.last_used = t.last_used.max(used.get(&t.id).copied());
        }
        list.sort_by(|a, b| (&a.user, &a.name).cmp(&(&b.user, &b.name)));
        list
    }

    /// Removes the API token `name` of `user`; returns whether there was one.
    pub fn drop_token(&self, user: &str, name: &str) -> Result<bool> {
        let id = {
            let st = self.read();
            if !st.data.accounts.contains_key(user) {
                return Err(no_user(user));
            }
            match st.data.tokens.values().find(|t| t.info.user == user && t.info.name == name) {
                Some(t) => t.info.id.clone(),
                None => return Ok(false),
            }
        };
        self.change(|d| Ok(d.tokens.remove(&id).is_some()))
    }
}

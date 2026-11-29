//! OAuth grants: access and refresh tokens, refreshing, ending and revoking them.

use super::*;

/// A new OAuth access token of `user` for grant `family`: its text, and its record (the
/// account id is filled in by the caller).
pub(super) fn new_access(
    user: &str,
    family: &str,
    client: &str,
    access: TokenAccess,
    databases: BTreeSet<String>,
    audience: &str,
    now: i64,
) -> Result<(String, ApiToken)> {
    let id = random_hex::<8>()?;
    let token = format!("{TOKEN_PREFIX}{id}_{}", random_hex::<32>()?);
    let info = TokenInfo {
        id,
        name: format!("oauth-{family}"),
        user: user.to_string(),
        access,
        databases,
        created: now,
        expires: Some(now.saturating_add(millis(OAUTH_ACCESS_LIFETIME))),
        last_used: None,
        client: Some(client.to_string()),
        audience: Some(audience.to_string()),
    };
    let hash = crypto::sha256(token.as_bytes());
    Ok((token, ApiToken { info, hash, account: String::new() }))
}

impl Users {
    /// Lets OAuth `client` act as `user`, up to `access` on `databases` (every one if
    /// empty), at the MCP endpoint `audience`: an access token for an hour and a refresh
    /// token, which [`oauth_refresh`](Self::oauth_refresh) replaces. The grant ends at the latest after
    /// [`DEFAULT_TOKEN_LIFETIME`], and with DROP TOKEN of its access token.
    pub(crate) fn oauth_grant(
        &self,
        user: &str,
        client: &str,
        access: TokenAccess,
        databases: &[String],
        audience: &str,
    ) -> Result<Issued> {
        let family = random_hex::<8>()?;
        let now = now_millis();
        let (access_token, token) = new_access(user, &family, client, access, databases.iter().map(|d| db_key(d)).collect(), audience, now)?;
        let refresh_token = format!("{REFRESH_PREFIX}{family}_{}", random_hex::<32>()?);
        let new_account = random_hex::<16>()?;
        self.change(|d| {
            let account = d.accounts.get_mut(user).ok_or_else(|| no_user(user))?;
            let account = account.id.get_or_insert(new_account).clone();
            // Expired grants of the user go first, so that they do not count.
            let gone: Vec<String> =
                d.grants.values().filter(|g| g.user == user && g.expires <= now).map(|g| g.family.clone()).collect();
            for f in gone {
                d.grants.remove(&f);
            }
            d.drop_orphans();
            if d.tokens.values().filter(|t| t.info.user == user).count() >= MAX_TOKENS {
                return Err(Error::Runtime(format!("user `{user}` already has {MAX_TOKENS} tokens; drop some first")));
            }
            let grant = Grant {
                family: family.clone(),
                user: user.to_string(),
                account: account.clone(),
                client: client.to_string(),
                access,
                databases: token.info.databases.clone(),
                audience: audience.to_string(),
                created: now,
                hash: crypto::sha256(refresh_token.as_bytes()),
                used: Vec::new(),
                expires: now.saturating_add(millis(REFRESH_LIFETIME)).min(now.saturating_add(millis(DEFAULT_TOKEN_LIFETIME))),
                token: token.info.id.clone(),
            };
            d.tokens.insert(token.info.id.clone(), ApiToken { account, ..token });
            d.grants.insert(family.clone(), grant);
            Ok(())
        })?;
        Ok(Issued { access_token, refresh_token, expires_in: OAUTH_ACCESS_LIFETIME.as_secs(), access })
    }

    /// Replaces refresh token `refresh` of `client` with a new one, and its grant's
    /// access token with a new one. A refresh token used a second time ends its grant
    /// (it may have been stolen).
    pub(crate) fn oauth_refresh(&self, refresh: &str, client: &str) -> std::result::Result<Issued, RefreshError> {
        let parts = refresh.strip_prefix(REFRESH_PREFIX).and_then(|t| t.split_once('_'));
        let Some((family, _)) = parts.filter(|(f, s)| crypto::unhex::<8>(f).is_some() && crypto::unhex::<32>(s).is_some())
        else {
            return Err(RefreshError::Invalid);
        };
        let now = now_millis();
        let next = format!("{REFRESH_PREFIX}{family}_{}", random_hex::<32>().map_err(|_| RefreshError::Invalid)?);
        let hash = crypto::sha256(refresh.as_bytes());
        let mut issued = Err(RefreshError::Invalid);
        let _ = self.change(|d| {
            let Some(g) = d.grants.get(family).cloned() else { return Ok(()) };
            if g.client != client {
                return Ok(());
            }
            if !crypto::same_bytes(&hash, &g.hash) {
                // An earlier refresh token again: it may have been stolen, the grant ends.
                // Any other secret is a guess, which leaves the grant alone.
                if g.used.iter().any(|h| crypto::same_bytes(h, &hash)) {
                    if g.expires > now {
                        issued = Err(RefreshError::Reused { user: g.user.clone() });
                    }
                    d.grants.remove(family);
                }
                return Ok(());
            }
            if g.expires <= now {
                d.grants.remove(family);
                return Ok(());
            }
            let (access_token, token) =
                new_access(&g.user, family, &g.client, g.access, g.databases.clone(), &g.audience, now)?;
            d.tokens.remove(&g.token);
            let end = g.created.saturating_add(millis(DEFAULT_TOKEN_LIFETIME));
            let used = std::iter::once(g.hash).chain(g.used.iter().copied()).take(MAX_USED_REFRESH).collect();
            let grant = Grant {
                hash: crypto::sha256(next.as_bytes()),
                used,
                expires: now.saturating_add(millis(REFRESH_LIFETIME)).min(end),
                token: token.info.id.clone(),
                ..g.clone()
            };
            if grant.expires <= now {
                d.grants.remove(family);
                return Ok(());
            }
            d.tokens.insert(token.info.id.clone(), ApiToken { account: g.account.clone(), ..token });
            d.grants.insert(family.to_string(), grant);
            issued = Ok(Issued {
                access_token,
                refresh_token: next.clone(),
                expires_in: OAUTH_ACCESS_LIFETIME.as_secs(),
                access: g.access,
            });
            Ok(())
        });
        issued
    }

    /// Ends the OAuth grant that `refresh` (a refresh token this server issued, perhaps
    /// replaced since) belongs to.
    pub(crate) fn oauth_end(&self, refresh: &str) {
        let Some((family, _)) = refresh.strip_prefix(REFRESH_PREFIX).and_then(|t| t.split_once('_')) else { return };
        let _ = self.change(|d| {
            d.grants.remove(family);
            Ok(())
        });
    }

    /// Ends the OAuth grant of `token` (its access or refresh token): the user and client
    /// of the grant ended. Other tokens, and tokens that do not work, are left alone.
    pub(crate) fn oauth_revoke(&self, token: &str) -> Option<(String, String)> {
        let hash = crypto::sha256(token.as_bytes());
        let mut ended = None;
        let _ = self.change(|d| {
            let family = if let Some((family, _)) = token.strip_prefix(REFRESH_PREFIX).and_then(|t| t.split_once('_')) {
                d.grants.get(family).filter(|g| crypto::same_bytes(&g.hash, &hash)).map(|g| g.family.clone())
            } else if let Some(id) = token_id(token) {
                d.tokens
                    .get(id)
                    .filter(|t| t.info.client.is_some() && crypto::same_bytes(&t.hash, &hash))
                    .and_then(|_| d.grants.values().find(|g| g.token == id))
                    .map(|g| g.family.clone())
            } else {
                None
            };
            if let Some(g) = family.and_then(|f| d.grants.remove(&f)) {
                ended = Some((g.user, g.client));
            }
            Ok(())
        });
        ended
    }
}

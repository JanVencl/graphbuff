//! Changing accounts: creating, renaming and dropping users, passwords and roles.

use super::*;

impl Users {
    /// Creates a user, or replaces an existing one when `replace` is set. Returns
    /// whether anything changed.
    pub fn create(&self, name: &str, password: &str, roles: &[Role], existing: ExistingDatabase) -> Result<bool> {
        check_name(name)?;
        check_password(name, password, self.min_password_length)?;
        if existing == ExistingDatabase::Keep && self.read().data.accounts.contains_key(name) {
            return Ok(false);
        }
        let password = PasswordHash::new(password, self.params);
        self.change(|Data { accounts, .. }| {
            if accounts.contains_key(name) {
                match existing {
                    ExistingDatabase::Fail => return Err(Error::Runtime(format!("user `{name}` already exists"))),
                    ExistingDatabase::Keep => return Ok(false),
                    ExistingDatabase::Replace => {}
                }
            }
            let roles = roles.iter().copied().collect();
            accounts.insert(name.to_string(), Account { id: None, password, roles, databases: BTreeMap::new() });
            Ok(true)
        })
    }

    /// Sets `name`'s password.
    pub fn set_password(&self, name: &str, password: &str) -> Result<()> {
        check_password(name, password, self.min_password_length)?;
        if !self.read().data.accounts.contains_key(name) {
            return Err(no_user(name));
        }
        let password = PasswordHash::new(password, self.params);
        self.change(|Data { accounts, .. }| {
            accounts.get_mut(name).ok_or_else(|| no_user(name))?.password = password;
            Ok(())
        })
    }

    /// Gives `role` to `name`; returns whether the user lacked it.
    pub fn grant(&self, name: &str, role: Role) -> Result<bool> {
        self.change(|d| Ok(d.accounts.get_mut(name).ok_or_else(|| no_user(name))?.roles.insert(role)))
    }

    /// Takes `role` from `name`; returns whether the user had it.
    pub fn revoke(&self, name: &str, role: Role) -> Result<bool> {
        self.change(|d| Ok(d.accounts.get_mut(name).ok_or_else(|| no_user(name))?.roles.remove(&role)))
    }

    /// Gives `role` (reader or editor) to `name` on database `db` only; returns whether
    /// the user lacked it there.
    pub fn grant_on(&self, name: &str, db: &str, role: Role) -> Result<bool> {
        if role == Role::Admin {
            return Err(Error::Semantic(
                "the admin role is held on every database; grant it without ON DATABASE".into(),
            ));
        }
        self.change(|Data { accounts, .. }| {
            let a = accounts.get_mut(name).ok_or_else(|| no_user(name))?;
            Ok(a.databases.entry(db_key(db)).or_default().insert(role))
        })
    }

    /// Takes `role` from `name` on database `db`; returns whether the user had it there.
    pub fn revoke_on(&self, name: &str, db: &str, role: Role) -> Result<bool> {
        self.change(|Data { accounts, .. }| {
            let a = accounts.get_mut(name).ok_or_else(|| no_user(name))?;
            let key = db_key(db);
            let Some(roles) = a.databases.get_mut(&key) else { return Ok(false) };
            let had = roles.remove(&role);
            if roles.is_empty() {
                a.databases.remove(&key);
            }
            Ok(had)
        })
    }

    /// Removes a user, with their API tokens; returns whether there was one.
    pub fn drop_user(&self, name: &str) -> Result<bool> {
        if !self.read().data.accounts.contains_key(name) {
            return Ok(false);
        }
        self.change(|d| Ok(d.accounts.remove(name).is_some()))
    }

    /// Renames a user, who keeps their API tokens and OAuth grants; returns whether there
    /// was one to rename.
    pub fn rename(&self, from: &str, to: &str) -> Result<bool> {
        check_name(to)?;
        self.change(|Data { accounts, tokens, grants }| {
            if !accounts.contains_key(from) {
                return Ok(false);
            }
            if accounts.contains_key(to) {
                return Err(Error::Runtime(format!("user `{to}` already exists")));
            }
            let account = accounts.remove(from).expect("checked");
            accounts.insert(to.to_string(), account);
            for t in tokens.values_mut().filter(|t| t.info.user == from) {
                t.info.user = to.to_string();
            }
            for g in grants.values_mut().filter(|g| g.user == from) {
                g.user = to.to_string();
            }
            Ok(true)
        })
    }
}

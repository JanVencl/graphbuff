//! Password hashes (Argon2id), the limit on hashes computed at once, and logins with a password.

use super::*;

/// An Argon2id password hash.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct PasswordHash {
    pub(super) params: HashParams,
    pub(super) salt: Vec<u8>,
    pub(super) hash: Vec<u8>,
}

impl PasswordHash {
    pub(super) fn new(password: &str, params: HashParams) -> Self {
        let salt = crypto::random_bytes()[..SALT_BYTES].to_vec();
        let mut hash = vec![0u8; HASH_BYTES];
        params
            .argon2(HASH_BYTES)
            .expect("valid hash parameters")
            .hash_password_into(password.as_bytes(), &salt, &mut hash)
            .expect("a 16-byte salt and a 32-byte hash are valid");
        PasswordHash { params, salt, hash }
    }

    pub(super) fn matches(&self, password: &str) -> bool {
        let mut out = vec![0u8; self.hash.len()];
        let Some(argon2) = self.params.argon2(self.hash.len()) else {
            return false;
        };
        argon2.hash_password_into(password.as_bytes(), &self.salt, &mut out).is_ok()
            && crypto::same_bytes(&out, &self.hash)
    }

    /// A fast salted hash of `password`, for the cache of verified logins.
    pub(super) fn quick(&self, password: &str) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(&self.salt);
        h.update(&self.hash);
        h.update(password.as_bytes());
        h.finish()
    }

    /// The PHC string: `$argon2id$v=19$m=…,t=…,p=…$salt$hash` (unpadded base64).
    pub(super) fn encode(&self) -> String {
        let HashParams { memory_kib, passes, lanes } = self.params;
        format!(
            "$argon2id$v=19$m={memory_kib},t={passes},p={lanes}${}${}",
            crypto::base64_encode(&self.salt),
            crypto::base64_encode(&self.hash)
        )
    }

    pub(super) fn decode(s: &str) -> Option<Self> {
        let mut parts = s.split('$');
        let (Some(""), Some("argon2id"), Some("v=19"), Some(params), Some(salt), Some(hash), None) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            return None;
        };
        let mut values = params.split(',').map(|kv| kv.split_once('='));
        let (Some(Some(("m", m))), Some(Some(("t", t))), Some(Some(("p", p))), None) =
            (values.next(), values.next(), values.next(), values.next())
        else {
            return None;
        };
        let params = HashParams { memory_kib: m.parse().ok()?, passes: t.parse().ok()?, lanes: p.parse().ok()? };
        let (salt, hash) = (crypto::base64_decode(salt)?, crypto::base64_decode(hash)?);
        // Only what Argon2id accepts: salts of 8 bytes or more, hashes of 4 or more.
        if salt.len() < 8 || hash.len() < 4 || params.argon2(hash.len()).is_none() {
            return None;
        }
        // The canonical form only, so a stored hash always reads back the same.
        let hash = PasswordHash { params, salt, hash };
        (hash.encode() == s).then_some(hash)
    }
}

/// A counting semaphore: at most `max` holders at once, the others wait.
pub(super) struct Gate {
    pub(super) held: Mutex<usize>,
    pub(super) freed: Condvar,
    pub(super) max: usize,
}

impl Default for Gate {
    /// One holder per CPU (at least two).
    fn default() -> Gate {
        let max = std::thread::available_parallelism().map_or(2, |n| n.get().max(2));
        Gate { held: Mutex::new(0), freed: Condvar::new(), max }
    }
}

impl Gate {
    /// Runs `f` once fewer than `max` others are running.
    pub(super) fn run<T>(&self, f: impl FnOnce() -> T) -> T {
        struct Release<'a>(&'a Gate);
        impl Drop for Release<'_> {
            fn drop(&mut self) {
                *self.0.held.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
                self.0.freed.notify_one();
            }
        }
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        while *held >= self.max {
            held = self.freed.wait(held).unwrap_or_else(|e| e.into_inner());
        }
        *held += 1;
        drop(held);
        let _release = Release(self);
        f()
    }
}

/// Checks a new password for `name`.
pub(super) fn check_password(name: &str, password: &str, min_length: usize) -> Result<()> {
    if password.is_empty() {
        return Err(Error::Semantic("a password cannot be empty".into()));
    }
    if password.chars().count() < min_length {
        return Err(Error::Semantic(format!("a password needs at least {min_length} characters")));
    }
    if password == name {
        return Err(Error::Semantic("the password must differ from the user name".into()));
    }
    Ok(())
}

impl Users {
    /// Whether `password` is `name`'s password. A hash made with parameters other than
    /// this set's is replaced by a new one (best effort).
    pub fn authenticate(&self, name: &str, password: &str) -> bool {
        let stored = {
            let st = self.read();
            let Some(account) = st.data.accounts.get(name) else {
                return false;
            };
            if let Some(quick) = st.verified.get(name) {
                return crypto::same_bytes(quick, &account.password.quick(password));
            }
            account.password.clone()
        };
        // The slow hashes run without the lock, a few at a time: each takes the hash's
        // memory (64 MiB by default), and logins must not exhaust it.
        if !self.hashing.run(|| stored.matches(password)) {
            return false;
        }
        let mut current = stored.clone();
        if stored.params != self.params {
            let new = self.hashing.run(|| PasswordHash::new(password, self.params));
            let upgraded = self.change(|d| match d.accounts.get_mut(name) {
                // Only if the password did not change meanwhile.
                Some(a) if a.password == stored => {
                    a.password = new.clone();
                    Ok(true)
                }
                _ => Ok(false),
            });
            if let Ok(true) = upgraded {
                current = new;
            }
        }
        let mut st = self.write();
        // Remember it only if the password did not change meanwhile.
        if st.data.accounts.get(name).is_some_and(|a| a.password == current) {
            st.verified.insert(name.to_string(), current.quick(password));
        }
        true
    }
}

//! Statements: `EXPLAIN`/`PROFILE`, `USE`, database, alias, transaction, `SHOW` and user commands.

use super::*;

impl Parser<'_> {
    pub(super) fn parse_statement(&mut self) -> Result<Statement> {
        let mode = if self.eat_kw("EXPLAIN") {
            QueryMode::Explain
        } else if self.eat_kw("PROFILE") {
            QueryMode::Profile
        } else {
            QueryMode::Run
        };
        let mut stmt = self.parse_plain_statement()?;
        if mode != QueryMode::Run {
            match &mut stmt {
                Statement::Query { query, .. } => query.mode = mode,
                _ => {
                    return Err(Error::Syntax {
                        message: format!(
                            "{} only applies to graph queries",
                            if mode == QueryMode::Explain { "EXPLAIN" } else { "PROFILE" }
                        ),
                        offset: 0,
                    });
                }
            }
        }
        Ok(stmt)
    }

    pub(super) fn parse_plain_statement(&mut self) -> Result<Statement> {
        if (self.is_kw("SHOW") || self.is_kw("TERMINATE"))
            && (self.kw_at(1, "TRANSACTIONS") || self.kw_at(1, "TRANSACTION"))
        {
            let terminate = self.is_kw("TERMINATE");
            self.pos += 2;
            return self.parse_transaction_command(terminate);
        }
        if (self.is_kw("SHOW") || self.is_kw("TERMINATE"))
            && (self.kw_at(1, "CONNECTIONS") || self.kw_at(1, "CONNECTION"))
        {
            let terminate = self.is_kw("TERMINATE");
            self.pos += 2;
            return self.parse_connection_command(terminate);
        }
        if self.is_kw("SHOW") && (self.kw_at(1, "LOCKS") || self.kw_at(1, "LOCK")) {
            self.pos += 2;
            let (databases, tail) = self.parse_show_names_and_tail("SHOW LOCKS")?;
            return Ok(Statement::Locks(Box::new(LocksCommand { databases, tail })));
        }
        if self.is_kw("SHOW") && (self.kw_at(1, "SETTINGS") || self.kw_at(1, "SETTING")) {
            self.pos += 2;
            let (names, tail) = self.parse_show_names_and_tail("SHOW SETTINGS")?;
            return Ok(Statement::Settings(Box::new(SettingsCommand { names, tail })));
        }
        if let Some(cmd) = self.parse_user_command()? {
            return Ok(Statement::User(cmd));
        }
        if self.is_kw("CREATE") && (self.kw_at(1, "ALIAS") || (self.kw_at(1, "OR") && self.kw_at(3, "ALIAS"))) {
            self.advance();
            return self.parse_create_alias();
        }
        if self.is_kw("CREATE") && (self.kw_at(1, "DATABASE") || self.kw_at(1, "OR")) {
            self.advance();
            return self.parse_create_database();
        }
        if self.is_kw("DROP") && self.kw_at(1, "DATABASE") {
            self.advance();
            self.advance();
            return self.parse_drop_database();
        }
        if self.is_kw("ALTER") && self.kw_at(1, "DATABASE") {
            self.pos += 2;
            return self.parse_alter_database();
        }
        if self.is_kw("ALTER") && self.kw_at(1, "ALIAS") {
            self.pos += 2;
            let alias = self.db_name()?;
            let if_exists = self.eat_kw("IF") && {
                self.expect_kw("EXISTS")?;
                true
            };
            self.expect_kw("SET")?;
            self.expect_kw("DATABASE")?;
            if !self.eat_kw("TARGET") {
                return Err(Error::Unsupported(format!(
                    "ALTER ALIAS … SET DATABASE {} is not supported: only TARGET",
                    self.describe()
                )));
            }
            let target = self.db_name()?;
            self.alias_extras()?;
            self.end_of_statement()?;
            return Ok(Statement::Database(DatabaseCommand::AlterAlias { alias, if_exists, target }));
        }
        if self.is_kw("DROP") && self.kw_at(1, "ALIAS") {
            self.pos += 2;
            let alias = self.db_name()?;
            let if_exists = self.eat_kw("IF") && {
                self.expect_kw("EXISTS")?;
                true
            };
            self.expect_kw("FOR")?;
            self.expect_kw("DATABASE")?;
            self.end_of_statement()?;
            return Ok(Statement::Database(DatabaseCommand::DropAlias { alias, if_exists }));
        }
        if self.is_kw("SHOW") && (self.kw_at(1, "ALIASES") || self.kw_at(1, "ALIAS")) {
            self.pos += 2;
            let name = if self.is_kw("FOR") { None } else { Some(self.db_name()?) };
            self.expect_kw("FOR")?;
            if !self.eat_kw("DATABASES") {
                self.expect_kw("DATABASE")?;
            }
            if self.is_kw("YIELD") || self.is_kw("WHERE") {
                return Err(Error::Unsupported("SHOW ALIASES … YIELD / WHERE is not supported".into()));
            }
            self.end_of_statement()?;
            return Ok(Statement::Database(DatabaseCommand::ShowAliases(name)));
        }
        if self.is_kw("SHOW") {
            if self.kw_at(1, "DEFAULT") && self.kw_at(2, "DATABASE") {
                self.pos += 3;
                self.end_of_statement()?;
                return Ok(Statement::Database(DatabaseCommand::Show(
                    ShowDatabases::Default,
                )));
            }
            if self.kw_at(1, "DATABASES") || self.kw_at(1, "DATABASE") {
                self.pos += 2;
                let target = if matches!(self.peek(), Tok::Eof | Tok::Semicolon) {
                    ShowDatabases::All
                } else {
                    ShowDatabases::Named(self.db_name()?)
                };
                self.end_of_statement()?;
                return Ok(Statement::Database(DatabaseCommand::Show(target)));
            }
        }
        if self.eat_kw("USE") {
            let name = self.db_name()?;
            let alone = match self.peek() {
                Tok::Eof => true,
                Tok::Semicolon => *self.peek_at(1) == Tok::Eof,
                _ => false,
            };
            if alone {
                self.end_of_statement()?;
                return Ok(Statement::Use(name));
            }
            let query = self.parse_query()?;
            return Ok(Statement::Query {
                use_db: Some(name),
                query,
            });
        }
        Ok(Statement::Query {
            use_db: None,
            query: self.parse_query()?,
        })
    }

    /// An optional `;`, then the end of the input.
    pub(super) fn end_of_statement(&mut self) -> Result<()> {
        self.eat(&Tok::Semicolon);
        if *self.peek() != Tok::Eof {
            return self.err(format!("unexpected {}", self.describe()));
        }
        Ok(())
    }

    /// A database name: `name`, `name.with.dots`, `` `any-name` `` or `$param`.
    pub(super) fn db_name(&mut self) -> Result<DbName> {
        if let Tok::Param(p) = self.peek().clone() {
            self.advance();
            return Ok(DbName::Param(p));
        }
        let mut name = self.ident()?;
        while *self.peek() == Tok::Dot && matches!(self.peek_at(1), Tok::Ident(_)) {
            self.advance();
            name.push('.');
            name.push_str(&self.ident()?);
        }
        Ok(DbName::Name(name))
    }

    /// Optional `WAIT [n [SEC | SECOND | SECONDS]]` or `NOWAIT`. Commands always finish
    /// before returning, so both are accepted and ignored.
    pub(super) fn skip_wait(&mut self) {
        if self.eat_kw("NOWAIT") || !self.eat_kw("WAIT") {
            return;
        }
        if matches!(self.peek(), Tok::Int(_)) {
            self.advance();
            let _ = self.eat_kw("SEC") || self.eat_kw("SECOND") || self.eat_kw("SECONDS");
        }
    }

    /// After `CREATE`.
    pub(super) fn parse_create_database(&mut self) -> Result<Statement> {
        let or_replace = if self.eat_kw("OR") {
            self.expect_kw("REPLACE")?;
            true
        } else {
            false
        };
        self.expect_kw("DATABASE")?;
        let name = self.db_name()?;
        let if_not_exists = if self.is_kw("IF") {
            let offset = self.offset();
            self.advance();
            self.expect_kw("NOT")?;
            self.expect_kw("EXISTS")?;
            if or_replace {
                return Err(Error::syntax(
                    "CREATE OR REPLACE DATABASE cannot be combined with IF NOT EXISTS",
                    offset,
                ));
            }
            true
        } else {
            false
        };
        if self.is_kw("TOPOLOGY") {
            return Err(Error::Unsupported(
                "TOPOLOGY is not supported: graphbuff databases run on a single instance".into(),
            ));
        }
        let options = if self.eat_kw("OPTIONS") {
            if !matches!(self.peek(), Tok::LBrace | Tok::Param(_)) {
                return self.err(format!(
                    "expected a map or a parameter after OPTIONS, found {}",
                    self.describe()
                ));
            }
            Some(self.parse_expr()?)
        } else {
            None
        };
        self.skip_wait();
        self.end_of_statement()?;
        let existing = if or_replace {
            ExistingDatabase::Replace
        } else if if_not_exists {
            ExistingDatabase::Keep
        } else {
            ExistingDatabase::Fail
        };
        Ok(Statement::Database(DatabaseCommand::Create {
            name,
            existing,
            options,
        }))
    }

    /// After `DROP DATABASE`.
    pub(super) fn parse_drop_database(&mut self) -> Result<Statement> {
        let name = self.db_name()?;
        let if_exists = if self.eat_kw("IF") {
            self.expect_kw("EXISTS")?;
            true
        } else {
            false
        };
        let dump = self.eat_kw("DUMP");
        if dump || self.eat_kw("DESTROY") {
            self.expect_kw("DATA")?;
        }
        self.skip_wait();
        self.end_of_statement()?;
        Ok(Statement::Database(DatabaseCommand::Drop {
            name,
            if_exists,
            dump,
        }))
    }

    /// After `ALTER DATABASE`: `name [IF EXISTS] SET ACCESS READ ONLY | READ WRITE`, or
    /// `name [IF EXISTS] SET OPTION key value [SET OPTION key value …]`.
    pub(super) fn parse_alter_database(&mut self) -> Result<Statement> {
        let name = self.db_name()?;
        let if_exists = self.eat_kw("IF") && {
            self.expect_kw("EXISTS")?;
            true
        };
        let unsupported = |p: &Self| {
            Err(Error::Unsupported(format!(
                "ALTER DATABASE … {} is not supported: only SET ACCESS READ ONLY | READ WRITE and SET OPTION key value",
                p.describe()
            )))
        };
        if !self.eat_kw("SET") {
            return unsupported(self);
        }
        if self.eat_kw("OPTION") {
            let mut options: Vec<(String, Expr)> = Vec::new();
            loop {
                let offset = self.offset();
                let key = self.ident()?;
                if options.iter().any(|(k, _)| *k == key) {
                    return Err(Error::syntax(format!("option `{key}` is set twice"), offset));
                }
                options.push((key, self.parse_expr()?));
                if !self.is_kw("SET") {
                    break;
                }
                self.advance();
                if !self.eat_kw("OPTION") {
                    return unsupported(self);
                }
            }
            self.skip_wait();
            self.end_of_statement()?;
            return Ok(Statement::Database(DatabaseCommand::AlterOptions { name, if_exists, options }));
        }
        if !self.eat_kw("ACCESS") {
            return unsupported(self);
        }
        self.expect_kw("READ")?;
        let read_only = if self.eat_kw("ONLY") {
            true
        } else if self.eat_kw("WRITE") {
            false
        } else {
            return self.err(format!("expected ONLY or WRITE after READ, found {}", self.describe()));
        };
        self.skip_wait();
        self.end_of_statement()?;
        Ok(Statement::Database(DatabaseCommand::Alter { name, if_exists, read_only }))
    }

    /// After `CREATE`: `[OR REPLACE] ALIAS name [IF NOT EXISTS] FOR DATABASE target`.
    pub(super) fn parse_create_alias(&mut self) -> Result<Statement> {
        let or_replace = self.eat_kw("OR") && {
            self.expect_kw("REPLACE")?;
            true
        };
        self.expect_kw("ALIAS")?;
        let alias = self.db_name()?;
        let offset = self.offset();
        let if_not_exists = self.eat_kw("IF") && {
            self.expect_kw("NOT")?;
            self.expect_kw("EXISTS")?;
            true
        };
        if or_replace && if_not_exists {
            return Err(Error::syntax("CREATE OR REPLACE ALIAS cannot be combined with IF NOT EXISTS", offset));
        }
        self.expect_kw("FOR")?;
        self.expect_kw("DATABASE")?;
        let target = self.db_name()?;
        self.alias_extras()?;
        self.end_of_statement()?;
        let existing = if or_replace {
            ExistingDatabase::Replace
        } else if if_not_exists {
            ExistingDatabase::Keep
        } else {
            ExistingDatabase::Fail
        };
        Ok(Statement::Database(DatabaseCommand::CreateAlias { alias, target, existing }))
    }

    /// Fails on the parts of an alias command for remote databases (`AT 'url'`, `USER`,
    /// `PROPERTIES`, …), which a single instance has no use for.
    pub(super) fn alias_extras(&mut self) -> Result<()> {
        for kw in ["AT", "USER", "PASSWORD", "DRIVER", "PROPERTIES", "DEFAULT"] {
            if self.is_kw(kw) {
                return Err(Error::Unsupported(format!(
                    "{kw} in an alias command is not supported: aliases name local databases only"
                )));
            }
        }
        Ok(())
    }

    /// After `SHOW TRANSACTIONS` / `TERMINATE TRANSACTIONS`: `[id, … | $ids]` (required to
    /// terminate), then `YIELD … [RETURN …]` or `WHERE …`.
    pub(super) fn parse_transaction_command(&mut self, terminate: bool) -> Result<Statement> {
        let (ids, tail) = self.parse_show_names_and_tail("SHOW or TERMINATE TRANSACTIONS")?;
        if terminate && ids.is_empty() {
            return self.err("TERMINATE TRANSACTIONS needs the ids of the transactions to terminate");
        }
        Ok(Statement::Transaction(Box::new(TransactionCommand { terminate, ids, tail })))
    }

    /// After `SHOW CONNECTIONS` / `TERMINATE CONNECTIONS`: `[HISTORY]` (`SHOW` only), then
    /// `[id, … | $ids]` (required to terminate), then `YIELD … [RETURN …]` or `WHERE …`.
    pub(super) fn parse_connection_command(&mut self, terminate: bool) -> Result<Statement> {
        let action = if terminate {
            ConnectionAction::Terminate
        } else if self.eat_kw("HISTORY") {
            ConnectionAction::History
        } else {
            ConnectionAction::Show
        };
        let (ids, tail) = self.parse_show_names_and_tail("SHOW or TERMINATE CONNECTIONS")?;
        if terminate && ids.is_empty() {
            return self.err("TERMINATE CONNECTIONS needs the ids of the connections to terminate");
        }
        Ok(Statement::Connection(Box::new(ConnectionCommand { action, ids, tail })))
    }

    /// After a `SHOW` command such as `SHOW TRANSACTIONS`: `[name, … | $names]`, then
    /// `YIELD … [RETURN …]` or `WHERE …`, and the end of the statement.
    pub(super) fn parse_show_names_and_tail(&mut self, what: &str) -> Result<(Vec<Expr>, ShowTail)> {
        let mut ids = Vec::new();
        let at_tail = |p: &Self| {
            p.is_kw("YIELD") || p.is_kw("WHERE") || p.is_kw("RETURN") || matches!(p.peek(), Tok::Eof | Tok::Semicolon)
        };
        if !at_tail(self) {
            loop {
                ids.push(self.parse_expr()?);
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
        }
        let mut tail = ShowTail::default();
        if self.eat_kw("YIELD") {
            tail.yields = Some(self.parse_projection(true)?);
            if self.eat_kw("RETURN") {
                tail.returns = Some(self.parse_projection(false)?);
            }
        } else if self.eat_kw("WHERE") {
            tail.where_ = Some(self.parse_expr()?);
        } else if self.is_kw("RETURN") {
            return self.err(format!("RETURN after {what} needs a YIELD before it"));
        }
        self.end_of_statement()?;
        Ok((ids, tail))
    }

    // ---- user commands ----

    /// A user command, if the statement starts like one.
    pub(super) fn parse_user_command(&mut self) -> Result<Option<UserCommand>> {
        let cmd = if self.is_kw("SHOW") && (self.kw_at(1, "USERS") || (self.kw_at(1, "USER") && !self.kw_at(2, "DEFINED"))) {
            self.pos += 2;
            UserCommand::ShowUsers
        } else if self.is_kw("SHOW") && self.kw_at(1, "CURRENT") && self.kw_at(2, "USER") {
            self.pos += 3;
            UserCommand::ShowCurrentUser
        } else if self.is_kw("SHOW") && (self.kw_at(1, "ROLES") || self.kw_at(1, "ROLE")) {
            self.pos += 2;
            if self.is_kw("WITH") {
                return Err(Error::Unsupported(
                    "SHOW ROLES WITH USERS is not supported; SHOW USERS lists each user's roles".into(),
                ));
            }
            UserCommand::ShowRoles
        } else if self.is_kw("CREATE")
            && (self.kw_at(1, "USER") || (self.kw_at(1, "OR") && self.kw_at(2, "REPLACE") && self.kw_at(3, "USER")))
        {
            self.advance();
            let or_replace = self.eat_kw("OR");
            if or_replace {
                self.expect_kw("REPLACE")?;
            }
            self.expect_kw("USER")?;
            let name = self.db_name()?;
            let offset = self.offset();
            let if_not_exists = self.eat_kw("IF");
            if if_not_exists {
                self.expect_kw("NOT")?;
                self.expect_kw("EXISTS")?;
                if or_replace {
                    return Err(Error::syntax(
                        "CREATE OR REPLACE USER cannot be combined with IF NOT EXISTS",
                        offset,
                    ));
                }
            }
            let Some(password) = self.user_settings(true)? else {
                return self.err("CREATE USER needs SET PASSWORD");
            };
            let existing = if or_replace {
                ExistingUser::Replace
            } else if if_not_exists {
                ExistingUser::Keep
            } else {
                ExistingUser::Fail
            };
            UserCommand::Create {
                name,
                existing,
                password,
            }
        } else if self.is_kw("ALTER") && self.kw_at(1, "CURRENT") && self.kw_at(2, "USER") {
            self.pos += 3;
            self.expect_kw("SET")?;
            self.expect_kw("PASSWORD")?;
            self.expect_kw("FROM")?;
            let old = self.secret()?;
            self.expect_kw("TO")?;
            let new = self.secret()?;
            UserCommand::AlterCurrent { old, new }
        } else if self.is_kw("ALTER") && self.kw_at(1, "USER") {
            self.pos += 2;
            let name = self.db_name()?;
            let if_exists = self.eat_kw("IF");
            if if_exists {
                self.expect_kw("EXISTS")?;
            }
            if !self.is_kw("SET") && !self.is_kw("REMOVE") {
                return self.err(format!("expected SET after ALTER USER, found {}", self.describe()));
            }
            let password = self.user_settings(false)?;
            UserCommand::Alter {
                name,
                if_exists,
                password,
            }
        } else if self.is_kw("RENAME") && self.kw_at(1, "USER") {
            self.pos += 2;
            let from = self.db_name()?;
            let if_exists = self.eat_kw("IF");
            if if_exists {
                self.expect_kw("EXISTS")?;
            }
            self.expect_kw("TO")?;
            let to = self.db_name()?;
            UserCommand::Rename { from, to, if_exists }
        } else if self.is_kw("DROP") && self.kw_at(1, "USER") {
            self.pos += 2;
            let name = self.db_name()?;
            let if_exists = self.eat_kw("IF");
            if if_exists {
                self.expect_kw("EXISTS")?;
            }
            UserCommand::Drop { name, if_exists }
        } else if (self.is_kw("GRANT") || self.is_kw("REVOKE")) && (self.kw_at(1, "ROLE") || self.kw_at(1, "ROLES")) {
            let grant = self.is_kw("GRANT");
            self.pos += 2;
            let roles = self.name_list()?;
            // `ON DATABASE db`; `ON DATABASES *` is the same as no `ON`.
            let database = if self.eat_kw("ON") {
                if self.eat_kw("DATABASES") {
                    self.expect(Tok::Star, "'*'")?;
                    None
                } else {
                    self.expect_kw("DATABASE")?;
                    Some(self.db_name()?)
                }
            } else {
                None
            };
            self.expect_kw(if grant { "TO" } else { "FROM" })?;
            let users = self.name_list()?;
            if grant {
                UserCommand::Grant { roles, database, users }
            } else {
                UserCommand::Revoke { roles, database, users }
            }
        } else if self.is_kw("SHOW") && (self.kw_at(1, "TOKENS") || self.kw_at(1, "TOKEN")) {
            self.pos += 2;
            UserCommand::ShowTokens
        } else if self.is_kw("CREATE") && self.kw_at(1, "TOKEN") {
            self.pos += 2;
            self.create_token()?
        } else if self.is_kw("DROP") && self.kw_at(1, "TOKEN") {
            self.pos += 2;
            let name = self.db_name()?;
            let user = if self.eat_kw("FOR") {
                self.expect_kw("USER")?;
                Some(self.db_name()?)
            } else {
                None
            };
            let if_exists = self.eat_kw("IF");
            if if_exists {
                self.expect_kw("EXISTS")?;
            }
            UserCommand::DropToken { name, user, if_exists }
        } else {
            return Ok(None);
        };
        self.end_of_statement()?;
        Ok(Some(cmd))
    }

    /// `CREATE TOKEN` after its keywords: the name, then `FOR USER`, `ACCESS`,
    /// `ON DATABASE` and `EXPIRES`, each at most once, in any order.
    pub(super) fn create_token(&mut self) -> Result<UserCommand> {
        let name = self.db_name()?;
        let (mut user, mut write, mut databases, mut expires) = (None, None, Vec::new(), None);
        loop {
            let offset = self.offset();
            let twice = |what: &str| Err(Error::syntax(format!("CREATE TOKEN has {what} twice"), offset));
            if self.eat_kw("FOR") {
                self.expect_kw("USER")?;
                if user.replace(self.db_name()?).is_some() {
                    return twice("FOR USER");
                }
            } else if self.eat_kw("ACCESS") {
                let w = self.eat_kw("WRITE");
                if !w && !self.eat_kw("READ") {
                    return self.err(format!("expected READ or WRITE after ACCESS, found {}", self.describe()));
                }
                if write.replace(w).is_some() {
                    return twice("ACCESS");
                }
            } else if self.eat_kw("ON") {
                if !self.eat_kw("DATABASES") {
                    self.expect_kw("DATABASE")?;
                }
                if !databases.is_empty() {
                    return twice("ON DATABASE");
                }
                databases = self.name_list()?;
            } else if self.eat_kw("EXPIRES") {
                if expires.replace(self.token_expiry()?).is_some() {
                    return twice("EXPIRES");
                }
            } else {
                break;
            }
        }
        Ok(UserCommand::CreateToken { name, user, write: write.unwrap_or(false), databases, expires })
    }

    /// `NEVER` or `IN n DAYS | HOURS`.
    pub(super) fn token_expiry(&mut self) -> Result<TokenExpiry> {
        const MAX_HOURS: i64 = 24 * 3650;
        if self.eat_kw("NEVER") {
            return Ok(TokenExpiry::Never);
        }
        self.expect_kw("IN")?;
        let offset = self.offset();
        let Tok::Int(n) = *self.peek() else {
            return self.err(format!("expected a number of days or hours, found {}", self.describe()));
        };
        self.advance();
        let unit = if self.eat_kw("DAYS") || self.eat_kw("DAY") {
            24
        } else if self.eat_kw("HOURS") || self.eat_kw("HOUR") {
            1
        } else {
            return self.err(format!("expected DAYS or HOURS, found {}", self.describe()));
        };
        match n.checked_mul(unit) {
            Some(h) if (1..=MAX_HOURS).contains(&h) => Ok(TokenExpiry::Hours(h as u32)),
            _ => Err(Error::syntax("a token expires in 1 hour to 3650 days, or NEVER", offset)),
        }
    }

    /// Names separated by commas.
    pub(super) fn name_list(&mut self) -> Result<Vec<DbName>> {
        let mut names = vec![self.db_name()?];
        while self.eat(&Tok::Comma) {
            names.push(self.db_name()?);
        }
        Ok(names)
    }

    /// A password: a string or a parameter.
    pub(super) fn secret(&mut self) -> Result<Secret> {
        match self.peek().clone() {
            Tok::Str(s) => {
                self.advance();
                Ok(Secret::Literal(s))
            }
            Tok::Param(p) => {
                self.advance();
                Ok(Secret::Param(p))
            }
            _ => self.err(format!("expected a password string or parameter, found {}", self.describe())),
        }
    }

    /// The `SET …` parts of `CREATE USER` / `ALTER USER`: returns the password, if one
    /// is set. Accepts `CHANGE NOT REQUIRED` and `SET STATUS ACTIVE`, which describe
    /// how every account here behaves; refuses what accounts cannot do.
    pub(super) fn user_settings(&mut self, create: bool) -> Result<Option<Secret>> {
        let mut password = None;
        let unsupported = |what: &str| Err(Error::Unsupported(format!("{what} is not supported")));
        loop {
            if self.is_kw("REMOVE") {
                return unsupported("REMOVE HOME DATABASE / REMOVE AUTH");
            }
            if !self.eat_kw("SET") {
                break;
            }
            if self.eat_kw("PLAINTEXT") || self.is_kw("PASSWORD") {
                self.expect_kw("PASSWORD")?;
                if self.is_kw("CHANGE") {
                    // `ALTER USER x SET PASSWORD CHANGE NOT REQUIRED`
                    if create {
                        return self.err("CREATE USER needs a password");
                    }
                } else {
                    password = Some(self.secret()?);
                }
                if self.eat_kw("CHANGE") {
                    if !self.eat_kw("NOT") {
                        return unsupported("CHANGE REQUIRED (accounts never have to change their password)");
                    }
                    self.expect_kw("REQUIRED")?;
                }
            } else if self.is_kw("ENCRYPTED") {
                return unsupported("SET ENCRYPTED PASSWORD");
            } else if self.eat_kw("STATUS") {
                if self.is_kw("SUSPENDED") {
                    return unsupported("SET STATUS SUSPENDED");
                }
                self.expect_kw("ACTIVE")?;
            } else if self.is_kw("HOME") {
                return unsupported("SET HOME DATABASE");
            } else if self.is_kw("AUTH") {
                return unsupported("SET AUTH");
            } else {
                return self.err(format!("expected PASSWORD or STATUS after SET, found {}", self.describe()));
            }
        }
        Ok(password)
    }
}

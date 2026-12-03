//! Queries and their clauses: `UNION`, `MATCH`, `CALL`, subqueries, `SET`/`REMOVE`, label expressions, `RETURN`/`WITH`.

use super::*;

impl Parser<'_> {
    pub(super) fn parse_query(&mut self) -> Result<Query> {
        let q = self.parse_union()?;
        self.eat(&Tok::Semicolon);
        if *self.peek() != Tok::Eof {
            return self.err(format!("unexpected {}", self.describe()));
        }
        Ok(q)
    }

    /// Single queries joined by `UNION` / `UNION ALL`.
    pub(super) fn parse_union(&mut self) -> Result<Query> {
        let mut parts = vec![self.parse_single()?];
        let mut union_all: Option<bool> = None;
        while self.eat_kw("UNION") {
            let all = self.eat_kw("ALL");
            if union_all.is_some_and(|prev| prev != all) {
                return self.err("cannot mix UNION and UNION ALL");
            }
            union_all = Some(all);
            parts.push(self.parse_single()?);
        }
        Ok(Query {
            parts,
            union_all: union_all.unwrap_or(false),
            mode: QueryMode::Run,
        })
    }

    pub(super) fn parse_single(&mut self) -> Result<SingleQuery> {
        let mut clauses = Vec::new();
        while !matches!(self.peek(), Tok::Eof | Tok::Semicolon | Tok::RBrace) && !self.is_kw("UNION") {
            clauses.push(self.nested(Self::parse_clause)?);
        }
        if clauses.is_empty() {
            return self.err(format!(
                "expected a clause such as MATCH, CREATE or RETURN, found {}",
                self.describe()
            ));
        }
        Ok(SingleQuery { clauses })
    }

    pub(super) fn parse_clause(&mut self) -> Result<Clause> {
        if self.eat_kw("OPTIONAL") {
            if self.eat_kw("CALL") {
                let mut clause = if matches!(self.peek(), Tok::LBrace | Tok::LParen) {
                    self.parse_call_subquery()?
                } else {
                    self.parse_call_procedure()?
                };
                match &mut clause {
                    Clause::CallSubquery { in_transactions: Some(_), .. } => {
                        return self.err("OPTIONAL CALL cannot run IN TRANSACTIONS");
                    }
                    Clause::CallProcedure { yields: Some(ProcedureYield { where_: Some(_), .. }), .. } => {
                        return Err(Error::Unsupported(
                            "OPTIONAL CALL … YIELD … WHERE is not supported; filter in a WITH … WHERE after it".into(),
                        ));
                    }
                    Clause::CallSubquery { optional, .. } | Clause::CallProcedure { optional, .. } => *optional = true,
                    _ => unreachable!("a CALL clause"),
                }
                return Ok(clause);
            }
            self.expect_kw("MATCH")?;
            return self.parse_match(true);
        }
        if self.eat_kw("MATCH") {
            return self.parse_match(false);
        }
        if self.eat_kw("CREATE") {
            if self.is_kw("RANGE") && self.kw_at(1, "INDEX") {
                self.advance();
            }
            if self.eat_kw("INDEX") {
                return self.parse_create_index(IndexType::Range);
            }
            for (kw, kind) in [
                ("VECTOR", IndexType::Vector),
                ("FULLTEXT", IndexType::Fulltext),
                ("POINT", IndexType::Point),
                ("TEXT", IndexType::Text),
            ] {
                if self.is_kw(kw) && self.kw_at(1, "INDEX") {
                    self.advance();
                    self.advance();
                    return self.parse_create_index(kind);
                }
            }
            if self.is_kw("LOOKUP") && self.kw_at(1, "INDEX") {
                self.advance();
                self.advance();
                return self.parse_create_lookup_index();
            }
            if self.eat_kw("CONSTRAINT") {
                return self.parse_create_constraint();
            }
            if self.kw_at(1, "INDEX") {
                return Err(Error::Unsupported(
                    "non-range index types are not supported yet".into(),
                ));
            }
            return Ok(Clause::Create {
                patterns: self.parse_pattern_list()?,
            });
        }
        if self.eat_kw("MERGE") {
            let pattern = self.parse_pattern_part()?;
            let (mut on_create, mut on_match) = (Vec::new(), Vec::new());
            while self.eat_kw("ON") {
                if self.eat_kw("CREATE") {
                    self.expect_kw("SET")?;
                    on_create.extend(self.parse_set_items()?);
                } else if self.eat_kw("MATCH") {
                    self.expect_kw("SET")?;
                    on_match.extend(self.parse_set_items()?);
                } else {
                    return self.err(format!(
                        "expected CREATE or MATCH after ON, found {}",
                        self.describe()
                    ));
                }
            }
            return Ok(Clause::Merge {
                pattern,
                on_create,
                on_match,
            });
        }
        if self.eat_kw("SET") {
            return Ok(Clause::Set(self.parse_set_items()?));
        }
        if self.eat_kw("REMOVE") {
            return Ok(Clause::Remove(self.parse_remove_items()?));
        }
        if self.eat_kw("DETACH") {
            self.expect_kw("DELETE")?;
            return Ok(Clause::Delete {
                detach: true,
                exprs: self.parse_expr_list()?,
            });
        }
        if self.eat_kw("DELETE") {
            return Ok(Clause::Delete {
                detach: false,
                exprs: self.parse_expr_list()?,
            });
        }
        if self.eat_kw("UNWIND") {
            let expr = self.parse_expr()?;
            self.expect_kw("AS")?;
            let var = self.ident()?;
            return Ok(Clause::Unwind { expr, var });
        }
        if self.eat_kw("WITH") {
            return Ok(Clause::With(self.parse_projection(true)?));
        }
        if self.eat_kw("RETURN") {
            return Ok(Clause::Return(self.parse_projection(false)?));
        }
        if self.eat_kw("DROP") {
            if self.eat_kw("CONSTRAINT") {
                let name = self.ident()?;
                let if_exists = if self.eat_kw("IF") {
                    self.expect_kw("EXISTS")?;
                    true
                } else {
                    false
                };
                return Ok(Clause::DropConstraint { name, if_exists });
            }
            self.expect_kw("INDEX")?;
            return self.parse_drop_index();
        }
        if self.is_kw("SHOW") && (self.kw_at(1, "INDEXES") || self.kw_at(1, "INDEX")) {
            self.advance();
            self.advance();
            return Ok(Clause::ShowIndexes);
        }
        if self.is_kw("SHOW") && (self.kw_at(1, "CONSTRAINTS") || self.kw_at(1, "CONSTRAINT")) {
            self.advance();
            self.advance();
            return Ok(Clause::ShowConstraints);
        }
        if self.eat_kw("FOREACH") {
            self.expect(Tok::LParen, "'(' after FOREACH")?;
            let var = self.ident()?;
            self.expect_kw("IN")?;
            let list = self.parse_expr()?;
            self.expect(Tok::Pipe, "'|' before the FOREACH updates")?;
            let mut body = Vec::new();
            while *self.peek() != Tok::RParen {
                if *self.peek() == Tok::Eof {
                    return self.err("missing ')' to close FOREACH");
                }
                body.push(self.parse_clause()?);
            }
            self.advance();
            if body.is_empty() {
                return self.err("FOREACH needs at least one update clause");
            }
            return Ok(Clause::Foreach { var, list, body });
        }
        if self.is_kw("LOAD") && self.kw_at(1, "CSV") {
            self.advance();
            self.advance();
            let headers = if self.eat_kw("WITH") {
                self.expect_kw("HEADERS")?;
                true
            } else {
                false
            };
            self.expect_kw("FROM")?;
            let url = self.parse_expr()?;
            self.expect_kw("AS")?;
            let var = self.ident()?;
            let terminator = if self.eat_kw("FIELDTERMINATOR") {
                match self.peek().clone() {
                    Tok::Str(s) => {
                        self.advance();
                        Some(s)
                    }
                    _ => return self.err("FIELDTERMINATOR needs a string literal"),
                }
            } else {
                None
            };
            return Ok(Clause::LoadCsv {
                headers,
                url,
                var,
                terminator,
            });
        }
        if self.is_kw("CALL") && matches!(self.peek_at(1), Tok::LBrace | Tok::LParen) {
            self.advance();
            return self.parse_call_subquery();
        }
        if self.is_kw("CALL") && matches!(self.peek_at(1), Tok::Ident(_) | Tok::QuotedIdent(_)) {
            self.advance();
            return self.parse_call_procedure();
        }
        if self.is_kw("SHOW") && (self.kw_at(1, "PROCEDURES") || self.kw_at(1, "PROCEDURE")) {
            self.advance();
            self.advance();
            return Ok(Clause::ShowProcedures);
        }
        if self.is_kw("SHOW") {
            // SHOW [ALL | BUILT IN | USER DEFINED] FUNCTION[S]
            let (skip, user_defined) = if self.kw_at(1, "ALL") {
                (2, false)
            } else if self.kw_at(1, "BUILT") && self.kw_at(2, "IN") {
                (3, false)
            } else if self.kw_at(1, "USER") && self.kw_at(2, "DEFINED") {
                (3, true)
            } else {
                (1, false)
            };
            if self.kw_at(skip, "FUNCTIONS") || self.kw_at(skip, "FUNCTION") {
                self.pos += skip + 1;
                if self.is_kw("EXECUTABLE") {
                    return Err(Error::Unsupported(
                        "SHOW FUNCTIONS EXECUTABLE is not supported; every function may be executed".into(),
                    ));
                }
                return Ok(Clause::ShowFunctions { user_defined });
            }
        }
        for unsupported in ["CALL", "LOAD", "USE", "DROP", "SHOW"] {
            if self.is_kw(unsupported) {
                return Err(Error::Unsupported(format!(
                    "{unsupported} is not supported yet"
                )));
            }
        }
        self.err(format!(
            "expected a clause such as MATCH, CREATE or RETURN, found {}",
            self.describe()
        ))
    }

    /// After `CALL`: `name.space.proc[(args)] [YIELD * | YIELD field [AS var], … [WHERE …]]`.
    pub(super) fn parse_call_procedure(&mut self) -> Result<Clause> {
        let mut name = self.ident()?;
        while self.eat(&Tok::Dot) {
            name.push('.');
            name.push_str(&self.ident()?);
        }
        let args = if self.eat(&Tok::LParen) {
            let mut args = Vec::new();
            if !self.eat(&Tok::RParen) {
                args = self.parse_expr_list()?;
                self.expect(Tok::RParen, "')' to close the procedure arguments")?;
            }
            Some(args)
        } else {
            None
        };
        let yields = if self.eat_kw("YIELD") {
            let mut y = ProcedureYield {
                star: false,
                items: Vec::new(),
                where_: None,
            };
            if self.eat(&Tok::Star) {
                y.star = true;
            } else {
                loop {
                    let field = self.ident()?;
                    let var = if self.eat_kw("AS") { self.ident()? } else { field.clone() };
                    y.items.push((field, var));
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
            }
            if self.eat_kw("WHERE") {
                y.where_ = Some(self.parse_expr()?);
            }
            Some(y)
        } else {
            None
        };
        Ok(Clause::CallProcedure { name, args, yields, optional: false })
    }

    /// After `CALL`: `[(vars | *)] { query }`.
    pub(super) fn parse_call_subquery(&mut self) -> Result<Clause> {
        let scope = if self.eat(&Tok::LParen) {
            if self.eat(&Tok::Star) {
                self.expect(Tok::RParen, "')'")?;
                CallScope::All
            } else {
                let mut vars = Vec::new();
                if !self.eat(&Tok::RParen) {
                    loop {
                        vars.push(self.ident()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(Tok::RParen, "')' to close the variable scope")?;
                }
                CallScope::Vars(vars)
            }
        } else {
            CallScope::Implicit
        };
        self.expect(Tok::LBrace, "'{' to start the subquery")?;
        let query = self.parse_union()?;
        self.expect(Tok::RBrace, "'}' to close the subquery")?;
        let in_transactions = if self.eat_kw("IN") { Some(self.parse_in_transactions()?) } else { None };
        Ok(Clause::CallSubquery {
            scope,
            query: Box::new(query),
            in_transactions,
            optional: false,
        })
    }

    /// After `CALL { … } IN`: `[n] [CONCURRENT] TRANSACTIONS` and the options
    /// `OF n ROW[S]`, `ON ERROR …` and `REPORT STATUS AS var`, each at most once.
    pub(super) fn parse_in_transactions(&mut self) -> Result<InTransactions> {
        let concurrency = if self.eat_kw("CONCURRENT") {
            Some(None)
        } else if self.is_kw("TRANSACTIONS") {
            None
        } else {
            let n = self.parse_expr()?;
            if !self.eat_kw("CONCURRENT") {
                return self.err(format!("expected CONCURRENT TRANSACTIONS, found {}", self.describe()));
            }
            Some(Some(n))
        };
        self.expect_kw("TRANSACTIONS")?;
        let mut options = InTransactions { concurrency, batch_size: None, on_error: OnError::Fail, report_status: None };
        let (mut of, mut on_error) = (false, false);
        loop {
            if self.is_kw("OF") {
                if of {
                    return self.err("OF … ROWS is given twice");
                }
                self.advance();
                of = true;
                options.batch_size = Some(self.parse_expr()?);
                if !(self.eat_kw("ROWS") || self.eat_kw("ROW")) {
                    return self.err(format!("expected ROWS, found {}", self.describe()));
                }
            } else if self.is_kw("ON") && self.kw_at(1, "ERROR") {
                if on_error {
                    return self.err("ON ERROR is given twice");
                }
                self.advance();
                self.advance();
                on_error = true;
                options.on_error = if self.eat_kw("CONTINUE") {
                    OnError::Continue
                } else if self.eat_kw("BREAK") {
                    OnError::Break
                } else if self.eat_kw("FAIL") {
                    OnError::Fail
                } else if self.is_kw("RETRY") {
                    return Err(Error::Unsupported("ON ERROR RETRY is not supported".into()));
                } else {
                    return self.err(format!("expected CONTINUE, BREAK or FAIL, found {}", self.describe()));
                };
            } else if self.is_kw("REPORT") {
                if options.report_status.is_some() {
                    return self.err("REPORT STATUS is given twice");
                }
                self.advance();
                self.expect_kw("STATUS")?;
                self.expect_kw("AS")?;
                options.report_status = Some(self.ident()?);
            } else {
                break;
            }
        }
        if options.report_status.is_some() && options.on_error == OnError::Fail {
            return Err(Error::Semantic(
                "REPORT STATUS needs ON ERROR CONTINUE or ON ERROR BREAK: with ON ERROR FAIL a failure ends the query".into(),
            ));
        }
        Ok(options)
    }

    /// After `EXISTS` / `COUNT` / `COLLECT`: `{ query }`, or for `EXISTS` and `COUNT`
    /// the short form `{ pattern [WHERE …] }` (a `MATCH` without the keyword).
    pub(super) fn parse_subquery_expr(&mut self, kind: SubqueryKind) -> Result<Expr> {
        self.expect(Tok::LBrace, "'{'")?;
        let start = self.pos;
        const CLAUSES: &[&str] = &[
            "MATCH", "OPTIONAL", "WITH", "UNWIND", "RETURN", "CALL", "CREATE", "MERGE", "SET",
            "DELETE", "DETACH", "REMOVE", "FOREACH", "LOAD",
        ];
        let query = if CLAUSES.iter().any(|k| self.is_kw(k)) {
            self.parse_union()?
        } else if kind == SubqueryKind::Collect {
            return self.err("COLLECT { … } needs a full subquery ending in RETURN");
        } else {
            let patterns = self.parse_pattern_list()?;
            let where_ = if self.eat_kw("WHERE") {
                Some(self.parse_expr()?)
            } else {
                None
            };
            Query {
                parts: vec![SingleQuery {
                    clauses: vec![Clause::Match {
                        optional: false,
                        patterns,
                        search: None,
                        where_,
                    }],
                }],
                union_all: false,
                mode: QueryMode::Run,
            }
        };
        let mut names: Vec<String> = Vec::new();
        for t in &self.toks[start..self.pos] {
            if let Tok::Ident(n) | Tok::QuotedIdent(n) = &t.tok
                && !names.contains(n)
            {
                names.push(n.clone());
            }
        }
        self.expect(Tok::RBrace, "'}' to close the subquery")?;
        Ok(Expr::Subquery {
            kind,
            query: Box::new(query),
            names,
        })
    }

    pub(super) fn parse_match(&mut self, optional: bool) -> Result<Clause> {
        let patterns = self.parse_pattern_list()?;
        // `SEARCH` comes before or after `WHERE`. It is a keyword only here, where no name
        // can stand.
        let mut search = self.parse_search()?;
        let where_ = if self.eat_kw("WHERE") {
            Some(self.parse_expr()?)
        } else {
            None
        };
        if search.is_none() {
            search = self.parse_search()?;
        }
        Ok(Clause::Match {
            optional,
            patterns,
            search: search.map(Box::new),
            where_,
        })
    }

    /// `SEARCH var IN (VECTOR INDEX name FOR expr [WHERE expr] LIMIT expr) [SCORE AS name]`,
    /// if one comes next.
    pub(super) fn parse_search(&mut self) -> Result<Option<Search>> {
        if !self.eat_kw("SEARCH") {
            return Ok(None);
        }
        let var = self.ident()?;
        self.expect_kw("IN")?;
        self.expect(Tok::LParen, "'('")?;
        if self.is_kw("FULLTEXT") {
            return Err(Error::Unsupported(
                "SEARCH on a full-text index is not supported; call db.index.fulltext.queryNodes or queryRelationships".into(),
            ));
        }
        self.expect_kw("VECTOR")?;
        self.expect_kw("INDEX")?;
        if matches!(self.peek(), Tok::Param(_)) {
            return self.err("the index of a SEARCH is a name, not a parameter");
        }
        let index = self.ident()?;
        self.expect_kw("FOR")?;
        let query = self.parse_expr()?;
        let filter = if self.eat_kw("WHERE") { Some(self.parse_expr()?) } else { None };
        self.expect_kw("LIMIT")?;
        let limit = self.parse_expr()?;
        self.expect(Tok::RParen, "')' to close the SEARCH")?;
        let score = if self.eat_kw("SCORE") {
            self.expect_kw("AS")?;
            Some(self.ident()?)
        } else {
            None
        };
        Ok(Some(Search { var, index, query, filter, limit, score }))
    }

    pub(super) fn parse_expr_list(&mut self) -> Result<Vec<Expr>> {
        let mut out = vec![self.parse_expr()?];
        while self.eat(&Tok::Comma) {
            out.push(self.parse_expr()?);
        }
        Ok(out)
    }

    pub(super) fn parse_set_items(&mut self) -> Result<Vec<SetItem>> {
        let mut items = Vec::new();
        loop {
            // `SET (n).name = …`: a parenthesized variable before a property.
            let parenthesized = self.eat(&Tok::LParen);
            let var = self.ident()?;
            if parenthesized {
                self.expect(Tok::RParen, "')'")?;
                if *self.peek() != Tok::Dot {
                    return self.err("expected '.' and a property name after the parenthesized variable");
                }
            }
            if self.eat(&Tok::Dot) {
                let key = self.ident()?;
                self.expect(Tok::Eq, "'='")?;
                items.push(SetItem::Property {
                    var,
                    key,
                    value: self.parse_expr()?,
                });
            } else if self.eat(&Tok::Eq) {
                items.push(SetItem::Replace {
                    var,
                    value: self.parse_expr()?,
                });
            } else if self.eat(&Tok::PlusEq) {
                items.push(SetItem::Merge {
                    var,
                    value: self.parse_expr()?,
                });
            } else if *self.peek() == Tok::Colon {
                items.push(SetItem::Labels {
                    var,
                    labels: self.parse_label_list()?,
                });
            } else {
                return self.err(format!(
                    "expected '.', '=', '+=' or ':' in SET, found {}",
                    self.describe()
                ));
            }
            if !self.eat(&Tok::Comma) {
                return Ok(items);
            }
        }
    }

    pub(super) fn parse_remove_items(&mut self) -> Result<Vec<RemoveItem>> {
        let mut items = Vec::new();
        loop {
            let var = self.ident()?;
            if self.eat(&Tok::Dot) {
                items.push(RemoveItem::Property {
                    var,
                    key: self.ident()?,
                });
            } else if *self.peek() == Tok::Colon {
                items.push(RemoveItem::Labels {
                    var,
                    labels: self.parse_label_list()?,
                });
            } else {
                return self.err(format!(
                    "expected '.' or ':' in REMOVE, found {}",
                    self.describe()
                ));
            }
            if !self.eat(&Tok::Comma) {
                return Ok(items);
            }
        }
    }

    /// Label expressions after `:`, as in `(n:A|B)` or `n:A:B`; `None` without a `:`.
    /// Several (`:A:B`) must all hold. `pipe`: whether `|` may continue the expression.
    pub(super) fn parse_label_exprs(&mut self, pipe: bool) -> Result<Option<LabelExpr>> {
        let mut all = Vec::new();
        while self.eat(&Tok::Colon) {
            all.push(self.parse_label_or(pipe)?);
        }
        Ok(match all.len() {
            0 => None,
            1 => all.pop(),
            _ => Some(LabelExpr::And(all)),
        })
    }

    pub(super) fn parse_label_or(&mut self, pipe: bool) -> Result<LabelExpr> {
        let mut alts = vec![self.parse_label_and()?];
        while pipe && self.eat(&Tok::Pipe) {
            self.eat(&Tok::Colon); // the old form `:A|:B`
            alts.push(self.parse_label_and()?);
        }
        Ok(if alts.len() == 1 { alts.pop().unwrap() } else { LabelExpr::Or(alts) })
    }

    pub(super) fn parse_label_and(&mut self) -> Result<LabelExpr> {
        let mut all = vec![self.parse_label_not()?];
        while self.eat(&Tok::Amp) {
            all.push(self.parse_label_not()?);
        }
        Ok(if all.len() == 1 { all.pop().unwrap() } else { LabelExpr::And(all) })
    }

    pub(super) fn parse_label_not(&mut self) -> Result<LabelExpr> {
        if self.eat(&Tok::Bang) {
            return Ok(LabelExpr::Not(Box::new(self.nested(Self::parse_label_not)?)));
        }
        if self.eat(&Tok::Percent) {
            return Ok(LabelExpr::Any);
        }
        if self.eat(&Tok::LParen) {
            let e = self.nested(|p| p.parse_label_or(true))?;
            self.expect(Tok::RParen, "')' to close the label expression")?;
            return Ok(e);
        }
        Ok(LabelExpr::Label(self.ident()?))
    }

    pub(super) fn parse_label_list(&mut self) -> Result<Vec<String>> {
        let mut labels = Vec::new();
        while self.eat(&Tok::Colon) {
            labels.push(self.ident()?);
        }
        Ok(labels)
    }

    pub(super) fn parse_projection(&mut self, is_with: bool) -> Result<Projection> {
        let distinct = self.eat_kw("DISTINCT");
        let mut star = false;
        let mut items = Vec::new();
        if self.eat(&Tok::Star) {
            star = true;
            if self.eat(&Tok::Comma) {
                items = self.parse_projection_items(is_with)?;
            }
        } else {
            items = self.parse_projection_items(is_with)?;
        }

        let mut order_by = Vec::new();
        if self.eat_kw("ORDER") {
            self.expect_kw("BY")?;
            loop {
                let expr = self.parse_expr()?;
                let descending = if self.eat_kw("DESC") || self.eat_kw("DESCENDING") {
                    true
                } else {
                    let _ = self.eat_kw("ASC") || self.eat_kw("ASCENDING");
                    false
                };
                order_by.push(SortItem { expr, descending });
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
        }
        let skip = if self.eat_kw("SKIP") {
            Some(self.parse_expr()?)
        } else {
            None
        };
        let limit = if self.eat_kw("LIMIT") {
            Some(self.parse_expr()?)
        } else {
            None
        };
        let where_ = if is_with && self.eat_kw("WHERE") {
            Some(self.parse_expr()?)
        } else {
            None
        };
        Ok(Projection {
            distinct,
            star,
            items,
            order_by,
            skip,
            limit,
            where_,
        })
    }

    /// `is_with`: every item other than a plain variable needs `AS`.
    pub(super) fn parse_projection_items(&mut self, is_with: bool) -> Result<Vec<ProjectionItem>> {
        let mut items = Vec::new();
        loop {
            let start = self.offset();
            let expr = self.parse_expr()?;
            let end = self.prev_end();
            let alias = if self.eat_kw("AS") {
                self.ident()?
            } else if let Expr::Var(name) = &expr {
                name.clone()
            } else if is_with {
                return self.err(format!(
                    "expression in WITH must be aliased (use AS): {}",
                    self.src[start..end].trim()
                ));
            } else {
                self.src[start..end].trim().to_string()
            };
            items.push(ProjectionItem { expr, alias });
            if !self.eat(&Tok::Comma) {
                return Ok(items);
            }
        }
    }
}

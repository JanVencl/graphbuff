//! Schema commands: `CREATE`/`DROP` of indexes and constraints, property types.

use super::*;

impl Parser<'_> {
    /// After `CREATE INDEX`, `CREATE VECTOR INDEX`, `CREATE FULLTEXT INDEX` or `CREATE
    /// POINT INDEX` (`kind`).
    pub(super) fn parse_create_index(&mut self, kind: IndexType) -> Result<Clause> {
        let fulltext = kind == IndexType::Fulltext;
        if kind == IndexType::Range && self.eat_kw("ON") {
            let (label, properties) = self.parse_legacy_index_target()?;
            return Ok(Clause::CreateIndex {
                name: None,
                entity: IndexEntity::Node,
                labels: vec![label],
                properties,
                filters: Vec::new(),
                if_not_exists: false,
                kind,
                options: None,
            });
        }
        let name = if self.at_ident() && !self.is_kw("IF") && !self.is_kw("FOR") {
            Some(self.ident()?)
        } else {
            None
        };
        let if_not_exists = if self.eat_kw("IF") {
            self.expect_kw("NOT")?;
            self.expect_kw("EXISTS")?;
            true
        } else {
            false
        };
        self.expect_kw("FOR")?;
        self.expect(Tok::LParen, "'('")?;
        let (entity, var, labels) = if self.eat(&Tok::RParen) {
            // `()-[r:TYPE]-()`, in any direction.
            let offset = self.offset();
            let rel = self.parse_rel_pattern()?;
            self.expect(Tok::LParen, "'('")?;
            self.expect(Tok::RParen, "')'")?;
            let types_ok = if fulltext { !rel.types.is_empty() } else { rel.types.len() == 1 };
            let (Some(var), true) = (rel.var, types_ok) else {
                return Err(Error::syntax(
                    if fulltext {
                        "a full-text relationship index needs a variable and types, as in ()-[r:A|B]-()"
                    } else {
                        "a relationship index needs a variable and one type, as in ()-[r:TYPE]-()"
                    },
                    offset,
                ));
            };
            if rel.props.is_some() || rel.length.is_some() {
                return Err(Error::syntax(
                    "a relationship index pattern takes no properties or length",
                    offset,
                ));
            }
            (IndexEntity::Relationship, var, rel.types)
        } else {
            let var = self.ident()?;
            self.expect(Tok::Colon, "':' and a label")?;
            let mut labels = vec![self.ident()?];
            while fulltext && self.eat(&Tok::Pipe) {
                labels.push(self.ident()?);
            }
            self.expect(Tok::RParen, "')'")?;
            (IndexEntity::Node, var, labels)
        };
        self.expect_kw("ON")?;
        // A full-text index lists its properties as `EACH [n.a, …]`; a vector index is on
        // one property, with or without parentheses.
        let (open, close) = if fulltext {
            self.expect_kw("EACH")?;
            (Some(Tok::LBracket), Tok::RBracket)
        } else if kind == IndexType::Range || matches!(self.peek(), Tok::LParen) {
            (Some(Tok::LParen), Tok::RParen)
        } else {
            (None, Tok::RParen)
        };
        let parens = open.is_some();
        if let Some(open) = open {
            let what = if fulltext { "'['" } else { "'('" };
            self.expect(open, what)?;
        }
        let mut properties = Vec::new();
        loop {
            properties.push(self.parse_index_property(&var)?);
            if !parens || !self.eat(&Tok::Comma) {
                break;
            }
        }
        if parens {
            let what = if fulltext { "']'" } else { "')'" };
            self.expect(close, what)?;
        }
        let mut filters = Vec::new();
        if kind == IndexType::Vector && self.eat_kw("WITH") {
            self.expect(Tok::LBracket, "'['")?;
            loop {
                filters.push(self.parse_index_property(&var)?);
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
            self.expect(Tok::RBracket, "']'")?;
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
        Ok(Clause::CreateIndex {
            name,
            entity,
            labels,
            properties,
            filters,
            if_not_exists,
            kind,
            options,
        })
    }

    /// `var.property` in an index definition.
    pub(super) fn parse_index_property(&mut self, var: &str) -> Result<String> {
        let offset = self.offset();
        let owner = self.ident()?;
        if owner != var {
            return Err(Error::syntax(
                format!("expected `{var}.<property>`, found `{owner}`"),
                offset,
            ));
        }
        self.expect(Tok::Dot, "'.'")?;
        self.ident()
    }

    /// After `CREATE LOOKUP INDEX`: `[name] [IF NOT EXISTS] FOR (n) ON EACH labels(n)` or
    /// `FOR ()-[r]-() ON [EACH] type(r)`, then `[OPTIONS …]`.
    pub(super) fn parse_create_lookup_index(&mut self) -> Result<Clause> {
        let name = if self.at_ident() && !self.is_kw("IF") && !self.is_kw("FOR") {
            Some(self.ident()?)
        } else {
            None
        };
        let if_not_exists = if self.eat_kw("IF") {
            self.expect_kw("NOT")?;
            self.expect_kw("EXISTS")?;
            true
        } else {
            false
        };
        self.expect_kw("FOR")?;
        self.expect(Tok::LParen, "'('")?;
        let offset = self.offset();
        let (entity, var, function) = if self.eat(&Tok::RParen) {
            let rel = self.parse_rel_pattern()?;
            self.expect(Tok::LParen, "'('")?;
            self.expect(Tok::RParen, "')'")?;
            match rel.var {
                Some(var) if rel.types.is_empty() && rel.props.is_none() && rel.length.is_none() => {
                    (IndexEntity::Relationship, var, "TYPE")
                }
                _ => {
                    return Err(Error::syntax(
                        "a relationship lookup index pattern is ()-[r]-(), with no type",
                        offset,
                    ));
                }
            }
        } else {
            let var = self.ident()?;
            if !matches!(self.peek(), Tok::RParen) {
                return Err(Error::syntax("a node lookup index pattern is (n), with no label", offset));
            }
            self.advance();
            (IndexEntity::Node, var, "LABELS")
        };
        self.expect_kw("ON")?;
        let each = self.eat_kw("EACH");
        if function == "LABELS" && !each {
            return self.err(format!("expected EACH labels({var}), found {}", self.describe()));
        }
        let offset = self.offset();
        if !self.eat_kw(function) {
            return Err(Error::syntax(
                format!("expected {}({var})", function.to_lowercase()),
                offset,
            ));
        }
        self.expect(Tok::LParen, "'('")?;
        let offset = self.offset();
        if self.ident()? != var {
            return Err(Error::syntax(format!("expected `{var}`"), offset));
        }
        self.expect(Tok::RParen, "')'")?;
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
        Ok(Clause::CreateIndex {
            name,
            entity,
            labels: Vec::new(),
            properties: Vec::new(),
            filters: Vec::new(),
            if_not_exists,
            kind: IndexType::Lookup,
            options,
        })
    }

    /// After `CREATE CONSTRAINT`: `[name] [IF NOT EXISTS] FOR <target> REQUIRE <props> IS
    /// <kind>`, where `<target>` is `(n:Label)` or `()-[r:TYPE]-()`, `<props>` is `n.p` or
    /// `(n.p, n.q, …)` and `<kind>` is `UNIQUE`, `NOT NULL`, `NODE KEY`,
    /// `RELATIONSHIP KEY` or `:: <type>` (`TYPED <type>`). The older `ON … ASSERT …`
    /// spelling is accepted for nodes.
    pub(super) fn parse_create_constraint(&mut self) -> Result<Clause> {
        let name = if self.at_ident() && !self.is_kw("IF") && !self.is_kw("FOR") && !self.is_kw("ON") {
            Some(self.ident()?)
        } else {
            None
        };
        let if_not_exists = if self.eat_kw("IF") {
            self.expect_kw("NOT")?;
            self.expect_kw("EXISTS")?;
            true
        } else {
            false
        };
        if !self.eat_kw("FOR") {
            self.expect_kw("ON")?;
        }
        self.expect(Tok::LParen, "'('")?;
        let (entity, var, label) = if self.eat(&Tok::RParen) {
            // `()-[r:TYPE]-()`, in any direction.
            let offset = self.offset();
            let rel = self.parse_rel_pattern()?;
            self.expect(Tok::LParen, "'('")?;
            self.expect(Tok::RParen, "')'")?;
            match (rel.var, rel.types.len(), &rel.props, &rel.length) {
                (Some(var), 1, None, None) => (IndexEntity::Relationship, var, rel.types[0].clone()),
                _ => {
                    return Err(Error::syntax(
                        "a relationship constraint needs a variable and one type, as in ()-[r:TYPE]-()",
                        offset,
                    ));
                }
            }
        } else {
            let var = self.ident()?;
            self.expect(Tok::Colon, "':' and a label")?;
            let label = self.ident()?;
            self.expect(Tok::RParen, "')'")?;
            (IndexEntity::Node, var, label)
        };
        if !self.eat_kw("REQUIRE") {
            self.expect_kw("ASSERT")?;
        }
        let mut properties = Vec::new();
        let list = self.eat(&Tok::LParen);
        loop {
            let offset = self.offset();
            let owner = self.ident()?;
            if owner != var {
                return Err(Error::syntax(
                    format!("expected `{var}.<property>`, found `{owner}`"),
                    offset,
                ));
            }
            self.expect(Tok::Dot, "'.'")?;
            properties.push(self.ident()?);
            if !list || !self.eat(&Tok::Comma) {
                break;
            }
        }
        if list {
            self.expect(Tok::RParen, "')'")?;
        }
        let colons = |p: &mut Self| {
            let found = *p.peek() == Tok::Colon && *p.peek_at(1) == Tok::Colon;
            if found {
                p.advance();
                p.advance();
            }
            found
        };
        // `n.p :: T`, `n.p IS :: T` or `n.p IS TYPED T`
        let typed = colons(self) || {
            self.expect_kw("IS")?;
            self.eat_kw("TYPED") || colons(self)
        };
        let offset = self.offset();
        let kind = if typed {
            ConstraintKind::Typed(self.parse_property_type()?)
        } else if self.is_kw("NODE") || self.is_kw("RELATIONSHIP") || self.is_kw("REL") {
            // `NODE` / `RELATIONSHIP` (`REL`) before UNIQUE or KEY: must match the target.
            let word = if self.eat_kw("NODE") {
                IndexEntity::Node
            } else {
                self.advance();
                IndexEntity::Relationship
            };
            if word != entity {
                return Err(Error::syntax(
                    format!(
                        "a {} constraint on a {}",
                        word.text().to_lowercase(),
                        entity.text().to_lowercase()
                    ),
                    offset,
                ));
            }
            if self.eat_kw("UNIQUE") {
                ConstraintKind::Unique
            } else {
                self.expect_kw("KEY")?;
                ConstraintKind::Key
            }
        } else if self.eat_kw("UNIQUE") {
            ConstraintKind::Unique
        } else if self.eat_kw("NOT") {
            self.expect_kw("NULL")?;
            ConstraintKind::NotNull
        } else {
            return self.err(format!(
                "expected UNIQUE, NOT NULL, {} or :: <type>, found {}",
                ConstraintKind::Key.text(entity),
                self.describe()
            ));
        };
        Ok(Clause::CreateConstraint {
            name,
            entity,
            kind,
            label,
            properties,
            if_not_exists,
        })
    }

    /// A property type in a constraint: `INTEGER`, `LIST<STRING NOT NULL>`, a union
    /// `INTEGER | FLOAT` or `ANY<INTEGER | FLOAT>`.
    pub(super) fn parse_property_type(&mut self) -> Result<PropertyType> {
        let any = self.is_kw("ANY") && *self.peek_at(1) == Tok::Lt;
        if any {
            self.advance();
            self.advance();
        }
        let mut t = self.parse_type_part()?;
        while self.eat(&Tok::Pipe) {
            t = t.union(self.parse_type_part()?);
        }
        if any {
            self.expect(Tok::Gt, "'>'")?;
        }
        if self.is_kw("NOT") {
            return self.err("a property type constraint takes no NOT NULL; add a separate IS NOT NULL constraint");
        }
        Ok(t)
    }

    /// One member of a property type union: a scalar type or `LIST<scalar NOT NULL>`.
    pub(super) fn parse_type_part(&mut self) -> Result<PropertyType> {
        if (self.is_kw("LIST") || self.is_kw("ARRAY")) && *self.peek_at(1) == Tok::Lt {
            self.advance();
            self.advance();
            let name = self.parse_scalar_type()?;
            if !self.eat_kw("NOT") {
                return self.err("a list type in a constraint needs NOT NULL elements, as in LIST<INTEGER NOT NULL>");
            }
            self.expect_kw("NULL")?;
            self.expect(Tok::Gt, "'>'")?;
            return Ok(PropertyType::scalar(name, true).expect("a known scalar"));
        }
        let name = self.parse_scalar_type()?;
        Ok(PropertyType::scalar(name, false).expect("a known scalar"))
    }

    /// A scalar property type, by its name in [`PropertyType::SCALARS`].
    pub(super) fn parse_scalar_type(&mut self) -> Result<&'static str> {
        let zone = |p: &mut Self| -> Result<bool> {
            // `WITH TIME ZONE` / `WITHOUT TIME ZONE`
            let with = if p.eat_kw("WITH") {
                true
            } else {
                p.expect_kw("WITHOUT")?;
                false
            };
            p.expect_kw("TIME")?;
            p.expect_kw("ZONE")?;
            Ok(with)
        };
        let simple = [
            ("BOOL", "BOOLEAN"),
            ("BOOLEAN", "BOOLEAN"),
            ("STRING", "STRING"),
            ("VARCHAR", "STRING"),
            ("INT", "INTEGER"),
            ("INTEGER", "INTEGER"),
            ("INT64", "INTEGER"),
            ("INTEGER64", "INTEGER"),
            ("FLOAT", "FLOAT"),
            ("FLOAT64", "FLOAT"),
            ("DATE", "DATE"),
            ("DURATION", "DURATION"),
            ("POINT", "POINT"),
        ];
        for (kw, name) in simple {
            if self.eat_kw(kw) {
                return Ok(name);
            }
        }
        if self.eat_kw("SIGNED") {
            self.expect_kw("INTEGER")?;
            return Ok("INTEGER");
        }
        for (kw, local, zoned) in [("LOCAL", "LOCAL TIME", "LOCAL DATETIME"), ("ZONED", "ZONED TIME", "ZONED DATETIME")] {
            if self.eat_kw(kw) {
                if self.eat_kw("TIME") {
                    return Ok(local);
                }
                self.expect_kw("DATETIME")?;
                return Ok(zoned);
            }
        }
        if self.eat_kw("TIME") {
            return Ok(if zone(self)? { "ZONED TIME" } else { "LOCAL TIME" });
        }
        if self.eat_kw("TIMESTAMP") {
            return Ok(if zone(self)? { "ZONED DATETIME" } else { "LOCAL DATETIME" });
        }
        self.err(format!("expected a property type, found {}", self.describe()))
    }

    /// After `DROP INDEX`.
    pub(super) fn parse_drop_index(&mut self) -> Result<Clause> {
        let target = if self.eat_kw("ON") {
            let (label, properties) = self.parse_legacy_index_target()?;
            IndexTarget::On { label, properties }
        } else {
            IndexTarget::Name(self.ident()?)
        };
        let if_exists = if self.eat_kw("IF") {
            self.expect_kw("EXISTS")?;
            true
        } else {
            false
        };
        Ok(Clause::DropIndex { target, if_exists })
    }

    /// `:Label(prop, …)`
    pub(super) fn parse_legacy_index_target(&mut self) -> Result<(String, Vec<String>)> {
        self.expect(Tok::Colon, "':' and a label")?;
        let label = self.ident()?;
        self.expect(Tok::LParen, "'('")?;
        let mut properties = vec![self.ident()?];
        while self.eat(&Tok::Comma) {
            properties.push(self.ident()?);
        }
        self.expect(Tok::RParen, "')'")?;
        Ok((label, properties))
    }
}

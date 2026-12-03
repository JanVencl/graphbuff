//! Expressions, by precedence (see the parser's module documentation).

use super::*;

impl Parser<'_> {
    pub(super) fn parse_expr(&mut self) -> Result<Expr> {
        self.parse_or()
    }

    pub(super) fn parse_or(&mut self) -> Result<Expr> {
        let mut l = self.parse_xor()?;
        let mut d = self.tree_depth;
        while self.eat_kw("OR") {
            if d > MAX_TREE_DEPTH {
                return self.too_deep();
            }
            l = Expr::Binary(BinaryOp::Or, Box::new(l), Box::new(self.parse_xor()?));
            d = self.grow(d, self.tree_depth);
        }
        Ok(l)
    }

    pub(super) fn parse_xor(&mut self) -> Result<Expr> {
        let mut l = self.parse_and()?;
        let mut d = self.tree_depth;
        while self.eat_kw("XOR") {
            if d > MAX_TREE_DEPTH {
                return self.too_deep();
            }
            l = Expr::Binary(BinaryOp::Xor, Box::new(l), Box::new(self.parse_and()?));
            d = self.grow(d, self.tree_depth);
        }
        Ok(l)
    }

    pub(super) fn parse_and(&mut self) -> Result<Expr> {
        let mut l = self.parse_not()?;
        let mut d = self.tree_depth;
        while self.eat_kw("AND") {
            if d > MAX_TREE_DEPTH {
                return self.too_deep();
            }
            l = Expr::Binary(BinaryOp::And, Box::new(l), Box::new(self.parse_not()?));
            d = self.grow(d, self.tree_depth);
        }
        Ok(l)
    }

    pub(super) fn parse_not(&mut self) -> Result<Expr> {
        if self.eat_kw("NOT") {
            return Ok(Expr::Unary(UnaryOp::Not, Box::new(self.nested(Self::parse_not)?)));
        }
        self.parse_comparison()
    }

    pub(super) fn parse_comparison(&mut self) -> Result<Expr> {
        let first = self.parse_predicate()?;
        let mut d = self.tree_depth;
        let mut pairs: Vec<(BinaryOp, Expr)> = Vec::new();
        loop {
            if d > MAX_TREE_DEPTH {
                return self.too_deep();
            }
            let op = match self.peek() {
                Tok::Eq => BinaryOp::Eq,
                Tok::Neq => BinaryOp::Neq,
                Tok::Lt => BinaryOp::Lt,
                Tok::Le => BinaryOp::Le,
                Tok::Gt => BinaryOp::Gt,
                Tok::Ge => BinaryOp::Ge,
                Tok::RegexMatch => BinaryOp::RegexMatch,
                _ => break,
            };
            self.advance();
            let r = self.parse_predicate()?;
            // Each pair after the first adds an `AND` above the comparisons.
            d = self.grow(d, self.tree_depth);
            pairs.push((op, r));
        }
        // `a < b < c` means `a < b AND b < c`.
        let mut result: Option<Expr> = None;
        let mut left = first;
        for (op, right) in pairs {
            let cmp = Expr::Binary(op, Box::new(left), Box::new(right.clone()));
            result = Some(match result {
                None => cmp,
                Some(acc) => Expr::Binary(BinaryOp::And, Box::new(acc), Box::new(cmp)),
            });
            left = right;
        }
        Ok(result.unwrap_or(left))
    }

    pub(super) fn parse_predicate(&mut self) -> Result<Expr> {
        let mut e = self.parse_additive()?;
        let mut d = self.tree_depth;
        loop {
            if d > MAX_TREE_DEPTH {
                return self.too_deep();
            }
            if self.eat_kw("IS") {
                let negated = self.eat_kw("NOT");
                // `s IS [NOT] [NFC | NFD | NFKC | NFKD] NORMALIZED`
                let form = match self.peek() {
                    Tok::Ident(w) if self.kw_at(1, "NORMALIZED") => normal_form(w),
                    _ => None,
                };
                if form.is_some() {
                    self.advance();
                }
                if form.is_some() || self.is_kw("NORMALIZED") {
                    self.advance();
                    d = self.grow(d, 0);
                    if negated {
                        d = self.grow(d, 0);
                    }
                    let form = Expr::Literal(Value::String(form.unwrap_or("NFC").into()));
                    let test = Expr::Function {
                        name: IS_NORMALIZED.into(),
                        distinct: false,
                        args: vec![e, form],
                    };
                    e = if negated { Expr::Unary(UnaryOp::Not, Box::new(test)) } else { test };
                    continue;
                }
                self.expect_kw("NULL")?;
                d = self.grow(d, 0);
                e = Expr::IsNull {
                    expr: Box::new(e),
                    negated,
                };
            } else if self.eat_kw("IN") {
                e = Expr::Binary(BinaryOp::In, Box::new(e), Box::new(self.parse_additive()?));
                d = self.grow(d, self.tree_depth);
            } else if self.is_kw("STARTS") && self.kw_at(1, "WITH") {
                self.advance();
                self.advance();
                e = Expr::Binary(BinaryOp::StartsWith, Box::new(e), Box::new(self.parse_additive()?));
                d = self.grow(d, self.tree_depth);
            } else if self.is_kw("ENDS") && self.kw_at(1, "WITH") {
                self.advance();
                self.advance();
                e = Expr::Binary(BinaryOp::EndsWith, Box::new(e), Box::new(self.parse_additive()?));
                d = self.grow(d, self.tree_depth);
            } else if self.eat_kw("CONTAINS") {
                e = Expr::Binary(BinaryOp::Contains, Box::new(e), Box::new(self.parse_additive()?));
                d = self.grow(d, self.tree_depth);
            } else {
                return Ok(e);
            }
        }
    }

    pub(super) fn parse_additive(&mut self) -> Result<Expr> {
        let mut l = self.parse_multiplicative()?;
        let mut d = self.tree_depth;
        loop {
            if d > MAX_TREE_DEPTH {
                return self.too_deep();
            }
            let op = match self.peek() {
                Tok::Plus => BinaryOp::Add,
                Tok::Minus => BinaryOp::Sub,
                _ => return Ok(l),
            };
            self.advance();
            l = Expr::Binary(op, Box::new(l), Box::new(self.parse_multiplicative()?));
            d = self.grow(d, self.tree_depth);
        }
    }

    pub(super) fn parse_multiplicative(&mut self) -> Result<Expr> {
        let mut l = self.parse_power()?;
        let mut d = self.tree_depth;
        loop {
            if d > MAX_TREE_DEPTH {
                return self.too_deep();
            }
            let op = match self.peek() {
                Tok::Star => BinaryOp::Mul,
                Tok::Slash => BinaryOp::Div,
                Tok::Percent => BinaryOp::Mod,
                _ => return Ok(l),
            };
            self.advance();
            l = Expr::Binary(op, Box::new(l), Box::new(self.parse_power()?));
            d = self.grow(d, self.tree_depth);
        }
    }

    pub(super) fn parse_power(&mut self) -> Result<Expr> {
        let mut l = self.parse_unary()?;
        let mut d = self.tree_depth;
        while self.eat(&Tok::Caret) {
            if d > MAX_TREE_DEPTH {
                return self.too_deep();
            }
            l = Expr::Binary(BinaryOp::Pow, Box::new(l), Box::new(self.parse_unary()?));
            d = self.grow(d, self.tree_depth);
        }
        Ok(l)
    }

    pub(super) fn parse_unary(&mut self) -> Result<Expr> {
        if self.eat(&Tok::Minus) {
            if *self.peek() == Tok::Int(i64::MIN) {
                self.advance();
                self.grow(0, 0);
                return Ok(Expr::Literal(Value::Int(i64::MIN)));
            }
            return Ok(match self.nested(Self::parse_unary)? {
                Expr::Literal(Value::Int(n)) if n != i64::MIN => Expr::Literal(Value::Int(-n)),
                Expr::Literal(Value::Float(f)) => Expr::Literal(Value::Float(-f)),
                e => Expr::Unary(UnaryOp::Neg, Box::new(e)),
            });
        }
        if self.eat(&Tok::Plus) {
            return Ok(Expr::Unary(UnaryOp::Pos, Box::new(self.nested(Self::parse_unary)?)));
        }
        self.parse_postfix()
    }

    pub(super) fn parse_postfix(&mut self) -> Result<Expr> {
        let mut e = self.parse_atom()?;
        let mut d = self.tree_depth;
        loop {
            if d > MAX_TREE_DEPTH {
                return self.too_deep();
            }
            match self.peek() {
                Tok::Dot => {
                    self.advance();
                    d = self.grow(d, 0);
                    e = Expr::Property(Box::new(e), self.ident()?);
                }
                Tok::LBracket => {
                    self.advance();
                    if self.eat(&Tok::DotDot) {
                        let to = self.parse_optional_slice_end()?;
                        let r = if to.is_some() { self.tree_depth } else { 0 };
                        d = self.grow(d, r);
                        e = Expr::Slice(Box::new(e), None, to);
                    } else {
                        let a = self.parse_expr()?;
                        let mut r = self.tree_depth;
                        if self.eat(&Tok::DotDot) {
                            let to = self.parse_optional_slice_end()?;
                            if to.is_some() {
                                r = r.max(self.tree_depth);
                            }
                            d = self.grow(d, r);
                            e = Expr::Slice(Box::new(e), Some(Box::new(a)), to);
                        } else {
                            self.expect(Tok::RBracket, "']'")?;
                            d = self.grow(d, r);
                            e = Expr::Index(Box::new(e), Box::new(a));
                        }
                    }
                }
                Tok::Colon => {
                    let pipe = !self.pipe_ends_where;
                    let expr = self.parse_label_exprs(pipe)?.expect("starts with ':'");
                    d = self.grow(d, 0);
                    e = match expr.as_conjunction() {
                        Some(labels) => Expr::HasLabels(Box::new(e), labels),
                        None => Expr::HasLabelExpr(Box::new(e), expr),
                    };
                }
                _ => return Ok(e),
            }
        }
    }

    pub(super) fn parse_optional_slice_end(&mut self) -> Result<Option<Box<Expr>>> {
        if self.eat(&Tok::RBracket) {
            return Ok(None);
        }
        let e = self.parse_expr()?;
        self.expect(Tok::RBracket, "']'")?;
        Ok(Some(Box::new(e)))
    }

    pub(super) fn parse_atom(&mut self) -> Result<Expr> {
        self.nested(Self::parse_atom_at_depth)
    }

    fn parse_atom_at_depth(&mut self) -> Result<Expr> {
        match self.peek().clone() {
            Tok::Int(i64::MIN) => self.err("integer literal '9223372036854775808' is too large"),
            Tok::Int(n) => {
                self.advance();
                Ok(Expr::Literal(Value::Int(n)))
            }
            Tok::Float(f) => {
                self.advance();
                Ok(Expr::Literal(Value::Float(f)))
            }
            Tok::Str(s) => {
                self.advance();
                Ok(Expr::Literal(Value::String(s)))
            }
            Tok::Param(p) => {
                self.advance();
                Ok(Expr::Param(p))
            }
            Tok::LBracket => self.parse_list(),
            Tok::LBrace => self.parse_map_literal(),
            Tok::LParen => {
                // Either a pattern predicate `(a)-->(b)` or a parenthesized expression.
                let pattern = |_: &Self, part: &PatternPart| !part.chain.is_empty();
                if let Some(part) = self.try_pattern_part(Attempt::PatternPredicate, pattern) {
                    return Ok(Expr::PatternPredicate(Box::new(part)));
                }
                self.advance();
                let outer = std::mem::replace(&mut self.pipe_ends_where, false);
                let e = self.parse_expr();
                self.pipe_ends_where = outer;
                let e = e?;
                self.expect(Tok::RParen, "')'")?;
                Ok(e)
            }
            Tok::QuotedIdent(name) => {
                self.advance();
                Ok(Expr::Var(name))
            }
            Tok::Ident(name) => self.parse_ident_atom(name),
            _ => self.err(format!("expected an expression, found {}", self.describe())),
        }
    }

    pub(super) fn parse_ident_atom(&mut self, mut name: String) -> Result<Expr> {
        // A namespaced function: `duration.between(…)`, `datetime.fromepoch(…)`.
        let mut k = 1;
        while *self.peek_at(k) == Tok::Dot && matches!(self.peek_at(k + 1), Tok::Ident(_)) {
            k += 2;
        }
        let namespaced = k > 1 && *self.peek_at(k) == Tok::LParen;
        if namespaced {
            for _ in 0..(k - 1) / 2 {
                self.advance();
                self.advance();
                if let Tok::Ident(part) = self.peek_at(0) {
                    name.push('.');
                    name.push_str(part);
                }
            }
        }
        // Matched without lower-casing `name`, which most often is a variable's.
        let keyword = match namespaced {
            false => KEYWORDS.iter().copied().find(|kw| name.eq_ignore_ascii_case(kw)),
            true => None,
        };
        match keyword.unwrap_or("") {
            "true" => {
                self.advance();
                return Ok(Expr::Literal(Value::Bool(true)));
            }
            "false" => {
                self.advance();
                return Ok(Expr::Literal(Value::Bool(false)));
            }
            "null" => {
                self.advance();
                return Ok(Expr::Literal(Value::Null));
            }
            "case" => return self.parse_case(),
            "count"
                if *self.peek_at(1) == Tok::LParen
                    && *self.peek_at(2) == Tok::Star
                    && *self.peek_at(3) == Tok::RParen =>
            {
                for _ in 0..4 {
                    self.advance();
                }
                return Ok(Expr::CountStar);
            }
            "all" | "any" | "none" | "single"
                if *self.peek_at(1) == Tok::LParen
                    && matches!(self.peek_at(2), Tok::Ident(_) | Tok::QuotedIdent(_))
                    && self.kw_at(3, "IN") =>
            {
                let kind = match keyword {
                    Some("all") => Quantifier::All,
                    Some("any") => Quantifier::Any,
                    Some("none") => Quantifier::None,
                    _ => Quantifier::Single,
                };
                self.advance();
                self.advance();
                let var = self.ident()?;
                self.expect_kw("IN")?;
                let list = self.parse_expr()?;
                self.expect_kw("WHERE")?;
                let pred = self.parse_expr()?;
                self.expect(Tok::RParen, "')'")?;
                return Ok(Expr::Quantified {
                    kind,
                    var,
                    list: Box::new(list),
                    pred: Box::new(pred),
                });
            }
            "reduce"
                if *self.peek_at(1) == Tok::LParen
                    && matches!(self.peek_at(2), Tok::Ident(_) | Tok::QuotedIdent(_))
                    && *self.peek_at(3) == Tok::Eq =>
            {
                self.advance();
                self.advance();
                let acc = self.ident()?;
                self.expect(Tok::Eq, "'=' after the accumulator")?;
                let init = self.parse_expr()?;
                self.expect(Tok::Comma, "',' after the initial value")?;
                let var = self.ident()?;
                self.expect_kw("IN")?;
                let list = self.parse_expr()?;
                self.expect(Tok::Pipe, "'|' before the reduce expression")?;
                let expr = self.parse_expr()?;
                self.expect(Tok::RParen, "')' to close reduce")?;
                return Ok(Expr::Reduce {
                    acc,
                    init: Box::new(init),
                    var,
                    list: Box::new(list),
                    expr: Box::new(expr),
                });
            }
            "exists" | "count" | "collect" if *self.peek_at(1) == Tok::LBrace => {
                let kind = match keyword {
                    Some("exists") => SubqueryKind::Exists,
                    Some("count") => SubqueryKind::Count,
                    _ => SubqueryKind::Collect,
                };
                self.advance();
                return self.parse_subquery_expr(kind);
            }
            _ => {}
        }
        if *self.peek_at(1) == Tok::LParen {
            // Function names are case-insensitive: lower-cased in place, as they are
            // matched lower-case.
            let mut lower = name;
            lower.make_ascii_lowercase();
            self.advance();
            self.advance();
            let distinct = self.eat_kw("DISTINCT");
            let mut args = Vec::new();
            if !self.eat(&Tok::RParen) {
                args = self.parse_expr_list()?;
                self.expect(Tok::RParen, "')' to close the function call")?;
            }
            // `normalize(s, NFKD)`: the normal form is a keyword, not a variable.
            if lower == "normalize"
                && let [_, Expr::Var(name)] = args.as_slice()
                && let Some(f) = normal_form(name)
            {
                args[1] = Expr::Literal(Value::String(f.into()));
            }
            return Ok(Expr::Function {
                name: lower,
                distinct,
                args,
            });
        }
        self.advance();
        if *self.peek() == Tok::LBrace {
            return self.parse_map_projection(Expr::Var(name));
        }
        Ok(Expr::Var(name))
    }

    /// `{.key, .*, key: expr, var, …}` after the variable `base`.
    pub(super) fn parse_map_projection(&mut self, base: Expr) -> Result<Expr> {
        self.expect(Tok::LBrace, "'{'")?;
        let mut items = Vec::new();
        if !self.eat(&Tok::RBrace) {
            loop {
                if self.eat(&Tok::Dot) {
                    if self.eat(&Tok::Star) {
                        items.push(MapProjectionItem::AllProperties);
                    } else {
                        items.push(MapProjectionItem::Property(self.ident()?));
                    }
                } else if *self.peek_at(1) == Tok::Colon {
                    let key = match self.peek().clone() {
                        Tok::Str(s) => {
                            self.advance();
                            s
                        }
                        _ => self.ident()?,
                    };
                    self.advance(); // ':'
                    items.push(MapProjectionItem::Entry(key, self.parse_expr()?));
                } else {
                    items.push(MapProjectionItem::Var(self.ident()?));
                }
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
            self.expect(Tok::RBrace, "'}' to close the map projection")?;
        }
        Ok(Expr::MapProjection {
            base: Box::new(base),
            items,
        })
    }

    /// A pattern that `accept` takes (called after the pattern), or `None`, back at its start.
    pub(super) fn try_pattern_part(
        &mut self,
        attempt: Attempt,
        accept: impl Fn(&Self, &PatternPart) -> bool,
    ) -> Option<PatternPart> {
        let key = (attempt, self.pos, self.pipe_ends_where);
        if self.given_up.contains(&key) {
            return None;
        }
        match self.parse_pattern_part() {
            Ok(part) if accept(self, &part) => Some(part),
            _ => {
                self.pos = key.1;
                self.given_up.insert(key);
                None
            }
        }
    }

    /// After `[`: a pattern comprehension `[p = (a)-->(b) WHERE … | expr]`, if one starts
    /// here. It runs as `COLLECT { MATCH p = (a)-->(b) WHERE … RETURN expr }`.
    pub(super) fn try_pattern_comprehension(&mut self) -> Result<Option<Expr>> {
        let named = self.at_ident() && *self.peek_at(1) == Tok::Eq;
        if *self.peek() != Tok::LParen && !named {
            return Ok(None);
        }
        let start = self.pos;
        let pattern = |p: &Self, part: &PatternPart| {
            !part.chain.is_empty() && (p.is_kw("WHERE") || *p.peek() == Tok::Pipe)
        };
        let Some(part) = self.try_pattern_part(Attempt::PatternComprehension, pattern) else {
            return Ok(None);
        };
        let where_ = if self.eat_kw("WHERE") {
            let outer = std::mem::replace(&mut self.pipe_ends_where, true);
            let w = self.parse_expr();
            self.pipe_ends_where = outer;
            Some(w?)
        } else {
            None
        };
        self.expect(Tok::Pipe, "'|' in the pattern comprehension")?;
        let expr = self.parse_expr()?;
        let mut names: Vec<String> = Vec::new();
        for t in &self.toks[start..self.pos] {
            if let Tok::Ident(n) | Tok::QuotedIdent(n) = &t.tok
                && !names.contains(n)
            {
                names.push(n.clone());
            }
        }
        self.expect(Tok::RBracket, "']' to close the pattern comprehension")?;
        let query = Query {
            parts: vec![SingleQuery {
                clauses: vec![
                    Clause::Match {
                        optional: false,
                        patterns: vec![part],
                        search: None,
                        where_,
                    },
                    Clause::Return(Projection {
                        distinct: false,
                        star: false,
                        items: vec![ProjectionItem {
                            expr,
                            alias: "\u{0}value".into(),
                        }],
                        order_by: Vec::new(),
                        skip: None,
                        limit: None,
                        where_: None,
                    }),
                ],
            }],
            union_all: false,
            mode: QueryMode::Run,
        };
        Ok(Some(Expr::Subquery {
            kind: SubqueryKind::Collect,
            query: Box::new(query),
            names,
        }))
    }

    pub(super) fn parse_list(&mut self) -> Result<Expr> {
        self.expect(Tok::LBracket, "'['")?;
        if let Some(e) = self.try_pattern_comprehension()? {
            return Ok(e);
        }
        if self.at_ident() && self.kw_at(1, "IN") {
            let var = self.ident()?;
            self.advance(); // IN
            let list = self.parse_expr()?;
            let filter = if self.eat_kw("WHERE") {
                let outer = std::mem::replace(&mut self.pipe_ends_where, true);
                let w = self.parse_expr();
                self.pipe_ends_where = outer;
                Some(Box::new(w?))
            } else {
                None
            };
            let map = if self.eat(&Tok::Pipe) {
                Some(Box::new(self.parse_expr()?))
            } else {
                None
            };
            self.expect(Tok::RBracket, "']'")?;
            return Ok(Expr::ListComprehension {
                var,
                list: Box::new(list),
                filter,
                map,
            });
        }
        if self.eat(&Tok::RBracket) {
            return Ok(Expr::List(Vec::new()));
        }
        let items = self.parse_expr_list()?;
        self.expect(Tok::RBracket, "']' to close the list")?;
        Ok(Expr::List(items))
    }

    pub(super) fn parse_map_literal(&mut self) -> Result<Expr> {
        self.expect(Tok::LBrace, "'{'")?;
        let mut items = Vec::new();
        if self.eat(&Tok::RBrace) {
            return Ok(Expr::Map(items));
        }
        loop {
            let key = match self.peek().clone() {
                Tok::Str(s) => {
                    self.advance();
                    s
                }
                _ => self.ident()?,
            };
            self.expect(Tok::Colon, "':' after map key")?;
            items.push((key, self.parse_expr()?));
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(Tok::RBrace, "'}' to close the map")?;
        Ok(Expr::Map(items))
    }

    pub(super) fn parse_case(&mut self) -> Result<Expr> {
        self.expect_kw("CASE")?;
        let subject = if self.is_kw("WHEN") {
            None
        } else {
            Some(Box::new(self.parse_expr()?))
        };
        let mut whens = Vec::new();
        while self.eat_kw("WHEN") {
            let w = self.parse_expr()?;
            self.expect_kw("THEN")?;
            whens.push((w, self.parse_expr()?));
        }
        if whens.is_empty() {
            return self.err("CASE requires at least one WHEN branch");
        }
        let else_ = if self.eat_kw("ELSE") {
            Some(Box::new(self.parse_expr()?))
        } else {
            None
        };
        self.expect_kw("END")?;
        Ok(Expr::Case {
            subject,
            whens,
            else_,
        })
    }
}

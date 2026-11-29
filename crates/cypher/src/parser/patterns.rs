//! Node and relationship patterns.

use super::*;

impl Parser<'_> {
    pub(super) fn parse_pattern_list(&mut self) -> Result<Vec<PatternPart>> {
        let mut out = vec![self.parse_pattern_part()?];
        while self.eat(&Tok::Comma) {
            out.push(self.parse_pattern_part()?);
        }
        Ok(out)
    }

    pub(super) fn parse_pattern_part(&mut self) -> Result<PatternPart> {
        let var = if self.at_ident() && *self.peek_at(1) == Tok::Eq {
            let v = self.ident()?;
            self.advance();
            Some(v)
        } else {
            None
        };
        let shortest = if *self.peek_at(1) == Tok::LParen && self.is_kw("shortestPath") {
            Some(Shortest::One)
        } else if *self.peek_at(1) == Tok::LParen && self.is_kw("allShortestPaths") {
            Some(Shortest::All)
        } else {
            None
        };
        if shortest.is_some() {
            self.advance();
            self.advance();
        }
        let start = self.parse_node_pattern()?;
        let mut chain = Vec::new();
        while *self.peek() == Tok::Minus
            || (*self.peek() == Tok::Lt && *self.peek_at(1) == Tok::Minus)
        {
            let rel = self.parse_rel_pattern()?;
            let node = self.parse_node_pattern()?;
            chain.push((rel, node));
        }
        if shortest.is_some() {
            self.expect(Tok::RParen, "')' to close shortestPath(...)")?;
            if chain.len() != 1 {
                return self.err("shortestPath(...) needs a pattern with exactly one relationship");
            }
            if chain[0].0.length.is_some_and(|l| l.min > 1) {
                return self.err("shortestPath(...) only supports a minimum length of 0 or 1");
            }
        }
        Ok(PatternPart {
            var,
            start,
            chain,
            shortest,
        })
    }

    pub(super) fn parse_node_pattern(&mut self) -> Result<NodePattern> {
        self.expect(Tok::LParen, "'(' to start a node pattern")?;
        let var = if self.at_ident() {
            Some(self.ident()?)
        } else {
            None
        };
        let (labels, label_expr) = match self.parse_label_exprs(true)? {
            None => (Vec::new(), None),
            Some(e) => match e.as_conjunction() {
                Some(labels) => (labels, None),
                None => (e.required(), Some(e)),
            },
        };
        let props = self.parse_pattern_props()?;
        self.expect(Tok::RParen, "')' to close the node pattern")?;
        Ok(NodePattern {
            var,
            labels,
            label_expr,
            props,
        })
    }

    pub(super) fn parse_pattern_props(&mut self) -> Result<Option<Expr>> {
        match self.peek().clone() {
            Tok::LBrace => Ok(Some(self.parse_map_literal()?)),
            Tok::Param(p) => {
                self.advance();
                Ok(Some(Expr::Param(p)))
            }
            _ => Ok(None),
        }
    }

    pub(super) fn parse_rel_pattern(&mut self) -> Result<RelPattern> {
        let left = self.eat(&Tok::Lt);
        self.expect(Tok::Minus, "'-'")?;
        let (mut var, mut types, mut type_expr, mut props, mut length) = (None, Vec::new(), None, None, None);
        if self.eat(&Tok::LBracket) {
            if self.at_ident() {
                var = Some(self.ident()?);
            }
            if let Some(e) = self.parse_label_exprs(true)? {
                match e.as_disjunction() {
                    Some(t) => types = t,
                    None => type_expr = Some(e),
                }
            }
            if self.eat(&Tok::Star) {
                let min = self.eat_uint();
                length = Some(if self.eat(&Tok::DotDot) {
                    VarLength {
                        min: min.unwrap_or(1),
                        max: self.eat_uint(),
                    }
                } else {
                    match min {
                        Some(n) => VarLength {
                            min: n,
                            max: Some(n),
                        },
                        None => VarLength { min: 1, max: None },
                    }
                });
            }
            props = self.parse_pattern_props()?;
            self.expect(Tok::RBracket, "']' to close the relationship pattern")?;
        }
        self.expect(Tok::Minus, "'-'")?;
        let right = self.eat(&Tok::Gt);
        let direction = match (left, right) {
            (true, false) => RelDirection::Left,
            (false, true) => RelDirection::Right,
            // `<-->` points both ways, which openCypher reads as either direction.
            (false, false) | (true, true) => RelDirection::Both,
        };
        Ok(RelPattern {
            var,
            types,
            type_expr,
            direction,
            props,
            length,
        })
    }

    pub(super) fn eat_uint(&mut self) -> Option<u64> {
        if let Tok::Int(n) = self.peek().clone() {
            if n < 0 {
                return None;
            }
            let n = n as u64;
            self.advance();
            Some(n)
        } else {
            None
        }
    }
}

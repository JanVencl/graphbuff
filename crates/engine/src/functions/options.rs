//! The options map that some functions take as their last argument.

use std::collections::BTreeMap;

use graphbuff_core::{Error, Result, Value};

/// The options given to a function. Every error names the function and lists the options
/// it takes.
pub(super) struct Options<'a> {
    function: &'static str,
    allowed: &'static [&'static str],
    /// `None` when no options were given.
    given: Option<&'a BTreeMap<String, Value>>,
}

impl<'a> Options<'a> {
    /// The options in `arg`, of which `function` takes those in `allowed`. A missing or null
    /// `arg` has none, and so has an option that is null: its default holds.
    pub fn new(
        function: &'static str,
        allowed: &'static [&'static str],
        arg: Option<&'a Value>,
    ) -> Result<Self> {
        let given = match arg {
            None | Some(Value::Null) => None,
            Some(Value::Map(m)) => Some(&**m),
            Some(o) => {
                let expected = allowed.join(", ");
                return Err(Error::Type(format!(
                    "{function}(): the options must be a map, not {} (options: {expected})",
                    o.type_name()
                )));
            }
        };
        let options = Options {
            function,
            allowed,
            given,
        };
        match given.and_then(|m| m.keys().find(|k| !allowed.contains(&k.as_str()))) {
            Some(unknown) => Err(Error::Semantic(
                options.message(&format!("unknown option `{unknown}`")),
            )),
            None => Ok(options),
        }
    }

    fn message(&self, problem: &str) -> String {
        format!(
            "{}(): {problem} (options: {})",
            self.function,
            self.allowed.join(", ")
        )
    }

    /// The error for a value of option `key` that is not `expected`.
    fn wrong(&self, key: &str, expected: &str, got: &Value) -> Error {
        match got {
            Value::String(s) => Error::Semantic(
                self.message(&format!("option `{key}` must be {expected}, not '{s}'")),
            ),
            o => Error::Type(self.message(&format!(
                "option `{key}` must be {expected}, not {}",
                o.type_name()
            ))),
        }
    }

    /// Option `key`, if it is given and not null.
    pub fn get(&self, key: &str) -> Option<&'a Value> {
        debug_assert!(
            self.allowed.contains(&key),
            "`{key}` is not an option of {}()",
            self.function
        );
        self.given?.get(key).filter(|v| !v.is_null())
    }

    /// The first option that is given and not null.
    pub fn first_given(&self) -> Option<&'a str> {
        let mut given = self.given?.iter().filter(|(_, v)| !v.is_null());
        given.next().map(|(name, _)| name.as_str())
    }

    /// Option `key`, a string.
    pub fn string(&self, key: &str) -> Result<Option<&'a str>> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::String(s)) => Ok(Some(s)),
            Some(o) => Err(self.wrong(key, "a string", o)),
        }
    }

    /// Option `key`, true or false.
    pub fn boolean(&self, key: &str) -> Result<Option<bool>> {
        self.converted(key, "true or false", |v| match v {
            Value::Bool(b) => Some(*b),
            _ => None,
        })
    }

    /// Option `key`, an integer above zero.
    pub fn positive(&self, key: &str) -> Result<Option<usize>> {
        const EXPECTED: &str = "an integer above zero";
        match self.get(key) {
            None => Ok(None),
            Some(Value::Int(n @ 1..)) => Ok(Some(usize::try_from(*n).unwrap_or(usize::MAX))),
            Some(Value::Int(n)) => Err(Error::Semantic(
                self.message(&format!("option `{key}` must be {EXPECTED}, not {n}")),
            )),
            Some(o) => Err(self.wrong(key, EXPECTED, o)),
        }
    }

    /// Option `key`, a list of strings.
    pub fn strings(&self, key: &str) -> Result<Option<Vec<&'a str>>> {
        const EXPECTED: &str = "a list of strings";
        let Some(items) = self.list(key, EXPECTED)? else {
            return Ok(None);
        };
        let strings = items.iter().map(|v| self.element(key, EXPECTED, v));
        strings.collect::<Result<_>>().map(Some)
    }

    /// Option `key`, a list of strings and nulls.
    pub fn strings_or_nulls(&self, key: &str) -> Result<Option<Vec<Option<&'a str>>>> {
        const EXPECTED: &str = "a list of strings or nulls";
        let Some(items) = self.list(key, EXPECTED)? else {
            return Ok(None);
        };
        let strings = items.iter().map(|v| match v {
            Value::Null => Ok(None),
            v => self.element(key, EXPECTED, v).map(Some),
        });
        strings.collect::<Result<_>>().map(Some)
    }

    fn list(&self, key: &str, expected: &str) -> Result<Option<&'a [Value]>> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::List(items)) => Ok(Some(items)),
            Some(o) => Err(self.wrong(key, expected, o)),
        }
    }

    /// The string `v` in the list of option `key`.
    fn element(&self, key: &str, expected: &str, v: &'a Value) -> Result<&'a str> {
        match v {
            Value::String(s) => Ok(s),
            o => Err(Error::Type(self.message(&format!(
                "option `{key}` must be {expected}, not one with {}",
                o.type_name()
            )))),
        }
    }

    /// Option `key`, a string among `choices`: what stands next to it there.
    pub fn choice<T: Copy>(&self, key: &str, choices: &[(&str, T)]) -> Result<Option<T>> {
        let Some(v) = self.get(key) else {
            return Ok(None);
        };
        if let Value::String(s) = v
            && let Some((_, choice)) = choices.iter().find(|(name, _)| *name == &**s)
        {
            return Ok(Some(*choice));
        }
        let names: Vec<String> = choices
            .iter()
            .map(|(name, _)| format!("'{name}'"))
            .collect();
        Err(self.wrong(key, &format!("one of {}", names.join(", ")), v))
    }

    /// Option `key`, checked and converted by `convert`: `expected` says what it takes, for
    /// the error when that gives `None`.
    pub fn parsed<T>(
        &self,
        key: &str,
        expected: &str,
        convert: impl Fn(&str) -> Option<T>,
    ) -> Result<Option<T>> {
        self.converted(key, expected, |v| match v {
            Value::String(s) => convert(s),
            _ => None,
        })
    }

    /// [`Self::parsed`] for an option that may be other than a string.
    pub fn converted<T>(
        &self,
        key: &str,
        expected: &str,
        convert: impl Fn(&Value) -> Option<T>,
    ) -> Result<Option<T>> {
        let Some(v) = self.get(key) else {
            return Ok(None);
        };
        convert(v)
            .map(Some)
            .ok_or_else(|| self.wrong(key, expected, v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(entries: &[(&str, Value)]) -> Value {
        Value::map(
            entries
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
        )
    }

    fn options(arg: Option<&Value>) -> Result<Options<'_>> {
        Options::new("ts.f", &["a", "b"], arg)
    }

    #[test]
    fn missing_and_null_options_take_their_defaults() {
        let null = map(&[("a", Value::Null)]);
        for arg in [None, Some(&Value::Null), Some(&map(&[])), Some(&null)] {
            let o = options(arg).unwrap();
            assert_eq!(o.string("a").unwrap(), None);
            assert_eq!(o.strings("a").unwrap(), None);
            assert_eq!(o.choice("a", &[("x", 1)]).unwrap(), None);
            assert_eq!(
                o.parsed("a", "a number", |s| s.parse::<i32>().ok())
                    .unwrap(),
                None
            );
        }
    }

    #[test]
    fn options_are_read_by_type() {
        let list = Value::list(vec![Value::from("x"), Value::from("y")]);
        let v = map(&[("a", Value::from("7")), ("b", list)]);
        let o = options(Some(&v)).unwrap();
        assert_eq!(o.string("a").unwrap(), Some("7"));
        assert_eq!(o.choice("a", &[("x", 1), ("7", 2)]).unwrap(), Some(2));
        assert_eq!(
            o.parsed("a", "a number", |s| s.parse::<i32>().ok())
                .unwrap(),
            Some(7)
        );
        assert_eq!(o.strings("b").unwrap(), Some(vec!["x", "y"]));
    }

    #[test]
    fn errors_name_the_function_the_option_and_those_allowed() {
        #[track_caller]
        fn check<T>(result: Result<T>, message: &str) {
            assert_eq!(result.err().expect("an error").to_string(), message);
        }
        check(
            options(Some(&Value::Int(1))),
            "TypeError: ts.f(): the options must be a map, not INTEGER (options: a, b)",
        );
        // Also when its value is null.
        check(
            options(Some(&map(&[("c", Value::Null)]))),
            "SemanticError: ts.f(): unknown option `c` (options: a, b)",
        );
        let v = map(&[("a", Value::Int(1)), ("b", Value::list(vec![Value::Null]))]);
        let o = options(Some(&v)).unwrap();
        check(
            o.string("a"),
            "TypeError: ts.f(): option `a` must be a string, not INTEGER (options: a, b)",
        );
        check(
            o.strings("a"),
            "TypeError: ts.f(): option `a` must be a list of strings, not INTEGER (options: a, b)",
        );
        check(
            o.strings("b"),
            "TypeError: ts.f(): option `b` must be a list of strings, not one with NULL (options: a, b)",
        );
        check(
            o.choice("a", &[("x", 1), ("y", 2)]),
            "TypeError: ts.f(): option `a` must be one of 'x', 'y', not INTEGER (options: a, b)",
        );
        let v = map(&[("a", Value::from("z"))]);
        let o = options(Some(&v)).unwrap();
        check(
            o.choice("a", &[("x", 1), ("y", 2)]),
            "SemanticError: ts.f(): option `a` must be one of 'x', 'y', not 'z' (options: a, b)",
        );
        check(
            o.parsed("a", "a number", |s| s.parse::<i32>().ok()),
            "SemanticError: ts.f(): option `a` must be a number, not 'z' (options: a, b)",
        );
    }
}

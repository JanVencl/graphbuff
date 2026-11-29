//! Failures sent to the client: Neo4j error codes, GQL status and diagnostic records.

use super::*;

/// A failure to report: a Neo4j error code and a message.
pub(super) struct Failure {
    pub(super) code: &'static str,
    pub(super) message: String,
}

/// The GQL status and its description for a Neo4j error code (Bolt 5.7+), by the
/// code's category: GQL's general class codes where Neo4j has no closer one.
pub(super) fn gql_status(code: &str) -> (&'static str, &'static str) {
    let category = code.split('.').nth(2).unwrap_or("");
    let title = code.split('.').nth(3).unwrap_or("");
    match (category, title) {
        ("Statement", "SyntaxError") => ("42001", "error: syntax error or access rule violation - invalid syntax"),
        ("Statement", "SemanticError" | "FeatureNotSupported") | ("Security", _) | ("Database", "DatabaseNotFound") => {
            ("42000", "error: syntax error or access rule violation")
        }
        ("Statement", _) | ("Schema", _) | ("Request", _) => ("22000", "error: data exception"),
        ("Transaction", _) => ("40000", "error: transaction rollback"),
        _ => ("50N42", "error: general processing exception - unexpected error"),
    }
}

/// The GQL classification of a Neo4j error code: `CLIENT_ERROR`, `TRANSIENT_ERROR` or
/// `DATABASE_ERROR`.
pub(super) fn classification(code: &str) -> &'static str {
    match code.split('.').nth(1) {
        Some("ClientError") => "CLIENT_ERROR",
        Some("TransientError") => "TRANSIENT_ERROR",
        _ => "DATABASE_ERROR",
    }
}

/// A GQL diagnostic record with the default operation and schema, and `extra` entries.
pub(super) fn diagnostic_record(extra: &[(&str, &str)]) -> PackValue {
    let mut m = BTreeMap::from([
        ("OPERATION".to_string(), PackValue::str("")),
        ("OPERATION_CODE".to_string(), PackValue::str("0")),
        ("CURRENT_SCHEMA".to_string(), PackValue::str("/")),
    ]);
    for (k, v) in extra {
        m.insert(k.to_string(), PackValue::str(*v));
    }
    PackValue::Map(m)
}

impl Failure {
    pub(super) fn new(code: &'static str, message: impl Into<String>) -> Failure {
        Failure {
            code,
            message: message.into(),
        }
    }

    pub(super) fn invalid(message: impl Into<String>) -> Failure {
        Failure::new(INVALID, message)
    }

    pub(super) fn from_error(e: &Error) -> Failure {
        let code = match e {
            Error::Syntax { .. } => "Neo.ClientError.Statement.SyntaxError",
            Error::Semantic(_) => "Neo.ClientError.Statement.SemanticError",
            Error::Type(_) => TYPE_ERROR,
            Error::Runtime(_) => "Neo.ClientError.Statement.ArgumentError",
            Error::Unsupported(_) => NOT_SUPPORTED,
            Error::Constraint(_) => "Neo.ClientError.Schema.ConstraintValidationFailed",
            Error::Storage(_) => "Neo.DatabaseError.General.UnknownError",
            Error::TransactionTooLarge(_) => "Neo.ClientError.Transaction.TransactionTooLarge",
            Error::Timeout(_) => TIMED_OUT,
            Error::Cancelled(_) => "Neo.ClientError.Transaction.Terminated",
            Error::MemoryLimit(_) => "Neo.TransientError.General.MemoryPoolOutOfMemoryError",
            Error::Forbidden(_) => FORBIDDEN,
        };
        Failure::new(code, e.to_string())
    }
}

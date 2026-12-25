use crate::Span;
use runmat_types::ProgramSourceId;
use std::sync::{OnceLock, RwLock};

const DEFAULT_ERROR_NAMESPACE: &str = "RunMat";
static ERROR_NAMESPACE: OnceLock<RwLock<String>> = OnceLock::new();

fn error_namespace_store() -> &'static RwLock<String> {
    ERROR_NAMESPACE.get_or_init(|| RwLock::new(DEFAULT_ERROR_NAMESPACE.to_string()))
}

pub fn set_error_namespace(namespace: &str) {
    let namespace = if namespace.trim().is_empty() {
        DEFAULT_ERROR_NAMESPACE.to_string()
    } else {
        namespace.to_string()
    };
    if let Ok(mut guard) = error_namespace_store().write() {
        *guard = namespace;
    }
}

#[derive(Debug, Clone)]
pub struct HirError {
    pub message: String,
    pub span: Option<Span>,
    pub identifier: Option<String>,
    pub kind: HirErrorKind,
    /// The source `span` is in, when lowering knows it.
    pub source: Option<ProgramSourceId>,
}

/// Structured source-lowering cause. Dynamic text consumers must not infer a
/// failed conversion from the diagnostic's presentation string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirErrorKind {
    General,
    UndefinedVariable,
}

impl HirError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            span: None,
            identifier: None,
            kind: HirErrorKind::General,
            source: None,
        }
    }

    pub fn with_span(mut self, span: Span) -> Self {
        self.span = Some(span);
        self
    }

    pub fn in_source(mut self, source: ProgramSourceId) -> Self {
        self.source.get_or_insert(source);
        self
    }

    pub fn with_identifier(mut self, identifier: impl Into<String>) -> Self {
        self.identifier = Some(identifier.into());
        self
    }

    pub fn with_kind(mut self, kind: HirErrorKind) -> Self {
        self.kind = kind;
        self
    }
}

impl std::fmt::Display for HirError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for HirError {}

impl From<String> for HirError {
    fn from(value: String) -> Self {
        HirError::new(value)
    }
}

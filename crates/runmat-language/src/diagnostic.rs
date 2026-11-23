use runmat_types::Span;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FeaSyntaxDiagnosticKind {
    Lexical,
    /// A 0.7.2 import with a kind word (`import material aluminum from …`); the message gives
    /// the list form to write.
    ImportKindWord,
    /// `function.<name>`: an imported RunMat function is named without a prefix.
    FunctionPrefix,
    ExpectedIdentifier,
    ExpectedString,
    ExpectedToken,
    ExpectedDeclaration,
    ImportAfterDeclaration,
    UnclosedBlock,
    InvalidExpression,
    /// A value's unit measures something other than what its field needs (the shared
    /// `runmat_types::physical::unit_mismatch_message`).
    UnitMismatch,
}

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeaSyntaxDiagnostic {
    pub kind: FeaSyntaxDiagnosticKind,
    pub span: Span,
    pub message: String,
    /// The stable code a design-file producer gives this diagnostic (`cad.*`, `circuit.*`,
    /// `lang.*`). Left out, the code follows from `kind`; see [`FeaSyntaxDiagnostic::stable_code`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

/// `Debug` shows `code` only when a producer gave one, so the text of a diagnostic with no code
/// (every `.fea` syntax diagnostic) reads as it did before codes existed.
impl std::fmt::Debug for FeaSyntaxDiagnostic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("FeaSyntaxDiagnostic");
        s.field("kind", &self.kind)
            .field("span", &self.span)
            .field("message", &self.message);
        if let Some(code) = &self.code {
            s.field("code", code);
        }
        s.finish()
    }
}

impl FeaSyntaxDiagnosticKind {
    /// The stable code of a diagnostic of this kind that names no code of its own.
    pub fn code(self) -> &'static str {
        match self {
            Self::Lexical => "lang.syntax.lexical",
            Self::ImportKindWord => "lang.syntax.import_kind_word",
            Self::FunctionPrefix => "lang.syntax.function_prefix",
            Self::ExpectedIdentifier => "lang.syntax.expected_identifier",
            Self::ExpectedString => "lang.syntax.expected_string",
            Self::ExpectedToken => "lang.syntax.expected_token",
            Self::ExpectedDeclaration => "lang.syntax.expected_declaration",
            Self::ImportAfterDeclaration => "lang.syntax.import_after_declaration",
            Self::UnclosedBlock => "lang.syntax.unclosed_block",
            Self::InvalidExpression => "lang.syntax.invalid_expression",
            Self::UnitMismatch => "lang.value.unit",
        }
    }
}

impl FeaSyntaxDiagnostic {
    /// A diagnostic with the stable code `code`, for the checks that read a parsed design file.
    pub fn coded(code: &str, span: Span, message: impl Into<String>) -> Self {
        FeaSyntaxDiagnostic {
            kind: FeaSyntaxDiagnosticKind::InvalidExpression,
            span,
            message: message.into(),
            code: Some(code.to_string()),
        }
    }

    /// The diagnostic's stable code: the one its producer gave it, or its kind's.
    pub fn stable_code(&self) -> &str {
        self.code.as_deref().unwrap_or(self.kind.code())
    }
}

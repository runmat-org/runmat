use crate::lexical::{FeaKeyword, FeaTokenKind};
use crate::syntax::{FeaDeclarationKind, FeaExpressionKind, FeaName};
use runmat_types::Span;

pub(super) enum BlockMemberEnd {
    Nested(usize),
    Statement(usize),
    Close(usize),
}

pub(super) fn declaration_kind(keyword: FeaKeyword) -> Option<FeaDeclarationKind> {
    Some(match keyword {
        FeaKeyword::Geometry => FeaDeclarationKind::Geometry,
        FeaKeyword::Mesh => FeaDeclarationKind::Mesh,
        FeaKeyword::Material => FeaDeclarationKind::Material,
        FeaKeyword::Model => FeaDeclarationKind::Model,
        FeaKeyword::Study => FeaDeclarationKind::Study,
        FeaKeyword::Sweep => FeaDeclarationKind::Sweep,
        FeaKeyword::Execution => FeaDeclarationKind::Execution,
        FeaKeyword::Table => FeaDeclarationKind::Table,
        _ => return None,
    })
}

/// The kind words of the 0.7.2 `.fea` import (`import material aluminum from …`), which
/// 0.7.4 reports with the list form to write.
pub(super) fn is_import_kind_word(kind: FeaTokenKind) -> bool {
    matches!(
        kind,
        FeaTokenKind::Keyword(
            FeaKeyword::Geometry
                | FeaKeyword::Mesh
                | FeaKeyword::Material
                | FeaKeyword::Model
                | FeaKeyword::Study
                | FeaKeyword::Sweep
                | FeaKeyword::Execution
                | FeaKeyword::Function
        )
    )
}

pub(super) fn is_name_token(kind: FeaTokenKind) -> bool {
    matches!(kind, FeaTokenKind::Identifier | FeaTokenKind::Keyword(_))
}

pub(super) fn is_quantity_value(kind: &FeaExpressionKind) -> bool {
    matches!(
        kind,
        FeaExpressionKind::Number(_) | FeaExpressionKind::List(_) | FeaExpressionKind::Group(_)
    )
}

pub(super) fn starts_expression(kind: FeaTokenKind) -> bool {
    is_name_token(kind)
        || matches!(
            kind,
            FeaTokenKind::Number
                | FeaTokenKind::String
                | FeaTokenKind::LeftParen
                | FeaTokenKind::LeftBracket
                | FeaTokenKind::LeftBrace
                | FeaTokenKind::Plus
                | FeaTokenKind::Minus
        )
}

pub(super) fn continues_on_next_line(kind: FeaTokenKind) -> bool {
    matches!(
        kind,
        FeaTokenKind::Equal
            | FeaTokenKind::EqualEqual
            | FeaTokenKind::BangEqual
            | FeaTokenKind::Less
            | FeaTokenKind::LessEqual
            | FeaTokenKind::Greater
            | FeaTokenKind::GreaterEqual
            | FeaTokenKind::Plus
            | FeaTokenKind::Minus
            | FeaTokenKind::Star
            | FeaTokenKind::Slash
            | FeaTokenKind::Caret
            | FeaTokenKind::Range
            | FeaTokenKind::Comma
            | FeaTokenKind::Colon
            | FeaTokenKind::PlusMinus
    )
}

pub(super) fn missing_name(span: Span) -> FeaName {
    FeaName {
        text: String::new(),
        span,
    }
}

pub(crate) fn decode_string(source: &str) -> String {
    let value = source
        .strip_prefix(['"', '\''])
        .and_then(|value| value.strip_suffix(['"', '\'']))
        .unwrap_or(source);
    let mut decoded = String::with_capacity(value.len());
    let mut chars = value.chars();
    while let Some(current) = chars.next() {
        if current != '\\' {
            decoded.push(current);
            continue;
        }
        match chars.next() {
            Some('n') => decoded.push('\n'),
            Some('r') => decoded.push('\r'),
            Some('t') => decoded.push('\t'),
            Some(next) => decoded.push(next),
            None => decoded.push('\\'),
        }
    }
    decoded
}

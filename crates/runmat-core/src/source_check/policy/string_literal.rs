//! Rewrite a statically resolved conversion of one character literal.
use super::{diagnostic, Severity, ToggleSettings};
use runmat_hir::{CallKind, HirDiagnostic, LoweringResult, StringLiteral};
use runmat_lexer::{tokenize_detailed, Token};
use runmat_types::CallSyntax;

pub(super) const CHECK: &str = "STRQUOT";

pub(super) fn append(
    text: &str,
    lowering: Option<&LoweringResult>,
    rule: &ToggleSettings,
    diagnostics: &mut Vec<HirDiagnostic>,
) {
    if rule.enabled == Some(false) {
        return;
    }
    let Some(lowering) = lowering else { return };
    let Some(primary) = lowering.assembly.primary_source else {
        return;
    };
    for call in &lowering.hir_index.calls {
        if call.source != Some(primary)
            || call.syntax != CallSyntax::Plain
            || !matches!(&call.kind, CallKind::Builtin(name) if name.0 == "string")
        {
            continue;
        }
        let Some(replacement) = text.get(call.span.start..call.span.end).and_then(literal) else {
            continue;
        };
        diagnostics.push(
            diagnostic(
                CHECK,
                rule.severity.unwrap_or(Severity::Info),
                &rule.message_text,
                call.span,
                || "Use a double-quoted literal instead of converting a character vector.".into(),
            )
            .with_suggestion(call.span, replacement, "Use a string literal."),
        );
    }
}

fn literal(call: &str) -> Option<String> {
    let mut head = call.strip_prefix("string")?.trim_start_matches([' ', '\t']);
    head = head.strip_prefix('(')?.trim_start_matches([' ', '\t']);
    while let Some(inner) = head.strip_prefix('(') {
        head = inner.trim_start_matches([' ', '\t']);
    }
    if !head.starts_with('\'') {
        return None;
    }
    let tokens = tokenize_detailed(call);
    let [name, open, argument @ .., close] = tokens.as_slice() else {
        return None;
    };
    if name.lexeme != "string"
        || open.token != Token::LParen
        || close.token != Token::RParen
        || name.start != 0
        || close.end != call.len()
        || !tokens.windows(2).all(|pair| {
            call.get(pair[0].end..pair[1].start)
                .is_some_and(|gap| gap.bytes().all(|byte| matches!(byte, b' ' | b'\t')))
        })
    {
        return None;
    }
    // Strip redundant parentheses around the single literal, without
    // swallowing comments, continuation markers, separators or other code.
    let mut argument = argument;
    while let [open, inner @ .., close] = argument {
        if open.token != Token::LParen || close.token != Token::RParen {
            break;
        }
        argument = inner;
    }
    let [value] = argument else { return None };
    if value.token != Token::Str {
        return None;
    }
    let original = StringLiteral(value.lexeme.clone());
    if !original.is_character_row() {
        return None;
    }
    let original = original.runtime_text();
    let replacement = format!("\"{}\"", original.replace('"', "\"\""));
    (StringLiteral(replacement.clone()).runtime_text() == original).then_some(replacement)
}

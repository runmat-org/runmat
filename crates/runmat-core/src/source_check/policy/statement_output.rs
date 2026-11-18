use super::{diagnostic, Severity};
use runmat_hir::{HirDiagnostic, Span};
use runmat_static_analysis::source_metrics::UnsuppressedAssignment;
use serde::Deserialize;

const SCRIPT: &str = "NOPTS";
const FUNCTION: &str = "NOPRT";

pub(super) fn is_check(id: &str) -> bool {
    matches!(id, SCRIPT | FUNCTION)
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Rule {
    enabled: Option<bool>,
    severity: Option<Severity>,
    message_text: Option<String>,
}

impl Rule {
    pub(super) fn overlay(self, inherited: Self) -> Self {
        Self {
            enabled: self.enabled.or(inherited.enabled),
            severity: self.severity.or(inherited.severity),
            message_text: self.message_text.or(inherited.message_text),
        }
    }
}

pub(super) fn append(
    text: &str,
    assignments: &[UnsuppressedAssignment],
    script: &Rule,
    function: &Rule,
    diagnostics: &mut Vec<HirDiagnostic>,
) {
    for assignment in assignments {
        let (id, scope, rule) = if assignment.in_function {
            (FUNCTION, "a function", function)
        } else {
            (SCRIPT, "a script", script)
        };
        if rule.enabled == Some(false) {
            continue;
        }
        let end = assignment.end;
        let Some((start, _)) = text
            .get(..end)
            .and_then(|prefix| prefix.char_indices().next_back())
        else {
            continue;
        };
        let Some(edit) = terminator_edit(text, end) else {
            continue;
        };
        diagnostics.push(
            diagnostic(
                id,
                rule.severity.unwrap_or(Severity::Info),
                &rule.message_text,
                Span { start, end },
                || format!("Add a semicolon to hide this statement's output (in {scope})."),
            )
            .with_suggestion(edit, ";", "Terminate the assignment with a semicolon."),
        );
    }
}

fn terminator_edit(text: &str, end: usize) -> Option<Span> {
    let after = text.get(end..)?;
    let next = after.trim_start_matches([' ', '\t']);
    match next.as_bytes().first() {
        Some(b',') => {
            let comma = end + (after.len() - next.len());
            Some(Span {
                start: comma,
                end: comma + 1,
            })
        }
        None | Some(b'\r' | b'\n' | b'%') => Some(Span { start: end, end }),
        // An incomplete statement span cannot authorize inserting inside a token
        // or a continued expression. Require a concrete statement boundary.
        _ => None,
    }
}

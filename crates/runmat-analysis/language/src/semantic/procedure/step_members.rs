//! Members every analysis step accepts beside its procedure block or inside the block's braces.
use super::{header, header::ProcedureHeader, impact, lower::error};
use crate::semantic::{pending, suggestion::did_you_mean};
use crate::{CheckedFeaDeclaration, CheckedFeaStatement, CheckedFeaStatementKind, FeaDiagnostic};
use std::collections::BTreeSet;

/// The step selections the reference lists for every analysis step. `retain` and `accuracy`
/// are read from the analysis block by their own lowering.
const SELECTIONS: [&str; 2] = ["load_cases", "initial_conditions"];

/// The members written beside the procedure only.
const BESIDE: [&str; 2] = ["retain", "accuracy"];

fn assigns(statement: &CheckedFeaStatement, name: &str) -> bool {
    matches!(&statement.kind, CheckedFeaStatementKind::Assignment { target, .. }
        if target.first().is_some_and(|segment| segment == name))
}

/// The procedure's own statements followed by the step selections written beside it, so one
/// lowering reads both places. A selection written more than once is an error.
pub(super) fn procedure_statements(
    declaration: &CheckedFeaDeclaration,
    analysis: &[CheckedFeaStatement],
    procedure: &[CheckedFeaStatement],
    diagnostics: &mut Vec<FeaDiagnostic>,
) -> Option<Vec<CheckedFeaStatement>> {
    let mut statements = procedure.to_vec();
    for name in SELECTIONS {
        let mut written = procedure
            .iter()
            .chain(analysis)
            .filter(|statement| assigns(statement, name));
        if let (Some(_), Some(repeated)) = (written.next(), written.next()) {
            error(
                declaration,
                repeated.span,
                format!(
                    "`{name}` is set more than once for this step; write it once, beside the procedure or inside its braces"
                ),
                diagnostics,
            );
            return None;
        }
        statements.extend(
            analysis
                .iter()
                .filter(|statement| assigns(statement, name))
                .cloned(),
        );
    }
    Some(statements)
}

/// Reports every statement of an analysis step that no lowering reads: a misspelled name, or a
/// member written on the wrong side of the procedure's braces. `read` holds the member names the
/// procedure's lowering asked for.
pub(super) fn reject_unknown(
    declaration: &CheckedFeaDeclaration,
    procedure: &ProcedureHeader,
    analysis: &[CheckedFeaStatement],
    inside: &[CheckedFeaStatement],
    read: &BTreeSet<String>,
    diagnostics: &mut Vec<FeaDiagnostic>,
) {
    let title = format!("{} {}", procedure.family, procedure.procedure);
    let blocks: Vec<&str> = if title == "structural impact" {
        impact::BLOCKS.iter().map(|(name, _)| *name).collect()
    } else {
        vec!["turbulence"]
    };
    let members = || {
        read.iter()
            .map(String::as_str)
            .chain(blocks.iter().copied())
    };
    for statement in inside {
        let name = match &statement.kind {
            CheckedFeaStatementKind::Assignment { target, .. } => {
                match target.last().map(String::as_str) {
                    Some(name) if !read.contains(name) && !SELECTIONS.contains(&name) => name,
                    _ => continue,
                }
            }
            CheckedFeaStatementKind::Block { header, .. } => {
                match header.split_whitespace().next() {
                    Some(name) if !blocks.contains(&name) => name,
                    _ => continue,
                }
            }
            CheckedFeaStatementKind::Retain(_) => "retain",
            _ => "this statement",
        };
        let message = if BESIDE.contains(&name) {
            format!("`{name}` belongs beside the `{title}` block, not inside its braces")
        } else {
            pending::with_pending(
                format!("`{name}` is not a member of `{title}`")
                    + &did_you_mean(name, members().chain(SELECTIONS)),
                pending::procedure_member(name),
            )
        };
        error(declaration, statement.span, message, diagnostics);
    }
    for statement in analysis {
        let name = match &statement.kind {
            CheckedFeaStatementKind::Retain(_) => continue,
            CheckedFeaStatementKind::Assignment { target, .. } => {
                match target.first().map(String::as_str) {
                    Some(name) if !SELECTIONS.contains(&name) => name,
                    _ => continue,
                }
            }
            CheckedFeaStatementKind::Block {
                header,
                header_span,
                ..
            } => match header.split_whitespace().next() {
                Some(name)
                    if name != "accuracy" && header::procedure(header, *header_span).is_none() =>
                {
                    name
                }
                _ => continue,
            },
            _ => "this statement",
        };
        let message = if members().any(|member| member == name) {
            format!("`{name}` belongs inside the braces of `{title}`")
        } else {
            format!("`{name}` is not a member of an analysis step")
                + &did_you_mean(name, SELECTIONS.into_iter().chain(BESIDE).chain(members()))
        };
        error(declaration, statement.span, message, diagnostics);
    }
}

//! Members every analysis step accepts beside its procedure block or inside the block's braces.
use super::lower::error;
use crate::{CheckedFeaDeclaration, CheckedFeaStatement, CheckedFeaStatementKind, FeaDiagnostic};

/// The step selections the reference lists for every analysis step. `retain` and `accuracy`
/// are read from the analysis block by their own lowering.
const SELECTIONS: [&str; 2] = ["load_cases", "initial_conditions"];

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

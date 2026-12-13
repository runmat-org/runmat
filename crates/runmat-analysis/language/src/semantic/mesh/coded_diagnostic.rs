//! Mesh lowering diagnostics that carry their own code.
use super::{CheckedFeaDeclaration, FeaDiagnostic, FeaDiagnosticLocation, FeaDiagnosticPhase};

pub(super) fn coded(
    declaration: &CheckedFeaDeclaration,
    span: runmat_types::Span,
    code: &'static str,
    message: impl Into<String>,
    diagnostics: &mut Vec<FeaDiagnostic>,
) {
    diagnostics.push(FeaDiagnostic::error(
        code,
        message,
        FeaDiagnosticPhase::Lowering,
        Some(FeaDiagnosticLocation {
            path: declaration.module.clone(),
            span,
        }),
    ));
}

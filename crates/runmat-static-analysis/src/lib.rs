pub mod frontend;
pub mod loop_growth;
pub mod project;
pub mod semantic;
pub mod source_annotations;
pub mod source_metrics;
pub mod testing;

pub fn lint_mir_analysis(result: &runmat_hir::LoweringResult) -> Vec<runmat_hir::HirDiagnostic> {
    let mir = match runmat_mir::lowering::lower_assembly(&result.assembly) {
        Ok(mir) => mir,
        Err(err) => {
            return vec![runmat_hir::HirDiagnostic::new(
                "lint.mir.lowering_failed",
                runmat_hir::HirDiagnosticSeverity::Error,
                format!("MIR lowering failed: {}", err.message),
                err.span.unwrap_or(runmat_hir::Span { start: 0, end: 0 }),
            )
            .with_category("mir-lowering")]
        }
    };
    runmat_mir::analysis::analyze_assembly(&mir).diagnostics
}

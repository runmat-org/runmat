use super::*;

/// The shared modal kernel, with the solve inside the native CPU pool the plan admitted.
pub(super) fn execute_structural_modal_extraction(
    invocation: AnalysisKernelInvocation<'_>,
) -> AnalysisBridgeResult<Vec<AnalysisKernelOutput>> {
    runmat_analysis_execution::execute_structural_modal_kernel(invocation, |threads, solve| {
        let progress = runmat_analysis_fea::progress::capture_fea_progress_context();
        let span = tracing::Span::current();
        runmat_cpu_execution::with_cpu_pool(threads, || {
            let _progress = runmat_analysis_fea::replace_fea_progress_context(progress);
            span.in_scope(solve)
        })
        .map_err(|error| error.to_string())
    })
}

//! Observe the immutable body selected by the existing semantic-call owner.
use super::*;
use runmat_runtime::context::{RuntimeContext, RuntimeProfilerFrame};

pub(super) fn enter(
    runtime: RuntimeContext,
    function: usize,
    registry: &FunctionRegistry,
) -> Result<(RuntimeContext, Option<RuntimeProfilerFrame>), RuntimeError> {
    // Inactive collection performs no clock selection, metadata allocation,
    // definition issuance or source lookup. Existing call behavior stays owned
    // by the ordinary semantic invocation path below this observer.
    if !runtime.profiler_observes_semantic_frames() {
        return Ok((runtime, None));
    }
    let body = registry
        .get(runmat_hir::FunctionId(function))
        .ok_or_else(|| {
            mex(
                "UndefinedSemanticFunction",
                &format!("Undefined semantic function: {function}"),
            )
        })?;
    let source = if let Some(owner) = &body.selected_source_owner {
        let source = body
            .source_id
            .and_then(crate::BytecodeSourceRef::runtime)
            .ok_or_else(|| {
                runmat_runtime::build_runtime_error(
                    "profiled semantic frame lacks its selected issued source",
                )
                .with_identifier("RunMat:Profiler:CollectionFailed")
                .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
                .with_source(runmat_runtime::context::ProfilerCollectorError::InvalidSemanticSource)
                .build()
            })?;
        Some((owner.clone(), source))
    } else {
        None
    };
    let definition = runmat_value::FunctionDefinitionOwner::issue(&body.definition_owner, function);
    let (runtime, frame) = runtime.enter_semantic_profiler_frame(definition, source)?;
    Ok((runtime, Some(frame)))
}

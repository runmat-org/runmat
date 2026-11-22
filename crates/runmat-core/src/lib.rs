#![allow(clippy::result_large_err)]

#[cfg(all(test, target_arch = "wasm32"))]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

pub mod abi;
#[doc(hidden)]
pub mod build_tool;
mod callable_selection;
mod diagnostic_path;
mod error;
mod executable;
mod execution;
#[cfg(not(target_arch = "wasm32"))]
pub mod foreign_artifacts;
pub mod cluster_settings;
pub mod project_entrypoints;
#[cfg(not(target_arch = "wasm32"))]
mod foreign_unit_host;
mod fusion;
#[cfg(not(target_arch = "wasm32"))]
mod generic_native;
mod parallel_runtime;
mod profiling;
mod session;
mod source_pool;
pub mod source_check;
mod telemetry;
pub mod testing;
mod value_metadata;
mod workspace;

pub use error::{runtime_error_telemetry_failure_info, RunError, SourceCompileError};
pub use executable::*;
pub use execution::*;
#[cfg(not(target_arch = "wasm32"))]
pub use foreign_unit_host::{ForeignUnitHost, ForeignUnitRetirement};
pub use fusion::*;
pub use runmat_parser::CompatMode;
#[cfg(target_arch = "wasm32")]
pub use session::{WebAppExecutionInput, WebAppInputEffect};
#[cfg(not(target_arch = "wasm32"))]
pub use session::{
    ApprovedForegroundScriptVault, ForegroundScriptVaultChallenge, PreparedWorkerTaskHook,
};
pub use session::{
    CheckedFeaSessionSource, CompiledNumericalBenchmark, FeaCapturedDependency,
    FeaExecutionTimingKey, FeaExecutionTimingObservation, FeaExecutionTimingProfile,
    FeaTimingRoute, FeaWorkingCheckRequest, FeaWorkingSource, FeaWorkspaceCapture,
    FeaWorkspaceCheckRequest, FeaWorkspaceCheckResult, PreparedFeaWorkspacePublication,
    RunMatSession, SelectedFeaDraftAuthority, SelectedNativeSourceEvaluator, SessionGraphicsHost,
    SessionRetirement, StagedFeaWorkspacePublication, NUMERICAL_BENCHMARK_RECIPE_V1,
};
pub use telemetry::{
    TelemetryFailureInfo, TelemetryHost, TelemetryPlatformInfo, TelemetryRunConfig,
    TelemetryRunFinish, TelemetryRunGuard, TelemetrySink,
};
pub use value_metadata::{
    approximate_size_bytes, matlab_class_name, numeric_dtype_label, preview_numeric_values,
    sparse_tensor_memory_bytes, value_shape, NumericPreviewValue,
};
pub use workspace::*;

#[cfg(test)]
mod tests;

/// Test-only helper that executes a text source via `ExecutionRequest`.
#[cfg(not(target_arch = "wasm32"))]
pub fn execute_text_request_for_testing(
    session: &mut RunMatSession,
    source_text: &str,
) -> Result<RootedSessionExecutionResult, RunError> {
    let request = abi::ExecutionRequest::for_source(
        abi::SourceInput::Text {
            name: "<test>".into(),
            text: source_text.to_string(),
        },
        session.compat_mode(),
        abi::HostExecutionPolicy::default(),
        session.workspace_handle(),
    );
    let response = futures::executor::block_on(session.execute_request(request));
    let outcome = response.result?;
    let workspace = session.workspace_snapshot().map_err(RunError::Runtime)?;
    let warnings = outcome
        .diagnostics
        .iter()
        .filter(|diag| diag.severity == abi::DiagnosticSeverity::Warning)
        .map(|diag| runmat_runtime::warning_store::RuntimeWarning {
            identifier: diag.code.clone(),
            message: diag.message.clone(),
        })
        .collect();
    let error = outcome
        .diagnostics
        .iter()
        .find(|diag| diag.severity == abi::DiagnosticSeverity::Error)
        .map(|diag| {
            runmat_runtime::build_runtime_error(diag.message.clone())
                .with_identifier(diag.code.clone())
                .with_call_stack(diag.callstack.clone())
                .with_call_frames_elided(diag.callstack_elided)
                .build()
        });
    outcome.try_map_owned(
        |outcome| {
            Ok(SessionExecutionResult {
                value: outcome.flow.durable_workspace_value().cloned(),
                execution_time_ms: outcome.execution_time_ms,
                used_jit: outcome.used_jit,
                error,
                type_info: outcome.type_info,
                streams: outcome.streams,
                workspace,
                figures_touched: outcome.figures_touched,
                warnings,
                profiling: outcome.profiling,
                fusion_plan: outcome.fusion_plan,
                stdin_events: outcome.stdin_events,
            })
        },
        |error| RunError::Runtime(error.into_runtime_error()),
    )
}

pub use session::{
    admit_browser_solve, admit_worker_request, BrowserMemoryPlatform, BrowserResourceLimit,
    BrowserResourceTerm, FeaCheckEstimate, FeaExecutionPreflight, FeaGeometryExecutionHost,
    FeaStudyGeometryPreviewProgram, FeaStudyPreparationError, PreparedSerialFeaExecutionError,
    PreparedSerialFeaStudy, BROWSER_RESOURCE_LIMIT_CODE, RESOURCE_LIMIT_CODE,
    WASM32_ADDRESS_SPACE_BYTES,
};

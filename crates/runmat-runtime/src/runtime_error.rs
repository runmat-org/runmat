pub use runmat_async::{
    runtime_error as build_runtime_error, CallFrame, CallFrameDiagnosticSource,
    CallFrameSourceOwner, ErrorContext, GpuGatherRetry, RuntimeError, RuntimeErrorBuilder,
    RuntimeErrorOwner, RuntimeErrorSourceBound, RuntimeFailureOrigin, SharedRuntimeErrorSource,
};

mod cleanup;
#[cfg(test)]
mod provider_sources;
pub use cleanup::complete_with_cleanup;

/// An evaluated assertion condition failed. The originating builtin attaches
/// this cause independently of its user-selected diagnostic identifier.
#[derive(Debug, Clone, Copy, thiserror::Error)]
#[error("assertion condition failed")]
pub struct RuntimeAssertionFailure;

/// Attach an owning provider failure without erasing a nested language error.
/// Provider failures are not implicit gather-and-retry requests.
pub fn with_provider_execution_source(
    mut fallback: RuntimeError,
    source: runmat_accelerate_api::ProviderExecutionError,
) -> RuntimeError {
    let mut cursor: &(dyn std::error::Error + 'static) = &source;
    loop {
        if let Some(runtime) = cursor.downcast_ref::<RuntimeError>() {
            fallback.message = runtime.message.clone();
            fallback.identifier = runtime.identifier.clone();
            fallback.span = runtime.span;
            fallback.context = runtime.context.clone();
            fallback.failure_origin = runtime.failure_origin;
            fallback = fallback
                .with_authored_exception_causes(runtime.authored_exception_causes().cloned());
            break;
        }
        let Some(next) = cursor.source() else { break };
        cursor = next;
    }
    fallback.gpu_gather_retry = GpuGatherRetry::Never;
    fallback.source = Some(Box::new(source));
    fallback
}

/// Whether an error chain carries one of Runtime's typed execution-control
/// cancellation causes. Presentation owners use this after an outer scope has
/// retained the reason (for example, user cancellation versus a deadline).
/// Identifiers and messages are deliberately not authority for this decision.
pub fn error_has_control_cancellation_origin(error: &RuntimeError) -> bool {
    error.failure_origin() == RuntimeFailureOrigin::ExecutionControlCancellation
}

/// Construct a language-semantic runtime error in the active session's
/// namespace. Executors may attach frame and source-span information, but the
/// identifier and message are executor-neutral runtime semantics.
pub fn semantic_error(identifier: &str, message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message)
        .with_identifier(semantic_identifier(identifier))
        .build()
}

/// MATLAB R2026a's error for a name that is neither a variable nor a function
/// when the statement runs, including a variable read after `clear`.
pub fn unrecognized_name_error(name: &str) -> RuntimeError {
    build_runtime_error(format!("Unrecognized function or variable '{name}'."))
        .with_identifier("MATLAB:UndefinedFunction")
        .with_failure_origin(RuntimeFailureOrigin::LanguageEvaluation)
        .build()
}

fn semantic_identifier(identifier: &str) -> String {
    let suffix = identifier
        .split_once(':')
        .map_or(identifier, |(_, suffix)| suffix);
    let namespace =
        crate::context::legacy::error_namespace().unwrap_or_else(|| "RunMat".to_string());
    format!("{namespace}:{suffix}")
}

/// Preserve an owned operational cause under a language-semantic diagnostic.
/// The source retains its own diagnostic allocation and error chain; the
/// wrapper owns only its new message and namespace-qualified identifier.
pub fn semantic_error_with_source(
    identifier: &str,
    message: impl Into<String>,
    source: impl RuntimeErrorSourceBound,
) -> RuntimeError {
    build_runtime_error(message)
        .with_identifier(semantic_identifier(identifier))
        .with_source(source)
        .build()
}

/// Materialize the language-level exception value caught by `try`/`catch`.
///
/// Executors own control transfer and frame/source decoration; Runtime owns
/// the stable conversion from its semantic error contract to `MException`.
pub fn exception_from_error(error: impl Into<RuntimeErrorOwner>) -> runmat_value::MException {
    let original = error.into();
    let error = original.as_ref();
    let (identifier, message) = if let Some(identifier) = error.identifier() {
        (identifier.to_string(), error.message().to_string())
    } else if let Some(index) = error.message().rfind(": ") {
        let (identifier, detail) = error.message().split_at(index);
        (
            exception_identifier(identifier),
            detail.trim_start_matches(':').trim().to_string(),
        )
    } else if let Some(index) = error.message().rfind(':') {
        let (identifier, detail) = error.message().split_at(index);
        (
            exception_identifier(identifier),
            detail.trim_start_matches(':').trim().to_string(),
        )
    } else {
        (exception_identifier(""), error.message().to_string())
    };
    let stack = if error.context.call_stack.is_empty() {
        error
            .context
            .call_frames
            .iter()
            .map(|frame| frame.function.clone())
            .collect()
    } else {
        error.context.call_stack.clone()
    };
    runmat_value::MException::from_runtime_error(identifier, message, stack, original)
}

/// Record the exact frame of one failing selected instruction before its
/// executor catches or returns the error. This runs once per unwinding frame;
/// recursive calls legitimately produce equal function names and spans.
pub fn record_selected_exception_frame(
    runtime: &crate::context::RuntimeContext,
    error: &mut RuntimeError,
    selected_frame: impl FnOnce() -> Option<CallFrame>,
) {
    use crate::context::host_allocation::{HostAllocationPolicy, HostAllocationReceipt};

    if error.exception_stack_is_preserved()
        || error_has_control_cancellation_origin(error)
        // A legacy inner trace cannot be completed by attaching an outer
        // caller and falsely presenting it as the throw site.
        || (error.context.call_frames.is_empty() && !error.context.call_stack.is_empty())
        || !matches!(
            HostAllocationReceipt::policy(Some(runtime)),
            Ok(HostAllocationPolicy::Unbounded)
        )
    {
        return;
    }
    let context = &mut error.context;
    if context.call_frames.len() < runtime.callstack_limit() {
        if let Some(frame) = selected_frame() {
            context.call_frames.push(frame);
            return;
        }
        if context.call_frames.is_empty() {
            // Legacy diagnostics may still record a name in this case, but
            // the public stack cannot form an exact first row from this site.
            return;
        }
    }
    context.call_frames_elided = context.call_frames_elided.saturating_add(1);
}

/// Rethrow an exception using its original typed runtime failure when it was
/// caught from execution. User-constructed exceptions retain their public
/// identifier, message, and stack without inventing an opaque source.
pub fn error_from_exception(exception: runmat_value::MException) -> RuntimeError {
    let parts = exception.into_parts();
    let error = if let Some(original) = parts.original {
        RuntimeError::from_shared_original(original).preserve_exception_stack()
    } else {
        build_runtime_error(parts.message.into_string_unbounded())
            .with_identifier(parts.identifier.into_string_unbounded())
            .with_call_stack(parts.stack.into_strings_unbounded())
            .build()
    };
    parts.causes.retain_in_error(error)
}

/// Raise a value at the current instruction. Its previous diagnostic stays
/// available as an operational source, but executors capture a fresh stack.
pub(crate) fn throw_exception(exception: runmat_value::MException) -> RuntimeError {
    let parts = exception.into_parts();
    let mut failure = build_runtime_error(parts.message.into_string_unbounded())
        .with_identifier(parts.identifier.into_string_unbounded())
        .with_builtin("throw")
        .with_failure_origin(RuntimeFailureOrigin::LanguageEvaluation)
        .with_gpu_gather_retry(GpuGatherRetry::Never);
    if let Some(original) = parts.original {
        failure = failure.with_original_diagnostic(original);
    }
    parts.causes.retain_in_error(failure.build())
}

/// Append an authored cause through the local exception owner. This
/// keeps both input snapshots intact; only the returned value owns the new
/// list. Finite authoring needs an admitted cause-list backing.
#[doc(hidden)]
pub fn add_exception_cause_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    base: &runmat_value::MException,
    cause: &runmat_value::MException,
) -> Result<runmat_value::MException, RuntimeError> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "addCause",
        "the authored cause list has no finite allocation owner",
    )?;
    base.try_append_cause_unbounded(cause.clone())
        .map_err(|source| {
            build_runtime_error(source.to_string())
                .with_identifier("RunMat:MException:AddCause")
                .with_builtin("addCause")
                .with_gpu_gather_retry(GpuGatherRetry::Never)
                .with_source(source)
                .build()
        })
}

fn exception_identifier(identifier: &str) -> String {
    if identifier.trim().is_empty() {
        let namespace =
            crate::context::legacy::error_namespace().unwrap_or_else(|| "RunMat".to_string());
        format!("{namespace}:error")
    } else {
        identifier.trim().to_string()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayErrorKind {
    UnsupportedSchema,
    PayloadTooLarge,
    DecodeFailed,
    ExportRejected,
    ImportRejected,
}

impl ReplayErrorKind {
    pub fn identifier(self) -> &'static str {
        match self {
            Self::UnsupportedSchema => "RunMat:ReplayUnsupportedSchema",
            Self::PayloadTooLarge => "RunMat:ReplayPayloadTooLarge",
            Self::DecodeFailed => "RunMat:ReplayDecodeFailed",
            Self::ExportRejected => "RunMat:ReplayExportRejected",
            Self::ImportRejected => "RunMat:ReplayImportRejected",
        }
    }
}

pub fn replay_error(kind: ReplayErrorKind, message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message)
        .with_builtin("replay")
        .with_identifier(kind.identifier())
        .build()
}

pub fn replay_error_with_source(
    kind: ReplayErrorKind,
    message: impl Into<String>,
    source: impl crate::runtime_error::RuntimeErrorSourceBound,
) -> RuntimeError {
    build_runtime_error(message)
        .with_builtin("replay")
        .with_identifier(kind.identifier())
        .with_source(source)
        .build()
}

#[cfg(test)]
mod tests;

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
    qualified_identifier(&namespace, suffix, None)
}

fn qualified_identifier(namespace: &str, suffix: &str, builtin: Option<&str>) -> String {
    if namespace != "MATLAB" {
        return format!("{namespace}:{suffix}");
    }
    let suffix = match (builtin, suffix) {
        (Some("narginchk"), "NotEnoughInputs") => "narginchk:notEnoughInputs",
        (Some("narginchk"), "TooManyInputs") => "narginchk:tooManyInputs",
        (Some("nargoutchk"), "NotEnoughOutputs") => "nargoutchk:notEnoughOutputs",
        (Some("nargoutchk"), "TooManyOutputs") => "nargoutchk:tooManyOutputs",
        (_, "Java:Exception") => "Java:GenericException",
        (_, "NotEnoughInputs") => "minrhs",
        (_, "IndexOutOfBounds" | "UnsupportedIndexType" | "CellIndexOutOfBounds") => "badsubscript",
        (_, "CellIndexingOnNonCell" | "cell2mat:InvalidInput") => "cellRefFromNonCell",
        (_, "cell2mat:InvalidContents") => "cell2mat:MixedDataTypes",
        (_, "containers.Map:MissingKey") => "Containers:Map:NoKey",
        (_, "ArgumentValidationSize") => "validation:IncompatibleSize",
        (_, "MatrixConstruction:Shape") => "catenate:dimensionMismatch",
        (_, other) => match other.split_once(':') {
            Some((validator, "ValidationFailed")) if validator.starts_with("mustBe") => {
                return format!("MATLAB:validators:{validator}")
            }
            Some((
                "plus" | "minus" | "times" | "rdivide" | "ldivide" | "power" | "eq" | "ne" | "gt"
                | "lt" | "ge" | "le",
                "SizeMismatch",
            )) => "sizeDimensionsMustMatch",
            _ => other,
        },
    };
    format!("MATLAB:{suffix}")
}

/// Select a more specific MATLAB identifier where several failures share
/// one default descriptor. Keep the diagnostic source and context intact.
pub(crate) fn matlab_error(mut error: RuntimeError, suffix: &str) -> RuntimeError {
    if crate::context::legacy::error_namespace().as_deref() == Some("MATLAB") {
        error.identifier = Some(format!("MATLAB:{suffix}"));
    } else if error.identifier.is_none() {
        // Give both catch and the CLI a stable code before either falls
        // back to interpreting the message or using a generic diagnostic.
        error.identifier = Some(format!("RunMat:{suffix}"));
    }
    error
}

/// Use the same identifier at a catch boundary and at the session boundary.
/// Explicitly thrown identifiers belong to the caller, even with a RunMat prefix.
pub fn published_identifier(error: &RuntimeError, namespace: &str) -> Option<String> {
    let identifier = error.identifier()?;
    if matches!(
        error.context.builtin.as_deref(),
        Some("error" | "throw" | "rethrow")
    ) {
        return Some(identifier.to_owned());
    }
    let Some(suffix) = identifier.strip_prefix("RunMat:") else {
        return Some(identifier.to_owned());
    };
    if namespace == "MATLAB"
        && matches!(
            error.context.builtin.as_deref(),
            Some("webread" | "webwrite" | "websave")
        )
    {
        use crate::http::{TransportError, TransportErrorKind};
        use std::error::Error;
        let mut chain = std::iter::successors(error.source(), |cause| (*cause).source());
        if let Some(transport) = chain.find_map(|cause| cause.downcast_ref::<TransportError>()) {
            match transport.kind {
                TransportErrorKind::Status(code) => {
                    return Some(format!("MATLAB:webservices:HTTP{code}StatusCodeError"))
                }
                TransportErrorKind::Timeout => return Some("MATLAB:webservices:Timeout".into()),
                TransportErrorKind::Connect => {
                    let refused = chain.any(|cause| {
                        cause
                            .downcast_ref::<std::io::Error>()
                            .is_some_and(|io| io.kind() == std::io::ErrorKind::ConnectionRefused)
                    });
                    return Some(
                        if refused {
                            "MATLAB:webservices:ConnectionRefused"
                        } else {
                            "MATLAB:webservices:ConnectionFailed"
                        }
                        .into(),
                    );
                }
                _ => {}
            }
        }
    }
    Some(qualified_identifier(
        namespace,
        suffix,
        error.context.builtin.as_deref(),
    ))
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
        let identifier = crate::context::legacy::error_namespace()
            .and_then(|ns| published_identifier(error, &ns))
            .unwrap_or_else(|| identifier.to_owned());
        (identifier, error.message().to_string())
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
    if let Some(runtime) = crate::context::legacy::active() {
        runtime
            .state()
            .last_error
            .replace((message.clone(), identifier.clone()));
    }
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
    if error.take_omitted_throw_frame() {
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

pub fn control_cancellation_error(identifier: &str, message: &str) -> RuntimeError {
    let mut error = semantic_error_with_source(
        identifier,
        message,
        crate::execution::ExecutionServiceError::Cancelled,
    );
    // Only the actual execution-control producer establishes this origin.
    // A language failure retaining the same source must not be reclassified.
    error.failure_origin = RuntimeFailureOrigin::ExecutionControlCancellation;
    error.gpu_gather_retry = GpuGatherRetry::Never;
    error
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{RuntimeContext, RuntimeContextGuard};
    use crate::execution::RuntimeExecutionService;
    use std::error::Error;
    use std::rc::Rc;

    #[test]
    fn semantic_errors_use_the_active_session_namespace() {
        let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        let bounds = build_runtime_error("outside")
            .with_identifier("RunMat:IndexOutOfBounds")
            .build();
        assert_eq!(
            published_identifier(&bounds, "MATLAB").as_deref(),
            Some("MATLAB:badsubscript")
        );
        let authored = build_runtime_error("caller")
            .with_builtin("error")
            .with_identifier("RunMat:IndexOutOfBounds")
            .build();
        assert_eq!(
            published_identifier(&authored, "MATLAB").as_deref(),
            authored.identifier()
        );
        context.set_error_namespace("Acme");
        let _scope = RuntimeContextGuard::enter(context);

        assert_eq!(
            semantic_error("MATLAB:badsubscript", "bad index").identifier(),
            Some("Acme:badsubscript")
        );
        assert_eq!(
            semantic_error("IndexOutOfBounds", "bad index").identifier(),
            Some("Acme:IndexOutOfBounds")
        );
    }

    #[test]
    fn control_cancellation_follows_retained_runtime_owners_but_not_text() {
        let original = crate::execution::ExecutionServiceError::Cancelled.into_runtime_error();
        let retained: RuntimeErrorOwner = original.into();
        let outward = RuntimeError::from_shared_original(retained.clone());
        assert!(error_has_control_cancellation_origin(&outward));

        let coincidental = build_runtime_error("execution was cancelled")
            .with_identifier("RunMat:parallel:Cancelled")
            .with_source(std::io::Error::other("ordinary language failure"))
            .build();
        assert!(!error_has_control_cancellation_origin(&coincidental));
    }

    #[test]
    fn typed_source_alone_does_not_mint_control_origin() {
        let checkpoint = build_runtime_error("checkpoint stopped")
            .with_source(
                crate::context::host_allocation::HostAllocationError::Resource(
                    crate::context::host_effect::HostEffectAllocationError::Cancelled,
                ),
            )
            .build();
        assert!(!error_has_control_cancellation_origin(&checkpoint));
    }

    #[test]
    fn semantic_source_keeps_the_original_diagnostic_lease_until_wrapper_drop() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        };

        #[derive(Debug)]
        struct Lease(Arc<AtomicUsize>);
        impl Drop for Lease {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        context.set_error_namespace("Acme");
        let _scope = RuntimeContextGuard::enter(context);
        let drops = Arc::new(AtomicUsize::new(0));
        let original = build_runtime_error("typed inner")
            .with_identifier("Acme:Inner")
            .with_retained_diagnostic_allocation(runmat_async::RetainedDiagnosticAllocation::Owned(
                Box::new(Lease(drops.clone())),
            ))
            .build();
        let wrapped =
            semantic_error_with_source("RunMat:Workspace:LexicalPublication", "outer", original);
        assert_eq!(
            wrapped.identifier(),
            Some("Acme:Workspace:LexicalPublication")
        );
        assert_eq!(
            wrapped
                .source()
                .and_then(|source| source.downcast_ref::<RuntimeError>())
                .and_then(RuntimeError::identifier),
            Some("Acme:Inner")
        );
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(wrapped);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn caught_exception_materialization_preserves_structured_and_legacy_errors() {
        let structured = semantic_error("IndexOutOfBounds", "bad index");
        let exception = exception_from_error(structured);
        assert_eq!(exception.identifier, "RunMat:IndexOutOfBounds");
        assert_eq!(exception.message, "bad index");

        let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        context.set_error_namespace("Acme");
        let _scope = RuntimeContextGuard::enter(context.clone());
        let legacy = crate::build_runtime_error("legacy detail").build();
        let exception = exception_from_error(legacy);
        assert_eq!(exception.identifier, "Acme:error");
        assert_eq!(exception.message, "legacy detail");
        assert_eq!(
            *context.state().last_error.borrow(),
            ("legacy detail".to_string(), "Acme:error".to_string())
        );
    }

    #[test]
    fn rethrow_preserves_original_frames_policy_and_downcastable_source() {
        let original = build_runtime_error("inner failure")
            .with_identifier("RunMat:diagnostics:Inner")
            .with_builtin("source")
            .with_call_frames(vec![CallFrame {
                function: "origin".into(),
                source_id: Some(7),
                span: Some((3, 8)),
                source_owner: None,
                diagnostic_source: None,
            }])
            .with_span((3, 5).into())
            .with_phase("execution")
            .with_gpu_gather_retry(GpuGatherRetry::Never)
            .with_failure_origin(RuntimeFailureOrigin::LanguageEvaluation)
            .with_source(std::io::Error::other("typed original cause"))
            .build();
        let caught = exception_from_error(original);
        assert!(caught
            .stack
            .iter()
            .map(runmat_value::Utf8Text::as_str)
            .eq(["origin"]));
        let detail = runmat_value::MException::new(
            "RunMat:diagnostics:Detail".into(),
            "authored detail".into(),
        );
        let appended = add_exception_cause_in_context(None, &caught, &detail).unwrap();
        assert!(caught.causes.as_slice().is_empty());
        assert_ne!(appended, caught);
        assert!(RuntimeErrorOwner::ptr_eq(
            caught.original().unwrap(),
            appended.original().unwrap()
        ));
        let fresh = throw_exception(appended.clone());
        assert_eq!(fresh.identifier(), Some("RunMat:diagnostics:Inner"));
        assert_eq!(fresh.message(), "inner failure");
        assert!(fresh.span.is_none() && fresh.context.call_frames.is_empty());
        assert!(!fresh.exception_stack_is_preserved());
        let current_source = fresh
            .source()
            .unwrap()
            .downcast_ref::<SharedRuntimeErrorSource>()
            .expect("throw retains the exact prior diagnostic as a distinct source");
        assert_eq!(
            current_source.original().context.call_frames[0].source_id,
            Some(7)
        );
        assert!(current_source
            .original()
            .source()
            .unwrap()
            .is::<std::io::Error>());
        assert_eq!(
            exception_from_error(fresh).causes.as_slice().as_ptr(),
            appended.causes.as_slice().as_ptr(),
        );
        let reraised = error_from_exception(appended.clone());
        assert_eq!(reraised.identifier(), Some("RunMat:diagnostics:Inner"));
        assert_eq!(reraised.context.call_frames[0].source_id, Some(7));
        assert_eq!(reraised.context.phase.as_deref(), Some("execution"));
        assert_eq!(reraised.gpu_gather_retry, GpuGatherRetry::Never);
        assert_eq!(
            reraised.failure_origin,
            RuntimeFailureOrigin::LanguageEvaluation
        );
        let shared = reraised
            .source()
            .unwrap()
            .downcast_ref::<runmat_async::SharedRuntimeErrorSource>()
            .expect("exact original runtime error owner");
        assert!(shared.original().source().unwrap().is::<std::io::Error>());
        assert!(shared.original().authored_exception_causes().is_none());
        let recaught = exception_from_error(reraised);
        assert_eq!(recaught.causes.as_slice(), &[detail]);
        assert_eq!(
            recaught.causes.as_slice().as_ptr(),
            appended.causes.as_slice().as_ptr(),
            "catch and rethrow retain the exact appended child owner"
        );
    }

    #[test]
    fn uniquely_owned_rethrow_recovers_exact_original_without_wrapper() {
        let original = build_runtime_error("inner failure")
            .with_identifier("RunMat:diagnostics:Inner")
            .with_source(std::io::Error::other("distinctive original cause"))
            .build();
        let reraised = error_from_exception(exception_from_error(original));
        assert!(reraised.source().unwrap().is::<std::io::Error>());
    }
}

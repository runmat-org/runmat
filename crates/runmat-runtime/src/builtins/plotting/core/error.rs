pub(crate) fn plotting_error(builtin: &str, message: impl Into<String>) -> crate::RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin(builtin)
        .build()
}

pub(crate) fn plotting_error_with_source(
    builtin: &str,
    message: impl Into<String>,
    source: impl crate::runtime_error::RuntimeErrorSourceBound,
) -> crate::RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin(builtin)
        .with_source(source)
        .build()
}

/// A plot-source readback is an operational failure, not an invalid property
/// selector. The cause may be nested under the owning property error.
pub(crate) fn plot_data_export_failure(error: &crate::RuntimeError) -> bool {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(source) = current {
        if source
            .downcast_ref::<runmat_plot::plots::PlotDataExportError>()
            .is_some()
        {
            return true;
        }
        current = source.source();
    }
    false
}

/// Only platform-originated presentation failures may be ignored after a
/// figure has been mutated. Neither diagnostic text nor a caller's error
/// identifier establishes this policy.
pub(crate) fn presentation_failure_kind(
    error: &crate::RuntimeError,
) -> Option<runmat_plot::PresentationFailureKind> {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(error);
    while let Some(source) = current {
        if let Some(presentation) = source.downcast_ref::<runmat_plot::PlotPresentationError>() {
            return Some(presentation.kind());
        }
        current = source.source();
    }
    None
}

pub(crate) fn presentation_unavailable(error: &crate::RuntimeError) -> bool {
    matches!(
        presentation_failure_kind(error),
        Some(
            runmat_plot::PresentationFailureKind::Unavailable
                | runmat_plot::PresentationFailureKind::MainThreadRequired
        )
    )
}

/// Keep an owner's public wording and identifier while retaining the original
/// rendering failure for diagnostics and typed presentation classification.
pub(crate) fn with_render_cause(
    mapped: crate::RuntimeError,
    cause: crate::RuntimeError,
) -> crate::RuntimeError {
    crate::plotting_hooks::with_render_cause(mapped, cause)
}

#[cfg(test)]
#[path = "error_tests.rs"]
mod tests;

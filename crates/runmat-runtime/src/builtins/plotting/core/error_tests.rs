use super::*;

#[test]
fn plot_source_failure_classification_uses_typed_cause() {
    let spoofed = plotting_error("get", "plot source data unavailable");
    assert!(!plot_data_export_failure(&spoofed));
    let typed = plotting_error_with_source(
        "get",
        "plot source data unavailable",
        runmat_plot::plots::PlotDataExportError::SourceUnavailable("source unavailable"),
    );
    let nested = plotting_error_with_source("set", "property access failed", typed);
    assert!(plot_data_export_failure(&nested));
}

#[test]
fn only_typed_presentation_causes_are_ignored_even_when_nested() {
    let spoofed = plotting_error("plot", "plotting is unavailable on a non-main thread");
    assert!(!presentation_unavailable(&spoofed));

    let typed = plotting_error_with_source(
        "plot",
        "unchanged public diagnostic",
        runmat_plot::PlotPresentationError::MainThreadRequired,
    );
    let wrapped = plotting_error_with_source("plot", "outer", typed);
    assert_eq!(
        presentation_failure_kind(&wrapped),
        Some(runmat_plot::PresentationFailureKind::MainThreadRequired)
    );
    assert!(presentation_unavailable(&wrapped));
    let backend = plotting_error_with_source(
        "plot",
        "backend setup",
        runmat_plot::PlotPresentationError::InteractiveBackend("failed".into()),
    );
    assert!(!presentation_unavailable(&backend));
    assert_eq!(
        presentation_failure_kind(&backend),
        Some(runmat_plot::PresentationFailureKind::InteractiveBackend),
        "control plots retain their broader nonfatal setup policy"
    );
}

#[test]
fn owner_wrapper_retains_identity_and_nested_typed_cause() {
    let cause = plotting_error_with_source(
        "plot",
        "native presentation failed",
        runmat_plot::PlotPresentationError::InteractiveBackend("setup failed".into()),
    );
    let cause = crate::build_runtime_error(cause.message().to_string())
        .with_source(cause)
        .with_span((11usize, 4usize).into())
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build();
    let owner = crate::build_runtime_error("owner-specific public wording")
        .with_builtin("boxplot")
        .with_identifier("RunMat:boxplot:InternalError")
        .build();
    let wrapped = with_render_cause(owner, cause);
    assert_eq!(wrapped.message(), "owner-specific public wording");
    assert_eq!(wrapped.identifier(), Some("RunMat:boxplot:InternalError"));
    assert_eq!(wrapped.span, Some((11usize, 4usize).into()));
    assert_eq!(wrapped.gpu_gather_retry(), crate::GpuGatherRetry::Never);
    assert_eq!(
        presentation_failure_kind(&wrapped),
        Some(runmat_plot::PresentationFailureKind::InteractiveBackend)
    );
}

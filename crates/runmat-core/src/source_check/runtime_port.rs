//! The session adapter to the ordinary Core project checker and edit owner.
use super::{
    host::check_source_for_policy,
    policy::{permits_automatic_replacement, AnalyzerPolicyLoader},
    CheckTarget, CheckedDocument, SourceCheckRequest,
};
use futures::future::{select, Either};
use runmat_config::runtime::LanguageCompatMode;
use runmat_filesystem::CapturedReadScope;
use runmat_runtime::{
    context::{
        AnalyzedSource, AnalyzerConfiguration, AnalyzerDiagnostic, AnalyzerLocation,
        AnalyzerReplacement, AnalyzerSeverity, AnalyzerSourceEdits, AnalyzerSuppression,
        AnalyzerSuppressionScope, ParseTreeNode, RuntimeContext, RuntimeContextLocalId,
        RuntimeLanguageMode, RuntimeServiceFuture, RuntimeSourceAnalyzer,
    },
    RuntimeError,
};
use std::{path::PathBuf, pin::pin, sync::Weak};

pub(crate) struct CoreSourceAnalyzer(pub RuntimeContextLocalId);

fn failure(identifier: &'static str, message: impl std::fmt::Display) -> RuntimeError {
    runmat_runtime::build_runtime_error(message.to_string())
        .with_identifier(identifier)
        .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
        .build()
}

impl RuntimeSourceAnalyzer for CoreSourceAnalyzer {
    fn analyze(
        &self,
        runtime: RuntimeContext,
        paths: Vec<PathBuf>,
        search_paths: Vec<PathBuf>,
        configuration: AnalyzerConfiguration,
        provider_identity: Option<Weak<dyn Send + Sync>>,
    ) -> RuntimeServiceFuture<Result<Vec<AnalyzedSource>, RuntimeError>> {
        let original = self.0;
        Box::pin(async move {
            if runtime.local_identity() != original {
                return Err(failure(
                    "RunMat:CodeAnalyzer:SelectedSessionMismatch",
                    "source analysis belongs to another Runtime session",
                ));
            }
            let token = runtime.cancellation();
            let cancelled = || failure("RunMat:Cancelled", "source analysis was cancelled");
            if token.is_cancelled() {
                return Err(cancelled());
            }
            let language = match runtime.language_mode() {
                RuntimeLanguageMode::Matlab => LanguageCompatMode::Matlab,
                RuntimeLanguageMode::RunMat => LanguageCompatMode::RunMat,
                RuntimeLanguageMode::Strict => LanguageCompatMode::Strict,
            };
            let operation = runtime.scope(analyze_sources(
                paths,
                search_paths,
                language,
                configuration,
                provider_identity,
            ));
            match select(pin!(operation), pin!(token.cancelled())).await {
                Either::Left((result, _)) if !token.is_cancelled() => result,
                _ => Err(cancelled()),
            }
        })
    }

    fn parse_tree(
        &self,
        runtime: RuntimeContext,
        source: String,
    ) -> RuntimeServiceFuture<Result<Vec<ParseTreeNode>, RuntimeError>> {
        let original = self.0;
        Box::pin(async move {
            if runtime.local_identity() != original {
                return Err(failure(
                    "RunMat:mtree:SelectedSessionMismatch",
                    "source parsing belongs to another Runtime session",
                ));
            }
            Ok(super::parse_tree::parse_tree(&source))
        })
    }

    fn apply_source_edits(
        &self,
        runtime: RuntimeContext,
        original_provider: Weak<dyn Send + Sync>,
        request: AnalyzerSourceEdits,
    ) -> RuntimeServiceFuture<Result<(), RuntimeError>> {
        let original = self.0;
        Box::pin(async move {
            if runtime.local_identity() != original {
                return Err(failure(
                    "RunMat:CodeAnalyzer:SelectedSessionMismatch",
                    "source edits belong to another Runtime session",
                ));
            }
            runmat_runtime::context::host_allocation::require_unbounded_workspace(
                Some(&runtime),
                "fix",
                "source edit publication has no finite workspace bound",
            )?;
            runtime
                .scope(super::replacements::apply(
                    original_provider,
                    request,
                    runtime.cancellation(),
                ))
                .await
        })
    }
}

async fn analyze_sources(
    paths: Vec<PathBuf>,
    search_paths: Vec<PathBuf>,
    language: LanguageCompatMode,
    configuration: AnalyzerConfiguration,
    provider_identity: Option<Weak<dyn Send + Sync>>,
) -> Result<Vec<AnalyzedSource>, RuntimeError> {
    let files = paths.len();
    let source_error = |message: String| failure("RunMat:CodeAnalyzer:CheckFailed", message);
    let combined = paths
        .iter()
        .chain(&search_paths)
        .map(PathBuf::as_path)
        .collect::<Vec<_>>();
    let (scope, mut selected) = CapturedReadScope::capture(&combined, None)
        .map_err(|error| source_error(error.to_string()))?;
    let search_paths = selected.split_off(files);
    scope
        .run(async move {
            let mut loader = AnalyzerPolicyLoader::new(configuration)
                .await
                .map_err(|detail| failure("RunMat:CodeAnalyzer:Configuration", detail))?;
            let mut documents = Vec::with_capacity(files);
            for path in selected {
                let policy = loader
                    .for_source(&path)
                    .await
                    .map_err(|detail| failure("RunMat:CodeAnalyzer:Configuration", detail))?;
                let request = SourceCheckRequest {
                    target: CheckTarget::Script { path },
                    user_settings_json: None,
                    policy: Default::default(),
                    deny_warnings: false,
                    search_paths: search_paths.clone(),
                    input_manifest: None,
                };
                let report = check_source_for_policy(
                    request,
                    |settings| {
                        let mut resolved = settings.resolve().map_err(|error| error.to_string())?;
                        resolved.config.language.compat = language;
                        Ok(resolved)
                    },
                    &policy,
                )
                .await
                .map_err(source_error)?;
                let [document]: [CheckedDocument; 1] =
                    report.documents.try_into().map_err(|_| {
                        source_error(
                            "selected source did not produce one diagnostic document".into(),
                        )
                    })?;
                documents.push(project(document, provider_identity.clone())?);
            }
            Ok(documents)
        })
        .await
        .map_err(|error| source_error(error.to_string()))?
}

fn project(
    document: CheckedDocument,
    provider_identity: Option<Weak<dyn Send + Sync>>,
) -> Result<AnalyzedSource, RuntimeError> {
    let mut facts = document.analyzer.ok_or_else(|| {
        failure(
            "RunMat:CodeAnalyzer:CheckFailed",
            "source analyzer facts are missing",
        )
    })?;
    let mut suppressions = facts.suppressed.into_iter().peekable();
    let mut diagnostics = Vec::with_capacity(document.diagnostics.len());
    for (index, diagnostic) in document.diagnostics.into_iter().enumerate() {
        let suppression = if suppressions
            .peek()
            .is_some_and(|value| value.index == index)
        {
            use runmat_static_analysis::source_annotations::SuppressionScope;
            suppressions.next().map(|value| AnalyzerSuppression {
                directive_line: value.directive_line,
                scope: match value.scope {
                    SuppressionScope::Line => AnalyzerSuppressionScope::Line,
                    SuppressionScope::File => AnalyzerSuppressionScope::File,
                },
            })
        } else {
            None
        };
        let point = diagnostic.primary;
        let replacement = match diagnostic.suggestions.as_slice() {
            [candidate]
                if permits_automatic_replacement(
                    diagnostic.category.as_deref(),
                    &diagnostic.code,
                ) && point.path.as_deref() == Some(document.path.as_path())
                    && candidate.span.path == point.path
                    && candidate.span.source_id == point.source_id
                    && candidate.span.start <= candidate.span.end =>
            {
                Some(AnalyzerReplacement {
                    range: candidate.span.start..candidate.span.end,
                    text: candidate.replacement.clone(),
                })
            }
            _ => None,
        };
        let location = match (point.line, point.column, point.end_line, point.end_column) {
            (Some(start_line), Some(start_column), Some(end_line), Some(end_column)) => {
                Some(AnalyzerLocation {
                    start_line,
                    start_column,
                    end_line,
                    end_column,
                })
            }
            _ => None,
        };
        let severity = match diagnostic.severity {
            "error" => AnalyzerSeverity::Error,
            "warning" => AnalyzerSeverity::Warning,
            "information" => AnalyzerSeverity::Information,
            "help" => AnalyzerSeverity::Help,
            _ => {
                return Err(failure(
                    "RunMat:CodeAnalyzer:CheckFailed",
                    "unknown diagnostic severity",
                ))
            }
        };
        diagnostics.push(AnalyzerDiagnostic {
            code: diagnostic.code,
            message: diagnostic.message,
            severity,
            source: point.path,
            location,
            multiline: facts.multiline.remove(&index).unwrap_or_default(),
            replacement,
            suppression,
        });
    }
    Ok(AnalyzedSource {
        path: document.path,
        source_revision: facts.source_revision,
        provider_identity,
        diagnostics,
        complexity: facts.complexity,
    })
}

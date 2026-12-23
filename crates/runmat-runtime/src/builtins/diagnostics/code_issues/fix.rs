//! Select checked issues, then ask the analyzer service to publish exact edits.
mod results;
mod selection;

use super::{
    issue_rows::{Region, Row, Severity},
    report_object, text, CLASS,
};
use crate::{
    builtins::common::fs::path_to_string,
    call::BuiltinArguments,
    context::{
        host_allocation::require_unbounded_workspace, AnalyzedSource, AnalyzerConfiguration,
        AnalyzerDiagnostic, AnalyzerPathMode, AnalyzerReplacement, AnalyzerSeverity,
        AnalyzerSourceEdits, RuntimeContext,
    },
    execution::RootedValueSequence,
    BuiltinResult, RuntimeError,
};
use runmat_value::{AnalyzerSourceRevision, Value, ValueSequence};
use std::{
    collections::{BTreeMap, HashMap},
    path::PathBuf,
};

const NAME: &str = "fix";
const PUBLICATION_UNCONFIRMED: &str = "RunMat:CodeAnalyzer:FixPublicationUnconfirmed";

fn invalid(detail: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("fix: {detail}"))
        .with_builtin(NAME)
        .with_identifier("RunMat:CodeAnalyzer:InvalidFixRequest")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn selected_provider_mismatch(detail: &'static str) -> RuntimeError {
    crate::build_runtime_error(format!("fix: {detail}; run codeIssues again"))
        .with_builtin(NAME)
        .with_identifier("RunMat:CodeAnalyzer:SelectedProviderMismatch")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn after_publication(id: &'static str, detail: &'static str, cause: RuntimeError) -> RuntimeError {
    crate::build_runtime_error(format!(
        "fix: {detail} Run codeIssues again before retrying."
    ))
    .with_builtin(NAME)
    .with_identifier(id)
    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
    .with_source(cause)
    .build()
}

fn reports_match_provider(
    reports: &[AnalyzedSource],
    original: &std::sync::Weak<dyn Send + Sync>,
) -> bool {
    reports.iter().all(|source| {
        source
            .provider_identity
            .as_ref()
            .is_some_and(|selected| original.ptr_eq(selected))
    })
}

#[derive(Clone)]
struct FixFailure {
    message: String,
    id: String,
}

impl FixFailure {
    fn new(id: &str, message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            id: id.into(),
        }
    }
    fn manual(path: &str) -> Self {
        Self::new(
            "MATLAB:codeanalyzer:CheckIDHasNoFix",
            format!("No automatic fix is available in '{path}'."),
        )
    }
    /// Fixes edit `.m` text only; Live Scripts and apps are left unchanged.
    fn packaged(path: &str) -> Self {
        Self::new(
            "RunMat:CodeAnalyzer:PackagedSourceFix",
            format!("Fixing issues in Live Scripts and apps is not supported: '{path}'."),
        )
    }
    fn changed() -> Self {
        Self::new(
            "RunMat:CodeAnalyzer:StaleSource",
            "The source changed after analysis. Run codeIssues again.",
        )
    }
    fn from_runtime(error: RuntimeError) -> Self {
        Self {
            message: error.message,
            id: error
                .identifier
                .unwrap_or_else(|| "RunMat:CodeAnalyzer:FixWriteFailed".into()),
        }
    }
}

#[runmat_macros::runtime_builtin(
    name = "codeIssues.fix",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    output_sequence = true,
    builtin_path = "crate::builtins::diagnostics::code_issues::fix"
)]
pub async fn fix_report_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValueSequence> {
    let count = requested_outputs.unwrap_or(1);
    let form = runmat_builtins::CODE_ISSUES_FIX_DESCRIPTOR;
    if !form.accepts_input_count(args.len())
        || form
            .output_limit(Some(args.len()))
            .is_some_and(|max| count > max)
    {
        return Err(invalid(
            "expected a report, issue selection, optional files, and at most two outputs",
        ));
    }
    let Some(Value::Object(report)) = args.first() else {
        return Err(invalid("the first argument must be a codeIssues report"));
    };
    if !report.is_class(CLASS) {
        return Err(invalid("the first argument must be a codeIssues report"));
    }
    let runtime = runtime.ok_or_else(|| invalid("an active Runtime session is required"))?;
    require_unbounded_workspace(
        Some(&runtime),
        NAME,
        "source edit publication has no finite workspace bound",
    )?;
    let evidence = report
        .analyzer_report_evidence()
        .ok_or_else(|| invalid("run codeIssues in this session before fixing source"))?;
    let source_provider_changed =
        || selected_provider_mismatch("the original source provider and session are not selected");
    let source_provider = evidence
        .live_provider_identity(&runtime.session_lease())
        .ok_or_else(source_provider_changed)?;
    let current_provider_matches = runtime
        .scope(async {
            runmat_filesystem::CapturedProviderPaths::capture(&[])
                .is_ok_and(|(selected, _)| selected.matches_provider_identity(source_provider))
        })
        .await;
    if !current_provider_matches {
        return Err(source_provider_changed());
    }
    let sources = evidence.sources();
    let paths = sources
        .iter()
        .map(|source| path_to_string(&source.path))
        .collect::<Vec<_>>();
    let rows = selection::select(&runtime, report, &args[1], args.get(2), &paths).await?;
    let configuration_name = text(
        report
            .property("CodeAnalyzerConfiguration")
            .ok_or_else(|| invalid("report has no analyzer configuration"))?,
    )?;
    let configuration_file = evidence.configuration_file().map(PathBuf::from);
    let configuration = match (configuration_name.as_str(), &configuration_file) {
        ("active", None) => AnalyzerConfiguration::Active,
        ("factory", None) => AnalyzerConfiguration::Factory,
        (_, Some(path)) => AnalyzerConfiguration::File(path.clone()),
        _ => return Err(invalid("report has no resolved analyzer configuration")),
    };
    let analyze = || {
        runtime.analyze_m_files_with_configuration(
            NAME,
            &paths,
            AnalyzerPathMode::Absolute,
            configuration.clone(),
        )
    };
    let current = analyze().await?;
    if !reports_match_provider(&current, source_provider) {
        return Err(source_provider_changed());
    }
    if current.len() != sources.len()
        || current
            .iter()
            .zip(sources)
            .any(|(current, checked)| current.path != checked.path)
    {
        return Err(invalid("the analyzer returned different source paths"));
    }
    let (failures, edited) =
        apply_selected(&runtime, source_provider, &rows, &paths, sources, &current).await?;
    if count == 0 {
        return Ok(RootedValueSequence::empty());
    }
    let output = async {
        let updated = if edited { analyze().await? } else { current };
        if !reports_match_provider(&updated, source_provider) {
            return Err(source_provider_changed());
        }
        let status =
            report_object(&runtime, updated, configuration_name, configuration_file).await?;
        let sequence = if count == 2 {
            let results = results::table(&runtime, &rows, &failures)?;
            ValueSequence::comma_separated(vec![status.value().clone(), results.value().clone()])
        } else {
            ValueSequence::single(status.value().clone())
        }
        .map_err(invalid)?;
        RootedValueSequence::in_context(sequence, &runtime)
    };
    output.await.map_err(|error| {
        if edited {
            after_publication(
                "RunMat:CodeAnalyzer:FixAppliedStatusUnavailable",
                "Source edits committed, but the updated report is unavailable.",
                error,
            )
        } else {
            error
        }
    })
}

fn is_packaged_source(path: &str) -> bool {
    std::path::Path::new(path)
        .extension()
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("mlx") || extension.eq_ignore_ascii_case("mlapp")
        })
}

type Batches = BTreeMap<usize, Vec<(usize, AnalyzerReplacement)>>;

async fn apply_selected(
    runtime: &RuntimeContext,
    source_provider: &std::sync::Weak<dyn Send + Sync>,
    rows: &[Row<'_>],
    labels: &[String],
    checked: &[AnalyzerSourceRevision],
    current: &[AnalyzedSource],
) -> BuiltinResult<(Vec<Option<FixFailure>>, bool)> {
    let service = runtime
        .service_ports()
        .source_analyzer()
        .ok_or_else(|| invalid("this session has no source analyzer"))?;
    let mut failures = vec![None; rows.len()];
    let mut batches = Batches::new();
    let mut files = HashMap::new();
    for (index, label) in labels.iter().enumerate() {
        if files.insert(label.as_str(), index).is_some() {
            return Err(invalid("the report has ambiguous source paths"));
        }
    }
    let mut available = HashMap::new();
    for (source, label) in current.iter().zip(labels) {
        for detail in &source.diagnostics {
            if let Some((key, edit)) = replacement_row(detail, source, label) {
                available
                    .entry(key)
                    .and_modify(|prior| *prior = None)
                    .or_insert(Some(edit));
            }
        }
    }
    for (index, row) in rows.iter().copied().enumerate() {
        if is_packaged_source(row.path) {
            failures[index] = Some(FixFailure::packaged(row.path));
            continue;
        }
        if !row.automatic {
            failures[index] = Some(FixFailure::manual(row.path));
            continue;
        }
        let Some(&file) = files.get(row.path) else {
            failures[index] = Some(FixFailure::manual(row.path));
            continue;
        };
        if checked[file].digest != current[file].source_revision {
            failures[index] = Some(FixFailure::changed());
            continue;
        }
        match available.get(&row).copied().flatten() {
            Some(edit) => batches.entry(file).or_default().push((index, edit.clone())),
            _ => {
                failures[index] = Some(FixFailure::new(
                    "RunMat:CodeAnalyzer:FixNoLongerAvailable",
                    "The selected issue no longer has a unique automatic replacement.",
                ))
            }
        }
    }
    let mut edited = false;
    for (file, entries) in batches {
        let (rows, edits) = entries.into_iter().unzip::<_, _, Vec<_>, Vec<_>>();
        let request = AnalyzerSourceEdits {
            path: checked[file].path.clone(),
            source_revision: checked[file].digest,
            edits,
        };
        match service
            .apply_source_edits(runtime.clone(), source_provider.clone(), request)
            .await
        {
            Ok(()) => edited = true,
            Err(error) => {
                // An uncertain commit may already be visible. It cannot be a
                // normal failed row paired with a pre-edit report.
                match error.identifier.as_deref() {
                    Some(PUBLICATION_UNCONFIRMED) => {
                        let detail = if edited {
                            "Earlier files were updated, and a later source edit might also be visible."
                        } else {
                            "Publication could not be confirmed. A source edit might be visible."
                        };
                        return Err(after_publication(PUBLICATION_UNCONFIRMED, detail, error));
                    }
                    Some("RunMat:Cancelled") if edited => {
                        return Err(after_publication(
                            "RunMat:CodeAnalyzer:FixPartiallyApplied",
                            "Earlier files were updated before cancellation.",
                            error,
                        ));
                    }
                    Some("RunMat:Cancelled") => return Err(error),
                    _ => {}
                }
                let result = FixFailure::from_runtime(error);
                for row in rows {
                    failures[row] = Some(result.clone());
                }
            }
        }
    }
    Ok((failures, edited))
}

fn replacement_row<'a>(
    detail: &'a AnalyzerDiagnostic,
    source: &AnalyzedSource,
    label: &'a str,
) -> Option<(Row<'a>, &'a AnalyzerReplacement)> {
    if detail.suppression.is_some() || detail.source.as_deref() != Some(source.path.as_path()) {
        return None;
    }
    let edit = detail.replacement.as_ref()?;
    let severity = match detail.severity {
        AnalyzerSeverity::Help | AnalyzerSeverity::Information => Severity::Information,
        AnalyzerSeverity::Warning => Severity::Warning,
        AnalyzerSeverity::Error => Severity::Error,
    };
    Some((
        Row {
            check: &detail.code,
            message: &detail.message,
            path: label,
            severity,
            automatic: true,
            region: detail.location.map(|location| Region {
                start_line: location.start_line as u64,
                end_line: location.end_line as u64,
                start_column: location.start_column as u64,
                inclusive_end_column: location.inclusive_end_column() as u64,
            }),
        },
        edit,
    ))
}

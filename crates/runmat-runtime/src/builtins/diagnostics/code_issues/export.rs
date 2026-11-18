//! Publish an existing report through the invocation's selected filesystem.
mod sarif;
mod sonar;
use super::issue_rows as report;

use std::{
    io,
    path::{Path, PathBuf},
};

use runmat_filesystem::{capture_provider_for_paths, capture_resource_lease_for_effect};
use runmat_value::ObjectInstance;

use super::{text, BuiltinArguments, BuiltinResult, RuntimeContext, RuntimeError, Value, CLASS};
use crate::execution::staged_file::{
    self, StagedCpuCooperation, StagedFileError, StagedWriteMessages,
};

const NAME: &str = "export";

fn error(message: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("export: {message}"))
        .with_builtin(NAME)
        .with_identifier("RunMat:CodeAnalyzer:InvalidReportExport")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn filesystem_error<E: std::error::Error + Send + Sync + 'static>(source: E) -> RuntimeError {
    crate::build_runtime_error(format!("export: {source}"))
        .with_builtin(NAME)
        .with_identifier("RunMat:CodeAnalyzer:ReportWriteFailed")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .with_source(source)
        .build()
}

fn stage_error(source: StagedFileError) -> RuntimeError {
    match source {
        StagedFileError::Io(source) => filesystem_error(source),
        StagedFileError::Control(error) => error,
        StagedFileError::Publication(source) => filesystem_error(source),
        StagedFileError::PublicationInterrupted(error, disposition) => {
            staged_file::interruption_error(error, disposition)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Json,
    Sarif,
    SonarQube,
}

impl Format {
    fn parse(value: &str) -> BuiltinResult<Option<Self>> {
        match value.to_ascii_lowercase().as_str() {
            "auto" => Ok(None),
            "json" => Ok(Some(Self::Json)),
            "sarif" => Ok(Some(Self::Sarif)),
            "sonarqube" => Ok(Some(Self::SonarQube)),
            other => Err(error(format_args!("unsupported file format '{other}'"))),
        }
    }

    const fn extension(self) -> &'static str {
        match self {
            Self::Json | Self::SonarQube => "json",
            Self::Sarif => "sarif",
        }
    }
}

struct Options {
    destination: PathBuf,
    format: Format,
    root: Option<PathBuf>,
}

fn path(value: &Value) -> BuiltinResult<PathBuf> {
    let value = text(value)?;
    if value.is_empty() || value.contains('\0') {
        return Err(error("a report path cannot be empty or contain NUL"));
    }
    Ok(value.into())
}

impl Options {
    fn parse(args: &BuiltinArguments) -> BuiltinResult<Self> {
        let rest = args.len() - 1;
        let named_file = !rest.is_multiple_of(2);
        let mut destination = if named_file {
            path(&args[1])?
        } else {
            PathBuf::from("codeIssues")
        };
        if destination.file_name().is_none() {
            return Err(error("specify an output filename"));
        }
        let mut format = None;
        let mut root = None;
        for index in (1 + usize::from(named_file)..args.len()).step_by(2) {
            match text(&args[index])?.to_ascii_lowercase().as_str() {
                "fileformat" if format.is_none() => {
                    format = Some(Format::parse(&text(&args[index + 1])?)?)
                }
                "sourceroot" if root.is_none() => root = Some(path(&args[index + 1])?),
                option => return Err(error(format_args!("unknown or repeated option '{option}'"))),
            }
        }
        let format = match (format.flatten(), destination.extension()) {
            (Some(format), _) => format,
            (None, Some(extension)) => Format::parse(
                extension
                    .to_str()
                    .ok_or_else(|| error("filename extension is not text"))?,
            )?
            .ok_or_else(|| error("filename extension must name a report format"))?,
            (None, None) if named_file => Format::Sarif,
            (None, None) => Format::Json,
        };
        if root.is_some() && format != Format::Sarif {
            return Err(error("SourceRoot is supported only for SARIF"));
        }
        if destination.extension().is_none() {
            destination.set_extension(format.extension());
        }
        Ok(Self {
            destination,
            format,
            root,
        })
    }
}

#[runmat_macros::runtime_builtin(
    name = "export",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::diagnostics::code_issues::export"
)]
pub(super) async fn export_builtin(
    runtime: Option<RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime =
        runtime.ok_or_else(|| error("report export requires an active Runtime session"))?;
    if crate::output_count::current_output_count_in(Some(&runtime)).is_some_and(|count| count > 0) {
        return Err(error("report export has no outputs"));
    }
    let report = match args.first() {
        Some(Value::Object(report)) if report.is_class(CLASS) => report,
        _ => return Err(error("expected a codeIssues report")),
    };
    crate::context::host_allocation::require_unbounded_workspace(
        Some(&runtime),
        NAME,
        "report export has no finite encoding workspace bound",
    )?;
    let options = Options::parse(&args)?;
    runtime
        .scope(publish(&runtime, &args[0], report, options))
        .await?;
    Ok(Value::Num(0.0))
}

async fn publish(
    runtime: &RuntimeContext,
    value: &Value,
    report: &ObjectInstance,
    options: Options,
) -> BuiltinResult<()> {
    let mut paths = vec![options.destination.as_path()];
    paths.extend(options.root.as_deref());
    let (provider, cwd) = capture_provider_for_paths(&paths).map_err(filesystem_error)?;
    let lease = capture_resource_lease_for_effect(provider.clone()).map_err(filesystem_error)?;
    let namespace = provider.path_namespace();
    let resolve = |path: &Path| {
        if namespace.is_absolute(path) {
            Ok(path.to_path_buf())
        } else {
            cwd.as_ref()
                .map(|cwd| cwd.join(path))
                .ok_or_else(|| error("relative paths require a working directory"))
        }
    };
    let destination = resolve(&options.destination)?;
    let root = options.root.as_deref().map(resolve).transpose()?;
    let check = || {
        if lease.as_ref().is_some_and(|lease| !lease.is_valid()) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "report filesystem authority was revoked",
            ));
        }
        Ok(())
    };
    let mut cooperation = StagedCpuCooperation::new(Some(runtime), NAME);
    cooperation.completed(0).await?;
    check().map_err(filesystem_error)?;
    let bytes = match options.format {
        Format::Json => {
            let encoded = crate::dispatcher::call_builtin_async_with_outputs_in_context(
                runtime,
                "jsonencode",
                std::slice::from_ref(value),
                1,
            )
            .await?;
            text(encoded.value())?.into_bytes()
        }
        Format::Sarif => sarif::encode(runtime, report, root.as_deref(), namespace).await?,
        Format::SonarQube => sonar::encode(runtime, report).await?,
    };
    let mut stage = staged_file::begin_stage(
        &mut cooperation,
        check,
        || provider.begin_staged_replace(&destination),
        "selected filesystem cannot stage a report replacement",
    )
    .await
    .map_err(stage_error)?;
    staged_file::write_stage_bytes(
        Some(runtime),
        &mut cooperation,
        NAME,
        check,
        stage.as_mut(),
        &bytes,
        StagedWriteMessages {
            no_progress: "report write made no progress",
            excess_progress: "report write exceeded the supplied byte count",
        },
    )
    .await
    .map_err(stage_error)?;
    staged_file::finish_stage(Some(runtime), &mut cooperation, NAME, check, stage)
        .await
        .map_err(stage_error)
}

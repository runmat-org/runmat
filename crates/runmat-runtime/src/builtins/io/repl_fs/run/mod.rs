//! Script-source resolution for the selected caller-workspace execution service.
#[cfg(test)]
mod tests;
use crate::builtins::common::fs::path_to_string;
use crate::builtins::common::path_search::{
    file_candidates_with_origin, find_file_with_extensions_with_origin, path_is_file,
    FileCandidateOrigin,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_builtins::{
    BuiltinErrorDescriptor, RUN_ERROR_ARG_TYPE, RUN_ERROR_EMPTY_SCRIPT, RUN_ERROR_FILE_NOT_FOUND,
    RUN_ERROR_FILE_READ, RUN_ERROR_PATH_RESOLVE, RUN_ERROR_TOO_MANY_OUTPUTS,
};
use runmat_macros::runtime_builtin;
use runmat_types::RUN_BUILTIN_NAME;
use runmat_value::Value;
use std::path::{Path, PathBuf};
const RUN_SCRIPT_EXTENSIONS: &[&str] = &[".p", ".m"];
#[derive(Debug, Clone)]
pub struct RunScriptSource {
    pub path: PathBuf,
    pub display_name: String,
    pub text: String,
    pub origin: FileCandidateOrigin,
}

/// One selected file read and its original session-issued source identity.
/// Construction stays with the shared run source chooser; callers cannot
/// replace the text or path while retaining this witness.
pub struct SelectedRunScriptSource {
    source: RunScriptSource,
    lease: crate::source_context::RuntimeSourceLease,
    revision: runmat_execution::Digest,
}

impl SelectedRunScriptSource {
    pub fn source(&self) -> &RunScriptSource {
        &self.source
    }

    pub fn lease(&self) -> &crate::source_context::RuntimeSourceLease {
        &self.lease
    }

    pub fn revision(&self) -> &runmat_execution::Digest {
        &self.revision
    }

    pub fn into_parts(self) -> (RunScriptSource, crate::source_context::RuntimeSourceLease) {
        (self.source, self.lease)
    }
}

/// Select and read once through run's existing path/pcode chooser, then issue
/// the exact file provenance in the original runtime. This does not execute it.
pub async fn resolve_selected_run_source_in_context(
    runtime: &crate::context::RuntimeContext,
    value: &Value,
) -> BuiltinResult<SelectedRunScriptSource> {
    let source = runtime.scope(resolve_run_source(value)).await?;
    let lease = crate::source_context::lease_source_context_in_context(
        runtime,
        source.display_name.as_str(),
        Some(std::sync::Arc::from(source.path.to_string_lossy().as_ref())),
        source.text.as_str(),
    )
    .map_err(crate::source_context::NestedSourceIdentityError::Exhausted)
    .map_err(|error| {
        crate::build_runtime_error(error.to_string())
            .with_identifier("RunMat:DynamicSourceIdentity")
            .with_source(error)
            .build()
    })?;
    let revision = runmat_execution::Digest::sha256(source.text.as_bytes());
    Ok(SelectedRunScriptSource {
        source,
        lease,
        revision,
    })
}

/// Select the source of `batch(script)` or `batch(expression)`. Text that
/// names a script on the search path (with or without `.m`/`.p`) selects that
/// file through run's chooser. Any other nonempty text is an expression: its
/// text becomes the job's script body, named `batch expression` with an empty
/// file path in diagnostics, and runs with
/// the same captured workspace as a script.
pub async fn resolve_selected_batch_source_in_context(
    runtime: &crate::context::RuntimeContext,
    value: &Value,
) -> BuiltinResult<SelectedRunScriptSource> {
    let text = value_to_string_scalar(value)?.ok_or_else(|| run_error(&RUN_ERROR_ARG_TYPE))?;
    if text.trim().is_empty() {
        return Err(run_error(&RUN_ERROR_EMPTY_SCRIPT));
    }
    let candidate = text.trim();
    let script_like = !candidate.contains(['\n', ';', '=', '(']);
    if script_like {
        if let Some(source) = runtime.scope(try_resolve_run_source(candidate)).await? {
            return issue_selected_source(runtime, source);
        }
    }
    issue_selected_source(
        runtime,
        RunScriptSource {
            path: PathBuf::new(),
            // Diagnostics need a nonempty frame name; MATLAB reports
            // expression jobs without a file, so no path is attached.
            display_name: "batch expression".to_string(),
            text,
            origin: FileCandidateOrigin::Direct {
                spelling: PathBuf::new(),
            },
        },
    )
}

fn issue_selected_source(
    runtime: &crate::context::RuntimeContext,
    source: RunScriptSource,
) -> BuiltinResult<SelectedRunScriptSource> {
    let lease = crate::source_context::lease_source_context_in_context(
        runtime,
        source.display_name.as_str(),
        Some(std::sync::Arc::from(source.path.to_string_lossy().as_ref())),
        source.text.as_str(),
    )
    .map_err(crate::source_context::NestedSourceIdentityError::Exhausted)
    .map_err(|error| {
        crate::build_runtime_error(error.to_string())
            .with_identifier("RunMat:DynamicSourceIdentity")
            .with_source(error)
            .build()
    })?;
    let revision = runmat_execution::Digest::sha256(source.text.as_bytes());
    Ok(SelectedRunScriptSource {
        source,
        lease,
        revision,
    })
}

fn run_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    run_error_with_detail(error, "")
}

fn run_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    let detail = detail.as_ref();
    let message = if detail.is_empty() {
        error.message.to_string()
    } else {
        format!("{}: {detail}", error.message)
    };
    let mut builder = build_runtime_error(message).with_builtin(RUN_BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn value_to_string_scalar(value: &Value) -> BuiltinResult<Option<String>> {
    match value {
        Value::String(runmat_value::StringElement::Text(text)) => {
            Ok(Some(text.as_str().to_owned()))
        }
        Value::CharArray(array)
            if array.rows == 1
                && crate::builtins::common::shape::effective_rank(&array.shape) <= 2 =>
        {
            crate::builtins::io::utf16::decode_utf16_with_error(array.data(), || {
                run_error(&RUN_ERROR_ARG_TYPE)
            })
            .map(Some)
        }
        Value::StringArray(array) if array.data().len() == 1 && !array.data()[0].is_missing() => {
            Ok(Some(
                array.data()[0]
                    .text_ref()
                    .expect("checked nonmissing scalar string")
                    .as_str()
                    .to_owned(),
            ))
        }
        _ => Ok(None),
    }
}

pub fn too_many_outputs_error() -> RuntimeError {
    run_error(&RUN_ERROR_TOO_MANY_OUTPUTS)
}

fn bare_run_file_stem(script: &str) -> Option<&str> {
    if script.starts_with('~')
        || script.starts_with('@')
        || script.starts_with('+')
        || script.contains('/')
        || script.contains('\\')
    {
        return None;
    }
    let path = Path::new(script);
    if path.components().count() != 1 {
        return None;
    }
    let extension = path.extension()?.to_str()?;
    if !extension.eq_ignore_ascii_case("m") && !extension.eq_ignore_ascii_case("p") {
        return None;
    }
    path.file_stem()?.to_str().filter(|stem| !stem.is_empty())
}

async fn find_run_script(
    script: &str,
) -> Result<
    Option<(PathBuf, FileCandidateOrigin)>,
    crate::builtins::common::path_search::PathSearchError,
> {
    if let Some(candidate) =
        find_file_with_extensions_with_origin(script, RUN_SCRIPT_EXTENSIONS, RUN_BUILTIN_NAME)
            .await?
    {
        let (path, origin) = candidate.into_parts();
        let path = crate::builtins::io::repl_fs::pcode::prefer_pcode_source_path(&path).await?;
        return Ok(Some((path, origin)));
    }

    let Some(stem) = bare_run_file_stem(script) else {
        return Ok(None);
    };
    for entry in file_candidates_with_origin(stem, RUN_SCRIPT_EXTENSIONS, RUN_BUILTIN_NAME)? {
        let (candidate, origin) = entry.into_parts();
        if candidate
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| {
                extension.eq_ignore_ascii_case("p") || extension.eq_ignore_ascii_case("m")
            })
            && path_is_file(&candidate).await?
        {
            let candidate =
                crate::builtins::io::repl_fs::pcode::prefer_pcode_source_path(&candidate).await?;
            return Ok(Some((candidate, origin)));
        }
    }
    Ok(None)
}

pub async fn resolve_run_source(value: &Value) -> BuiltinResult<RunScriptSource> {
    let script = value_to_string_scalar(value)?.ok_or_else(|| run_error(&RUN_ERROR_ARG_TYPE))?;
    if script.is_empty() {
        return Err(run_error(&RUN_ERROR_EMPTY_SCRIPT));
    }
    try_resolve_run_source(&script)
        .await?
        .ok_or_else(|| run_error_with_detail(&RUN_ERROR_FILE_NOT_FOUND, format!("'{script}'")))
}

/// Capture a source through run's normal ordered path and P-code resolution.
/// Only a missing file returns None; provider and read failures remain errors.
pub async fn try_resolve_run_source(script: &str) -> BuiltinResult<Option<RunScriptSource>> {
    let Some((path, origin)) = find_run_script(script)
        .await
        .map_err(|error| error.into_builtin_error(RUN_BUILTIN_NAME, &RUN_ERROR_PATH_RESOLVE))?
    else {
        return Ok(None);
    };
    let text = match crate::builtins::io::repl_fs::pcode::read_source_text_async(&path).await {
        Ok(text) => text,
        Err(crate::builtins::io::repl_fs::pcode::PcodeSourceReadError::InvalidPcode(err)) => {
            return Err(
                crate::builtins::io::repl_fs::pcode::invalid_pcode_runtime_error(format!(
                    "{} ({err})",
                    path.display()
                )),
            );
        }
        Err(crate::builtins::io::repl_fs::pcode::PcodeSourceReadError::Io(err)) => {
            let mut error =
                run_error_with_detail(&RUN_ERROR_FILE_READ, format!("{} ({err})", path.display()));
            error.source = Some(Box::new(err));
            error.gpu_gather_retry = crate::GpuGatherRetry::Never;
            return Err(error);
        }
    };

    let display_path = runmat_filesystem::canonicalize_async(&path)
        .await
        .map(|path| runmat_filesystem::ordinary_host_path(&path))
        .unwrap_or_else(|_| path.clone());
    Ok(Some(RunScriptSource {
        path: display_path.clone(),
        display_name: path_to_string(&display_path),
        text,
        origin,
    }))
}

/// Capture debugger source with the same path precedence as `run`.
/// A selected P-code file may shadow `.m`, but has no source statement sites.
pub async fn resolve_debuggable_source(
    runtime: &crate::context::RuntimeContext,
    name: &str,
) -> BuiltinResult<RunScriptSource> {
    fn opaque(path: &Path) -> bool {
        path.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("p"))
    }
    fn unavailable(path: &Path) -> RuntimeError {
        build_runtime_error(format!(
            "dbstop: '{}' has no source statements available for debugging",
            path.display()
        ))
        .with_builtin("dbstop")
        .with_identifier("RunMat:dbstop:SourceUnavailable")
        .build()
    }
    runtime
        .scope(async {
            let requested = Path::new(name);
            if opaque(requested) {
                return Err(unavailable(requested));
            }
            let (selected, origin) = find_run_script(name)
                .await
                .map_err(|error| {
                    error.into_identified_runtime_error("dbstop", "RunMat:dbstop:SourceResolution")
                })?
                .ok_or_else(|| {
                    build_runtime_error(format!("dbstop: could not find source file '{name}'"))
                        .with_builtin("dbstop")
                        .with_identifier("RunMat:dbstop:FileNotFound")
                        .build()
                })?;
            if opaque(&selected) {
                return Err(unavailable(&selected));
            }
            let file_error = |path: &Path, error: std::io::Error| {
                build_runtime_error(format!(
                    "dbstop: could not capture source file '{}': {error}",
                    path.display()
                ))
                .with_builtin("dbstop")
                .with_identifier("RunMat:dbstop:SourceRead")
                .with_source(error)
                .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                .build()
            };
            // Breakpoints are keyed by this path and must match the path a
            // call resolves through the working directory, which on Windows
            // has no verbatim prefix.
            let path = runmat_filesystem::canonicalize_async(&selected)
                .await
                .map(|path| runmat_filesystem::ordinary_host_path(&path))
                .map_err(|error| file_error(&selected, error))?;
            if opaque(&path) {
                return Err(unavailable(&path));
            }
            let text = runmat_filesystem::read_to_string_async(&path)
                .await
                .map_err(|error| file_error(&path, error))?;
            Ok(RunScriptSource {
                display_name: path_to_string(&path),
                path,
                text,
                origin,
            })
        })
        .await
}

#[runtime_builtin(
    name = "run",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    output_sequence = true,
    builtin_path = "crate::builtins::io::repl_fs::run"
)]
pub async fn run_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValueSequence> {
    crate::context::execute_selected_dynamic_workspace_retained(
        runtime,
        runmat_builtins::DynamicWorkspaceBuiltin::Run,
        args,
        requested_outputs,
    )
    .await
}

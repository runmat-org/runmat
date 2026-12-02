//! Execute one selected Perl script with literal arguments and retained path authority.
use crate::{
    builtins::common::validation::value_text_scalar_string, call::BuiltinArguments,
    context::RuntimeContext, output_count, BuiltinResult, RuntimeError,
};
use runmat_value::Value;

fn failure(identifier: &'static str, detail: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("perl: {detail}"))
        .with_builtin("perl")
        .with_identifier(identifier)
        .build()
}

pub(super) async fn run(
    runtime: Option<&RuntimeContext>,
    args: BuiltinArguments,
) -> BuiltinResult<Value> {
    let requested = output_count::current_output_count();
    if args.is_empty() || requested.is_some_and(|count| count > 2) {
        return Err(failure(
            "RunMat:perl:InvalidInput",
            "provide a script filename and request at most two outputs",
        ));
    }
    if crate::context::complete_process_output_requires_evidence(runtime) {
        return Err(failure(
            "RunMat:Placement:InsufficientResourceEvidence",
            "complete child output has no certified finite resource bound",
        ));
    }
    let text = |index| {
        // MATLAB passes '' (a 0x0 char) as an empty argument.
        let empty_char = matches!(&args[index], Value::CharArray(chars) if chars.shape() == [0, 0]);
        empty_char
            .then(String::new)
            .or_else(|| value_text_scalar_string(&args[index]))
            .filter(|value| !value.contains('\0') && (index != 0 || !value.is_empty()))
            .ok_or_else(|| {
                failure(
                    "RunMat:perl:InvalidInput",
                    "the filename and arguments must be text scalars without NUL characters",
                )
            })
    };
    let filename = text(0)?;
    let arguments = (1..args.len())
        .map(text)
        .collect::<BuiltinResult<Vec<_>>>()?;
    let (output, status) = execute(runtime, &filename, arguments).await?;
    let output = super::char_value(&output);
    Ok(if requested == Some(2) {
        Value::output_list(vec![output, Value::Num(f64::from(status))])
    } else {
        output
    })
}

#[cfg(target_arch = "wasm32")]
async fn execute(
    _: Option<&RuntimeContext>,
    _: &str,
    _: Vec<String>,
) -> BuiltinResult<(String, i32)> {
    Err(failure(
        "RunMat:perl:UnsupportedOnWasm",
        "Perl requires a native process service",
    ))
}

#[cfg(not(target_arch = "wasm32"))]
async fn execute(
    runtime: Option<&RuntimeContext>,
    filename: &str,
    arguments: Vec<String>,
) -> BuiltinResult<(String, i32)> {
    use crate::context::process_invocation;
    use runmat_process_host::{environment::EnvironmentPolicy, HostCommand};

    let script = select_script(filename)?;
    let path = script.path().to_str().ok_or_else(|| {
        failure(
            "RunMat:perl:InvalidInput",
            "the selected script path is not UTF-8",
        )
    })?;
    let mut child = HostCommand::new(if cfg!(windows) { "perl.exe" } else { "perl" });
    child.arguments = vec!["--".to_owned(), path.to_owned()];
    child.arguments.extend(arguments);
    child.environment_policy = EnvironmentPolicy::Inherit;
    let result = process_invocation::output_complete_with_read_argument(runtime, child, 1, &script)
        .await
        .map_err(process_error)?;
    let status = result
        .exit
        .code
        .unwrap_or_else(|| result.exit.signal.map_or(1, |signal| 128 + signal));
    let mut output = String::from_utf8_lossy(&result.stdout).into_owned();
    output.push_str(&String::from_utf8_lossy(&result.stderr));
    Ok((output, status))
}

#[cfg(not(target_arch = "wasm32"))]
fn select_script(filename: &str) -> BuiltinResult<runmat_filesystem::CapturedNativePath> {
    use crate::builtins::common::path_search::search_directories;
    use runmat_filesystem::{capture_native_path, NativePathIntent};
    use std::{io::ErrorKind, path::Path};

    let io_error = |error: std::io::Error| {
        crate::build_runtime_error(format!("perl: cannot read script '{filename}': {error}"))
            .with_builtin("perl")
            .with_identifier("RunMat:perl:ScriptReadFailed")
            .with_source(error)
            .build()
    };
    let path = Path::new(filename);
    let candidates = if path.file_name() == Some(path.as_os_str()) {
        search_directories("perl")
            .map_err(|error| {
                error.into_identified_runtime_error("perl", "RunMat:perl:ScriptReadFailed")
            })?
            .into_iter()
            .map(|directory| directory.join(path))
            .collect::<Vec<_>>()
    } else {
        vec![path.to_path_buf()]
    };
    for candidate in candidates {
        let script = match capture_native_path(&candidate, NativePathIntent::Read) {
            Ok(Some(script)) => script,
            Ok(None) => {
                return Err(failure(
                    "RunMat:perl:UnsupportedFilesystem",
                    "the selected filesystem cannot give Perl a native script path",
                ))
            }
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => return Err(io_error(error)),
        };
        script.check_current().map_err(io_error)?;
        let metadata = std::fs::metadata(script.path());
        script.check_current().map_err(io_error)?;
        match metadata {
            Ok(metadata) if metadata.is_file() => return Ok(script),
            Ok(_) => {
                return Err(failure(
                    "RunMat:perl:ScriptReadFailed",
                    format!("'{filename}' is not a file"),
                ))
            }
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => return Err(io_error(error)),
        }
    }
    Err(failure(
        "RunMat:perl:ScriptNotFound",
        format!("script '{filename}' was not found"),
    ))
}

#[cfg(not(target_arch = "wasm32"))]
fn process_error(
    source: crate::context::process_invocation::ProcessInvocationError,
) -> RuntimeError {
    use crate::context::process_invocation::{
        ProcessInvocationError as Error, ProcessReadArgumentError,
    };
    let identifier = match source {
        Error::Execution(error) => return error.into_runtime_error(),
        Error::Capability(_) => "RunMat:RuntimeContext:CapabilityUnavailable",
        Error::ResourceEvidence => "RunMat:Placement:InsufficientResourceEvidence",
        Error::NoNativeDirectory
        | Error::NoRevocation
        | Error::ReadArgument(
            ProcessReadArgumentError::ForeignOwner
            | ProcessReadArgumentError::WrongGrant
            | ProcessReadArgumentError::NoRevocation,
        ) => "RunMat:perl:UnsupportedFilesystem",
        Error::StaleDirectory(_) | Error::ReadArgument(ProcessReadArgumentError::Stale(_)) => {
            "RunMat:perl:StaleFilesystem"
        }
        _ => "RunMat:perl:ProcessFailed",
    };
    crate::build_runtime_error(format!("perl: {source}"))
        .with_identifier(identifier)
        .with_builtin("perl")
        .with_source(source)
        .build()
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "perl/tests.rs"]
mod tests;

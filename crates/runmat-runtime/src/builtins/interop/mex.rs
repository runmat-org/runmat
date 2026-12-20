//! Native MEX build and target builtin adapters.

use runmat_builtins::BuiltinErrorDescriptor;
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::{build_runtime_error, BuiltinResult};

pub use runmat_builtins::{
    MEXCUDA_DESCRIPTOR, MEXEXT_DESCRIPTOR, MEX_DESCRIPTOR, MEX_ERROR_BUILD_ARGUMENTS,
    MEX_ERROR_BUILD_FAILED, MEX_ERROR_OUTPUTS, MEX_ERROR_UNAVAILABLE,
};

#[runtime_builtin(
    name = "mex",
    binding_variant = "default",
    builtin_path = "crate::builtins::interop::mex"
)]
fn mex_builtin(arguments: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    build_mex(arguments, "mex", false)
}

#[runtime_builtin(
    name = "mexcuda",
    binding_variant = "default",
    builtin_path = "crate::builtins::interop::mex"
)]
fn mexcuda_builtin(arguments: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    build_mex(arguments, "mexcuda", true)
}

fn build_mex(
    arguments: crate::call::BuiltinArguments,
    builtin: &'static str,
    cuda: bool,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        if cuda {
            &MEXCUDA_DESCRIPTOR
        } else {
            &MEX_DESCRIPTOR
        },
        &MEX_ERROR_OUTPUTS,
        builtin,
    )?;
    if arguments.is_empty() {
        return Err(mex_build_error_with_source(
            builtin,
            &MEX_ERROR_BUILD_ARGUMENTS,
            runmat_mex::MexArgumentError::MissingSource,
        ));
    }
    let arguments = arguments
        .iter()
        .map(|argument| {
            String::try_from(argument).map_err(|error| {
                build_runtime_error(format!("{builtin}: expected text arguments: {error}"))
                    .with_builtin(builtin)
                    .with_identifier(
                        MEX_ERROR_BUILD_ARGUMENTS
                            .identifier
                            .expect("MEX argument error has an identifier"),
                    )
                    .build()
            })
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    // A native target is a prerequisite to touching CWD, sources, or the SDK.
    // The compiler adapter still validates the exact target and artifact at
    // plan/publication time; this preflight only fixes unsupported-host order.
    let target =
        runmat_mex::MexTarget::current().map_err(|error| map_mex_build_error(builtin, error))?;
    if cuda {
        target
            .validate_cuda_build()
            .map_err(|error| map_mex_build_error(builtin, error))?;
    }
    let working_directory = runmat_filesystem::current_dir().map_err(|error| {
        build_runtime_error(format!(
            "{builtin}: could not resolve the current directory: {error}"
        ))
        .with_builtin(builtin)
        .with_identifier(
            MEX_ERROR_BUILD_FAILED
                .identifier
                .expect("MEX build identifier"),
        )
        .with_source(error)
        .build()
    })?;
    let invocation = if cuda {
        runmat_mex::MexBuildInvocation::parse_cuda(&arguments, &working_directory)
    } else {
        runmat_mex::MexBuildInvocation::parse(&arguments, &working_directory)
    }
    .map_err(|error| mex_build_error_with_source(builtin, &MEX_ERROR_BUILD_ARGUMENTS, error))?;
    if invocation.verbose {
        let command = invocation
            .build
            .plan()
            .map_err(|error| map_mex_build_error(builtin, error))?
            .command()
            .join(" ");
        crate::console::record_console_line(crate::console::ConsoleStream::Stdout, command)?;
    }
    let output = invocation
        .compile()
        .map_err(|error| map_mex_build_error(builtin, error))?;
    crate::console::record_console_line(
        crate::console::ConsoleStream::Stdout,
        format!("Built {}", output.module.display()),
    )?;
    Ok(Value::output_list(Vec::new()))
}

fn map_mex_build_error(
    builtin: &'static str,
    error: runmat_mex::MexBuildError,
) -> crate::RuntimeError {
    match error {
        error @ (runmat_mex::MexBuildError::UnsupportedTarget
        | runmat_mex::MexBuildError::UnsupportedCudaTarget
        | runmat_mex::MexBuildError::UnsupportedTargetIdentity { .. }) => {
            mex_build_error_with_source(builtin, &MEX_ERROR_UNAVAILABLE, error)
        }
        other => mex_build_error_with_source(builtin, &MEX_ERROR_BUILD_FAILED, other),
    }
}

fn mex_build_error_with_source<E: crate::runtime_error::RuntimeErrorSourceBound>(
    builtin: &'static str,
    descriptor: &'static BuiltinErrorDescriptor,
    source: E,
) -> crate::RuntimeError {
    build_runtime_error(source.to_string())
        .with_builtin(builtin)
        .with_identifier(descriptor.identifier.expect("MEX error identifier"))
        .with_source(source)
        .build()
}

#[runtime_builtin(
    name = "mexext",
    binding_variant = "default",
    builtin_path = "crate::builtins::interop::mex"
)]
fn mexext_builtin() -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(&MEXEXT_DESCRIPTOR, &MEX_ERROR_OUTPUTS, "mexext")?;
    runmat_mex::mex_suffix().map(Value::from).ok_or_else(|| {
        build_runtime_error(MEX_ERROR_UNAVAILABLE.message)
            .with_builtin("mexext")
            .with_identifier(
                MEX_ERROR_UNAVAILABLE
                    .identifier
                    .expect("MEX unavailable error has an identifier"),
            )
            .build()
    })
}

#[cfg(test)]
mod tests;

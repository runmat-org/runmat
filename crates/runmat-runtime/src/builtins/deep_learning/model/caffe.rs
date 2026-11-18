//! Caffe deployment import through the canonical layer collection.
use std::{io, path::Path};

use crate::{
    builtins::{
        common::path_search::search_directories,
        deep_learning::{deep_learning_error, scalar_text, unsupported_error},
    },
    call::FunctionArgumentView,
    context::{
        host_allocation::{HostAllocationPolicy, HostAllocationReceipt},
        RuntimeContext,
    },
    execution::RootedValue,
    BuiltinResult,
};

use super::file_input::read_model_file;

#[cfg(test)]
mod checkpoint;
mod deployment;
mod layers;
mod ops;
mod text;

const MAX_LAYERS: usize = 4_096;
const MAX_IDENTIFIER_BYTES: usize = 1_024;
const FUNCTION: &str = "importCaffeLayers";

fn invalid(message: impl std::fmt::Display) -> crate::RuntimeError {
    deep_learning_error(FUNCTION, format!("{FUNCTION}: {message}"))
}

fn unsupported(message: impl std::fmt::Display) -> crate::RuntimeError {
    unsupported_error(FUNCTION, format!("{FUNCTION}: {message}"))
}

fn cancellation(runtime: Option<&RuntimeContext>) -> BuiltinResult<()> {
    if let Some(runtime) = runtime.filter(|runtime| runtime.is_cancelled()) {
        return Err(
            crate::build_runtime_error(format!("{FUNCTION}: import was cancelled"))
                .with_builtin(FUNCTION)
                .with_identifier(format!("{}:Cancelled", runtime.error_namespace()))
                .build(),
        );
    }
    Ok(())
}

async fn read_deployment(
    filename: &str,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Vec<u8>> {
    let read_error = |error: io::Error| {
        crate::build_runtime_error(format!("{FUNCTION}: failed to read '{filename}': {error}"))
            .with_builtin(FUNCTION)
            .with_identifier("RunMat:deepLearning:InvalidInput")
            .with_source(error)
            .build()
    };
    let path = Path::new(filename);
    if path.file_name() != Some(path.as_os_str()) {
        return read_model_file(path, text::MAX_BYTES, "Caffe")
            .await
            .map_err(read_error);
    }

    // Treat a dotted basename as a file, not as a qualified MATLAB function.
    // Each attempted read must capture its authority; only absence permits
    // continuing to the next root.
    let directories = search_directories(FUNCTION).map_err(|error| {
        error.into_identified_runtime_error(FUNCTION, "RunMat:deepLearning:InvalidInput")
    })?;
    for directory in directories {
        cancellation(runtime)?;
        match read_model_file(&directory.join(path), text::MAX_BYTES, "Caffe").await {
            Ok(bytes) => return Ok(bytes),
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(read_error(error)),
        }
    }
    Err(invalid(format!(
        "file '{filename}' was not found on the search path"
    )))
}

pub(super) async fn from_file(
    runtime: Option<&RuntimeContext>,
    requested_outputs: Option<usize>,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    if requested_outputs.is_some_and(|count| count > 1) {
        return Err(invalid("at most one output is supported"));
    }
    let Some(file) = args.get(0) else {
        return Err(invalid("a local Caffe .prototxt filename is required"));
    };
    let filename = scalar_text(file, FUNCTION)?;
    if filename.is_empty() || filename.as_bytes().contains(&0) {
        return Err(invalid("invalid deployment filename"));
    }
    let input_size = match args.len() {
        1 => None,
        3 if scalar_text(args.get(1).expect("option name"), FUNCTION)?
            .eq_ignore_ascii_case("InputSize") =>
        {
            Some(layers::InputSize::supplied(
                args.get(2).expect("option value"),
            )?)
        }
        _ => {
            return Err(invalid(
                "expected a filename and optionally 'InputSize', [height width channels]",
            ))
        }
    };
    cancellation(runtime)?;
    // The TextFormat tree still uses unretained parser allocations. Decline
    // finite managed contexts before reading rather than bypassing the ledger.
    match HostAllocationReceipt::policy(runtime).map_err(|error| {
        let namespace =
            runtime.map_or_else(|| "RunMat".to_owned(), RuntimeContext::error_namespace);
        crate::build_runtime_error(format!(
            "{FUNCTION}: host allocation admission failed: {error}"
        ))
        .with_builtin(FUNCTION)
        .with_identifier(format!("{namespace}:{}", error.runtime_identifier_suffix()))
        .with_source(error)
        .build()
    })? {
        HostAllocationPolicy::Unbounded => {}
        HostAllocationPolicy::Managed => {
            return Err(unsupported(
                "Caffe import is not admitted under a managed host memory budget",
            ))
        }
    }
    let bytes = read_deployment(&filename, runtime).await?;
    cancellation(runtime)?;
    from_bytes(&bytes, input_size, runtime)
}

fn from_bytes(
    bytes: &[u8],
    input_size: Option<layers::InputSize>,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    let graph = deployment::deploy(bytes).map_err(|error| match error.kind {
        text::ErrorKind::Unsupported => unsupported(error),
        text::ErrorKind::Invalid | text::ErrorKind::Limit => invalid(error),
    })?;
    let plan = layers::admit(&graph, input_size)?;
    cancellation(runtime)?;
    let result = layers::publish(plan, runtime)?;
    cancellation(runtime)?;
    Ok(result)
}

#[cfg(test)]
mod import_tests;

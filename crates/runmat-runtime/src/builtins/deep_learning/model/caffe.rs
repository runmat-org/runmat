//! Caffe deployment import through the canonical layer collection.
use std::{io, path::Path};

use crate::{
    builtins::{
        common::path_search::search_directories,
        deep_learning::{deep_learning_error, scalar_text, unsupported_error},
    },
    call::FunctionArgumentView,
    context::{
        host_allocation::{HostAllocationPlan, HostAllocationPolicy, HostAllocationReceipt},
        RuntimeContext,
    },
    execution::RootedValue,
    BuiltinResult,
};

use super::file_input::read_model_file;

mod checkpoint;
mod deployment;
mod layers;
mod network;
pub(super) mod squeezenet;
mod ops;
mod text;

const MAX_LAYERS: usize = 4_096;
const MAX_IDENTIFIER_BYTES: usize = 1_024;
const FUNCTION: &str = "importCaffeLayers";

pub(super) use network::from_files;

fn invalid(function: &'static str, message: impl std::fmt::Display) -> crate::RuntimeError {
    deep_learning_error(function, format!("{function}: {message}"))
}

fn unsupported(function: &'static str, message: impl std::fmt::Display) -> crate::RuntimeError {
    unsupported_error(function, format!("{function}: {message}"))
}

fn cancellation(runtime: Option<&RuntimeContext>, function: &'static str) -> BuiltinResult<()> {
    if let Some(runtime) = runtime.filter(|runtime| runtime.is_cancelled()) {
        return Err(
            crate::build_runtime_error(format!("{function}: import was cancelled"))
                .with_builtin(function)
                .with_identifier(format!("{}:Cancelled", runtime.error_namespace()))
                .build(),
        );
    }
    Ok(())
}

async fn read_file(
    filename: &str,
    maximum: usize,
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<Vec<u8>> {
    let read_error = |error: io::Error| {
        crate::build_runtime_error(format!("{function}: failed to read '{filename}': {error}"))
            .with_builtin(function)
            .with_identifier("RunMat:deepLearning:InvalidInput")
            .with_source(error)
            .build()
    };
    let path = Path::new(filename);
    if path.file_name() != Some(path.as_os_str()) {
        return read_model_file(path, maximum, "Caffe")
            .await
            .map_err(read_error);
    }

    // Treat a dotted basename as a file, not as a qualified MATLAB function.
    // Each attempted read must capture its authority; only absence permits
    // continuing to the next root.
    let directories = search_directories(function).map_err(|error| {
        error.into_identified_runtime_error(function, "RunMat:deepLearning:InvalidInput")
    })?;
    for directory in directories {
        cancellation(runtime, function)?;
        match read_model_file(&directory.join(path), maximum, "Caffe").await {
            Ok(bytes) => return Ok(bytes),
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(read_error(error)),
        }
    }
    Err(invalid(
        function,
        format!("file '{filename}' was not found on the search path"),
    ))
}

pub(super) async fn from_file(
    runtime: Option<&RuntimeContext>,
    requested_outputs: Option<usize>,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    admit_invocation(runtime, requested_outputs, FUNCTION)?;
    let Some(file) = args.get(0) else {
        return Err(invalid(
            FUNCTION,
            "a local Caffe .prototxt filename is required",
        ));
    };
    let filename = filename(file, FUNCTION)?;
    let input_size = match args.len() {
        1 => None,
        3 if scalar_text(args.get(1).expect("option name"), FUNCTION)?
            .eq_ignore_ascii_case("InputSize") =>
        {
            Some(layers::InputSize::supplied(
                args.get(2).expect("option value"),
                FUNCTION,
            )?)
        }
        _ => {
            return Err(invalid(
                FUNCTION,
                "expected a filename and optionally 'InputSize', [height width channels]",
            ))
        }
    };
    let bytes = read_file(&filename, text::MAX_BYTES, runtime, FUNCTION).await?;
    cancellation(runtime, FUNCTION)?;
    let _scratch = admit_parse(runtime, bytes.len(), TEXT_SCRATCH_PER_BYTE, FUNCTION)?;
    from_bytes(&bytes, input_size, runtime)
}

fn filename(value: &runmat_value::Value, function: &'static str) -> BuiltinResult<String> {
    let file = scalar_text(value, function)?;
    if file.is_empty() || file.as_bytes().contains(&0) {
        return Err(invalid(function, "invalid model filename"));
    }
    Ok(file)
}

fn admit_invocation(
    runtime: Option<&RuntimeContext>,
    requested_outputs: Option<usize>,
    function: &'static str,
) -> BuiltinResult<()> {
    if requested_outputs.is_some_and(|count| count > 1) {
        return Err(invalid(function, "at most one output is supported"));
    }
    cancellation(runtime, function)
}

/// Bytes of parser and conversion scratch per byte of input: the TextFormat
/// tree of a deployment, and the f64 learnables converted from f32 words.
const TEXT_SCRATCH_PER_BYTE: u64 = 16;
const WEIGHT_SCRATCH_PER_BYTE: u64 = 4;

/// Under a managed host budget, reserve the scratch that parsing `bytes`
/// input bytes can take before parsing them; the receipt is held until the
/// import publishes. Unbounded contexts reserve nothing.
fn admit_parse(
    runtime: Option<&RuntimeContext>,
    bytes: usize,
    per_byte: u64,
    function: &'static str,
) -> BuiltinResult<Option<HostAllocationReceipt>> {
    let allocation = |error: crate::context::host_allocation::HostAllocationError| {
        let namespace =
            runtime.map_or_else(|| "RunMat".to_owned(), RuntimeContext::error_namespace);
        crate::build_runtime_error(format!(
            "{function}: host allocation admission failed: {error}"
        ))
        .with_builtin(function)
        .with_identifier(format!("{namespace}:{}", error.runtime_identifier_suffix()))
        .with_source(error)
        .build()
    };
    if HostAllocationReceipt::policy(runtime).map_err(allocation)?
        == HostAllocationPolicy::Unbounded
    {
        return Ok(None);
    }
    let scratch = (bytes as u64)
        .checked_mul(per_byte)
        .ok_or_else(|| invalid(function, "model file size overflows the allocation plan"))?;
    let plan = HostAllocationPlan::new(scratch, 0).map_err(allocation)?;
    HostAllocationReceipt::admit(runtime, plan).map_err(allocation)
}

fn deploy<'a>(
    bytes: &'a [u8],
    function: &'static str,
) -> BuiltinResult<deployment::Deployment<'a>> {
    deployment::deploy(bytes).map_err(|error| match error.kind {
        text::ErrorKind::Unsupported => unsupported(function, error),
        text::ErrorKind::Invalid | text::ErrorKind::Limit => invalid(function, error),
    })
}

fn from_bytes(
    bytes: &[u8],
    input_size: Option<layers::InputSize>,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    let graph = deploy(bytes, FUNCTION)?;
    let plan = layers::admit(&graph, input_size, FUNCTION)?;
    cancellation(runtime, FUNCTION)?;
    let result = layers::publish(plan, runtime)?;
    cancellation(runtime, FUNCTION)?;
    Ok(result)
}

#[cfg(test)]
mod import_tests;

#[cfg(test)]
mod fire_tests;

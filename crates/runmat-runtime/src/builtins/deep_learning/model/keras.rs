//! Intake for the legacy TensorFlow-Keras 2 model interchange.
mod architecture;
mod json;
#[cfg(not(target_arch = "wasm32"))]
mod native_model;
#[cfg(not(target_arch = "wasm32"))]
mod network;
#[cfg(test)]
mod tests;

use std::{io, path::Path};

use crate::{
    builtins::deep_learning::{
        deep_learning_error, logical_scalar, scalar_text, unsupported_error,
    },
    call::FunctionArgumentView,
    context::{
        host_allocation::{
            host_allocation_runtime_error, HostAllocationPolicy, HostAllocationReceipt,
        },
        RuntimeContext,
    },
    execution::RootedValue,
    BuiltinResult, RuntimeError,
};

use super::{file_input::read_model_file, input_spec::ImageInputSize};

const FUNCTION: &str = "importKerasLayers";
const NETWORK: &str = "importKerasNetwork";
const MAX_CONFIG_BYTES: usize = 2 * 1024 * 1024;

fn invalid(detail: impl std::fmt::Display) -> RuntimeError {
    invalid_for(FUNCTION, detail)
}

fn unsupported(detail: impl std::fmt::Display) -> RuntimeError {
    unsupported_for(FUNCTION, detail)
}

fn invalid_for(function: &'static str, detail: impl std::fmt::Display) -> RuntimeError {
    deep_learning_error(function, format!("{function}: {detail}"))
}

fn unsupported_for(function: &'static str, detail: impl std::fmt::Display) -> RuntimeError {
    unsupported_error(function, format!("{function}: {detail}"))
}

#[derive(Clone, Copy)]
enum Output {
    Classification,
    Regression,
    PixelClassification,
}

#[derive(Default)]
struct Options {
    output: Option<Output>,
    size: Option<ImageInputSize>,
    weights: Option<bool>,
    weight_file: Option<String>,
}

fn path_text(value: &runmat_value::Value, function: &'static str) -> BuiltinResult<String> {
    let text = scalar_text(value, function)?;
    if text.is_empty() || text.as_bytes().contains(&0) {
        return Err(invalid_for(function, "expected a nonempty local filename"));
    }
    Ok(text)
}

fn output_type(value: &runmat_value::Value, function: &'static str) -> BuiltinResult<Output> {
    match scalar_text(value, function)?.to_ascii_lowercase().as_str() {
        "classification" => Ok(Output::Classification),
        "regression" => Ok(Output::Regression),
        "pixelclassification" => Ok(Output::PixelClassification),
        _ => Err(invalid_for(function, "unknown OutputLayerType")),
    }
}

fn image_size(
    supplied: &runmat_value::Value,
    function: &'static str,
) -> BuiltinResult<ImageInputSize> {
    let normalized;
    let supplied = match supplied {
        runmat_value::Value::Tensor(value) if matches!(value.shape(), [2 | 3, 1] | [2 | 3]) => {
            normalized = crate::builtins::deep_learning::tensor_value(
                value.materialize_f64(),
                vec![1, value.len()],
                function,
            )?;
            &normalized
        }
        original => original,
    };
    ImageInputSize::parse(supplied, function).map(|(size, _)| size)
}

fn options(args: FunctionArgumentView<'_>) -> BuiltinResult<Options> {
    if !args.len().is_multiple_of(2) {
        return Err(invalid("name-value arguments must be paired"));
    }
    let mut options = Options::default();
    for pair in args.chunks_exact(2) {
        let name = scalar_text(&pair[0], FUNCTION)?;
        let duplicate = match name.to_ascii_lowercase().as_str() {
            "outputlayertype" => options
                .output
                .replace(output_type(&pair[1], FUNCTION)?)
                .is_some(),
            "imageinputsize" => options
                .size
                .replace(image_size(&pair[1], FUNCTION)?)
                .is_some(),
            "importweights" => options
                .weights
                .replace(logical_scalar(&pair[1], FUNCTION, "ImportWeights")?)
                .is_some(),
            "weightfile" => options
                .weight_file
                .replace(path_text(&pair[1], FUNCTION)?)
                .is_some(),
            _ => return Err(invalid(format!("unknown name-value argument '{name}'"))),
        };
        if duplicate {
            return Err(invalid(format!("duplicate name-value argument '{name}'")));
        }
    }
    if options.weight_file.is_some() && options.weights != Some(true) {
        return Err(invalid("WeightFile requires ImportWeights=true"));
    }
    if matches!(options.output, Some(Output::PixelClassification)) {
        return Err(unsupported("PixelClassification output is not supported"));
    }
    Ok(options)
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

async fn read_json(
    filename: &str,
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<Vec<u8>> {
    let path = Path::new(filename);
    let read = |path: &Path| {
        // The path lives in its caller until this bounded read completes.
        // The model reader owns provider and revision capture.
        let path = path.to_owned();
        async move { read_model_file(&path, MAX_CONFIG_BYTES, "Keras").await }
    };
    let diagnostic = |source| {
        crate::build_runtime_error(format!("{function}: reading '{filename}': {source}"))
            .with_builtin(function)
            .with_identifier("RunMat:deepLearning:InvalidInput")
            .with_source(source)
            .build()
    };
    if path.file_name() != Some(path.as_os_str()) {
        return read(path).await.map_err(diagnostic);
    }
    let directories =
        crate::builtins::common::path_search::search_directories(function).map_err(|error| {
            error.into_identified_runtime_error(function, "RunMat:deepLearning:InvalidInput")
        })?;
    for directory in directories {
        cancellation(runtime, function)?;
        match read(&directory.join(path)).await {
            Ok(bytes) => return Ok(bytes),
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(diagnostic(error)),
        }
    }
    Err(invalid_for(
        function,
        format!("file '{filename}' was not found on the search path"),
    ))
}

fn admit_invocation(
    runtime: Option<&RuntimeContext>,
    requested_outputs: Option<usize>,
    function: &'static str,
) -> BuiltinResult<()> {
    if requested_outputs.is_some_and(|count| count > 1) {
        return Err(invalid_for(function, "at most one output is supported"));
    }
    admit_unbounded_workspace(runtime, function)
}

fn admit_unbounded_workspace(
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<()> {
    cancellation(runtime, function)?;
    if HostAllocationReceipt::policy(runtime).map_err(|source| {
        host_allocation_runtime_error(
            runtime,
            "RunMat:deepLearning:KerasAllocation",
            "cannot admit Keras model parsing",
            source,
        )
    })? == HostAllocationPolicy::Managed
    {
        return Err(unsupported_for(
            function,
            "Keras import does not support a managed host budget",
        ));
    }
    Ok(())
}

fn extension(filename: &str) -> Option<String> {
    Path::new(filename)
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase)
}

fn is_hdf5(filename: &str) -> bool {
    matches!(extension(filename).as_deref(), Some("h5" | "hdf5"))
}

fn require_json(filename: &str, function: &'static str) -> BuiltinResult<()> {
    match extension(filename).as_deref() {
        Some("json") => Ok(()),
        Some("h5" | "hdf5") => Err(unsupported_for(function, "Keras HDF5 model files are not supported")),
        Some("keras") => Err(unsupported_for(function, "the modern .keras archive is not a legacy Keras JSON model")),
        _ => Err(unsupported_for(function, "expected a legacy Keras .json architecture; SavedModel and other artifacts are not supported")),
    }
}

pub(super) async fn from_file(
    runtime: Option<&RuntimeContext>,
    requested_outputs: Option<usize>,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    let (file, arguments) = args
        .split_first()
        .ok_or_else(|| invalid("a model file is required"))?;
    let active = crate::context::legacy::active();
    let runtime = runtime.or(active.as_ref());
    admit_invocation(runtime, requested_outputs, FUNCTION)?;
    let filename = path_text(file, FUNCTION)?;
    let options = options(arguments)?;
    if is_hdf5(&filename) || options.weights == Some(true) {
        #[cfg(not(target_arch = "wasm32"))]
        return network::layers_from_file(&filename, options, runtime).await;
        #[cfg(target_arch = "wasm32")]
        return Err(unsupported(
            "native HDF5 model files and weights are unavailable on this target",
        ));
    }
    require_json(&filename, FUNCTION)?;
    let bytes = read_json(&filename, runtime, FUNCTION).await?;
    cancellation(runtime, FUNCTION)?;
    let result = from_json(&bytes, options, runtime)?;
    cancellation(runtime, FUNCTION)?;
    Ok(result)
}

pub(super) async fn network_from_file(
    runtime: Option<&RuntimeContext>,
    requested_outputs: Option<usize>,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        network::from_file(runtime, requested_outputs, args).await
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (runtime, requested_outputs, args);
        Err(unsupported_for(
            NETWORK,
            "native HDF5 is unavailable on this target",
        ))
    }
}

fn from_json(
    bytes: &[u8],
    options: Options,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    let _entry = runtime.map(RuntimeContext::enter);
    let plan = architecture::admit(json::decode(bytes)?, options)?;
    plan.publish(runtime)
}

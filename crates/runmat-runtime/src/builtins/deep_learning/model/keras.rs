//! Intake for the legacy TensorFlow-Keras 2 model interchange.
mod architecture;
mod json;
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
const MAX_CONFIG_BYTES: usize = 2 * 1024 * 1024;

fn invalid(detail: impl std::fmt::Display) -> RuntimeError {
    deep_learning_error(FUNCTION, format!("{FUNCTION}: {detail}"))
}

fn unsupported(detail: impl std::fmt::Display) -> RuntimeError {
    unsupported_error(FUNCTION, format!("{FUNCTION}: {detail}"))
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

fn path_text(value: &runmat_value::Value) -> BuiltinResult<String> {
    let text = scalar_text(value, FUNCTION)?;
    if text.is_empty() || text.as_bytes().contains(&0) {
        return Err(invalid("expected a nonempty local filename"));
    }
    Ok(text)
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
                .replace(
                    match scalar_text(&pair[1], FUNCTION)?
                        .to_ascii_lowercase()
                        .as_str()
                    {
                        "classification" => Output::Classification,
                        "regression" => Output::Regression,
                        "pixelclassification" => Output::PixelClassification,
                        _ => return Err(invalid("unknown OutputLayerType")),
                    },
                )
                .is_some(),
            "imageinputsize" => {
                let normalized;
                let supplied = match &pair[1] {
                    runmat_value::Value::Tensor(value)
                        if matches!(value.shape(), [2 | 3, 1] | [2 | 3]) =>
                    {
                        normalized = crate::builtins::deep_learning::tensor_value(
                            value.materialize_f64(),
                            vec![1, value.len()],
                            FUNCTION,
                        )?;
                        &normalized
                    }
                    original => original,
                };
                options
                    .size
                    .replace(ImageInputSize::parse(supplied, FUNCTION)?.0)
                    .is_some()
            }
            "importweights" => options
                .weights
                .replace(logical_scalar(&pair[1], FUNCTION, "ImportWeights")?)
                .is_some(),
            "weightfile" => options.weight_file.replace(path_text(&pair[1])?).is_some(),
            _ => return Err(invalid(format!("unknown name-value argument '{name}'"))),
        };
        if duplicate {
            return Err(invalid(format!("duplicate name-value argument '{name}'")));
        }
    }
    if options.weight_file.is_some() && options.weights != Some(true) {
        return Err(invalid("WeightFile requires ImportWeights=true"));
    }
    if options.weights == Some(true) {
        return Err(unsupported("Keras HDF5 weight binding is not supported"));
    }
    if matches!(options.output, Some(Output::PixelClassification)) {
        return Err(unsupported("PixelClassification output is not supported"));
    }
    Ok(options)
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

async fn read_json(filename: &str, runtime: Option<&RuntimeContext>) -> BuiltinResult<Vec<u8>> {
    let path = Path::new(filename);
    let read = |path: &Path| {
        // The path lives in its caller until this bounded read completes.
        // The model reader owns provider and revision capture.
        let path = path.to_owned();
        async move { read_model_file(&path, MAX_CONFIG_BYTES, "Keras").await }
    };
    let diagnostic = |source| {
        crate::build_runtime_error(format!("{FUNCTION}: reading '{filename}': {source}"))
            .with_builtin(FUNCTION)
            .with_identifier("RunMat:deepLearning:InvalidInput")
            .with_source(source)
            .build()
    };
    if path.file_name() != Some(path.as_os_str()) {
        return read(path).await.map_err(diagnostic);
    }
    let directories =
        crate::builtins::common::path_search::search_directories(FUNCTION).map_err(|error| {
            error.into_identified_runtime_error(FUNCTION, "RunMat:deepLearning:InvalidInput")
        })?;
    for directory in directories {
        cancellation(runtime)?;
        match read(&directory.join(path)).await {
            Ok(bytes) => return Ok(bytes),
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(diagnostic(error)),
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
    let (file, arguments) = args
        .split_first()
        .ok_or_else(|| invalid("a model file is required"))?;
    cancellation(runtime)?;
    let active = crate::context::legacy::active();
    let runtime = runtime.or(active.as_ref());
    if HostAllocationReceipt::policy(runtime).map_err(|source| {
        host_allocation_runtime_error(
            runtime,
            "RunMat:deepLearning:KerasAllocation",
            "cannot admit Keras architecture parsing",
            source,
        )
    })? == HostAllocationPolicy::Managed
    {
        return Err(unsupported(
            "Keras JSON parsing does not support a managed host budget",
        ));
    }
    let filename = path_text(file)?;
    let options = options(arguments)?;
    match Path::new(&filename).extension().and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase).as_deref() {
        Some("json") => {}
        Some("h5" | "hdf5") => return Err(unsupported("Keras HDF5 model files are not supported")),
        Some("keras") => return Err(unsupported("the modern .keras archive is not a legacy Keras JSON model")),
        _ => return Err(unsupported("expected a legacy Keras .json architecture; SavedModel and other artifacts are not supported")),
    }
    let bytes = read_json(&filename, runtime).await?;
    cancellation(runtime)?;
    let result = from_json(&bytes, options, runtime)?;
    cancellation(runtime)?;
    Ok(result)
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

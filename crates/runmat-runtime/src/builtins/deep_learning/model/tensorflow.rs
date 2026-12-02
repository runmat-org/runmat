//! Bounded TensorFlow 2 SavedModel serving-graph admission.
mod checkpoint;
mod constants;
mod lower;
mod proto;
mod restore;
mod spatial;
#[cfg(test)]
mod tests;

use std::{collections::BTreeMap, path::Path};

use crate::builtins::deep_learning::{
    deep_learning_error, logical_scalar, scalar_text, unsupported_error,
};
use crate::call::FunctionArgumentView;
use crate::context::{
    host_allocation::{host_allocation_runtime_error, HostAllocationPolicy, HostAllocationReceipt},
    RuntimeContext,
};
use crate::{execution::RootedValue, BuiltinResult, RuntimeError};

use super::input_spec::ImageInputSize;
use super::{file_input::ModelFolderInput, protobuf::ReadError};
use lower::Output;
use runmat_value::Value;

const NAME: &str = "importTensorFlowNetwork";

fn invalid(detail: impl std::fmt::Display) -> RuntimeError {
    deep_learning_error(NAME, format!("{NAME}: {detail}"))
}

fn unsupported(detail: impl std::fmt::Display) -> RuntimeError {
    unsupported_error(NAME, format!("{NAME}: {detail}"))
}

fn model_error(error: ReadError) -> RuntimeError {
    match error {
        ReadError::Invalid(message) => invalid(message),
        ReadError::Unsupported(message) => unsupported(message),
    }
}

fn source_error(source: std::io::Error) -> RuntimeError {
    crate::build_runtime_error(format!(
        "{NAME}: reading selected SavedModel folder: {source}"
    ))
    .with_builtin(NAME)
    .with_identifier("RunMat:deepLearning:InvalidInput")
    .with_source(source)
    .build()
}

struct Request<'a> {
    folder: String,
    output: Output<'a>,
    image_size: Option<ImageInputSize>,
    verbose: bool,
    namespace: Option<String>,
}

fn request(args: FunctionArgumentView<'_>) -> BuiltinResult<Request<'_>> {
    let (folder, options) = args
        .split_first()
        .ok_or_else(|| invalid("a SavedModel folder is required"))?;
    let folder = scalar_text(folder, NAME)?;
    if folder.is_empty() || folder.len() > 4096 || folder.as_bytes().contains(&0) {
        return Err(invalid("expected a nonempty local SavedModel folder"));
    }
    if !options.len().is_multiple_of(2) || options.len() > 12 {
        return Err(invalid("name-value arguments must be paired"));
    }
    let mut parsed = BTreeMap::new();
    for index in (0..options.len()).step_by(2) {
        let key = scalar_text(&options[index], NAME)?.to_ascii_lowercase();
        if !matches!(
            key.as_str(),
            "targetnetwork"
                | "outputlayertype"
                | "classes"
                | "imageinputsize"
                | "namespace"
                | "verbose"
        ) {
            return Err(invalid(format!("unknown name-value argument '{key}'")));
        }
        if parsed
            .insert(
                key,
                options.get(index + 1).expect("paired TensorFlow option"),
            )
            .is_some()
        {
            return Err(invalid("duplicate TensorFlow import option"));
        }
    }
    let logical = |value| logical_scalar(value, NAME, "Verbose");
    let verbose = parsed
        .get("verbose")
        .map(|value| logical(value))
        .transpose()?
        .unwrap_or(true);
    let namespace = parsed
        .get("namespace")
        .map(|value| {
            let namespace = scalar_text(value, NAME)?;
            if !is_namespace(&namespace) {
                return Err(invalid(
                    "Namespace must be a valid namespace name, such as myLayers or my.layers",
                ));
            }
            Ok(namespace)
        })
        .transpose()?;
    let image_size = parsed
        .get("imageinputsize")
        .map(|value| {
            // The option accepts a vector; the image-layer constructor owns the
            // stricter canonical row representation.
            if let Value::Tensor(tensor) = value {
                if matches!(tensor.shape(), [2 | 3, 1]) {
                    let row = tensor
                        .clone()
                        .reshape(vec![1, tensor.len()])
                        .map_err(|_| invalid("invalid ImageInputSize vector"))?;
                    return ImageInputSize::parse(&Value::Tensor(row), NAME).map(|(size, _)| size);
                }
            }
            ImageInputSize::parse(value, NAME).map(|(size, _)| size)
        })
        .transpose()?;
    let target = parsed
        .get("targetnetwork")
        .map(|value| scalar_text(value, NAME))
        .transpose()?;
    let requested = parsed
        .get("outputlayertype")
        .map(|value| scalar_text(value, NAME))
        .transpose()?;
    let requested = requested.as_ref().map(|value| value.to_ascii_lowercase());
    if requested.as_deref().is_some_and(|value| {
        !matches!(
            value,
            "classification" | "regression" | "pixelclassification"
        )
    }) {
        return Err(invalid("unknown OutputLayerType"));
    }
    let target = target.as_ref().map(|value| value.to_ascii_lowercase());
    let output = match target.as_deref() {
        Some("dlnetwork") => Output::None,
        None | Some("dagnetwork") => match requested.as_deref() {
            Some("classification") => Output::Classification(parsed.get("classes").copied()),
            Some("regression") if !parsed.contains_key("classes") => Output::Regression,
            Some("regression") => return Err(invalid("Classes requires a classification output")),
            Some("pixelclassification") => {
                return Err(unsupported("pixel classification is unsupported"))
            }
            None => {
                return Err(unsupported(
                    "this SavedModel profile requires OutputLayerType for a DAGNetwork",
                ))
            }
            _ => unreachable!("validated output"),
        },
        _ => return Err(invalid("TargetNetwork must be dagnetwork or dlnetwork")),
    };
    Ok(Request {
        folder,
        output,
        image_size,
        verbose,
        namespace,
    })
}

/// Whether `name` is a namespace name: identifiers joined by dots.
fn is_namespace(name: &str) -> bool {
    !name.is_empty()
        && name.split('.').all(|part| {
            part.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
                && part.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        })
}

/// The default namespace: the model folder's name, made a valid name.
fn default_namespace(folder: &str) -> String {
    let leaf = folder
        .trim_end_matches(['/', '\\'])
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or_default();
    let mut name: String = leaf
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    if !name.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        name.insert(0, 'x');
    }
    name
}

/// Writes each generated custom layer to `+Namespace/<class>.m` in the
/// current folder and constructs it, keyed by layer position.
async fn generate_custom_layers(
    runtime: Option<&RuntimeContext>,
    namespace: &str,
    layers: Vec<lower::CustomLayer>,
) -> BuiltinResult<BTreeMap<usize, Value>> {
    if layers.is_empty() {
        return Ok(BTreeMap::new());
    }
    let mut folder = std::path::PathBuf::new();
    for part in namespace.split('.') {
        folder.push(format!("+{part}"));
    }
    let write = async {
        let folder = runmat_filesystem::current_dir()?.join(&folder);
        runmat_filesystem::create_dir_all_async(&folder).await?;
        for layer in &layers {
            runmat_filesystem::write_async(
                folder.join(format!("{}.m", layer.class)),
                layer.source.as_bytes(),
            )
            .await?;
        }
        Ok::<_, std::io::Error>(())
    };
    match runtime {
        Some(runtime) => runtime.scope(write).await,
        None => write.await,
    }
    .map_err(|source| {
        crate::build_runtime_error(format!(
            "{NAME}: writing the generated custom layers to +{namespace}: {source}"
        ))
        .with_builtin(NAME)
        .with_identifier("RunMat:deepLearning:InvalidInput")
        .with_source(source)
        .build()
    })?;
    if let Some(Err(error)) = crate::user_functions::try_refresh_dynamic_functions(
        crate::user_functions::DynamicFunctionRefreshRequest::Default,
    )
    .await
    {
        return Err(error);
    }
    let mut objects = BTreeMap::new();
    for layer in layers {
        let qualified = format!("{namespace}.{}", layer.class);
        let args = [Value::CharArray(runmat_value::CharArray::new_row(
            &layer.name,
        ))];
        let result = match runtime {
            Some(runtime) => {
                crate::call_feval_async_with_outputs_in_context(
                    runtime,
                    Value::string(qualified.clone()),
                    &args,
                    1,
                )
                .await
            }
            None => {
                crate::call_feval_async_with_outputs(Value::string(qualified.clone()), &args, 1)
                    .await
            }
        }
        .map_err(|error| {
            unsupported(format!(
                "cannot construct the generated custom layer {qualified}: {}",
                error.message()
            ))
        })?;
        let object = match result.value() {
            Value::OutputList(values) if values.len() == 1 => values[0].clone(),
            other => other.clone(),
        };
        objects.insert(layer.position, object);
    }
    Ok(objects)
}

fn cancellation(runtime: Option<&RuntimeContext>) -> BuiltinResult<()> {
    if let Some(runtime) = runtime.filter(|runtime| runtime.is_cancelled()) {
        return Err(
            crate::build_runtime_error(format!("{NAME}: import was cancelled"))
                .with_builtin(NAME)
                .with_identifier(format!("{}:Cancelled", runtime.error_namespace()))
                .build(),
        );
    }
    Ok(())
}

pub(super) async fn from_folder(
    runtime: Option<&RuntimeContext>,
    requested_outputs: Option<usize>,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    let active = crate::context::legacy::active();
    let runtime = runtime.or(active.as_ref());
    if requested_outputs.is_some_and(|value| value > 1) {
        return Err(invalid("at most one output is supported"));
    }
    cancellation(runtime)?;
    if HostAllocationReceipt::policy(runtime).map_err(|source| {
        host_allocation_runtime_error(
            runtime,
            "RunMat:deepLearning:TensorFlowAllocation",
            "cannot admit TensorFlow SavedModel parsing",
            source,
        )
    })? == HostAllocationPolicy::Managed
    {
        return Err(unsupported(
            "managed host budgets are outside this TensorFlow importer profile",
        ));
    }
    let request = request(args)?;
    // R2023b version history: the function warns at each call.
    crate::warnings::emit(crate::warnings::WarningRequest {
        builtin: NAME,
        identifier: "RunMat:importTensorFlowNetwork:ToBeRemoved",
        message: "'importTensorFlowNetwork' is not recommended and will be removed in a \
                  future release. To import TensorFlow models, use \
                  importNetworkFromTensorFlow function.",
        show_identifier: false,
    })?;
    let progress = |line: &str| -> BuiltinResult<()> {
        if request.verbose {
            use crate::console::{record_console_line, ConsoleStream};
            record_console_line(ConsoleStream::Stdout, line.to_string())?;
        }
        Ok(())
    };
    progress("Importing the saved model...")?;
    let read = async {
        let source =
            ModelFolderInput::capture(Path::new(&request.folder), "TensorFlow SavedModel")?;
        let bytes = source.read("saved_model.pb", proto::MAX_FILE).await?;
        Ok::<_, std::io::Error>((source, bytes))
    };
    let (source, bytes) = match runtime {
        Some(runtime) => runtime.scope(read).await,
        None => read.await,
    }
    .map_err(source_error)?;
    cancellation(runtime)?;
    let model = proto::Model::decode(&bytes).map_err(model_error)?;
    progress("Translating the model, this may take a few minutes...")?;
    let mut plan = lower::admit(&model, request.image_size.as_ref()).map_err(model_error)?;
    let keras = async {
        match source
            .read(lower::METADATA_FILE, lower::METADATA_MAX_FILE)
            .await
        {
            Ok(bytes) => Ok(Some(bytes)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    };
    let keras = match runtime {
        Some(runtime) => runtime.scope(keras).await,
        None => keras.await,
    }
    .map_err(source_error)?;
    if let Some(bytes) = keras {
        let layers = lower::keras_layers(&bytes).map_err(model_error)?;
        plan.insert_training_only_layers(&layers)
            .map_err(model_error)?;
    }
    plan.check_target(&request.output).map_err(model_error)?;
    if plan.needs_checkpoint() {
        let bind = async {
            cancellation(runtime)?;
            let index = source
                .read(checkpoint::INDEX, checkpoint::MAX_INDEX)
                .await
                .map_err(source_error)?;
            let index = checkpoint::Index::decode(&index).map_err(model_error)?;
            cancellation(runtime)?;
            let shard = source
                .read(checkpoint::NUMERIC_SHARD, checkpoint::MAX_SHARD)
                .await
                .map_err(source_error)?;
            cancellation(runtime)?;
            plan.bind_checkpoint(&index, &shard).map_err(model_error)
        };
        match runtime {
            Some(runtime) => runtime.scope(bind).await?,
            None => bind.await?,
        }
    }
    cancellation(runtime)?;
    progress("Finished translation. Assembling network...")?;
    let namespace = request
        .namespace
        .clone()
        .unwrap_or_else(|| default_namespace(&request.folder));
    let custom = generate_custom_layers(runtime, &namespace, plan.custom_layers()).await?;
    let _entry = runtime.map(RuntimeContext::enter);
    let network = plan.publish(request.output, custom, runtime, NAME)?;
    source.check().map_err(source_error)?;
    cancellation(runtime)?;
    progress("Import finished.")?;
    Ok(network)
}

//! Bind a legacy weights-only HDF5 archive to the admitted architecture.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

use crate::builtins::io::hdf5::local_archive::{
    Archive, Error as ArchiveError, Floating, Group, Words,
};
use runmat_value::{Tensor, Value};

const MAX_ARCHIVE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_CLASSES: usize = 4096;

fn invalid(detail: impl std::fmt::Display) -> RuntimeError {
    invalid_for(NETWORK, detail)
}

fn unsupported(detail: impl std::fmt::Display) -> RuntimeError {
    unsupported_for(NETWORK, detail)
}

struct Request<'a> {
    model: String,
    weights: String,
    output: Output,
    size: Option<ImageInputSize>,
    classes: Option<&'a Value>,
}

fn request(args: FunctionArgumentView<'_>) -> BuiltinResult<Request<'_>> {
    let (file, rest) = args
        .split_first()
        .ok_or_else(|| invalid("a model file is required"))?;
    let model = path_text(file, NETWORK)?;
    require_json(&model, NETWORK)?;
    if !rest.len().is_multiple_of(2) {
        return Err(invalid("name-value arguments must be paired"));
    }
    let (mut weights, mut output, mut size, mut classes) = (None, None, None, None);
    for (index, pair) in rest.chunks_exact(2).enumerate() {
        let name = scalar_text(&pair[0], NETWORK)?;
        let value = rest.get(2 * index + 1).expect("paired option value");
        let duplicate = match name.to_ascii_lowercase().as_str() {
            "weightfile" => weights.replace(path_text(value, NETWORK)?).is_some(),
            "outputlayertype" => output.replace(output_type(value, NETWORK)?).is_some(),
            "imageinputsize" => size.replace(image_size(value, NETWORK)?).is_some(),
            "classes" => classes.replace(value).is_some(),
            _ => return Err(invalid(format!("unknown name-value argument '{name}'"))),
        };
        if duplicate {
            return Err(invalid(format!("duplicate name-value argument '{name}'")));
        }
    }
    let weights =
        weights.ok_or_else(|| invalid("JSON architecture requires an HDF5 WeightFile"))?;
    if !matches!(extension(&weights).as_deref(), Some("h5" | "hdf5")) {
        return Err(unsupported("WeightFile must be a legacy HDF5 archive"));
    }
    let output = output.ok_or_else(|| invalid("JSON architecture requires OutputLayerType"))?;
    match output {
        Output::PixelClassification => {
            return Err(unsupported("PixelClassification output is unsupported"))
        }
        Output::Regression if classes.is_some() => {
            return Err(invalid("Classes requires classification output"))
        }
        _ => {}
    }
    Ok(Request {
        model,
        weights,
        output,
        size,
        classes,
    })
}

fn archive_error(context: impl std::fmt::Display, error: ArchiveError) -> RuntimeError {
    match error {
        ArchiveError::Unsupported(_) => unsupported(format!("{context}: {error}")),
        _ => invalid(format!("{context}: {error}")),
    }
}

fn open_weights(filename: &str, runtime: Option<&RuntimeContext>) -> BuiltinResult<Archive> {
    let path = Path::new(filename);
    if path.file_name() != Some(path.as_os_str()) {
        return Archive::open(path, MAX_ARCHIVE_BYTES)
            .map_err(|error| archive_error(filename, error));
    }
    let directories =
        crate::builtins::common::path_search::search_directories(NETWORK).map_err(|source| {
            source.into_identified_runtime_error(NETWORK, "RunMat:deepLearning:InvalidInput")
        })?;
    for directory in directories {
        cancellation(runtime, NETWORK)?;
        match Archive::open(&directory.join(path), MAX_ARCHIVE_BYTES) {
            Ok(archive) => return Ok(archive),
            Err(ArchiveError::Io(error)) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(archive_error(filename, error)),
        }
    }
    Err(invalid(format!(
        "WeightFile '{filename}' was not found on the search path"
    )))
}

fn exact_links(
    group: &Group<'_>,
    expected: &BTreeSet<String>,
    description: &str,
) -> BuiltinResult<()> {
    let actual = group
        .links()
        .map_err(|error| archive_error(description, error))?;
    if actual.len() != expected.len() || !actual.iter().all(|name| expected.contains(name)) {
        return Err(invalid(format!(
            "{description}: archive members do not match their names"
        )));
    }
    Ok(())
}

type Bound = BTreeMap<String, (Tensor, Tensor)>;

fn bind(
    archive: &Archive,
    plan: &architecture::Plan,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<Bound> {
    let root = archive
        .root()
        .map_err(|error| archive_error("WeightFile", error))?;
    let declared = root
        .fixed_names("layer_names", plan.source_names().len())
        .map_err(|error| archive_error("layer_names", error))?;
    let names: BTreeSet<_> = declared.iter().cloned().collect();
    if names.len() != declared.len() || !names.iter().all(|name| plan.source_names().contains(name))
    {
        return Err(invalid("WeightFile has duplicate or unknown layer names"));
    }
    exact_links(&root, &names, "WeightFile")?;
    let mut required: BTreeMap<_, _> = plan.dense_shapes().collect();
    if required.is_empty() {
        return Err(unsupported(
            "this pretrained profile requires at least one Dense layer",
        ));
    }
    let mut slots = Vec::new();
    let mut spans = Vec::new();
    for name in names {
        cancellation(runtime, NETWORK)?;
        let group = root
            .group(&name)
            .map_err(|error| archive_error(&name, error))?;
        let names = group
            .fixed_names("weight_names", 2)
            .map_err(|error| archive_error(&name, error))?;
        let names: BTreeSet<_> = names.into_iter().collect();
        let Some([inputs, outputs]) = required.remove(name.as_str()) else {
            if !names.is_empty() {
                return Err(invalid(format!(
                    "parameterless layer '{name}' has checkpoint weights"
                )));
            }
            exact_links(&group, &names, &name)?;
            continue;
        };
        let direct: BTreeSet<_> = ["kernel:0".into(), "bias:0".into()].into_iter().collect();
        let nested = direct
            .iter()
            .map(|slot| format!("{name}/{slot}"))
            .collect::<BTreeSet<_>>();
        let group = if names == nested {
            exact_links(&group, &BTreeSet::from([name.clone()]), &name)?;
            group
                .group(&name)
                .map_err(|error| archive_error(&name, error))?
        } else if names == direct {
            group
        } else {
            return Err(invalid(format!(
                "layer '{name}' must name exactly kernel:0 and bias:0"
            )));
        };
        exact_links(&group, &direct, &name)?;
        let kernel = group
            .floating("kernel:0", &[inputs, outputs])
            .map_err(|error| archive_error(format_args!("layer '{name}' kernel"), error))?;
        let bias = group
            .floating("bias:0", &[outputs])
            .map_err(|error| archive_error(format_args!("layer '{name}' bias"), error))?;
        if kernel.class != bias.class {
            return Err(invalid(format!(
                "layer '{name}' mixes kernel and bias precision"
            )));
        }
        spans.extend([kernel.range(), bias.range()]);
        slots.push((name, [inputs, outputs], kernel, bias));
    }
    if let Some(name) = required.keys().next() {
        return Err(invalid(format!(
            "WeightFile is missing Dense layer '{name}'"
        )));
    }
    spans.sort_unstable_by_key(|span| span.start);
    if spans.windows(2).any(|pair| pair[0].end > pair[1].start) {
        return Err(invalid("WeightFile shares storage between parameters"));
    }
    let mut weights = BTreeMap::new();
    for (name, [inputs, outputs], kernel, bias) in slots {
        cancellation(runtime, NETWORK)?;
        // Keras C order [input, output] and MATLAB column-major [output,
        // input] are the same word order. Do not transpose the buffer.
        let kernel = read_tensor(&kernel, vec![outputs, inputs], &name)?;
        let bias = read_tensor(&bias, vec![outputs, 1], &name)?;
        weights.insert(name, (kernel, bias));
    }
    archive
        .check()
        .map_err(|error| archive_error("WeightFile", error))?;
    Ok(weights)
}

fn read_tensor(slot: &Floating<'_>, shape: Vec<usize>, layer: &str) -> BuiltinResult<Tensor> {
    match slot.read().map_err(|error| archive_error(layer, error))? {
        Words::Single(words) => Tensor::from_f32(words, shape),
        Words::Double(words) => Tensor::new(words, shape),
    }
    .map_err(|error| invalid(format!("layer '{layer}': {error}")))
}

fn model_error(source: RuntimeError) -> RuntimeError {
    let identifier = source
        .identifier()
        .unwrap_or("RunMat:deepLearning:InvalidInput")
        .to_owned();
    let detail = source
        .message()
        .strip_prefix("importKerasLayers: ")
        .unwrap_or(source.message());
    crate::build_runtime_error(format!("{NETWORK}: {detail}"))
        .with_builtin(NETWORK)
        .with_identifier(identifier)
        .with_source(source)
        .build()
}

pub(super) async fn from_file(
    runtime: Option<&RuntimeContext>,
    requested_outputs: Option<usize>,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    let active = crate::context::legacy::active();
    let runtime = runtime.or(active.as_ref());
    admit_invocation(runtime, requested_outputs, NETWORK)?;
    let request = request(args)?;
    let bytes = read_json(&request.model, runtime, NETWORK).await?;
    cancellation(runtime, NETWORK)?;
    let _entry = runtime.map(RuntimeContext::enter);
    let document = json::decode(&bytes).map_err(model_error)?;
    let plan = architecture::admit(
        document,
        Options {
            size: request.size,
            ..Options::default()
        },
    )
    .map_err(model_error)?;
    let classes = if matches!(request.output, Output::Classification) {
        let width = plan
            .output_features()
            .filter(|width| *width <= MAX_CLASSES)
            .ok_or_else(|| {
                unsupported("classification requires a feature output of at most 4096 channels")
            })?;
        Some(super::super::classification::imported_classes(
            request.classes,
            width,
            NETWORK,
        )?)
    } else {
        None
    };
    let weights = open_weights(&request.weights, runtime)?;
    let parameters = bind(&weights, &plan, runtime)?;
    cancellation(runtime, NETWORK)?;
    let network = plan.publish_trained(runtime, parameters, request.output, classes)?;
    weights
        .check()
        .map_err(|error| archive_error("WeightFile", error))?;
    cancellation(runtime, NETWORK)?;
    Ok(network)
}

//! Bind named legacy HDF5 weights to the admitted architecture.
use super::*;
use std::collections::{BTreeMap, BTreeSet};

use super::spatial::Slot;
use crate::builtins::io::hdf5::bounded::{Archive, Error as ArchiveError, Floating, Group, Words};
use runmat_value::{Tensor, Value};

const MAX_ARCHIVE_BYTES: usize = 64 * 1024 * 1024;
const MAX_CLASSES: usize = 4096;

fn invalid(detail: impl std::fmt::Display) -> RuntimeError {
    invalid_for(NETWORK, detail)
}

fn unsupported(detail: impl std::fmt::Display) -> RuntimeError {
    unsupported_for(NETWORK, detail)
}

struct Request<'a> {
    model: String,
    weights: Option<String>,
    output: Option<Output>,
    size: Option<ImageInputSize>,
    classes: Option<&'a Value>,
}

fn request(args: FunctionArgumentView<'_>) -> BuiltinResult<Request<'_>> {
    let (file, rest) = args
        .split_first()
        .ok_or_else(|| invalid("a model file is required"))?;
    let model = path_text(file, NETWORK)?;
    if !is_hdf5(&model) {
        require_json(&model, NETWORK)?;
    }
    let Some(names) =
        runmat_builtins::IMPORT_KERAS_NETWORK_DESCRIPTOR.option_offsets(1, rest.len())
    else {
        return Err(invalid("name-value arguments must be paired"));
    };
    let (mut weights, mut output, mut size, mut classes) = (None, None, None, None);
    for index in names {
        let name = scalar_text(&rest[index], NETWORK)?;
        let value = rest.get(index + 1).expect("paired option value");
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
    if weights.as_deref().is_some_and(|name| !is_hdf5(name)) {
        return Err(unsupported("WeightFile must be a legacy HDF5 archive"));
    }
    if !is_hdf5(&model) {
        if weights.is_none() {
            return Err(invalid("JSON architecture requires an HDF5 WeightFile"));
        }
        if output.is_none() {
            return Err(invalid("JSON architecture requires OutputLayerType"));
        }
    }
    if matches!(output, Some(Output::PixelClassification)) {
        return Err(unsupported("PixelClassification output is unsupported"));
    }
    Ok(Request {
        model,
        weights,
        output,
        size,
        classes,
    })
}

pub(super) fn archive_error(
    function: &'static str,
    context: impl std::fmt::Display,
    error: ArchiveError,
) -> RuntimeError {
    match error {
        ArchiveError::Unsupported(_) => unsupported_for(function, format!("{context}: {error}")),
        _ => invalid_for(function, format!("{context}: {error}")),
    }
}

pub(super) async fn open_archive(
    filename: &str,
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<Archive> {
    // A JSON source can suspend before this checkpoint archive opens.
    admit_unbounded_workspace(runtime, function)?;
    let bytes = read_file(filename, MAX_ARCHIVE_BYTES, runtime, function).await?;
    cancellation(runtime, function)?;
    Archive::from_bytes(bytes).map_err(|error| archive_error(function, filename, error))
}

fn exact_links(
    group: &Group<'_>,
    expected: &BTreeSet<String>,
    description: &str,
    function: &'static str,
) -> BuiltinResult<()> {
    let actual = group
        .links()
        .map_err(|error| archive_error(function, description, error))?;
    if actual.len() != expected.len() || !actual.iter().all(|name| expected.contains(name)) {
        return Err(invalid_for(
            function,
            format!("{description}: archive members do not match their names"),
        ));
    }
    Ok(())
}

fn manifest(
    group: &Group<'_>,
    name: &str,
    limit: usize,
    function: &'static str,
) -> BuiltinResult<Vec<String>> {
    let attributes = group
        .attribute_names()
        .map_err(|error| archive_error(function, name, error))?;
    let mut plain = None;
    let mut parts = BTreeMap::new();
    for attribute in &attributes {
        let Some(suffix) = attribute.strip_prefix(name) else {
            continue;
        };
        if suffix.is_empty() {
            plain = Some(attribute);
            continue;
        }
        let index = suffix
            .parse::<usize>()
            .ok()
            .filter(|index| suffix == index.to_string())
            .ok_or_else(|| invalid_for(function, format!("invalid {name} attribute suffix")))?;
        parts.insert(index, attribute);
    }
    if plain.is_some() && !parts.is_empty() {
        return Err(invalid_for(
            function,
            format!("ambiguous split and unsplit {name} manifests"),
        ));
    }
    if let Some(attribute) = plain {
        return group
            .names(attribute, limit)
            .map_err(|error| archive_error(function, name, error));
    }
    if parts.is_empty() {
        return Err(invalid_for(function, format!("missing {name} manifest")));
    }
    let mut names = Vec::new();
    for (expected, (index, attribute)) in parts.into_iter().enumerate() {
        if index != expected {
            return Err(invalid_for(
                function,
                format!("nonconsecutive {name} manifest parts"),
            ));
        }
        let part = group
            .names(attribute, limit - names.len())
            .map_err(|error| archive_error(function, attribute, error))?;
        if part.is_empty() {
            return Err(invalid_for(
                function,
                format!("empty part of split {name} manifest"),
            ));
        }
        names.extend(part);
    }
    Ok(names)
}

fn bind(
    root: &Group<'_>,
    plan: &architecture::Plan,
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<architecture::Weights> {
    let declared = manifest(root, "layer_names", plan.source_names().len(), function)?;
    let names: BTreeSet<_> = declared.iter().cloned().collect();
    if names.len() != declared.len() || !names.iter().all(|name| plan.source_names().contains(name))
    {
        return Err(invalid_for(
            function,
            "checkpoint has duplicate or unknown layer names",
        ));
    }
    exact_links(root, &names, "model weights", function)?;
    let mut required: BTreeMap<String, Vec<Slot>> = plan
        .parameter_slots()
        .map(|(name, slots)| (name.to_owned(), slots))
        .collect();
    if required.is_empty() {
        return Err(unsupported_for(
            function,
            "this pretrained profile requires at least one learnable layer",
        ));
    }
    let mut layers = Vec::new();
    let mut spans = Vec::new();
    for name in names {
        cancellation(runtime, function)?;
        let group = root
            .group(&name)
            .map_err(|error| archive_error(function, &name, error))?;
        let slots = required.remove(name.as_str());
        let listed = manifest(
            &group,
            "weight_names",
            slots.as_ref().map_or(0, Vec::len),
            function,
        )?;
        let listed: BTreeSet<_> = listed.into_iter().collect();
        let Some(slots) = slots else {
            exact_links(&group, &listed, &name, function)?;
            continue;
        };
        let direct: BTreeSet<_> = slots.iter().map(|slot| slot.name.to_owned()).collect();
        let nested = direct
            .iter()
            .map(|slot| format!("{name}/{slot}"))
            .collect::<BTreeSet<_>>();
        let group = if listed == nested {
            exact_links(&group, &BTreeSet::from([name.clone()]), &name, function)?;
            group
                .group(&name)
                .map_err(|error| archive_error(function, &name, error))?
        } else if listed == direct {
            group
        } else {
            let expected = slots
                .iter()
                .map(|slot| slot.name)
                .collect::<Vec<_>>()
                .join(", ");
            return Err(invalid_for(
                function,
                format!("layer '{name}' must name exactly {expected}"),
            ));
        };
        exact_links(&group, &direct, &name, function)?;
        let mut stored = Vec::with_capacity(slots.len());
        for slot in &slots {
            let data = group.floating(slot.name, &slot.keras).map_err(|error| {
                archive_error(
                    function,
                    format_args!("layer '{name}' {}", slot.name),
                    error,
                )
            })?;
            if stored
                .first()
                .is_some_and(|first: &Floating<'_>| first.class != data.class)
            {
                return Err(invalid_for(
                    function,
                    format!("layer '{name}' mixes parameter precision"),
                ));
            }
            spans.push(data.range());
            stored.push(data);
        }
        layers.push((name, slots, stored));
    }
    if let Some(name) = required.keys().next() {
        return Err(invalid_for(
            function,
            format!("WeightFile is missing learnable layer '{name}'"),
        ));
    }
    spans.sort_unstable_by_key(|span| span.start);
    if spans.windows(2).any(|pair| pair[0].end > pair[1].start) {
        return Err(invalid_for(
            function,
            "checkpoint shares storage between parameters",
        ));
    }
    let mut weights = BTreeMap::new();
    for (name, slots, stored) in layers {
        cancellation(runtime, function)?;
        let tensors = slots
            .iter()
            .zip(&stored)
            .map(|(slot, data)| read_tensor(data, slot, &name, function))
            .collect::<BuiltinResult<Vec<_>>>()?;
        weights.insert(name, tensors);
    }
    Ok(weights)
}

/// Row-major words of `extents` in column-major order of the same extents.
fn c_to_column_major<T: Copy>(words: &[T], extents: &[usize]) -> Vec<T> {
    let rank = extents.len();
    let mut out = Vec::with_capacity(words.len());
    let mut index = vec![0usize; rank];
    for _ in 0..words.len() {
        // `index` walks column-major order; compute its row-major offset.
        let offset = index
            .iter()
            .zip(extents)
            .fold(0usize, |offset, (&i, &n)| offset * n + i);
        out.push(words[offset]);
        for axis in 0..rank {
            index[axis] += 1;
            if index[axis] < extents[axis] {
                break;
            }
            index[axis] = 0;
        }
    }
    out
}

fn read_tensor(
    data: &Floating<'_>,
    slot: &Slot,
    layer: &str,
    function: &'static str,
) -> BuiltinResult<Tensor> {
    let words = data
        .read()
        .map_err(|error| archive_error(function, layer, error))?;
    let shape = slot.shape.clone();
    match words {
        Words::Single(words) if slot.reorder => {
            Tensor::from_f32(c_to_column_major(&words, &slot.keras), shape)
        }
        Words::Single(words) => Tensor::from_f32(words, shape),
        Words::Double(words) if slot.reorder => {
            Tensor::new(c_to_column_major(&words, &slot.keras), shape)
        }
        Words::Double(words) => Tensor::new(words, shape),
    }
    .map_err(|error| invalid_for(function, format!("layer '{layer}': {error}")))
}

pub(super) fn model_error(function: &'static str, source: RuntimeError) -> RuntimeError {
    if function == FUNCTION {
        return source;
    }
    let identifier = source
        .identifier()
        .unwrap_or("RunMat:deepLearning:InvalidInput")
        .to_owned();
    let detail = source
        .message()
        .strip_prefix("importKerasLayers: ")
        .unwrap_or(source.message());
    crate::build_runtime_error(format!("{function}: {detail}"))
        .with_builtin(function)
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
    let mut source = hdf5_model::read(&request.model, runtime, NETWORK).await?;
    cancellation(runtime, NETWORK)?;
    let _entry = runtime.map(RuntimeContext::enter);
    let output = source
        .loss
        .or(request.output)
        .ok_or_else(|| invalid("model has no saved loss; specify OutputLayerType"))?;
    if matches!(output, Output::Regression) && request.classes.is_some() {
        return Err(invalid("Classes requires classification output"));
    }
    let plan = architecture::admit(
        std::mem::take(&mut source.document),
        Options {
            size: request.size,
            ..Options::default()
        },
    )
    .map_err(|error| model_error(NETWORK, error))?;
    let classes = if matches!(output, Output::Classification) {
        let width = plan
            .output_features()
            .filter(|width| *width <= MAX_CLASSES)
            .ok_or_else(|| {
                unsupported("classification requires a feature output of at most 4096 channels")
            })?;
        if request.classes.is_none() {
            // R2026a importKerasNetwork, examples 1-3.
            crate::warnings::emit(crate::warnings::WarningRequest {
                builtin: NETWORK,
                identifier: "RunMat:importKerasNetwork:DefaultClasses",
                message: "Saved Keras networks do not include classes. Classes will be set to \
                          categorical(1:N), where N is the number of classes in the \
                          classification output layer of the network.  To specify classes, \
                          use the 'Classes' argument.",
                show_identifier: false,
            })?;
        }
        Some(super::super::classification::imported_classes(
            request.classes,
            width,
            NETWORK,
        )?)
    } else {
        None
    };
    let parameters =
        requested_weights(&source, request.weights.as_deref(), &plan, runtime, NETWORK).await?;
    cancellation(runtime, NETWORK)?;
    let network = plan.publish_trained(runtime, parameters, output, classes)?;
    cancellation(runtime, NETWORK)?;
    Ok(network)
}

pub(super) async fn layers_from_file(
    filename: &str,
    mut options: Options,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    let imports_weights = options.weights == Some(true);
    if imports_weights && !is_hdf5(filename) && options.weight_file.is_none() {
        require_json(filename, FUNCTION)?;
        return Err(invalid_for(
            FUNCTION,
            "JSON architecture requires WeightFile with ImportWeights=true",
        ));
    }
    if options
        .weight_file
        .as_deref()
        .is_some_and(|name| !is_hdf5(name))
    {
        return Err(unsupported_for(
            FUNCTION,
            "WeightFile must be a legacy HDF5 archive",
        ));
    }
    let weight_file = options.weight_file.take();
    let mut source = hdf5_model::read(filename, runtime, FUNCTION).await?;
    let _entry = runtime.map(RuntimeContext::enter);
    options.output = source.loss.or(options.output);
    let plan = architecture::admit(std::mem::take(&mut source.document), options)?;
    let parameters = if imports_weights {
        Some(requested_weights(&source, weight_file.as_deref(), &plan, runtime, FUNCTION).await?)
    } else {
        None
    };
    cancellation(runtime, FUNCTION)?;
    let result = plan.publish_layers(runtime, parameters)?;
    cancellation(runtime, FUNCTION)?;
    Ok(result)
}

async fn requested_weights(
    source: &hdf5_model::Source,
    separate: Option<&str>,
    plan: &architecture::Plan,
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<architecture::Weights> {
    if let Some(group) = source.inline_weights(function)? {
        if separate.is_some() {
            return Err(invalid_for(
                function,
                "WeightFile is only used when the model does not contain weights",
            ));
        }
        return bind(&group, plan, runtime, function);
    }
    let filename = separate.ok_or_else(|| {
        invalid_for(
            function,
            "model does not contain weights; specify WeightFile",
        )
    })?;
    let archive = open_archive(filename, runtime, function).await?;
    bind(
        &archive
            .root()
            .map_err(|error| archive_error(function, "WeightFile", error))?,
        plan,
        runtime,
        function,
    )
}

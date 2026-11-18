//! Bind named legacy HDF5 weights to the admitted architecture.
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

pub(super) fn open_archive(
    filename: &str,
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<Archive> {
    let path = Path::new(filename);
    if path.file_name() != Some(path.as_os_str()) {
        // A JSON source can suspend before this checkpoint archive opens.
        admit_unbounded_workspace(runtime, function)?;
        return Archive::open(path, MAX_ARCHIVE_BYTES)
            .map_err(|error| archive_error(function, filename, error));
    }
    let directories =
        crate::builtins::common::path_search::search_directories(function).map_err(|source| {
            source.into_identified_runtime_error(function, "RunMat:deepLearning:InvalidInput")
        })?;
    for directory in directories {
        admit_unbounded_workspace(runtime, function)?;
        match Archive::open(&directory.join(path), MAX_ARCHIVE_BYTES) {
            Ok(archive) => return Ok(archive),
            Err(ArchiveError::Io(error)) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(archive_error(function, filename, error)),
        }
    }
    Err(invalid_for(
        function,
        format!("HDF5 file '{filename}' was not found on the search path"),
    ))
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
            .fixed_names(attribute, limit)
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
            .fixed_names(attribute, limit - names.len())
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
    let mut required: BTreeMap<_, _> = plan.dense_shapes().collect();
    if required.is_empty() {
        return Err(unsupported_for(
            function,
            "this pretrained profile requires at least one Dense layer",
        ));
    }
    let mut slots = Vec::new();
    let mut spans = Vec::new();
    for name in names {
        cancellation(runtime, function)?;
        let group = root
            .group(&name)
            .map_err(|error| archive_error(function, &name, error))?;
        let dense = required.remove(name.as_str());
        let names = manifest(
            &group,
            "weight_names",
            dense.map_or(0, |(_, has_bias)| 1 + usize::from(has_bias)),
            function,
        )?;
        let names: BTreeSet<_> = names.into_iter().collect();
        let Some(([inputs, outputs], has_bias)) = dense else {
            exact_links(&group, &names, &name, function)?;
            continue;
        };
        let direct: BTreeSet<_> = std::iter::once("kernel:0")
            .chain(has_bias.then_some("bias:0"))
            .map(str::to_owned)
            .collect();
        let nested = direct
            .iter()
            .map(|slot| format!("{name}/{slot}"))
            .collect::<BTreeSet<_>>();
        let group = if names == nested {
            exact_links(&group, &BTreeSet::from([name.clone()]), &name, function)?;
            group
                .group(&name)
                .map_err(|error| archive_error(function, &name, error))?
        } else if names == direct {
            group
        } else {
            return Err(invalid_for(
                function,
                if has_bias {
                    format!("layer '{name}' must name exactly kernel:0 and bias:0")
                } else {
                    format!("bias-free layer '{name}' must name exactly kernel:0")
                },
            ));
        };
        exact_links(&group, &direct, &name, function)?;
        let kernel = group
            .floating("kernel:0", &[inputs, outputs])
            .map_err(|error| {
                archive_error(function, format_args!("layer '{name}' kernel"), error)
            })?;
        let bias = has_bias
            .then(|| group.floating("bias:0", &[outputs]))
            .transpose()
            .map_err(|error| archive_error(function, format_args!("layer '{name}' bias"), error))?;
        if bias.as_ref().is_some_and(|bias| bias.class != kernel.class) {
            return Err(invalid_for(
                function,
                format!("layer '{name}' mixes kernel and bias precision"),
            ));
        }
        spans.push(kernel.range());
        spans.extend(bias.iter().map(Floating::range));
        slots.push((name, [inputs, outputs], kernel, bias));
    }
    if let Some(name) = required.keys().next() {
        return Err(invalid_for(
            function,
            format!("WeightFile is missing Dense layer '{name}'"),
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
    for (name, [inputs, outputs], kernel, bias) in slots {
        cancellation(runtime, function)?;
        // Keras C order [input, output] and MATLAB column-major [output,
        // input] are the same word order. Do not transpose the buffer.
        let kernel = read_tensor(&kernel, vec![outputs, inputs], &name, function)?;
        let bias = bias
            .as_ref()
            .map(|bias| read_tensor(bias, vec![outputs, 1], &name, function))
            .transpose()?;
        weights.insert(name, architecture::DenseParameters { kernel, bias });
    }
    Ok(weights)
}

fn read_tensor(
    slot: &Floating<'_>,
    shape: Vec<usize>,
    layer: &str,
    function: &'static str,
) -> BuiltinResult<Tensor> {
    match slot
        .read()
        .map_err(|error| archive_error(function, layer, error))?
    {
        Words::Single(words) => Tensor::from_f32(words, shape),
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
    let mut source = native_model::read(&request.model, runtime, NETWORK).await?;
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
        Some(super::super::classification::imported_classes(
            request.classes,
            width,
            NETWORK,
        )?)
    } else {
        None
    };
    let (parameters, weights) =
        requested_weights(&source, request.weights.as_deref(), &plan, runtime, NETWORK)?;
    cancellation(runtime, NETWORK)?;
    let network = plan.publish_trained(runtime, parameters, output, classes)?;
    check_sources(&source, weights.as_ref(), NETWORK)?;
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
    let mut source = native_model::read(filename, runtime, FUNCTION).await?;
    let _entry = runtime.map(RuntimeContext::enter);
    options.output = source.loss.or(options.output);
    let plan = architecture::admit(std::mem::take(&mut source.document), options)?;
    let (parameters, weights) = if imports_weights {
        let (parameters, weights) =
            requested_weights(&source, weight_file.as_deref(), &plan, runtime, FUNCTION)?;
        (Some(parameters), weights)
    } else {
        (None, None)
    };
    cancellation(runtime, FUNCTION)?;
    let result = plan.publish_layers(runtime, parameters)?;
    check_sources(&source, weights.as_ref(), FUNCTION)?;
    cancellation(runtime, FUNCTION)?;
    Ok(result)
}

fn requested_weights(
    source: &native_model::Source,
    separate: Option<&str>,
    plan: &architecture::Plan,
    runtime: Option<&RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<(architecture::Weights, Option<Archive>)> {
    if let Some(group) = source.inline_weights(function)? {
        if separate.is_some() {
            return Err(invalid_for(
                function,
                "WeightFile is only used when the model does not contain weights",
            ));
        }
        return Ok((bind(&group, plan, runtime, function)?, None));
    }
    let filename = separate.ok_or_else(|| {
        invalid_for(
            function,
            "model does not contain weights; specify WeightFile",
        )
    })?;
    let archive = open_archive(filename, runtime, function)?;
    let parameters = bind(
        &archive
            .root()
            .map_err(|error| archive_error(function, "WeightFile", error))?,
        plan,
        runtime,
        function,
    )?;
    Ok((parameters, Some(archive)))
}

fn check_sources(
    source: &native_model::Source,
    extra: Option<&Archive>,
    function: &'static str,
) -> BuiltinResult<()> {
    if let Some(archive) = extra {
        archive
            .check()
            .map_err(|error| archive_error(function, "WeightFile", error))?;
    }
    source.check(function)
}

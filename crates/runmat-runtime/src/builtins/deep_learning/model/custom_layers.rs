//! Custom layers: user classes derived from `nnet.layer.Layer` in a network.
//!
//! A network keeps its public `Layers` (custom layer objects included) and a
//! private copy in which each custom layer has a stand-in built-in layer of
//! the same name and ports: a ReLU layer for one input, a depth
//! concatenation layer for several. Stand-ins only carry sizes; they never
//! compute. Topology, ports, learnables and
//! state admission read the stand-ins, so a custom layer must keep the size
//! of a single input, or join several inputs along the channel dimension.
//!
//! Execution runs the network one layer at a time. Each built-in layer runs
//! as a two-layer dlnetwork (an input layer for the value it reads, then the
//! layer itself). Each custom layer runs its `predict` method (`forward` for
//! `forward` calls when the class defines it) on dlarray inputs: formatted
//! for `nnet.layer.Formattable` layers, unformatted otherwise. Custom layers
//! run at inference only; a `dlfeval` trace through them is refused.
//!
//! Reference (R2026a): Define Custom Deep Learning Layers; nnet.layer.Layer;
//! nnet.layer.Formattable.

use std::collections::BTreeMap;

use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption as O};
use runmat_types::{standard, ClassIdentity};
use runmat_value::{CellArray, ObjectInstance, Tensor, Value};

use crate::builtins::deep_learning::arguments::DeepLearningObjectEdit as _;
use crate::builtins::deep_learning::{
    deep_learning_error, layer_helpers::layer_object, unsupported_error,
};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

/// The private property holding the stand-in layers the executor admits.
pub(in crate::builtins::deep_learning) const EXECUTION_LAYERS: &str = "_ExecutionLayers";

/// Whether `object` is an instance of a class derived from `nnet.layer.Layer`.
pub(in crate::builtins::deep_learning) fn is_custom_layer_object(object: &ObjectInstance) -> bool {
    K::from_identity(object.class_name()).is_none() && derives_from(object, standard::NNET_LAYER)
}

/// Whether the class of `object` derives from `ancestor`, by its selected
/// class facts or the class registry.
fn derives_from(object: &ObjectInstance, ancestor: runmat_types::StaticClassIdentity) -> bool {
    object.selected_class().is_some_and(|selected| {
        selected.ancestry().iter().any(|class| class.is(ancestor))
            || selected
                .declarations()
                .class_declarations()
                .values()
                .any(|class| {
                    class
                        .direct_superclasses
                        .iter()
                        .any(|parent| parent.is(ancestor))
                })
    }) || crate::class_registry::is_class_or_subclass(object.class_name(), &ancestor.owned())
}

fn is_custom_layer(value: &Value) -> bool {
    matches!(value, Value::Object(object) if is_custom_layer_object(object))
}

/// Whether the network holds custom layers.
pub(in crate::builtins::deep_learning) fn has_custom_layers(network: &ObjectInstance) -> bool {
    network.property(EXECUTION_LAYERS).is_some()
}

fn text(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::CharArray(chars) if chars.data().is_empty() => Some(String::new()),
        Value::CharArray(chars) => chars.row_string(),
        Value::String(runmat_value::StringElement::Text(text)) => Some(text.to_string()),
        _ => None,
    }
}

fn count(value: Option<&Value>) -> Option<usize> {
    let number = match value? {
        Value::Num(number) => *number,
        Value::Tensor(tensor) if tensor.len() == 1 => tensor.materialize_f64()[0],
        _ => return None,
    };
    (number >= 1.0 && number.fract() == 0.0 && number <= 4096.0).then_some(number as usize)
}

fn port_names(value: Option<&Value>) -> Option<Vec<String>> {
    match value? {
        Value::Cell(cell) => cell.data().iter().map(|name| text(Some(name))).collect(),
        Value::StringArray(names) => names
            .data()
            .iter()
            .map(|name| name.as_str().map(str::to_string))
            .collect(),
        other => text(Some(other)).map(|name| vec![name]),
    }
}

/// The stand-in built-in layer for a custom layer.
fn stand_in(object: &ObjectInstance, function: &'static str) -> BuiltinResult<Value> {
    let class = object.class_name().to_string();
    let name = text(object.property("Name"))
        .filter(|name| !name.is_empty())
        .ok_or_else(|| {
            deep_learning_error(
                function,
                format!("{function}: custom layer of class {class} needs a nonempty Name"),
            )
        })?;
    let inputs = count(object.property("NumInputs")).unwrap_or(1);
    if count(object.property("NumOutputs")).unwrap_or(1) != 1 {
        return Err(unsupported_error(
            function,
            format!("{function}: custom layer '{name}' has more than one output"),
        ));
    }
    let options = BTreeMap::from([(O::Name, Value::string(name.clone()))]);
    if inputs == 1 {
        return layer_object(K::Relu.class(), "ReLU", vec![], options, function);
    }
    let expected = (1..=inputs).map(|k| format!("in{k}")).collect::<Vec<_>>();
    if port_names(object.property("InputNames")).is_some_and(|names| names != expected) {
        return Err(unsupported_error(
            function,
            format!(
                "{function}: custom layer '{name}' must name its {inputs} inputs in1 to in{inputs}"
            ),
        ));
    }
    layer_object(
        K::DepthConcatenation.class(),
        "Depth concatenation",
        crate::builtins::deep_learning::graph::addition_ports(inputs, function)?.into(),
        options,
        function,
    )
}

pub(in crate::builtins::deep_learning) fn is_custom_layer_value(value: &Value) -> bool {
    is_custom_layer(value)
}

/// `layers` with each custom layer replaced by its stand-in, or `None` when
/// no layer is custom.
pub(in crate::builtins::deep_learning) fn stand_in_values(
    layers: &[Value],
    function: &'static str,
) -> BuiltinResult<Option<Vec<Value>>> {
    if !layers.iter().any(is_custom_layer) {
        return Ok(None);
    }
    layers
        .iter()
        .map(|layer| match layer {
            Value::Object(object) if is_custom_layer_object(object) => stand_in(object, function),
            other => Ok(other.clone()),
        })
        .collect::<BuiltinResult<Vec<_>>>()
        .map(Some)
}

/// The stand-in layers for `layers`, or `None` when no layer is custom.
pub(super) fn stand_ins(
    layers: &CellArray,
    function: &'static str,
) -> BuiltinResult<Option<CellArray>> {
    let Some(values) = stand_in_values(layers.data(), function)? else {
        return Ok(None);
    };
    let count = values.len();
    CellArray::new(values, count, 1)
        .map(Some)
        .map_err(|error| deep_learning_error(function, format!("{function}: {error}")))
}

/// Publish the public layers on a network admitted with their stand-ins.
pub(in crate::builtins::deep_learning) fn publish(
    mut network: Value,
    public: &[Value],
    function: &'static str,
) -> BuiltinResult<Value> {
    let Value::Object(object) = &mut network else {
        unreachable!("network constructor creates an object")
    };
    let execution = object
        .property("Layers")
        .cloned()
        .expect("admitted network has Layers");
    object.replace_dl_property(EXECUTION_LAYERS, execution)?;
    let context = crate::context::legacy::active();
    let (layers, roots) =
        super::layer_collection::layer_vector(context.as_ref(), public, function)?
            .into_value_and_lease();
    object.replace_dl_property("Layers", layers)?;
    drop(roots);
    Ok(network)
}

pub(in crate::builtins::deep_learning) fn inference_only(
    function: &'static str,
) -> crate::RuntimeError {
    unsupported_error(
        function,
        format!("{function}: networks with custom layers support inference only (predict, classify, and forward outside dlfeval)"),
    )
}

/// The network pass that runs the custom layers.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::builtins::deep_learning) enum Pass {
    Predict,
    Forward,
}

async fn call(
    runtime: Option<&RuntimeContext>,
    name: &str,
    args: &[Value],
) -> BuiltinResult<Value> {
    let result = match runtime {
        Some(runtime) => {
            crate::call_builtin_async_with_outputs_in_context(runtime, name, args, 1).await
        }
        None => crate::call_builtin_async_with_outputs(name, args, 1).await,
    }?;
    Ok(match result.value() {
        Value::OutputList(values) if values.len() == 1 => values[0].clone(),
        other => other.clone(),
    })
}

async fn format_of(runtime: Option<&RuntimeContext>, value: &Value) -> BuiltinResult<String> {
    Ok(text(Some(
        &call(runtime, "dims", std::slice::from_ref(value)).await?,
    ))
    .unwrap_or_default())
}

async fn data_of(runtime: Option<&RuntimeContext>, value: &Value) -> BuiltinResult<Value> {
    match value {
        Value::Object(object) if object.class_name().is(super::DLARRAY_CLASS) => {
            call(runtime, "extractdata", std::slice::from_ref(value)).await
        }
        other => Ok(other.clone()),
    }
}

async fn formatted(
    runtime: Option<&RuntimeContext>,
    data: Value,
    format: &str,
) -> BuiltinResult<Value> {
    call(runtime, "dlarray", &[data, Value::string(format)]).await
}

/// Calls `method(layer, inputs...)` with one output.
async fn invoke(
    runtime: Option<&RuntimeContext>,
    layer: &Value,
    method: &str,
    args: Vec<Value>,
) -> BuiltinResult<Value> {
    let result = match runtime {
        Some(runtime) => {
            crate::object::dispatch::call_method_or_member_index_with_fallback_in_context(
                runtime,
                layer.clone(),
                method.into(),
                args,
                1,
                None,
                None,
            )
            .await
        }
        None => {
            crate::object::dispatch::call_method_or_member_index_named_with_outputs(
                layer.clone(),
                method.into(),
                args,
                1,
                None,
            )
            .await
        }
    }?;
    Ok(result.try_into_single()?.value().clone())
}

/// Runs one custom layer on its formatted inputs and returns a formatted
/// output.
async fn run_custom(
    runtime: Option<&RuntimeContext>,
    layer: &ObjectInstance,
    inputs: Vec<Value>,
    pass: Pass,
    function: &'static str,
) -> BuiltinResult<Value> {
    let class: ClassIdentity = layer.class_name().clone();
    let name = text(layer.property("Name")).unwrap_or_default();
    let first_format = format_of(runtime, &inputs[0]).await?;
    let formattable = derives_from(layer, standard::NNET_FORMATTABLE);
    let mut args = Vec::with_capacity(inputs.len());
    for input in inputs {
        args.push(if formattable {
            input
        } else {
            // A layer without Formattable receives unformatted data in the
            // order of the dlarray format (spatial, channel, batch, time).
            let data = data_of(runtime, &input).await?;
            call(runtime, "dlarray", &[data]).await?
        });
    }
    let method = if pass == Pass::Forward
        && layer
            .selected_class()
            .is_some_and(|facts| facts.method_named("forward").is_some())
    {
        "forward"
    } else {
        "predict"
    };
    let output = invoke(runtime, &Value::Object(layer.clone()), method, args).await?;
    let is_dlarray =
        matches!(&output, Value::Object(object) if object.class_name().is(super::DLARRAY_CLASS));
    let format = if is_dlarray {
        format_of(runtime, &output).await?
    } else {
        String::new()
    };
    if !format.is_empty() {
        return Ok(output);
    }
    if formattable && is_dlarray {
        return Err(deep_learning_error(
            function,
            format!("{function}: custom layer '{name}' ({class}) returned an unformatted dlarray; a Formattable layer must return formatted data"),
        ));
    }
    let data = data_of(runtime, &output).await?;
    formatted(runtime, data, &first_format).await
}

/// The input layer for a two-layer network that runs a built-in layer on a
/// value of format `format` and size `size`.
fn input_layer_for(
    format: &str,
    size: &[usize],
    taken: &str,
    function: &'static str,
) -> BuiltinResult<Value> {
    let name = if taken == "input" { "input_1" } else { "input" };
    let options = BTreeMap::from([
        (O::Name, Value::string(name)),
        (O::Normalization, Value::string("none")),
    ]);
    let extent = |index: usize| size.get(index).copied().unwrap_or(1);
    match format {
        "SSCB" | "SSC" => {
            let (height, width, channels) = (extent(0), extent(1), extent(2));
            crate::builtins::deep_learning::layers::image_input::from_image_size(
                &super::input_spec::ImageInputSize {
                    height,
                    width,
                    channels,
                },
                vec![height as f64, width as f64, channels as f64],
                options,
                function,
            )
        }
        "CB" | "C" => layer_object(
                K::FeatureInput.class(),
                "Feature Input",
                vec![("InputSize", Value::Num(extent(0) as f64))],
                options,
                function,
            ),
        other => Err(unsupported_error(
            function,
            format!("{function}: custom-layer networks pass only SSCB or CB data between layers, got '{other}'"),
        )),
    }
}

async fn run_builtin(
    runtime: Option<&RuntimeContext>,
    input_layer: Value,
    layer: &Value,
    value: &Value,
    function: &'static str,
) -> BuiltinResult<Value> {
    let cell = CellArray::new(vec![input_layer, layer.clone()], 2, 1)
        .map_err(|error| deep_learning_error(function, format!("{function}: {error}")))?;
    let network = super::construction::network_object_from_layer_graph(
        super::DLNETWORK_CLASS,
        cell,
        None,
        BTreeMap::new(),
        function,
    )?;
    call(runtime, "predict", &[network, value.clone()]).await
}

fn layer_name(value: &Value) -> String {
    match value {
        Value::Object(object) => text(object.property("Name")).unwrap_or_default(),
        _ => String::new(),
    }
}

/// Runs a custom-layer network on `input`, a formatted dlarray (SSCB or CB),
/// and returns the formatted output of `output_layer` (by default the layer
/// the network's single output names).
pub(in crate::builtins::deep_learning) async fn execute(
    runtime: Option<&RuntimeContext>,
    network: &ObjectInstance,
    input: Value,
    pass: Pass,
    function: &'static str,
) -> BuiltinResult<Value> {
    if crate::builtins::deep_learning::autodiff::tape_is_active() {
        return Err(inference_only(function));
    }
    let execution = super::layer_collection::stored_layers(network, function)?;
    let public = match network.property("Layers") {
        Some(Value::ObjectArray(array)) if array.len() == execution.len() => array.data(),
        _ => {
            return Err(deep_learning_error(
                function,
                format!("{function}: custom-layer network lost its public Layers"),
            ))
        }
    };
    let (_, dag) = super::topology::Topology::inference_from_object(network, function)?;
    let sources = |index: usize| -> Vec<usize> {
        match &dag {
            Some(dag) => dag.inputs[index].clone(),
            None if index == 0 => Vec::new(),
            None => vec![index - 1],
        }
    };
    if !matches!(&execution[0], Value::Object(layer)
        if K::from_identity(layer.class_name()).is_some_and(K::is_input))
    {
        return Err(unsupported_error(
            function,
            format!("{function}: a custom-layer network must start with its input layer"),
        ));
    }
    let normalized = match &execution[0] {
        Value::Object(layer) => text(layer.property("Normalization"))
            .is_none_or(|value| value.eq_ignore_ascii_case("none")),
        _ => true,
    };
    let mut values: Vec<Option<Value>> = vec![None; execution.len()];
    values[0] = Some(input.clone());
    let mut last = 0;
    for index in 1..execution.len() {
        let from = sources(index);
        let Some(&first) = from.first() else {
            continue;
        };
        let inputs = from
            .iter()
            .map(|&source| {
                values[source].clone().ok_or_else(|| {
                    deep_learning_error(
                        function,
                        format!("{function}: custom-layer network reads a layer before it runs"),
                    )
                })
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        let output = match &public[index] {
            Value::Object(layer) if is_custom_layer_object(layer) => {
                if from.contains(&0) && !normalized {
                    return Err(unsupported_error(
                        function,
                        format!("{function}: a custom layer cannot read an input layer that normalizes its data"),
                    ));
                }
                run_custom(runtime, layer, inputs, pass, function).await?
            }
            Value::Object(layer) => match K::from_identity(layer.class_name()) {
                Some(kind) if kind.is_output() => inputs[0].clone(),
                Some(K::Addition) => {
                    let mut sum = inputs[0].clone();
                    for addend in &inputs[1..] {
                        sum = call(runtime, "plus", &[sum, addend.clone()]).await?;
                    }
                    sum
                }
                Some(K::DepthConcatenation) => {
                    let format = format_of(runtime, &inputs[0]).await?;
                    let dimension = format.find('C').ok_or_else(|| {
                        deep_learning_error(
                            function,
                            format!("{function}: depth concatenation needs a channel dimension"),
                        )
                    })? + 1;
                    let mut parts = vec![Value::Num(dimension as f64)];
                    for input in &inputs {
                        parts.push(data_of(runtime, input).await?);
                    }
                    let joined = call(runtime, "cat", &parts).await?;
                    formatted(runtime, joined, &format).await?
                }
                _ if inputs.len() == 1 => {
                    let value = &inputs[0];
                    let input_layer = if first == 0 {
                        execution[0].clone()
                    } else {
                        let format = format_of(runtime, value).await?;
                        let size = match call(runtime, "size", std::slice::from_ref(value)).await? {
                            Value::Tensor(tensor) => tensor
                                .materialize_f64()
                                .into_iter()
                                .map(|extent| extent as usize)
                                .collect::<Vec<_>>(),
                            Value::Num(extent) => vec![extent as usize],
                            _ => Vec::new(),
                        };
                        input_layer_for(&format, &size, &layer_name(&public[index]), function)?
                    };
                    run_builtin(runtime, input_layer, &execution[index], value, function).await?
                }
                _ => {
                    return Err(unsupported_error(
                        function,
                        format!(
                            "{function}: layer '{}' cannot run in a custom-layer network",
                            layer_name(&public[index])
                        ),
                    ))
                }
            },
            _ => unreachable!("admitted layers are objects"),
        };
        values[index] = Some(output);
        last = index;
    }
    values[last].take().ok_or_else(|| {
        deep_learning_error(function, format!("{function}: network produced no output"))
    })
}

/// The formatted network input for numeric `data`: images in height, width,
/// channel, observation order, or features with one row per observation.
pub(in crate::builtins::deep_learning) async fn formatted_input(
    runtime: Option<&RuntimeContext>,
    network: &ObjectInstance,
    data: Value,
    function: &'static str,
) -> BuiltinResult<Value> {
    if matches!(&data, Value::Object(object) if object.class_name().is(super::DLARRAY_CLASS)) {
        return Ok(data);
    }
    let execution = super::layer_collection::stored_layers(network, function)?;
    let Some(Value::Object(first)) = execution.first() else {
        return Err(deep_learning_error(
            function,
            format!("{function}: network has no layers"),
        ));
    };
    let data = call(runtime, "single", &[data]).await?;
    match K::from_identity(first.class_name()) {
        Some(K::ImageInput) => {
            let size = match first.property("InputSize") {
                Some(Value::Tensor(tensor)) => tensor
                    .materialize_f64()
                    .into_iter()
                    .map(|extent| extent as usize)
                    .collect::<Vec<_>>(),
                _ => Vec::new(),
            };
            let Value::Tensor(tensor) = data else {
                return Err(deep_learning_error(
                    function,
                    format!("{function}: expected numeric image data"),
                ));
            };
            let &[height, width, channels] = size.as_slice() else {
                return Err(unsupported_error(
                    function,
                    format!("{function}: expected a 2-D image input layer"),
                ));
            };
            let per = height * width * channels;
            if per == 0 || tensor.len() % per != 0 {
                return Err(deep_learning_error(
                    function,
                    format!("{function}: image data does not match the network input size"),
                ));
            }
            let batch = tensor.len() / per;
            let tensor = tensor
                .reshape(vec![height, width, channels, batch])
                .map_err(|error| deep_learning_error(function, format!("{function}: {error}")))?;
            formatted(runtime, Value::Tensor(tensor), "SSCB").await
        }
        Some(K::FeatureInput) => {
            let rows = call(runtime, "transpose", &[data]).await?;
            formatted(runtime, rows, "CB").await
        }
        _ => Err(unsupported_error(
            function,
            format!("{function}: custom-layer networks take image or feature input"),
        )),
    }
}

/// Scores in observation-by-class order from a formatted CB output.
pub(in crate::builtins::deep_learning) async fn observation_rows(
    runtime: Option<&RuntimeContext>,
    output: &Value,
    function: &'static str,
) -> BuiltinResult<Tensor> {
    let format = format_of(runtime, output).await?;
    let data = data_of(runtime, output).await?;
    let data = if format == "CB" || format == "C" {
        call(runtime, "transpose", &[data]).await?
    } else {
        data
    };
    match data {
        Value::Tensor(tensor) => Ok(tensor),
        Value::Num(value) => Tensor::from_f32(vec![value as f32], vec![1, 1])
            .map_err(|error| deep_learning_error(function, format!("{function}: {error}"))),
        _ => Err(deep_learning_error(
            function,
            format!("{function}: network output is not numeric"),
        )),
    }
}

/// `predict(net, X)` and `forward(net, X)` for a network with custom layers:
/// a dlarray input gives a dlarray output; numeric input to a legacy network
/// gives numeric scores with one row per observation.
pub(in crate::builtins::deep_learning) async fn predict(
    runtime: Option<&RuntimeContext>,
    requested_outputs: Option<usize>,
    network: &ObjectInstance,
    input: Value,
    options: usize,
    pass: Pass,
    function: &'static str,
) -> BuiltinResult<Vec<Value>> {
    if requested_outputs.is_some_and(|count| count > 1) || options > 0 {
        return Err(unsupported_error(
            function,
            format!("{function}: networks with custom layers take one input and return one output, without options"),
        ));
    }
    let dlarray_input =
        matches!(&input, Value::Object(object) if object.class_name().is(super::DLARRAY_CLASS));
    let formatted_in = formatted_input(runtime, network, input, function).await?;
    let output = execute(runtime, network, formatted_in, pass, function).await?;
    if dlarray_input {
        return Ok(vec![output]);
    }
    Ok(vec![Value::Tensor(
        observation_rows(runtime, &output, function).await?,
    )])
}

/// Refuses layer edits (Learnables or State assignment) on a network with
/// custom layers.
pub(in crate::builtins::deep_learning) fn refuse_edit(
    network: &ObjectInstance,
    function: &'static str,
) -> BuiltinResult<()> {
    if has_custom_layers(network) {
        return Err(inference_only(function));
    }
    Ok(())
}

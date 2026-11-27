use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, Value};

use crate::{BuiltinResult, RuntimeError};

use super::model::{
    is_deep_learning_network_object,
    layer_collection::{layer_vector, stored_layers},
    topology::{self, Topology},
};
use super::{layer_names, layers_from_value, object, object_with_identity, string_array};

pub(in crate::builtins) use super::class_registration::ensure_layer_graph_class_registered;

pub(in crate::builtins::deep_learning) fn addition_layer(
    count: usize,
    name: &str,
    accumulator: super::model::execution::host::network::AdditionAccumulator,
    function: &'static str,
) -> BuiltinResult<Value> {
    use super::model::execution::host::network::AdditionAccumulator;
    use super::{layer_helpers::character_row, layer_object};
    use runmat_builtins::{
        DeepLearningLayerKind as K, DeepLearningLayerOption as O,
        DeepLearningLayerStructuralProperty as P,
    };
    let mut properties = addition_ports(count, function)?
        .into_iter()
        .collect::<Vec<_>>();
    if accumulator == AdditionAccumulator::PositiveZero {
        properties.push((
            P::AdditionAccumulator.canonical_name(),
            character_row(AdditionAccumulator::POSITIVE_ZERO),
        ));
    }
    layer_object(
        K::Addition.class(),
        "Addition",
        properties,
        std::collections::BTreeMap::from([(O::Name, Value::string(name))]),
        function,
    )
}

pub(super) fn addition_ports(
    count: usize,
    function: &'static str,
) -> BuiltinResult<[(&'static str, Value); 4]> {
    use super::{layer_helpers::character_row, model::ports::numbered_input_names};
    let input_names = numbered_input_names(count, function)?;
    let ports = |names: Vec<Value>| {
        let count = names.len();
        CellArray::new(names, 1, count)
            .map(Value::Cell)
            .map_err(|error| graph_error(function, error))
    };
    Ok([
        ("NumInputs", Value::Num(count as f64)),
        (
            "InputNames",
            ports(input_names.iter().map(|name| character_row(name)).collect())?,
        ),
        ("NumOutputs", Value::Num(1.0)),
        ("OutputNames", ports(vec![character_row("out")])?),
    ])
}
fn graph_error(function: &'static str, message: impl Into<String>) -> RuntimeError {
    super::errors::descriptor_error(function, message, &runmat_builtins::GRAPH_INVALID_INPUT)
}

#[runtime_builtin(
    name = "layerGraph",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::graph"
)]
pub(super) async fn layer_graph_builtin(
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output("layerGraph", &runmat_builtins::GRAPH_INVALID_INPUT)?;
    if args.len() > 1 {
        return Err(graph_error(
            "layerGraph",
            "layerGraph: expected zero inputs or one layer collection",
        ));
    }
    let layers = args
        .first()
        .map(|value| graph_source_layers(value, "layerGraph"))
        .transpose()?
        .unwrap_or_default();
    let connections = args.first().and_then(topology::connections_value);
    layer_graph_from_layers(None, layers, connections, "layerGraph")
}

// Extraction and metadata consumers preserve graph topology. Numerical
// consumers continue to select their execution profile independently.
fn graph_source_layers<'a>(value: &'a Value, function: &'static str) -> BuiltinResult<&'a [Value]> {
    match value {
        Value::Object(object)
            if object.class_name().is(super::LAYER_GRAPH_CLASS)
                || is_deep_learning_network_object(object) =>
        {
            stored_layers(object, function)
        }
        Value::Object(_) | Value::ObjectArray(_) | Value::Cell(_) | Value::OutputList(_) => {
            layers_from_value(value, function)
        }
        _ => Err(graph_error(
            function,
            format!("{function}: layers must be a layer object, Layer vector, or cell collection"),
        )),
    }
}

pub(in crate::builtins::deep_learning) fn graph_connections(
    layers: &[Value],
    connections: Option<&Value>,
    function: &'static str,
) -> BuiltinResult<Value> {
    if !topology::implicit_connections(connections) {
        Topology::inspect(layers, connections, function)?;
        return Ok(connections.expect("explicit connections").clone());
    }
    let connections = topology::sequential_connections(layers, function)?;
    Topology::inspect(layers, Some(&connections), function)?;
    Ok(connections)
}

pub(super) fn layer_graph_from_layers(
    runtime: Option<&crate::context::RuntimeContext>,
    layers: &[Value],
    connections: Option<&Value>,
    function: &'static str,
) -> BuiltinResult<Value> {
    let _entry = runtime.map(crate::context::RuntimeContext::enter);
    let context = crate::context::legacy::active();
    let runtime = runtime.or(context.as_ref());
    let connections = graph_connections(layers, connections, function)?;
    let names = layer_names(layers, function)?;
    let count = names.len();
    // R2026a LayerGraph InputNames lists the input layers and OutputNames the
    // output layers, each as a 1-by-N cell array of character vectors.
    let ports = |select: fn(runmat_builtins::DeepLearningLayerKind) -> bool| {
        let cells = layers
            .iter()
            .zip(&names)
            .filter(|(layer, _)| {
                matches!(layer, Value::Object(object)
                    if runmat_builtins::DeepLearningLayerKind::from_identity(object.class_name())
                        .is_some_and(select))
            })
            .map(|(_, name)| super::layer_helpers::character_row(name))
            .collect::<Vec<_>>();
        let width = cells.len();
        CellArray::new(cells, 1, width)
            .map(Value::Cell)
            .map_err(|error| graph_error(function, error))
    };
    let input_names = ports(|kind| kind.is_input())?;
    let output_names = ports(|kind| kind.is_output())?;
    let layers = layer_vector(runtime, layers, function)?;
    ensure_layer_graph_class_registered();
    layers.with_owned(|layers| {
        object_with_identity(
            super::LAYER_GRAPH_CLASS,
            [
                ("Layers", layers),
                ("LayerNames", string_array(names, vec![count, 1], function)?),
                ("Connections", connections),
                ("InputNames", input_names),
                ("OutputNames", output_names),
            ],
        )
    })
}

#[runtime_builtin(
    name = "analyzeNetwork",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::graph"
)]
pub(super) async fn analyze_network_builtin(network: Value) -> BuiltinResult<Value> {
    super::errors::admit_single_output("analyzeNetwork", &runmat_builtins::GRAPH_INVALID_INPUT)?;
    if !matches!(
        network,
        Value::Object(_) | Value::ObjectArray(_) | Value::Cell(_) | Value::OutputList(_)
    ) {
        return Err(graph_error(
            "analyzeNetwork",
            "analyzeNetwork: expected a layer graph, network, or layer collection",
        ));
    }
    let layers = graph_source_layers(&network, "analyzeNetwork")?;
    Topology::inspect(
        layers,
        topology::connections_value(&network),
        "analyzeNetwork",
    )?;
    let names = layer_names(layers, "analyzeNetwork")?;
    object(
        "nnet.cnn.NetworkAnalysis",
        vec![
            ("NumLayers", Value::Num(layers.len() as f64)),
            (
                "LayerNames",
                string_array(names, vec![layers.len(), 1], "analyzeNetwork")?,
            ),
            (
                "Diagnostics",
                Value::String("RunMat metadata analysis completed without launching UI".into()),
            ),
        ],
    )
}

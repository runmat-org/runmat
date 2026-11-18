use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, StructValue, Value};

use crate::{BuiltinResult, RuntimeError};

use super::model::{layer_collection::stored_layers, topology::Topology};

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
use super::{layer_names, layers_from_value, object, string_array};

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
    let layers = if args.is_empty() {
        &[][..]
    } else if let Some(Value::Object(graph)) = args.first().filter(|value| {
        matches!(value, Value::Object(graph) if graph.class_name().is(super::LAYER_GRAPH_CLASS))
    }) {
        // A metadata copy preserves real fan-out and ordered fan-in even
        // when no inference route can consume this graph yet.
        if graph.property("Layers").is_some() {
            stored_layers(graph, "layerGraph")?
        } else {
            &[][..]
        }
    } else if matches!(
        args.first(),
        Some(Value::Object(_) | Value::Cell(_) | Value::OutputList(_))
    ) {
        layers_from_value(&args[0], "layerGraph")?
    } else {
        return Err(graph_error(
            "layerGraph",
            "layerGraph: layers must be a layer object or cell collection",
        ));
    };
    let connections = args
        .first()
        .and_then(super::model::topology::connections_value)
        .cloned()
        .unwrap_or_else(|| Value::Struct(StructValue::new()));
    let layer_count = layers.len();
    let context = crate::context::legacy::active();
    let layers_cell = crate::execution::structure::cell::from_values(
        context.as_ref(),
        &[layer_count, 1],
        layers,
    )?;
    layers_cell.with_owned(|layers_cell| {
        let Value::Cell(layers) = layers_cell else {
            unreachable!("cell constructor")
        };
        layer_graph_from_cell(layers, connections, "layerGraph")
    })
}

pub(super) fn layer_graph_from_cell(
    layers: CellArray,
    connections: Value,
    function: &'static str,
) -> BuiltinResult<Value> {
    let names = layer_names(layers.data(), function)?;
    Topology::inspect(layers.data(), Some(&connections), function)?;
    let count = names.len();
    object(
        "nnet.cnn.LayerGraph",
        vec![
            ("Layers", Value::Cell(layers)),
            ("LayerNames", string_array(names, vec![count, 1], function)?),
            ("Connections", connections),
        ],
    )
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
        Value::Object(_) | Value::Cell(_) | Value::OutputList(_)
    ) {
        return Err(graph_error(
            "analyzeNetwork",
            "analyzeNetwork: expected a layer graph, network, or layer collection",
        ));
    }
    let layers = layers_from_value(&network, "analyzeNetwork")?;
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

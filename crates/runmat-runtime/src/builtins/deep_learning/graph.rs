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

/// R2026a `replaceLayer(lgraph,layerName,larray)` for a LayerGraph.
#[runtime_builtin(
    name = "replaceLayer",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::graph"
)]
pub(super) async fn replace_layer_builtin(
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const NAME: &str = "replaceLayer";
    super::errors::admit_single_output(NAME, &runmat_builtins::GRAPH_INVALID_INPUT)?;
    let fail = |detail: &str| graph_error(NAME, format!("{NAME}: {detail}"));
    if args.len() != 3 {
        return Err(fail(
            "expected a layer graph, a layer name and replacement layers",
        ));
    }
    let Value::Object(graph) = &args[0] else {
        return Err(fail("the first input must be a LayerGraph"));
    };
    if !graph.class_name().is(super::LAYER_GRAPH_CLASS) {
        return Err(fail("the first input must be a LayerGraph"));
    }
    let old = super::scalar_text(&args[1], NAME)
        .map_err(|_| fail("layerName must be a character vector or string scalar"))?;
    let layers = stored_layers(graph, NAME)?;
    let names = layer_names(layers, NAME)?;
    let index = names
        .iter()
        .position(|name| *name == old)
        .ok_or_else(|| fail(&format!("layer '{old}' does not exist")))?;
    let replacement = layers_from_value(&args[2], NAME)?;
    if replacement.is_empty() {
        return Err(fail("larray must contain at least one layer"));
    }
    let chain = layer_names(replacement, NAME)?;
    if chain.iter().enumerate().any(|(position, name)| {
        chain[..position].contains(name)
            || names
                .iter()
                .enumerate()
                .any(|(other, kept)| other != index && kept == name)
    }) {
        return Err(fail("replacement layer names must be unique in the graph"));
    }
    let connections = topology::replace_layer_connections(graph, &old, &chain, NAME)?;
    let mut updated = Vec::with_capacity(layers.len() + replacement.len() - 1);
    updated.extend_from_slice(&layers[..index]);
    updated.extend_from_slice(replacement);
    updated.extend_from_slice(&layers[index + 1..]);
    layer_graph_from_layers(None, &updated, Some(&connections), NAME)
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

/// True for the values `plot` draws as a layer graph.
pub(in crate::builtins) fn is_plottable_layer_graph(value: &Value) -> bool {
    matches!(value, Value::Object(object)
        if object.class_name().is(super::LAYER_GRAPH_CLASS)
            || is_deep_learning_network_object(object))
}

/// R2026a `plot(lgraph)` / `plot(net)`: a layered top-down drawing of the
/// network. Each layer is a marker labeled with its name; each connection is
/// a line from the source layer to the destination layer. A layer's row is
/// its longest path from an input, and layers that share a row are spread
/// left to right in layer order.
pub(in crate::builtins) async fn plot_layer_graph(value: &Value) -> BuiltinResult<f64> {
    const NAME: &str = "plot";
    let Value::Object(object) = value else {
        unreachable!("checked by is_plottable_layer_graph")
    };
    let layers = stored_layers(object, NAME)?;
    let names = layer_names(layers, NAME)?;
    let edges = topology::layer_edges(value, &names, NAME)?;
    let count = names.len();
    // Longest-path depth by relaxation; a graph admitted at construction is acyclic.
    let mut depth = vec![0usize; count];
    for _ in 0..count {
        let mut changed = false;
        for &(from, to) in &edges {
            if depth[to] < depth[from] + 1 {
                depth[to] = depth[from] + 1;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let rows = depth.iter().copied().max().map_or(0, |deepest| deepest + 1);
    let mut x = vec![0.0; count];
    for row in 0..rows {
        let members: Vec<usize> = (0..count).filter(|&index| depth[index] == row).collect();
        let offset = (members.len() as f64 - 1.0) / 2.0;
        for (position, &index) in members.iter().enumerate() {
            x[index] = position as f64 - offset;
        }
    }
    let y: Vec<f64> = depth.iter().map(|&row| -(row as f64)).collect();
    let mut edge_x = Vec::with_capacity(edges.len() * 3);
    let mut edge_y = Vec::with_capacity(edges.len() * 3);
    for &(from, to) in &edges {
        edge_x.extend([x[from], x[to], f64::NAN]);
        edge_y.extend([y[from], y[to], f64::NAN]);
    }
    let row_vector = |values: Vec<f64>| {
        let width = values.len();
        runmat_value::Tensor::new(values, vec![1, width])
            .map(Value::Tensor)
            .map_err(|error| graph_error(NAME, error))
    };
    let color = row_vector(vec![0.0, 0.4470, 0.7410])?;
    let was_held = crate::builtins::plotting::state::current_hold_enabled();
    let handle = crate::builtins::plotting::plot::plot_builtin(vec![
        row_vector(edge_x)?,
        row_vector(edge_y)?,
        Value::string("-"),
        Value::string("Color"),
        color.clone(),
    ])
    .await?;
    crate::call_builtin_async("hold", &[Value::string("on")]).await?;
    crate::builtins::plotting::plot::plot_builtin(vec![
        row_vector(x.clone())?,
        row_vector(y.clone())?,
        Value::string("o"),
        Value::string("MarkerSize"),
        Value::Num(4.0),
        Value::string("MarkerFaceColor"),
        color.clone(),
        Value::string("Color"),
        color,
    ])
    .await?;
    for (index, name) in names.iter().enumerate() {
        crate::call_builtin_async(
            "text",
            &[
                Value::Num(x[index] + 0.08),
                Value::Num(y[index]),
                Value::string(name.as_str()),
                Value::string("Interpreter"),
                Value::string("none"),
            ],
        )
        .await?;
    }
    if !was_held {
        crate::call_builtin_async("hold", &[Value::string("off")]).await?;
    }
    crate::call_builtin_async("axis", &[Value::string("off")]).await?;
    Ok(handle)
}

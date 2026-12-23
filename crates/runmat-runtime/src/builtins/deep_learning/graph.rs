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

/// A LayerGraph whose layers are listed out of dependency order (for
/// example a branch added by `addLayers` after the layer that consumes it)
/// is reordered so every layer follows its producers, as DAGNetwork and
/// dlnetwork list their layers. Returns `None` when the order is already
/// topological or the value is not a LayerGraph.
pub(in crate::builtins::deep_learning) fn topologically_sorted_graph(
    value: &Value,
    function: &'static str,
) -> BuiltinResult<Option<Value>> {
    let Value::Object(graph) = value else {
        return Ok(None);
    };
    if !graph.class_name().is(super::LAYER_GRAPH_CLASS)
        || topology::implicit_connections(graph.property("Connections"))
    {
        return Ok(None);
    }
    let layers = stored_layers(graph, function)?;
    let names = layer_names(layers, function)?;
    let (sources, destinations) = topology::connection_endpoints(graph, layers, function)?;
    let index_of = |endpoint: &str| {
        let layer = endpoint.split('/').next().unwrap_or_default();
        names.iter().position(|name| name == layer)
    };
    let mut producers = vec![Vec::new(); names.len()];
    for (source, destination) in sources.iter().zip(&destinations) {
        if let (Some(from), Some(to)) = (index_of(source), index_of(destination)) {
            producers[to].push(from);
        }
    }
    // Kahn's algorithm, taking the earliest listed ready layer each time.
    let mut placed = vec![false; names.len()];
    let mut order = Vec::with_capacity(names.len());
    while order.len() < names.len() {
        let Some(next) = (0..names.len())
            .find(|&index| !placed[index] && producers[index].iter().all(|&p| placed[p]))
        else {
            return Ok(None);
        };
        placed[next] = true;
        order.push(next);
    }
    if order
        .iter()
        .enumerate()
        .all(|(position, &index)| position == index)
    {
        return Ok(None);
    }
    let sorted: Vec<Value> = order.iter().map(|&index| layers[index].clone()).collect();
    let connections = graph.property("Connections").cloned();
    layer_graph_from_layers(None, &sorted, connections.as_ref(), function).map(Some)
}

/// Layers, connection sources and destinations, and whether the input was a
/// dlnetwork.
type EditableGraph<'a> = (&'a [Value], Vec<String>, Vec<String>, bool);

/// The layer graph behind a LayerGraph or network edit: its layers and its
/// connection endpoints, and whether the input was a dlnetwork.
fn editable_graph<'a>(
    value: &'a Value,
    function: &'static str,
) -> BuiltinResult<EditableGraph<'a>> {
    let Value::Object(graph) = value else {
        return Err(graph_error(
            function,
            format!("{function}: the first input must be a LayerGraph or dlnetwork"),
        ));
    };
    let network = graph.class_name().is(super::model::DLNETWORK_CLASS);
    if !(network || graph.class_name().is(super::LAYER_GRAPH_CLASS)) {
        return Err(graph_error(
            function,
            format!("{function}: the first input must be a LayerGraph or dlnetwork"),
        ));
    }
    let layers = stored_layers(graph, function)?;
    let (sources, destinations) = topology::connection_endpoints(graph, layers, function)?;
    Ok((layers, sources, destinations, network))
}

/// Publishes an edited graph as the input's class. An edited dlnetwork is
/// uninitialized, as R2026a documents; `initialize` completes it.
async fn publish_edited_graph(
    runtime: Option<&crate::context::RuntimeContext>,
    layers: &[Value],
    sources: Vec<String>,
    destinations: Vec<String>,
    network: bool,
    function: &'static str,
) -> BuiltinResult<Value> {
    let connections = topology::connection_rows(sources, destinations, function)?;
    let graph = layer_graph_from_layers(runtime, layers, Some(&connections), function)?;
    if !network {
        return Ok(graph);
    }
    let args = [
        graph,
        Value::String("Initialize".into()),
        Value::Bool(false),
    ];
    let rooted = match runtime {
        Some(runtime) => crate::call_builtin_async_in_context(runtime, "dlnetwork", &args).await?,
        None => crate::call_builtin_async("dlnetwork", &args).await?,
    };
    Ok(rooted.value().clone())
}

/// R2026a `addLayers(lgraph,larray)` and `addLayers(net,larray)`: the
/// layers are added and connected to each other in order, unconnected to the
/// existing layers.
#[runtime_builtin(
    name = "addLayers",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::deep_learning::graph"
)]
pub(super) async fn add_layers_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const NAME: &str = "addLayers";
    super::errors::admit_single_output(NAME, &runmat_builtins::GRAPH_INVALID_INPUT)?;
    if !runmat_builtins::ADD_LAYERS_DESCRIPTOR.accepts_input_count(args.len()) {
        return Err(graph_error(
            NAME,
            "addLayers: expected a LayerGraph or dlnetwork and the layers to add",
        ));
    }
    let (layers, mut sources, mut destinations, network) = editable_graph(&args[0], NAME)?;
    let added = layers_from_value(&args[1], NAME)?;
    let names = layer_names(layers, NAME)?;
    let chain = layer_names(added, NAME)?;
    if chain.iter().any(String::is_empty) {
        return Err(graph_error(NAME, "addLayers: added layers must have names"));
    }
    if chain
        .iter()
        .enumerate()
        .any(|(position, name)| chain[..position].contains(name) || names.contains(name))
    {
        return Err(graph_error(
            NAME,
            "addLayers: layer names must be unique in the graph",
        ));
    }
    for pair in chain.windows(2) {
        sources.push(pair[0].clone());
        destinations.push(pair[1].clone());
    }
    let mut updated = layers.to_vec();
    updated.extend_from_slice(added);
    publish_edited_graph(
        runtime.as_ref(),
        &updated,
        sources,
        destinations,
        network,
        NAME,
    )
    .await
}

/// R2026a `connectLayers(lgraph,s,d)` and `connectLayers(net,s,d)`: `s`
/// names a layer or `layer/outputPort`, `d` a layer or `layer/inputPort`
/// that is not yet connected.
#[runtime_builtin(
    name = "connectLayers",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::deep_learning::graph"
)]
pub(super) async fn connect_layers_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const NAME: &str = "connectLayers";
    super::errors::admit_single_output(NAME, &runmat_builtins::GRAPH_INVALID_INPUT)?;
    if !runmat_builtins::CONNECT_LAYERS_DESCRIPTOR.accepts_input_count(args.len()) {
        return Err(graph_error(
            NAME,
            "connectLayers: expected a LayerGraph or dlnetwork, a source and a destination",
        ));
    }
    let (layers, mut sources, mut destinations, network) = editable_graph(&args[0], NAME)?;
    let source = super::scalar_text(&args[1], NAME)?;
    let destination = super::scalar_text(&args[2], NAME)?;
    let names = layer_names(layers, NAME)?;
    for endpoint in [&source, &destination] {
        let layer = endpoint.split('/').next().unwrap_or_default();
        if !names.iter().any(|name| name == layer) {
            return Err(graph_error(
                NAME,
                format!("connectLayers: layer '{layer}' does not exist"),
            ));
        }
    }
    if destinations.contains(&destination) {
        return Err(graph_error(
            NAME,
            format!("connectLayers: destination '{destination}' is already connected"),
        ));
    }
    sources.push(source);
    destinations.push(destination);
    publish_edited_graph(
        runtime.as_ref(),
        layers,
        sources,
        destinations,
        network,
        NAME,
    )
    .await
}

/// R2026a `netUpdated = initialize(net)` and `initialize(net,X1,...,XN)`:
/// the network's layers and connections are admitted again as a connected
/// dlnetwork, and every unset learnable and state value is initialized (from
/// the example inputs when given). Set values are kept; an initialized
/// network is returned unchanged.
#[runtime_builtin(
    name = "initialize",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::deep_learning::graph"
)]
pub(super) async fn initialize_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    const NAME: &str = "initialize";
    super::errors::admit_single_output(NAME, &runmat_builtins::GRAPH_INVALID_INPUT)?;
    let Some(Value::Object(net)) = args.view().first() else {
        return Err(graph_error(
            NAME,
            "initialize: the first input must be a dlnetwork",
        ));
    };
    if !net.class_name().is(super::model::DLNETWORK_CLASS) {
        return Err(graph_error(
            NAME,
            "initialize: the first input must be a dlnetwork",
        ));
    }
    if matches!(net.property("Initialized"), Some(Value::Bool(true))) {
        if args.len() > 1 {
            return Err(graph_error(
                NAME,
                "initialize: example inputs require an uninitialized network",
            ));
        }
        return Ok(Value::Object(net.clone()));
    }
    let (layers, sources, destinations, _) = editable_graph(&args[0], NAME)?;
    let connections = topology::connection_rows(sources, destinations, NAME)?;
    let graph = layer_graph_from_layers(runtime.as_ref(), layers, Some(&connections), NAME)?;
    let mut call = Vec::with_capacity(args.len());
    call.push(graph);
    call.extend(args.view().iter().skip(1).cloned());
    let rooted = match runtime.as_ref() {
        Some(runtime) => crate::call_builtin_async_in_context(runtime, "dlnetwork", &call).await?,
        None => crate::call_builtin_async("dlnetwork", &call).await?,
    };
    Ok(rooted.value().clone())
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
#[cfg(feature = "plot-core")]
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
#[cfg(feature = "plot-core")]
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

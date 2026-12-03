//! Canonical producer-port bindings for sequential and supported DAG inference.
use super::ports::{named_predictors::NamedPredictors, DataInputs};
use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationPolicy, HostAllocationReceipt,
};
use std::collections::{HashMap, VecDeque};

#[cfg(test)]
mod tests;

pub(super) const SEQUENTIAL_FEEDFORWARD: &str = "sequential-feedforward";
pub(super) const HOST_DAG_FEEDFORWARD: &str = "host-dag-feedforward";
pub(super) const NAMED_PREDICTOR_METADATA: &str = "named-predictor-metadata";
/// An uninitialized dlnetwork whose graph is not yet executable, such as one
/// left with an unconnected layer by `addLayers`.
pub(super) const UNINITIALIZED_GRAPH_METADATA: &str = "uninitialized-graph-metadata";

pub(in crate::builtins) fn validate_sequential_connections(
    network: &ObjectInstance,
    function: &'static str,
) -> BuiltinResult<()> {
    Topology::from_object(network, function).map(|_| ())
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Endpoint {
    Data(DataPort),
    Hidden(usize),
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct DataPort {
    layer: usize,
    port: usize,
}

pub(super) fn is_next_data_layer(from: usize, to: usize) -> bool {
    from.checked_add(1) == Some(to)
}

#[derive(Default)]
pub(in crate::builtins::deep_learning) struct Topology {
    hidden_edges: HashMap<usize, usize>,
    /// Index by destination layer, then canonical input port; table row
    /// order is immaterial. Absent slots are valid graph metadata only.
    data_sources: Option<Vec<Vec<Option<DataPort>>>>,
}

/// An inference-only, forward-indexed, single-result data program. Every
/// producer has at least one consumer except the last result, which owns its
/// output directly. Sources are retained in destination port order.
pub(in crate::builtins::deep_learning) struct HostDag {
    pub(super) inputs: Vec<Vec<usize>>,
    pub(super) users: Vec<usize>,
    /// Results other than the last layer, in layer order: layers that feed
    /// no other layer (the extra outputs of a multi-output network).
    pub(super) outputs: Vec<usize>,
}

impl Topology {
    pub(super) fn source_for_hidden(&self, target: usize) -> Option<usize> {
        self.hidden_edges.get(&target).copied()
    }

    /// Layers other than the last that feed no layer through an explicit
    /// data connection: the extra results of a multi-output graph.
    pub(super) fn data_sinks(&self) -> Vec<usize> {
        let Some(data) = self
            .data_sources
            .as_ref()
            .filter(|_| self.hidden_edges.is_empty())
        else {
            return Vec::new();
        };
        let mut used = vec![false; data.len()];
        for source in data.iter().flatten().flatten() {
            if let Some(slot) = used.get_mut(source.layer) {
                *slot = true;
            }
        }
        (1..data.len().saturating_sub(1))
            .filter(|&index| !used[index])
            .collect()
    }

    pub(super) fn consumes_hidden(&self, source: usize) -> bool {
        self.hidden_edges.values().any(|&index| index == source)
    }

    pub(super) fn from_object(
        network: &ObjectInstance,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        let value = network.property("Connections");
        if implicit_connections(value) && network.property("Layers").is_none() {
            return Ok(Self::default());
        }
        let layers = super::layer_collection::stored_layers(network, function)?;
        Self::admit(layers, value, function)
    }

    pub(super) fn admit(
        layers: &[Value],
        value: Option<&Value>,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        let graph = Self::inspect(layers, value, function)?;
        graph.require_linear(layers, function)?;
        Ok(graph)
    }

    pub(super) fn inference_from_object(
        network: &ObjectInstance,
        function: &'static str,
    ) -> BuiltinResult<(Self, Option<HostDag>)> {
        if network.class_name().is(DLNETWORK_CLASS) && network.property("Layers").is_some() {
            if matches!(network.property("SupportedExecution"), Some(Value::String(profile))
                if profile.as_str() == Some(NAMED_PREDICTOR_METADATA))
            {
                return Err(connection_error(
                    function,
                    "execution with multiple named predictors is not supported",
                ));
            }
            let layers = super::layer_collection::stored_layers(network, function)?;
            return Self::for_dlnetwork(layers, network.property("Connections"), function);
        }
        if !network.class_name().is(DAG_NETWORK_CLASS) {
            return Self::from_object(network, function).map(|topology| (topology, None));
        }
        let layers = super::layer_collection::stored_layers(network, function)?;
        Self::for_inference(layers, network.property("Connections"), function)
    }

    /// Admit metadata for an explicitly wired, uninitialized single-result
    /// graph. No parameter geometry or executable plan is inferred here.
    pub(super) fn for_named_predictors(
        layers: &[Value],
        connections: Option<&Value>,
        declaration: &runmat_value::StringArray,
        runtime: Option<&crate::context::RuntimeContext>,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        let fail = |detail| connection_error(function, detail);
        let binding = NamedPredictors::admit(layers, declaration, runtime, function)?;
        if binding.root_count() < 2 || !has_numbered_data_inputs(layers) {
            return Err(fail(
                "named predictor metadata requires multiple typed data roots and a numbered join",
            ));
        }
        let graph = Self::inspect_in(layers, connections, runtime, function)?;
        binding.checkpoint()?;
        let data = graph
            .data_sources
            .as_ref()
            .ok_or_else(|| fail("named predictors require explicit data connections"))?;
        let ports = super::ports::from_layers(layers, function)?;
        if !graph.hidden_edges.is_empty() || ports.has_recurrent_ports() {
            return Err(fail(
                "named predictor metadata does not support recurrent side ports",
            ));
        }
        // As in the host DAG profile, forward ordering plus at least one
        // downstream use of every nonterminal layer proves a single sink.
        let mut used = vec![false; layers.len()];
        for (index, (layer, slots)) in layers.iter().zip(data).enumerate() {
            if index.is_multiple_of(128) {
                binding.checkpoint()?;
            }
            let Value::Object(layer) = layer else {
                unreachable!("inspected layers");
            };
            let kind = ForwardLayerKind::from_identity(layer.class_name())
                .filter(|kind| !kind.is_output())
                .ok_or_else(|| {
                    fail("named predictor metadata requires canonical non-loss layers")
                })?;
            if kind.is_input() != slots.is_empty() {
                return Err(fail("named graph roots must be typed input layers"));
            }
            for slot in slots {
                let Some(source) = slot else {
                    return Err(fail(
                        "named predictor metadata requires every data port to be bound",
                    ));
                };
                if source.port != 0 || source.layer >= index {
                    return Err(fail("data producers must precede their consumers"));
                }
                used[source.layer] = true;
            }
        }
        if used[..used.len() - 1].contains(&false) {
            return Err(fail(
                "named predictor metadata requires a single terminal result",
            ));
        }
        binding.checkpoint()?;
        Ok(graph)
    }

    pub(super) fn for_dlnetwork(
        layers: &[Value],
        connections: Option<&Value>,
        function: &'static str,
    ) -> BuiltinResult<(Self, Option<HostDag>)> {
        if !has_numbered_data_inputs(layers) {
            return Self::admit(layers, connections, function).map(|topology| (topology, None));
        }
        let (topology, dag) = Self::for_inference(layers, connections, function)?;
        if dag.is_some()
            && matches!(layers.last(), Some(Value::Object(layer))
                if ForwardLayerKind::from_identity(layer.class_name()).is_some_and(ForwardLayerKind::is_output))
        {
            return Err(connection_error(
                function,
                "branched dlnetwork requires a result layer without a legacy loss layer",
            ));
        }
        Ok((topology, dag))
    }

    /// Admit an uninitialized dlnetwork. R2026a keeps an edited dlnetwork
    /// uninitialized, and possibly disconnected, until `initialize`: when the
    /// graph is not executable, its connections must still name existing
    /// layers and ports, and the result is marked as metadata only (`true`).
    /// Execution and `initialize` admit the graph again and report why it is
    /// not executable.
    pub(super) fn for_uninitialized_dlnetwork(
        layers: &[Value],
        connections: Option<&Value>,
        function: &'static str,
    ) -> BuiltinResult<(Self, Option<HostDag>, bool)> {
        match Self::for_dlnetwork(layers, connections, function) {
            Ok((topology, dag)) => Ok((topology, dag, false)),
            Err(error) => match Self::inspect(layers, connections, function) {
                Ok(topology) => Ok((topology, None, true)),
                Err(_) => Err(error),
            },
        }
    }

    pub(in crate::builtins::deep_learning) fn for_inference(
        layers: &[Value],
        connections: Option<&Value>,
        function: &'static str,
    ) -> BuiltinResult<(Self, Option<HostDag>)> {
        let graph = Self::inspect(layers, connections, function)?;
        if graph.require_linear(layers, function).is_ok() {
            return Ok((graph, None));
        }
        let routes = graph.host_dag(layers, function)?;
        Ok((graph, Some(routes)))
    }

    fn host_dag(&self, layers: &[Value], function: &'static str) -> BuiltinResult<HostDag> {
        let fail = |detail| connection_error(function, detail);
        let data = self
            .data_sources
            .as_ref()
            .ok_or_else(|| fail("host DAG inference requires explicit data connections"))?;
        if !self.hidden_edges.is_empty() || data.len() < 3 {
            return Err(fail(
                "host DAG inference requires a single data input and result, with no hidden edges",
            ));
        }
        let mut users = vec![0usize; data.len()];
        let mut inputs = Vec::with_capacity(data.len());
        for (index, (layer, slots)) in layers.iter().zip(data).enumerate() {
            let Value::Object(layer) = layer else {
                unreachable!("inspected layers")
            };
            let kind = ForwardLayerKind::from_identity(layer.class_name());
            use ForwardLayerKind as K;
            if !(matches!(kind, Some(K::FeatureInput | K::ImageInput)) && index == 0
                || matches!(kind, Some(K::ClassificationOutput | K::RegressionOutput)) && index > 0
                || matches!(
                    kind,
                    Some(
                        K::Addition
                            | K::DepthConcatenation
                            | K::KerasFlattenCStyle
                            | K::OnnxFlatten
                            | K::OnnxElementwiseAffine
                            | K::BatchNormalization
                            | K::Prelu
                            | K::Relu
                            | K::Elu
                            | K::Softmax
                            | K::FullyConnected
                            | K::Convolution2D
                            | K::GroupedConvolution2D
                            | K::MaxPooling2D
                            | K::AveragePooling2D
                            | K::Dropout
                    )
                ) && index > 0)
            {
                return Err(fail(
                    "layer is not supported by the host DAG inference profile",
                ));
            }
            let mut sources = Vec::with_capacity(slots.len());
            for slot in slots {
                let Some(source) = slot else {
                    return Err(fail(
                        "host DAG inference requires every data input port to be bound",
                    ));
                };
                if source.port != 0 || source.layer >= index {
                    return Err(fail("host DAG data producers must precede their consumers"));
                }
                users[source.layer] += 1;
                sources.push(source.layer);
            }
            inputs.push(sources);
        }
        if !inputs[0].is_empty() || users[0] == 0 {
            return Err(fail("host DAG inference requires exactly one input layer"));
        }
        // An output layer ends its branch; every other layer that feeds no
        // layer is an extra network result, published in layer order.
        for (layer, &count) in layers.iter().zip(&users) {
            if count != 0
                && matches!(layer, Value::Object(layer) if ForwardLayerKind::from_identity(layer.class_name()).is_some_and(ForwardLayerKind::is_output))
            {
                return Err(fail("output layers must be terminal layers"));
            }
        }
        let outputs = (1..users.len() - 1)
            .filter(|&index| users[index] == 0)
            .collect();
        Ok(HostDag {
            inputs,
            users,
            outputs,
        })
    }

    pub(in crate::builtins::deep_learning) fn inspect(
        layers: &[Value],
        value: Option<&Value>,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        let active = crate::context::legacy::active();
        Self::inspect_in(layers, value, active.as_ref(), function)
    }

    fn inspect_in(
        layers: &[Value],
        value: Option<&Value>,
        runtime: Option<&crate::context::RuntimeContext>,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        if implicit_connections(value) {
            return Ok(Self::default());
        }
        admit_numbered_graph_scratch_in(layers, runtime, function)?;
        let Some(Value::Object(table)) = value else {
            return Err(connection_error(
                function,
                "expected a Source/Destination table",
            ));
        };
        if !crate::builtins::table::is_tabular_object(table)
            || crate::builtins::table::table_variable_names_from_object(table)
                .map_err(|error| connection_error(function, error))?
                != ["Source", "Destination"]
        {
            return Err(connection_error(
                function,
                "expected a Source/Destination table",
            ));
        }
        let source = table_rows::text(table, "Connections", "Source", function)?;
        let destination = table_rows::text(table, "Connections", "Destination", function)?;
        if source.len() != destination.len() {
            return Err(connection_error(function, "column lengths differ"));
        }
        let names = layer_names(layers, function)?;
        let indices = names
            .iter()
            .enumerate()
            .map(|(index, name)| (name.as_str(), index))
            .collect::<HashMap<_, _>>();
        if indices.len() != names.len() {
            return Err(connection_error(function, "layer names must be unique"));
        }
        let ports = super::ports::from_layers(layers, function)?;
        let data_inputs = layers
            .iter()
            .map(|layer| super::ports::data_inputs(layer, function))
            .collect::<BuiltinResult<Vec<_>>>()?;
        let mut data_sources = data_inputs
            .iter()
            .map(|inputs| vec![None; inputs.len()])
            .collect::<Vec<_>>();
        let mut graph = Self::default();
        for (source, destination) in source.into_iter().zip(destination) {
            let from = parse_endpoint(&indices, &data_inputs, &source, true)
                .ok_or_else(|| connection_error(function, format!("invalid source '{source}'")))?;
            let to =
                parse_endpoint(&indices, &data_inputs, &destination, false).ok_or_else(|| {
                    connection_error(function, format!("invalid destination '{destination}'"))
                })?;
            match (from, to) {
                (Endpoint::Data(from), Endpoint::Data(to)) => {
                    if data_sources[to.layer][to.port].replace(from).is_some() {
                        return Err(connection_error(function, "duplicate data destination"));
                    }
                }
                (Endpoint::Hidden(from), Endpoint::Hidden(to))
                    if from < to
                        && ports.exposes_hidden(from)
                        && ports.hidden_inputs().any(|index| index == to) =>
                {
                    let width = |index: usize| -> BuiltinResult<usize> {
                        let Value::Object(layer) = &layers[index] else {
                            unreachable!("admitted GRU endpoint")
                        };
                        let width = layer.property("NumHiddenUnits").ok_or_else(|| {
                            connection_error(function, "GRU endpoint is missing NumHiddenUnits")
                        })?;
                        positive_usize(width, function, "NumHiddenUnits")
                    };
                    if width(from)? != width(to)? {
                        return Err(connection_error(
                            function,
                            "connected GRU hidden ports must have the same width",
                        ));
                    }
                    if graph.hidden_edges.insert(to, from).is_some() {
                        return Err(connection_error(function, "duplicate hidden destination"));
                    }
                }
                _ => {
                    return Err(connection_error(
                        function,
                        format!("unsupported edge '{source}' to '{destination}'"),
                    ))
                }
            }
        }
        require_acyclic(&data_sources, &graph.hidden_edges, function)?;
        graph.data_sources = Some(data_sources);
        Ok(graph)
    }

    fn require_linear(&self, layers: &[Value], function: &'static str) -> BuiltinResult<()> {
        if has_numbered_data_inputs(layers) {
            return Err(connection_error(
                function,
                "multi-input data layers require the DAG execution planner",
            ));
        }
        // An output layer before the last one ends a branch of a
        // multi-output graph. A layer array connects its layers in order,
        // so there it is invalid input; with connections the host DAG
        // planner takes the graph.
        let early_output = layers.iter().rev().skip(1).any(|layer| {
            matches!(layer, Value::Object(layer) if ForwardLayerKind::from_identity(layer.class_name()).is_some_and(ForwardLayerKind::is_output))
        });
        let Some(data_sources) = &self.data_sources else {
            if early_output {
                return Err(deep_learning_error(
                    function,
                    format!("{function}: output layers must be terminal layers"),
                ));
            }
            return Ok(());
        };
        if early_output {
            return Err(connection_error(
                function,
                "output layers must be terminal layers",
            ));
        }
        let linear = data_sources.iter().enumerate().all(|(target, sources)| {
            if target == 0 {
                sources.iter().all(Option::is_none)
            } else {
                matches!(sources.as_slice(), [Some(DataPort { layer, port: 0 })]
                    if is_next_data_layer(*layer, target))
            }
        });
        if !linear {
            return Err(connection_error(
                function,
                "the data path must connect every consecutive layer",
            ));
        }
        Ok(())
    }
}

pub(super) fn has_numbered_data_inputs(layers: &[Value]) -> bool {
    layers.iter().any(|layer| {
        matches!(layer, Value::Object(layer)
        if ForwardLayerKind::from_identity(layer.class_name())
            .is_some_and(ForwardLayerKind::has_numbered_data_inputs))
    })
}

// A supported single-input/result branch necessarily has a numbered join.
// This scan only selects the scratch policy; Topology::inspect and host_dag
// still prove the actual ports, routing, graph ordering and supported kinds.
pub(super) fn admit_numbered_graph_scratch(
    layers: &[Value],
    function: &'static str,
) -> BuiltinResult<()> {
    let active = crate::context::legacy::active();
    admit_numbered_graph_scratch_in(layers, active.as_ref(), function)
}

pub(super) fn admit_numbered_graph_scratch_in(
    layers: &[Value],
    runtime: Option<&crate::context::RuntimeContext>,
    function: &'static str,
) -> BuiltinResult<()> {
    if !has_numbered_data_inputs(layers) {
        return Ok(());
    }
    let policy = HostAllocationReceipt::policy(runtime).map_err(|source| {
        host_allocation_runtime_error(
            runtime,
            "RunMat:deepLearning:GraphAllocation",
            "cannot admit Connections analysis",
            source,
        )
    })?;
    if policy == HostAllocationPolicy::Managed {
        return Err(connection_error(
            function,
            "multi-input graph analysis does not support a managed host budget",
        ));
    }
    Ok(())
}

fn require_acyclic(
    data: &[Vec<Option<DataPort>>],
    hidden: &HashMap<usize, usize>,
    function: &'static str,
) -> BuiltinResult<()> {
    let mut predecessors = vec![0usize; data.len()];
    let mut consumers = vec![Vec::new(); data.len()];
    let mut bind = |source: usize, target: usize| {
        predecessors[target] += 1;
        consumers[source].push(target);
    };
    for (target, inputs) in data.iter().enumerate() {
        for source in inputs.iter().flatten() {
            bind(source.layer, target);
        }
    }
    for (&target, &source) in hidden {
        bind(source, target);
    }
    let mut ready = predecessors
        .iter()
        .enumerate()
        .filter_map(|(layer, &count)| (count == 0).then_some(layer))
        .collect::<VecDeque<_>>();
    let mut count = 0;
    while let Some(layer) = ready.pop_front() {
        count += 1;
        for &target in &consumers[layer] {
            predecessors[target] -= 1;
            if predecessors[target] == 0 {
                ready.push_back(target);
            }
        }
    }
    if count != data.len() {
        return Err(connection_error(function, "connection cycle"));
    }
    Ok(())
}

pub(in crate::builtins::deep_learning) fn implicit_connections(value: Option<&Value>) -> bool {
    value.is_none()
        || matches!(value, Some(Value::Struct(connections)) if connections.fields.is_empty())
}

fn connection_error(function: &'static str, detail: impl std::fmt::Display) -> crate::RuntimeError {
    unsupported_error(
        function,
        format!("{function}: unsupported Connections: {detail}"),
    )
}

fn parse_endpoint(
    indices: &HashMap<&str, usize>,
    inputs: &[DataInputs],
    name: &str,
    source: bool,
) -> Option<Endpoint> {
    let (layer, suffix) = if let Some(&layer) = indices.get(name) {
        (layer, None)
    } else {
        let (layer, port) = name.rsplit_once('/')?;
        (*indices.get(layer)?, Some(port))
    };
    if suffix == Some("hidden") {
        return Some(Endpoint::Hidden(layer));
    }
    let port = if source {
        matches!(suffix, None | Some("out")).then_some(0)?
    } else {
        inputs[layer].index(suffix)?
    };
    Some(Endpoint::Data(DataPort { layer, port }))
}

pub(in crate::builtins::deep_learning) fn connections_value(source: &Value) -> Option<&Value> {
    match source {
        Value::Object(object)
            if object.class_name().is(LAYER_GRAPH_CLASS)
                || is_deep_learning_network_object(object) =>
        {
            object.property("Connections")
        }
        _ => None,
    }
}

/// Publish consecutive data edges. The first numbered input of a
/// multi-input layer participates in the chain; other slots stay unbound.
pub(in crate::builtins::deep_learning) fn sequential_connections(
    layers: &[Value],
    function: &'static str,
) -> BuiltinResult<Value> {
    admit_numbered_graph_scratch(layers, function)?;
    let names = layer_names(layers, function)?;
    let destinations = names
        .iter()
        .zip(layers)
        .skip(1)
        .map(|(name, layer)| {
            Ok(match super::ports::data_inputs(layer, function)? {
                DataInputs::Numbered(_) => format!("{name}/in1"),
                _ => name.clone(),
            })
        })
        .collect::<BuiltinResult<Vec<_>>>()?;
    let sources = names.into_iter().take(destinations.len()).collect();
    connection_rows(sources, destinations, function)
}

pub(in crate::builtins::deep_learning) fn connection_rows(
    sources: Vec<String>,
    destinations: Vec<String>,
    function: &'static str,
) -> BuiltinResult<Value> {
    let edges = sources.len();
    if destinations.len() != edges {
        return Err(connection_error(function, "column lengths differ"));
    }
    let sources = string_array(sources, vec![edges, 1], function)?;
    let destinations = string_array(destinations, vec![edges, 1], function)?;
    crate::builtins::table::table_from_columns(
        vec!["Source".into(), "Destination".into()],
        vec![sources, destinations],
    )
    .map_err(|error| deep_learning_error(function, error.to_string()))
}

pub(in crate::builtins) fn validate_forward_layers(
    layers: &[Value],
    function: &'static str,
) -> BuiltinResult<()> {
    for layer in layers {
        if let Value::Object(object) = layer {
            if ForwardLayerKind::from_identity(object.class_name()).is_none() {
                return Err(deep_learning_error(
                    function,
                    format!(
                        "{function}: layer type '{}' is not supported for RunMat forward execution",
                        object.class_name()
                    ),
                ));
            }
        }
    }
    validate_sequential_topology(layers, function)
}

/// Check shared sequence ordering without selecting a consumer's supported
/// layer subset. Each consumer retains its own unsupported-layer diagnostic.
pub(in crate::builtins) fn validate_sequential_topology(
    layers: &[Value],
    function: &'static str,
) -> BuiltinResult<()> {
    // `dlnetwork` with no layers is the empty, uninitialized network that
    // addLayers builds on; every other consumer needs a layer.
    if layers.is_empty() && function != "dlnetwork" {
        return Err(deep_learning_error(
            function,
            format!("{function}: network must contain at least one layer"),
        ));
    }
    for (index, layer) in layers.iter().enumerate() {
        let Value::Object(object) = layer else {
            return Err(deep_learning_error(
                function,
                format!("{function}: network layers must be layer objects"),
            ));
        };
        let Some(kind) = ForwardLayerKind::from_identity(object.class_name()) else {
            continue;
        };
        if index != 0 && kind.is_input() {
            return Err(deep_learning_error(
                function,
                format!("{function}: an input layer must be the first and only input layer"),
            ));
        }
        // Several output layers trail the layer list of a multi-output
        // graph; the connections decide that each one ends a branch.
        if kind.is_output()
            && !layers[index + 1..].iter().all(|layer| {
                matches!(layer, Value::Object(layer) if ForwardLayerKind::from_identity(layer.class_name()).is_some_and(ForwardLayerKind::is_output))
            })
        {
            return Err(deep_learning_error(
                function,
                format!("{function}: output layers must be terminal layers"),
            ));
        }
        if kind == ForwardLayerKind::Elu {
            elu_alpha(object, function)?;
        }
    }
    Ok(())
}

/// R2026a `replaceLayer` connections: edges into `old` go to the same port
/// of `first`, edges out of `old` start from `last` (keeping their output
/// port), and the replacement layers `chain` are connected in order.
/// The Source and Destination columns of a graph's connections; a graph
/// without an explicit table connects its layers in order.
pub(in crate::builtins::deep_learning) fn connection_endpoints(
    graph: &runmat_value::ObjectInstance,
    layers: &[Value],
    function: &'static str,
) -> BuiltinResult<(Vec<String>, Vec<String>)> {
    let explicit;
    let table = match graph.property("Connections") {
        Some(Value::Object(table)) if !implicit_connections(graph.property("Connections")) => table,
        _ => {
            explicit = sequential_connections(layers, function)?;
            let Value::Object(table) = &explicit else {
                return Err(connection_error(
                    function,
                    "expected a Source/Destination table",
                ));
            };
            table
        }
    };
    Ok((
        table_rows::text(table, "Connections", "Source", function)?,
        table_rows::text(table, "Connections", "Destination", function)?,
    ))
}

pub(in crate::builtins::deep_learning) fn replace_layer_connections(
    graph: &runmat_value::ObjectInstance,
    old: &str,
    chain: &[String],
    function: &'static str,
) -> BuiltinResult<Value> {
    let Some(Value::Object(table)) = graph.property("Connections") else {
        return Err(connection_error(
            function,
            "expected a Source/Destination table",
        ));
    };
    let source = table_rows::text(table, "Connections", "Source", function)?;
    let destination = table_rows::text(table, "Connections", "Destination", function)?;
    let (first, last) = (
        chain.first().expect("nonempty replacement"),
        chain.last().expect("nonempty replacement"),
    );
    let rename = |endpoint: &str, to: &str| -> Option<String> {
        if endpoint == old {
            Some(to.to_owned())
        } else {
            endpoint
                .strip_prefix(old)
                .and_then(|rest| rest.strip_prefix('/'))
                .map(|port| format!("{to}/{port}"))
        }
    };
    let mut sources = Vec::with_capacity(source.len() + chain.len());
    let mut destinations = Vec::with_capacity(source.len() + chain.len());
    let mut spliced = false;
    for (from, to) in source.iter().zip(&destination) {
        let into_old = rename(to, first);
        let from_old = rename(from, last);
        if from_old.is_some() && !spliced {
            // Internal edges sit where the replaced layer's outputs began.
            for pair in chain.windows(2) {
                sources.push(pair[0].clone());
                destinations.push(pair[1].clone());
            }
            spliced = true;
        }
        sources.push(from_old.unwrap_or_else(|| from.clone()));
        destinations.push(into_old.unwrap_or_else(|| to.clone()));
    }
    if !spliced {
        for pair in chain.windows(2) {
            sources.push(pair[0].clone());
            destinations.push(pair[1].clone());
        }
    }
    connection_rows(sources, destinations, function)
}

/// Layer-level edges `(source, destination)` of a LayerGraph or network for
/// plotting: named ports are dropped, and a graph without a connection
/// table connects its layers in order.
#[cfg(feature = "plot-core")]
pub(in crate::builtins::deep_learning) fn layer_edges(
    source: &Value,
    names: &[String],
    function: &'static str,
) -> BuiltinResult<Vec<(usize, usize)>> {
    let index = |endpoint: &str| {
        let layer = endpoint
            .split_once('/')
            .map_or(endpoint, |(layer, _)| layer);
        names.iter().position(|name| name == layer)
    };
    match connections_value(source) {
        Some(Value::Object(table)) if crate::builtins::table::is_tabular_object(table) => {
            let from = table_rows::text(table, "Connections", "Source", function)?;
            let to = table_rows::text(table, "Connections", "Destination", function)?;
            Ok(from
                .iter()
                .zip(&to)
                .filter_map(|(from, to)| Some((index(from)?, index(to)?)))
                .collect())
        }
        _ => Ok((1..names.len()).map(|to| (to - 1, to)).collect()),
    }
}

//! Canonical producer-port bindings. Inference still admits a consecutive
//! data path until its geometry and executor can consume a general DAG.
use super::ports::DataInputs;
use super::*;
use std::collections::{HashMap, VecDeque};

#[cfg(test)]
mod tests;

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

impl Topology {
    pub(super) fn source_for_hidden(&self, target: usize) -> Option<usize> {
        self.hidden_edges.get(&target).copied()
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

    pub(in crate::builtins::deep_learning) fn inspect(
        layers: &[Value],
        value: Option<&Value>,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        if implicit_connections(value) {
            return Ok(Self::default());
        }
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
        if layers.iter().any(|layer| {
            matches!(layer, Value::Object(layer)
            if ForwardLayerKind::from_identity(layer.class_name())
                .is_some_and(ForwardLayerKind::has_numbered_data_inputs))
        }) {
            return Err(connection_error(
                function,
                "multi-input data layers require the DAG execution planner",
            ));
        }
        let Some(data_sources) = &self.data_sources else {
            return Ok(());
        };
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

fn implicit_connections(value: Option<&Value>) -> bool {
    matches!(value, None)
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

/// Publish canonical connection metadata for a sequential source importer.
pub(in crate::builtins::deep_learning) fn sequential_connections(
    layers: &[Value],
    function: &'static str,
) -> BuiltinResult<Value> {
    let names = layer_names(layers, function)?;
    let edges = names.len().saturating_sub(1);
    let sources = string_array(
        names.iter().take(edges).cloned().collect(),
        vec![edges, 1],
        function,
    )?;
    let destinations = string_array(
        names.into_iter().skip(1).collect(),
        vec![edges, 1],
        function,
    )?;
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
    if layers.is_empty() {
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
        if kind.is_output() && index + 1 != layers.len() {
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

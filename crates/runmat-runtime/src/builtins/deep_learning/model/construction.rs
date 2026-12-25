//! Layer collection and network metadata.
use super::*;
use crate::builtins::deep_learning::arguments::DeepLearningObjectEdit as _;
use runmat_builtins::DeepLearningNetworkOption;

pub(crate) fn is_deep_learning_network_object(object: &ObjectInstance) -> bool {
    super::is_deep_learning_network_class(object.class_name())
}

pub(in crate::builtins) fn layers_from_network_value(
    value: Value,
    function: &'static str,
) -> BuiltinResult<(CellArray, RootedValueLease)> {
    let layers = layers_from_network_ref(&value, function)?;
    copy_layers_for_network(layers)
}

pub(in crate::builtins::deep_learning) fn copy_layers_for_network(
    layers: &[Value],
) -> BuiltinResult<(CellArray, RootedValueLease)> {
    let context = crate::context::legacy::active();
    let result = crate::execution::structure::cell::from_values(
        context.as_ref(),
        &[layers.len(), 1],
        layers,
    )?;
    let result = result.into_value_and_lease();
    let roots = result.1;
    let Value::Cell(layers) = result.0 else {
        unreachable!("Cell constructor")
    };
    Ok((layers, roots))
}

/// Borrow only the consumed layer list. In particular, a network's other
/// properties and its resident learnables are not cloned merely to inspect
/// layer metadata before placement is selected.
pub(in crate::builtins) fn layers_from_network_ref<'a>(
    value: &'a Value,
    function: &'static str,
) -> BuiltinResult<&'a [Value]> {
    match value {
        Value::Object(object)
            if object.class_name().is(super::LAYER_GRAPH_CLASS)
                || is_deep_learning_network_object(object) =>
        {
            validate_sequential_connections(object, function)?;
            match object.property("Layers") {
                Some(_) => super::layer_collection::stored_layers(object, function),
                None => Ok(&[]),
            }
        }
        other => layer_slice(other, function),
    }
}

/// Borrow the layers a training call consumes, with their data routes.
/// Training runs a branched graph along the host DAG route, so a layer graph
/// or network is admitted with `Topology::for_inference` (a dlnetwork with
/// `Topology::for_dlnetwork`) instead of the chain-only check of
/// [`layers_from_network_ref`]. A chain has no routes.
pub(in crate::builtins::deep_learning) fn training_layers_from_network_ref<'a>(
    value: &'a Value,
    function: &'static str,
) -> BuiltinResult<(&'a [Value], Option<super::topology::HostDag>)> {
    use super::topology::Topology;
    match value {
        Value::Object(object)
            if object.class_name().is(super::LAYER_GRAPH_CLASS)
                || is_deep_learning_network_object(object) =>
        {
            if object.property("Layers").is_none() {
                validate_sequential_connections(object, function)?;
                return Ok((&[], None));
            }
            let layers = super::layer_collection::stored_layers(object, function)?;
            let connections = object.property("Connections");
            let (_, dag) = if object.class_name().is(DLNETWORK_CLASS) {
                Topology::for_dlnetwork(layers, connections, function)?
            } else {
                Topology::for_inference(layers, connections, function)?
            };
            Ok((layers, dag))
        }
        other => layer_slice(other, function).map(|layers| (layers, None)),
    }
}

pub(super) fn layer_slice<'a>(
    value: &'a Value,
    function: &'static str,
) -> BuiltinResult<&'a [Value]> {
    match value {
        Value::Object(_) => Ok(std::slice::from_ref(value)),
        Value::ObjectArray(array)
            if matches!(array.shape(), [1, _] | [_, 1])
                && runmat_types::standard::is_layer_array_class(array.class_name())
                && runmat_value::ObjectArray::common_builtin_layer_class(array.data().iter().map(Some)).is_some() =>
        {
            Ok(array.data())
        }
        Value::Cell(cell) => Ok(cell.data()),
        Value::OutputList(values) => Ok(values.as_slice()),
        other => Err(deep_learning_error(
            function,
            format!("{function}: layers must be a layer object, Layer vector, or cell collection, got {__vt_other}", __vt_other = crate::value_text!(other)),
        )),
    }
}

#[cfg(test)]
pub(in crate::builtins) fn network_object(
    class_name: runmat_types::StaticClassIdentity,
    layers: Vec<Value>,
    options: std::collections::BTreeMap<String, Value>,
    function: &'static str,
) -> BuiltinResult<Value> {
    let context = crate::context::legacy::active();
    let layers = crate::execution::structure::cell::from_values(
        context.as_ref(),
        &[layers.len(), 1],
        &layers,
    )?;
    layers.with_owned(|layers| {
        let Value::Cell(layers) = layers else {
            unreachable!("Cell constructor")
        };
        network_object_from_layer_cell(class_name, layers, options, function)
    })
}

pub(in crate::builtins) fn network_object_from_layer_cell(
    class_name: runmat_types::StaticClassIdentity,
    layers: CellArray,
    options: std::collections::BTreeMap<String, Value>,
    function: &'static str,
) -> BuiltinResult<Value> {
    network_object_from_layer_graph(class_name, layers, None, options, function)
}

pub(in crate::builtins::deep_learning) fn network_object_from_layer_graph(
    class_name: runmat_types::StaticClassIdentity,
    layers: CellArray,
    connections: Option<Value>,
    mut options: std::collections::BTreeMap<String, Value>,
    function: &'static str,
) -> BuiltinResult<Value> {
    use super::topology::{
        Topology, HOST_DAG_FEEDFORWARD, NAMED_PREDICTOR_METADATA, SEQUENTIAL_FEEDFORWARD,
        UNINITIALIZED_GRAPH_METADATA,
    };

    // Custom layers: admit the network with their stand-ins, then publish
    // the caller's layers.
    if let Some(stand_ins) = super::custom_layers::stand_ins(&layers, function)? {
        let network =
            network_object_from_layer_graph(class_name, stand_ins, connections, options, function)?;
        return super::custom_layers::publish(network, layers.data(), function);
    }

    let context = crate::context::legacy::active();
    // This is an internal producer property, not a public constructor option.
    let declared_inputs = options.remove("InputNames");
    let named_topology = if let Some(value) = declared_inputs.as_ref() {
        let Value::StringArray(declaration) = value else {
            return Err(deep_learning_error(
                function,
                "named InputNames must be a string row",
            ));
        };
        if !matches!(declaration.shape(), [1, _]) {
            return Err(deep_learning_error(
                function,
                "named InputNames must be a string row",
            ));
        }
        if class_name != DLNETWORK_CLASS || take_initialize(&mut options, function)? != Some(false)
        {
            return Err(deep_learning_error(
                function,
                "named predictor construction requires an explicitly uninitialized dlnetwork",
            ));
        }
        if options.len() > 1
            || options.keys().any(|name| {
                DeepLearningNetworkOption::from_name(name)
                    != Some(DeepLearningNetworkOption::OutputNames)
            })
        {
            return Err(deep_learning_error(
                function,
                "named predictor construction accepts only an optional output selection",
            ));
        }
        Some(Topology::for_named_predictors(
            layers.data(),
            connections.as_ref(),
            declaration,
            context.as_ref(),
            function,
        )?)
    } else {
        None
    };
    let named = named_topology.is_some();
    let _layer_roots = crate::execution::structure::replacement::lease(
        &Value::Cell(layers.clone()),
        context.as_ref(),
    )?;
    let layers_data = layers.data();
    let names = layer_names(layers_data, function)?;
    let requested_initialize = if named {
        Some(false)
    } else {
        take_initialize(&mut options, function)?
    };
    let mut graph_metadata = false;
    let (topology, dag) = if let Some(topology) = named_topology {
        (topology, None)
    } else if class_name == super::DAG_NETWORK_CLASS {
        Topology::for_inference(layers_data, connections.as_ref(), function)?
    } else if class_name == super::DLNETWORK_CLASS && requested_initialize == Some(false) {
        let (topology, dag, metadata) =
            Topology::for_uninitialized_dlnetwork(layers_data, connections.as_ref(), function)?;
        graph_metadata = metadata;
        (topology, dag)
    } else if class_name == super::DLNETWORK_CLASS {
        Topology::for_dlnetwork(layers_data, connections.as_ref(), function)?
    } else {
        (
            Topology::admit(layers_data, connections.as_ref(), function)?,
            None,
        )
    };
    if dag.is_some() && class_name == super::DLNETWORK_CLASS {
        super::parameters::view_layers_with_dag(layers_data, dag.as_ref(), function)?;
    }
    let ports = super::ports::from_layers(layers_data, function)?.with_topology(&topology);
    let mut unnamed_typed_layers = Vec::new();
    for (index, value) in layers_data.iter().enumerate() {
        let Value::Object(layer) = value else {
            unreachable!("layer_names admitted layer objects");
        };
        if (layer.class_name().is(runmat_builtins::INPUT_LAYER_CLASS)
            || layer
                .class_name()
                .is(runmat_builtins::IMAGE_INPUT_LAYER_CLASS)
            || layer.class_name().is(runmat_builtins::DROPOUT_LAYER_CLASS))
            && layer
                .property("Name")
                .map(|value| super::super::layer_helpers::layer_name(value, function))
                .transpose()?
                .is_none_or(|name| name.is_empty())
        {
            unnamed_typed_layers.push(index);
        }
    }
    let mut layers = layers;
    let written_layer_roots = if unnamed_typed_layers.is_empty() {
        None
    } else {
        let prepared = crate::execution::structure::replacement::cell(&layers, context.as_ref())?;
        layers = prepared.0;
        Some(prepared.1)
    };
    if written_layer_roots.is_some() {
        let values = layers
            .try_data_mut_unique()
            .expect("private Layers destination");
        for index in unnamed_typed_layers {
            let Value::Object(layer) = &mut values[index] else {
                unreachable!("layer_names admitted layer objects");
            };
            layer.replace_dl_property(
                "Name",
                super::super::layer_helpers::character_row(&names[index]),
            )?;
        }
    }
    let layers_data = layers.data();
    let output_names = if let Some(requested) =
        remove_case_insensitive_option(&mut options, DeepLearningNetworkOption::OutputNames)
    {
        ports
            .select(&requested, function)?
            .into_iter()
            .map(|(_, name)| name)
            .collect()
    } else {
        ports.output_names()
    };
    let layer_count = layers_data.len();
    let input_names = if let Some(value) = declared_inputs {
        port_names_value(class_name, declared_names(&value), function)?
    } else {
        port_names_value(class_name, ports.input_names(), function)?
    };
    let initial_state = super::state::initial_with_defaults(
        layers_data,
        requested_initialize.unwrap_or(true),
        function,
    )?;
    let (layers_value, published_roots) =
        super::layer_collection::layer_vector(context.as_ref(), layers_data, function)?
            .into_value_and_lease();
    let mut properties = vec![
        ("Layers".to_string(), layers_value),
        (
            "LayerNames".to_string(),
            string_array(names.clone(), vec![layer_count, 1], function)?,
        ),
        ("InputNames".to_string(), input_names),
        (
            "OutputNames".to_string(),
            port_names_value(class_name, output_names, function)?,
        ),
        (
            "Connections".to_string(),
            connections.unwrap_or_else(|| Value::Struct(StructValue::new())),
        ),
        (super::state::STORAGE_PROPERTY.to_string(), initial_state),
        ("Initialized".to_string(), Value::Bool(true)),
        (
            "SupportedExecution".to_string(),
            Value::string(if named {
                NAMED_PREDICTOR_METADATA
            } else if graph_metadata {
                UNINITIALIZED_GRAPH_METADATA
            } else if dag.is_some() {
                HOST_DAG_FEEDFORWARD
            } else {
                SEQUENTIAL_FEEDFORWARD
            }),
        ),
    ];
    if let Some(initialize) = requested_initialize {
        properties.push(("Initialized".to_string(), Value::Bool(initialize)));
        properties.push(("Initialize".to_string(), Value::Bool(initialize)));
    }
    for (name, value) in options {
        properties.push((name, value));
    }
    super::super::class_registration::ensure_network_class_registered(class_name);
    let mut network = super::object_with_identity(class_name, properties)?;
    drop(published_roots);
    let Value::Object(object) = &mut network else {
        unreachable!("network constructor creates an object")
    };
    let requested_initialize = matches!(
        object.properties().get("Initialized"),
        Some(Value::Bool(true))
    );
    let initialized = requested_initialize
        && super::parameters::all_filled(object, function)?
        && super::state::all_filled(object, function)?;
    object.replace_dl_property("Initialized", Value::Bool(initialized))?;
    Ok(network)
}

/// The public `InputNames`/`OutputNames` value of a network: a 1-by-N cell
/// array of character vectors, as in the R2026a SeriesNetwork, DAGNetwork
/// and dlnetwork references.
pub(in crate::builtins::deep_learning) fn port_names_value(
    _class_name: runmat_types::StaticClassIdentity,
    names: Vec<String>,
    function: &'static str,
) -> BuiltinResult<Value> {
    let count = names.len();
    let cells = names
        .iter()
        .map(|name| super::super::layer_helpers::character_row(name))
        .collect::<Vec<_>>();
    runmat_value::CellArray::new(cells, 1, count)
        .map(Value::Cell)
        .map_err(|error| deep_learning_error(function, error))
}

/// The names of an admitted string row of declared predictor names.
fn declared_names(value: &Value) -> Vec<String> {
    let Value::StringArray(names) = value else {
        unreachable!("declared InputNames admitted as a string row")
    };
    names
        .data()
        .iter()
        .map(|name| name.as_str().unwrap_or_default().to_owned())
        .collect()
}

fn take_initialize(
    options: &mut std::collections::BTreeMap<String, Value>,
    function: &'static str,
) -> BuiltinResult<Option<bool>> {
    remove_case_insensitive_option(options, DeepLearningNetworkOption::Initialize)
        .map(|value| logical_scalar(&value, function, "Initialize"))
        .transpose()
}

pub(super) struct NetworkOptions {
    pub(super) initialize: bool,
    explicit_initialize: bool,
    output_names: Option<Value>,
}

impl NetworkOptions {
    pub(super) fn preflight_layers(
        &self,
        layers: &[Value],
        function: &'static str,
    ) -> BuiltinResult<()> {
        if let Some(requested) = &self.output_names {
            super::ports::from_layers(layers, function)?.select(requested, function)?;
        }
        Ok(())
    }

    pub(super) fn into_properties(self) -> std::collections::BTreeMap<String, Value> {
        let mut properties = std::collections::BTreeMap::new();
        if self.explicit_initialize {
            properties.insert(
                DeepLearningNetworkOption::Initialize.name().into(),
                Value::Bool(self.initialize),
            );
        }
        if let Some(output_names) = self.output_names {
            properties.insert(
                DeepLearningNetworkOption::OutputNames.name().into(),
                output_names,
            );
        }
        properties
    }
}

pub(super) fn parse_network_options(
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<NetworkOptions> {
    if !DeepLearningNetworkOption::valid_tail(rest.len()) {
        return Err(deep_learning_error(
            "dlnetwork",
            "dlnetwork: name-value options must be paired",
        ));
    }
    let mut options = std::collections::BTreeMap::new();
    let mut unknown_options = std::collections::BTreeSet::new();
    for pair in rest.chunks_exact(2) {
        let name = scalar_text(&pair[0], "dlnetwork")?;
        if let Some(option) = DeepLearningNetworkOption::from_name(&name) {
            // Repeated name-value keys retain the existing last-value-wins policy.
            options.insert(option, pair[1].clone());
        } else {
            unknown_options.insert(name.to_ascii_lowercase());
        }
    }
    if let Some(name) = unknown_options.into_iter().next() {
        return Err(deep_learning_error(
            "dlnetwork",
            format!("dlnetwork: unsupported option '{name}'"),
        ));
    }
    let explicit_initialize = options.contains_key(&DeepLearningNetworkOption::Initialize);
    let initialize = options
        .remove(&DeepLearningNetworkOption::Initialize)
        .map(|value| {
            logical_scalar(
                &value,
                "dlnetwork",
                DeepLearningNetworkOption::Initialize.name(),
            )
        })
        .transpose()?
        .unwrap_or(true);
    let output_names = options.remove(&DeepLearningNetworkOption::OutputNames);
    Ok(NetworkOptions {
        initialize,
        explicit_initialize,
        output_names,
    })
}

fn remove_case_insensitive_option(
    options: &mut std::collections::BTreeMap<String, Value>,
    option: DeepLearningNetworkOption,
) -> Option<Value> {
    let key = options
        .keys()
        .find(|key| DeepLearningNetworkOption::from_name(key) == Some(option))
        .cloned()?;
    options.remove(&key)
}

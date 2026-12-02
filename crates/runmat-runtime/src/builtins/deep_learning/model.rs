//! Sequential network construction and forward execution.

use super::layer_identity::ForwardLayerKind;
use super::{
    deep_learning_error, layer_names, logical_scalar, numeric_vector, object, object_with_identity,
    positive_usize, scalar_text, string_array, tensor_value, unsupported_error, DLARRAY_CLASS,
    ELU_LAYER_CLASS, FULLY_CONNECTED_LAYER_CLASS, LAYER_GRAPH_CLASS, RELU_LAYER_CLASS,
    SOFTMAX_LAYER_CLASS,
};
use crate::execution::{RootedValue, RootedValueLease};
use crate::{builtins::common::tensor, BuiltinResult};
use runmat_accelerate_api::{
    GpuTensorHandle, GpuTensorStorage, ProviderExecutionError, ProviderPrecision,
};
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, NumericDType, ObjectInstance, StructValue, Tensor, Value};

pub(in crate::builtins::deep_learning) mod admission;
pub(in crate::builtins) mod bert;
mod caffe;
mod classification;
mod construction;
pub(in crate::builtins::deep_learning) mod custom_layers;
pub(in crate::builtins::deep_learning) mod execution;
pub(in crate::builtins) mod file_input;
pub(in crate::builtins::deep_learning) mod generated_layers;
pub(in crate::builtins::deep_learning) mod gpu;
mod host;
mod initialization;
mod keras;
pub(in crate::builtins::deep_learning) mod layer_collection;
pub(super) mod input_spec;
mod output;
mod persistence;
pub(in crate::builtins::deep_learning) mod parameters;
pub(in crate::builtins::deep_learning) mod plan;
pub(in crate::builtins::deep_learning) mod precision;
pub(in crate::builtins::deep_learning) mod ports;
mod predict;
pub(in crate::builtins::deep_learning) mod protobuf;
mod properties;
pub(in crate::builtins::deep_learning) mod state;
mod table_rows;
mod tensorflow;
pub(super) mod topology;

use admission::require_network_object;
pub(super) use classification::imported_classes;
pub(in crate::builtins) use classification::{
    classify_legacy_network, is_legacy_classification_network,
};
use construction::parse_network_options;
use host::{elu_alpha, transpose_2d};
use properties::normalize_numeric_tensor;

#[cfg(test)]
pub(crate) use predict::predict_deep_learning_object;
pub(in crate::builtins) use predict::predict_deep_learning_object_in_runtime;

#[cfg(test)]
pub(in crate::builtins) use construction::network_object;
pub(in crate::builtins::deep_learning) use construction::{
    copy_layers_for_network, network_object_from_layer_graph, training_layers_from_network_ref,
};
pub(in crate::builtins) use construction::{
    is_deep_learning_network_object, layers_from_network_ref, layers_from_network_value,
    network_object_from_layer_cell,
};
pub(in crate::builtins::deep_learning) use initialization::{
    initialise_layers_in_runtime, initialise_routed_layers_in_runtime,
};
pub(in crate::builtins) use parameters::{
    apply as apply_learnables, project as project_learnables, validate_matching_networks,
};
pub(crate) use persistence::{
    mat_layer_collection_properties, reconcile_serialized_layer_collection,
};
pub(in crate::builtins) use state::{apply as apply_state, project as project_state};

pub(crate) const fn state_storage_property() -> &'static str {
    state::STORAGE_PROPERTY
}

#[runtime_builtin(
    name = "importCaffeLayers",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::deep_learning::model"
)]
pub(super) async fn import_caffe_layers_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    caffe::from_file(runtime.as_ref(), requested_outputs, args.view()).await
}

#[runtime_builtin(
    name = "importCaffeNetwork",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::deep_learning::model"
)]
pub(super) async fn import_caffe_network_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    caffe::from_files(runtime.as_ref(), requested_outputs, args.view()).await
}

#[runtime_builtin(
    name = "squeezenet",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::model"
)]
pub(super) async fn squeezenet_builtin(
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let args: Vec<Value> = args.iter().cloned().collect();
    caffe::squeezenet::pretrained(&args).await
}

#[runtime_builtin(
    name = "importKerasLayers",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::deep_learning::model"
)]
pub(super) async fn import_keras_layers_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    keras::from_file(runtime.as_ref(), requested_outputs, args.view()).await
}

#[runtime_builtin(
    name = "importKerasNetwork",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::deep_learning::model"
)]
pub(super) async fn import_keras_network_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    keras::network_from_file(runtime.as_ref(), requested_outputs, args.view()).await
}

#[runtime_builtin(
    name = "importTensorFlowNetwork",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::deep_learning::model"
)]
pub(super) async fn import_tensor_flow_network_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    tensorflow::from_folder(runtime.as_ref(), requested_outputs, args.view()).await
}

#[runtime_builtin(
    name = "get.Learnables",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::model"
)]
pub(super) async fn get_learnables_builtin(network: Value) -> BuiltinResult<Value> {
    if crate::output_count::current_output_count().is_some_and(|count| count > 1) {
        return Err(deep_learning_error(
            "get.Learnables",
            "get.Learnables: at most one output is supported",
        ));
    }
    let Value::Object(network) = network else {
        return Err(deep_learning_error(
            "get.Learnables",
            "get.Learnables: expected network object",
        ));
    };
    project_learnables(&network, "get.Learnables")
}

#[runtime_builtin(
    name = "set.Learnables",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::model"
)]
pub(super) async fn set_learnables_builtin(
    network: Value,
    learnables: Value,
) -> BuiltinResult<Value> {
    if crate::output_count::current_output_count().is_some_and(|count| count > 1) {
        return Err(deep_learning_error(
            "set.Learnables",
            "set.Learnables: at most one output is supported",
        ));
    }
    let Value::Object(network) = network else {
        return Err(deep_learning_error(
            "set.Learnables",
            "set.Learnables: expected network object",
        ));
    };
    apply_learnables(network, learnables, "set.Learnables")
}

#[runtime_builtin(
    name = "get.State",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::model"
)]
pub(super) async fn get_state_builtin(network: Value) -> BuiltinResult<Value> {
    if crate::output_count::current_output_count().is_some_and(|count| count > 1) {
        return Err(deep_learning_error(
            "get.State",
            "get.State: at most one output is supported",
        ));
    }
    let Value::Object(network) = network else {
        return Err(deep_learning_error(
            "get.State",
            "get.State: expected network object",
        ));
    };
    project_state(&network, "get.State")
}

#[runtime_builtin(
    name = "set.State",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::model"
)]
pub(super) async fn set_state_builtin(network: Value, state: Value) -> BuiltinResult<Value> {
    if crate::output_count::current_output_count().is_some_and(|count| count > 1) {
        return Err(deep_learning_error(
            "set.State",
            "set.State: at most one output is supported",
        ));
    }
    let Value::Object(network) = network else {
        return Err(deep_learning_error(
            "set.State",
            "set.State: expected network object",
        ));
    };
    apply_state(network, state, "set.State")
}
pub(in crate::builtins) use properties::{
    feature_input_width, fully_connected_output_width, positive_property_usize, tensor_property,
    tensor_property_value,
};
pub(in crate::builtins) use topology::{
    validate_forward_layers, validate_sequential_connections, validate_sequential_topology,
};

pub(crate) const DLNETWORK_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::standard::DL_NETWORK;
pub(crate) const SERIES_NETWORK_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::standard::SERIES_NETWORK;
pub(crate) const DAG_NETWORK_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::standard::DAG_NETWORK;

pub(crate) fn is_deep_learning_network_class(class: &runmat_types::ClassIdentity) -> bool {
    [DLNETWORK_CLASS, SERIES_NETWORK_CLASS, DAG_NETWORK_CLASS]
        .into_iter()
        .any(|known| class.is(known))
}

/// Install network property protocols in the active session, including when
/// a value was restored rather than constructed in this invocation.
pub(crate) fn ensure_network_classes_registered() {
    for identity in [DLNETWORK_CLASS, SERIES_NETWORK_CLASS, DAG_NETWORK_CLASS] {
        super::class_registration::ensure_network_class_registered(identity);
    }
}

#[runtime_builtin(
    name = "dlnetwork",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::deep_learning::model"
)]
async fn dlnetwork_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    dlnetwork_in_runtime(runtime.as_ref(), requested_outputs, args).await
}

#[cfg(test)]
pub(super) async fn dlnetwork_builtin(args: Vec<Value>) -> BuiltinResult<RootedValue> {
    dlnetwork_in_runtime(
        None,
        crate::output_count::current_output_count(),
        crate::builtins::common::test_support::builtin_arguments(args),
    )
    .await
}

async fn dlnetwork_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let work = dlnetwork_in_scope(runtime, requested_outputs, args);
    match runtime {
        Some(runtime) => runtime.scope(work).await,
        None => work.await,
    }
}

async fn dlnetwork_in_scope(
    runtime: Option<&crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    if requested_outputs.is_some_and(|count| count > 1) {
        return Err(deep_learning_error(
            "dlnetwork",
            "dlnetwork: at most one output is supported",
        ));
    }
    // `net = dlnetwork` is an empty, uninitialized network to build with
    // addLayers and connectLayers.
    let empty_args;
    let args = if args.is_empty() {
        let empty = [
            Value::Cell(
                runmat_value::CellArray::new(Vec::new(), 0, 1)
                    .map_err(|error| deep_learning_error("dlnetwork", error.to_string()))?,
            ),
            Value::String("Initialize".into()),
            Value::Bool(false),
        ];
        empty_args = crate::call::BuiltinArguments::from_borrowed(&empty, runtime)?;
        &empty_args
    } else {
        &args
    };
    let Some((layers_value, mut rest)) = args.view().split_first() else {
        return Err(deep_learning_error(
            "dlnetwork",
            "dlnetwork: expected a layer collection or layerGraph object",
        ));
    };
    let (raw_layers, graph_connections) = match layers_value {
        Value::Object(graph)
            if graph.class_name().is(LAYER_GRAPH_CLASS) && graph.property("Layers").is_some() =>
        {
            (
                layer_collection::stored_layers(graph, "dlnetwork")?,
                Some(graph.property("Connections")),
            )
        }
        other => (layers_from_network_ref(other, "dlnetwork")?, None),
    };
    // Custom layers: admit and initialize the network with their stand-ins,
    // then publish the caller's custom layers in their places.
    let stand_ins = custom_layers::stand_in_values(raw_layers, "dlnetwork")?;
    let layers: &[Value] = stand_ins.as_deref().unwrap_or(raw_layers);
    let dag = match graph_connections {
        // An uninitialized network may be disconnected: admission waits for
        // the Initialize option.
        Some(connections) => {
            topology::Topology::for_dlnetwork(layers, connections, "dlnetwork").map(|(_, dag)| dag)
        }
        None => Ok(None),
    };
    let mut examples = Vec::new();
    while let Some((Value::Object(object), tail)) = rest.split_first() {
        if !object.class_name().is(DLARRAY_CLASS) {
            break;
        }
        examples.push(rest.first().expect("nonempty example argument"));
        rest = tail;
    }
    let options = parse_network_options(rest)?;
    let dag = match dag {
        Ok(dag) => dag,
        Err(error) if options.initialize => return Err(error),
        Err(_) => {
            topology::Topology::for_uninitialized_dlnetwork(
                layers,
                topology::connections_value(layers_value),
                "dlnetwork",
            )?
            .1
        }
    };
    validate_forward_layers(layers, "dlnetwork")?;
    options.preflight_layers(layers, "dlnetwork")?;
    if !examples.is_empty() {
        if !options.initialize {
            return Err(deep_learning_error(
                "dlnetwork",
                "dlnetwork: initialization examples require Initialize=true",
            ));
        }
        if dag.is_some() {
            return Err(unsupported_error(
                "dlnetwork",
                "branched initialization with example inputs is not supported",
            ));
        }
        plan::host::admit_initialization_examples(layers_value, &examples, "dlnetwork")?;
    }
    let connections = topology::connections_value(layers_value).cloned();
    let prepared_layers = construction::copy_layers_for_network(layers)?;
    let _layer_roots = prepared_layers.1;
    let mut layers = prepared_layers.0;
    let _initialized_roots = if options.initialize {
        Some(
            initialization::initialise_routed_layers_in_runtime(
                runtime,
                layers
                    .try_data_mut_unique()
                    .expect("private Layers destination"),
                dag.as_ref(),
                "dlnetwork",
            )
            .await?,
        )
    } else {
        None
    };
    let public = stand_ins.as_ref().map(|_| {
        raw_layers
            .iter()
            .zip(layers.data())
            .map(|(raw, initialized)| {
                if custom_layers::is_custom_layer_value(raw) {
                    raw.clone()
                } else {
                    initialized.clone()
                }
            })
            .collect::<Vec<_>>()
    });
    let mut network = network_object_from_layer_graph(
        DLNETWORK_CLASS,
        layers,
        connections,
        options.into_properties(),
        "dlnetwork",
    )?;
    if let Some(public) = public {
        network = custom_layers::publish(network, &public, "dlnetwork")?;
    }
    RootedValue::new(network).map_err(|error| error.into_runtime_error())
}

#[runtime_builtin(
    name = "forward",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::deep_learning::model"
)]
async fn forward_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    network: Value,
    input: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    forward_in_runtime(runtime.as_ref(), requested_outputs, network, input, rest).await
}

#[cfg(test)]
pub(super) async fn forward_builtin(
    network: Value,
    input: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    forward_in_runtime(
        None,
        crate::output_count::current_output_count(),
        network,
        input,
        rest,
    )
    .await
}

async fn forward_in_runtime(
    runtime: Option<&crate::context::RuntimeContext>,
    requested_outputs: Option<usize>,
    network: Value,
    input: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let network_object = require_network_object(&network, "forward")?;
    if custom_layers::has_custom_layers(network_object) {
        let mut outputs = custom_layers::predict(
            runtime,
            requested_outputs,
            network_object,
            input,
            rest.len(),
            custom_layers::Pass::Forward,
            "forward",
        )
        .await?;
        return Ok(outputs.remove(0));
    }
    let (ports, hidden_inputs, options) = ports::for_call(network_object, rest.view(), "forward")?;
    let selector = if options.is_empty() {
        None
    } else if options.len() == 2
        && scalar_text(options.get(0).expect("paired options"), "forward")?
            .eq_ignore_ascii_case("Outputs")
    {
        options.get(1)
    } else {
        return Err(deep_learning_error(
            "forward",
            "forward: only the Outputs name-value option is supported",
        ));
    };
    let call = ports::bind(
        network_object,
        ports,
        hidden_inputs,
        selector,
        requested_outputs,
        "forward",
    )?;
    let outcome = execution::execute_network_with_ports(
        execution::NetworkExecutionRequest {
            runtime,
            network: network_object,
            input: &input,
            caller: execution::NetworkCaller::Forward,
            output_layout: execution::NetworkOutputLayout::Preserve,
            requested_outputs,
        },
        &call.hidden_inputs,
    )
    .await?;
    let mut outputs = output::present_ports(
        network_object,
        &input,
        outcome,
        output::OutputPresentation::Forward,
        &call,
    )?;
    if outputs.len() > 1 {
        Ok(Value::output_list(outputs))
    } else {
        Ok(outputs.remove(0))
    }
}

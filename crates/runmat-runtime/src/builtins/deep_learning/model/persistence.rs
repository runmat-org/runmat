//! Project runtime Layer arrays through the existing MAT property envelope.

use super::*;
use crate::builtins::deep_learning::{
    arguments::DeepLearningObjectEdit as _, layer_helpers::layer_name,
};

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(super) fn fresh_mat_roundtrip(
    network: &Value,
    path: &std::path::Path,
) -> (
    crate::context::RuntimeContext,
    crate::BuiltinResult<RootedValue>,
) {
    use crate::{
        builtins::{
            common::test_support::builtin_arguments,
            io::mat::matfile::{matfile_builtin, matfile_subsasgn},
        },
        context::RuntimeContext,
        dispatcher::call_builtin_async_with_outputs_in_context,
        execution::RuntimeExecutionService,
        object::indexing::standard_substruct_fixture_from_parts,
    };
    use futures::executor::block_on;

    let runtime = || RuntimeContext::new(std::rc::Rc::new(RuntimeExecutionService::new()));
    let saved = Value::string(path.to_string_lossy().into_owned());
    {
        let writer = runtime();
        block_on(writer.scope(async {
            let handle = matfile_builtin(
                Some(writer.clone()),
                saved.clone(),
                builtin_arguments(vec![Value::string("Writable"), Value::Bool(true)]),
            )
            .await
            .unwrap();
            let member =
                standard_substruct_fixture_from_parts(".", Value::string("network")).unwrap();
            matfile_subsasgn(
                Some(writer.clone()),
                handle.value().clone(),
                member,
                network.clone(),
            )
            .await
            .unwrap();
        }));
    }
    let reader = runtime();
    let loaded = block_on(call_builtin_async_with_outputs_in_context(
        &reader,
        "load",
        &[saved],
        1,
    ));
    (reader, loaded)
}

pub(crate) fn mat_layer_collection_properties(
    object: &ObjectInstance,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<Option<RootedValue>> {
    if !(is_deep_learning_network_object(object) || object.class_name().is(LAYER_GRAPH_CLASS))
        || !matches!(object.property("Layers"), Some(Value::ObjectArray(_)))
    {
        return Ok(None);
    }
    let active = crate::context::legacy::active();
    let runtime = runtime.or(active.as_ref());
    let layers = super::layer_collection::stored_layers(object, "save")?;
    // Persist exactly the existing property envelope. A cell retains the
    // individual scalar object tags that a MAT object-array node cannot.
    // This cell exists only in the saved property envelope.
    let cells =
        crate::execution::structure::cell::from_values(runtime, &[layers.len(), 1], layers)?;
    let fields = object.properties().iter().map(|(name, value)| {
        (
            name,
            if name == "Layers" {
                cells.value()
            } else {
                value
            },
        )
    });
    crate::execution::structure::construct_struct_from_fields_in_optional_context(runtime, fields)
        .map(Some)
}

pub(crate) fn reconcile_serialized_layer_collection(
    object: &mut ObjectInstance,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<()> {
    if object.class_name().is(LAYER_GRAPH_CLASS) {
        reconcile_serialized_graph(object, runtime)
    } else {
        reconcile_serialized_network(object, runtime)
    }
}

fn reconcile_serialized_graph(
    object: &mut ObjectInstance,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<()> {
    const FUNCTION: &str = "load";
    let _entry = runtime.map(crate::context::RuntimeContext::enter);
    let active = crate::context::legacy::active();
    let runtime = runtime.or(active.as_ref());
    let layers = match object.property("Layers") {
        // The MAT decoder represents any all-text cell as strings, including
        // the empty [0,1] layer-cell envelope. This is only a load carrier.
        Some(Value::StringArray(value)) if value.shape == [0, 1] => &[][..],
        _ => super::layer_collection::stored_layers(object, FUNCTION)?,
    };
    super::topology::admit_numbered_graph_scratch_in(layers, runtime, FUNCTION)?;
    let names = layer_names(layers, FUNCTION)?;
    let shape = [names.len(), 1];
    if let Some(saved) = object.property("LayerNames") {
        if decode_text(saved, shape, FUNCTION)? != names {
            return Err(deep_learning_error(
                FUNCTION,
                "load: LayerGraph names differ from its Layers",
            ));
        }
    }
    let stored = object.property("Connections");
    let restored = restore_connections(stored, FUNCTION)?;
    let connections =
        super::super::graph::graph_connections(layers, restored.as_ref().or(stored), FUNCTION)?;
    let names = string_array(names, shape.to_vec(), FUNCTION)?;
    let layers = super::layer_collection::layer_vector(runtime, layers, FUNCTION)?;
    layers.with_owned(|layers| object.replace_dl_property("Layers", layers))?;
    object.replace_dl_property("LayerNames", names)?;
    object.replace_dl_property("Connections", connections)?;
    Ok(())
}

fn reconcile_serialized_network(
    object: &mut ObjectInstance,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<()> {
    use super::{
        ports::named_predictors::NamedPredictors,
        topology::{
            Topology, HOST_DAG_FEEDFORWARD, NAMED_PREDICTOR_METADATA, SEQUENTIAL_FEEDFORWARD,
        },
    };
    const FUNCTION: &str = "load";
    if !is_deep_learning_network_object(object) {
        return Ok(());
    }
    let legacy = !object.class_name().is(DLNETWORK_CLASS);
    let network_class = [super::SERIES_NETWORK_CLASS, super::DAG_NETWORK_CLASS]
        .into_iter()
        .find(|class| object.class_name().is(*class))
        .unwrap_or(DLNETWORK_CLASS);
    let cell = matches!(object.property("Layers"), Some(Value::Cell(_)));
    let profile = object
        .property("SupportedExecution")
        .and_then(|value| scalar_text(value, FUNCTION).ok());
    let is_host_dag = profile.as_deref() == Some(HOST_DAG_FEEDFORWARD);
    let is_named = profile.as_deref() == Some(NAMED_PREDICTOR_METADATA);
    if is_named && legacy {
        return Err(deep_learning_error(
            FUNCTION,
            "load: named predictor metadata requires a dlnetwork",
        ));
    }
    if is_host_dag && (!cell || (legacy && !object.class_name().is(DAG_NETWORK_CLASS))) {
        return Err(deep_learning_error(
            FUNCTION,
            "load: host DAG inference requires a DAGNetwork or dlnetwork layer envelope",
        ));
    }
    if legacy && !cell {
        // The legacy RunMat MAT envelope always carries a cell. Preserve
        // unrelated pre-existing payloads instead of inferring a new schema.
        return Ok(());
    }
    let layers = super::layer_collection::stored_layers(object, FUNCTION)?;
    let _entry = runtime.map(crate::context::RuntimeContext::enter);
    let active = crate::context::legacy::active();
    let runtime = runtime.or(active.as_ref());
    if is_named && !super::topology::has_numbered_data_inputs(layers) {
        return Err(deep_learning_error(
            FUNCTION,
            "load: named predictor metadata requires a numbered join",
        ));
    }
    super::topology::admit_numbered_graph_scratch_in(layers, runtime, FUNCTION)?;
    if legacy && !is_host_dag {
        let configured = layers.iter().any(|layer| {
            matches!(layer, Value::Object(layer) if
            layer.class_name().is(runmat_builtins::INPUT_LAYER_CLASS)
            || layer.class_name().is(runmat_builtins::DROPOUT_LAYER_CLASS))
        });
        let canonical_metadata = profile.as_deref() == Some(SEQUENTIAL_FEEDFORWARD)
            && [
                "LayerNames",
                "InputNames",
                "OutputNames",
                super::state::STORAGE_PROPERTY,
            ]
            .into_iter()
            .all(|name| object.property(name).is_some());
        if !configured {
            // Older legacy values may have only the layer cell, or leaves
            // outside the builtin layer family. Upgrade recognizable cells
            // without manufacturing any missing metadata.
            if runmat_value::ObjectArray::common_builtin_layer_class(layers.iter().map(Some))
                .is_none()
            {
                return Ok(());
            }
            if !canonical_metadata {
                let published = super::layer_collection::layer_vector(runtime, layers, FUNCTION)?;
                return published
                    .with_owned(|value| object.replace_dl_property("Layers", value).map(drop));
            }
        }
    }
    let field = |name| {
        object.property(name).ok_or_else(|| {
            deep_learning_error(
                FUNCTION,
                format!("load: configured model is missing {name}"),
            )
        })
    };
    let declared_inputs = if is_named {
        if logical_scalar(field("Initialized")?, FUNCTION, "Initialized")?
            || object
                .property("Initialize")
                .map(|value| logical_scalar(value, FUNCTION, "Initialize"))
                .transpose()?
                == Some(true)
        {
            return Err(deep_learning_error(
                FUNCTION,
                "load: named predictor metadata cannot claim initialized execution",
            ));
        }
        let saved = field("InputNames")?;
        let shape = NamedPredictors::persisted_row(saved, FUNCTION)?;
        let restored = string_array(
            decode_text(saved, shape, FUNCTION)?,
            shape.to_vec(),
            FUNCTION,
        )?;
        let Value::StringArray(restored) = restored else {
            unreachable!("canonical InputNames")
        };
        Some(restored)
    } else {
        None
    };
    let connections = restore_connections(object.property("Connections"), FUNCTION)?;
    let stored_connections = connections
        .as_ref()
        .or_else(|| object.property("Connections"));
    let topology = if let Some(inputs) = declared_inputs.as_ref() {
        Topology::for_named_predictors(layers, stored_connections, inputs, runtime, FUNCTION)?
    } else if is_host_dag {
        let (topology, routes) = if legacy {
            Topology::for_inference(layers, stored_connections, FUNCTION)?
        } else {
            Topology::for_dlnetwork(layers, stored_connections, FUNCTION)?
        };
        if routes.is_none() {
            return Err(deep_learning_error(
                FUNCTION,
                "load: stored host DAG profile does not describe a branched inference graph",
            ));
        }
        topology
    } else if !legacy
        && object
            .property("Initialized")
            .map(|value| logical_scalar(value, FUNCTION, "Initialized"))
            .transpose()?
            == Some(false)
    {
        // An edited dlnetwork stays uninitialized, and possibly disconnected,
        // until `initialize`; restore it under the same admission.
        Topology::for_uninitialized_dlnetwork(layers, stored_connections, FUNCTION)?.0
    } else {
        Topology::admit(layers, stored_connections, FUNCTION)?
    };
    let ports = super::ports::from_layers(layers, FUNCTION)?.with_topology(&topology);
    let layer_names = layer_names(layers, FUNCTION)?;
    let layer_shape = [layer_names.len(), 1];
    let mismatched_names = || {
        deep_learning_error(
            FUNCTION,
            "load: configured model names differ from its Layers and input ports",
        )
    };
    if decode_text(field("LayerNames")?, layer_shape, FUNCTION)? != layer_names {
        return Err(mismatched_names());
    }
    let input_names = if let Some(names) = declared_inputs {
        let names = names
            .data()
            .iter()
            .map(|name| name.as_str().unwrap_or_default().to_owned())
            .collect();
        super::construction::port_names_value(network_class, names, FUNCTION)?
    } else {
        let input_names = ports.input_names();
        let input_shape = [1, input_names.len()];
        if decode_text(field("InputNames")?, input_shape, FUNCTION)? != input_names {
            return Err(mismatched_names());
        }
        super::construction::port_names_value(network_class, input_names, FUNCTION)?
    };
    let output = field("OutputNames")?;
    let count = match output {
        Value::StringArray(value) => value.data().len(),
        Value::Cell(value) => value.data().len(),
        _ => 1,
    };
    if is_named && count != 1 {
        return Err(deep_learning_error(
            FUNCTION,
            "load: named predictor metadata requires a single terminal result",
        ));
    }
    let output_shape = [1, count];
    let output_names = decode_text(output, output_shape, FUNCTION)?;
    // Legacy trained classifiers persist their single canonical terminal
    // name. dlnetwork also permits an explicit terminal /out selector;
    // the same port resolver as construction validates that alias below.
    if is_host_dag && legacy && output_names != ports.output_names() {
        return Err(deep_learning_error(
            FUNCTION,
            "load: stored host DAG output differs from its terminal port",
        ));
    }
    let outputs = super::construction::port_names_value(network_class, output_names, FUNCTION)?;
    ports.select(&outputs, FUNCTION)?;
    let state = super::state::reconcile_serialized_table(
        layers,
        field(super::state::STORAGE_PROPERTY)?,
        FUNCTION,
    )?;
    let layer_names = string_array(layer_names, layer_shape.to_vec(), FUNCTION)?;
    let initialized = if is_host_dag {
        Some(logical_scalar(
            field("Initialized")?,
            FUNCTION,
            "Initialized",
        )?)
    } else {
        None
    };
    if cell {
        let published = super::layer_collection::layer_vector(runtime, layers, FUNCTION)?;
        published.with_owned(|value| object.replace_dl_property("Layers", value))?;
    }
    if let Some(connections) = connections {
        object.replace_dl_property("Connections", connections)?;
    }
    object.replace_dl_property("LayerNames", layer_names)?;
    object.replace_dl_property("InputNames", input_names)?;
    object.replace_dl_property("OutputNames", outputs)?;
    object.replace_dl_property(super::state::STORAGE_PROPERTY, state)?;
    if is_named {
        object.replace_dl_property("Initialized", Value::Bool(false))?;
        object.replace_dl_property(
            "SupportedExecution",
            Value::string(NAMED_PREDICTOR_METADATA),
        )?;
    }
    if let Some(initialized) = initialized {
        let parameters_filled = super::parameters::all_filled(object, FUNCTION)?;
        let state_filled = super::state::all_filled(object, FUNCTION)?;
        if initialized && !(parameters_filled && state_filled) {
            return Err(deep_learning_error(
                FUNCTION,
                "load: initialized host DAG is missing learnable parameters or state",
            ));
        }
        object.replace_dl_property("Initialized", Value::Bool(initialized))?;
        object.replace_dl_property("SupportedExecution", Value::string(HOST_DAG_FEEDFORWARD))?;
    }
    Ok(())
}

/// Restore Connections columns at the MAT boundary. A one-row string column
/// may decode as a char vector; an array of strings may decode as a cell.
/// Keep topology admission strict for ordinary, in-memory network values.
fn restore_connections(
    stored: Option<&Value>,
    function: &'static str,
) -> BuiltinResult<Option<Value>> {
    use crate::builtins::table::{
        is_tabular_object, table_height, table_replace_variables_like,
        table_variable_names_from_object, table_variables_ref,
    };
    let Some(Value::Object(table)) = stored else {
        return Ok(None);
    };
    if !is_tabular_object(table)
        || table_variable_names_from_object(table)? != ["Source", "Destination"]
    {
        return Ok(None);
    }
    let invalid = || deep_learning_error(function, "load: malformed Connections table");
    let columns = table_variables_ref(table)?.ok_or_else(invalid)?;
    if ["Source", "Destination"]
        .into_iter()
        .all(|name| matches!(columns.fields.get(name), Some(Value::StringArray(_))))
    {
        return Ok(None);
    }
    let height = table_height(table)?;
    let mut recovered = runmat_value::UnboundedStructValueBuilder::new();
    for name in ["Source", "Destination"] {
        let value = columns.fields.get(name).ok_or_else(invalid)?;
        let names = decode_text(value, [height, 1], function)?;
        recovered.insert(name, string_array(names, vec![height, 1], function)?);
    }
    table_replace_variables_like(table, recovered.finish()).map(Some)
}

#[cfg(test)]
mod tests;

/// MAT encodes a scalar string as a character vector and an array of
/// strings as a cell. Require the intended typed destination geometry.
pub(super) fn decode_text(
    value: &Value,
    shape: [usize; 2],
    function: &'static str,
) -> BuiltinResult<Vec<String>> {
    let invalid = || {
        deep_learning_error(
            function,
            "load: model metadata must contain text in its declared shape",
        )
    };
    match value {
        Value::StringArray(value) if value.shape == shape => value
            .data()
            .iter()
            .map(|text| text.as_str().map(str::to_owned).ok_or_else(invalid))
            .collect(),
        Value::Cell(value) if value.shape == shape => value
            .data()
            .iter()
            .map(|text| layer_name(text, function))
            .collect(),
        Value::String(_) | Value::CharArray(_) if shape == [1, 1] => {
            Ok(vec![layer_name(value, function)?])
        }
        _ => Err(invalid()),
    }
}

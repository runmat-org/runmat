//! Project runtime Layer arrays through the existing network MAT property envelope.

use super::*;
use crate::builtins::deep_learning::{
    arguments::DeepLearningObjectEdit as _, layer_helpers::layer_name,
};

pub(crate) fn mat_network_properties(
    object: &ObjectInstance,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<Option<RootedValue>> {
    if !is_deep_learning_network_object(object)
        || !matches!(object.property("Layers"), Some(Value::ObjectArray(_)))
    {
        return Ok(None);
    }
    let active = crate::context::legacy::active();
    let runtime = runtime.or(active.as_ref());
    let layers = super::layer_collection::stored_layers(object, "save")?;
    // Persist exactly the existing network schema. A cell retains the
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

pub(crate) fn reconcile_serialized_network(
    object: &mut ObjectInstance,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<()> {
    const FUNCTION: &str = "load";
    if !is_deep_learning_network_object(object) {
        return Ok(());
    }
    let legacy = !object.class_name().is(DLNETWORK_CLASS);
    let cell = matches!(object.property("Layers"), Some(Value::Cell(_)));
    if legacy && !cell {
        // The legacy RunMat MAT envelope always carries a cell. Preserve
        // unrelated pre-existing payloads instead of inferring a new schema.
        return Ok(());
    }
    let layers = super::layer_collection::stored_layers(object, FUNCTION)?;
    let _entry = runtime.map(crate::context::RuntimeContext::enter);
    let active = crate::context::legacy::active();
    let runtime = runtime.or(active.as_ref());
    if legacy {
        let configured = layers.iter().any(|layer| {
            matches!(layer, Value::Object(layer) if
            layer.class_name().is(runmat_builtins::INPUT_LAYER_CLASS)
            || layer.class_name().is(runmat_builtins::DROPOUT_LAYER_CLASS))
        });
        let canonical_metadata = object
            .property("SupportedExecution")
            .and_then(|value| scalar_text(value, FUNCTION).ok())
            .is_some_and(|kind| kind == "sequential-feedforward")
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
    let topology = super::topology::Topology::from_object(object, FUNCTION)?;
    let ports = super::ports::from_layers(layers, FUNCTION)?.with_topology(&topology);
    let layer_names = layer_names(layers, FUNCTION)?;
    let input_names = ports.input_names();
    let field = |name| {
        object.property(name).ok_or_else(|| {
            deep_learning_error(
                FUNCTION,
                format!("load: configured model is missing {name}"),
            )
        })
    };
    let layer_shape = [layer_names.len(), 1];
    let input_shape = [1, input_names.len()];
    if decode_text(field("LayerNames")?, layer_shape, FUNCTION)? != layer_names
        || decode_text(field("InputNames")?, input_shape, FUNCTION)? != input_names
    {
        return Err(deep_learning_error(
            FUNCTION,
            "load: configured model names differ from its Layers and input ports",
        ));
    }
    let output = field("OutputNames")?;
    let count = match output {
        Value::StringArray(value) => value.data().len(),
        Value::Cell(value) => value.data().len(),
        _ => 1,
    };
    let output_shape = [1, count];
    let output_names = decode_text(output, output_shape, FUNCTION)?;
    let outputs = string_array(output_names, output_shape.to_vec(), FUNCTION)?;
    ports.select(&outputs, FUNCTION)?;
    let state = super::state::reconcile_serialized_table(
        layers,
        field(super::state::STORAGE_PROPERTY)?,
        FUNCTION,
    )?;
    let layer_names = string_array(layer_names, layer_shape.to_vec(), FUNCTION)?;
    let input_names = string_array(input_names, input_shape.to_vec(), FUNCTION)?;
    if cell {
        let published = super::layer_collection::layer_vector(runtime, layers, FUNCTION)?;
        published.with_owned(|value| object.replace_dl_property("Layers", value))?;
    }
    object.replace_dl_property("LayerNames", layer_names)?;
    object.replace_dl_property("InputNames", input_names)?;
    object.replace_dl_property("OutputNames", outputs)?;
    object.replace_dl_property(super::state::STORAGE_PROPERTY, state)?;
    Ok(())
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

//! `assembleNetwork`: a prediction-ready network from layers whose learnable
//! parameters are already set (R2026a: a Layer array returns a SeriesNetwork,
//! a LayerGraph returns a DAGNetwork).

use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::{BuiltinResult, RuntimeError};

use super::model::{self, layer_collection::stored_layers};

const NAME: &str = "assembleNetwork";

fn assemble_error(message: impl Into<String>) -> RuntimeError {
    super::errors::descriptor_error(
        NAME,
        format!("{NAME}: {}", message.into()),
        &runmat_builtins::GRAPH_INVALID_INPUT,
    )
}

/// R2026a `assembledNet = assembleNetwork(layers)`.
#[runtime_builtin(
    name = "assembleNetwork",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::assemble"
)]
pub(super) async fn assemble_network_builtin(
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::errors::admit_single_output(NAME, &runmat_builtins::GRAPH_INVALID_INPUT)?;
    if args.len() != 1 {
        return Err(assemble_error("expected one Layer array or LayerGraph"));
    }
    let (class_name, layers, connections) = match &args[0] {
        Value::Object(graph) if graph.class_name().is(super::LAYER_GRAPH_CLASS) => (
            model::DAG_NETWORK_CLASS,
            stored_layers(graph, NAME)?,
            graph.property("Connections").cloned(),
        ),
        Value::Object(object) if model::is_deep_learning_network_object(object) => {
            return Err(assemble_error(
                "layers must be a Layer array or LayerGraph, not a network",
            ));
        }
        other => (
            model::SERIES_NETWORK_CLASS,
            model::layers_from_network_ref(other, NAME)?,
            None,
        ),
    };
    for layer in layers {
        let Value::Object(layer) = layer else {
            continue;
        };
        if layer
            .class_name()
            .is(runmat_builtins::CLASSIFICATION_OUTPUT_LAYER_CLASS)
            && layer.property("Classes").is_some_and(|value| {
                super::scalar_text(value, NAME).is_ok_and(|text| text.eq_ignore_ascii_case("auto"))
            })
        {
            return Err(assemble_error(format!(
                "layer '{}' has no Classes; set its Classes property before assembling",
                layer_label(layer)
            )));
        }
    }
    let (cells, _roots) = model::copy_layers_for_network(layers)?;
    let network = model::network_object_from_layer_graph(
        class_name,
        cells,
        connections,
        std::collections::BTreeMap::new(),
        NAME,
    )?;
    let Value::Object(object) = &network else {
        unreachable!("network constructor creates an object")
    };
    if let Some(key) = model::parameters::first_empty(object, NAME)? {
        return Err(assemble_error(format!(
            "layer '{}' has an empty {} property; set the learnable parameters of every layer before assembling",
            key.layer_name,
            key.role.name()
        )));
    }
    Ok(network)
}

fn layer_label(layer: &runmat_value::ObjectInstance) -> String {
    layer
        .property("Name")
        .and_then(|value| super::scalar_text(value, NAME).ok())
        .unwrap_or_default()
}

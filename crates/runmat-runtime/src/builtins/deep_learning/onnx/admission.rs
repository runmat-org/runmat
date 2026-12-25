use super::*;
use crate::builtins::deep_learning::arguments::DeepLearningObjectEdit as _;

#[derive(Debug)]
pub(super) struct AdmittedExport {
    pub(super) network: ObjectInstance,
    pub(super) filename: String,
    pub(super) options: ExportOptions,
    pub(super) layers: Vec<Value>,
}

/// Validate every host-decidable input before acquiring any provider-owned data.
/// Only the option values and learnables consumed by the exporter are downloaded.
pub(super) async fn admit_export_call(
    mut args: crate::call::BuiltinArguments,
) -> BuiltinResult<AdmittedExport> {
    if args.len() < 2 {
        return Err(deep_learning_error(
            EXPORT_ONNX,
            "exportONNXNetwork: expected network and filename",
        ));
    }
    let option_args = args.range(2..)?;
    let network = require_network_object(&args[0])?;
    let filename = scalar_text(&args[1], EXPORT_ONNX)?;
    if filename.is_empty() {
        return Err(deep_learning_error(
            EXPORT_ONNX,
            "exportONNXNetwork: filename must not be empty",
        ));
    }
    let parsed_options = parse_option_inputs(option_args)?;
    if parsed_options.iter().any(|option| {
        option
            .key
            .is_some_and(ExportOnnxOptionKey::accepts_integer_extension)
            && crate::builtins::common::validation::value_has_native_integer_class(&option.value)
    }) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &runmat_builtins::EXPORT_ONNX_INTEGER_EXTENSION,
            EXPORT_ONNX,
        )?;
    }
    let mut options_map = std::collections::BTreeMap::new();
    for option in parsed_options {
        let key = option.key.ok_or_else(|| unsupported_option(&option.name))?;
        validate_option(key, &option.value)?;
        options_map.insert(key, option.value);
    }
    let layers = export_layers(network, &args[0])?;
    preflight_layers(network, layers, &options_map)?;

    for value in options_map.values_mut() {
        if matches!(value, Value::GpuTensor(_)) {
            *value = crate::gather_if_needed_async(value).await?;
        }
    }
    let options = parse_export_options(options_map)?;
    // The model metadata stays with the owned object; move its consumed Layers
    // collection into preparation instead of copying every learned parameter.
    let Value::Object(mut network) = args.pop_front().expect("validated argument prefix") else {
        unreachable!("network identity was admitted above")
    };
    let layers_value = network
        .remove_dl_property("Layers")?
        .expect("nonempty Layers collection was admitted above");
    let prepared_layers = model::layers_from_network_value(layers_value, EXPORT_ONNX)?;
    let _layer_roots = prepared_layers.1;
    let layers = prepared_layers.0;
    let mut prepared = Vec::with_capacity(layers.data().len());
    for layer in layers.data().iter().cloned() {
        let Value::Object(mut object) = layer else {
            unreachable!("preflight_layers verified object identity")
        };
        let properties: &[&str] = if matches!(
            ForwardLayerKind::from_identity(object.class_name()),
            Some(ForwardLayerKind::FullyConnected)
        ) {
            &["Weights", "Bias"]
        } else {
            super::image_graph::learnable_properties(&object)
        };
        for &property in properties {
            let Some(value) = object.property(property).cloned() else {
                continue;
            };
            let gathered = gather_learnable(value).await?;
            object.replace_dl_property(property, gathered)?;
        }
        prepared.push(Value::Object(object));
    }
    Ok(AdmittedExport {
        network,
        filename,
        options,
        layers: prepared,
    })
}

/// The stored layers of the exported network. A network that starts with an
/// image input may be a DAG (squeezenet's fire modules join branches in
/// depth concatenation layers); `image_graph::preflight` walks its
/// Connections. Any other network must be a chain.
fn export_layers<'a>(network: &'a ObjectInstance, value: &'a Value) -> BuiltinResult<&'a [Value]> {
    if network.property("Layers").is_some() {
        let layers = model::layer_collection::stored_layers(network, EXPORT_ONNX)?;
        if super::image_graph::starts_with_image_input(layers) {
            return Ok(layers);
        }
    }
    model::layers_from_network_ref(value, EXPORT_ONNX)
}

fn preflight_layers(
    network: &ObjectInstance,
    layers: &[Value],
    options: &std::collections::BTreeMap<ExportOnnxOptionKey, Value>,
) -> BuiltinResult<()> {
    if super::image_graph::starts_with_image_input(layers) {
        return super::image_graph::preflight(network, layers);
    }
    model::validate_sequential_connections(network, EXPORT_ONNX)?;
    if layers.is_empty() {
        return Err(deep_learning_error(
            EXPORT_ONNX,
            "exportONNXNetwork: network must contain at least one layer",
        ));
    }
    model::validate_sequential_topology(layers, EXPORT_ONNX)?;
    let names = super::layer_names(layers, EXPORT_ONNX)?;
    let mut seen = BTreeSet::new();
    for name in names {
        if !seen.insert(name.clone()) {
            return Err(deep_learning_error(
                EXPORT_ONNX,
                format!("exportONNXNetwork: duplicate layer name '{name}'"),
            ));
        }
    }
    if !options.contains_key(&ExportOnnxOptionKey::InputNames) {
        graph::network_name(network, "InputNames")?;
    }
    if !options.contains_key(&ExportOnnxOptionKey::OutputNames) {
        graph::network_name(network, "OutputNames")?;
    }
    let mut current_features = None;
    for (index, layer) in layers.iter().enumerate() {
        let Value::Object(layer) = layer else {
            return Err(deep_learning_error(
                EXPORT_ONNX,
                "exportONNXNetwork: network layers must be layer objects",
            ));
        };
        match ForwardLayerKind::from_identity(layer.class_name()) {
            Some(ForwardLayerKind::FeatureInput) if index == 0 => {
                current_features = Some(model::feature_input_width(layer, EXPORT_ONNX)?);
            }
            Some(ForwardLayerKind::FullyConnected) if index > 0 => {
                let input_features = current_features.ok_or_else(|| deep_learning_error(
                    EXPORT_ONNX,
                    "exportONNXNetwork: fullyConnectedLayer requires a preceding featureInputLayer",
                ))?;
                current_features = Some(model::fully_connected_output_width(
                    layer,
                    input_features,
                    EXPORT_ONNX,
                )?);
            }
            Some(ForwardLayerKind::Elu) if index > 0 => {
                if let Some(value) = layer.properties().get("Alpha") {
                    super::super::numeric_scalar(value, EXPORT_ONNX, "Alpha")?;
                }
            }
            Some(ForwardLayerKind::Relu | ForwardLayerKind::Softmax) if index > 0 => {}
            Some(kind) if kind.is_output() && index + 1 == layers.len() => {}
            Some(ForwardLayerKind::FeatureInput) => {
                return Err(deep_learning_error(
                    EXPORT_ONNX,
                    "exportONNXNetwork: featureInputLayer must be the first exported layer",
                ))
            }
            Some(kind) if kind.is_output() => {
                return Err(deep_learning_error(
                    EXPORT_ONNX,
                    "exportONNXNetwork: output layers must be terminal layers",
                ))
            }
            Some(_) => {
                return Err(unsupported_error(
                    EXPORT_ONNX,
                    format!(
                        "exportONNXNetwork: layer type '{}' has no supported ONNX lowering",
                        layer.class_name()
                    ),
                ))
            }
            None => {
                return Err(unsupported_error(
                    EXPORT_ONNX,
                    format!(
                        "exportONNXNetwork: layer type '{}' is not supported for RunMat forward execution",
                        layer.class_name()
                    ),
                ))
            }
        }
    }
    if !matches!(layers.first(), Some(Value::Object(first)) if first.class_name().is(super::super::FEATURE_INPUT_LAYER_CLASS))
    {
        return Err(deep_learning_error(
            EXPORT_ONNX,
            "exportONNXNetwork: network must start with a featureInputLayer",
        ));
    }
    Ok(())
}

async fn gather_learnable(value: Value) -> BuiltinResult<Value> {
    match value {
        Value::Object(mut object) if object.class_name().is(super::DLARRAY_CLASS) => {
            let data = object.property("Data").cloned().ok_or_else(|| {
                deep_learning_error(EXPORT_ONNX, "exportONNXNetwork: dlarray is missing Data")
            })?;
            let gathered = gather_owned_data(data).await?;
            object.replace_dl_property("Data", gathered)?;
            Ok(Value::Object(object))
        }
        other => gather_owned_data(other).await,
    }
}

async fn gather_owned_data(value: Value) -> BuiltinResult<Value> {
    match value {
        Value::GpuTensor(handle) => crate::gather_if_needed_async(&Value::GpuTensor(handle)).await,
        other => Ok(other),
    }
}

pub(super) fn require_network_object(value: &Value) -> BuiltinResult<&ObjectInstance> {
    match value {
        Value::Object(object) if model::is_deep_learning_network_object(object) => Ok(object),
        other => Err(deep_learning_error(
            EXPORT_ONNX,
            format!(
                "exportONNXNetwork: expected a dlnetwork or trained network object, got {__vt_other}", __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

#[cfg(test)]
mod tests;

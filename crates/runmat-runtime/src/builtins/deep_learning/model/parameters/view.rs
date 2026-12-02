//! Borrowed parameter enumeration and cross-network topology admission.
use super::*;
#[cfg(test)]
use crate::builtins::deep_learning::arguments::DeepLearningObjectEdit as _;
use runmat_builtins::DeepLearningLayerKind;
use std::collections::HashSet;

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputGeometry {
    Feature,
    VectorSequence,
    SpatialSequence,
    Image,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Geometry {
    channels: Option<usize>,
    spatial_elements: Option<usize>,
    image_extents: Option<[usize; 2]>,
    input_geometry: Option<InputGeometry>,
}

fn push_parameter<'a>(
    out: &mut Vec<ParameterView<'a>>,
    layer: &'a ObjectInstance,
    layer_index: usize,
    layer_name: &str,
    role: ParameterRole,
    expected_shape: ParameterShape,
    function: &'static str,
) -> BuiltinResult<()> {
    let value = layer.properties().get(role.name());
    if let Some(value) = value {
        validate_parameter(value, &expected_shape, role, function)?;
    }
    out.push(ParameterView {
        key: ParameterKey {
            layer_index,
            layer_name: layer_name.to_string(),
            role,
        },
        value,
        expected_shape,
    });
    Ok(())
}

fn width_option(
    layer: &ObjectInstance,
    property: &'static str,
    channels: Option<usize>,
    function: &'static str,
) -> BuiltinResult<Option<usize>> {
    match layer.properties().get(property) {
        None => Ok(channels),
        Some(value)
            if scalar_text(value, function).is_ok_and(|text| text.eq_ignore_ascii_case("auto")) =>
        {
            Ok(channels)
        }
        Some(value) => {
            let declared = positive_usize(value, function, property)?;
            if channels.is_some_and(|known| known != declared) {
                return Err(deep_learning_error(
                    function,
                    format!("{function}: {property} conflicts with the preceding layer"),
                ));
            }
            Ok(Some(declared))
        }
    }
}

fn layer_metadata_matches(left: &ObjectInstance, right: &ObjectInstance) -> bool {
    let metadata = |(name, _): &(&str, &Value)| ParameterRole::parse(name).is_none();
    left.class_name() == right.class_name()
        && left.properties().iter().filter(metadata).count()
            == right.properties().iter().filter(metadata).count()
        && left
            .properties()
            .iter()
            .filter(metadata)
            .all(|(name, value)| right.properties().get(name) == Some(value))
}

use super::super::layer_collection::stored_layers as layers;

/// Borrow the parameters consumed by supported sequential execution without
/// materializing host payloads or downloading GPU buffers.
pub(in crate::builtins::deep_learning) fn view<'a>(
    network: &'a ObjectInstance,
    function: &'static str,
) -> BuiltinResult<Vec<ParameterView<'a>>> {
    if !is_deep_learning_network_object(network) {
        return Err(deep_learning_error(
            function,
            format!("{function}: expected a network object"),
        ));
    }
    if super::super::bert::is_bert_network(network) {
        return super::super::bert::parameter_views(network, function);
    }
    let layers = layers(network, function)?;
    let graph = if network.class_name().is(super::super::DAG_NETWORK_CLASS)
        || network.class_name().is(super::super::DLNETWORK_CLASS)
            && super::super::topology::has_numbered_data_inputs(layers)
    {
        super::super::topology::Topology::inference_from_object(network, function)?.1
    } else {
        None
    };
    view_layers_with_dag(layers, graph.as_ref(), function)
}

/// Inspect layer payloads before a network object exists. Construction and
/// execution share the same parameter geometry and storage admission.
pub(in crate::builtins::deep_learning) fn view_layers<'a>(
    layers: &'a [Value],
    function: &'static str,
) -> BuiltinResult<Vec<ParameterView<'a>>> {
    view_layers_with_dag(layers, None, function)
}

pub(in crate::builtins::deep_learning) fn view_layers_with_dag<'a>(
    layers: &'a [Value],
    graph: Option<&super::super::topology::HostDag>,
    function: &'static str,
) -> BuiltinResult<Vec<ParameterView<'a>>> {
    validate_forward_layers(layers, function)?;
    let names = layer_names(layers, function)?;
    if names.iter().collect::<HashSet<_>>().len() != names.len() {
        return Err(deep_learning_error(
            function,
            format!("{function}: layer names must be unique"),
        ));
    }
    let mut channels = None;
    let mut spatial_elements = Some(1usize);
    let mut image_extents = None;
    let mut input_geometry = None;
    let mut inferred: Vec<Geometry> = Vec::new();
    let mut out = Vec::new();
    for (index, layer) in layers.iter().enumerate() {
        let Value::Object(layer) = layer else {
            unreachable!("validated layers")
        };
        if let Some(graph) = graph.filter(|_| index != 0) {
            let inputs = &graph.inputs[index];
            let mut first = inferred[inputs[0]];
            if DeepLearningLayerKind::from_identity(layer.class_name())
                == Some(DeepLearningLayerKind::DepthConcatenation)
            {
                // Depth concatenation sums channels; every other extent matches.
                let mut total = Some(0usize);
                for &source in inputs {
                    let candidate = inferred[source];
                    if (
                        candidate.spatial_elements,
                        candidate.image_extents,
                        candidate.input_geometry,
                    ) != (
                        first.spatial_elements,
                        first.image_extents,
                        first.input_geometry,
                    ) {
                        return Err(deep_learning_error(
                            function,
                            "depth concatenation inputs must match except in channels",
                        ));
                    }
                    total = total
                        .zip(candidate.channels)
                        .and_then(|(total, channels)| total.checked_add(channels));
                }
                first.channels = total;
            } else if inputs
                .iter()
                .skip(1)
                .any(|&source| inferred[source] != first)
            {
                return Err(deep_learning_error(
                    function,
                    "addition input geometries must match",
                ));
            }
            Geometry {
                channels,
                spatial_elements,
                image_extents,
                input_geometry,
            } = first;
        }
        match DeepLearningLayerKind::from_identity(layer.class_name()) {
            Some(DeepLearningLayerKind::Input) => {
                use runmat_builtins::DeepLearningAxisLabel as A;
                let spec = super::super::input_spec::InputSpec::from_layer(layer, function)?;
                spatial_elements = spec.layout.as_ref().and_then(|layout| {
                    layout
                        .axes()
                        .iter()
                        .zip(&spec.extents)
                        .filter(|(axis, _)| **axis == A::Spatial)
                        .try_fold(1usize, |count, (_, extent)| {
                            count.checked_mul(*extent as usize)
                        })
                });
                channels = spec.layout.as_ref().and_then(|layout| {
                    layout
                        .index(A::Channel)
                        .map(|axis| spec.extents[axis] as usize)
                });
                input_geometry = spec.layout.as_ref().map(|layout| {
                    match (
                        layout.index(A::Spatial).is_some(),
                        layout.index(A::Time).is_some(),
                    ) {
                        (true, true) => InputGeometry::SpatialSequence,
                        (false, true) => InputGeometry::VectorSequence,
                        (_, false) => InputGeometry::Feature,
                    }
                });
            }
            Some(DeepLearningLayerKind::FeatureInput | DeepLearningLayerKind::SequenceInput) => {
                // A vector InputSize can be stored by deferred construction;
                // it does not give one flattened execution width here.
                let input_size = layer.properties().get("InputSize").ok_or_else(|| {
                    deep_learning_error(
                        function,
                        format!("{function}: featureInputLayer is missing InputSize"),
                    )
                })?;
                let dimensions = numeric_vector(input_size, function, "InputSize")?;
                spatial_elements = dimensions[..dimensions.len().saturating_sub(1)]
                    .iter()
                    .try_fold(1usize, |count, &extent| count.checked_mul(extent));
                input_geometry = match DeepLearningLayerKind::from_identity(layer.class_name()) {
                    Some(DeepLearningLayerKind::FeatureInput) => Some(InputGeometry::Feature),
                    _ if dimensions.len() == 1 => Some(InputGeometry::VectorSequence),
                    _ => Some(InputGeometry::SpatialSequence),
                };
                channels = match input_geometry {
                    Some(InputGeometry::Feature | InputGeometry::VectorSequence) => {
                        (dimensions.len() == 1).then_some(dimensions[0])
                    }
                    Some(InputGeometry::SpatialSequence | InputGeometry::Image) => {
                        dimensions.last().copied()
                    }
                    None => None,
                };
            }
            Some(DeepLearningLayerKind::ImageInput) => {
                let size = super::super::input_spec::ImageInputSize::from_layer(layer, function)?;
                channels = Some(size.output_channels(layer, function)?);
                spatial_elements = Some(size.height.checked_mul(size.width).ok_or_else(|| {
                    deep_learning_error(
                        function,
                        format!("{function}: image spatial size overflows"),
                    )
                })?);
                input_geometry = Some(InputGeometry::Image);
                image_extents = Some([size.height, size.width]);
            }
            Some(DeepLearningLayerKind::FullyConnected) => {
                let output_width = positive_property_usize(layer, "OutputSize", function)?;
                let image = matches!(input_geometry, Some(InputGeometry::Image));
                let columns = if image {
                    let known = channels
                        .zip(spatial_elements)
                        .map(|(channels, spatial)| {
                            channels.checked_mul(spatial).ok_or_else(|| {
                                deep_learning_error(
                                    function,
                                    format!("{function}: flattened image input size overflows"),
                                )
                            })
                        })
                        .transpose()?;
                    width_option(layer, "InputSize", known, function)?
                } else {
                    channels
                };
                let has_bias =
                    super::super::execution::host::dense::BiasMode::from_layer(layer, function)?
                        .has_bias();
                push_parameter(
                    &mut out,
                    layer,
                    index,
                    &names[index],
                    ParameterRole::Weights,
                    ParameterShape::Matrix {
                        rows: output_width,
                        columns,
                    },
                    function,
                )?;
                if has_bias {
                    push_parameter(
                        &mut out,
                        layer,
                        index,
                        &names[index],
                        ParameterRole::Bias,
                        ParameterShape::Elements(output_width),
                        function,
                    )?;
                }
                channels = Some(output_width);
                if image {
                    spatial_elements = Some(1);
                    input_geometry = Some(InputGeometry::Feature);
                    image_extents = None;
                }
            }
            Some(DeepLearningLayerKind::Convolution1D) => {
                let filter = positive_property_usize(layer, "FilterSize", function)?;
                let filters = positive_property_usize(layer, "NumFilters", function)?;
                channels = width_option(layer, "NumChannels", channels, function)?;
                push_parameter(
                    &mut out,
                    layer,
                    index,
                    &names[index],
                    ParameterRole::Weights,
                    ParameterShape::Dimensions(vec![Some(filter), channels, Some(filters)]),
                    function,
                )?;
                push_parameter(
                    &mut out,
                    layer,
                    index,
                    &names[index],
                    ParameterRole::Bias,
                    ParameterShape::Dimensions(vec![Some(1), Some(filters)]),
                    function,
                )?;
                channels = Some(filters);
                // Convolution output geometry is dynamic here. Its actual
                // spatial extent is checked by the shared execution plan.
                spatial_elements = None;
                image_extents = None;
            }
            Some(
                DeepLearningLayerKind::Convolution2D | DeepLearningLayerKind::GroupedConvolution2D,
            ) => {
                use super::super::execution::host::conv::spatial::Spec;
                let spec = Spec::from_layer(layer, function)?;
                let input = image_extents.ok_or_else(|| {
                    deep_learning_error(function, "2-D convolution requires image input geometry")
                })?;
                let [h, w] = spec
                    .output_spatial(input)
                    .map_err(|error| deep_learning_error(function, error.to_string()))?;
                if spec.groups.is_none() {
                    channels = width_option(layer, "NumChannels", channels, function)?;
                }
                let channels_in = channels.ok_or_else(|| {
                    deep_learning_error(function, "2-D convolution requires known image channels")
                })?;
                let weights = spec
                    .weight_shape(channels_in)
                    .map_err(|error| deep_learning_error(function, error.to_string()))?;
                let bias = spec.bias_shape();
                let slots = [(ParameterRole::Weights, weights.as_slice())]
                    .into_iter()
                    .chain(
                        spec.has_bias
                            .then_some((ParameterRole::Bias, bias.as_slice())),
                    );
                for (role, dimensions) in slots {
                    push_parameter(
                        &mut out,
                        layer,
                        index,
                        &names[index],
                        role,
                        ParameterShape::Dimensions(dimensions.iter().copied().map(Some).collect()),
                        function,
                    )?;
                }
                channels = Some(spec.filters);
                image_extents = Some([h, w]);
                spatial_elements = Some(h.checked_mul(w).ok_or_else(|| {
                    deep_learning_error(function, "2-D convolution output size overflows")
                })?);
            }
            Some(
                DeepLearningLayerKind::OnnxFlatten
                | DeepLearningLayerKind::KerasFlattenCStyle
                | DeepLearningLayerKind::Flatten,
            ) => {
                use super::super::execution::host::spatial::image_feature_count;
                let (Some(spatial), Some(input_channels)) = (image_extents, channels) else {
                    return Err(deep_learning_error(
                        function,
                        "image flatten requires known 2-D image geometry",
                    ));
                };
                let width = image_feature_count(spatial, input_channels).ok_or_else(|| {
                    deep_learning_error(function, "flattened image feature width overflows")
                })?;
                channels = Some(width);
                spatial_elements = Some(1);
                input_geometry = Some(InputGeometry::Feature);
                image_extents = None;
            }
            Some(
                kind @ (DeepLearningLayerKind::MaxPooling2D
                | DeepLearningLayerKind::AveragePooling2D),
            ) => {
                use super::super::execution::host::pooling::spatial::{Reduction, Spec};
                let reduction = if kind == DeepLearningLayerKind::AveragePooling2D {
                    Reduction::Average
                } else {
                    Reduction::Maximum
                };
                let spec = Spec::from_layer(layer, reduction, function)?;
                let input = image_extents.ok_or_else(|| {
                    deep_learning_error(function, "2-D pooling requires image input geometry")
                })?;
                let [h, w] = spec
                    .output_spatial(input)
                    .map_err(|error| deep_learning_error(function, error.to_string()))?;
                image_extents = Some([h, w]);
                spatial_elements = Some(h.checked_mul(w).ok_or_else(|| {
                    deep_learning_error(function, "2-D pooling output size overflows")
                })?);
            }
            Some(
                kind @ (DeepLearningLayerKind::Lstm
                | DeepLearningLayerKind::Bilstm
                | DeepLearningLayerKind::Gru),
            ) => {
                let preceding_width = if kind == DeepLearningLayerKind::Gru {
                    channels
                        // A formatted input with only batch, time, and/or
                        // spatial axes contributes one implicit channel.
                        .or_else(|| input_geometry.map(|_| 1))
                        .zip(spatial_elements)
                        .and_then(|(channels, spatial)| channels.checked_mul(spatial))
                } else {
                    channels
                };
                channels = width_option(layer, "InputSize", preceding_width, function)?;
                let units = positive_property_usize(layer, "NumHiddenUnits", function)?;
                let bidirectional = kind == DeepLearningLayerKind::Bilstm;
                let gates = units
                    .checked_mul(
                        kind.recurrent_gate_count()
                            .expect("admitted recurrent kind"),
                    )
                    .ok_or_else(|| {
                        deep_learning_error(
                            function,
                            format!("{function}: recurrent parameter shape overflows"),
                        )
                    })?;
                let bias_rows = if kind == DeepLearningLayerKind::Gru {
                    let mode =
                        crate::builtins::deep_learning::layers::gru_reset_mode(layer, function)?;
                    gates.checked_mul(mode.bias_sets()).ok_or_else(|| {
                        deep_learning_error(
                            function,
                            format!("{function}: GRU bias shape overflows"),
                        )
                    })?
                } else {
                    gates
                };
                for (role, shape) in [
                    (
                        ParameterRole::InputWeights,
                        ParameterShape::Matrix {
                            rows: gates,
                            columns: channels,
                        },
                    ),
                    (
                        ParameterRole::RecurrentWeights,
                        ParameterShape::Matrix {
                            rows: gates,
                            columns: Some(units),
                        },
                    ),
                    (
                        ParameterRole::Bias,
                        ParameterShape::Dimensions(vec![Some(bias_rows), Some(1)]),
                    ),
                ] {
                    push_parameter(&mut out, layer, index, &names[index], role, shape, function)?;
                }
                channels = units.checked_mul(if bidirectional { 2 } else { 1 });
                spatial_elements = Some(1);
                image_extents = None;
            }
            Some(DeepLearningLayerKind::LayerNormalization) => {
                channels = width_option(layer, "NumChannels", channels, function)?;
                let shape = match input_geometry {
                    Some(InputGeometry::SpatialSequence) => vec![Some(1), channels],
                    _ => vec![channels, Some(1)],
                };
                for role in [ParameterRole::Scale, ParameterRole::Offset] {
                    push_parameter(
                        &mut out,
                        layer,
                        index,
                        &names[index],
                        role,
                        ParameterShape::Dimensions(shape.clone()),
                        function,
                    )?;
                }
            }
            Some(DeepLearningLayerKind::GlobalAveragePooling1D) => {
                spatial_elements = Some(1);
                image_extents = None;
                input_geometry = match input_geometry {
                    Some(InputGeometry::SpatialSequence) => Some(InputGeometry::VectorSequence),
                    _ => Some(InputGeometry::Feature),
                };
            }
            Some(
                DeepLearningLayerKind::Relu
                | DeepLearningLayerKind::Elu
                | DeepLearningLayerKind::Gelu
                | DeepLearningLayerKind::Dropout
                | DeepLearningLayerKind::Softmax
                | DeepLearningLayerKind::ClassificationOutput
                | DeepLearningLayerKind::RegressionOutput,
            ) => {}
            Some(DeepLearningLayerKind::Prelu) => {
                // A scalar, or one value per channel in the layer's
                // channel position (1-by-1-by-C for 2-D images).
                let shape = if image_extents.is_some() {
                    vec![Some(1), Some(1), channels]
                } else {
                    vec![channels, Some(1)]
                };
                push_parameter(
                    &mut out,
                    layer,
                    index,
                    &names[index],
                    ParameterRole::Alpha,
                    ParameterShape::ScalarOr(shape),
                    function,
                )?;
            }
            Some(DeepLearningLayerKind::BatchNormalization) => {
                // R2026a shapes: 1-by-1-by-C for 2-D images, 1-by-C for 1-D
                // images and spatial sequences, C-by-1 for features and
                // vector sequences.
                channels = width_option(layer, "NumChannels", channels, function)?;
                let shape = if image_extents.is_some() {
                    vec![Some(1), Some(1), channels]
                } else if matches!(input_geometry, Some(InputGeometry::SpatialSequence)) {
                    vec![Some(1), channels]
                } else {
                    vec![channels, Some(1)]
                };
                for role in [ParameterRole::Offset, ParameterRole::Scale] {
                    push_parameter(
                        &mut out,
                        layer,
                        index,
                        &names[index],
                        role,
                        ParameterShape::Dimensions(shape.clone()),
                        function,
                    )?;
                }
            }
            Some(DeepLearningLayerKind::Addition | DeepLearningLayerKind::DepthConcatenation)
                if graph.is_some() => {}
            Some(DeepLearningLayerKind::Addition | DeepLearningLayerKind::DepthConcatenation) => {
                return Err(super::super::unsupported_error(
                    function,
                    "multi-input data layers require the DAG execution planner",
                ));
            }
            Some(
                DeepLearningLayerKind::WordEmbedding
                | DeepLearningLayerKind::PositionEmbedding
                | DeepLearningLayerKind::SelfAttention
                | DeepLearningLayerKind::Indexing1D,
            ) => {
                return Err(deep_learning_error(
                    function,
                    format!(
                        "{function}: embedding, self-attention and indexing layers run only in BERT networks"
                    ),
                ));
            }
            None
            | Some(
                DeepLearningLayerKind::OnnxElementwiseAffine
                | DeepLearningLayerKind::OnnxPlaceholder,
            ) => {
                return Err(deep_learning_error(
                    function,
                    format!(
                        "{function}: unsupported layer class '{}'",
                        layer.class_name()
                    ),
                ));
            }
        }
        if graph.is_some() {
            inferred.push(Geometry {
                channels,
                spatial_elements,
                image_extents,
                input_geometry,
            });
        }
    }
    if graph.is_some()
        && out
            .iter()
            .filter_map(|row| row.value)
            .any(crate::dispatcher::value_contains_gpu)
    {
        return Err(super::super::unsupported_error(
            function,
            "host DAG inference requires host learnables",
        ));
    }
    Ok(out)
}

pub(in crate::builtins) fn validate_matching_networks(
    networks: &[&ObjectInstance],
    function: &'static str,
) -> BuiltinResult<()> {
    let Some(first) = networks.first() else {
        return Ok(());
    };
    let expected = view(first, function)?;
    let first_layers = layers(first, function)?;
    for network in networks.iter().skip(1) {
        if network.class_name() != first.class_name() {
            return Err(deep_learning_error(
                function,
                format!("{function}: network classes differ"),
            ));
        }
        let actual = view(network, function)?;
        let actual_layers = layers(network, function)?;
        if first_layers.len() != actual_layers.len()
            || first_layers.iter().zip(actual_layers).any(|(left, right)| {
                let (Value::Object(left), Value::Object(right)) = (left, right) else {
                    return true;
                };
                !layer_metadata_matches(left, right)
            })
        {
            return Err(deep_learning_error(
                function,
                format!("{function}: network layer topology differs"),
            ));
        }
        if actual.len() != expected.len()
            || actual
                .iter()
                .zip(&expected)
                .any(|(a, b)| a.key != b.key || a.expected_shape != b.expected_shape)
        {
            return Err(deep_learning_error(
                function,
                format!("{function}: network parameter topology differs"),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_comparison_uses_keys_and_values_not_hash_map_iteration_order() {
        let mut left = ObjectInstance::new(DeepLearningLayerKind::FullyConnected.class().owned());
        left.replace_dl_property("Name", Value::String("dense".into()))
            .expect("fixture property");
        left.replace_dl_property("Description", Value::String("projection".into()))
            .expect("fixture property");
        left.replace_dl_property("OutputSize", Value::Num(2.0))
            .expect("fixture property");
        left.replace_dl_property("InputSize", Value::Num(3.0))
            .expect("fixture property");
        left.replace_dl_property("Weights", Value::Num(1.0))
            .expect("fixture property");
        for _ in 0..32 {
            let mut right = ObjectInstance::new(left.class_name().clone());
            for (name, value) in left.properties().iter() {
                right
                    .replace_dl_property(name, value.clone())
                    .expect("fixture property");
            }
            right
                .replace_dl_property("Weights", Value::Num(9.0))
                .expect("fixture property");
            assert!(layer_metadata_matches(&left, &right));
            right
                .replace_dl_property("OutputSize", Value::Num(4.0))
                .expect("fixture property");
            assert!(!layer_metadata_matches(&left, &right));
            right
                .remove_dl_property("OutputSize")
                .expect("fixture removal");
            assert!(!layer_metadata_matches(&left, &right));
        }
    }
}

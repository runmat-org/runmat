//! Recurrent state row identity and admitted channel geometry.
use super::*;
use runmat_builtins::DeepLearningLayerKind;
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::builtins::deep_learning) enum StateRole {
    HiddenState,
    CellState,
    /// Batch normalization running statistics. Their one copy is the
    /// layer's TrainedMean/TrainedVariance property; the public State table
    /// projects them and `net.State = ...` writes them back.
    TrainedMean,
    TrainedVariance,
}

impl StateRole {
    pub(in crate::builtins::deep_learning) fn name(self) -> &'static str {
        match self {
            Self::HiddenState => "HiddenState",
            Self::CellState => "CellState",
            Self::TrainedMean => "TrainedMean",
            Self::TrainedVariance => "TrainedVariance",
        }
    }

    pub(in crate::builtins::deep_learning) fn is_statistic(self) -> bool {
        matches!(self, Self::TrainedMean | Self::TrainedVariance)
    }

    pub(in crate::builtins::deep_learning) fn parse(name: &str) -> Option<Self> {
        match name {
            "HiddenState" => Some(Self::HiddenState),
            "CellState" => Some(Self::CellState),
            "TrainedMean" => Some(Self::TrainedMean),
            "TrainedVariance" => Some(Self::TrainedVariance),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(in crate::builtins::deep_learning) struct StateKey {
    pub(in crate::builtins::deep_learning) layer_index: usize,
    pub(in crate::builtins::deep_learning) layer_name: String,
    pub(in crate::builtins::deep_learning) role: StateRole,
    pub(in crate::builtins::deep_learning) channels: usize,
}

pub(super) fn keys(layers: &[Value], function: &'static str) -> BuiltinResult<Vec<StateKey>> {
    let names = layer_names(layers, function)?;
    if names.iter().collect::<HashSet<_>>().len() != names.len() {
        return Err(deep_learning_error(
            function,
            format!("{function}: layer names must be unique"),
        ));
    }
    let mut keys = Vec::new();
    for (layer_index, (layer, name)) in layers.iter().zip(names).enumerate() {
        let Value::Object(layer) = layer else {
            return Err(deep_learning_error(
                function,
                format!("{function}: network Layers must contain layer objects"),
            ));
        };
        let (multiplier, roles): (usize, &[StateRole]) =
            match DeepLearningLayerKind::from_identity(layer.class_name()) {
                Some(DeepLearningLayerKind::Lstm) => {
                    (1, &[StateRole::HiddenState, StateRole::CellState])
                }
                Some(DeepLearningLayerKind::Bilstm) => {
                    (2, &[StateRole::HiddenState, StateRole::CellState])
                }
                Some(DeepLearningLayerKind::Gru) => (1, &[StateRole::HiddenState]),
                Some(
                    DeepLearningLayerKind::Input
                    | DeepLearningLayerKind::FeatureInput
                    | DeepLearningLayerKind::SequenceInput
                    | DeepLearningLayerKind::ImageInput
                    | DeepLearningLayerKind::FullyConnected
                    | DeepLearningLayerKind::Convolution1D
                    | DeepLearningLayerKind::Convolution2D
                    | DeepLearningLayerKind::GroupedConvolution2D
                    | DeepLearningLayerKind::OnnxFlatten
                    | DeepLearningLayerKind::KerasFlattenCStyle
                    | DeepLearningLayerKind::Flatten
                    | DeepLearningLayerKind::BatchNormalization
                    | DeepLearningLayerKind::Prelu
                    | DeepLearningLayerKind::MaxPooling2D
                    | DeepLearningLayerKind::AveragePooling2D
                    | DeepLearningLayerKind::Addition
                    | DeepLearningLayerKind::DepthConcatenation
                    | DeepLearningLayerKind::LayerNormalization
                    | DeepLearningLayerKind::GlobalAveragePooling1D
                    | DeepLearningLayerKind::Relu
                    | DeepLearningLayerKind::Elu
                    | DeepLearningLayerKind::Gelu
                    | DeepLearningLayerKind::Dropout
                    | DeepLearningLayerKind::Softmax
                    | DeepLearningLayerKind::ClassificationOutput
                    | DeepLearningLayerKind::RegressionOutput
                    | DeepLearningLayerKind::WordEmbedding
                    | DeepLearningLayerKind::PositionEmbedding
                    | DeepLearningLayerKind::SelfAttention
                    | DeepLearningLayerKind::Indexing1D,
                ) => continue,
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
            };
        let has_state_inputs = layer
            .properties()
            .get("HasStateInputs")
            .map(|value| logical_scalar(value, function, "HasStateInputs"))
            .transpose()?
            .unwrap_or(false);
        if has_state_inputs {
            for &role in roles {
                if let Some(value) = layer.properties().get(role.name()) {
                    let shape = super::super::parameters::numeric_payload_shape(
                        value,
                        role.name(),
                        function,
                    )?;
                    if !shape.contains(&0) {
                        return Err(deep_learning_error(
                            function,
                            format!(
                                "{function}: {} must be empty when HasStateInputs is true",
                                role.name()
                            ),
                        ));
                    }
                }
            }
            continue;
        }
        let units = positive_property_usize(layer, "NumHiddenUnits", function)?;
        let channels = units.checked_mul(multiplier).ok_or_else(|| {
            deep_learning_error(
                function,
                format!("{function}: recurrent state shape overflows"),
            )
        })?;
        for &role in roles {
            keys.push(StateKey {
                layer_index,
                layer_name: name.clone(),
                role,
                channels,
            });
        }
    }
    Ok(keys)
}

/// Batch normalization statistic rows, owned by the layer properties. The
/// channel count is NumChannels, or the length of a set TrainedMean, or 0
/// (unknown) before initialization.
pub(super) fn statistic_keys(
    layers: &[Value],
    function: &'static str,
) -> BuiltinResult<Vec<StateKey>> {
    let names = layer_names(layers, function)?;
    let mut keys = Vec::new();
    for (layer_index, (layer, name)) in layers.iter().zip(names).enumerate() {
        let Value::Object(layer) = layer else {
            continue;
        };
        if DeepLearningLayerKind::from_identity(layer.class_name())
            != Some(DeepLearningLayerKind::BatchNormalization)
        {
            continue;
        }
        let declared = match layer.properties().get("NumChannels") {
            Some(Value::Num(value)) if *value >= 1.0 && value.fract() == 0.0 => *value as usize,
            _ => 0,
        };
        let channels = if declared > 0 {
            declared
        } else {
            match layer.properties().get(StateRole::TrainedMean.name()) {
                Some(value) => {
                    super::super::parameters::numeric_payload_shape(value, "TrainedMean", function)?
                        .iter()
                        .product()
                }
                None => 0,
            }
        };
        for role in [StateRole::TrainedMean, StateRole::TrainedVariance] {
            keys.push(StateKey {
                layer_index,
                layer_name: name.clone(),
                role,
                channels,
            });
        }
    }
    Ok(keys)
}

/// Every row of the public State table, in layer order: the stored recurrent
/// rows and the batch normalization statistic rows.
pub(super) fn public_keys(
    layers: &[Value],
    function: &'static str,
) -> BuiltinResult<Vec<StateKey>> {
    let mut keys = keys(layers, function)?;
    keys.extend(statistic_keys(layers, function)?);
    // Stable: the roles of one layer keep their documented order.
    keys.sort_by_key(|key| key.layer_index);
    Ok(keys)
}

pub(super) fn validate_value(
    value: &Value,
    key: &StateKey,
    function: &'static str,
) -> BuiltinResult<()> {
    let shape = super::super::parameters::numeric_payload_shape(value, key.role.name(), function)?;
    if shape.contains(&0) {
        return Ok(());
    }
    if key.role.is_statistic() {
        let count: usize = shape.iter().product();
        if key.channels != 0 && count != key.channels {
            return Err(deep_learning_error(
                function,
                format!(
                    "{function}: {} of layer '{}' must have one value per channel ({})",
                    key.role.name(),
                    key.layer_name,
                    key.channels
                ),
            ));
        }
        return Ok(());
    }
    let valid = match shape {
        [channels, batch] => *channels == key.channels && *batch > 0,
        [channels] => *channels == key.channels,
        _ => false,
    };
    if !valid {
        return Err(deep_learning_error(
            function,
            format!(
                "{function}: {} of layer '{}' has shape {shape:?}, expected {}-by-batch",
                key.role.name(),
                key.layer_name,
                key.channels
            ),
        ));
    }
    Ok(())
}

pub(super) fn batch_size(value: &Value, function: &'static str) -> BuiltinResult<Option<usize>> {
    let shape = super::super::parameters::numeric_payload_shape(value, "State", function)?;
    if shape.contains(&0) {
        return Ok(None);
    }
    Ok(Some(if shape.len() == 1 { 1 } else { shape[1] }))
}

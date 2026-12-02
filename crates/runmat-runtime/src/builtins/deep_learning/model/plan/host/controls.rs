#[cfg(test)]
use crate::builtins::deep_learning::arguments::DeepLearningObjectEdit as _;
use runmat_builtins::{
    DeepLearningConvolutionPaddingMode, DeepLearningConvolutionPaddingValueMode,
    DeepLearningGeluApproximation, DeepLearningLayerKind as K, DeepLearningLayerOption as O,
    DeepLearningLayerStructuralProperty as P, DeepLearningNormalizationAxes,
    DeepLearningRecurrentGateActivation, DeepLearningRecurrentOutputMode,
    DeepLearningRecurrentStateActivation,
};
use runmat_value::{NumericScalar, ObjectInstance, Value};

use crate::builtins::deep_learning::model::execution::host::{
    conv, dense::BiasMode, network::AdditionAccumulator, normalization, pooling, recurrent,
    spatial::ImageFlattenOrder,
};
use crate::builtins::deep_learning::{
    deep_learning_error, logical_scalar, numeric_scalar, positive_usize, scalar_text,
};
use crate::BuiltinResult;

#[derive(Clone, Copy)]
pub(in crate::builtins::deep_learning) enum Controls {
    Input {
        min_length: usize,
    },
    ConfiguredInput,
    ImageSplit,
    ImageZeroCenter,
    ImageZscore,
    ImageRescale {
        symmetric: bool,
    },
    Dense(BiasMode),
    Addition(AdditionAccumulator),
    /// Join DAG inputs along the channel axis (in input-port order).
    DepthConcatenation,
    Convolution(conv::ConvOptions),
    SpatialConvolution(conv::spatial::Spec),
    SpatialPooling(pooling::spatial::Spec),
    FlattenImage(ImageFlattenOrder),
    Recurrent(recurrent::RecurrentOptions),
    Normalization(normalization::NormalizationOptions),
    /// Batch normalization. `forward` (`training`) normalizes with the
    /// mini-batch statistics; predict and classification use the layer's
    /// trained per-channel statistics.
    BatchNormalization {
        epsilon: f64,
        training: bool,
        /// MeanDecay and VarianceDecay of the running statistics that a
        /// training `forward` returns in its State rows.
        mean_decay: f64,
        variance_decay: f64,
    },
    /// PReLU with its learnable Alpha (scalar or per channel).
    Prelu,
    Pooling,
    Relu,
    Elu {
        alpha: f64,
    },
    Gelu {
        approximation: DeepLearningGeluApproximation,
    },
    Dropout {
        probability: f64,
        training: bool,
    },
    Softmax,
    /// `Scale .* x + Offset`; the plan reads Offset from the layer.
    ElementwiseAffine {
        scale: f64,
    },
    Output,
}

fn value(layer: &ObjectInstance, kind: K, option: O) -> Option<&Value> {
    layer
        .properties()
        .iter()
        .find_map(|(name, value)| (kind.option(name) == Some(option)).then_some(value))
}

fn text(
    layer: &ObjectInstance,
    kind: K,
    option: O,
    default: &'static str,
    function: &'static str,
) -> BuiltinResult<String> {
    value(layer, kind, option)
        .map(|value| scalar_text(value, function))
        .transpose()
        .map(|value| value.unwrap_or_else(|| default.to_string()))
}

fn positive(
    layer: &ObjectInstance,
    kind: K,
    option: O,
    default: usize,
    function: &'static str,
) -> BuiltinResult<usize> {
    value(layer, kind, option)
        .map(|value| positive_usize(value, function, option.canonical_name()))
        .transpose()
        .map(|value| value.unwrap_or(default))
}

fn invalid(function: &'static str, option: O) -> crate::RuntimeError {
    deep_learning_error(
        function,
        format!(
            "{function}: unsupported {} execution option",
            option.canonical_name()
        ),
    )
}

pub(super) fn decode(
    layer: &ObjectInstance,
    kind: K,
    function: &'static str,
) -> BuiltinResult<Controls> {
    Ok(match kind {
        K::Input => Controls::ConfiguredInput,
        K::ImageInput => {
            use crate::builtins::deep_learning::model::input_spec::{
                empty_image_statistic, image_split_complex_inputs, ImageNormalization as Mode,
            };
            let mode = Mode::from_layer(layer, function)
                .ok_or_else(|| invalid(function, O::Normalization))?;
            let split = image_split_complex_inputs(layer, function)?;
            if split && mode != Mode::None {
                return Err(deep_learning_error(
                    function,
                    "image SplitComplexInputs currently requires Normalization='none'",
                ));
            }
            for option in [O::Mean, O::StandardDeviation, O::Min, O::Max] {
                let uses = match option {
                    O::Mean => matches!(mode, Mode::ZeroCenter | Mode::Zscore),
                    O::StandardDeviation => mode == Mode::Zscore,
                    O::Min | O::Max => mode.is_rescale(),
                    _ => unreachable!("image input statistic"),
                };
                if !uses
                    && value(layer, kind, option).is_some_and(|value| !empty_image_statistic(value))
                {
                    return Err(invalid(function, option));
                }
            }
            match mode {
                Mode::None if split => Controls::ImageSplit,
                Mode::None => Controls::ConfiguredInput,
                Mode::ZeroCenter => Controls::ImageZeroCenter,
                Mode::Zscore => Controls::ImageZscore,
                Mode::RescaleZeroOne | Mode::RescaleSymmetric => Controls::ImageRescale {
                    symmetric: mode == Mode::RescaleSymmetric,
                },
            }
        }
        K::FeatureInput | K::SequenceInput => {
            let min_length = if kind == K::SequenceInput {
                positive(layer, kind, O::MinLength, 1, function)?
            } else {
                1
            };
            Controls::Input { min_length }
        }
        K::FullyConnected => Controls::Dense(BiasMode::from_layer(layer, function)?),
        K::Convolution1D => {
            let stride = positive(layer, kind, O::Stride, 1, function)?;
            let dilation = positive(layer, kind, O::DilationFactor, 1, function)?;
            let padding = match value(layer, kind, O::Padding) {
                None => conv::Padding::Valid,
                Some(value) => {
                    if let Ok(name) = scalar_text(value, function) {
                        DeepLearningConvolutionPaddingMode::from_name(&name)
                            .map(Into::into)
                            .ok_or_else(|| invalid(function, O::Padding))?
                    } else {
                        let values = padding_extents(value, function)?;
                        match values.as_slice() {
                            [0] | [0, 0] => conv::Padding::Valid,
                            [extent] => conv::Padding::Explicit {
                                left: *extent,
                                right: *extent,
                            },
                            [left, right] => conv::Padding::Explicit {
                                left: *left,
                                right: *right,
                            },
                            _ => return Err(invalid(function, O::Padding)),
                        }
                    }
                }
            };
            let padding_value = match value(layer, kind, O::PaddingValue) {
                None => conv::PaddingValue::Constant(0.0),
                Some(value) => {
                    if let Ok(name) = scalar_text(value, function) {
                        DeepLearningConvolutionPaddingValueMode::from_name(&name)
                            .map(Into::into)
                            .ok_or_else(|| invalid(function, O::PaddingValue))?
                    } else {
                        conv::PaddingValue::Constant(numeric_scalar(
                            value,
                            function,
                            O::PaddingValue.canonical_name(),
                        )?)
                    }
                }
            };
            Controls::Convolution(conv::ConvOptions {
                stride,
                dilation,
                padding,
                padding_value,
            })
        }
        K::Convolution2D | K::GroupedConvolution2D => {
            Controls::SpatialConvolution(conv::spatial::Spec::from_layer(layer, function)?)
        }
        K::OnnxFlatten => Controls::FlattenImage(ImageFlattenOrder::Chw),
        K::KerasFlattenCStyle => Controls::FlattenImage(ImageFlattenOrder::Hwc),
        K::Flatten => Controls::FlattenImage(ImageFlattenOrder::ColumnMajor),
        K::WordEmbedding | K::PositionEmbedding | K::SelfAttention | K::Indexing1D => {
            return Err(deep_learning_error(
                function,
                format!(
                    "{function}: embedding, self-attention and indexing layers run only in BERT networks"
                ),
            ));
        }
        K::BatchNormalization => {
            let epsilon = value(layer, kind, O::Epsilon)
                .map(|v| numeric_scalar(v, function, O::Epsilon.canonical_name()))
                .transpose()?
                .unwrap_or(1e-5);
            if !(epsilon.is_finite() && epsilon > 0.0) {
                return Err(invalid(function, O::Epsilon));
            }
            let decay = |option| -> BuiltinResult<f64> {
                let decay = value(layer, kind, option)
                    .map(|v| numeric_scalar(v, function, option.canonical_name()))
                    .transpose()?
                    .unwrap_or(0.1);
                if !(0.0..=1.0).contains(&decay) {
                    return Err(invalid(function, option));
                }
                Ok(decay)
            };
            Controls::BatchNormalization {
                epsilon,
                training: function == "forward",
                mean_decay: decay(O::MeanDecay)?,
                variance_decay: decay(O::VarianceDecay)?,
            }
        }
        K::MaxPooling2D | K::AveragePooling2D => {
            let reduction = if kind == K::AveragePooling2D {
                pooling::spatial::Reduction::Average
            } else {
                pooling::spatial::Reduction::Maximum
            };
            Controls::SpatialPooling(pooling::spatial::Spec::from_layer(
                layer, reduction, function,
            )?)
        }
        K::Addition => {
            let accumulator = match layer.property(P::AdditionAccumulator.canonical_name()) {
                None => AdditionAccumulator::FirstInput,
                Some(value)
                    if scalar_text(value, function)? == AdditionAccumulator::POSITIVE_ZERO =>
                {
                    AdditionAccumulator::PositiveZero
                }
                Some(_) => {
                    return Err(deep_learning_error(
                        function,
                        "invalid addition accumulator policy",
                    ))
                }
            };
            Controls::Addition(accumulator)
        }
        K::DepthConcatenation => Controls::DepthConcatenation,
        K::Lstm | K::Bilstm | K::Gru => {
            for option in [O::HasStateInputs, O::HasStateOutputs] {
                if kind != K::Gru
                    && value(layer, kind, option)
                        .map(|v| logical_scalar(v, function, option.canonical_name()))
                        .transpose()?
                        .unwrap_or(false)
                {
                    return Err(invalid(function, option));
                }
            }
            let output_mode = DeepLearningRecurrentOutputMode::from_name(&text(
                layer,
                kind,
                O::OutputMode,
                DeepLearningRecurrentOutputMode::Sequence.canonical_name(),
                function,
            )?)
            .ok_or_else(|| invalid(function, O::OutputMode))?;
            let state_activation = DeepLearningRecurrentStateActivation::from_name(&text(
                layer,
                kind,
                O::StateActivationFunction,
                DeepLearningRecurrentStateActivation::Tanh.canonical_name(),
                function,
            )?)
            .ok_or_else(|| invalid(function, O::StateActivationFunction))?;
            let gate_activation = DeepLearningRecurrentGateActivation::from_name(&text(
                layer,
                kind,
                O::GateActivationFunction,
                DeepLearningRecurrentGateActivation::Sigmoid.canonical_name(),
                function,
            )?)
            .ok_or_else(|| invalid(function, O::GateActivationFunction))?;
            let hidden_size = layer
                .properties()
                .get(P::NumHiddenUnits.canonical_name())
                .ok_or_else(|| {
                    deep_learning_error(
                        function,
                        format!("{function}: recurrent layer is missing NumHiddenUnits"),
                    )
                })
                .and_then(|value| {
                    positive_usize(value, function, P::NumHiddenUnits.canonical_name())
                })?;
            Controls::Recurrent(recurrent::RecurrentOptions {
                hidden_size,
                bidirectional: kind == K::Bilstm,
                gru_reset: (kind == K::Gru)
                    .then(|| {
                        crate::builtins::deep_learning::layers::gru_reset_mode(layer, function)
                    })
                    .transpose()?,
                output_mode,
                state_activation,
                gate_activation,
            })
        }
        K::LayerNormalization => {
            let epsilon = value(layer, kind, O::Epsilon)
                .map(|v| numeric_scalar(v, function, O::Epsilon.canonical_name()))
                .transpose()?
                .unwrap_or(1e-5);
            let operation = text(layer, kind, O::OperationDimension, "auto", function)?;
            let operation = DeepLearningNormalizationAxes::from_name(&operation)
                .ok_or_else(|| invalid(function, O::OperationDimension))?;
            Controls::Normalization(normalization::NormalizationOptions { epsilon, operation })
        }
        K::GlobalAveragePooling1D => Controls::Pooling,
        K::Relu => Controls::Relu,
        K::Prelu => Controls::Prelu,
        K::Elu => {
            let alpha = layer
                .properties()
                .get(P::Alpha.canonical_name())
                .map(|value| numeric_scalar(value, function, P::Alpha.canonical_name()))
                .transpose()?
                .unwrap_or(1.0);
            Controls::Elu { alpha }
        }
        K::Softmax => Controls::Softmax,
        K::OnnxElementwiseAffine => Controls::ElementwiseAffine {
            scale: layer
                .properties()
                .get("Scale")
                .map(|value| numeric_scalar(value, function, "Scale"))
                .transpose()?
                .unwrap_or(1.0),
        },
        // An imported placeholder must be replaced before it runs.
        K::OnnxPlaceholder => {
            return Err(crate::builtins::deep_learning::unsupported_error(
                function,
                format!(
                    "{function}: layer class '{}' cannot run in a network; replace it before prediction or training",
                    layer.class_name()
                ),
            ))
        }
        K::Gelu => {
            use crate::builtins::common::arg_tokens::scalar_keyword_eq;
            use DeepLearningGeluApproximation::{Exact, Tanh};
            let invalid_mode =
                || deep_learning_error(function, "GELU Approximation must be 'none' or 'tanh'");
            let value = layer
                .property(P::Approximation.canonical_name())
                .ok_or_else(invalid_mode)?;
            let approximation = if scalar_keyword_eq(value, Exact.canonical_name(), function)? {
                Exact
            } else if scalar_keyword_eq(value, Tanh.canonical_name(), function)? {
                Tanh
            } else {
                return Err(invalid_mode());
            };
            Controls::Gelu { approximation }
        }
        K::Dropout => {
            let probability = layer
                .properties()
                .get(P::Probability.canonical_name())
                .map(|value| {
                    crate::builtins::deep_learning::layers::dropout_probability(value, function)
                })
                .transpose()?
                .unwrap_or(runmat_builtins::DROPOUT_DEFAULT_PROBABILITY);
            Controls::Dropout {
                probability,
                training: !is_inference(function) && probability != 0.0,
            }
        }
        K::ClassificationOutput | K::RegressionOutput => Controls::Output,
    })
}

/// Prediction-time callers: dropout passes data unchanged, as in MATLAB.
/// Training (`forward`, the trainers) samples a dropout mask.
fn is_inference(function: &str) -> bool {
    matches!(
        function,
        "predict" | "classify" | "activations" | "minibatchpredict"
    )
}

fn padding_extents(value: &Value, function: &'static str) -> BuiltinResult<Vec<usize>> {
    let values = match value {
        Value::Num(value) => vec![NumericScalar::F64(*value)],
        Value::Int(value) => vec![value.clone().into()],
        Value::Tensor(tensor) if (1..=2).contains(&tensor.len()) => (0..tensor.len())
            .map(|index| {
                tensor
                    .numeric_value_at(index)
                    .expect("admitted element index")
            })
            .collect(),
        _ => return Err(invalid(function, O::Padding)),
    };
    values
        .into_iter()
        .map(|value| {
            if let Some(integer) = value.into_int_value() {
                return integer
                    .try_to_usize()
                    .ok_or_else(|| invalid(function, O::Padding));
            }
            let float = match value {
                NumericScalar::F64(value) => value,
                NumericScalar::F32(value) => f64::from(value),
                _ => unreachable!(),
            };
            if float.is_finite()
                && float >= 0.0
                && float.fract() == 0.0
                && float < usize::MAX as f64
            {
                Ok(float as usize)
            } else {
                Err(invalid(function, O::Padding))
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_builtins::{BILSTM_LAYER_CLASS, CONVOLUTION_1D_LAYER_CLASS, LSTM_LAYER_CLASS};

    fn convolution(padding: Option<Value>) -> ObjectInstance {
        let mut layer = ObjectInstance::new(CONVOLUTION_1D_LAYER_CLASS.owned());
        if let Some(padding) = padding {
            layer
                .replace_dl_property("Padding", padding)
                .expect("fixture property");
        }
        layer
    }

    fn admitted_padding(layer: &ObjectInstance) -> conv::Padding {
        let Controls::Convolution(options) = decode(layer, K::Convolution1D, "forward").unwrap()
        else {
            panic!("convolution controls expected")
        };
        options.padding
    }

    #[test]
    fn absent_and_explicit_zero_padding_use_valid_geometry() {
        assert_eq!(admitted_padding(&convolution(None)), conv::Padding::Valid);
        assert_eq!(
            admitted_padding(&convolution(Some(Value::Num(0.0)))),
            conv::Padding::Valid
        );
        assert_eq!(
            admitted_padding(&convolution(Some(Value::String("same".into())))),
            conv::Padding::Same
        );
    }

    #[test]
    fn convolution_text_modes_lower_without_changing_numeric_padding() {
        for mode in DeepLearningConvolutionPaddingMode::ALL {
            assert_eq!(
                admitted_padding(&convolution(Some(Value::String(
                    mode.canonical_name().to_ascii_uppercase().into()
                )))),
                conv::Padding::from(mode)
            );
        }
        assert_eq!(
            admitted_padding(&convolution(Some(Value::Num(2.0)))),
            conv::Padding::Explicit { left: 2, right: 2 }
        );
        for mode in DeepLearningConvolutionPaddingValueMode::ALL {
            let mut layer = convolution(None);
            layer
                .replace_dl_property(
                    O::PaddingValue.canonical_name(),
                    Value::String(mode.canonical_name().to_ascii_uppercase().into()),
                )
                .expect("fixture property");
            let Controls::Convolution(options) =
                decode(&layer, K::Convolution1D, "forward").expect("padding-value mode must lower")
            else {
                panic!("convolution controls expected")
            };
            assert_eq!(options.padding_value, conv::PaddingValue::from(mode));
        }
        let mut layer = convolution(None);
        layer
            .replace_dl_property(O::PaddingValue.canonical_name(), Value::Num(3.5))
            .expect("fixture property");
        let Controls::Convolution(options) =
            decode(&layer, K::Convolution1D, "forward").expect("numeric padding value must lower")
        else {
            panic!("convolution controls expected")
        };
        assert_eq!(options.padding_value, conv::PaddingValue::Constant(3.5));
        for option in [O::Padding, O::PaddingValue] {
            let mut layer = convolution(None);
            layer
                .replace_dl_property(option.canonical_name(), Value::String("invented".into()))
                .expect("fixture property");
            assert!(decode(&layer, K::Convolution1D, "forward").is_err());
        }
    }

    #[test]
    fn recurrent_modes_lower_for_both_layer_kinds() {
        for (kind, class) in [(K::Lstm, LSTM_LAYER_CLASS), (K::Bilstm, BILSTM_LAYER_CLASS)] {
            for mode in DeepLearningRecurrentOutputMode::ALL {
                let mut layer = ObjectInstance::new(class.owned());
                layer
                    .replace_dl_property("NumHiddenUnits", Value::Num(2.0))
                    .expect("fixture property");
                layer
                    .replace_dl_property(
                        O::OutputMode.canonical_name(),
                        Value::String(mode.canonical_name().to_ascii_uppercase().into()),
                    )
                    .expect("fixture property");
                let Controls::Recurrent(options) =
                    decode(&layer, kind, "forward").expect("output mode must lower")
                else {
                    panic!("recurrent controls expected")
                };
                assert_eq!(options.output_mode, mode);
                for activation in DeepLearningRecurrentStateActivation::ALL {
                    layer
                        .replace_dl_property(
                            O::StateActivationFunction.canonical_name(),
                            Value::String(activation.canonical_name().to_ascii_uppercase().into()),
                        )
                        .expect("fixture property");
                    let Controls::Recurrent(options) =
                        decode(&layer, kind, "forward").expect("state activation must lower")
                    else {
                        panic!("recurrent controls expected")
                    };
                    assert_eq!(options.state_activation, activation);
                }
                layer
                    .remove_dl_property(O::StateActivationFunction.canonical_name())
                    .expect("fixture property removal");
                for activation in DeepLearningRecurrentGateActivation::ALL {
                    layer
                        .replace_dl_property(
                            O::GateActivationFunction.canonical_name(),
                            Value::String(activation.canonical_name().to_ascii_uppercase().into()),
                        )
                        .expect("fixture property");
                    let Controls::Recurrent(options) =
                        decode(&layer, kind, "forward").expect("gate activation must lower")
                    else {
                        panic!("recurrent controls expected")
                    };
                    assert_eq!(options.gate_activation, activation);
                }
                layer
                    .remove_dl_property(O::GateActivationFunction.canonical_name())
                    .expect("fixture property removal");
                for option in [
                    O::OutputMode,
                    O::StateActivationFunction,
                    O::GateActivationFunction,
                ] {
                    layer
                        .replace_dl_property(
                            option.canonical_name(),
                            Value::String("invented".into()),
                        )
                        .expect("fixture property");
                    assert!(decode(&layer, kind, "forward").is_err());
                    layer
                        .remove_dl_property(option.canonical_name())
                        .expect("fixture property removal");
                }
            }
        }
    }
}

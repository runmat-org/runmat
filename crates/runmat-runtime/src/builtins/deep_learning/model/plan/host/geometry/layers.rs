//! Dispatch each admitted layer to its owning pure numerical geometry rule.

use runmat_builtins::{DeepLearningAxisLabel, DeepLearningLayerStructuralProperty as P};
use runmat_value::{NumericDType, ObjectInstance};

use super::{input::ChannelPolicy, resources::ResourceShapes};
use crate::builtins::deep_learning::model::{
    execution::host::{
        batch_norm, conv, dense, normalization, pooling, recurrent, softmax, spatial, Activation,
    },
    parameters::ParameterRole,
    plan::axes::AxisPlan,
    state::StateRole,
};
use crate::builtins::deep_learning::{deep_learning_error, numeric_vector};
use crate::BuiltinResult;

use super::super::controls::Controls;

fn fail(function: &'static str, detail: impl std::fmt::Display) -> crate::RuntimeError {
    deep_learning_error(function, format!("{function}: {detail}"))
}

pub(super) fn admit(
    layer: &ObjectInstance,
    index: usize,
    controls: Controls,
    axes: &AxisPlan,
    resources: &ResourceShapes,
    precision: NumericDType,
    channel_policy: ChannelPolicy,
    function: &'static str,
) -> BuiltinResult<AxisPlan> {
    match controls {
        Controls::ImageSplit if index == 0 => {
            use crate::builtins::deep_learning::model::execution::host::normalization::split::SplitPlan;
            SplitPlan::admit(axes, function).map(|plan| plan.output_axes().clone())
        }
        Controls::ImageSplit => Err(fail(function, "input layer must be first")),
        Controls::ConfiguredInput
        | Controls::ImageZeroCenter
        | Controls::ImageZscore
        | Controls::ImageRescale { .. }
            if index == 0 =>
        {
            Ok(axes.clone())
        }
        Controls::ConfiguredInput
        | Controls::ImageZeroCenter
        | Controls::ImageZscore
        | Controls::ImageRescale { .. } => Err(fail(function, "input layer must be first")),
        Controls::Input { min_length } => {
            if index != 0 {
                return Err(fail(function, "input layer must be first"));
            }
            let expected = numeric_vector(
                layer
                    .properties()
                    .get(P::InputSize.canonical_name())
                    .ok_or_else(|| fail(function, "input layer is missing InputSize"))?,
                function,
                P::InputSize.canonical_name(),
            )?;
            if expected.len() != 1 && expected.len() != 2 {
                return Err(fail(function, "input size must have one or two dimensions"));
            }
            let channels = match axes.axis_size(DeepLearningAxisLabel::Channel) {
                Some(channels) => channels,
                None if channel_policy.permits_missing_channel() => 1,
                None => {
                    return Err(fail(function, "input requires a channel axis"));
                }
            };
            if channels != *expected.last().expect("nonempty input size") {
                return Err(fail(
                    function,
                    "input channel extent differs from InputSize",
                ));
            }
            if let Some(spatial) = axes.axis_size(DeepLearningAxisLabel::Spatial) {
                if expected.len() != 2 || spatial != expected[0] {
                    return Err(fail(
                        function,
                        "input spatial extent differs from InputSize",
                    ));
                }
            }
            if let Some(time) = axes.axis_size(DeepLearningAxisLabel::Time) {
                if time < min_length {
                    return Err(fail(function, "sequence is shorter than MinLength"));
                }
            }
            Ok(axes.clone())
        }
        Controls::Dense(bias) => dense::admit(
            axes,
            resources.parameter_shape(index, ParameterRole::Weights, function)?,
            bias.has_bias()
                .then(|| resources.parameter_shape(index, ParameterRole::Bias, function))
                .transpose()?,
        )
        .map_err(|error| fail(function, error)),
        Controls::Convolution(options) => conv::admit(
            axes,
            resources.parameter_shape(index, ParameterRole::Weights, function)?,
            resources.parameter_shape(index, ParameterRole::Bias, function)?,
            precision,
            options,
        )
        .map_err(|error| fail(function, error)),
        Controls::SpatialConvolution(spec) => conv::spatial::admit(
            axes,
            resources.parameter_shape(index, ParameterRole::Weights, function)?,
            spec.has_bias
                .then(|| resources.parameter_shape(index, ParameterRole::Bias, function))
                .transpose()?,
            spec,
        )
        .map_err(|error| fail(function, error)),
        Controls::SpatialPooling(spec) => spec.admit(axes).map_err(|error| fail(function, error)),
        Controls::FlattenImage(_) => {
            spatial::admit_flatten(axes).map_err(|error| fail(function, error))
        }
        Controls::Recurrent(options) => recurrent::admit(
            axes,
            recurrent::RecurrentParameterShapes {
                input_weights: resources.parameter_shape(
                    index,
                    ParameterRole::InputWeights,
                    function,
                )?,
                recurrent_weights: resources.parameter_shape(
                    index,
                    ParameterRole::RecurrentWeights,
                    function,
                )?,
                bias: resources.parameter_shape(index, ParameterRole::Bias, function)?,
                initial_hidden: resources.state_shape(index, StateRole::HiddenState),
                initial_cell: resources.state_shape(index, StateRole::CellState),
            },
            precision,
            options,
        )
        .map_err(|error| fail(function, error)),
        Controls::Normalization(options) => normalization::admit(
            axes,
            resources.parameter_shape(index, ParameterRole::Scale, function)?,
            resources.parameter_shape(index, ParameterRole::Offset, function)?,
            precision,
            options,
        )
        .map_err(|error| fail(function, error)),
        Controls::BatchNormalization { .. } => batch_norm::admit(
            axes,
            [
                resources.parameter_shape(index, ParameterRole::Scale, function)?,
                resources.parameter_shape(index, ParameterRole::Offset, function)?,
            ],
            precision,
        )
        .map_err(|error| fail(function, error)),
        Controls::Prelu => crate::builtins::deep_learning::model::execution::host::prelu::admit(
            axes,
            resources.parameter_shape(index, ParameterRole::Alpha, function)?,
            precision,
        )
        .map_err(|error| fail(function, error)),
        Controls::Pooling => pooling::admit(axes).map_err(|error| fail(function, error)),
        Controls::Relu => {
            Activation::Relu
                .admit(precision)
                .map_err(|error| fail(function, error))?;
            Ok(axes.clone())
        }
        Controls::Elu { alpha } => {
            Activation::Elu { alpha }
                .admit(precision)
                .map_err(|error| fail(function, error))?;
            Ok(axes.clone())
        }
        Controls::Gelu { approximation } => {
            Activation::Gelu { approximation }
                .admit(precision)
                .map_err(|error| fail(function, error))?;
            Ok(axes.clone())
        }
        Controls::ElementwiseAffine { .. } => {
            let offset = layer
                .properties()
                .get("Offset")
                .ok_or_else(|| fail(function, "Elementwise Affine layer is missing Offset"))?;
            let shape = crate::builtins::deep_learning::model::parameters::numeric_payload_shape(
                offset, "Offset", function,
            )?;
            crate::builtins::deep_learning::model::execution::host::affine::admit(
                axes, shape, precision,
            )
            .map_err(|error| fail(function, error))
        }
        Controls::Softmax => {
            softmax::admit(axes, precision).map_err(|error| fail(function, error))?;
            Ok(axes.clone())
        }
        Controls::Dropout { .. }
        | Controls::Output
        | Controls::Addition(_)
        | Controls::DepthConcatenation => Ok(axes.clone()),
    }
}

use runmat_value::{ComplexTensor, Tensor};

use crate::builtins::deep_learning::model::plan::axes::AxisPlan;
use crate::builtins::deep_learning::model::state::StateUpdate;

use super::super::{
    activation, conv, dense, normalization, pooling, recurrent, softmax, spatial::ImageFlattenOrder,
};

#[derive(Clone)]
pub(in crate::builtins::deep_learning) enum HostValue {
    Real(Tensor),
    Complex(ComplexTensor),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::builtins::deep_learning) enum AdditionAccumulator {
    FirstInput,
    PositiveZero,
}

impl AdditionAccumulator {
    pub const POSITIVE_ZERO: &str = "positive-zero";
}

pub(in crate::builtins::deep_learning) enum HostStep<'a> {
    Input,
    Addition(AdditionAccumulator),
    DepthConcatenation,
    FullyConnected {
        weights: &'a Tensor,
        bias: Option<&'a Tensor>,
        bias_mode: dense::BiasMode,
    },
    Relu,
    Elu {
        alpha: f64,
    },
    Gelu {
        approximation: runmat_builtins::DeepLearningGeluApproximation,
    },
    Softmax,
    /// `Scale .* x + Offset` (an imported ONNX Elementwise Affine layer).
    ElementwiseAffine {
        scale: f64,
        offset: &'a Tensor,
    },
    Dropout {
        probability: f64,
    },
    Convolution1d {
        weights: &'a Tensor,
        bias: &'a Tensor,
        options: conv::ConvOptions,
    },
    Convolution2d {
        weights: &'a Tensor,
        bias: Option<&'a Tensor>,
        spec: conv::spatial::Spec,
    },
    Pooling2d(pooling::spatial::Spec),
    FlattenImage(ImageFlattenOrder),
    LayerNormalization {
        scale: &'a Tensor,
        offset: &'a Tensor,
        options: normalization::NormalizationOptions,
    },
    BatchNormalization {
        channels: super::super::batch_norm::Channels<'a>,
        epsilon: f64,
        /// Normalize with the mini-batch statistics (`forward`) even when
        /// no reverse pass is recorded.
        training: bool,
        /// MeanDecay and VarianceDecay of the returned running statistics.
        decay: [f64; 2],
    },
    Prelu {
        alpha: &'a Tensor,
    },
    GlobalAveragePooling1d,
    Recurrent {
        input_weights: &'a Tensor,
        recurrent_weights: &'a Tensor,
        bias: &'a Tensor,
        initial_hidden: Option<&'a Tensor>,
        initial_cell: Option<&'a Tensor>,
        hidden_source: Option<usize>,
        options: recurrent::RecurrentOptions,
    },
    ClassificationOutput,
    RegressionOutput,
}

pub(in crate::builtins::deep_learning) struct HostExecutionResult {
    pub value: HostValue,
    pub axes: AxisPlan,
    pub trace: Option<HostTrace>,
    pub next_state: Vec<StateUpdate>,
    /// Extra results of a multi-output DAG (layer index, value, axes), in
    /// layer order; the last layer's result is `value`.
    pub sinks: Vec<(usize, HostValue, AxisPlan)>,
}

pub(in crate::builtins::deep_learning) struct HostTrace {
    pub(super) records: Vec<StepRecord>,
    pub(super) output_axes: AxisPlan,
    pub(super) input_adjoint: Option<InputAdjoint>,
}

pub(in crate::builtins::deep_learning) enum InputAdjoint {
    Scale(normalization::center::ScaleAdjoint),
    Split(normalization::split::SplitAdjoint),
}

impl HostTrace {
    pub(in crate::builtins::deep_learning) fn output_axes(&self) -> &AxisPlan {
        &self.output_axes
    }

    /// The mini-batch statistics of each batch normalization step of a
    /// training pass: (step index, mean, variance).
    pub(in crate::builtins::deep_learning) fn batch_statistics(
        &self,
    ) -> Vec<(usize, Vec<f64>, Vec<f64>)> {
        self.records
            .iter()
            .filter_map(|record| match &record.cache {
                StepCache::BatchStatistics(stats) => Some((
                    record.step_index,
                    stats.mean.clone(),
                    stats.variance.clone(),
                )),
                _ => None,
            })
            .collect()
    }

    pub(in crate::builtins::deep_learning) fn bind_input_adjoint(&mut self, adjoint: InputAdjoint) {
        self.input_adjoint = Some(adjoint);
    }
}

pub(super) struct StepRecord {
    pub step_index: usize,
    pub step: PinnedStep,
    pub input: HostValue,
    pub input_axes: AxisPlan,
    pub output_axes: AxisPlan,
    pub cache: StepCache,
    /// DAG traces: the producer step of each input, in port order. Chain
    /// traces leave it empty and feed each record from the one before.
    pub sources: Vec<usize>,
}

/// Arc/CoW-backed immutable forward parameter snapshot. This is a tape
/// lifetime pin, not a second mutable network parameter authority.
pub(super) enum PinnedStep {
    FullyConnected {
        weights: Tensor,
        bias: Option<Tensor>,
    },
    Relu,
    Elu {
        alpha: f64,
    },
    Gelu {
        approximation: runmat_builtins::DeepLearningGeluApproximation,
    },
    Softmax,
    ElementwiseAffine {
        scale: f64,
    },
    Dropout,
    Convolution1d {
        weights: Tensor,
        bias: Tensor,
        options: conv::ConvOptions,
    },
    LayerNormalization {
        scale: Tensor,
        offset: Tensor,
        options: normalization::NormalizationOptions,
    },
    GlobalAveragePooling1d,
    Convolution2d {
        weights: Tensor,
        bias: Option<Tensor>,
        spec: conv::spatial::Spec,
    },
    Pooling2d(pooling::spatial::Spec),
    FlattenImage(ImageFlattenOrder),
    BatchNormalization {
        scale: Tensor,
        offset: Tensor,
        epsilon: f64,
    },
    Prelu {
        alpha: Tensor,
    },
    /// DAG traces only: steps that pass their input through (input and
    /// output layers, zero dropout).
    Identity,
    /// DAG traces only: elementwise sum of every input.
    Addition,
    /// DAG traces only: channel concatenation; the axes of each input.
    DepthConcatenation(Vec<AxisPlan>),
    Recurrent {
        input_weights: Tensor,
        recurrent_weights: Tensor,
        bias: Tensor,
        initial_hidden: Option<Tensor>,
        initial_cell: Option<Tensor>,
        hidden_source: Option<usize>,
        options: recurrent::RecurrentOptions,
    },
}

impl PinnedStep {
    pub fn capture(step: &HostStep<'_>, connected_hidden: Option<&Tensor>) -> Option<Self> {
        Some(match step {
            HostStep::Input
            | HostStep::Addition(_)
            | HostStep::DepthConcatenation
            | HostStep::ClassificationOutput
            | HostStep::RegressionOutput => return None,
            HostStep::Convolution2d {
                weights,
                bias,
                spec,
            } => Self::Convolution2d {
                weights: (**weights).clone(),
                bias: bias.cloned(),
                spec: *spec,
            },
            HostStep::Pooling2d(spec) => Self::Pooling2d(*spec),
            HostStep::FlattenImage(order) => Self::FlattenImage(*order),
            HostStep::BatchNormalization {
                channels, epsilon, ..
            } => Self::BatchNormalization {
                scale: channels.scale.clone(),
                offset: channels.offset.clone(),
                epsilon: *epsilon,
            },
            HostStep::Prelu { alpha } => Self::Prelu {
                alpha: (**alpha).clone(),
            },
            HostStep::FullyConnected { weights, bias, .. } => Self::FullyConnected {
                weights: (**weights).clone(),
                bias: bias.cloned(),
            },
            HostStep::Relu => Self::Relu,
            HostStep::Elu { alpha } => Self::Elu { alpha: *alpha },
            HostStep::Gelu { approximation } => Self::Gelu {
                approximation: *approximation,
            },
            HostStep::Softmax => Self::Softmax,
            HostStep::ElementwiseAffine { scale, .. } => Self::ElementwiseAffine { scale: *scale },
            HostStep::Dropout { .. } => Self::Dropout,
            HostStep::Convolution1d {
                weights,
                bias,
                options,
            } => Self::Convolution1d {
                weights: (**weights).clone(),
                bias: (**bias).clone(),
                options: *options,
            },
            HostStep::LayerNormalization {
                scale,
                offset,
                options,
            } => Self::LayerNormalization {
                scale: (**scale).clone(),
                offset: (**offset).clone(),
                options: *options,
            },
            HostStep::GlobalAveragePooling1d => Self::GlobalAveragePooling1d,
            HostStep::Recurrent {
                input_weights,
                recurrent_weights,
                bias,
                initial_hidden,
                initial_cell,
                hidden_source,
                options,
            } => Self::Recurrent {
                input_weights: (**input_weights).clone(),
                recurrent_weights: (**recurrent_weights).clone(),
                bias: (**bias).clone(),
                initial_hidden: connected_hidden.or(*initial_hidden).cloned(),
                initial_cell: initial_cell.map(|tensor| (*tensor).clone()),
                hidden_source: *hidden_source,
                options: *options,
            },
        })
    }
}

pub(super) enum StepCache {
    None,
    Softmax(Tensor),
    Dropout(super::super::dropout::DropoutMask),
    Normalization(normalization::NormalizationStats),
    Recurrent(recurrent::RecurrentBackwardCache),
    BatchStatistics(super::super::spatial_backward::BatchStatistics),
}

#[derive(Debug)]
pub(in crate::builtins::deep_learning) enum HostError {
    Invalid(&'static str),
    TraceMismatch,
    Dense(dense::DenseError),
    Activation(activation::ActivationError),
    Softmax(softmax::SoftmaxError),
    Convolution(conv::ConvError),
    Normalization(normalization::NormalizationError),
    Pooling(pooling::PoolError),
    SpatialPooling(pooling::spatial::Error),
    Recurrent(recurrent::RecurrentError),
    Random(crate::RuntimeError),
    ImageNormalization(crate::RuntimeError),
    Storage(String),
}

impl std::fmt::Display for HostError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::TraceMismatch => {
                f.write_str("host network reverse trace differs from admitted forward execution")
            }
            Self::Dense(error) => error.fmt(f),
            Self::Activation(error) => error.fmt(f),
            Self::Softmax(error) => error.fmt(f),
            Self::Convolution(error) => error.fmt(f),
            Self::Normalization(error) => error.fmt(f),
            Self::Pooling(error) => error.fmt(f),
            Self::SpatialPooling(error) => error.fmt(f),
            Self::Recurrent(error) => error.fmt(f),
            Self::Random(error) => error.fmt(f),
            Self::ImageNormalization(error) => error.fmt(f),
            Self::Storage(error) => f.write_str(error),
        }
    }
}
impl std::error::Error for HostError {}

impl From<dense::DenseError> for HostError {
    fn from(error: dense::DenseError) -> Self {
        Self::Dense(error)
    }
}
impl From<activation::ActivationError> for HostError {
    fn from(error: activation::ActivationError) -> Self {
        Self::Activation(error)
    }
}
impl From<softmax::SoftmaxError> for HostError {
    fn from(error: softmax::SoftmaxError) -> Self {
        Self::Softmax(error)
    }
}
impl From<conv::ConvError> for HostError {
    fn from(error: conv::ConvError) -> Self {
        Self::Convolution(error)
    }
}
impl From<normalization::NormalizationError> for HostError {
    fn from(error: normalization::NormalizationError) -> Self {
        Self::Normalization(error)
    }
}
impl From<pooling::PoolError> for HostError {
    fn from(error: pooling::PoolError) -> Self {
        Self::Pooling(error)
    }
}
impl From<recurrent::RecurrentError> for HostError {
    fn from(error: recurrent::RecurrentError) -> Self {
        Self::Recurrent(error)
    }
}

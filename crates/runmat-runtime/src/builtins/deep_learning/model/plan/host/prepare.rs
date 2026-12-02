//! Selective host materialization after complete descriptor admission.

use std::collections::HashMap;

use runmat_accelerate_api::handle_is_explicit;
use runmat_value::{Tensor, Value};

use super::controls::Controls;
use super::geometry::{HostNetworkPlan, InputPayloadKind, TrainingGeometry};
use crate::builtins::deep_learning::model::plan::axes::AxisPlan;
use crate::builtins::deep_learning::model::{
    execution::host::{
        network::{self, HostError, HostExecutionResult, HostStep, HostValue, InputAdjoint},
        normalization::split::SplitPlan,
    },
    parameters::{ParameterKey, ParameterRole},
    precision::project_owned,
    state::StateRole,
};
use crate::builtins::deep_learning::{deep_learning_error, DLARRAY_CLASS};
use crate::BuiltinResult;

pub(in crate::builtins::deep_learning) struct PreparedHostNetwork<'a> {
    plan: HostNetworkPlan<'a>,
    parameters: HashMap<(usize, ParameterRole), PreparedParameter>,
    state: HashMap<(usize, StateRole), Tensor>,
    batch_statistics: HashMap<usize, (Tensor, Tensor)>,
    affine_offsets: HashMap<usize, Tensor>,
}

struct PreparedParameter {
    key: ParameterKey,
    execution: Tensor,
    native_source: Option<Tensor>,
}

#[derive(Clone, Copy)]
enum ParameterPreparation {
    ExecutionOnly,
    RetainNativeSource,
}

fn fail(function: &'static str, detail: impl std::fmt::Display) -> crate::RuntimeError {
    deep_learning_error(function, format!("{function}: {detail}"))
}

fn data(value: &Value) -> &Value {
    match value {
        Value::Object(object) if object.class_name().is(DLARRAY_CLASS) => object
            .properties()
            .get(runmat_builtins::DLARRAY_DATA_PROPERTY)
            .unwrap_or(value),
        _ => value,
    }
}

impl TrainingGeometry {
    /// Fit sees exactly the same real predictor values as later minibatches,
    /// even when the input requires canonical host materialization or casting.
    pub(in crate::builtins::deep_learning) async fn prepare_input(
        &self,
        input: &Value,
        function: &'static str,
    ) -> BuiltinResult<HostValue> {
        prepare_input(
            input,
            &self.input_axes,
            self.precision,
            self.input_payload_kind,
            function,
        )
        .await
    }
}

async fn host_tensor(value: &Value, function: &'static str) -> BuiltinResult<Tensor> {
    let data = data(value);
    let prepared = match data {
        Value::GpuTensor(handle) => {
            if handle_is_explicit(handle) {
                return Err(fail(
                    function,
                    "explicit gpuArray input cannot be gathered by host network execution",
                ));
            }
            crate::gather_if_needed_async(data).await?
        }
        _ => data.clone(),
    };
    crate::builtins::common::tensor::value_into_tensor_for(function, prepared)
        .map_err(|error| fail(function, error))
}

impl<'a> HostNetworkPlan<'a> {
    /// Input-only preparation does not touch the network's Learnables. A
    /// supervised caller can prepare its full predictor once, then prepare
    /// parameters only for the minibatch that actually executes.
    pub(in crate::builtins::deep_learning) async fn prepare_input(
        &self,
        input: &Value,
    ) -> BuiltinResult<HostValue> {
        prepare_input(
            input,
            &self.input_axes,
            self.precision,
            self.input_payload_kind,
            self.function,
        )
        .await
    }

    pub(in crate::builtins::deep_learning) async fn prepare(
        self,
    ) -> BuiltinResult<PreparedHostNetwork<'a>> {
        self.prepare_parameters(ParameterPreparation::ExecutionOnly)
            .await
    }

    pub(in crate::builtins::deep_learning) async fn prepare_for_training(
        self,
    ) -> BuiltinResult<PreparedHostNetwork<'a>> {
        self.prepare_parameters(ParameterPreparation::RetainNativeSource)
            .await
    }

    async fn prepare_parameters(
        self,
        retention: ParameterPreparation,
    ) -> BuiltinResult<PreparedHostNetwork<'a>> {
        let mut parameters = HashMap::with_capacity(self.parameters.len());
        for row in &self.parameters {
            let value = row
                .value
                .ok_or_else(|| fail(self.function, "network has an uninitialized parameter"))?;
            let original = host_tensor(value, self.function).await?;
            let native_source = match retention {
                ParameterPreparation::ExecutionOnly => None,
                ParameterPreparation::RetainNativeSource => Some(original.clone()),
            };
            let execution = project_owned(original, self.precision, self.function)?;
            parameters.insert(
                (row.key.layer_index, row.key.role),
                PreparedParameter {
                    key: row.key.clone(),
                    execution,
                    native_source,
                },
            );
        }
        let mut state = HashMap::with_capacity(self.state.len());
        for row in &self.state {
            let prepared = project_owned(
                host_tensor(row.value, self.function).await?,
                self.precision,
                self.function,
            )?;
            state.insert((row.key.layer_index, row.key.role), prepared);
        }
        for &(index, value) in &self.hidden_inputs {
            let prepared = project_owned(
                host_tensor(value, self.function).await?,
                self.precision,
                self.function,
            )?;
            state.insert((index, StateRole::HiddenState), prepared);
        }
        let mut batch_statistics = HashMap::with_capacity(self.batch_statistics.len());
        for &(index, mean, variance) in &self.batch_statistics {
            let mean = project_owned(
                host_tensor(mean, self.function).await?,
                self.precision,
                self.function,
            )?;
            let variance = project_owned(
                host_tensor(variance, self.function).await?,
                self.precision,
                self.function,
            )?;
            batch_statistics.insert(index, (mean, variance));
        }
        let mut affine_offsets = HashMap::with_capacity(self.affine_offsets.len());
        for &(index, offset) in &self.affine_offsets {
            let offset = project_owned(
                host_tensor(offset, self.function).await?,
                self.precision,
                self.function,
            )?;
            affine_offsets.insert(index, offset);
        }
        Ok(PreparedHostNetwork {
            plan: self,
            parameters,
            state,
            batch_statistics,
            affine_offsets,
        })
    }
}

impl PreparedHostNetwork<'_> {
    pub(in crate::builtins::deep_learning) async fn prepare_input(
        &self,
        input: &Value,
    ) -> BuiltinResult<HostValue> {
        self.plan.prepare_input(input).await
    }

    /// Borrowed execution snapshot, keyed by canonical roles. Cloning a
    /// Tensor here pins its Arc/CoW payload; it does not create a persistent
    /// second parameter store or redownload a resident value.
    pub(in crate::builtins::deep_learning) fn original_parameters(
        &self,
    ) -> Vec<(ParameterKey, Tensor)> {
        self.plan
            .parameters
            .iter()
            .map(|row| {
                let parameter = self
                    .parameters
                    .get(&(row.key.layer_index, row.key.role))
                    .expect("prepared every admitted parameter");
                let tensor = parameter
                    .native_source
                    .as_ref()
                    .expect("training preparation retains native source")
                    .clone();
                (parameter.key.clone(), tensor)
            })
            .collect()
    }

    fn parameter(&self, index: usize, role: ParameterRole) -> &Tensor {
        self.parameters
            .get(&(index, role))
            .map(|parameter| &parameter.execution)
            .expect("pure plan admitted every consumed parameter")
    }

    fn steps(&self) -> Vec<HostStep<'_>> {
        self.plan
            .steps
            .iter()
            .map(|descriptor| {
                let index = descriptor.index;
                match descriptor.controls {
                    Controls::Input { .. }
                    | Controls::ConfiguredInput
                    | Controls::ImageSplit
                    | Controls::ImageZeroCenter
                    | Controls::ImageZscore
                    | Controls::ImageRescale { .. } => HostStep::Input,
                    Controls::Dense(bias_mode) => HostStep::FullyConnected {
                        weights: self.parameter(index, ParameterRole::Weights),
                        bias: bias_mode
                            .has_bias()
                            .then(|| self.parameter(index, ParameterRole::Bias)),
                        bias_mode,
                    },
                    Controls::Addition(accumulator) => HostStep::Addition(accumulator),
                    Controls::DepthConcatenation => HostStep::DepthConcatenation,
                    Controls::Convolution(options) => HostStep::Convolution1d {
                        weights: self.parameter(index, ParameterRole::Weights),
                        bias: self.parameter(index, ParameterRole::Bias),
                        options,
                    },
                    Controls::SpatialConvolution(spec) => HostStep::Convolution2d {
                        weights: self.parameter(index, ParameterRole::Weights),
                        bias: spec
                            .has_bias
                            .then(|| self.parameter(index, ParameterRole::Bias)),
                        spec,
                    },
                    Controls::SpatialPooling(spec) => HostStep::Pooling2d(spec),
                    Controls::FlattenImage(order) => HostStep::FlattenImage(order),
                    Controls::Recurrent(options) => HostStep::Recurrent {
                        input_weights: self.parameter(index, ParameterRole::InputWeights),
                        recurrent_weights: self.parameter(index, ParameterRole::RecurrentWeights),
                        bias: self.parameter(index, ParameterRole::Bias),
                        initial_hidden: self.state.get(&(index, StateRole::HiddenState)),
                        initial_cell: self.state.get(&(index, StateRole::CellState)),
                        hidden_source: descriptor.hidden_source,
                        options,
                    },
                    Controls::Normalization(options) => HostStep::LayerNormalization {
                        scale: self.parameter(index, ParameterRole::Scale),
                        offset: self.parameter(index, ParameterRole::Offset),
                        options,
                    },
                    Controls::BatchNormalization {
                        epsilon,
                        training,
                        mean_decay,
                        variance_decay,
                    } => {
                        let (mean, variance) = self
                            .batch_statistics
                            .get(&index)
                            .expect("plan admitted every batch normalization statistic");
                        HostStep::BatchNormalization {
                            channels: crate::builtins::deep_learning::model::execution::host::batch_norm::Channels {
                                scale: self.parameter(index, ParameterRole::Scale),
                                offset: self.parameter(index, ParameterRole::Offset),
                                mean,
                                variance,
                            },
                            epsilon,
                            training,
                            decay: [mean_decay, variance_decay],
                        }
                    }
                    Controls::Pooling => HostStep::GlobalAveragePooling1d,
                    Controls::Relu => HostStep::Relu,
                    Controls::Prelu => HostStep::Prelu {
                        alpha: self.parameter(index, ParameterRole::Alpha),
                    },
                    Controls::Elu { alpha } => HostStep::Elu { alpha },
                    Controls::Gelu { approximation } => HostStep::Gelu { approximation },
                    Controls::Softmax => HostStep::Softmax,
                    Controls::ElementwiseAffine { scale } => HostStep::ElementwiseAffine {
                        scale,
                        offset: self
                            .affine_offsets
                            .get(&index)
                            .expect("plan admitted every Elementwise Affine offset"),
                    },
                    Controls::Dropout {
                        probability,
                        training,
                    } => HostStep::Dropout {
                        probability: if training { probability } else { 0.0 },
                    },
                    Controls::Output => match descriptor.kind {
                        runmat_builtins::DeepLearningLayerKind::ClassificationOutput => {
                            HostStep::ClassificationOutput
                        }
                        _ => HostStep::RegressionOutput,
                    },
                }
            })
            .collect()
    }

    pub(in crate::builtins::deep_learning) async fn execute(
        &self,
        input: HostValue,
        capture: bool,
        runtime: Option<&crate::context::RuntimeContext>,
    ) -> BuiltinResult<HostExecutionResult> {
        if capture {
            self.plan.require_adjoint()?;
        }
        // Normalize the admitted input exactly once per execution, including each
        // minibatch. Downstream tape inputs pin the normalized predictor.
        let mut input_adjoint = None;
        let mut execution_axes = &self.plan.input_axes;
        let input = if let Some(normalization) = self.plan.image_normalization {
            let (shape, dtype, complex) = match &input {
                HostValue::Real(tensor) => (tensor.shape(), tensor.numeric_dtype(), false),
                HostValue::Complex(tensor) => (tensor.shape(), tensor.numeric_dtype(), true),
            };
            if shape != self.plan.input_axes.shape() || dtype != self.plan.precision {
                return Err(fail(
                    self.plan.function,
                    "image payload differs from its admitted geometry or precision",
                ));
            }
            if capture {
                input_adjoint = normalization
                    .adjoint(&self.plan.input_axes, dtype, complex)
                    .map(InputAdjoint::Scale);
            }
            normalization
                .apply(input, runtime, self.plan.function)
                .await?
        } else if let Some(axes) = self.plan.split_output_axes() {
            let split = SplitPlan::admit(&self.plan.input_axes, self.plan.function)?;
            if split.output_axes() != axes {
                return Err(fail(
                    self.plan.function,
                    "split image axes differ from admitted output",
                ));
            }
            execution_axes = axes;
            if capture {
                input_adjoint = Some(InputAdjoint::Split(
                    split.adjoint(self.plan.precision, matches!(input, HostValue::Complex(_))),
                ));
            }
            split.forward(input, runtime, self.plan.function).await?
        } else {
            input
        };
        let mut random = if self.plan.has_training_dropout() {
            Some(crate::builtins::common::random::acquire_turn(runtime, self.plan.function).await?)
        } else {
            None
        };
        let mut result = network::execute_routed(
            &self.steps(),
            input,
            execution_axes.clone(),
            self.plan.dag.as_ref(),
            capture,
            random.as_mut(),
            self.plan.function,
        )
        .map_err(|error| match error {
            HostError::Random(error) => error,
            other => fail(self.plan.function, other),
        })?;
        if let (Some(adjoint), Some(trace)) = (input_adjoint, &mut result.trace) {
            trace.bind_input_adjoint(adjoint);
        }
        if result.axes != self.plan.output_axes {
            return Err(fail(
                self.plan.function,
                "executed output geometry differs from admitted plan",
            ));
        }
        Ok(result)
    }
}

async fn prepare_input(
    input: &Value,
    axes: &AxisPlan,
    precision: runmat_value::NumericDType,
    payload_kind: InputPayloadKind,
    function: &'static str,
) -> BuiltinResult<HostValue> {
    if payload_kind == InputPayloadKind::Complex {
        let tensor = match data(input) {
            // A tensor clone pins its host allocation without copying or demoting it.
            Value::ComplexTensor(tensor) => tensor.clone(),
            Value::Complex(re, im) => {
                runmat_value::ComplexTensor::new(vec![(*re, *im)], vec![1, 1])
                    .map_err(|error| fail(function, error))?
            }
            _ => {
                return Err(fail(
                    function,
                    "prepared input differs from admitted complex payload",
                ));
            }
        };
        if tensor.shape() != axes.shape()
            || tensor.numeric_dtype() != precision
            || tensor.len() != axes.element_count()
        {
            return Err(fail(
                function,
                "prepared complex input differs from admitted shape or precision",
            ));
        }
        return Ok(HostValue::Complex(tensor));
    }
    let tensor = project_owned(host_tensor(input, function).await?, precision, function)?;
    if tensor.shape() != axes.shape() {
        return Err(fail(
            function,
            "prepared input shape differs from admitted input",
        ));
    }
    Ok(HostValue::Real(tensor))
}

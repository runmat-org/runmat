use crate::builtins::deep_learning::model::plan::axes::AxisPlan;
use crate::builtins::deep_learning::model::topology::HostDag;
use runmat_value::Tensor;

use super::super::{
    activation, conv, dense, dropout, normalization, pooling, recurrent, softmax, spatial,
};
use super::types::{
    AdditionAccumulator, HostError, HostExecutionResult, HostStep, HostTrace, HostValue,
    PinnedStep, StepCache, StepRecord,
};
use crate::builtins::common::random::RandomTurn;
use crate::builtins::deep_learning::model::state::{StateRole, StateUpdate};

/// Execute a previously admitted network. Only CPU-owned tensors may reach
/// this entrypoint; the public wrapper handles device provenance and routing.
#[cfg(test)]
pub(super) fn execute(
    steps: &[HostStep<'_>],
    input: HostValue,
    input_axes: AxisPlan,
    capture: bool,
    random: Option<&mut RandomTurn>,
    function: &'static str,
) -> Result<HostExecutionResult, HostError> {
    execute_routed(steps, input, input_axes, None, capture, random, function)
}

pub(in crate::builtins::deep_learning) fn execute_routed(
    steps: &[HostStep<'_>],
    input: HostValue,
    input_axes: AxisPlan,
    dag: Option<&HostDag>,
    capture: bool,
    mut random: Option<&mut RandomTurn>,
    function: &'static str,
) -> Result<HostExecutionResult, HostError> {
    if !matches_payload_axes(&input, &input_axes) {
        return Err(HostError::Invalid(
            "host input payload does not match its admitted axes",
        ));
    }
    let mut value = input;
    let mut axes = input_axes;
    let mut records = Vec::new();
    let mut next_state: Vec<StateUpdate> = Vec::new();
    let mut live = dag.map(LiveStages::new);
    for (step_index, step) in steps.iter().enumerate() {
        if let Some(live) = live.as_mut().filter(|_| step_index > 0) {
            let sources = &dag.expect("routed live stages").inputs[step_index];
            let Some((&first, remaining)) = sources.split_first() else {
                return Err(HostError::Invalid(
                    "DAG execution is missing an admitted producer",
                ));
            };
            (value, axes) = live.consume(first)?;
            if let HostStep::Addition(accumulator) = step {
                let mut inputs = Vec::with_capacity(sources.len());
                inputs.push(value);
                for &source in remaining {
                    let (input, input_axes) = live.consume(source)?;
                    if input_axes != axes {
                        return Err(HostError::Invalid(
                            "DAG addition input axes changed after admission",
                        ));
                    }
                    inputs.push(input);
                }
                value = addition(&inputs, &axes, *accumulator)?;
                live.record(step_index, &value, &axes);
                if capture {
                    records.push(StepRecord {
                        step_index,
                        step: PinnedStep::Addition,
                        input: value.clone(),
                        input_axes: axes.clone(),
                        output_axes: axes.clone(),
                        cache: StepCache::None,
                        sources: sources.clone(),
                    });
                }
                continue;
            }
            if let HostStep::DepthConcatenation = step {
                let mut inputs = Vec::with_capacity(sources.len());
                inputs.push((value, axes));
                for &source in remaining {
                    inputs.push(live.consume(source)?);
                }
                let input_axes: Vec<AxisPlan> =
                    inputs.iter().map(|(_, axes)| axes.clone()).collect();
                (value, axes) = depth_concatenation(&inputs)?;
                live.record(step_index, &value, &axes);
                if capture {
                    records.push(StepRecord {
                        step_index,
                        step: PinnedStep::DepthConcatenation(input_axes),
                        input: value.clone(),
                        input_axes: axes.clone(),
                        output_axes: axes.clone(),
                        cache: StepCache::None,
                        sources: sources.clone(),
                    });
                }
                continue;
            }
        }
        if matches!(
            step,
            HostStep::Input | HostStep::ClassificationOutput | HostStep::RegressionOutput
        ) || matches!(step, HostStep::Dropout { probability } if *probability == 0.0)
        {
            if let Some(live) = &mut live {
                live.record(step_index, &value, &axes);
                if capture {
                    records.push(StepRecord {
                        step_index,
                        step: PinnedStep::Identity,
                        input: value.clone(),
                        input_axes: axes.clone(),
                        output_axes: axes.clone(),
                        cache: StepCache::None,
                        sources: dag_sources(dag, step_index),
                    });
                }
            }
            continue;
        }
        let connected_hidden = match step {
            HostStep::Recurrent {
                hidden_source: Some(source),
                ..
            } => Some(
                &next_state
                    .iter()
                    .find(|state| {
                        state.layer_index == *source && state.role == StateRole::HiddenState
                    })
                    .ok_or(HostError::Invalid(
                        "connected GRU hidden output was not produced",
                    ))?
                    .value,
            ),
            _ => None,
        };
        let (output, output_axes, cache, state) = apply(
            step,
            connected_hidden,
            &value,
            &axes,
            capture,
            random.as_deref_mut(),
            function,
        )?;
        if capture {
            records.push(StepRecord {
                step_index,
                step: PinnedStep::capture(step, connected_hidden)
                    .expect("numerical step is not identity"),
                input: value,
                input_axes: axes,
                output_axes: output_axes.clone(),
                cache,
                sources: dag_sources(dag, step_index),
            });
        }
        next_state.extend(state.into_iter().map(|(role, value)| StateUpdate {
            layer_index: step_index,
            role,
            value,
        }));
        value = output;
        axes = output_axes;
        if let Some(live) = &mut live {
            live.record(step_index, &value, &axes);
        }
    }
    let sinks = live.map(|live| live.sinks).unwrap_or_default();
    Ok(HostExecutionResult {
        sinks,
        value,
        axes: axes.clone(),
        trace: capture.then_some(HostTrace {
            records,
            output_axes: axes,
            input_adjoint: None,
        }),
        next_state,
    })
}

/// The producers of a DAG step (none for the input step or a chain).
fn dag_sources(dag: Option<&HostDag>, step_index: usize) -> Vec<usize> {
    match dag {
        Some(dag) if step_index > 0 => dag.inputs[step_index].clone(),
        _ => Vec::new(),
    }
}

struct LiveStages {
    values: Vec<Option<(HostValue, AxisPlan)>>,
    remaining: Vec<usize>,
    outputs: Vec<usize>,
    sinks: Vec<(usize, HostValue, AxisPlan)>,
}

impl LiveStages {
    fn new(dag: &HostDag) -> Self {
        Self {
            values: vec![None; dag.users.len()],
            remaining: dag.users.clone(),
            outputs: dag.outputs.clone(),
            sinks: Vec::new(),
        }
    }

    fn record(&mut self, step: usize, value: &HostValue, axes: &AxisPlan) {
        if self.remaining[step] != 0 {
            self.values[step] = Some((value.clone(), axes.clone()));
        } else if self.outputs.contains(&step) {
            self.sinks.push((step, value.clone(), axes.clone()));
        }
    }

    fn consume(&mut self, source: usize) -> Result<(HostValue, AxisPlan), HostError> {
        let missing = HostError::Invalid("DAG stage payload is not live for the admitted consumer");
        let Some(remaining) = self.remaining[source].checked_sub(1) else {
            return Err(missing);
        };
        self.remaining[source] = remaining;
        let slot = &mut self.values[source];
        if remaining == 0 {
            slot.take().ok_or(missing)
        } else {
            slot.clone().ok_or(missing)
        }
    }
}

/// Join DAG inputs along the channel axis in port order. Column-major data
/// makes each input contribute one contiguous block per outer index.
fn depth_concatenation(
    inputs: &[(HostValue, AxisPlan)],
) -> Result<(HostValue, AxisPlan), HostError> {
    use runmat_value::NumericDType;
    let invalid = HostError::Invalid("DAG depth concatenation requires matching real tensors");
    let Some((HostValue::Real(first), first_axes)) = inputs.first() else {
        return Err(invalid);
    };
    let channel = first_axes
        .layout()
        .index(runmat_builtins::DeepLearningAxisLabel::Channel)
        .ok_or(HostError::Invalid(
            "depth concatenation requires a channel axis",
        ))?;
    let shape = first_axes.shape();
    let inner: usize = shape[..channel].iter().product();
    let outer: usize = shape[channel + 1..].iter().product();
    let mut channels = 0usize;
    for (value, axes) in inputs {
        let same_frame = axes.layout() == first_axes.layout()
            && axes
                .shape()
                .iter()
                .zip(shape)
                .enumerate()
                .all(|(axis, (a, b))| axis == channel || a == b);
        if !same_frame || !matches_payload_axes(value, axes) {
            return Err(HostError::Invalid(
                "DAG depth concatenation input axes changed after admission",
            ));
        }
        channels += axes.shape()[channel];
    }
    let output_axes = first_axes
        .with_channel_extent(channels)
        .map_err(|_| HostError::Invalid("invalid depth concatenation extent"))?;
    fn join<T: Copy>(
        inputs: &[(HostValue, AxisPlan)],
        data: fn(&Tensor) -> Option<&[T]>,
        channel: usize,
        inner: usize,
        outer: usize,
    ) -> Result<Vec<T>, HostError> {
        let blocks = inputs
            .iter()
            .map(|(value, axes)| match value {
                HostValue::Real(tensor) => data(tensor)
                    .map(|words| (words, axes.shape()[channel] * inner))
                    .ok_or(HostError::Invalid(
                        "DAG depth concatenation operands must use matching precision",
                    )),
                HostValue::Complex(_) => Err(HostError::Invalid(
                    "DAG depth concatenation requires real tensors",
                )),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut out = Vec::new();
        out.try_reserve_exact(blocks.iter().map(|(words, _)| words.len()).sum())
            .map_err(|error| HostError::Storage(error.to_string()))?;
        for index in 0..outer {
            for (words, block) in &blocks {
                out.extend_from_slice(&words[index * block..(index + 1) * block]);
            }
        }
        Ok(out)
    }
    let out_shape = output_axes.shape().to_vec();
    let tensor = match first.numeric_dtype() {
        NumericDType::F32 => Tensor::from_f32(
            join(inputs, Tensor::as_f32_slice, channel, inner, outer)?,
            out_shape,
        ),
        NumericDType::F64 => Tensor::new(
            join(inputs, Tensor::as_f64_slice, channel, inner, outer)?,
            out_shape,
        ),
        _ => return Err(invalid),
    }
    .map_err(HostError::Storage)?;
    Ok((HostValue::Real(tensor), output_axes))
}

fn addition(
    inputs: &[HostValue],
    axes: &AxisPlan,
    accumulator: AdditionAccumulator,
) -> Result<HostValue, HostError> {
    use runmat_value::NumericDType;
    if inputs.len() < 2
        || inputs
            .iter()
            .any(|input| !matches_payload_axes(input, axes))
    {
        return Err(HostError::Invalid(
            "DAG addition requires matching admitted tensor operands",
        ));
    }
    let HostValue::Real(first) = &inputs[0] else {
        return Err(HostError::Invalid("DAG addition requires real tensors"));
    };
    fn sum<T: super::super::numeric::Real>(
        inputs: &[HostValue],
        data: fn(&Tensor) -> Option<&[T]>,
        accumulator: AdditionAccumulator,
    ) -> Result<Vec<T>, HostError> {
        fn read<T>(
            value: &HostValue,
            data: fn(&Tensor) -> Option<&[T]>,
        ) -> Result<&[T], HostError> {
            match value {
                HostValue::Real(tensor) => data(tensor).ok_or(HostError::Invalid(
                    "DAG addition operands must use matching precision",
                )),
                HostValue::Complex(_) => {
                    Err(HostError::Invalid("DAG addition requires real tensors"))
                }
            }
        }
        let first = read(&inputs[0], data)?;
        let mut out = Vec::new();
        out.try_reserve_exact(first.len())
            .map_err(|error| HostError::Storage(error.to_string()))?;
        let remaining = match accumulator {
            AdditionAccumulator::FirstInput => {
                out.extend_from_slice(first);
                &inputs[1..]
            }
            AdditionAccumulator::PositiveZero => {
                out.resize(first.len(), T::zero());
                inputs
            }
        };
        for input in remaining {
            for (destination, &source) in out.iter_mut().zip(read(input, data)?) {
                *destination += source;
            }
        }
        Ok(out)
    }
    let shape = axes.shape().to_vec();
    match first.numeric_dtype() {
        NumericDType::F32 => {
            Tensor::from_f32(sum(inputs, Tensor::as_f32_slice, accumulator)?, shape)
        }
        NumericDType::F64 => Tensor::new(sum(inputs, Tensor::as_f64_slice, accumulator)?, shape),
        _ => {
            return Err(HostError::Invalid(
                "DAG addition requires single or double tensors",
            ))
        }
    }
    .map(HostValue::Real)
    .map_err(HostError::Storage)
}

#[cfg(test)]
#[test]
fn addition_seed_preserves_the_caffe_zero_identity_without_changing_native_sum() {
    use runmat_builtins::DeepLearningInputKind;
    let axes = AxisPlan::for_input("", DeepLearningInputKind::Feature, &[1, 1]).unwrap();
    let negative = HostValue::Real(Tensor::from_f32(vec![-0.0], vec![1, 1]).unwrap());
    let inputs = [negative.clone(), negative];
    for (accumulator, expected) in [
        (AdditionAccumulator::FirstInput, -0.0f32),
        (AdditionAccumulator::PositiveZero, 0.0f32),
    ] {
        let HostValue::Real(output) = addition(&inputs, &axes, accumulator).unwrap() else {
            panic!("real addition result")
        };
        assert_eq!(
            output.as_f32_slice().unwrap()[0].to_bits(),
            expected.to_bits()
        );
    }
}

fn matches_payload_axes(value: &HostValue, axes: &AxisPlan) -> bool {
    match value {
        HostValue::Real(tensor) => {
            tensor.shape() == axes.shape() && tensor.len() == axes.element_count()
        }
        HostValue::Complex(tensor) => {
            tensor.shape() == axes.shape() && tensor.len() == axes.element_count()
        }
    }
}

type Applied = (
    HostValue,
    AxisPlan,
    StepCache,
    Vec<(StateRole, runmat_value::Tensor)>,
);

fn running_statistic(trained: &Tensor, batch: &[f64], decay: f64) -> Result<Tensor, HostError> {
    let old: Vec<f64> = match trained.numeric_dtype() {
        runmat_value::NumericDType::F32 => trained
            .as_f32_slice()
            .map(|values| values.iter().map(|&v| f64::from(v)).collect())
            .unwrap_or_default(),
        _ => trained
            .as_f64_slice()
            .map(<[f64]>::to_vec)
            .unwrap_or_default(),
    };
    if old.len() != batch.len() {
        return Err(HostError::Invalid(
            "batch normalization statistics do not match the channel count",
        ));
    }
    let next = old
        .iter()
        .zip(batch)
        .map(|(old, new)| decay * new + (1.0 - decay) * old);
    let shape = trained.shape().to_vec();
    match trained.numeric_dtype() {
        runmat_value::NumericDType::F32 => {
            Tensor::from_f32(next.map(|v| v as f32).collect(), shape)
        }
        _ => Tensor::new(next.collect(), shape),
    }
    .map_err(|_| HostError::Invalid("batch normalization statistics are not allocatable"))
}

fn apply(
    step: &HostStep<'_>,
    connected_hidden: Option<&Tensor>,
    value: &HostValue,
    axes: &AxisPlan,
    capture: bool,
    random: Option<&mut RandomTurn>,
    function: &'static str,
) -> Result<Applied, HostError> {
    match (step, value) {
        (HostStep::Dropout { probability }, input) => {
            let random = random.ok_or(HostError::Invalid(
                "training dropout requires a random turn",
            ))?;
            let mask =
                dropout::DropoutMask::sample(random, axes.element_count(), *probability, function)?;
            let output = mask.apply(input)?;
            Ok((
                output,
                axes.clone(),
                if capture {
                    StepCache::Dropout(mask)
                } else {
                    StepCache::None
                },
                Vec::new(),
            ))
        }
        (
            HostStep::FullyConnected {
                weights,
                bias,
                bias_mode,
            },
            HostValue::Real(input),
        ) => {
            let output = dense::forward(input, weights, *bias, *bias_mode, axes)?;
            Ok((
                HostValue::Real(output.tensor),
                output.axes,
                StepCache::None,
                Vec::new(),
            ))
        }
        (
            HostStep::Convolution2d {
                weights,
                bias,
                spec,
            },
            HostValue::Real(input),
        ) => {
            let (tensor, output_axes) = conv::spatial::forward(input, weights, *bias, axes, *spec)?;
            Ok((
                HostValue::Real(tensor),
                output_axes,
                StepCache::None,
                Vec::new(),
            ))
        }
        (HostStep::Pooling2d(spec), HostValue::Real(input)) => {
            let (tensor, output_axes) =
                pooling::spatial::forward(input, axes, *spec).map_err(HostError::SpatialPooling)?;
            Ok((
                HostValue::Real(tensor),
                output_axes,
                StepCache::None,
                Vec::new(),
            ))
        }
        (
            HostStep::BatchNormalization {
                channels,
                epsilon,
                training,
                decay,
            },
            HostValue::Real(input),
        ) if capture || *training => {
            // Differentiated (training) passes and `forward` normalize with
            // the mini-batch statistics, as MATLAB's forward and
            // trainNetwork do; predict uses the trained statistics.
            let (tensor, stats) = super::super::spatial_backward::batch_norm_training(
                input,
                channels.scale,
                channels.offset,
                axes,
                *epsilon,
            )?;
            // The State rows of a training pass: the running statistics
            // updated with this mini-batch, `decay*batch + (1-decay)*trained`,
            // in the trained statistics' shape and precision.
            let state = if *training {
                vec![
                    (
                        StateRole::TrainedMean,
                        running_statistic(channels.mean, &stats.mean, decay[0])?,
                    ),
                    (
                        StateRole::TrainedVariance,
                        running_statistic(channels.variance, &stats.variance, decay[1])?,
                    ),
                ]
            } else {
                Vec::new()
            };
            Ok((
                HostValue::Real(tensor),
                axes.clone(),
                StepCache::BatchStatistics(stats),
                state,
            ))
        }
        (
            HostStep::BatchNormalization {
                channels, epsilon, ..
            },
            HostValue::Real(input),
        ) => {
            let tensor = super::super::batch_norm::forward(input, channels, axes, *epsilon)?;
            Ok((
                HostValue::Real(tensor),
                axes.clone(),
                StepCache::None,
                Vec::new(),
            ))
        }
        (HostStep::Prelu { alpha }, HostValue::Real(input)) => {
            let tensor = super::super::prelu::forward(input, alpha, axes)?;
            Ok((
                HostValue::Real(tensor),
                axes.clone(),
                StepCache::None,
                Vec::new(),
            ))
        }
        (HostStep::FlattenImage(order), HostValue::Real(input)) => {
            let (tensor, output_axes) = spatial::flatten_image(input, axes, *order)?;
            Ok((
                HostValue::Real(tensor),
                output_axes,
                StepCache::None,
                Vec::new(),
            ))
        }
        (HostStep::Relu, HostValue::Real(input)) => {
            let output = activation::forward(input, activation::Activation::Relu)?;
            Ok((
                HostValue::Real(output),
                axes.clone(),
                StepCache::None,
                Vec::new(),
            ))
        }
        (HostStep::Elu { alpha }, HostValue::Real(input)) => {
            let output = activation::forward(input, activation::Activation::Elu { alpha: *alpha })?;
            Ok((
                HostValue::Real(output),
                axes.clone(),
                StepCache::None,
                Vec::new(),
            ))
        }
        (HostStep::Gelu { approximation }, HostValue::Real(input)) => {
            let output = activation::forward(
                input,
                activation::Activation::Gelu {
                    approximation: *approximation,
                },
            )?;
            Ok((
                HostValue::Real(output),
                axes.clone(),
                StepCache::None,
                Vec::new(),
            ))
        }
        (HostStep::ElementwiseAffine { scale, offset }, HostValue::Real(input)) => {
            let tensor = super::super::affine::forward(input, *scale, offset, axes)?;
            Ok((
                HostValue::Real(tensor),
                axes.clone(),
                StepCache::None,
                Vec::new(),
            ))
        }
        (HostStep::Softmax, HostValue::Real(input)) => {
            let output = softmax::forward(input, axes)?;
            let cache = if capture {
                StepCache::Softmax(output.clone())
            } else {
                StepCache::None
            };
            Ok((HostValue::Real(output), axes.clone(), cache, Vec::new()))
        }
        (
            HostStep::Convolution1d {
                weights,
                bias,
                options,
            },
            HostValue::Real(input),
        ) => {
            let output = conv::forward(input, weights, bias, axes, *options)?;
            Ok((
                HostValue::Real(output.tensor),
                output.axes,
                StepCache::None,
                Vec::new(),
            ))
        }
        (
            HostStep::LayerNormalization {
                scale,
                offset,
                options,
            },
            HostValue::Real(input),
        ) => {
            let output = normalization::forward(input, scale, offset, axes, *options)?;
            Ok((
                HostValue::Real(output.tensor),
                output.axes,
                StepCache::Normalization(output.stats),
                Vec::new(),
            ))
        }
        (HostStep::GlobalAveragePooling1d, HostValue::Real(input)) => {
            let output = pooling::forward(input, axes)?;
            Ok((
                HostValue::Real(output.tensor),
                output.axes,
                StepCache::None,
                Vec::new(),
            ))
        }
        (HostStep::GlobalAveragePooling1d, HostValue::Complex(input)) => {
            let output = pooling::forward_complex(input, axes)?;
            Ok((
                HostValue::Complex(output.tensor),
                output.axes,
                StepCache::None,
                Vec::new(),
            ))
        }
        (
            HostStep::Recurrent {
                input_weights,
                recurrent_weights,
                bias,
                initial_hidden,
                initial_cell,
                options,
                ..
            },
            HostValue::Real(input),
        ) => {
            let mut output = recurrent::forward(
                input,
                input_weights,
                recurrent_weights,
                bias,
                connected_hidden.or(*initial_hidden),
                *initial_cell,
                axes,
                *options,
                capture,
            )?;
            let cache = output
                .cache
                .take()
                .map(StepCache::Recurrent)
                .unwrap_or(StepCache::None);
            let mut state = vec![(StateRole::HiddenState, output.hidden_state)];
            if let Some(cell) = output.cell_state {
                state.push((StateRole::CellState, cell));
            }
            Ok((HostValue::Real(output.tensor), output.axes, cache, state))
        }
        (
            HostStep::Input
            | HostStep::Addition(_)
            | HostStep::DepthConcatenation
            | HostStep::ClassificationOutput
            | HostStep::RegressionOutput,
            _,
        ) => Err(HostError::Invalid(
            "identity steps do not invoke numerical execution",
        )),
        (_, HostValue::Complex(_)) => Err(HostError::Invalid(
            "this layer has no admitted complex host kernel",
        )),
    }
}

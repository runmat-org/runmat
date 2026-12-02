//! Pure whole-network geometry and control admission. No payload is gathered,
//! projected, initialized, or copied while this plan is built.

mod input;
mod layers;
mod options;
mod resources;

use runmat_builtins::{DeepLearningAxisLabel, DeepLearningLayerKind as K};
use runmat_value::{NumericDType, ObjectInstance, Value};

use super::controls::{self, Controls};
use crate::builtins::deep_learning::deep_learning_error;
use crate::builtins::deep_learning::model::plan::{axes::AxisPlan, options::LayerOperationalPlan};
use crate::builtins::deep_learning::model::{
    admission::forward_data,
    execution::host::normalization::{
        center::{FixedImageNormalization, ImageStatistic},
        fit::{ImageFitKind, ImageStatisticsFit},
    },
    input_spec::{
        empty_image_statistic, image_statistic, image_statistic_dimension, ImageNormalization,
    },
    is_deep_learning_network_object, layers_from_network_ref,
    parameters::{self, ParameterView},
    ports,
    state::StateView,
    topology::{self, validate_sequential_topology, HostDag, Topology},
};
use crate::BuiltinResult;
use input::ChannelPolicy;
pub(super) use input::InputPayloadKind;

pub(in crate::builtins::deep_learning) struct StepDescriptor {
    pub index: usize,
    pub kind: K,
    pub controls: Controls,
    pub hidden_source: Option<usize>,
    /// Geometry immediately before and after this admitted layer. Device
    /// lowering consumes these facts instead of reconstructing axes from a
    /// separate layer-specific shape solver.
    pub input_axes: AxisPlan,
    pub output_axes: AxisPlan,
}

pub(in crate::builtins::deep_learning) struct HostNetworkPlan<'a> {
    network: &'a ObjectInstance,
    pub(super) input: &'a Value,
    pub(super) parameters: Vec<ParameterView<'a>>,
    pub(super) state: Vec<StateView<'a>>,
    pub(super) hidden_inputs: Vec<(usize, &'a Value)>,
    pub(super) steps: Vec<StepDescriptor>,
    pub(super) dag: Option<HostDag>,
    pub(super) input_axes: AxisPlan,
    pub(super) output_axes: AxisPlan,
    pub(super) precision: NumericDType,
    pub(super) input_payload_kind: InputPayloadKind,
    pub(super) image_normalization: Option<FixedImageNormalization<'a>>,
    /// Trained (mean, variance) of each batch normalization layer, by index.
    pub(super) batch_statistics: Vec<(usize, &'a Value, &'a Value)>,
    /// Offset of each Elementwise Affine layer, by index.
    pub(super) affine_offsets: Vec<(usize, &'a Value)>,
    pub(super) function: &'static str,
}

/// Pure training descriptor. It intentionally owns only shape/control facts;
/// the initialized network is built after target/loss admission and is then
/// checked again by `HostNetworkPlan::admit` against its filled payloads.
pub(in crate::builtins::deep_learning) struct TrainingGeometry {
    pub(in crate::builtins::deep_learning) input_axes: AxisPlan,
    pub(in crate::builtins::deep_learning) output_axes: AxisPlan,
    pub(in crate::builtins::deep_learning) precision: NumericDType,
    pub(in crate::builtins::deep_learning) image_statistics_fit: Option<ImageStatisticsFit>,
    pub(super) input_payload_kind: InputPayloadKind,
}

fn fail(function: &'static str, detail: impl std::fmt::Display) -> crate::RuntimeError {
    deep_learning_error(function, format!("{function}: {detail}"))
}

/// Each batch normalization step reads the layer's TrainedMean and
/// TrainedVariance, which hold one value per input channel.
fn batch_statistics<'a>(
    layers: &'a [Value],
    steps: &[StepDescriptor],
    function: &'static str,
) -> BuiltinResult<Vec<(usize, &'a Value, &'a Value)>> {
    let mut rows = Vec::new();
    for step in steps
        .iter()
        .filter(|step| step.kind == K::BatchNormalization)
    {
        let Value::Object(layer) = &layers[step.index] else {
            unreachable!("admitted layer")
        };
        let channels = step
            .input_axes
            .axis_size(DeepLearningAxisLabel::Channel)
            .unwrap_or(0);
        let mut pair = [None, None];
        for (slot, name) in pair.iter_mut().zip(["TrainedMean", "TrainedVariance"]) {
            let value = layer.properties().get(name).ok_or_else(|| {
                fail(
                    function,
                    format!("batch normalization layer is missing {name}"),
                )
            })?;
            let shape = crate::builtins::deep_learning::model::parameters::numeric_payload_shape(
                value, name, function,
            )?;
            if shape.iter().product::<usize>() != channels {
                return Err(fail(
                    function,
                    format!(
                        "{name} of layer {} must have one value per input channel ({channels})",
                        step.index + 1
                    ),
                ));
            }
            *slot = Some(value);
        }
        let [Some(mean), Some(variance)] = pair else {
            unreachable!("both statistics admitted")
        };
        rows.push((step.index, mean, variance));
    }
    Ok(rows)
}

fn host_inference_only(kind: K) -> bool {
    kind.is_spatial_convolution()
        || kind.is_spatial_pool()
        || kind.is_image_flatten()
        || kind == K::BatchNormalization
        || kind == K::Prelu
}

impl<'a> HostNetworkPlan<'a> {
    pub(in crate::builtins::deep_learning) fn steps(&self) -> &[StepDescriptor] {
        &self.steps
    }

    pub(in crate::builtins::deep_learning) fn parameter_views(&self) -> &[ParameterView<'a>] {
        &self.parameters
    }

    pub(in crate::builtins::deep_learning) fn state_views(&self) -> &[StateView<'a>] {
        &self.state
    }

    pub(in crate::builtins::deep_learning) fn hidden_inputs(&self) -> &[(usize, &'a Value)] {
        &self.hidden_inputs
    }

    pub(in crate::builtins::deep_learning) fn function(&self) -> &'static str {
        self.function
    }

    pub(super) fn has_training_dropout(&self) -> bool {
        self.steps
            .iter()
            .any(|step| matches!(step.controls, Controls::Dropout { training: true, .. }))
    }

    /// Every host step has a reverse pass: chains and DAGs, 2-D convolution,
    /// pooling, image flatten, batch normalization (mini-batch statistics)
    /// and PReLU.
    pub(in crate::builtins::deep_learning) fn require_adjoint(&self) -> BuiltinResult<()> {
        Ok(())
    }

    pub(in crate::builtins::deep_learning) fn is_host_dag(&self) -> bool {
        self.dag.is_some()
    }

    pub(in crate::builtins::deep_learning) fn execution_precision(&self) -> NumericDType {
        self.precision
    }

    pub(in crate::builtins::deep_learning) fn admitted_input(&self) -> &'a Value {
        self.input
    }

    pub(in crate::builtins::deep_learning) fn admitted_network(&self) -> &'a ObjectInstance {
        self.network
    }

    pub(in crate::builtins::deep_learning) fn has_image_normalization(&self) -> bool {
        self.image_normalization.is_some()
    }

    pub(super) fn split_output_axes(&self) -> Option<&AxisPlan> {
        self.steps
            .first()
            .filter(|step| matches!(step.controls, Controls::ImageSplit))
            .map(|step| &step.output_axes)
    }

    /// A bounded first resident route. The same admitted geometry is used by
    /// host execution; future composed device stages consume these steps.
    pub(in crate::builtins::deep_learning) fn standalone_normalization(
        &self,
    ) -> Result<
        Option<crate::builtins::deep_learning::model::plan::normalization::NormalizationStage>,
        crate::builtins::deep_learning::model::plan::normalization::NormalizationError,
    > {
        use crate::builtins::deep_learning::model::plan::normalization::{
            Geometry, NormalizationStage,
        };
        let [input, normalization, remainder @ ..] = self.steps.as_slice() else {
            return Ok(None);
        };
        if !input.kind.is_input()
            || normalization.kind != K::LayerNormalization
            || !(remainder.is_empty() || remainder.len() == 1 && remainder[0].kind.is_output())
        {
            return Ok(None);
        }
        let Controls::Normalization(options) = normalization.controls else {
            return Ok(None);
        };
        debug_assert_eq!(normalization.input_axes, normalization.output_axes);
        Geometry::new(&normalization.input_axes, options).map(|geometry| {
            Some(NormalizationStage {
                layer_index: normalization.index,
                geometry,
            })
        })
    }

    pub(in crate::builtins::deep_learning) fn admit(
        network: &'a ObjectInstance,
        input: &'a Value,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        Self::admit_with_ports(network, input, &[], function)
    }

    pub(in crate::builtins::deep_learning) fn admit_with_ports(
        network: &'a ObjectInstance,
        input: &'a Value,
        hidden_inputs: &[(usize, &'a Value)],
        function: &'static str,
    ) -> BuiltinResult<Self> {
        let (topology, dag) = Topology::inference_from_object(network, function)?;
        let layers = crate::builtins::deep_learning::model::layer_collection::stored_layers(
            network, function,
        )?;
        validate_sequential_topology(layers, function)?;
        let Some(Value::Object(first)) = layers.first() else {
            return Err(fail(function, "network must start with an input layer"));
        };
        let first_kind = K::from_identity(first.class_name())
            .ok_or_else(|| fail(function, "unsupported first layer"))?;
        if !first_kind.is_input() {
            return Err(fail(function, "network must start with an input layer"));
        }
        if network.properties().get("Initialized") != Some(&Value::Bool(true)) {
            return Err(fail(
                function,
                "network parameters and state must be initialized before forward execution",
            ));
        }
        let (parameters, state) = resources::views(network, function)?;
        let mut shapes = resources::ResourceShapes::filled(&parameters, &state, function)?;
        let ports = ports::from_layers(layers, function)?.with_topology(&topology);
        if !ports
            .hidden_inputs()
            .eq(hidden_inputs.iter().map(|(index, _)| *index))
        {
            return Err(fail(
                function,
                "explicit hidden input bindings do not match the network input ports",
            ));
        }
        let batches = bind_hidden_shapes(&mut shapes, hidden_inputs, function)?;
        let (input_axes, axes, precision, input_payload_kind, steps) = admit_layers(
            layers,
            first,
            first_kind,
            input,
            &mut shapes,
            (&topology, dag.as_ref()),
            function,
        )?;
        validate_hidden_batches(&steps, &batches, function)?;
        for step in steps
            .iter()
            .filter(|step| step.kind.is_spatial_convolution())
        {
            if parameters
                .iter()
                .filter(|row| row.key.layer_index == step.index)
                .filter_map(|row| row.value)
                .any(|value| matches!(forward_data(value), Value::GpuTensor(_)))
            {
                return Err(crate::builtins::deep_learning::unsupported_error(
                    function,
                    "2-D convolution requires host parameters",
                ));
            }
        }
        let image_normalization = admit_image_normalization(
            first,
            &input_axes,
            precision,
            input_payload_kind,
            false,
            function,
        )?;
        let batch_statistics = batch_statistics(layers, &steps, function)?;
        let affine_offsets = steps
            .iter()
            .filter(|step| matches!(step.controls, Controls::ElementwiseAffine { .. }))
            .map(|step| {
                let Value::Object(layer) = &layers[step.index] else {
                    unreachable!("admitted layer")
                };
                layer
                    .properties()
                    .get("Offset")
                    .map(|offset| (step.index, offset))
                    .ok_or_else(|| fail(function, "Elementwise Affine layer is missing Offset"))
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        Ok(Self {
            network,
            input,
            parameters,
            state,
            hidden_inputs: hidden_inputs.to_vec(),
            steps,
            dag,
            input_axes,
            output_axes: axes,
            precision,
            input_payload_kind,
            image_normalization,
            batch_statistics,
            affine_offsets,
            function,
        })
    }
    pub(in crate::builtins::deep_learning) fn input_axes(&self) -> &AxisPlan {
        &self.input_axes
    }

    pub(in crate::builtins::deep_learning) fn has_integer_parameter(&self) -> bool {
        self.parameters
            .iter()
            .filter_map(|row| row.value)
            .any(|value| crate::builtins::common::validation::value_has_native_integer_class(value))
    }
}

pub(in crate::builtins::deep_learning) fn admit_training_geometry(
    source: &Value,
    input: &Value,
    fit_image_statistics: bool,
    function: &'static str,
) -> BuiltinResult<TrainingGeometry> {
    admit_uninitialized_geometry(
        source,
        input,
        &[],
        UninitializedInput::Training {
            fit_image_statistics,
        },
        function,
    )
}

pub(in crate::builtins::deep_learning) fn admit_initialization_examples(
    source: &Value,
    examples: &[&Value],
    function: &'static str,
) -> BuiltinResult<()> {
    let Some((&input, hidden_examples)) = examples.split_first() else {
        return Ok(());
    };
    admit_uninitialized_geometry(
        source,
        input,
        hidden_examples,
        UninitializedInput::Examples,
        function,
    )
    .map(|_| ())
}

enum UninitializedInput {
    Examples,
    Training { fit_image_statistics: bool },
}

fn admit_uninitialized_geometry(
    source: &Value,
    input: &Value,
    hidden_examples: &[&Value],
    invocation: UninitializedInput,
    function: &'static str,
) -> BuiltinResult<TrainingGeometry> {
    // Training admits branched graphs through the host DAG route; example
    // initialization stays chain-only.
    let training = matches!(invocation, UninitializedInput::Training { .. });
    let layers = if training {
        crate::builtins::deep_learning::model::training_layers_from_network_ref(source, function)?.0
    } else {
        layers_from_network_ref(source, function)?
    };
    validate_sequential_topology(layers, function)?;
    let (topology, dag) = if training {
        Topology::for_inference(layers, topology::connections_value(source), function)?
    } else {
        (
            Topology::admit(layers, topology::connections_value(source), function)?,
            None,
        )
    };
    let ports = ports::from_layers(layers, function)?
        .with_topology(&topology)
        .hidden_inputs()
        .collect::<Vec<_>>();
    if ports.len() != hidden_examples.len() {
        let reason = if matches!(invocation, UninitializedInput::Examples) {
            "specify one example dlarray for each network input"
        } else {
            "training with explicit GRU hidden predictors is not supported"
        };
        return Err(fail(function, reason));
    }
    let Some(Value::Object(first)) = layers.first() else {
        return Err(fail(function, "network must start with an input layer"));
    };
    let first_kind = K::from_identity(first.class_name())
        .ok_or_else(|| fail(function, "unsupported first layer"))?;
    if !first_kind.is_input() {
        return Err(fail(function, "network must start with an input layer"));
    }
    let canonical_network = match source {
        Value::Object(object) if is_deep_learning_network_object(object) => Some(object),
        _ => None,
    };
    let mut shapes = resources::ResourceShapes::before_initialization(
        layers,
        dag.as_ref(),
        canonical_network,
        function,
    )?;
    let hidden_inputs = ports
        .into_iter()
        .zip(hidden_examples.iter().copied())
        .collect::<Vec<_>>();
    let batches = bind_hidden_shapes(&mut shapes, &hidden_inputs, function)?;
    let (input_axes, output_axes, precision, input_payload_kind, steps) = admit_layers(
        layers,
        first,
        first_kind,
        input,
        &mut shapes,
        (&topology, dag.as_ref()),
        function,
    )?;
    validate_hidden_batches(&steps, &batches, function)?;
    if matches!(invocation, UninitializedInput::Training { .. })
        && input_payload_kind == InputPayloadKind::Complex
        && !steps
            .first()
            .is_some_and(|step| matches!(step.controls, Controls::ImageSplit))
    {
        return Err(fail(
            function,
            "supervised training requires real predictors or a real/imaginary image split",
        ));
    }
    let fit_kind = if matches!(
        invocation,
        UninitializedInput::Training {
            fit_image_statistics: true
        }
    ) {
        match ImageNormalization::from_layer(first, function) {
            Some(ImageNormalization::ZeroCenter) => Some(ImageFitKind::Mean),
            Some(mode) if mode.is_rescale() => Some(ImageFitKind::Range),
            _ => None,
        }
    } else {
        None
    };
    let image_statistics_fit = if let Some(fit_kind) = fit_kind {
        if input_payload_kind != InputPayloadKind::Real {
            return Err(fail(
                function,
                "fitting image statistics requires real training predictors",
            ));
        }
        // Reset discards old statistics; their range, shape, and numeric domain
        // cannot restrict new statistics fitted from the admitted predictors.
        Some(ImageStatisticsFit::admit(
            image_statistic_dimension(first, function)?,
            &input_axes,
            precision,
            fit_kind,
            function,
        )?)
    } else {
        admit_image_normalization(
            first,
            &input_axes,
            precision,
            input_payload_kind,
            true,
            function,
        )?;
        None
    };
    Ok(TrainingGeometry {
        input_axes,
        output_axes,
        precision,
        image_statistics_fit,
        input_payload_kind,
    })
}

fn admit_image_normalization<'a>(
    first: &'a ObjectInstance,
    input_axes: &AxisPlan,
    precision: NumericDType,
    kind: InputPayloadKind,
    allow_initialization: bool,
    function: &'static str,
) -> BuiltinResult<Option<FixedImageNormalization<'a>>> {
    let Some(mode) = ImageNormalization::from_layer(first, function) else {
        return Ok(None);
    };
    if mode == ImageNormalization::None {
        return Ok(None);
    }
    let dimension = image_statistic_dimension(first, function)?;
    let bound = |property, complex| {
        let statistic = image_statistic(first, property, function)?;
        if empty_image_statistic(statistic) {
            if allow_initialization {
                return Ok(None);
            }
            return Err(fail(
                function,
                format!("image {property} must be initialized before execution"),
            ));
        }
        ImageStatistic::admit(
            statistic, dimension, input_axes, complex, property, function,
        )
        .map(Some)
    };
    if mode.is_rescale() {
        if kind != InputPayloadKind::Real {
            return Err(fail(function, "image rescaling requires real predictors"));
        }
        let minimum = bound("Min", false)?;
        let maximum = bound("Max", false)?;
        return minimum
            .zip(maximum)
            .map(|(min, max)| {
                FixedImageNormalization::rescaled(
                    min,
                    max,
                    mode == ImageNormalization::RescaleSymmetric,
                    precision,
                    function,
                )
            })
            .transpose();
    }
    let mean = bound("Mean", kind == InputPayloadKind::Complex)?;
    let deviation = if mode == ImageNormalization::Zscore {
        let deviation = bound("StandardDeviation", false)?;
        if let Some(deviation) = &deviation {
            deviation.require_positive_deviation(precision, function)?;
        } else {
            return Ok(None);
        }
        deviation
    } else {
        None
    };
    Ok(mean.map(|mean| FixedImageNormalization::centered(mean, deviation)))
}

fn bind_hidden_shapes(
    shapes: &mut resources::ResourceShapes,
    hidden_inputs: &[(usize, &Value)],
    function: &'static str,
) -> BuiltinResult<Vec<(usize, usize)>> {
    hidden_inputs.iter().map(|&(index, value)| {
        let shape = parameters::numeric_payload_shape(value, "hidden input", function)?;
        let format = crate::builtins::deep_learning::model::host::dlarray_format(value, function)?;
        if shape.len() != 2 || shape.contains(&0) || (!format.is_empty() && format != "CB")
            || !matches!(parameters::floating_precision(value), Some(NumericDType::F32 | NumericDType::F64))
        {
            return Err(fail(function, "GRU hidden input must be a nonempty single or double channels-by-batch matrix with CB axes"));
        }
        shapes.bind_hidden_input(index, shape);
        Ok((index, shape[1]))
    }).collect()
}

fn validate_hidden_batches(
    steps: &[StepDescriptor],
    inputs: &[(usize, usize)],
    function: &'static str,
) -> BuiltinResult<()> {
    for &(index, batch) in inputs {
        let batches = steps[index]
            .input_axes
            .axis_size(DeepLearningAxisLabel::Batch)
            .unwrap_or(1);
        if batch != batches {
            return Err(fail(
                function,
                "GRU hidden input and layer data must have the same batch size",
            ));
        }
    }
    Ok(())
}

fn admit_layers(
    layers: &[Value],
    first: &ObjectInstance,
    first_kind: K,
    input: &Value,
    shapes: &mut resources::ResourceShapes,
    routing: (&Topology, Option<&HostDag>),
    function: &'static str,
) -> BuiltinResult<(
    AxisPlan,
    AxisPlan,
    NumericDType,
    InputPayloadKind,
    Vec<StepDescriptor>,
)> {
    let (topology, dag) = routing;
    if dag.is_some() && crate::dispatcher::value_contains_gpu(input) {
        return Err(crate::builtins::deep_learning::unsupported_error(
            function,
            "host DAG inference requires host predictors",
        ));
    }
    let options = LayerOperationalPlan::inspect(layers, function)?;
    options.require_consumed(function, options::consumed)?;
    let (shape, precision, format, input_payload_kind) = input::metadata(input, function)?;
    if dag.is_some() && input_payload_kind == InputPayloadKind::Complex {
        return Err(crate::builtins::deep_learning::unsupported_error(
            function,
            "host DAG inference requires real predictors",
        ));
    }
    let resident = matches!(forward_data(input), Value::GpuTensor(_));
    let resident_complex = input_payload_kind == InputPayloadKind::Complex && resident;
    let mut working_kind = input_payload_kind;
    let channel_policy = ChannelPolicy::for_layers(layers);
    let input_axes = match first_kind {
        K::Input => input::configured_axes(first, &format, shape, function)?,
        K::ImageInput => input::image_axes(first, &format, shape, function)?,
        _ => {
            let input_kind = input::kind(first, first_kind, function)?;
            input::axes(&format, input_kind, shape, channel_policy, function)?
        }
    };
    let mut axes = input_axes.clone();
    let mut steps: Vec<StepDescriptor> = Vec::with_capacity(layers.len());
    for (index, value) in layers.iter().enumerate() {
        let Value::Object(layer) = value else {
            unreachable!("admitted layer")
        };
        let kind = K::from_identity(layer.class_name())
            .ok_or_else(|| fail(function, "unsupported layer"))?;
        if let Some(dag) = dag.filter(|_| index != 0) {
            let inputs = &dag.inputs[index];
            let source_axes = &steps[inputs[0]].output_axes;
            if kind == K::DepthConcatenation {
                // Inputs share every axis but the channel; the output
                // channel extent is their sum.
                let channel = source_axes
                    .layout()
                    .index(runmat_builtins::DeepLearningAxisLabel::Channel)
                    .ok_or_else(|| fail(function, "depth concatenation requires a channel axis"))?;
                let mut channels = 0usize;
                for &source in inputs {
                    let candidate = &steps[source].output_axes;
                    let same_frame = candidate.layout() == source_axes.layout()
                        && candidate
                            .shape()
                            .iter()
                            .zip(source_axes.shape())
                            .enumerate()
                            .all(|(axis, (a, b))| axis == channel || a == b);
                    if !same_frame {
                        return Err(fail(
                            function,
                            "depth concatenation inputs must agree on every non-channel axis",
                        ));
                    }
                    channels = channels
                        .checked_add(candidate.shape()[channel])
                        .ok_or_else(|| fail(function, "depth concatenation channels overflow"))?;
                }
                axes = source_axes
                    .with_channel_extent(channels)
                    .map_err(|error| fail(function, format!("{error:?}")))?;
            } else {
                if inputs
                    .iter()
                    .skip(1)
                    .any(|&source| &steps[source].output_axes != source_axes)
                {
                    return Err(fail(function, "addition input axes must match exactly"));
                }
                axes = source_axes.clone();
            }
        }
        if resident && host_inference_only(kind) {
            return Err(crate::builtins::deep_learning::unsupported_error(
                function,
                "2-D convolution, pooling, and image flatten require host predictors",
            ));
        }
        if first_kind == K::ImageInput
            && matches!(kind, K::Convolution1D | K::GlobalAveragePooling1D)
        {
            return Err(fail(
                function,
                "a 1-D spatial layer cannot consume a 2-D image",
            ));
        }
        if working_kind == InputPayloadKind::Complex
            && !(kind.is_input()
                || matches!(kind, K::GlobalAveragePooling1D | K::Dropout)
                || kind.is_output())
        {
            return Err(fail(
                function,
                format!("layer {} does not support complex input", index + 1),
            ));
        }
        let controls = controls::decode(layer, kind, function)?;
        if matches!(controls, Controls::ImageSplit) && resident {
            return Err(fail(
                function,
                "image SplitComplexInputs requires host predictors",
            ));
        }
        if resident_complex
            && !matches!(
                controls,
                Controls::Input { .. }
                    | Controls::ConfiguredInput
                    | Controls::ImageZeroCenter
                    | Controls::ImageZscore
                    | Controls::ImageRescale { .. }
                    | Controls::Output
                    | Controls::Dropout { .. }
            )
        {
            return Err(fail(
                function,
                format!(
                    "layer {} has no resident complex numerical stage",
                    index + 1
                ),
            ));
        }
        let hidden_source = topology.source_for_hidden(index);
        if let Some(source) = hidden_source {
            let source = &steps[source];
            let (Controls::Recurrent(from), Controls::Recurrent(to)) = (source.controls, controls)
            else {
                unreachable!("topology admitted GRU endpoints");
            };
            let source_batches = source
                .input_axes
                .axis_size(DeepLearningAxisLabel::Batch)
                .unwrap_or(1);
            if from.hidden_size != to.hidden_size
                || source_batches != axes.axis_size(DeepLearningAxisLabel::Batch).unwrap_or(1)
            {
                return Err(fail(
                    function,
                    "connected GRU hidden ports must have the same width and batch size",
                ));
            }
            shapes.bind_hidden_input(index, &[from.hidden_size, source_batches]);
        }
        let output_axes = layers::admit(
            layer,
            index,
            controls,
            &axes,
            shapes,
            precision,
            channel_policy,
            function,
        )?;
        steps.push(StepDescriptor {
            index,
            kind,
            controls,
            hidden_source,
            input_axes: axes,
            output_axes: output_axes.clone(),
        });
        axes = output_axes;
        if matches!(controls, Controls::ImageSplit) {
            working_kind = InputPayloadKind::Real;
        }
    }
    Ok((input_axes, axes, precision, input_payload_kind, steps))
}

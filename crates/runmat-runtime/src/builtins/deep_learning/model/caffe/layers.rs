//! Admit an exactly mapped Caffe data program before allocating layer objects.
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use runmat_builtins::{
    DeepLearningDenseOperationDimension, DeepLearningLayerKind as K, DeepLearningLayerOption as O,
};
use runmat_value::{Tensor, Value};

use crate::{
    builtins::deep_learning::{
        graph::{addition_layer, layer_graph_from_layers},
        layer_helpers::character_row,
        layer_object,
        layers::{
            fully_connected_object, image_input,
            spatial::{convolution_2d, pooling_2d},
        },
    },
    context::RuntimeContext,
    execution::RootedValue,
    BuiltinResult,
};

use super::super::{
    execution::host::{
        conv::spatial::{GroupSpec, InputChannelOrder, Spec},
        network::AdditionAccumulator,
        pooling::spatial as pool,
    },
    input_spec::ImageInputSize,
    layer_collection, parameters,
    ports::numbered_input_names,
    topology,
};
use super::{
    deployment::Deployment,
    invalid,
    ops::{ImageShape, Op},
    unsupported, FUNCTION,
};

pub(super) struct InputSize {
    geometry: ImageInputSize,
    row: Vec<f64>,
}

impl InputSize {
    pub(super) fn supplied(value: &Value, function: &'static str) -> BuiltinResult<Self> {
        let (geometry, row) = ImageInputSize::parse(value, function)?;
        let dims = [geometry.height, geometry.width, geometry.channels];
        if dims.iter().any(|&extent| u32::try_from(extent).is_err()) {
            return Err(invalid(
                function,
                "InputSize dimensions must fit the Caffe uint32 range",
            ));
        }
        dims.into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| invalid(function, "InputSize exceeds addressable storage"))?;
        Ok(Self { geometry, row })
    }

    fn resolve(
        shape: Option<ImageShape>,
        supplied: Option<Self>,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        let file = shape.map(|ImageShape([_, channels, height, width])| Self {
            geometry: ImageInputSize {
                height,
                width,
                channels,
            },
            row: vec![height as f64, width as f64, channels as f64],
        });
        if let (Some(file), Some(supplied)) = (&file, &supplied) {
            let hwc = |size: &Self| {
                let ImageInputSize {
                    height,
                    width,
                    channels,
                } = size.geometry;
                [height, width, channels]
            };
            if hwc(file) != hwc(supplied) {
                return Err(unsupported(
                    function,
                    "InputSize cannot override the dimensions declared in the .prototxt",
                ));
            }
        }
        let size = file.or(supplied).ok_or_else(|| {
            invalid(
                function,
                "the deployment omits the image shape; specify InputSize",
            )
        })?;
        if !matches!(size.geometry.channels, 1 | 3) {
            return Err(unsupported(
                function,
                "this profile supports one grayscale or three RGB input channels",
            ));
        }
        Ok(size)
    }
}

pub(super) struct Plan<'a> {
    input: InputSize,
    name: &'a str,
    steps: Vec<(&'a str, Step)>,
    connections: Option<Vec<(String, String)>>,
    final_geometry: DenseInput,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DenseInput {
    Image {
        height: usize,
        width: usize,
        channels: usize,
    },
    Vector(usize),
}

impl DenseInput {
    pub(super) fn width(self) -> Option<usize> {
        match self {
            Self::Image {
                height,
                width,
                channels,
            } => height.checked_mul(width)?.checked_mul(channels),
            Self::Vector(width) => Some(width),
        }
    }

    /// Locate a MATLAB H/W/C flattened feature in the Caffe C/H/W stream.
    fn caffe_index(self, feature: usize, bgr_input: bool) -> usize {
        match self {
            Self::Image { height, width, .. } => {
                let row = feature % height;
                let column = (feature / height) % width;
                let mut channel = (feature / height) / width;
                if bgr_input {
                    // MATLAB's external RGB input maps to the Caffe BGR
                    // weights. Only a projection of the source image does
                    // this; three learned features do not mean RGB.
                    channel = 2 - channel;
                }
                (channel * height + row) * width + column
            }
            Self::Vector(_) => feature,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Dense {
    pub(super) input: DenseInput,
    pub(super) outputs: usize,
    bgr_input: bool,
}

impl Dense {
    pub(super) fn caffe_index(self, feature: usize) -> usize {
        self.input.caffe_index(feature, self.bgr_input)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Conv {
    pub(super) spec: Spec,
    pub(super) channels: usize,
    bgr_input: bool,
}

impl Conv {
    pub(super) fn caffe_index(self, feature: usize) -> usize {
        let order = if self.bgr_input && self.spec.groups.is_none() {
            InputChannelOrder::RgbToBgr
        } else {
            InputChannelOrder::Natural
        };
        // Caffe's OIHW records vary width fastest. In a grouped layer
        // channels stay local to the output's group; RGB reordering is a
        // shared input binding because a weight shuffle cannot cross groups.
        self.spec.oihw_index(self.channels, feature, order)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Learnables {
    Dense(Dense),
    Conv(Conv),
}

fn admit_spatial_output(
    operation: &Op,
    input: [usize; 3],
    at: usize,
    function: &'static str,
) -> BuiltinResult<DenseInput> {
    let [height, width, channels] = input;
    let ImageShape([_, channels, height, width]) = operation
        .image_output(ImageShape([1, channels, height, width]), at)
        .map_err(|source| {
            if source.kind == super::text::ErrorKind::Unsupported {
                unsupported(function, source)
            } else {
                invalid(function, source)
            }
        })?
        .expect("admitted spatial operator produces an NCHW image");
    Ok(DenseInput::Image {
        height,
        width,
        channels,
    })
}

enum Step {
    Relu,
    Dropout(f64),
    Softmax,
    Dense(Dense),
    Conv(Conv),
    Pool(pool::Spec),
    Sum(usize),
    /// Caffe Concat on the channel axis of images: a DepthConcatenationLayer.
    Concat(usize),
}

/// MATLAB layer names cannot hold the `/` that separates a layer from its
/// input port in Connections, so Caffe names such as `fire2/squeeze1x1`
/// become `fire2-squeeze1x1` (as in the layer names of MATLAB's pretrained
/// Caffe-derived networks). Checkpoint records still bind by source name.
pub(super) fn matlab_layer_name(name: &str) -> String {
    name.replace('/', "-")
}

pub(super) fn admit<'a>(
    graph: &'a Deployment<'_>,
    supplied: Option<InputSize>,
    function: &'static str,
) -> BuiltinResult<Plan<'a>> {
    let is_dag = !graph.is_sequential();
    let Some((image, rest)) = graph.nodes.split_first() else {
        return Err(invalid(function, "the deployment contains no layers"));
    };
    let Op::Input { shapes } = &image.operation else {
        return Err(unsupported(
            function,
            "the host Caffe model must begin with an image input",
        ));
    };
    if is_dag
        && (image.outputs.len() != 1
            || !matches!(graph.outputs.as_slice(), [output] if output.node + 1 == graph.nodes.len() && output.port == 0)
            || rest
                .iter()
                .any(|node| matches!(node.operation, Op::Input { .. }) || node.outputs.len() != 1))
    {
        return Err(unsupported(
            function,
            match &graph.name {
                Some(name) => format!(
                    "host Caffe DAG '{name}' requires one image source and one terminal data output"
                ),
                None => "the host Caffe DAG requires one image source and one terminal data output"
                    .into(),
            },
        ));
    }
    let input = InputSize::resolve(shapes[0], supplied, function)?;
    let mut steps = Vec::with_capacity(rest.len());
    let geometry = DenseInput::Image {
        height: input.geometry.height,
        width: input.geometry.width,
        channels: input.geometry.channels,
    };
    // A convolution writes an explicit image channel axis. A grayscale
    // image can start as SS, so joining a convolution and untouched input
    // would need a separate singleton-axis alignment step.
    let mut produced = vec![(geometry, input.geometry.channels == 3, false)];
    let mut connections = is_dag.then(Vec::new);
    let names = graph
        .nodes
        .iter()
        .map(|node| matlab_layer_name(&node.name))
        .collect::<std::collections::BTreeSet<_>>();
    if names.len() != graph.nodes.len() {
        return Err(invalid(
            function,
            "two Caffe layer names map to the same layer name after '/' becomes '-'",
        ));
    }
    for node in rest {
        let route = |producer: &super::deployment::Producer| {
            produced
                .get(producer.node)
                .filter(|_| producer.port == 0)
                .copied()
                .ok_or_else(|| {
                    unsupported(
                        function,
                        "the host Caffe model requires an earlier single-output data producer",
                    )
                })
        };
        let [first, ..] = node.inputs.as_slice() else {
            return Err(unsupported(
                function,
                "the host Caffe model contains an unbound data layer",
            ));
        };
        let (mut geometry, mut bgr_input, mut materialized_channel) = route(first)?;
        let source_rank = if matches!(geometry, DenseInput::Image { .. }) {
            4
        } else {
            2
        };
        let operation = &node.operation;
        let step = match *operation {
            Op::Relu {
                negative_slope: 0.0,
            } => Step::Relu,
            Op::Dropout { probability } => Step::Dropout(f64::from(probability)),
            // SoftmaxLayer uses the channel label after H/W/C mapping.
            Op::Softmax { axis }
                if !bgr_input
                    && (axis == 1 || axis == 1 - source_rank)
                    && (!is_dag
                        || matches!(
                            geometry,
                            DenseInput::Vector(_)
                                | DenseInput::Image {
                                    height: 1,
                                    width: 1,
                                    ..
                                }
                        )) =>
            {
                Step::Softmax
            }
            Op::InnerProduct {
                outputs,
                bias: true,
                transpose: false,
                axis,
            } if axis == 1 || axis == 1 - source_rank => {
                let dense = Dense {
                    input: geometry,
                    outputs,
                    bgr_input,
                };
                bgr_input = false;
                materialized_channel = false;
                geometry = DenseInput::Vector(outputs); // Caffe preserves only N and the output width.
                Step::Dense(dense)
            }
            Op::Convolution {
                outputs,
                kernel,
                stride,
                pad,
                dilation,
                groups,
                bias,
            } => {
                let DenseInput::Image {
                    height,
                    width,
                    channels,
                } = geometry
                else {
                    return Err(unsupported(
                        function,
                        "Convolution requires a spatial image input",
                    ));
                };
                geometry =
                    admit_spatial_output(operation, [height, width, channels], node.at, function)?;
                let group_spec = (groups > 1).then(|| GroupSpec {
                    count: NonZeroUsize::new(groups).expect("admitted group count"),
                    channels_per_group: NonZeroUsize::new(channels / groups)
                        .expect("admitted input channels per group"),
                    input_order: if bgr_input {
                        InputChannelOrder::RgbToBgr
                    } else {
                        InputChannelOrder::Natural
                    },
                });
                let conv = Conv {
                    spec: Spec {
                        kernel,
                        stride,
                        dilation,
                        pad: [pad[0], pad[0], pad[1], pad[1]],
                        same: false,
                        filters: outputs,
                        has_bias: bias,
                        groups: group_spec,
                    },
                    channels,
                    bgr_input,
                };
                bgr_input = false;
                materialized_channel = true;
                Step::Conv(conv)
            }
            Op::Pooling {
                average,
                kernel,
                stride,
                pad,
            } => {
                let DenseInput::Image {
                    height,
                    width,
                    channels,
                } = geometry
                else {
                    return Err(unsupported(
                        function,
                        "Pooling requires a spatial image input",
                    ));
                };
                geometry =
                    admit_spatial_output(operation, [height, width, channels], node.at, function)?;
                Step::Pool(pool::Spec::ceil_clipped(
                    kernel.unwrap_or([height, width]),
                    stride,
                    pad,
                    average,
                ))
            }
            Op::Sum { ref coefficients } if is_dag => {
                if coefficients.iter().any(|&value| value != 1.0) {
                    return Err(unsupported(
                        function,
                        "the host Caffe DAG requires unit Eltwise SUM coefficients",
                    ));
                }
                for source in &node.inputs[1..] {
                    let (source_geometry, source_bgr, source_channel) = route(source)?;
                    if (source_geometry, source_bgr) != (geometry, bgr_input) {
                        return Err(invalid(
                            function,
                            "Eltwise SUM inputs must match in shape and channel order",
                        ));
                    }
                    if source_channel != materialized_channel
                        && matches!(geometry, DenseInput::Image { channels: 1, .. })
                    {
                        return Err(unsupported(
                            function,
                            "Eltwise SUM cannot join implicit and explicit grayscale channel axes",
                        ));
                    }
                }
                Step::Sum(node.inputs.len())
            }
            Op::Concat { axis } if is_dag && (axis == 1 || axis == -3) => {
                let DenseInput::Image {
                    height,
                    width,
                    mut channels,
                } = geometry
                else {
                    return Err(unsupported(
                        function,
                        format!(
                            "layer '{}' cannot be imported in this profile: {operation}",
                            node.name
                        ),
                    ));
                };
                for source in &node.inputs[1..] {
                    let (source_geometry, source_bgr, _) = route(source)?;
                    match source_geometry {
                        DenseInput::Image {
                            height: h,
                            width: w,
                            channels: c,
                        } if (h, w) == (height, width) && !source_bgr && !bgr_input => {
                            channels = channels.checked_add(c).ok_or_else(|| {
                                invalid(function, "Concat channel count overflows")
                            })?;
                        }
                        _ => {
                            return Err(invalid(
                                function,
                                "Concat inputs must be images of the same height and width after a learned layer",
                            ))
                        }
                    }
                }
                geometry = DenseInput::Image {
                    height,
                    width,
                    channels,
                };
                materialized_channel = true;
                Step::Concat(node.inputs.len())
            }
            _ => {
                return Err(unsupported(
                    function,
                    format!(
                        "layer '{}' cannot be imported in this profile: {operation}",
                        node.name
                    ),
                ))
            }
        };
        if let Some(edges) = &mut connections {
            let layer_name = matlab_layer_name(&node.name);
            let destinations = if let Step::Sum(count) | Step::Concat(count) = &step {
                numbered_input_names(*count, function)?
                    .into_iter()
                    .map(|port| format!("{layer_name}/{port}"))
                    .collect::<Vec<_>>()
            } else {
                vec![layer_name]
            };
            if matches!(&step, Step::Sum(_) | Step::Concat(_))
                && destinations
                    .iter()
                    .any(|dest| names.contains(dest.as_str()))
            {
                return Err(invalid(
                    function,
                    "a layer name conflicts with a numbered Eltwise SUM or Concat endpoint",
                ));
            }
            for (source, destination) in node.inputs.iter().zip(destinations) {
                edges.push((
                    matlab_layer_name(&graph.nodes[source.node].name),
                    destination,
                ));
            }
        }
        produced.push((geometry, bgr_input, materialized_channel));
        steps.push((node.name.as_ref(), step));
    }
    let (final_geometry, bgr_input, _) = *produced.last().expect("image source");
    if bgr_input {
        return Err(unsupported(
            function,
            "an RGB deployment requires a Convolution or InnerProduct to map Caffe's BGR channels",
        ));
    }
    Ok(Plan {
        input,
        name: &image.name,
        steps,
        connections,
        final_geometry,
    })
}

impl Plan<'_> {
    pub(super) fn sources(&self) -> impl Iterator<Item = (&str, &'static str, Option<Learnables>)> {
        std::iter::once((self.name, "Input", None)).chain(self.steps.iter().map(|(name, step)| {
            let (kind, dense) = match *step {
                Step::Relu => ("ReLU", None),
                Step::Dropout(_) => ("Dropout", None),
                Step::Softmax => ("Softmax", None),
                Step::Dense(dense) => ("InnerProduct", Some(Learnables::Dense(dense))),
                Step::Conv(conv) => ("Convolution", Some(Learnables::Conv(conv))),
                Step::Pool(_) => ("Pooling", None),
                Step::Sum(_) => ("Eltwise", None),
                Step::Concat(_) => ("Concat", None),
            };
            (*name, kind, dense)
        }))
    }

    pub(super) fn image_geometry(&self) -> [usize; 3] {
        let size = &self.input.geometry;
        [size.height, size.width, size.channels]
    }

    pub(super) fn connections(
        &self,
        classification_output: Option<&str>,
        function: &'static str,
    ) -> BuiltinResult<Option<Value>> {
        let Some(edges) = &self.connections else {
            return Ok(None);
        };
        let count = edges.len() + usize::from(classification_output.is_some());
        let mut sources = Vec::with_capacity(count);
        let mut destinations = Vec::with_capacity(count);
        for (source, dest) in edges {
            sources.push(source.clone());
            destinations.push(dest.clone());
        }
        if let Some(name) = classification_output {
            let (last, _) = self.steps.last().expect("classification requires Softmax");
            sources.push(matlab_layer_name(last));
            destinations.push(name.to_string());
        }
        topology::connection_rows(sources, destinations, function).map(Some)
    }

    pub(super) fn classification_channels(
        &self,
        name: &str,
        function: &'static str,
    ) -> BuiltinResult<usize> {
        if !matches!(self.steps.last(), Some((_, Step::Softmax))) {
            return Err(unsupported(
                function,
                "a classification deployment must end with channel Softmax",
            ));
        }
        if self.sources().any(|(layer, _, _)| layer == name) {
            return Err(invalid(
                function,
                format!("source layer '{name}' conflicts with the classification output"),
            ));
        }
        match self.final_geometry {
            DenseInput::Vector(width)
            | DenseInput::Image {
                height: 1,
                width: 1,
                channels: width,
            } => Ok(width),
            _ => Err(unsupported(
                function,
                "Softmax must consume scores from a trained InnerProduct",
            )),
        }
    }
}

pub(super) fn publish(
    plan: Plan<'_>,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    let _entry = runtime.map(RuntimeContext::enter);
    let connections = plan.connections(None, FUNCTION)?;
    // A chain that ends in channel Softmax on class scores gains the
    // documented classification output named 'output', with placeholder
    // classes class1..classN (R2026a importCaffeLayers digitsnet example).
    let output_classes = connections
        .is_none()
        .then(|| {
            plan.classification_channels(LAYERS_OUTPUT_NAME, FUNCTION)
                .ok()
        })
        .flatten();
    let mut values = materialize(plan, None, FUNCTION, |_, has_bias| {
        let empty = Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("empty weights"));
        Ok((empty.clone(), has_bias.then_some(empty)))
    })?;
    let Some(connections) = connections else {
        if let Some(count) = output_classes {
            values.push(placeholder_classification_output(count)?);
        }
        return layer_collection::layer_row(runtime, &values, FUNCTION);
    };
    // Prove that the ordinary host consumer can bind this graph's input
    // ports and parameter geometry. Import only publishes blank learnables;
    // any initialization effects belong to the subsequent dlnetwork call.
    let (_, Some(dag)) = topology::Topology::for_dlnetwork(&values, Some(&connections), FUNCTION)?
    else {
        return Err(unsupported(
            FUNCTION,
            "expected a fully wired host Caffe DAG",
        ));
    };
    parameters::view_layers_with_dag(&values, Some(&dag), FUNCTION)?;
    let graph = layer_graph_from_layers(runtime, &values, Some(&connections), FUNCTION)?;
    RootedValue::in_optional_context(graph, runtime)
}

const LAYERS_OUTPUT_NAME: &str = "output";

fn placeholder_classification_output(count: usize) -> BuiltinResult<Value> {
    let names = (1..=count)
        .map(|index| format!("class{index}"))
        .collect::<Vec<_>>();
    let labels = runmat_value::StringArray::new(names, vec![count, 1])
        .map_err(|error| invalid(FUNCTION, error.to_string()))?;
    let classes = super::super::classification::imported_classes(
        Some(&Value::StringArray(labels)),
        count,
        FUNCTION,
    )?;
    layer_object(
        K::ClassificationOutput.class(),
        "Classification Output",
        vec![("Classes", classes)],
        BTreeMap::from([(O::Name, Value::string(LAYERS_OUTPUT_NAME))]),
        FUNCTION,
    )
}

/// Both import paths materialize exactly the same admitted layer metadata.
/// The caller selects empty learnables or exact checked checkpoint tensors.
fn materialize(
    plan: Plan<'_>,
    mean: Option<Value>,
    function: &'static str,
    mut parameters: impl FnMut(&str, bool) -> BuiltinResult<(Value, Option<Value>)>,
) -> BuiltinResult<Vec<Value>> {
    let options = |name: &str| BTreeMap::from([(O::Name, Value::string(matlab_layer_name(name)))]);
    let mut values = Vec::with_capacity(plan.steps.len() + 1);
    let mut input_options = options(plan.name);
    if let Some(mean) = mean {
        input_options.insert(O::Normalization, Value::string("zerocenter"));
        input_options.insert(O::Mean, mean);
    } else {
        input_options.insert(O::Normalization, Value::string("none"));
    }
    values.push(image_input::from_image_size(
        &plan.input.geometry,
        plan.input.row,
        input_options,
        function,
    )?);
    for (name, step) in plan.steps {
        let (kind, label, properties) = match step {
            Step::Relu => (K::Relu, "ReLU", vec![]),
            Step::Dropout(probability) => (
                K::Dropout,
                "Dropout",
                vec![("Probability", Value::Num(probability))],
            ),
            Step::Softmax => (K::Softmax, "Softmax", vec![]),
            Step::Dense(Dense { input, outputs, .. }) => {
                // Admit the feature extent without assigning any parameter.
                input
                    .width()
                    .ok_or_else(|| invalid(function, "InnerProduct input width overflows"))?;
                let (weights, bias) = parameters(name, true)?;
                let bias = bias.ok_or_else(|| invalid(function, "InnerProduct Bias is missing"))?;
                let mut options = options(name);
                options.extend([
                    (O::Weights, weights),
                    (O::Bias, bias),
                    (O::InputSize, character_row("auto")),
                    (
                        O::OperationDimension,
                        character_row(
                            DeepLearningDenseOperationDimension::SpatialChannel.canonical_name(),
                        ),
                    ),
                ]);
                values.push(fully_connected_object(outputs, options, function)?);
                continue;
            }
            Step::Conv(conv) => {
                let (weights, bias) = parameters(name, conv.spec.has_bias)?;
                values.push(convolution_2d(
                    conv.spec,
                    conv.channels,
                    &matlab_layer_name(name),
                    weights,
                    bias,
                    function,
                )?);
                continue;
            }
            Step::Pool(spec) => {
                values.push(pooling_2d(spec, &matlab_layer_name(name), function)?);
                continue;
            }
            Step::Sum(count) => {
                values.push(addition_layer(
                    count,
                    &matlab_layer_name(name),
                    AdditionAccumulator::PositiveZero,
                    function,
                )?);
                continue;
            }
            Step::Concat(count) => {
                let properties =
                    crate::builtins::deep_learning::graph::addition_ports(count, function)?
                        .into_iter()
                        .collect::<Vec<_>>();
                values.push(layer_object(
                    K::DepthConcatenation.class(),
                    "Depth concatenation",
                    properties,
                    options(name),
                    function,
                )?);
                continue;
            }
        };
        values.push(layer_object(
            kind.class(),
            label,
            properties,
            options(name),
            function,
        )?);
    }
    Ok(values)
}

#[cfg(test)]
pub(super) fn materialize_weighted(
    plan: Plan<'_>,
    source: &super::checkpoint::Checkpoint<'_>,
    function: &'static str,
) -> BuiltinResult<Vec<Value>> {
    let bound = super::checkpoint::bind(&plan, source, function)?;
    materialize_bound(plan, &bound, None, function)
}

pub(super) fn materialize_bound(
    plan: Plan<'_>,
    bound: &super::checkpoint::Bound<'_>,
    mean: Option<Value>,
    function: &'static str,
) -> BuiltinResult<Vec<Value>> {
    materialize(plan, mean, function, |name, _| {
        let (weights, bias) = bound.parameters(name, function)?;
        Ok((Value::Tensor(weights), bias.map(Value::Tensor)))
    })
}

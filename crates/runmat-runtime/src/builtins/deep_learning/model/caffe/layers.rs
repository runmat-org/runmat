//! Admit an exactly mapped sequential deployment before allocating layer objects.
use std::collections::BTreeMap;

use runmat_builtins::{
    DeepLearningDenseOperationDimension, DeepLearningLayerKind as K, DeepLearningLayerOption as O,
};
use runmat_value::{Tensor, Value};

use crate::{
    builtins::deep_learning::{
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
    execution::host::{conv::spatial::Spec, pooling::spatial as pool},
    input_spec::ImageInputSize,
    layer_collection,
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
}

#[derive(Clone, Copy)]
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
        let [kh, kw] = self.spec.kernel;
        let row = feature % kh;
        let col = (feature / kh) % kw;
        let planes = (feature / kh) / kw;
        let channel = planes % self.channels;
        let output = planes / self.channels;
        let channel = if self.bgr_input { 2 - channel } else { channel };
        // Caffe's OIHW records vary width fastest. Cross-correlation uses
        // the same filter orientation, so neither kernel axis is flipped.
        ((output * self.channels + channel) * kh + row) * kw + col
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
}

pub(super) fn admit<'a>(
    graph: &'a Deployment<'_>,
    supplied: Option<InputSize>,
    function: &'static str,
) -> BuiltinResult<Plan<'a>> {
    if !graph.is_sequential() {
        return Err(unsupported(
            function,
            match &graph.name {
                Some(name) => format!("deployment '{name}' is not a single image-input chain"),
                None => "deployment is not a single image-input chain".into(),
            },
        ));
    }
    let (image, rest) = graph.nodes.split_first().expect("admitted input chain");
    let Op::Input { shapes } = &image.operation else {
        unreachable!("sequential admission requires an image source");
    };
    let input = InputSize::resolve(shapes[0], supplied, function)?;
    let mut steps = Vec::with_capacity(rest.len());
    let mut geometry = DenseInput::Image {
        height: input.geometry.height,
        width: input.geometry.width,
        channels: input.geometry.channels,
    };
    let mut bgr_input = input.geometry.channels == 3;
    for node in rest {
        let source_rank = if matches!(geometry, DenseInput::Image { .. }) {
            4
        } else {
            2
        };
        let operation = &node.operation;
        let step = match *operation {
            Op::Relu { negative_slope } if negative_slope == 0.0 => Step::Relu,
            Op::Dropout { probability } => Step::Dropout(f64::from(probability)),
            // SoftmaxLayer uses the channel label after H/W/C mapping.
            Op::Softmax { axis } if !bgr_input && (axis == 1 || axis == 1 - source_rank) => {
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
                geometry = DenseInput::Vector(outputs); // Caffe preserves only N and the output width.
                Step::Dense(dense)
            }
            Op::Convolution {
                outputs,
                kernel,
                stride,
                pad,
                dilation,
                groups: 1,
                bias: true,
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
                let conv = Conv {
                    spec: Spec {
                        kernel,
                        stride,
                        dilation,
                        pad: [pad[0], pad[0], pad[1], pad[1]],
                        filters: outputs,
                    },
                    channels,
                    bgr_input,
                };
                bgr_input = false;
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
        steps.push((node.name.as_ref(), step));
    }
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
            };
            (*name, kind, dense)
        }))
    }

    pub(super) fn image_geometry(&self) -> [usize; 3] {
        let size = &self.input.geometry;
        [size.height, size.width, size.channels]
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
        self.steps
            .iter()
            .rev()
            .find_map(|(_, step)| match step {
                Step::Dense(dense) => Some(dense.outputs),
                _ => None,
            })
            .ok_or_else(|| {
                unsupported(
                    function,
                    "Softmax must consume scores from a trained InnerProduct",
                )
            })
    }
}

pub(super) fn publish(
    plan: Plan<'_>,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    let values = materialize(plan, None, FUNCTION, |_| {
        let empty = Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("empty weights"));
        Ok((empty.clone(), empty))
    })?;
    layer_collection::layer_row(runtime, &values, FUNCTION)
}

/// Both import paths materialize exactly the same admitted layer metadata.
/// The caller selects empty learnables or exact checked checkpoint tensors.
fn materialize(
    plan: Plan<'_>,
    mean: Option<Value>,
    function: &'static str,
    mut parameters: impl FnMut(&str) -> BuiltinResult<(Value, Value)>,
) -> BuiltinResult<Vec<Value>> {
    let options = |name: &str| BTreeMap::from([(O::Name, Value::string(name))]);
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
                let (weights, bias) = parameters(name)?;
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
                let (weights, bias) = parameters(name)?;
                values.push(convolution_2d(
                    conv.spec,
                    conv.channels,
                    name,
                    weights,
                    bias,
                    function,
                )?);
                continue;
            }
            Step::Pool(spec) => {
                values.push(pooling_2d(spec, name, function)?);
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
    materialize(plan, mean, function, |name| {
        let (weights, bias) = bound.parameters(name, function)?;
        Ok((Value::Tensor(weights), Value::Tensor(bias)))
    })
}

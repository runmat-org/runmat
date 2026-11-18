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
        layers::{fully_connected_object, image_input},
    },
    context::RuntimeContext,
    execution::RootedValue,
    BuiltinResult,
};

use super::super::{input_spec::ImageInputSize, layer_collection};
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
    pub(super) fn supplied(value: &Value) -> BuiltinResult<Self> {
        let (geometry, row) = ImageInputSize::parse(value, FUNCTION)?;
        let dims = [geometry.height, geometry.width, geometry.channels];
        if dims.iter().any(|&extent| u32::try_from(extent).is_err()) {
            return Err(invalid(
                "InputSize dimensions must fit the Caffe uint32 range",
            ));
        }
        dims.into_iter()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| invalid("InputSize exceeds addressable storage"))?;
        Ok(Self { geometry, row })
    }

    fn resolve(shape: Option<ImageShape>, supplied: Option<Self>) -> BuiltinResult<Self> {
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
                    "InputSize cannot override the dimensions declared in the .prototxt",
                ));
            }
        }
        let size = file
            .or(supplied)
            .ok_or_else(|| invalid("the deployment omits the image shape; specify InputSize"))?;
        if size.geometry.channels != 1 {
            return Err(unsupported(
                "this profile requires grayscale input; Caffe color conversion is unavailable",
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

enum Step {
    Relu,
    Dropout(f64),
    Softmax,
    Dense { outputs: usize },
}

pub(super) fn admit<'a>(
    graph: &'a Deployment<'_>,
    supplied: Option<InputSize>,
) -> BuiltinResult<Plan<'a>> {
    if !graph.is_sequential() {
        return Err(unsupported(match &graph.name {
            Some(name) => format!("deployment '{name}' is not a single image-input chain"),
            None => "deployment is not a single image-input chain".into(),
        }));
    }
    let (image, rest) = graph.nodes.split_first().expect("admitted input chain");
    let Op::Input { shapes } = &image.operation else {
        unreachable!("sequential admission requires an image source");
    };
    let input = InputSize::resolve(shapes[0], supplied)?;
    let mut steps = Vec::with_capacity(rest.len());
    let mut source_rank = 4;
    for node in rest {
        let operation = &node.operation;
        let step = match *operation {
            Op::Relu { negative_slope } if negative_slope == 0.0 => Step::Relu,
            Op::Dropout { probability } => Step::Dropout(f64::from(probability)),
            // SoftmaxLayer uses the channel label after H/W/C mapping.
            Op::Softmax { axis } if axis == 1 || axis == 1 - source_rank => Step::Softmax,
            Op::InnerProduct {
                outputs,
                bias: true,
                transpose: false,
                axis,
            } if axis == 1 || axis == 1 - source_rank => {
                source_rank = 2; // Caffe preserves N and replaces the other axes by the output width.
                Step::Dense { outputs }
            }
            _ => {
                return Err(unsupported(format!(
                    "layer '{}' cannot be imported in this profile: {operation}",
                    node.name
                )))
            }
        };
        steps.push((node.name.as_ref(), step));
    }
    Ok(Plan {
        input,
        name: &image.name,
        steps,
    })
}

pub(super) fn publish(
    plan: Plan<'_>,
    runtime: Option<&RuntimeContext>,
) -> BuiltinResult<RootedValue> {
    let options = |name: &str| BTreeMap::from([(O::Name, Value::string(name))]);
    let mut values = Vec::with_capacity(plan.steps.len() + 1);
    let mut input_options = options(plan.name);
    input_options.insert(O::Normalization, Value::string("none"));
    values.push(image_input::from_image_size(
        &plan.input.geometry,
        plan.input.row,
        input_options,
        FUNCTION,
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
            Step::Dense { outputs } => {
                let empty =
                    Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("empty weights"));
                let mut options = options(name);
                options.extend([
                    (O::Weights, empty.clone()),
                    (O::Bias, empty),
                    (O::InputSize, character_row("auto")),
                    (
                        O::OperationDimension,
                        character_row(
                            DeepLearningDenseOperationDimension::SpatialChannel.canonical_name(),
                        ),
                    ),
                ]);
                values.push(fully_connected_object(outputs, options, FUNCTION)?);
                continue;
            }
        };
        values.push(layer_object(
            kind.class(),
            label,
            properties,
            options(name),
            FUNCTION,
        )?);
    }
    layer_collection::layer_row(runtime, &values, FUNCTION)
}

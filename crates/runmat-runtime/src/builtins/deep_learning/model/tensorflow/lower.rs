//! Lower bounded read-only chains through canonical layer owners.
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};

use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption as O};
use runmat_value::{NumericStorage, Tensor, Value};

use super::super::protobuf::ReadError;
use super::checkpoint;
use super::constants::{reshape_dimensions, Constant, MAX_TENSOR_BYTES};
use super::proto::{
    boolean, control_name, shape, DType, Endpoint, EndpointShape, Float, Model, Node, Nodes,
    Reference,
};
use super::restore::{self, Resource};
use super::spatial::{self, Geometry};
use crate::builtins::deep_learning::{
    layer_helpers::layer_object,
    layers::{
        fully_connected_object_with_bias_mode, image_input,
        spatial::{convolution_2d, pooling_2d},
    },
    model::{
        execution::host::{
            conv::spatial::Spec, dense::BiasMode, pooling::spatial as pool,
            spatial::image_feature_count,
        },
        input_spec::ImageInputSize,
    },
};
use crate::{context::RuntimeContext, execution::RootedValue, BuiltinResult};
use ReadError::{Invalid, Unsupported};

type Result<T> = std::result::Result<T, ReadError>;
const MAX_DEPENDENCY_DEPTH: usize = 96;
const MAX_FUNCTION_DEPTH: usize = 12;
const MAX_LIVE_NODES: usize = 4096;
const MAX_LAYER_COUNT: usize = 128;
const MAX_CLASSES: usize = 4096;
const MAX_CONSTANT_AND_WEIGHT_BYTES: usize = 16 * 1024 * 1024;
const MAX_FUNCTION_BYTES_EXPANDED: usize = 32 * 1024 * 1024;

enum Parameter<'a> {
    Frozen(Tensor),
    Checkpoint {
        resource: Rc<Resource<'a>>,
        target: ParameterTarget,
    },
}

#[derive(Clone, Copy)]
enum ParameterTarget {
    Linear([usize; 2]),
    Hwio([usize; 4]),
    SpatialBias([usize; 3]),
}

impl ParameterTarget {
    fn shape(&self) -> &[usize] {
        match self {
            Self::Linear(shape) => shape,
            Self::Hwio(shape) => shape,
            Self::SpatialBias(shape) => shape,
        }
    }

    fn tensor(self, source: Cow<'_, NumericStorage>) -> Result<Tensor> {
        let data = match self {
            Self::Linear(_) | Self::SpatialBias(_) => source.into_owned(),
            Self::Hwio(shape) => spatial::hwio(&source, shape)?,
        };
        Tensor::from_numeric_storage(data, self.shape().to_vec())
            .map_err(|_| Invalid("invalid TensorFlow parameter tensor"))
    }
}

enum Step<'a> {
    Dense {
        weights: Parameter<'a>,
        bias: Option<Parameter<'a>>,
    },
    Conv {
        geometry: Spec,
        channels: usize,
        weights: Parameter<'a>,
        bias: Option<Parameter<'a>>,
    },
    /// AvgPool or MaxPool, published as averagePooling2dLayer or
    /// maxPooling2dLayer as MATLAB's importer does.
    Pool(pool::Spec),
    FlattenImage,
    Relu,
    Softmax,
}

impl<'a> Step<'a> {
    fn parameters(&mut self) -> [Option<&mut Parameter<'a>>; 2] {
        match self {
            Self::Dense { weights, bias } | Self::Conv { weights, bias, .. } => {
                [Some(weights), bias.as_mut()]
            }
            _ => [None, None],
        }
    }
}

pub(super) enum Output<'a> {
    None,
    Regression,
    Classification(Option<&'a Value>),
}

pub(super) struct Plan<'a> {
    pub input: Endpoint<'a>,
    pub output: Endpoint<'a>,
    input_geometry: Geometry,
    output_geometry: Geometry,
    steps: Vec<Step<'a>>,
}

#[derive(Clone)]
enum Operand<'a> {
    Flow(Flow),
    Constant(Rc<Constant>),
    Variable(Rc<Resource<'a>>),
    Resource(Rc<Resource<'a>>),
}

impl Operand<'_> {
    fn dtype(&self) -> DType {
        match self {
            Self::Flow(flow) => DType::Real(flow.dtype),
            Self::Constant(constant) => DType::Real(constant.dtype),
            Self::Variable(resource) => DType::Real(resource.dtype),
            Self::Resource(_) => DType::Resource,
        }
    }

    fn parameter_shape(&self) -> Option<&[usize]> {
        match self {
            Self::Constant(constant) => Some(&constant.dims),
            Self::Variable(resource) => Some(&resource.shape),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct Flow {
    index: usize,
    geometry: Geometry,
    dtype: Float,
}

struct Scope<'a, 'scope> {
    nodes: &'scope Nodes<'a>,
    arguments: Option<BTreeMap<&'a str, Operand<'a>>>,
    active: BTreeSet<&'a str>,
    result: BTreeMap<&'a str, (&'static str, Operand<'a>)>,
    checked_controls: BTreeSet<&'a str>,
}

impl<'a, 'scope> Scope<'a, 'scope> {
    fn new(nodes: &'scope Nodes<'a>, arguments: Option<BTreeMap<&'a str, Operand<'a>>>) -> Self {
        Self {
            nodes,
            arguments,
            active: BTreeSet::new(),
            result: BTreeMap::new(),
            checked_controls: BTreeSet::new(),
        }
    }
}

struct Lowering<'a, 'graph> {
    model: &'graph Model<'a>,
    placeholder: &'a str,
    image_size: Option<&'graph ImageInputSize>,
    input_geometry: Option<Geometry>,
    steps: Vec<Step<'a>>,
    calls: Vec<&'a str>,
    node_count: usize,
    constant_bytes: usize,
    function_bytes: usize,
    flow_index: usize,
    resources: Option<restore::Bindings<'a>>,
    variables_read: BTreeSet<&'a str>,
    variables_used: BTreeSet<&'a str>,
}

pub(super) fn admit<'a>(
    model: &Model<'a>,
    image_size: Option<&ImageInputSize>,
) -> Result<Plan<'a>> {
    let Reference::Graph(placeholder) = Reference::decode(model.input.reference, false)? else {
        unreachable!("GraphDef input")
    };
    let mut lowering = Lowering {
        model,
        placeholder,
        image_size,
        input_geometry: None,
        steps: Vec::new(),
        calls: Vec::new(),
        node_count: 0,
        constant_bytes: MAX_CONSTANT_AND_WEIGHT_BYTES,
        function_bytes: MAX_FUNCTION_BYTES_EXPANDED,
        flow_index: 0,
        resources: None,
        variables_read: BTreeSet::new(),
        variables_used: BTreeSet::new(),
    };
    let mut scope = Scope::new(&model.graph.nodes, None);
    let Operand::Flow(tail) = lowering.resolve(&mut scope, model.output.reference, 0)? else {
        return Err(Unsupported(
            "TensorFlow serving result must depend on its input",
        ));
    };
    if !tail.geometry.matches(model.output.shape) || tail.dtype != model.output.dtype {
        return Err(Invalid(
            "TensorFlow graph result disagrees with signature shape or dtype",
        ));
    }
    if tail.index != lowering.flow_index
        || !lowering.steps.iter().any(|step| {
            matches!(
                step,
                Step::Dense { .. } | Step::Conv { .. } | Step::FlattenImage
            )
        })
    {
        return Err(Unsupported(
            "expected a TensorFlow chain with MatMul, Conv2D or image flatten",
        ));
    }
    if lowering.variables_read != lowering.variables_used {
        return Err(Unsupported(
            "TensorFlow serving resource reads must bind imported learnables",
        ));
    }
    Ok(Plan {
        input: model.input,
        output: model.output,
        input_geometry: lowering
            .input_geometry
            .ok_or(Invalid("TensorFlow graph did not consume its input"))?,
        output_geometry: tail.geometry,
        steps: lowering.steps,
    })
}

impl<'a> Lowering<'a, '_> {
    fn resolve(
        &mut self,
        scope: &mut Scope<'a, '_>,
        reference: &'a str,
        depth: usize,
    ) -> Result<Operand<'a>> {
        if depth >= MAX_DEPENDENCY_DEPTH {
            return Err(Unsupported(
                "TensorFlow serving dependency depth exceeds its bound",
            ));
        }
        let (key, port) = match Reference::decode(reference, scope.arguments.is_some())? {
            Reference::Graph(key) => (key, None),
            Reference::Result { producer, output } => (producer, Some(output)),
            Reference::Argument(name) => {
                return scope
                    .arguments
                    .as_ref()
                    .and_then(|args| args.get(name))
                    .cloned()
                    .ok_or(Invalid("missing TensorFlow function argument"))
            }
        };
        self.resolve_node(scope, key, port, depth)
    }

    fn enter_node(&mut self, scope: &mut Scope<'a, '_>, key: &'a str, depth: usize) -> Result<()> {
        if depth >= MAX_DEPENDENCY_DEPTH {
            return Err(Unsupported(
                "TensorFlow serving dependency depth exceeds its bound",
            ));
        }
        self.node_count += 1;
        if self.node_count > MAX_LIVE_NODES {
            return Err(Unsupported(
                "TensorFlow serving slice exceeds the node limit",
            ));
        }
        if !scope.active.insert(key) {
            return Err(Invalid("cycle in TensorFlow serving dependencies"));
        }
        Ok(())
    }

    fn resolve_node(
        &mut self,
        scope: &mut Scope<'a, '_>,
        key: &'a str,
        port: Option<&str>,
        depth: usize,
    ) -> Result<Operand<'a>> {
        if let Some(&(expected, ref result)) = scope.result.get(key) {
            check_result_port(port, expected)?;
            return Ok(result.clone());
        }
        self.enter_node(scope, key, depth)?;
        let node = scope.nodes.get(key)?;
        debug_assert_eq!(key, node.name);
        let (expected, attributes) = match node.op {
            "Placeholder" => ("output", &["dtype", "shape"][..]),
            "Const" => ("output", &["dtype", "value"][..]),
            "PartitionedCall" | "StatefulPartitionedCall" => {
                node.check_call()?;
                (
                    "output",
                    &[
                        "Tin",
                        "Tout",
                        "f",
                        "config",
                        "config_proto",
                        "executor_type",
                    ][..],
                )
            }
            "Identity" => ("output", &["T"][..]),
            "MatMul" => (
                "product",
                &["T", "transpose_a", "transpose_b", "grad_a", "grad_b"][..],
            ),
            "Conv2D" => ("output", spatial::CONV_ATTRIBUTES),
            "Reshape" => ("output", &["T", "Tshape"][..]),
            "AvgPool" | "MaxPool" => ("output", spatial::AVG_POOL_ATTRIBUTES),
            "Relu" => ("activations", &["T"][..]),
            "Softmax" => ("softmax", &["T"][..]),
            "BiasAdd" => ("output", &["T", "data_format"][..]),
            "VarHandleOp" => (
                "resource",
                &[
                    "dtype",
                    "shape",
                    "container",
                    "shared_name",
                    "debug_name",
                    "allowed_devices",
                ][..],
            ),
            "ReadVariableOp" => ("value", &["dtype"][..]),
            _ => {
                return Err(Unsupported(
                    "unsupported operator in TensorFlow serving computation",
                ))
            }
        };
        check_result_port(port, expected)?;
        node.check_attributes(attributes)?;
        let (data, controls) = node.edges()?;
        // The only admitted reshape metadata is a two-word shape Const in
        // this scope. Do not route integer shape tensors through data flows.
        let (data, reshape) = if node.op == "Reshape" {
            let [_, dimensions] = data else {
                return Err(Invalid("TensorFlow Reshape requires a tensor and a shape"));
            };
            let dtype = node
                .attribute("Tshape", 6)?
                .map(|value| value.varint())
                .transpose()?
                .unwrap_or(3);
            let dims = self.reshape_shape(scope, dimensions, dtype, depth + 1)?;
            (&data[..1], Some(dims))
        } else {
            (data, None)
        };
        let values = data
            .iter()
            .map(|input| self.resolve(scope, input, depth + 1))
            .collect::<Result<Vec<_>>>()?;
        for control in controls {
            self.control(scope, control_name(control)?, depth + 1)?;
        }
        let result = match node.op {
            "Placeholder" => {
                if scope.arguments.is_some() || key != self.placeholder || !values.is_empty() {
                    return Err(Invalid("TensorFlow serving graph uses an undeclared feed"));
                }
                let dims = shape(
                    node.attribute("shape", 7)?
                        .ok_or(Invalid("TensorFlow serving Placeholder has no shape"))?
                        .bytes()?,
                )?;
                let dtype = dtype(&node, "dtype")?;
                if dtype != self.model.input.dtype {
                    return Err(Invalid(
                        "TensorFlow Placeholder disagrees with the serving input",
                    ));
                }
                let geometry = Geometry::input(
                    self.model.input.shape,
                    EndpointShape::decode(&dims)?,
                    self.image_size,
                )?;
                self.input_geometry = Some(geometry);
                Operand::Flow(Flow {
                    index: 0,
                    geometry,
                    dtype,
                })
            }
            "Const" => Operand::Constant(Rc::new(Constant::from_node(
                &node,
                &mut self.constant_bytes,
            )?)),
            "PartitionedCall" | "StatefulPartitionedCall" => self.call(&node, values, depth)?,
            "VarHandleOp" => {
                if scope.arguments.is_some() || !node.inputs.is_empty() {
                    return Err(Unsupported(
                        "only top-level TensorFlow resource captures are admitted",
                    ));
                }
                if self.resources.is_none() {
                    self.resources = Some(restore::bind(self.model, &mut self.function_bytes)?);
                }
                Operand::Resource(
                    self.resources
                        .as_ref()
                        .and_then(|bindings| bindings.get(key))
                        .cloned()
                        .ok_or(Invalid(
                            "TensorFlow serving resource has no exact checkpoint assignment",
                        ))?,
                )
            }
            "ReadVariableOp" => {
                let [Operand::Resource(resource)] = values.as_slice() else {
                    return Err(Unsupported(
                        "TensorFlow ReadVariableOp requires one bound resource",
                    ));
                };
                if dtype(&node, "dtype")? != resource.dtype {
                    return Err(Invalid(
                        "TensorFlow ReadVariableOp dtype disagrees with its resource",
                    ));
                }
                self.variables_read.insert(resource.key);
                Operand::Variable(resource.clone())
            }
            "Identity" => {
                let [value] = values.as_slice() else {
                    return Err(Invalid("TensorFlow Identity requires one operand"));
                };
                if node.dtype("T")? != value.dtype() {
                    return Err(Invalid(
                        "TensorFlow Identity dtype disagrees with its operand",
                    ));
                }
                value.clone()
            }
            "MatMul" => {
                let [Operand::Flow(left), right] = values.as_slice() else {
                    return Err(Unsupported(
                        "TensorFlow MatMul requires features and a kernel",
                    ));
                };
                let Geometry::Feature(features) = left.geometry else {
                    return Err(Unsupported("TensorFlow MatMul requires a feature input"));
                };
                let dtype = dtype(&node, "T")?;
                if left.dtype != dtype || right.dtype() != DType::Real(dtype) {
                    return Err(Invalid("TensorFlow MatMul operand type differs from T"));
                }
                for key in ["transpose_a", "transpose_b"] {
                    if node
                        .attribute(key, 5)?
                        .map(boolean)
                        .transpose()?
                        .unwrap_or(false)
                    {
                        return Err(Unsupported("transposed TensorFlow MatMul is unsupported"));
                    }
                }
                // These legacy MatMul attrs affect TensorFlow's gradient
                // specialization, not its numerical forward operation.
                for key in ["grad_a", "grad_b"] {
                    if node
                        .attribute(key, 5)?
                        .map(boolean)
                        .transpose()?
                        .unwrap_or(false)
                    {
                        return Err(Unsupported(
                            "specialized TensorFlow MatMul gradient metadata",
                        ));
                    }
                }
                let Some(&[inputs, outputs]) = right.parameter_shape() else {
                    return Err(Invalid("TensorFlow MatMul kernel must be rank two"));
                };
                if inputs != features {
                    return Err(Invalid(
                        "TensorFlow MatMul kernel width disagrees with feature input",
                    ));
                }
                self.require_tail(*left)?;
                // TensorFlow row-major [inputs, outputs] and canonical
                // column-major [outputs, inputs] have the same word order.
                let kernel =
                    self.parameter(right, ParameterTarget::Linear([outputs, inputs]), dtype)?;
                self.append(
                    Step::Dense {
                        weights: kernel,
                        bias: None,
                    },
                    Geometry::Feature(outputs),
                    dtype,
                )
            }
            "Conv2D" => {
                let [Operand::Flow(input), filter] = values.as_slice() else {
                    return Err(Unsupported(
                        "TensorFlow Conv2D requires an image and a filter",
                    ));
                };
                let Geometry::Image(image @ [_, _, channels]) = input.geometry else {
                    return Err(Unsupported(
                        "TensorFlow Conv2D requires an NHWC image input",
                    ));
                };
                let dtype = dtype(&node, "T")?;
                if dtype != input.dtype || filter.dtype() != DType::Real(dtype) {
                    return Err(Invalid("TensorFlow Conv2D operand type differs from T"));
                }
                let hwio = filter
                    .parameter_shape()
                    .and_then(|shape| shape.try_into().ok())
                    .ok_or(Invalid(
                        "TensorFlow Conv2D requires a rank-four HWIO filter",
                    ))?;
                self.require_tail(*input)?;
                let (geometry, output) = spatial::convolution(&node, image, hwio)?;
                let weights = self.parameter(filter, ParameterTarget::Hwio(hwio), dtype)?;
                self.append(
                    Step::Conv {
                        geometry,
                        channels,
                        weights,
                        bias: None,
                    },
                    output,
                    dtype,
                )
            }
            "AvgPool" | "MaxPool" => {
                let [Operand::Flow(input)] = values.as_slice() else {
                    return Err(Unsupported("TensorFlow pooling requires one image input"));
                };
                let Geometry::Image(image) = input.geometry else {
                    return Err(Unsupported(
                        "TensorFlow AvgPool requires an NHWC image input",
                    ));
                };
                let dtype = dtype(&node, "T")?;
                if dtype != input.dtype {
                    return Err(Invalid("TensorFlow AvgPool operand type differs from T"));
                }
                self.require_tail(*input)?;
                let average = node.op == "AvgPool";
                let (spec, output) = spatial::pooling(&node, image, average)?;
                self.append(Step::Pool(spec), output, dtype)
            }
            "Reshape" => {
                let [Operand::Flow(input)] = values.as_slice() else {
                    return Err(Unsupported(
                        "TensorFlow Reshape requires a serving image tensor",
                    ));
                };
                let Geometry::Image([h, w, c]) = input.geometry else {
                    return Err(Unsupported(
                        "TensorFlow Reshape only supports flattening NHWC images",
                    ));
                };
                let dtype = dtype(&node, "T")?;
                if dtype != input.dtype {
                    return Err(Invalid("TensorFlow Reshape input dtype differs from T"));
                }
                let features = image_feature_count([h, w], c)
                    .ok_or(Invalid("TensorFlow flattened feature width overflows"))?;
                let width = i64::try_from(features)
                    .map_err(|_| Invalid("TensorFlow flattened feature width overflows"))?;
                if reshape != Some([-1, width]) {
                    return Err(Unsupported("TensorFlow image Reshape must preserve batch with [-1, height*width*channels]"));
                }
                self.require_tail(*input)?;
                self.append(Step::FlattenImage, Geometry::Feature(features), dtype)
            }
            "BiasAdd" => {
                let [Operand::Flow(flow), offset] = values.as_slice() else {
                    return Err(Unsupported(
                        "TensorFlow BiasAdd requires a serving tensor and a bias vector",
                    ));
                };
                if node
                    .attribute("data_format", 2)?
                    .map(|value| value.bytes())
                    .transpose()?
                    .is_some_and(|value| value != b"NHWC")
                {
                    return Err(Unsupported(
                        "TensorFlow BiasAdd requires NHWC/default format",
                    ));
                }
                if dtype(&node, "T")? != flow.dtype || offset.dtype() != DType::Real(flow.dtype) {
                    return Err(Invalid("TensorFlow BiasAdd operand type differs from T"));
                }
                self.bind_bias(*flow, offset)?
            }
            "Relu" | "Softmax" => {
                let [Operand::Flow(flow)] = values.as_slice() else {
                    return Err(Unsupported("expected a TensorFlow tensor activation"));
                };
                if dtype(&node, "T")? != flow.dtype {
                    return Err(Invalid(
                        "TensorFlow activation dtype disagrees with its operand",
                    ));
                }
                self.require_tail(*flow)?;
                self.append(
                    if node.op == "Relu" {
                        Step::Relu
                    } else {
                        // Raw Softmax always normalizes the last source axis.
                        // The admitted BC and NHWC forms put channels there,
                        // so the existing softmaxLayer needs no new axis mode.
                        Step::Softmax
                    },
                    flow.geometry,
                    flow.dtype,
                )
            }
            _ => unreachable!("operator admitted above"),
        };
        scope.active.remove(key);
        scope.result.insert(key, (expected, result.clone()));
        Ok(result)
    }

    fn control(&mut self, scope: &mut Scope<'a, '_>, key: &'a str, depth: usize) -> Result<()> {
        if key.is_empty() || key.contains([':', '^']) {
            return Err(Invalid("invalid TensorFlow serving control target"));
        }
        if scope.checked_controls.contains(key) {
            return Ok(());
        }
        let node = scope.nodes.get(key)?;
        match node.op {
            "NoOp" => {
                self.enter_node(scope, key, depth)?;
                node.check_attributes(&[])?;
                let (data, controls) = node.edges()?;
                if !data.is_empty() {
                    return Err(Invalid("TensorFlow NoOp has data operands"));
                }
                for input in controls {
                    self.control(scope, control_name(input)?, depth + 1)?;
                }
                scope.active.remove(key);
            }
            "ReadVariableOp" | "PartitionedCall" | "StatefulPartitionedCall" => {
                self.resolve_node(scope, key, None, depth)?;
            }
            _ => {
                return Err(Unsupported(
                    "TensorFlow serving control dependency is not proven read-only",
                ))
            }
        }
        scope.checked_controls.insert(key);
        Ok(())
    }

    fn reshape_shape(
        &mut self,
        scope: &mut Scope<'a, '_>,
        name: &'a str,
        dtype: u64,
        depth: usize,
    ) -> Result<[i64; 2]> {
        let key = match Reference::decode(name, scope.arguments.is_some())? {
            Reference::Graph(key)
            | Reference::Result {
                producer: key,
                output: "output",
            } => key,
            _ => {
                return Err(Unsupported(
                    "TensorFlow Reshape shape must be a local Const result",
                ))
            }
        };
        self.enter_node(scope, key, depth)?;
        let dims = reshape_dimensions(&scope.nodes.get(key)?, dtype)?;
        scope.active.remove(key);
        Ok(dims)
    }

    fn parameter(
        &mut self,
        operand: &Operand<'a>,
        target: ParameterTarget,
        dtype: Float,
    ) -> Result<Parameter<'a>> {
        let bytes = target
            .shape()
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .and_then(|count| count.checked_mul(dtype.width()))
            .filter(|size| *size <= MAX_TENSOR_BYTES)
            .ok_or(Invalid(
                "TensorFlow parameter exceeds the tensor byte limit",
            ))?;
        // A frozen source was already charged on decode. A checkpoint HWIO
        // binding holds both the decoded source and the permuted destination.
        let bytes = if matches!(
            (operand, target),
            (Operand::Variable(_), ParameterTarget::Hwio(_))
        ) {
            2 * bytes
        } else {
            bytes
        };
        self.constant_bytes = self.constant_bytes.checked_sub(bytes).ok_or(Invalid(
            "TensorFlow imported learnables exceed the byte limit",
        ))?;
        match operand {
            Operand::Constant(value) => target
                .tensor(Cow::Borrowed(&value.data))
                .map(Parameter::Frozen),
            Operand::Variable(resource) => {
                if !self.variables_used.insert(resource.key) {
                    return Err(Unsupported(
                        "shared TensorFlow learnables cannot be split into independent slots",
                    ));
                }
                Ok(Parameter::Checkpoint {
                    resource: resource.clone(),
                    target,
                })
            }
            _ => Err(Invalid("TensorFlow operand does not bind a parameter")),
        }
    }

    fn bind_bias(&mut self, flow: Flow, offset: &Operand<'a>) -> Result<Operand<'a>> {
        let width = match flow.geometry {
            Geometry::Feature(width) | Geometry::Image([_, _, width]) => width,
        };
        if offset.parameter_shape() != Some(&[width][..]) {
            return Err(Invalid(
                "TensorFlow BiasAdd requires one bias value per channel",
            ));
        }
        self.require_tail(flow)?;
        let target = match (flow.geometry, self.steps.last()) {
            (Geometry::Feature(_), Some(Step::Dense { bias: None, .. })) => {
                ParameterTarget::Linear([width, 1])
            }
            (Geometry::Image(_), Some(Step::Conv { bias: None, .. })) => {
                ParameterTarget::SpatialBias([1, 1, width])
            }
            (_, Some(Step::Conv { .. } | Step::Dense { .. })) => {
                return Err(Unsupported("TensorFlow kernel already has a BiasAdd"));
            }
            _ => {
                return Err(Unsupported(
                    "TensorFlow BiasAdd requires a preceding MatMul or Conv2D",
                ))
            }
        };
        let offset = self.parameter(offset, target, flow.dtype)?;
        // Both paths add the native-precision bias once after accumulation.
        match self.steps.last_mut() {
            Some(Step::Dense { bias, .. }) => *bias = Some(offset),
            Some(Step::Conv { geometry, bias, .. }) => {
                geometry.has_bias = true;
                *bias = Some(offset);
            }
            _ => unreachable!("validated TensorFlow kernel"),
        }
        // The old producer still denotes the unmodified value. Advancing
        // the tail prevents later consumers from using the pre-bias port.
        Ok(self.advance(flow.geometry, flow.dtype))
    }

    fn require_tail(&self, flow: Flow) -> Result<()> {
        if flow.index != self.flow_index {
            return Err(Unsupported(
                "branched TensorFlow computation is unsupported",
            ));
        }
        if self.flow_index == MAX_LAYER_COUNT {
            return Err(Unsupported("TensorFlow layer count exceeds its bound"));
        }
        Ok(())
    }

    fn append(&mut self, step: Step<'a>, geometry: Geometry, dtype: Float) -> Operand<'a> {
        self.steps.push(step);
        self.advance(geometry, dtype)
    }

    fn advance(&mut self, geometry: Geometry, dtype: Float) -> Operand<'a> {
        self.flow_index += 1;
        Operand::Flow(Flow {
            index: self.flow_index,
            geometry,
            dtype,
        })
    }

    fn call(
        &mut self,
        node: &Node<'a>,
        values: Vec<Operand<'a>>,
        depth: usize,
    ) -> Result<Operand<'a>> {
        let callee = node.callee()?;
        if self.calls.len() == MAX_FUNCTION_DEPTH || self.calls.contains(&callee) {
            return Err(Unsupported(
                "recursive or over-depth TensorFlow function call",
            ));
        }
        let function = self
            .model
            .graph
            .function(callee, &mut self.function_bytes)?;
        let input_types = node.types("Tin")?;
        if input_types.len() != values.len()
            || function.inputs.len() != values.len()
            || node.types("Tout")? != [function.output.dtype]
            || function.stateful != (node.op == "StatefulPartitionedCall")
        {
            return Err(Invalid(
                "TensorFlow call signature disagrees with its function",
            ));
        }
        let mut args = BTreeMap::new();
        for ((argument, operand), dtype) in function.inputs.iter().zip(values).zip(input_types) {
            if argument.dtype != dtype || operand.dtype() != dtype {
                return Err(Invalid(
                    "TensorFlow call argument dtype disagrees with its function",
                ));
            }
            args.insert(argument.name, operand);
        }
        let mut scope = Scope::new(&function.nodes, Some(args));
        self.calls.push(callee);
        let result = self.resolve(&mut scope, function.tail, depth + 1)?;
        for control in function.controls {
            self.control(&mut scope, control, depth + 1)?;
        }
        self.calls.pop();
        if result.dtype() != function.output.dtype {
            return Err(Invalid(
                "TensorFlow function result dtype disagrees with its signature",
            ));
        }
        Ok(result)
    }
}

fn check_result_port(selected: Option<&str>, expected: &str) -> Result<()> {
    if selected.is_some_and(|name| name != expected) {
        return Err(Invalid(
            "TensorFlow FunctionDef names the wrong operator result",
        ));
    }
    Ok(())
}

fn dtype(node: &Node<'_>, property: &str) -> Result<Float> {
    Float::decode(
        node.attribute(property, 6)?
            .ok_or(Invalid("TensorFlow operator lacks a dtype"))?,
    )
}

impl Plan<'_> {
    pub(super) fn check_target(&self, output: &Output<'_>) -> Result<()> {
        if matches!(self.output_geometry, Geometry::Image(_))
            && matches!(output, Output::Classification(_))
        {
            return Err(Unsupported(
                "TensorFlow spatial output requires TargetNetwork='dlnetwork' or OutputLayerType='regression'",
            ));
        }
        Ok(())
    }

    pub(super) fn needs_checkpoint(&self) -> bool {
        self.steps.iter().any(|step| match step {
            Step::Dense { weights, bias } | Step::Conv { weights, bias, .. } => {
                matches!(weights, Parameter::Checkpoint { .. })
                    || matches!(bias, Some(Parameter::Checkpoint { .. }))
            }
            _ => false,
        })
    }

    pub(super) fn bind_checkpoint(
        &mut self,
        index: &checkpoint::Index<'_>,
        shard: &[u8],
    ) -> Result<()> {
        let mut budget = MAX_CONSTANT_AND_WEIGHT_BYTES;
        let parameters = self
            .steps
            .iter_mut()
            .flat_map(Step::parameters)
            .flatten()
            .collect::<Vec<_>>();
        let mut spans = Vec::new();
        for parameter in &parameters {
            if let Parameter::Checkpoint { resource, .. } = &**parameter {
                spans.push(index.span(
                    resource.key,
                    resource.dtype,
                    &resource.shape,
                    shard.len(),
                )?);
            }
        }
        spans.sort_unstable_by_key(|span| span.start);
        if spans.windows(2).any(|pair| pair[0].end > pair[1].start) {
            return Err(Invalid(
                "TensorFlow checkpoint learnables have overlapping shard extents",
            ));
        }
        for parameter in parameters {
            if let Parameter::Checkpoint { resource, target } = parameter {
                let value = index.numeric(
                    shard,
                    resource.key,
                    resource.dtype,
                    &resource.shape,
                    &mut budget,
                )?;
                *parameter = Parameter::Frozen(target.tensor(Cow::Owned(value.data))?);
            }
        }
        Ok(())
    }

    pub(super) fn publish(
        self,
        output: Output<'_>,
        runtime: Option<&RuntimeContext>,
        name: &'static str,
    ) -> BuiltinResult<RootedValue> {
        use super::super::{construction, imported_classes, topology};
        use runmat_types::standard::{DAG_NETWORK, DL_NETWORK};

        self.check_target(&output).map_err(super::model_error)?;
        let options = |name: String| BTreeMap::from([(O::Name, Value::string(name))]);
        let mut input = options("input".to_string());
        input.insert(O::Normalization, Value::string("none"));
        let mut layers = vec![match self.input_geometry {
            Geometry::Feature(features) => layer_object(
                K::FeatureInput.class(),
                "Feature Input",
                vec![("InputSize", Value::Num(features as f64))],
                input,
                name,
            )?,
            Geometry::Image([height, width, channels]) => image_input::from_image_size(
                &ImageInputSize {
                    height,
                    width,
                    channels,
                },
                [height, width, channels]
                    .into_iter()
                    .map(|extent| extent as f64)
                    .collect(),
                input,
                name,
            )?,
        }];
        for (position, step) in self.steps.into_iter().enumerate() {
            let layer = match step {
                Step::Dense { weights, bias } => {
                    let weights = weights.into_tensor().map_err(super::model_error)?;
                    let units = weights.shape()[0];
                    let mut options = options(format!("dense_{}", position + 1));
                    options.insert(O::Weights, Value::Tensor(weights));
                    let (bias, bias_mode) = match bias {
                        Some(bias) => (
                            Value::Tensor(bias.into_tensor().map_err(super::model_error)?),
                            BiasMode::AfterDot,
                        ),
                        None => (
                            super::super::tensor_value(vec![], vec![0, 0], name)?,
                            BiasMode::Absent,
                        ),
                    };
                    options.insert(O::Bias, bias);
                    fully_connected_object_with_bias_mode(units, options, bias_mode, name)?
                }
                Step::Conv {
                    geometry,
                    channels,
                    weights,
                    bias,
                } => convolution_2d(
                    geometry,
                    channels,
                    &format!("conv_{}", position + 1),
                    Value::Tensor(weights.into_tensor().map_err(super::model_error)?),
                    bias.map(|bias| bias.into_tensor().map(Value::Tensor))
                        .transpose()
                        .map_err(super::model_error)?,
                    name,
                )?,
                Step::Pool(spec) => {
                    let prefix = if spec.reduction == pool::Reduction::Maximum {
                        "maxpool"
                    } else {
                        "avgpool"
                    };
                    pooling_2d(spec, &format!("{prefix}_{}", position + 1), name)?
                }
                Step::FlattenImage => layer_object(
                    K::KerasFlattenCStyle.class(),
                    "Flatten",
                    vec![],
                    options(format!("flatten_{}", position + 1)),
                    name,
                )?,
                Step::Relu => layer_object(
                    K::Relu.class(),
                    "ReLU",
                    vec![],
                    options(format!("relu_{}", position + 1)),
                    name,
                )?,
                Step::Softmax => layer_object(
                    K::Softmax.class(),
                    "Softmax",
                    vec![],
                    options(format!("softmax_{}", position + 1)),
                    name,
                )?,
            };
            layers.push(layer);
        }
        let legacy_output = match output {
            Output::None => None,
            Output::Regression => Some((K::RegressionOutput, "Regression Output", vec![])),
            Output::Classification(classes) => {
                let Geometry::Feature(features) = self.output_geometry else {
                    unreachable!("validated legacy output geometry");
                };
                if features > MAX_CLASSES {
                    return Err(super::unsupported(
                        "TensorFlow classifier exceeds the class limit",
                    ));
                }
                Some((
                    K::ClassificationOutput,
                    "Classification Output",
                    vec![("Classes", imported_classes(classes, features, name)?)],
                ))
            }
        };
        let class = if let Some((kind, label, properties)) = legacy_output {
            layers.push(layer_object(
                kind.class(),
                label,
                properties,
                options("output".to_string()),
                name,
            )?);
            DAG_NETWORK
        } else {
            DL_NETWORK
        };
        let connections = topology::sequential_connections(&layers, name)?;
        let (layers, _roots) = construction::copy_layers_for_network(&layers)?;
        let network = construction::network_object_from_layer_graph(
            class,
            layers,
            Some(connections),
            BTreeMap::new(),
            name,
        )?;
        RootedValue::in_optional_context(network, runtime)
    }
}

impl Parameter<'_> {
    fn into_tensor(self) -> Result<Tensor> {
        match self {
            Self::Frozen(tensor) => Ok(tensor),
            Self::Checkpoint { .. } => Err(Invalid("TensorFlow checkpoint is not fully bound")),
        }
    }
}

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
use super::constants::{concat_axis, reshape_dimensions, Constant, MAX_TENSOR_BYTES};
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

mod metadata;
mod nodes;
mod parameters;
mod publish;
pub(super) use metadata::{keras_layers, CustomLayer, METADATA_FILE, METADATA_MAX_FILE};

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
    /// ConcatV2 of NHWC images on the channel axis or of features on the
    /// feature axis (a Keras Concatenate). From R2023a the importer
    /// publishes it as a generated custom layer with one input per operand.
    Concatenate {
        inputs: usize,
        axis: i64,
    },
    /// A Keras layer that traces to no operator at inference (named in
    /// keras_metadata.pb), published as a generated pass-through layer.
    Passthrough {
        class: String,
        config: serde_json::Value,
    },
}

impl<'a> Step<'a> {
    /// The layer name prefix the importer publishes for this step.
    fn label(&self) -> &'static str {
        match self {
            Self::Dense { .. } => "dense",
            Self::Conv { .. } => "conv",
            Self::Pool(spec) if spec.reduction == pool::Reduction::Maximum => "maxpool",
            Self::Pool(_) => "avgpool",
            Self::FlattenImage => "flatten",
            Self::Relu => "relu",
            Self::Softmax => "softmax",
            Self::Concatenate { .. } => "concat",
            Self::Passthrough { .. } => "layer",
        }
    }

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
    input_geometry: Geometry,
    output_geometry: Geometry,
    steps: Vec<Step<'a>>,
    /// The layers each step reads, as layer positions (0 is the input
    /// layer, step k is layer k + 1).
    inputs: Vec<Vec<usize>>,
    /// Per step, the name of the graph node that produced it.
    nodes: Vec<Cow<'a, str>>,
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
    /// Per step, the layer positions it reads.
    inputs: Vec<Vec<usize>>,
    /// Per step, the graph node it lowers, and the node being lowered now.
    nodes: Vec<&'a str>,
    naming: &'a str,
    /// Per flow, the layer position that produces it (flow 0 is the input).
    producers: Vec<usize>,
    /// Flows some step reads. A BiasAdd may fold only into an unread flow.
    consumed: BTreeSet<usize>,
    /// Pre-bias flows replaced by a folded BiasAdd.
    retired: BTreeSet<usize>,
    calls: Vec<&'a str>,
    node_count: usize,
    constant_bytes: usize,
    function_bytes: usize,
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
        inputs: Vec::new(),
        nodes: Vec::new(),
        naming: "",
        producers: vec![0],
        consumed: BTreeSet::new(),
        retired: BTreeSet::new(),
        calls: Vec::new(),
        node_count: 0,
        constant_bytes: MAX_CONSTANT_AND_WEIGHT_BYTES,
        function_bytes: MAX_FUNCTION_BYTES_EXPANDED,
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
    if tail.index + 1 != lowering.producers.len()
        || !lowering.steps.iter().any(|step| {
            matches!(
                step,
                Step::Dense { .. } | Step::Conv { .. } | Step::FlattenImage
            )
        })
    {
        return Err(Unsupported(
            "expected a TensorFlow graph with MatMul, Conv2D or image flatten",
        ));
    }
    if lowering.variables_read != lowering.variables_used {
        return Err(Unsupported(
            "TensorFlow serving resource reads must bind imported learnables",
        ));
    }
    Ok(Plan {
        input: model.input,
        input_geometry: lowering
            .input_geometry
            .ok_or(Invalid("TensorFlow graph did not consume its input"))?,
        output_geometry: tail.geometry,
        steps: lowering.steps,
        inputs: lowering.inputs,
        nodes: lowering.nodes.into_iter().map(Cow::Borrowed).collect(),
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

    /// Admits `flows` as the operands of a new step: each must still denote
    /// its producer's current value, and the layer count stays bounded.
    fn consume(&mut self, flows: &[Flow]) -> Result<Vec<usize>> {
        if flows.iter().any(|flow| self.retired.contains(&flow.index)) {
            return Err(Unsupported(
                "TensorFlow graph reads a kernel result before its BiasAdd",
            ));
        }
        if self.steps.len() == MAX_LAYER_COUNT {
            return Err(Unsupported("TensorFlow layer count exceeds its bound"));
        }
        self.consumed.extend(flows.iter().map(|flow| flow.index));
        Ok(flows
            .iter()
            .map(|flow| self.producers[flow.index])
            .collect())
    }

    fn append(
        &mut self,
        step: Step<'a>,
        flows: &[Flow],
        geometry: Geometry,
        dtype: Float,
    ) -> Result<Operand<'a>> {
        let inputs = self.consume(flows)?;
        self.steps.push(step);
        self.inputs.push(inputs);
        self.nodes.push(self.naming);
        Ok(self.advance(self.steps.len(), geometry, dtype))
    }

    /// A new flow produced by layer `layer`.
    fn advance(&mut self, layer: usize, geometry: Geometry, dtype: Float) -> Operand<'a> {
        self.producers.push(layer);
        Operand::Flow(Flow {
            index: self.producers.len() - 1,
            geometry,
            dtype,
        })
    }
}

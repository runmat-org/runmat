//! Lower a bounded read-only feature chain through canonical layer owners.
use std::{
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};

use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption as O};
use runmat_value::{Tensor, Value};

use super::super::protobuf::ReadError;
use super::checkpoint;
use super::constants::Constant;
use super::proto::{
    boolean, control_name, shape, DType, Endpoint, Float, Model, Node, Nodes, Reference,
};
use super::restore::{self, Resource};
use crate::builtins::deep_learning::{
    layer_helpers::layer_object, layers::fully_connected_object_with_bias_mode,
    model::execution::host::dense::BiasMode,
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
        target: [usize; 2],
    },
}

enum Step<'a> {
    Dense {
        weights: Parameter<'a>,
        bias: Option<Parameter<'a>>,
    },
    Relu,
    Softmax,
}

pub(super) enum Output<'a> {
    None,
    Regression,
    Classification(Option<&'a Value>),
}

pub(super) struct Plan<'a> {
    pub input: Endpoint<'a>,
    pub output: Endpoint<'a>,
    steps: Vec<Step<'a>>,
}

#[derive(Clone)]
enum Operand<'a> {
    Feature(Flow),
    Constant(Rc<Constant>),
    Variable(Rc<Resource<'a>>),
    Resource(Rc<Resource<'a>>),
}

impl Operand<'_> {
    fn dtype(&self) -> DType {
        match self {
            Self::Feature(flow) => DType::Real(flow.dtype),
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
    features: usize,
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
    input: Endpoint<'a>,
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

pub(super) fn admit<'a>(model: &Model<'a>) -> Result<Plan<'a>> {
    let Reference::Graph(placeholder) = Reference::decode(model.input.reference, false)? else {
        unreachable!("GraphDef input")
    };
    let mut lowering = Lowering {
        model,
        placeholder,
        input: model.input,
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
    let Operand::Feature(tail) = lowering.resolve(&mut scope, model.output.reference, 0)? else {
        return Err(Unsupported(
            "TensorFlow serving result must depend on the feature input",
        ));
    };
    if tail.features != model.output.features || tail.dtype != model.output.dtype {
        return Err(Invalid(
            "TensorFlow graph result disagrees with signature shape or dtype",
        ));
    }
    if tail.index != lowering.flow_index
        || !lowering
            .steps
            .iter()
            .any(|step| matches!(step, Step::Dense { .. }))
    {
        return Err(Unsupported(
            "expected a TensorFlow feature chain with a MatMul kernel",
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
                if dims != [None, Some(self.input.features)] || dtype != self.input.dtype {
                    return Err(Invalid(
                        "TensorFlow Placeholder disagrees with the serving input",
                    ));
                }
                Operand::Feature(Flow {
                    index: 0,
                    features: self.input.features,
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
                let [Operand::Feature(left), right] = values.as_slice() else {
                    return Err(Unsupported(
                        "TensorFlow MatMul requires features and a kernel",
                    ));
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
                if inputs != left.features {
                    return Err(Invalid(
                        "TensorFlow MatMul kernel width disagrees with feature input",
                    ));
                }
                self.require_tail(*left)?;
                // TensorFlow row-major [inputs, outputs] and canonical
                // column-major [outputs, inputs] have the same word order.
                let kernel = self.parameter(right, [outputs, inputs], dtype)?;
                self.append(
                    Step::Dense {
                        weights: kernel,
                        bias: None,
                    },
                    outputs,
                    dtype,
                )
            }
            "BiasAdd" => {
                let [Operand::Feature(flow), offset] = values.as_slice() else {
                    return Err(Unsupported(
                        "TensorFlow BiasAdd requires features and a bias vector",
                    ));
                };
                if node
                    .attribute("data_format", 2)?
                    .map(|value| value.bytes())
                    .transpose()?
                    .is_some_and(|value| value != b"NHWC")
                {
                    return Err(Unsupported(
                        "TensorFlow feature BiasAdd requires NHWC/default format",
                    ));
                }
                if dtype(&node, "T")? != flow.dtype || offset.dtype() != DType::Real(flow.dtype) {
                    return Err(Invalid("TensorFlow BiasAdd operand type differs from T"));
                }
                if offset.parameter_shape() != Some(&[flow.features][..]) {
                    return Err(Invalid(
                        "TensorFlow BiasAdd requires one bias value per feature",
                    ));
                }
                self.require_tail(*flow)?;
                let Some(Step::Dense { bias, .. }) = self.steps.last() else {
                    return Err(Unsupported(
                        "TensorFlow BiasAdd requires a preceding MatMul",
                    ));
                };
                if bias.is_some() {
                    return Err(Unsupported("TensorFlow MatMul already has a BiasAdd"));
                }
                let offset = self.parameter(offset, [flow.features, 1], flow.dtype)?;
                let Some(Step::Dense { bias, .. }) = self.steps.last_mut() else {
                    unreachable!("validated preceding MatMul")
                };
                *bias = Some(offset);
                // A different producer port now denotes the result. The
                // MatMul-only port is still cached but cannot be used as
                // if it already included BiasAdd.
                self.advance(flow.features, flow.dtype)
            }
            "Relu" | "Softmax" => {
                let [Operand::Feature(flow)] = values.as_slice() else {
                    return Err(Unsupported("expected a TensorFlow feature activation"));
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
                        Step::Softmax
                    },
                    flow.features,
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

    fn parameter(
        &mut self,
        operand: &Operand<'a>,
        target: [usize; 2],
        dtype: Float,
    ) -> Result<Parameter<'a>> {
        let bytes = target[0]
            .checked_mul(target[1])
            .and_then(|count| count.checked_mul(dtype.width()))
            .ok_or(Invalid("TensorFlow parameter size overflows"))?;
        self.constant_bytes = self.constant_bytes.checked_sub(bytes).ok_or(Invalid(
            "TensorFlow imported learnables exceed the byte limit",
        ))?;
        match operand {
            Operand::Constant(value) => {
                Tensor::from_numeric_storage(value.data.clone(), target.to_vec())
                    .map(Parameter::Frozen)
                    .map_err(|_| Invalid("invalid TensorFlow parameter tensor"))
            }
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

    fn require_tail(&self, flow: Flow) -> Result<()> {
        if flow.index != self.flow_index {
            return Err(Unsupported(
                "branched TensorFlow feature computation is unsupported",
            ));
        }
        if self.flow_index == MAX_LAYER_COUNT {
            return Err(Unsupported("TensorFlow layer count exceeds its bound"));
        }
        Ok(())
    }

    fn append(&mut self, step: Step<'a>, features: usize, dtype: Float) -> Operand<'a> {
        self.steps.push(step);
        self.advance(features, dtype)
    }

    fn advance(&mut self, features: usize, dtype: Float) -> Operand<'a> {
        self.flow_index += 1;
        Operand::Feature(Flow {
            index: self.flow_index,
            features,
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
    pub(super) fn needs_checkpoint(&self) -> bool {
        self.steps.iter().any(|step| match step {
            Step::Dense { weights, bias } => {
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
            .filter_map(|step| match step {
                Step::Dense { weights, bias } => Some(std::iter::once(weights).chain(bias)),
                _ => None,
            })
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
                *parameter = Parameter::Frozen(
                    Tensor::from_numeric_storage(value.data, target.to_vec())
                        .map_err(|_| Invalid("invalid TensorFlow checkpoint tensor"))?,
                );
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

        let options = |name: String| BTreeMap::from([(O::Name, Value::string(name))]);
        let mut input = options("input".to_string());
        input.insert(O::Normalization, Value::string("none"));
        let mut layers = vec![layer_object(
            K::FeatureInput.class(),
            "Feature Input",
            vec![("InputSize", Value::Num(self.input.features as f64))],
            input,
            name,
        )?];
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
                if self.output.features > MAX_CLASSES {
                    return Err(super::unsupported(
                        "TensorFlow classifier exceeds the class limit",
                    ));
                }
                Some((
                    K::ClassificationOutput,
                    "Classification Output",
                    vec![(
                        "Classes",
                        imported_classes(classes, self.output.features, name)?,
                    )],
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

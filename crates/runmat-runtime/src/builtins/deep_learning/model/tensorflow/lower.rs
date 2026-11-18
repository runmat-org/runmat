//! Lower a bounded, stateless feature chain through canonical layer owners.
use std::{
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
};

use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption as O};
use runmat_value::{Tensor, Value};

use super::super::protobuf::ReadError;
use super::constants::Constant;
use super::proto::{boolean, shape, Endpoint, Float, Graph, Model, Node, Nodes, Reference};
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

enum Step {
    Dense {
        weights: Tensor,
        bias: Option<Tensor>,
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
    steps: Vec<Step>,
}

#[derive(Clone)]
enum Operand {
    Feature(Flow),
    Constant(Rc<Constant>),
}

impl Operand {
    fn dtype(&self) -> Float {
        match self {
            Self::Feature(flow) => flow.dtype,
            Self::Constant(constant) => constant.dtype,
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
    arguments: Option<BTreeMap<&'a str, Operand>>,
    active: BTreeSet<&'a str>,
    result: BTreeMap<&'a str, (&'static str, Operand)>,
}

impl<'a, 'scope> Scope<'a, 'scope> {
    fn new(nodes: &'scope Nodes<'a>, arguments: Option<BTreeMap<&'a str, Operand>>) -> Self {
        Self {
            nodes,
            arguments,
            active: BTreeSet::new(),
            result: BTreeMap::new(),
        }
    }
}

struct Lowering<'a, 'graph> {
    graph: &'graph Graph<'a>,
    placeholder: &'a str,
    input: Endpoint<'a>,
    steps: Vec<Step>,
    calls: Vec<&'a str>,
    node_count: usize,
    constant_bytes: usize,
    function_bytes: usize,
    flow_index: usize,
}

pub(super) fn admit<'a>(model: &Model<'a>) -> Result<Plan<'a>> {
    let Reference::Graph(placeholder) = Reference::decode(model.input.reference, false)? else {
        unreachable!("GraphDef input")
    };
    let mut lowering = Lowering {
        graph: &model.graph,
        placeholder,
        input: model.input,
        steps: Vec::new(),
        calls: Vec::new(),
        node_count: 0,
        constant_bytes: MAX_CONSTANT_AND_WEIGHT_BYTES,
        function_bytes: MAX_FUNCTION_BYTES_EXPANDED,
        flow_index: 0,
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
            "expected a TensorFlow feature chain with a constant MatMul",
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
    ) -> Result<Operand> {
        if depth == MAX_DEPENDENCY_DEPTH {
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
        if let Some(&(expected, ref result)) = scope.result.get(key) {
            check_result_port(port, expected)?;
            return Ok(result.clone());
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
        let node = scope.nodes.get(key)?;
        debug_assert_eq!(key, node.name);
        let (expected, attributes) = match node.op {
            "Placeholder" => ("output", &["dtype", "shape"][..]),
            "Const" => ("output", &["dtype", "value"][..]),
            "PartitionedCall" => (
                "output",
                &[
                    "Tin",
                    "Tout",
                    "f",
                    "config",
                    "config_proto",
                    "executor_type",
                ][..],
            ),
            "Identity" => ("output", &["T"][..]),
            "MatMul" => (
                "product",
                &["T", "transpose_a", "transpose_b", "grad_a", "grad_b"][..],
            ),
            "Relu" => ("activations", &["T"][..]),
            "Softmax" => ("softmax", &["T"][..]),
            "BiasAdd" => ("output", &["T", "data_format"][..]),
            "StatefulPartitionedCall" | "ReadVariableOp" | "VarHandleOp" => {
                return Err(Unsupported(
                    "TensorFlow variables and stateful calls require checkpoint restore",
                ))
            }
            _ => {
                return Err(Unsupported(
                    "unsupported operator in TensorFlow serving computation",
                ))
            }
        };
        check_result_port(port, expected)?;
        node.check_attributes(attributes)?;
        let values = node
            .inputs
            .iter()
            .map(|input| self.resolve(scope, input, depth + 1))
            .collect::<Result<Vec<_>>>()?;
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
            "PartitionedCall" => self.call(&node, values, depth)?,
            "Identity" => {
                let [value] = values.as_slice() else {
                    return Err(Invalid("TensorFlow Identity requires one operand"));
                };
                if dtype(&node, "T")? != value.dtype() {
                    return Err(Invalid(
                        "TensorFlow Identity dtype disagrees with its operand",
                    ));
                }
                value.clone()
            }
            "MatMul" => {
                let [Operand::Feature(left), Operand::Constant(right)] = values.as_slice() else {
                    return Err(Unsupported(
                        "TensorFlow MatMul requires features and a constant kernel",
                    ));
                };
                let dtype = dtype(&node, "T")?;
                if left.dtype != dtype || right.dtype != dtype {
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
                let [inputs, outputs] = right.dims.as_slice() else {
                    return Err(Invalid("TensorFlow MatMul kernel must be rank two"));
                };
                if *inputs != left.features {
                    return Err(Invalid(
                        "TensorFlow MatMul kernel width disagrees with feature input",
                    ));
                }
                self.require_tail(*left)?;
                let bytes = inputs
                    .checked_mul(*outputs)
                    .and_then(|count| count.checked_mul(dtype.width()))
                    .ok_or(Invalid("TensorFlow kernel size overflows"))?;
                self.constant_bytes = self.constant_bytes.checked_sub(bytes).ok_or(Invalid(
                    "TensorFlow imported learnables exceed the byte limit",
                ))?;
                // TensorFlow row-major [inputs, outputs] and canonical
                // column-major [outputs, inputs] have the same word order.
                let kernel =
                    Tensor::from_numeric_storage(right.data.clone(), vec![*outputs, *inputs])
                        .map_err(|_| Invalid("invalid TensorFlow kernel tensor"))?;
                self.append(
                    Step::Dense {
                        weights: kernel,
                        bias: None,
                    },
                    *outputs,
                    dtype,
                )
            }
            "BiasAdd" => {
                let [Operand::Feature(flow), Operand::Constant(offset)] = values.as_slice() else {
                    return Err(Unsupported(
                        "TensorFlow BiasAdd requires features and a constant vector",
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
                if dtype(&node, "T")? != flow.dtype || offset.dtype != flow.dtype {
                    return Err(Invalid("TensorFlow BiasAdd operand type differs from T"));
                }
                if offset.dims != [flow.features] {
                    return Err(Invalid(
                        "TensorFlow BiasAdd requires one bias value per feature",
                    ));
                }
                self.require_tail(*flow)?;
                let Some(Step::Dense { bias, .. }) = self.steps.last_mut() else {
                    return Err(Unsupported(
                        "TensorFlow BiasAdd requires a preceding MatMul",
                    ));
                };
                if bias.is_some() {
                    return Err(Unsupported("TensorFlow MatMul already has a BiasAdd"));
                }
                let bytes = flow
                    .features
                    .checked_mul(flow.dtype.width())
                    .ok_or(Invalid("TensorFlow bias size overflows"))?;
                self.constant_bytes = self.constant_bytes.checked_sub(bytes).ok_or(Invalid(
                    "TensorFlow imported learnables exceed the byte limit",
                ))?;
                *bias = Some(
                    Tensor::from_numeric_storage(offset.data.clone(), vec![flow.features, 1])
                        .map_err(|_| Invalid("invalid TensorFlow bias tensor"))?,
                );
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

    fn append(&mut self, step: Step, features: usize, dtype: Float) -> Operand {
        self.steps.push(step);
        self.advance(features, dtype)
    }

    fn advance(&mut self, features: usize, dtype: Float) -> Operand {
        self.flow_index += 1;
        Operand::Feature(Flow {
            index: self.flow_index,
            features,
            dtype,
        })
    }

    fn call(&mut self, node: &Node<'a>, values: Vec<Operand>, depth: usize) -> Result<Operand> {
        let callee = node.callee()?;
        if self.calls.len() == MAX_FUNCTION_DEPTH || self.calls.contains(&callee) {
            return Err(Unsupported(
                "recursive or over-depth TensorFlow function call",
            ));
        }
        // Stock TensorFlow can embed executor placement and optimizer
        // settings here. RunMat only translates the graph's operator
        // semantics: it does not instantiate a TensorFlow executor or
        // deserialize its runtime configuration.
        for key in ["config", "config_proto"] {
            if node
                .attribute(key, 2)?
                .map(|value| value.bytes())
                .transpose()?
                .is_some_and(|value| value.len() > 64 * 1024)
            {
                return Err(Invalid(
                    "TensorFlow execution metadata exceeds its byte limit",
                ));
            }
        }
        if node
            .attribute("executor_type", 2)?
            .map(|value| value.bytes())
            .transpose()?
            .is_some_and(|value| !value.is_empty())
        {
            return Err(Unsupported("custom TensorFlow executor type"));
        }
        let function = self.graph.function(callee, &mut self.function_bytes)?;
        let input_types = node.types("Tin")?;
        if input_types.len() != values.len()
            || function.inputs.len() != values.len()
            || node.types("Tout")? != [function.output.dtype]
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
        let result = self.resolve(&mut scope, function.tail, depth + 1);
        self.calls.pop();
        let result = result?;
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
                    let units = weights.shape()[0];
                    let mut options = options(format!("dense_{}", position + 1));
                    options.insert(O::Weights, Value::Tensor(weights));
                    let (bias, bias_mode) = match bias {
                        Some(bias) => (Value::Tensor(bias), BiasMode::AfterDot),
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

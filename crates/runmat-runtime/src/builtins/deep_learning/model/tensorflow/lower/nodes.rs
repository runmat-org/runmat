//! Lowering of TensorFlow operators, control dependencies and function calls.
use super::*;

impl<'a> Lowering<'a, '_> {
    pub(super) fn resolve_node(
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
            "ConcatV2" => ("output", &["N", "T", "Tidx"][..]),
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
        let index_type = |property| -> Result<u64> {
            Ok(node
                .attribute(property, 6)?
                .map(|value| value.varint())
                .transpose()?
                .unwrap_or(3))
        };
        let (data, reshape, axis) = match node.op {
            "Reshape" => {
                let [_, dimensions] = data else {
                    return Err(Invalid("TensorFlow Reshape requires a tensor and a shape"));
                };
                let dtype = index_type("Tshape")?;
                let dims = self.local_const(scope, dimensions, depth + 1, |node| {
                    reshape_dimensions(node, dtype)
                })?;
                (&data[..1], Some(dims), None)
            }
            "ConcatV2" => {
                let [tensors @ .., axis] = data else {
                    return Err(Invalid("TensorFlow ConcatV2 requires an axis operand"));
                };
                let count = node
                    .attribute("N", 3)?
                    .map(|value| value.varint())
                    .transpose()?;
                if tensors.len() < 2 || count != Some(tensors.len() as u64) {
                    return Err(Invalid(
                        "TensorFlow ConcatV2 operand count disagrees with N",
                    ));
                }
                let dtype = index_type("Tidx")?;
                let axis =
                    self.local_const(scope, axis, depth + 1, |node| concat_axis(node, dtype))?;
                (tensors, None, Some(axis))
            }
            _ => (data, None, None),
        };
        let values = data
            .iter()
            .map(|input| self.resolve(scope, input, depth + 1))
            .collect::<Result<Vec<_>>>()?;
        for control in controls {
            self.control(scope, control_name(control)?, depth + 1)?;
        }
        // Operands are resolved: a step appended below takes its layer name
        // from this node.
        self.naming = node.name;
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
                // TensorFlow row-major [inputs, outputs] and canonical
                // column-major [outputs, inputs] have the same word order.
                let kernel =
                    self.parameter(right, ParameterTarget::Linear([outputs, inputs]), dtype)?;
                self.append(
                    Step::Dense {
                        weights: kernel,
                        bias: None,
                    },
                    &[*left],
                    Geometry::Feature(outputs),
                    dtype,
                )?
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
                let (geometry, output) = spatial::convolution(&node, image, hwio)?;
                let weights = self.parameter(filter, ParameterTarget::Hwio(hwio), dtype)?;
                self.append(
                    Step::Conv {
                        geometry,
                        channels,
                        weights,
                        bias: None,
                    },
                    &[*input],
                    output,
                    dtype,
                )?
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
                let average = node.op == "AvgPool";
                let (spec, output) = spatial::pooling(&node, image, average)?;
                self.append(Step::Pool(spec), &[*input], output, dtype)?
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
                self.append(
                    Step::FlattenImage,
                    &[*input],
                    Geometry::Feature(features),
                    dtype,
                )?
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
                self.append(
                    if node.op == "Relu" {
                        Step::Relu
                    } else {
                        // Raw Softmax always normalizes the last source axis.
                        // The admitted BC and NHWC forms put channels there,
                        // so the existing softmaxLayer needs no new axis mode.
                        Step::Softmax
                    },
                    &[*flow],
                    flow.geometry,
                    flow.dtype,
                )?
            }
            "ConcatV2" => {
                let flows = values
                    .iter()
                    .map(|value| match value {
                        Operand::Flow(flow) => Ok(*flow),
                        _ => Err(Unsupported(
                            "TensorFlow ConcatV2 requires serving tensor operands",
                        )),
                    })
                    .collect::<Result<Vec<_>>>()?;
                let dtype = dtype(&node, "T")?;
                if flows.iter().any(|flow| flow.dtype != dtype) {
                    return Err(Invalid("TensorFlow ConcatV2 operand type differs from T"));
                }
                let geometry = if flows
                    .iter()
                    .all(|flow| matches!(flow.geometry, Geometry::Feature(_)))
                {
                    // Rank-two features join on axis 1 (or -1), as a Keras
                    // Concatenate after Flatten traces.
                    if !matches!(axis, Some(1 | -1)) {
                        return Err(Unsupported(
                            "TensorFlow ConcatV2 supports the feature axis (1 or -1)",
                        ));
                    }
                    let mut width = 0usize;
                    for flow in &flows {
                        if let Geometry::Feature(features) = flow.geometry {
                            width = width
                                .checked_add(features)
                                .ok_or(Invalid("TensorFlow ConcatV2 feature width overflows"))?;
                        }
                    }
                    Geometry::Feature(width)
                } else {
                    // NHWC channels are axis 3 (or -1).
                    let mut channels = 0usize;
                    let mut extent = None;
                    for flow in &flows {
                        let Geometry::Image([height, width, planes]) = flow.geometry else {
                            return Err(Unsupported(
                                "TensorFlow ConcatV2 requires NHWC image or rank-two feature operands",
                            ));
                        };
                        if extent
                            .replace([height, width])
                            .is_some_and(|seen| seen != [height, width])
                        {
                            return Err(Invalid(
                                "TensorFlow ConcatV2 operands differ in height or width",
                            ));
                        }
                        channels = channels
                            .checked_add(planes)
                            .ok_or(Invalid("TensorFlow ConcatV2 channel count overflows"))?;
                    }
                    if !matches!(axis, Some(3 | -1)) {
                        return Err(Unsupported(
                            "TensorFlow ConcatV2 supports the NHWC channel axis (3 or -1)",
                        ));
                    }
                    let [height, width] = extent.expect("two or more operands");
                    Geometry::Image([height, width, channels])
                };
                self.append(
                    Step::Concatenate {
                        inputs: flows.len(),
                        axis: axis.unwrap_or(-1),
                    },
                    &flows,
                    geometry,
                    dtype,
                )?
            }
            _ => unreachable!("operator admitted above"),
        };
        scope.active.remove(key);
        scope.result.insert(key, (expected, result.clone()));
        Ok(result)
    }

    pub(super) fn control(
        &mut self,
        scope: &mut Scope<'a, '_>,
        key: &'a str,
        depth: usize,
    ) -> Result<()> {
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

    /// Reads a local Const operand (a Reshape shape or a ConcatV2 axis)
    /// without routing integer metadata through data flows.
    pub(super) fn local_const<T>(
        &mut self,
        scope: &mut Scope<'a, '_>,
        name: &'a str,
        depth: usize,
        read: impl FnOnce(&Node<'a>) -> Result<T>,
    ) -> Result<T> {
        let key = match Reference::decode(name, scope.arguments.is_some())? {
            Reference::Graph(key)
            | Reference::Result {
                producer: key,
                output: "output",
            } => key,
            _ => {
                return Err(Unsupported(
                    "TensorFlow shape and axis operands must be local Const results",
                ))
            }
        };
        self.enter_node(scope, key, depth)?;
        let value = read(&scope.nodes.get(key)?)?;
        scope.active.remove(key);
        Ok(value)
    }

    pub(super) fn call(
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

use super::*;

pub(crate) mod inspect;
pub(crate) mod softmax;

#[runtime_builtin(
    name = "dlarray.plus",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::autodiff::array_methods"
)]
pub(crate) fn dlarray_plus_builtin(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    dlarray_binary(
        lhs,
        rhs,
        "plus",
        |a, b| a + b,
        |lhs, rhs, out| {
            push_binary_node(
                out,
                |l, r, ls, rs| NodeKind::Add {
                    lhs: l,
                    rhs: r,
                    lhs_shape: ls,
                    rhs_shape: rs,
                },
                lhs,
                rhs,
            )
        },
    )
}

#[runtime_builtin(
    name = "dlarray.minus",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::autodiff::array_methods"
)]
pub(crate) fn dlarray_minus_builtin(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    dlarray_binary(
        lhs,
        rhs,
        "minus",
        |a, b| a - b,
        |lhs, rhs, out| {
            push_binary_node(
                out,
                |l, r, ls, rs| NodeKind::Sub {
                    lhs: l,
                    rhs: r,
                    lhs_shape: ls,
                    rhs_shape: rs,
                },
                lhs,
                rhs,
            )
        },
    )
}

#[runtime_builtin(
    name = "dlarray.times",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::autodiff::array_methods"
)]
pub(crate) fn dlarray_times_builtin(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    dlarray_binary(lhs, rhs, "times", |a, b| a * b, record_multiply)
}

fn record_multiply(lhs: &Payload, rhs: &Payload, out: Tensor) -> BuiltinResult<Option<usize>> {
    if !tape_is_active() || (lhs.node.is_none() && rhs.node.is_none()) {
        return Ok(None);
    }
    let (lhs_values, rhs_values, _) =
        tensor::binary_numeric_tensors(&lhs.tensor, &rhs.tensor, "dlarray.times", "times")
            .map_err(|error| method_shape_error("times", error))?;
    Ok(Some(push_node(
        out,
        NodeKind::Mul {
            lhs: lhs.node,
            rhs: rhs.node,
            lhs_data: lhs_values,
            rhs_data: rhs_values,
            lhs_shape: lhs.tensor.shape().to_vec(),
            rhs_shape: rhs.tensor.shape().to_vec(),
        },
    )?))
}

#[runtime_builtin(
    name = "dlarray.rdivide",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::autodiff::array_methods"
)]
pub(crate) fn dlarray_rdivide_builtin(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    dlarray_binary(
        lhs,
        rhs,
        "rdivide",
        |a, b| a / b,
        |lhs, rhs, out| {
            let (lhs_values, rhs_values, _) = tensor::binary_numeric_tensors(
                &lhs.tensor,
                &rhs.tensor,
                "dlarray.rdivide",
                "rdivide",
            )
            .map_err(|error| method_shape_error("rdivide", error))?;
            if !tape_is_active() || (lhs.node.is_none() && rhs.node.is_none()) {
                return Ok(None);
            }
            Ok(Some(push_node(
                out,
                NodeKind::Div {
                    lhs: lhs.node,
                    rhs: rhs.node,
                    lhs_data: lhs_values,
                    rhs_data: rhs_values,
                    lhs_shape: lhs.tensor.shape().to_vec(),
                    rhs_shape: rhs.tensor.shape().to_vec(),
                },
            )?))
        },
    )
}

fn dlarray_binary(
    lhs: Value,
    rhs: Value,
    function: &'static str,
    op: impl Fn(f64, f64) -> f64,
    record: impl FnOnce(&Payload, &Payload, Tensor) -> BuiltinResult<Option<usize>>,
) -> BuiltinResult<Value> {
    super::super::errors::admit_single_output(
        function,
        &runmat_builtins::DLARRAY_METHOD_INVALID_INPUT,
    )?;
    let lhs = Payload::parse(lhs, function)?;
    let rhs = Payload::parse(rhs, function)?;
    dlarray_binary_payloads(&lhs, &rhs, function, op, record)
}

fn dlarray_binary_payloads(
    lhs: &Payload,
    rhs: &Payload,
    function: &'static str,
    op: impl Fn(f64, f64) -> f64,
    record: impl FnOnce(&Payload, &Payload, Tensor) -> BuiltinResult<Option<usize>>,
) -> BuiltinResult<Value> {
    let (lhs_values, rhs_values, shape) =
        tensor::binary_numeric_tensors(&lhs.tensor, &rhs.tensor, function, function)
            .map_err(|error| method_shape_error(function, error))?;
    let data = lhs_values
        .iter()
        .zip(&rhs_values)
        .map(|(a, b)| op(*a, *b))
        .collect::<Vec<_>>();
    let dtype = floating_binary_dtype(lhs.dtype, rhs.dtype);
    let out = Tensor::new_with_dtype(data, shape, dtype)
        .map_err(|err| deep_learning_error(function, err))?;
    let node = record(lhs, rhs, out.clone())?;
    wrap_result(result_metadata_owner(lhs, rhs), out, node)
}

fn method_shape_error(function: &'static str, source: crate::RuntimeError) -> crate::RuntimeError {
    let message = source.message().to_owned();
    let mut error = crate::build_runtime_error(message)
        .with_builtin(function)
        .with_source(source);
    if let Some(identifier) = runmat_builtins::DLARRAY_METHOD_INVALID_INPUT.identifier {
        error = error.with_identifier(identifier);
    }
    error.build()
}

#[runtime_builtin(
    name = "dlarray.mtimes",
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::autodiff::array_methods"
)]
pub(crate) fn dlarray_mtimes_builtin(lhs: Value, rhs: Value) -> BuiltinResult<Value> {
    super::super::errors::admit_single_output(
        "mtimes",
        &runmat_builtins::DLARRAY_METHOD_INVALID_INPUT,
    )?;
    let lhs = Payload::parse(lhs, "mtimes")?;
    let rhs = Payload::parse(rhs, "mtimes")?;
    if tensor::tensor_element_len(&lhs.tensor) == 1 || tensor::tensor_element_len(&rhs.tensor) == 1
    {
        return dlarray_binary_payloads(&lhs, &rhs, "mtimes", |a, b| a * b, record_multiply);
    }
    if lhs
        .tensor
        .shape()
        .iter()
        .skip(2)
        .any(|dimension| *dimension != 1)
        || rhs
            .tensor
            .shape()
            .iter()
            .skip(2)
            .any(|dimension| *dimension != 1)
    {
        return Err(deep_learning_error(
            "mtimes",
            "mtimes: matrix multiplication requires two-dimensional operands",
        ));
    }
    let computed = crate::builtins::common::linalg::matmul_real(&lhs.tensor, &rhs.tensor)
        .map_err(|err| deep_learning_error("mtimes", err))?;
    let dtype = floating_binary_dtype(lhs.dtype, rhs.dtype);
    let out = if dtype == NumericDType::F64 {
        computed
    } else {
        let shape = computed.shape().to_vec();
        let NumericStorage::F64(values) = computed
            .into_numeric_storage()
            .map_err(|err| deep_learning_error("mtimes", err))?
        else {
            unreachable!("real matrix multiplication returns double storage")
        };
        floating_tensor_from_f64(values, shape, dtype, "mtimes")?
    };
    let node = if tape_is_active() && (lhs.node.is_some() || rhs.node.is_some()) {
        Some(push_node(
            out.clone(),
            NodeKind::MatMul {
                lhs: lhs.node,
                rhs: rhs.node,
                lhs_value: lhs.tensor.clone(),
                rhs_value: rhs.tensor.clone(),
            },
        )?)
    } else {
        None
    };
    wrap_result(result_metadata_owner(&lhs, &rhs), out, node)
}

#[runtime_builtin(
    name = "dlarray.sum",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::deep_learning::autodiff::array_methods"
)]
pub(crate) async fn dlarray_sum_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    input: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if let Value::GpuTensor(handle) = model::admission::forward_data(&input) {
        admit_sum(rest.view())?;
        if rest.is_empty() && handle.shape().iter().filter(|&&extent| extent != 1).count() > 1 {
            return Err(unsupported_error(
                "sum",
                "sum: resident dlarray matrices require the 'all' selector",
            ));
        }
        let admission = super::network::admit_resident_unary_parent(&input, handle, "sum")?;
        let execution =
            model::gpu::sum_all_resident(handle, admission.is_some(), runtime.as_ref()).await?;
        let layout = runmat_builtins::DeepLearningAxisLayout::parse("UU", 2)
            .expect("scalar anonymous dimensions");
        let axes = model::plan::axes::AxisPlan::new(layout, &[1, 1])
            .expect("resident sum has scalar geometry");
        return present_resident_unary(&input, execution, admission, axes, "sum");
    }
    dlarray_sum_host(input, rest)
}

fn admit_sum(args: crate::call::FunctionArgumentView<'_>) -> BuiltinResult<()> {
    super::super::errors::admit_single_output(
        "sum",
        &runmat_builtins::DLARRAY_METHOD_INVALID_INPUT,
    )?;
    if args.len() > 1
        || args.iter().any(|value| {
            !super::super::scalar_text(value, "sum")
                .is_ok_and(|text| text.eq_ignore_ascii_case("all"))
        })
    {
        return Err(deep_learning_error(
            "sum",
            "sum: dlarray autodiff supports scalar reductions over all elements",
        ));
    }
    Ok(())
}

pub(in crate::builtins::deep_learning) fn dlarray_sum_host(
    input: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    super::super::errors::admit_single_output(
        "sum",
        &runmat_builtins::DLARRAY_METHOD_INVALID_INPUT,
    )?;
    let payload = Payload::parse(input, "sum")?;
    // Outside tracing (or for a value the tape does not track), sum(X) and
    // sum(X,dim) reduce one dimension as for numeric arrays and keep the
    // dlarray format: sum(Y,1) of a 10x2 'CB' dlarray is a 1x2 'CB' dlarray.
    // https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.sum.html
    let traced = tape_is_active() && payload.node.is_some();
    if let Some(dim) = sum_dimension(&payload.tensor, rest.view())? {
        let out = sum_along(&payload.tensor, dim, payload.dtype)?;
        // A traced sum along a dimension within the array's rank records its
        // own node; a dimension past the rank leaves the values unchanged.
        let node = match payload.node {
            Some(id) if traced && dim <= payload.tensor.shape().len() => Some(push_node(
                out.clone(),
                NodeKind::SumDim {
                    input: id,
                    input_shape: payload.tensor.shape().to_vec(),
                    dim,
                },
            )?),
            Some(id) if traced => Some(id),
            _ => None,
        };
        return wrap_result(&payload, out, node);
    }
    admit_sum(rest.view())?;
    let total = floating_tensor_values(&payload.tensor, "sum")?
        .iter()
        .sum::<f64>();
    let out = floating_tensor_from_f64(vec![total], vec![1, 1], payload.dtype, "sum")?;
    let node = if tape_is_active() {
        payload
            .node
            .map(|id| {
                push_node(
                    out.clone(),
                    NodeKind::SumAll {
                        input: id,
                        input_shape: payload.tensor.shape().to_vec(),
                    },
                )
            })
            .transpose()?
    } else {
        None
    };
    wrap_result(&payload, out, node)
}

/// The 1-based reduction dimension of an untraced `sum(X)` or `sum(X,dim)`;
/// `None` for the `'all'` form, which keeps the scalar route.
fn sum_dimension(
    tensor: &runmat_value::Tensor,
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Option<usize>> {
    super::super::errors::admit_single_output(
        "sum",
        &runmat_builtins::DLARRAY_METHOD_INVALID_INPUT,
    )?;
    match args.len() {
        0 => {
            let shape = tensor.shape();
            Ok(Some(
                shape
                    .iter()
                    .position(|&extent| extent != 1)
                    .map_or(1, |index| index + 1),
            ))
        }
        1 => {
            let value = args.iter().next().expect("one sum argument");
            if super::super::scalar_text(value, "sum").is_ok() {
                return Ok(None);
            }
            let dim = super::super::numeric_scalar(value, "sum", "dim")?;
            if !dim.is_finite() || dim < 1.0 || dim.fract() != 0.0 {
                return Err(deep_learning_error(
                    "sum",
                    "sum: dimension must be a positive integer scalar",
                ));
            }
            Ok(Some(dim as usize))
        }
        _ => Ok(None),
    }
}

fn sum_along(
    tensor: &runmat_value::Tensor,
    dim: usize,
    dtype: runmat_value::NumericDType,
) -> BuiltinResult<runmat_value::Tensor> {
    let values = floating_tensor_values(tensor, "sum")?;
    let mut shape = tensor.shape().to_vec();
    if dim > shape.len() {
        return floating_tensor_from_f64(values, shape, dtype, "sum");
    }
    let before: usize = shape[..dim - 1].iter().product();
    let extent = shape[dim - 1];
    let after: usize = shape[dim..].iter().product();
    let mut out = vec![0.0; before * after];
    for outer in 0..after {
        for k in 0..extent {
            let base = (outer * extent + k) * before;
            for inner in 0..before {
                out[outer * before + inner] += values[base + inner];
            }
        }
    }
    shape[dim - 1] = 1;
    floating_tensor_from_f64(out, shape, dtype, "sum")
}

fn present_resident_unary(
    metadata: &Value,
    execution: model::gpu::mixed::ResidentExecution,
    admission: Option<super::network::ResidentTapeAdmission>,
    axes: model::plan::axes::AxisPlan,
    function: &'static str,
) -> BuiltinResult<Value> {
    let node = match (admission, execution.trace) {
        (Some(admission), Some(trace)) => super::network::record_resident_output(
            admission,
            &execution.output,
            trace,
            axes,
            function,
        )?,
        (None, None) => None,
        _ => {
            return Err(deep_learning_error(
                function,
                format!("{function}: resident execution omitted its admitted trace"),
            ))
        }
    };
    let output = crate::builtins::common::gpu_helpers::resident_gpu_value(execution.output)?;
    let (format, labels) = dlarray_format_and_labels(metadata);
    let Value::Object(mut output) = super::super::object_with_identity(
        DLARRAY_CLASS,
        [("Data", output), ("Format", format), ("Labels", labels)],
    )?
    else {
        unreachable!("dlarray object constructor");
    };
    if let Some(node) = node {
        attach_node_to_object(&mut output, node)?;
    }
    Ok(Value::Object(output))
}

/// `max(X)`, `max(X,[],dim)` and `[M,I] = max(...)` for a dlarray outside
/// tracing. M keeps X's precision and Format; I is a numeric index array, as
/// in the R2026a importTensorFlowNetwork dlnetwork example
/// (`[~,label] = max(prob)`). A traced input fails: the tape records no max
/// adjoint yet.
/// https://www.mathworks.com/help/releases/R2026a/deeplearning/ug/list-of-functions-with-dlarray-support.html
pub(crate) async fn dlarray_max(
    input: Value,
    rest: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<Value> {
    let payload = Payload::parse(input, "max")?;
    if tape_is_active() && payload.node.is_some() {
        return Err(unsupported_error(
            "max",
            "max: dlgradient does not trace dlarray max",
        ));
    }
    if rest.iter().any(
        |value| matches!(value, Value::Object(object) if object.class_name().is(DLARRAY_CLASS)),
    ) {
        return Err(unsupported_error(
            "max",
            "max: the two-array form does not accept a dlarray operand",
        ));
    }
    let (values, indices) = crate::builtins::math::reduction::max::evaluate(
        Value::Tensor(payload.tensor.clone()),
        rest,
    )
    .await?
    .into_pair();
    let values = match values {
        Value::Tensor(tensor) => tensor,
        Value::Num(number) => {
            floating_tensor_from_f64(vec![number], vec![1, 1], payload.dtype, "max")?
        }
        _ => {
            return Err(deep_learning_error(
                "max",
                "max: dlarray maxima must be real numeric data",
            ))
        }
    };
    let values = wrap_result(&payload, values, None)?;
    Ok(match crate::output_count::current_output_count() {
        None => values,
        Some(0) => Value::output_list(Vec::new()),
        Some(1) => Value::output_list(vec![values]),
        Some(count) => crate::output_count::output_list_with_padding(count, vec![values, indices]),
    })
}

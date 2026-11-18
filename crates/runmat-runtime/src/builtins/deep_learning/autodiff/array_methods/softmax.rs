//! Legacy column softmax and dlarray channel softmax use the network kernel.

use super::*;
use crate::builtins::deep_learning::{layer_helpers::character_row, scalar_text, tensor_value};
use runmat_builtins::DeepLearningAxisLayout;

const FUNCTION: &str = "softmax";

fn invalid(detail: impl std::fmt::Display) -> crate::RuntimeError {
    deep_learning_error(FUNCTION, format!("{FUNCTION}: {detail}"))
}

#[runtime_builtin(
    name = "softmax",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::deep_learning::autodiff::array_methods::softmax"
)]
pub(crate) async fn softmax_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    input: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    invoke(runtime.as_ref(), input, rest.view(), false).await
}

#[runtime_builtin(
    name = "dlarray.softmax",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::deep_learning::autodiff::array_methods::softmax"
)]
pub(crate) async fn dlarray_softmax_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    input: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    invoke(runtime.as_ref(), input, rest.view(), true).await
}

async fn invoke(
    runtime: Option<&crate::context::RuntimeContext>,
    input: Value,
    args: crate::call::FunctionArgumentView<'_>,
    method_only: bool,
) -> BuiltinResult<Value> {
    crate::builtins::deep_learning::errors::admit_single_output(
        FUNCTION,
        &runmat_builtins::SOFTMAX_INVALID_INPUT,
    )?;
    let is_dlarray =
        matches!(&input, Value::Object(object) if object.class_name().is(DLARRAY_CLASS));
    if method_only && !is_dlarray {
        return Err(invalid("the dlarray method requires a dlarray input"));
    }
    if !is_dlarray
        && matches!(
            &input,
            Value::CharArray(_) | Value::String(_) | Value::StringArray(_)
        )
    {
        if !args.is_empty() {
            return Err(invalid("information queries accept only a code"));
        }
        return information(&scalar_text(&input, FUNCTION)?);
    }
    let format = if is_dlarray {
        let (format, labels) = dlarray_format_and_labels(&input);
        let (Value::String(format), Value::String(labels)) = (format, labels) else {
            return Err(invalid("dlarray Format and Labels must be text"));
        };
        let format = format
            .as_str()
            .ok_or_else(|| invalid("dlarray Format must not be missing"))?;
        if labels.as_str() != Some(format) {
            return Err(invalid("dlarray Format and Labels disagree"));
        }
        if format.is_empty() {
            let Some((key, tail)) = args.split_first() else {
                return Err(invalid("an unformatted dlarray requires 'DataFormat',FMT"));
            };
            let Some((value, tail)) = tail.split_first() else {
                return Err(invalid("DataFormat requires a value"));
            };
            if !tail.is_empty() || !scalar_text(key, FUNCTION)?.eq_ignore_ascii_case("DataFormat") {
                return Err(invalid(
                    "the only supported name-value option is 'DataFormat',FMT",
                ));
            }
            scalar_text(value, FUNCTION)?
        } else {
            if !args.is_empty() {
                return Err(invalid(
                    "DataFormat is only applicable to unformatted dlarray input",
                ));
            }
            format.to_owned()
        }
    } else {
        if !args.is_empty() {
            return Err(invalid("the numeric form accepts one input matrix"));
        }
        String::new()
    };

    let data = model::admission::forward_data(&input);
    if !matches!(data, Value::Num(_) | Value::Tensor(_) | Value::GpuTensor(_)) {
        return Err(invalid(
            "input data must be a dense real single or double array",
        ));
    }
    if let Value::GpuTensor(handle) = data {
        let axes = channel_axes(format, is_dlarray, handle.shape())?;
        let admission =
            super::super::network::admit_resident_unary_parent(&input, handle, FUNCTION)?;
        let execution =
            model::gpu::softmax_resident(handle, &axes, admission.is_some(), runtime, FUNCTION)
                .await?;
        let node = match (admission, execution.trace) {
            (Some(admission), Some(trace)) => super::super::network::record_resident_output(
                admission,
                &execution.output,
                trace,
                axes,
                FUNCTION,
            )?,
            (None, None) => None,
            _ => return Err(invalid("resident execution omitted its admitted trace")),
        };
        let output = crate::builtins::common::gpu_helpers::resident_gpu_value(execution.output)?;
        if is_dlarray {
            let (format, labels) = dlarray_format_and_labels(&input);
            let Value::Object(mut output) = crate::builtins::deep_learning::object_with_identity(
                DLARRAY_CLASS,
                [("Data", output), ("Format", format), ("Labels", labels)],
            )?
            else {
                unreachable!("dlarray object constructor");
            };
            if let Some(node) = node {
                attach_node_to_object(&mut output, node)?;
            }
            return Ok(Value::Object(output));
        }
        return Ok(output);
    }
    let payload = Payload::parse(input, FUNCTION)?;
    let original_shape = payload.tensor.shape();
    let tensor = if !is_dlarray && original_shape.is_empty() {
        payload
            .tensor
            .clone()
            .reshape(vec![1, 1])
            .map_err(invalid)?
    } else {
        payload.tensor.clone()
    };
    let axes = channel_axes(format, is_dlarray, tensor.shape())?;
    let output = if tensor.is_empty() {
        tensor
    } else {
        model::execution::host::softmax::forward(&tensor, &axes).map_err(invalid)?
    };
    if !is_dlarray {
        let output = if original_shape != output.shape() {
            output.reshape(original_shape.to_vec()).map_err(invalid)?
        } else {
            output
        };
        return Ok(Value::Tensor(output));
    }
    let node = payload
        .node
        .map(|input| push_node(output.clone(), NodeKind::Softmax { input, axes }))
        .transpose()?;
    // The payload owns the result format: formatted inputs keep their
    // labels, while DataFormat only controls the operation's axes.
    wrap_result(&payload, output, node)
}

fn channel_axes(
    format: String,
    is_dlarray: bool,
    shape: &[usize],
) -> BuiltinResult<model::plan::axes::AxisPlan> {
    let layout = if is_dlarray {
        // MATLAB arrays can have unlabeled trailing singleton dimensions.
        let mut format = format;
        let labels = format.chars().count();
        if labels > 0 && labels < shape.len() && shape[labels..].iter().all(|&extent| extent == 1) {
            format.extend(std::iter::repeat_n('U', shape.len() - labels));
        }
        DeepLearningAxisLayout::parse(&format, shape.len()).map_err(invalid)?
    } else {
        let format = match shape.len() {
            1 => "C",
            2 => "CU",
            _ => {
                return Err(invalid(
                    "the numeric form accepts one two-dimensional matrix",
                ))
            }
        };
        DeepLearningAxisLayout::parse(format, shape.len()).map_err(invalid)?
    };
    if layout
        .index(runmat_builtins::DeepLearningAxisLabel::Channel)
        .is_none()
    {
        return Err(invalid("input format must contain a channel (C) dimension"));
    }
    model::plan::axes::AxisPlan::new(layout, shape)
        .map_err(|error| invalid(format!("invalid dimensions: {error:?}")))
}

fn information(code: &str) -> BuiltinResult<Value> {
    match code.to_ascii_lowercase().as_str() {
        "name" => Ok(character_row("Softmax")),
        "output" => tensor_value(vec![0.0, 1.0], vec![1, 2], FUNCTION),
        "active" => tensor_value(vec![f64::NEG_INFINITY, f64::INFINITY], vec![1, 2], FUNCTION),
        "fullderiv" => Ok(Value::Num(1.0)),
        "fpnames" => CellArray::new(Vec::new(), 0, 0)
            .map(Value::Cell)
            .map_err(invalid),
        "fpdefaults" => Ok(Value::Struct(StructValue::new())),
        _ => Err(invalid(format!("unknown information code '{code}'"))),
    }
}

//! Operations of one traced input against constant operands. Losses use this
//! record: the targets, weights and mask are constants of the trace, so the
//! reverse pass scales the seed by a derivative computed with the forward value.

use super::*;

/// Builds the dlarray result of `function` and, when `input` is traced on the
/// active tape, records it as a node whose reverse pass multiplies the seed by
/// `derivative` (one entry per input element). `reduced` marks a scalar output.
/// Returns `None` when `input` is not traced, so the caller keeps its own
/// untraced result.
#[allow(clippy::too_many_arguments)]
pub(in crate::builtins::deep_learning) fn traced_local_derivative_output(
    input: &Value,
    data: Vec<f64>,
    shape: Vec<usize>,
    dtype: NumericDType,
    format: String,
    reduced: bool,
    derivative: impl FnOnce() -> BuiltinResult<Vec<f64>>,
    function: &'static str,
) -> BuiltinResult<Option<Value>> {
    let Some(input_node) = dlarray_node_id(input) else {
        return Ok(None);
    };
    let input_shape = node_value(input_node)?.shape().to_vec();
    let derivative = derivative()?;
    if derivative.len() != input_shape.iter().product::<usize>() {
        return Err(deep_learning_error(
            function,
            format!("{function}: derivative does not match the traced input size"),
        ));
    }
    let tensor = floating_tensor_from_f64(data, shape, dtype, function)?;
    let node = push_node(
        tensor.clone(),
        NodeKind::LocalDerivative {
            input: input_node,
            derivative,
            input_shape,
            reduced,
        },
    )?;
    let Value::Object(mut out) = super::super::object_with_identity(
        DLARRAY_CLASS,
        [
            ("Data", Value::Tensor(tensor)),
            ("Format", Value::string(format.clone())),
            ("Labels", Value::string(format)),
        ],
    )?
    else {
        unreachable!("dlarray object constructor")
    };
    attach_node_to_object(&mut out, node)?;
    Ok(Some(Value::Object(out)))
}

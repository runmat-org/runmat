use crate::context::{NumericalThreadLimit, RuntimeContext};
use crate::{BuiltinResult, RuntimeError};
use runmat_macros::runtime_builtin;
use runmat_value::{NumericScalar, StringElement, Value};

fn invalid(message: &'static str) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin("maxNumCompThreads")
        .with_identifier("RunMat:maxNumCompThreads:InvalidInput")
        .build()
}
fn unavailable() -> RuntimeError {
    crate::build_runtime_error("maxNumCompThreads: the selected numerical thread controller cannot honor this operation with authoritative current and automatic counts")
        .with_builtin("maxNumCompThreads").with_identifier("RunMat:maxNumCompThreads:UnsupportedBackend").build()
}

fn numeric(value: NumericScalar) -> Option<NumericalThreadLimit> {
    match value {
        NumericScalar::F32(n) => numeric(NumericScalar::F64(f64::from(n))),
        NumericScalar::F64(n)
            if n.is_finite() && n >= 1. && n.fract() == 0. && n <= f64::from(u32::MAX) =>
        {
            NumericalThreadLimit::new(n as u32)
        }
        integer => integer
            .into_int_value()?
            .try_to_u64()
            .and_then(|n| u32::try_from(n).ok())
            .and_then(NumericalThreadLimit::new),
    }
}
fn automatic(value: &Value) -> bool {
    let equals = |text: &str| text.eq_ignore_ascii_case("automatic");
    match value {
        Value::String(StringElement::Text(text)) => equals(text.as_str()),
        Value::StringArray(array) if array.data().len() == 1 => array.data()[0]
            .text_ref()
            .is_some_and(|text| equals(text.as_str())),
        Value::CharArray(chars) if chars.rows <= 1 => chars
            .data()
            .iter()
            .map(|unit| {
                let unit = unit.raw();
                if (65..=90).contains(&unit) {
                    unit + 32
                } else {
                    unit
                }
            })
            .eq("automatic".encode_utf16()),
        _ => false,
    }
}
fn request(value: &Value) -> BuiltinResult<Option<NumericalThreadLimit>> {
    if automatic(value) {
        return Ok(None);
    }
    let limit = match value {
        Value::Num(n) => numeric(NumericScalar::F64(*n)),
        Value::Int(n) => numeric(n.clone().into()),
        Value::Tensor(tensor) if tensor.len() == 1 => tensor.numeric_value_at(0).and_then(numeric),
        _ => None,
    };
    limit.map(Some).ok_or_else(|| invalid("maxNumCompThreads expects a positive integer scalar within this host's numeric limit, or 'automatic'"))
}

#[runtime_builtin(
    name = "maxNumCompThreads",
    binding_variant = "default",
    builtin_path = "crate::builtins::parallel::current",
    context = true,
    requested_outputs = true
)]
async fn max_num_comp_threads_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if requested_outputs.is_some_and(|count| count > 1) {
        return Err(invalid("maxNumCompThreads returns at most one output"));
    }
    if arguments.len() > 1 {
        return Err(invalid("maxNumCompThreads accepts zero or one input"));
    }
    let selected = arguments.first().map(request).transpose()?;
    let runtime = runtime.ok_or_else(unavailable)?;
    if runtime.is_cancelled() {
        return Err(crate::execution::ExecutionServiceError::Cancelled
            .into_runtime_error_in_context(Some(&runtime)));
    }
    let maximum = match selected {
        None => runtime.computational_thread_maximum(),
        Some(request) => runtime.select_computational_threads(request),
    }
    .ok_or_else(unavailable)?;
    Ok(Value::Num(f64::from(maximum)))
}

#[cfg(test)]
mod tests;

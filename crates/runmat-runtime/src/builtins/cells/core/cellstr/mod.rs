mod conversion;
mod error;
mod spec;

#[cfg(test)]
mod tests;

use runmat_macros::runtime_builtin;
use runmat_value::Value;

#[cfg(target_arch = "wasm32")]
pub(crate) use spec::{
    __runmat_wasm_register_fusion_spec_FUSION_SPEC, __runmat_wasm_register_gpu_spec_GPU_SPEC,
};

#[runtime_builtin(
    name = "cellstr",
    binding_variant = "default",
    builtin_path = "crate::builtins::cells::core::cellstr"
)]
fn cellstr_builtin(
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::CELLSTR_DESCRIPTOR,
        &runmat_builtins::CELLSTR_ERROR_TOO_MANY_OUTPUTS,
        "cellstr",
    )?;

    use crate::builtins::{datetime, duration};
    let runtime = crate::context::legacy::active();
    let strings = if datetime::is_datetime_object(&value) && rest.len() <= 2 {
        match rest.first() {
            Some(fmt) => datetime::datetime_string_array_with_format(&value, fmt, rest.get(1))?,
            None => datetime::datetime_string_array_in(&value, runtime.as_ref())?,
        }
    } else if duration::is_duration_object(&value) && rest.len() <= 1 {
        if let Some(fmt) = rest.first() {
            let format = crate::builtins::common::validation::value_text_scalar_string(fmt)
                .ok_or_else(error::invalid_input)?;
            duration::validate_duration_format(&format)?;
            let days = duration::duration_tensor_from_duration_value(&value)?;
            let formatted =
                duration::duration_object_from_days_tensor(runtime.as_ref(), days, format)?;
            duration::duration_string_array(&formatted)?
        } else {
            duration::duration_string_array(&value)?
        }
    } else if !rest.is_empty() {
        return Err(error::invalid_input());
    } else {
        None
    };
    conversion::convert(strings.map(Value::StringArray).unwrap_or(value))
}

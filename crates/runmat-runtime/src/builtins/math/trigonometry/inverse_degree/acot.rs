use super::{execute, Spec};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

pub(super) const SPEC: Spec = Spec {
    name: "acot",
    function: runmat_builtins::ACOT_FUNCTION,
    invalid_input: &runmat_builtins::ACOT_ERROR_INVALID_INPUT,
    internal: &runmat_builtins::ACOT_ERROR_INTERNAL,
    integer: &runmat_builtins::ACOT_INTEGER_INPUT_EXTENSION,
    logical: &runmat_builtins::ACOT_LOGICAL_INPUT_EXTENSION,
    character: &runmat_builtins::ACOT_CHARACTER_INPUT_EXTENSION,
    gpu_complex: &runmat_builtins::ACOT_GPU_REAL_COMPLEX_EXTENSION,
};

#[runtime_builtin(
    name = "acot",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::inverse_degree"
)]
async fn acot_builtin(value: Value) -> crate::BuiltinResult<Value> {
    execute(&SPEC, value).await
}

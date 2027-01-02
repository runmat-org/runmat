use super::{execute, Spec};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

pub(super) const SPEC: Spec = Spec {
    name: "acoth",
    function: runmat_builtins::ACOTH_FUNCTION,
    invalid_input: &runmat_builtins::ACOTH_ERROR_INVALID_INPUT,
    internal: &runmat_builtins::ACOTH_ERROR_INTERNAL,
    integer: &runmat_builtins::ACOTH_INTEGER_INPUT_EXTENSION,
    logical: &runmat_builtins::ACOTH_LOGICAL_INPUT_EXTENSION,
    character: &runmat_builtins::ACOTH_CHARACTER_INPUT_EXTENSION,
    gpu_complex: &runmat_builtins::ACOTH_GPU_REAL_COMPLEX_EXTENSION,
};

#[runtime_builtin(
    name = "acoth",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::inverse_degree"
)]
async fn acoth_builtin(value: Value) -> crate::BuiltinResult<Value> {
    execute(&SPEC, value).await
}

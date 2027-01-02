use super::{execute, Spec};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

pub(super) const SPEC: Spec = Spec {
    name: "asech",
    function: runmat_builtins::ASECH_FUNCTION,
    invalid_input: &runmat_builtins::ASECH_ERROR_INVALID_INPUT,
    internal: &runmat_builtins::ASECH_ERROR_INTERNAL,
    integer: &runmat_builtins::ASECH_INTEGER_INPUT_EXTENSION,
    logical: &runmat_builtins::ASECH_LOGICAL_INPUT_EXTENSION,
    character: &runmat_builtins::ASECH_CHARACTER_INPUT_EXTENSION,
    gpu_complex: &runmat_builtins::ASECH_GPU_REAL_COMPLEX_EXTENSION,
};

#[runtime_builtin(
    name = "asech",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::inverse_degree"
)]
async fn asech_builtin(value: Value) -> crate::BuiltinResult<Value> {
    execute(&SPEC, value).await
}

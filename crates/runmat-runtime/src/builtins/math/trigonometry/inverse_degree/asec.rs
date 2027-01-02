use super::{execute, Spec};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

pub(super) const SPEC: Spec = Spec {
    name: "asec",
    function: runmat_builtins::ASEC_FUNCTION,
    invalid_input: &runmat_builtins::ASEC_ERROR_INVALID_INPUT,
    internal: &runmat_builtins::ASEC_ERROR_INTERNAL,
    integer: &runmat_builtins::ASEC_INTEGER_INPUT_EXTENSION,
    logical: &runmat_builtins::ASEC_LOGICAL_INPUT_EXTENSION,
    character: &runmat_builtins::ASEC_CHARACTER_INPUT_EXTENSION,
    gpu_complex: &runmat_builtins::ASEC_GPU_REAL_COMPLEX_EXTENSION,
};

#[runtime_builtin(
    name = "asec",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::inverse_degree"
)]
async fn asec_builtin(value: Value) -> crate::BuiltinResult<Value> {
    execute(&SPEC, value).await
}

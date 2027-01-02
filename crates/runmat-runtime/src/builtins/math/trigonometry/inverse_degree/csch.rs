use super::{execute, Spec};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

pub(super) const SPEC: Spec = Spec {
    name: "csch",
    function: runmat_builtins::CSCH_FUNCTION,
    invalid_input: &runmat_builtins::CSCH_ERROR_INVALID_INPUT,
    internal: &runmat_builtins::CSCH_ERROR_INTERNAL,
    integer: &runmat_builtins::CSCH_INTEGER_INPUT_EXTENSION,
    logical: &runmat_builtins::CSCH_LOGICAL_INPUT_EXTENSION,
    character: &runmat_builtins::CSCH_CHARACTER_INPUT_EXTENSION,
    gpu_complex: &runmat_builtins::CSCH_GPU_REAL_COMPLEX_EXTENSION,
};

#[runtime_builtin(
    name = "csch",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::inverse_degree"
)]
async fn csch_builtin(value: Value) -> crate::BuiltinResult<Value> {
    execute(&SPEC, value).await
}

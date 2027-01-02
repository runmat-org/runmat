use super::{execute, Spec};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

pub(super) const SPEC: Spec = Spec {
    name: "acsch",
    function: runmat_builtins::ACSCH_FUNCTION,
    invalid_input: &runmat_builtins::ACSCH_ERROR_INVALID_INPUT,
    internal: &runmat_builtins::ACSCH_ERROR_INTERNAL,
    integer: &runmat_builtins::ACSCH_INTEGER_INPUT_EXTENSION,
    logical: &runmat_builtins::ACSCH_LOGICAL_INPUT_EXTENSION,
    character: &runmat_builtins::ACSCH_CHARACTER_INPUT_EXTENSION,
    gpu_complex: &runmat_builtins::ACSCH_GPU_REAL_COMPLEX_EXTENSION,
};

#[runtime_builtin(
    name = "acsch",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::inverse_degree"
)]
async fn acsch_builtin(value: Value) -> crate::BuiltinResult<Value> {
    execute(&SPEC, value).await
}

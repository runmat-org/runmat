//! MATLAB-compatible `metaclass` builtin backed by RunMat class metadata.
pub use runmat_builtins::{METACLASS_DESCRIPTOR, METACLASS_ERROR_TOO_MANY_OUTPUTS};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::introspection::class_identity::class_identity_for_value;
use runmat_macros::runtime_builtin;
use runmat_value::Value;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::introspection::metaclass")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "metaclass",
    op_kind: GpuOpKind::Custom("metadata"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::InheritInputs,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Metadata-only predicate. RunMat reports explicit gpuArray wrapper metadata and the underlying class for internal automatic residency without gathering buffers.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::introspection::metaclass")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "metaclass",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes:
        "Not eligible for fusion planning; metaclass executes on the host and produces metadata.",
};

#[runtime_builtin(
    name = "metaclass",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::metaclass"
)]
fn metaclass_builtin(value: Value) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs(
        &METACLASS_DESCRIPTOR,
        &METACLASS_ERROR_TOO_MANY_OUTPUTS,
        "metaclass",
    )?;
    let identity = class_identity_for_value(&value);
    Ok(Value::ClassRef(identity.into()))
}

#[cfg(test)]
mod tests;

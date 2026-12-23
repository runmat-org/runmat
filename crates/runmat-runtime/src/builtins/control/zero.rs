//! Zero extraction for SISO transfer-function control models.

use runmat_builtins::ZERO_ERRORS;
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::control::tf_model::{output_complex_column, TfModel};
use crate::BuiltinResult;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::control::zero")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "zero",
    op_kind: GpuOpKind::Custom("control-zeros"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "zero computes roots from host-side transfer-function metadata.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::control::zero")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "zero",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "zero is model analysis and is not fused.",
};

#[runtime_builtin(
    name = "zero",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::zero"
)]
async fn zero_builtin(sys: Value) -> BuiltinResult<Value> {
    if crate::builtins::common::validation::value_has_native_integer_class(&sys) {
        return Err(crate::build_runtime_error(
            "zero: input must be a dynamic-system model, not an integer value",
        )
        .with_builtin("zero")
        .with_identifier(
            ZERO_ERRORS[0]
                .identifier
                .expect("zero invalid-model descriptor identifier"),
        )
        .build()
        .into());
    }
    let model = TfModel::from_value_async(sys, "zero").await?;
    output_complex_column(model.zeros()?, "zero")
}

#[cfg(test)]
mod tests;

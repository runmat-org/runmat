//! Stability test for SISO transfer-function models.

use runmat_builtins::{ISSTABLE_ERROR_INVALID_MODEL, ISSTABLE_ERROR_UNSUPPORTED_MODEL};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::control::tf_model::{TfModel, TF_CLASS};
use crate::BuiltinResult;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::control::isstable")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "isstable",
    op_kind: GpuOpKind::Custom("control-stability"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "isstable analyzes host-side transfer-function metadata.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::control::isstable")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "isstable",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "isstable returns scalar model metadata and is not fused.",
};

#[runtime_builtin(
    name = "isstable",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::isstable"
)]
async fn isstable_builtin(sys: Value) -> BuiltinResult<Value> {
    // Reject invalid top-level model classes before recursively gathering any
    // provider-resident values from an object's properties.
    match &sys {
        Value::Object(object) if object.is_class(TF_CLASS) => {}
        Value::Object(object) => {
            return Err(crate::build_runtime_error(format!(
                "isstable: unsupported model class '{}'; only SISO tf objects are supported",
                object.class_name()
            ))
            .with_builtin("isstable")
            .with_identifier(
                ISSTABLE_ERROR_UNSUPPORTED_MODEL
                    .identifier
                    .expect("isstable unsupported-model descriptor identifier"),
            )
            .build()
            .into());
        }
        _ => {
            return Err(
                crate::build_runtime_error("isstable: input must be a SISO tf object")
                    .with_builtin("isstable")
                    .with_identifier(
                        ISSTABLE_ERROR_INVALID_MODEL
                            .identifier
                            .expect("isstable invalid-model descriptor identifier"),
                    )
                    .build()
                    .into(),
            );
        }
    }
    let model = TfModel::from_value_async(sys, "isstable").await?;
    Ok(Value::Bool(model.is_stable()?))
}

#[cfg(test)]
mod tests;

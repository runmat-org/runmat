//! Pole extraction for transfer-function and state-space control models.

use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::control::tf_model::{
    control_error, output_complex_column, ss_poles_from_object_async, TfModel, SS_CLASS, TF_CLASS,
};
use crate::BuiltinResult;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::control::pole")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "pole",
    op_kind: GpuOpKind::Custom("control-poles"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "pole computes roots or state-matrix eigenvalues from host-side model metadata.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::control::pole")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "pole",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "pole is model analysis and is not fused.",
};

#[runtime_builtin(
    name = "pole",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::pole"
)]
async fn pole_builtin(sys: Value) -> BuiltinResult<Value> {
    let poles = match sys {
        Value::Object(object) if object.is_class(TF_CLASS) => {
            TfModel::from_value_async(Value::Object(object), "pole")
                .await?
                .poles()?
        }
        Value::Object(object) if object.is_class(SS_CLASS) => {
            ss_poles_from_object_async(&object, "pole").await?.0
        }
        Value::Object(object) => {
            return Err(control_error(
                "pole",
                "RunMat:pole:UnsupportedModel",
                format!(
                    "pole: unsupported model class '{}'; supported classes are tf and ss",
                    object.class_name()
                ),
            ));
        }
        other => {
            return Err(control_error(
                "pole",
                "RunMat:pole:InvalidModel",
                format!(
                    "pole: expected a tf or ss object, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            ));
        }
    };
    output_complex_column(poles, "pole")
}

#[cfg(test)]
mod tests;

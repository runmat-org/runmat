//! `numel` execution binding and compatibility-gated selector extension.

use super::dimension_metadata::VisibleDimensions;
use super::shape_query::{parse_dimension_arguments, DimensionSelectorError, EmptySelectorPolicy};
use super::structural_output::exact_double;
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_builtins::{BuiltinErrorDescriptor, NUMEL_CATALOG_ENTRY};
use runmat_value::Value;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::array::introspection::numel")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "numel",
    op_kind: GpuOpKind::Custom("metadata"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Computes the element count from validated host, resident, or distributed shape metadata without provider dispatch or payload transfer.",
};

#[runmat_macros::register_fusion_spec(
    builtin_path = "crate::builtins::array::introspection::numel"
)]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "numel",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "Host scalar metadata query that forms a fusion boundary.",
};

#[runmat_macros::runtime_builtin(
    name = "numel",
    binding_variant = "default",
    builtin_path = "crate::builtins::array::introspection::numel"
)]
async fn numel_builtin(
    value: Value,
    selectors: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    reject_excess_outputs()?;
    let dimensions = VisibleDimensions::from_value(&value)
        .await
        .map_err(|detail| descriptor_error(&runmat_builtins::NUMEL_ERROR_INTERNAL, detail))?;
    let count = if selectors.is_empty() {
        dimensions.product()
    } else {
        crate::compatibility::ensure_builtin_extension_enabled(
            &runmat_builtins::NUMEL_DIMENSIONS_EXTENSION,
            NUMEL_CATALOG_ENTRY.identity.name,
        )?;
        let selectors = parse_dimension_arguments(selectors.view(), EmptySelectorPolicy::Reject)
            .map_err(selector_error)?;
        dimensions.selected_product(selectors.values())
    }
    .ok_or_else(|| {
        descriptor_error(
            &runmat_builtins::NUMEL_ERROR_RESULT_NOT_EXACT,
            "dimension product exceeds the structural range",
        )
    })?;
    exact_double(count).map(Value::Num).ok_or_else(|| {
        descriptor_error(
            &runmat_builtins::NUMEL_ERROR_RESULT_NOT_EXACT,
            format!("element count {count} cannot be represented exactly as double"),
        )
    })
}

fn reject_excess_outputs() -> BuiltinResult<()> {
    if matches!(crate::output_count::current_output_count(), Some(count) if count > 1) {
        return Err(descriptor_error(
            &runmat_builtins::NUMEL_ERROR_TOO_MANY_OUTPUTS,
            "only one output is defined",
        ));
    }
    Ok(())
}

fn selector_error(error: DimensionSelectorError) -> RuntimeError {
    let descriptor = match error {
        DimensionSelectorError::ArgumentType => &runmat_builtins::NUMEL_ERROR_DIM_ARG_TYPE,
        DimensionSelectorError::VectorShape => &runmat_builtins::NUMEL_ERROR_DIM_VECTOR_SHAPE,
        DimensionSelectorError::Empty => &runmat_builtins::NUMEL_ERROR_DIM_EMPTY,
        DimensionSelectorError::NonFinite => &runmat_builtins::NUMEL_ERROR_DIM_NON_FINITE,
        DimensionSelectorError::NonInteger => &runmat_builtins::NUMEL_ERROR_DIM_NON_INTEGER,
        DimensionSelectorError::LessThanOne => &runmat_builtins::NUMEL_ERROR_DIM_LT_ONE,
        DimensionSelectorError::OutOfRange => &runmat_builtins::NUMEL_ERROR_DIM_RANGE,
        DimensionSelectorError::VectorInScalarList => &runmat_builtins::NUMEL_ERROR_DIM_SCALAR_LIST,
    };
    descriptor_error(descriptor, descriptor.when)
}

fn descriptor_error(
    descriptor: &'static BuiltinErrorDescriptor,
    detail: impl std::fmt::Display,
) -> RuntimeError {
    let mut builder = build_runtime_error(format!("{}: {detail}", descriptor.message))
        .with_builtin(NUMEL_CATALOG_ENTRY.identity.name);
    if let Some(identifier) = descriptor.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
mod tests;

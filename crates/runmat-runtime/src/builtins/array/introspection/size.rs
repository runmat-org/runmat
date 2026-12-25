//! MATLAB-compatible `size` execution binding.

use super::dimension_metadata::VisibleDimensions;
use super::shape_query::{parse_dimension_arguments, DimensionSelectorError, EmptySelectorPolicy};
use super::structural_output::{exact_double, row_vector, StructuralOutputError};
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_builtins::{BuiltinErrorDescriptor, SIZE_CATALOG_ENTRY};
use runmat_value::Value;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::array::introspection::size")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "size",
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
    notes: "Reads validated host, resident, or distributed shape metadata without provider dispatch or payload transfer; returns host double values.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::array::introspection::size")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "size",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "Host metadata query that forms a fusion boundary.",
};

#[runmat_macros::runtime_builtin(
    name = "size",
    binding_variant = "default",
    builtin_path = "crate::builtins::array::introspection::size"
)]
async fn size_builtin(
    value: Value,
    selectors: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let dimensions = VisibleDimensions::from_value(&value)
        .await
        .map_err(|detail| descriptor_error(&runmat_builtins::SIZE_ERROR_INTERNAL, detail))?;
    if selectors.is_empty() {
        return unselected_size(&dimensions);
    }
    let selectors = parse_dimension_arguments(selectors.view(), EmptySelectorPolicy::Allow)
        .map_err(selector_error)?;
    let values = selectors
        .values()
        .iter()
        .map(|dimension| dimensions.extent(*dimension))
        .collect::<Vec<_>>();
    selected_size(&values)
}

fn unselected_size(dimensions: &VisibleDimensions) -> BuiltinResult<Value> {
    match crate::output_count::current_output_count() {
        Some(0) => Ok(Value::output_list(Vec::new())),
        Some(count) if count > 1 => {
            let values = dimensions.collapsed_outputs(count).ok_or_else(|| {
                descriptor_error(
                    &runmat_builtins::SIZE_ERROR_RESULT_NOT_EXACT,
                    "collapsed dimension product exceeds the structural range",
                )
            })?;
            scalar_outputs(&values)
        }
        _ => structural_row(dimensions.reported_size()),
    }
}

fn selected_size(values: &[u64]) -> BuiltinResult<Value> {
    match crate::output_count::current_output_count() {
        Some(0) => Ok(Value::output_list(Vec::new())),
        Some(count) if count > 1 => {
            if count != values.len() {
                return Err(descriptor_error(
                    &runmat_builtins::SIZE_ERROR_OUTPUT_COUNT,
                    format!(
                        "requested {count} outputs for {} queried dimensions",
                        values.len()
                    ),
                ));
            }
            scalar_outputs(values)
        }
        _ if values.len() == 1 => scalar_value(values[0]),
        _ => structural_row(values),
    }
}

fn scalar_outputs(values: &[u64]) -> BuiltinResult<Value> {
    values
        .iter()
        .copied()
        .map(scalar_value)
        .collect::<BuiltinResult<Vec<_>>>()
        .map(Value::output_list)
}

fn scalar_value(value: u64) -> BuiltinResult<Value> {
    exact_double(value).map(Value::Num).ok_or_else(|| {
        descriptor_error(
            &runmat_builtins::SIZE_ERROR_RESULT_NOT_EXACT,
            format!("dimension extent {value} cannot be represented exactly as double"),
        )
    })
}

fn structural_row(values: &[u64]) -> BuiltinResult<Value> {
    row_vector(values).map_err(|error| match error {
        StructuralOutputError::NotExactlyRepresentable(value) => descriptor_error(
            &runmat_builtins::SIZE_ERROR_RESULT_NOT_EXACT,
            format!("dimension extent {value} cannot be represented exactly as double"),
        ),
        StructuralOutputError::Tensor(detail) => {
            descriptor_error(&runmat_builtins::SIZE_ERROR_INTERNAL, detail)
        }
    })
}

fn selector_error(error: DimensionSelectorError) -> RuntimeError {
    let descriptor = match error {
        DimensionSelectorError::ArgumentType | DimensionSelectorError::Empty => {
            &runmat_builtins::SIZE_ERROR_DIM_ARG_TYPE
        }
        DimensionSelectorError::VectorShape => &runmat_builtins::SIZE_ERROR_DIM_VECTOR_SHAPE,
        DimensionSelectorError::NonFinite => &runmat_builtins::SIZE_ERROR_DIM_NON_FINITE,
        DimensionSelectorError::NonInteger => &runmat_builtins::SIZE_ERROR_DIM_NON_INTEGER,
        DimensionSelectorError::LessThanOne => &runmat_builtins::SIZE_ERROR_DIM_LT_ONE,
        DimensionSelectorError::OutOfRange => &runmat_builtins::SIZE_ERROR_DIM_RANGE,
        DimensionSelectorError::VectorInScalarList => &runmat_builtins::SIZE_ERROR_DIM_SCALAR_LIST,
    };
    descriptor_error(descriptor, descriptor.when)
}

fn descriptor_error(
    descriptor: &'static BuiltinErrorDescriptor,
    detail: impl std::fmt::Display,
) -> RuntimeError {
    let mut builder = build_runtime_error(format!("{}: {detail}", descriptor.message))
        .with_builtin(SIZE_CATALOG_ENTRY.identity.name);
    if let Some(identifier) = descriptor.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
mod tests;

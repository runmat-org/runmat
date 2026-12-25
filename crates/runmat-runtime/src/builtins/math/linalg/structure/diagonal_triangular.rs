//! MATLAB-compatible `isdiag`, `istril`, and `istriu` matrix-structure predicates.

use log::debug;
use runmat_accelerate_api::{GpuTensorHandle, GpuTensorStorage, ProviderBandwidth};
use runmat_builtins::BuiltinErrorDescriptor;

#[cfg(test)]
use runmat_builtins::{ISDIAG_DESCRIPTOR, ISTRIL_DESCRIPTOR, ISTRIU_DESCRIPTOR};
use runmat_builtins::{
    ISDIAG_ERROR_INTERNAL, ISDIAG_ERROR_INVALID_INPUT, ISDIAG_INTEGER_INPUT_EXTENSION,
    ISTRIL_ERROR_INTERNAL, ISTRIL_ERROR_INVALID_INPUT, ISTRIL_INTEGER_INPUT_EXTENSION,
    ISTRIU_ERROR_INTERNAL, ISTRIU_ERROR_INVALID_INPUT, ISTRIU_INTEGER_INPUT_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{
    ComplexTensor, IntValue, LogicalArray, NumericStorage, SparseTensor, Tensor, Value,
};

use crate::builtins::common::gpu_helpers;
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ProviderHook, ReductionNaN, ResidencyPolicy, ScalarType, ShapeRequirements,
};
use crate::builtins::common::tensor as tensor_utils;
#[cfg(test)]
use crate::builtins::math::linalg::type_resolvers::logical_scalar_type;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

#[runmat_macros::register_gpu_spec(
    builtin_path = "crate::builtins::math::linalg::structure::diagonal_triangular"
)]
pub const ISDIAG_GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "isdiag",
    op_kind: GpuOpKind::Custom("structure_analysis"),
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[ProviderHook::Custom("bandwidth")],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Real and logical gpuArray inputs use the provider bandwidth hook and read back only the small [lower, upper] result. Complex-interleaved inputs and providers without bandwidth support fall back to the host path.",
};

#[runmat_macros::register_gpu_spec(
    builtin_path = "crate::builtins::math::linalg::structure::diagonal_triangular"
)]
pub const ISTRIL_GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "istril",
    op_kind: GpuOpKind::Custom("structure_analysis"),
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[ProviderHook::Custom("bandwidth")],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes:
        "Real and logical gpuArray inputs use the provider bandwidth hook and read back only the small [lower, upper] result. Complex-interleaved inputs and providers without bandwidth support fall back to the host path.",
};

#[runmat_macros::register_gpu_spec(
    builtin_path = "crate::builtins::math::linalg::structure::diagonal_triangular"
)]
pub const ISTRIU_GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "istriu",
    op_kind: GpuOpKind::Custom("structure_analysis"),
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[ProviderHook::Custom("bandwidth")],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes:
        "Real and logical gpuArray inputs use the provider bandwidth hook and read back only the small [lower, upper] result. Complex-interleaved inputs and providers without bandwidth support fall back to the host path.",
};

#[runmat_macros::register_fusion_spec(
    builtin_path = "crate::builtins::math::linalg::structure::diagonal_triangular"
)]
pub const ISDIAG_FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "isdiag",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "Returns a host logical scalar and acts as a fusion sink.",
};

#[runmat_macros::register_fusion_spec(
    builtin_path = "crate::builtins::math::linalg::structure::diagonal_triangular"
)]
pub const ISTRIL_FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "istril",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "Returns a host logical scalar and acts as a fusion sink.",
};

#[runmat_macros::register_fusion_spec(
    builtin_path = "crate::builtins::math::linalg::structure::diagonal_triangular"
)]
pub const ISTRIU_FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "istriu",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "Returns a host logical scalar and acts as a fusion sink.",
};

#[derive(Clone, Copy)]
enum StructurePredicate {
    Diagonal,
    LowerTriangular,
    UpperTriangular,
}

#[derive(Clone, Copy)]
struct BuiltinContext {
    name: &'static str,
    invalid_input: &'static BuiltinErrorDescriptor,
    internal: &'static BuiltinErrorDescriptor,
}

#[runtime_builtin(
    name = "isdiag",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::linalg::structure::diagonal_triangular"
)]
async fn isdiag_builtin(value: Value) -> BuiltinResult<Value> {
    if value_has_integer_storage(&value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &ISDIAG_INTEGER_INPUT_EXTENSION,
            "isdiag",
        )?;
    }
    structure_predicate_builtin(
        value,
        StructurePredicate::Diagonal,
        BuiltinContext {
            name: "isdiag",
            invalid_input: &ISDIAG_ERROR_INVALID_INPUT,
            internal: &ISDIAG_ERROR_INTERNAL,
        },
    )
    .await
}

fn value_has_integer_storage(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(value) if value.integer_storage().is_some())
        || matches!(value, Value::ComplexTensor(value) if value.integer_storage().is_some())
        || matches!(value, Value::SparseTensor(value) if value.integer_storage().is_some())
        || matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_integer_type(handle).is_some())
}

#[runtime_builtin(
    name = "istril",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::linalg::structure::diagonal_triangular"
)]
async fn istril_builtin(value: Value) -> BuiltinResult<Value> {
    if value_has_integer_storage(&value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &ISTRIL_INTEGER_INPUT_EXTENSION,
            "istril",
        )?;
    }
    structure_predicate_builtin(
        value,
        StructurePredicate::LowerTriangular,
        BuiltinContext {
            name: "istril",
            invalid_input: &ISTRIL_ERROR_INVALID_INPUT,
            internal: &ISTRIL_ERROR_INTERNAL,
        },
    )
    .await
}

#[runtime_builtin(
    name = "istriu",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::linalg::structure::diagonal_triangular"
)]
async fn istriu_builtin(value: Value) -> BuiltinResult<Value> {
    if value_has_integer_storage(&value) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &ISTRIU_INTEGER_INPUT_EXTENSION,
            "istriu",
        )?;
    }
    structure_predicate_builtin(
        value,
        StructurePredicate::UpperTriangular,
        BuiltinContext {
            name: "istriu",
            invalid_input: &ISTRIU_ERROR_INVALID_INPUT,
            internal: &ISTRIU_ERROR_INTERNAL,
        },
    )
    .await
}

async fn structure_predicate_builtin(
    value: Value,
    predicate: StructurePredicate,
    ctx: BuiltinContext,
) -> BuiltinResult<Value> {
    if let Value::GpuTensor(handle) = value {
        return Ok(Value::Bool(
            gpu_structure_predicate(handle, predicate, ctx).await?,
        ));
    }
    let matrix = MatrixInput::from_value(value, ctx).await?;
    Ok(Value::Bool(matrix.satisfies(predicate)))
}

async fn gpu_structure_predicate(
    handle: GpuTensorHandle,
    predicate: StructurePredicate,
    ctx: BuiltinContext,
) -> BuiltinResult<bool> {
    gpu_helpers::require_resident_compute_owner(&handle, || {
        runtime_error_with_detail(ctx, ctx.internal, "no acceleration provider owns the input")
    })?;
    if runmat_accelerate_api::handle_storage(&handle) != GpuTensorStorage::ComplexInterleaved {
        let Some((_rows, _cols)) = matrix_dims_or_false(handle.shape()) else {
            return Ok(false);
        };
        if let Some(provider) = gpu_helpers::exact_provider_for_handle(&handle) {
            let _residency = gpu_helpers::ResidencyRestoreGuard::new(&handle);
            match provider.bandwidth(&handle) {
                Ok(bandwidth) => {
                    return Ok(bandwidth_satisfies(bandwidth, predicate));
                }
                Err(err)
                    if crate::builtins::common::gpu_helpers::provider_hook_allows_host_fallback(
                        &err,
                    ) =>
                {
                    debug!("{}: provider bandwidth fallback: {err}", ctx.name);
                }
                Err(err) => {
                    return Err(crate::runtime_error::with_provider_execution_source(
                        runtime_error_with_detail(ctx, ctx.internal, &err),
                        runmat_accelerate_api::ProviderExecutionError::from(err),
                    ))
                }
            }
        }
    }

    let matrix = matrix_from_gpu(handle, ctx).await?;
    Ok(matrix.satisfies(predicate))
}

fn bandwidth_satisfies(bandwidth: ProviderBandwidth, predicate: StructurePredicate) -> bool {
    match predicate {
        StructurePredicate::Diagonal => bandwidth.lower == 0 && bandwidth.upper == 0,
        StructurePredicate::LowerTriangular => bandwidth.upper == 0,
        StructurePredicate::UpperTriangular => bandwidth.lower == 0,
    }
}

enum MatrixInput {
    DenseReal {
        rows: usize,
        cols: usize,
        data: Vec<f64>,
    },
    DenseInteger {
        rows: usize,
        cols: usize,
        data: Vec<IntValue>,
    },
    DenseComplex {
        rows: usize,
        cols: usize,
        data: Vec<(f64, f64)>,
    },
    Sparse(SparseTensor),
    TooManyDimensions,
}

impl MatrixInput {
    async fn from_value(value: Value, ctx: BuiltinContext) -> BuiltinResult<Self> {
        if let Value::GpuTensor(handle) = value {
            gpu_helpers::require_resident_compute_owner(&handle, || {
                runtime_error_with_detail(
                    ctx,
                    ctx.internal,
                    "no acceleration provider owns the input",
                )
            })?;
            return matrix_from_gpu(handle, ctx).await;
        }
        matrix_from_host_value(value, ctx)
    }

    fn satisfies(&self, predicate: StructurePredicate) -> bool {
        match self {
            Self::DenseReal { rows, cols, data } => {
                dense_real_satisfies(*rows, *cols, data, predicate)
            }
            Self::DenseInteger { rows, cols, data } => {
                dense_integer_satisfies(*rows, *cols, data, predicate)
            }
            Self::DenseComplex { rows, cols, data } => {
                dense_complex_satisfies(*rows, *cols, data, predicate)
            }
            Self::Sparse(sparse) => sparse_satisfies(sparse, predicate),
            Self::TooManyDimensions => false,
        }
    }
}

fn matrix_from_host_value(value: Value, ctx: BuiltinContext) -> BuiltinResult<MatrixInput> {
    match value {
        Value::Tensor(tensor) => matrix_from_real_tensor(tensor, ctx),
        Value::LogicalArray(logical) => matrix_from_logical(logical, ctx),
        Value::SparseTensor(sparse) => Ok(MatrixInput::Sparse(sparse)),
        Value::ComplexTensor(tensor) => matrix_from_complex_tensor(tensor, ctx),
        Value::Num(n) => Ok(MatrixInput::DenseReal {
            rows: 1,
            cols: 1,
            data: vec![n],
        }),
        Value::Int(i) => Ok(MatrixInput::DenseReal {
            rows: 1,
            cols: 1,
            data: vec![i.to_f64()],
        }),
        Value::Bool(b) => Ok(MatrixInput::DenseReal {
            rows: 1,
            cols: 1,
            data: vec![if b { 1.0 } else { 0.0 }],
        }),
        Value::Complex(re, im) => Ok(MatrixInput::DenseComplex {
            rows: 1,
            cols: 1,
            data: vec![(re, im)],
        }),
        other => Err(runtime_error_with_detail(
            ctx,
            ctx.invalid_input,
            format!(
                "unsupported input type {}; expected numeric, logical, sparse, complex, or gpuArray matrix", crate::value_text!(other)),
        )),
    }
}

async fn matrix_from_gpu(
    handle: GpuTensorHandle,
    ctx: BuiltinContext,
) -> BuiltinResult<MatrixInput> {
    let owner = gpu_helpers::exact_provider_for_handle(&handle).ok_or_else(|| {
        runtime_error_with_detail(ctx, ctx.internal, "no acceleration provider owns the input")
    })?;
    let gathered = gpu_helpers::download_value_preserving_residency_async(owner, &handle)
        .await
        .map_err(|err| runtime_error_with_detail(ctx, ctx.internal, err))?;
    matrix_from_host_value(gathered, ctx)
}

fn matrix_from_real_tensor(tensor: Tensor, ctx: BuiltinContext) -> BuiltinResult<MatrixInput> {
    let Some((rows, cols)) = matrix_dims_or_false(tensor.shape()) else {
        return Ok(MatrixInput::TooManyDimensions);
    };
    if rows
        .checked_mul(cols)
        .is_none_or(|len| len > tensor_utils::tensor_element_len(&tensor))
    {
        return Err(runtime_error_with_detail(
            ctx,
            ctx.internal,
            "tensor shape exceeds backing data length",
        ));
    }
    match tensor
        .into_numeric_storage()
        .map_err(|error| runtime_error_with_detail(ctx, ctx.internal, error))?
    {
        NumericStorage::F64(data) => Ok(MatrixInput::DenseReal { rows, cols, data }),
        NumericStorage::F32(data) => Ok(MatrixInput::DenseReal {
            rows,
            cols,
            data: data.into_iter().map(f64::from).collect(),
        }),
        storage => Ok(MatrixInput::DenseInteger {
            rows,
            cols,
            data: storage
                .into_integer_storage()
                .expect("non-floating numeric storage is integer")
                .exact_values(),
        }),
    }
}

fn matrix_from_complex_tensor(
    tensor: ComplexTensor,
    ctx: BuiltinContext,
) -> BuiltinResult<MatrixInput> {
    let Some((rows, cols)) = matrix_dims_or_false(tensor.shape()) else {
        return Ok(MatrixInput::TooManyDimensions);
    };
    if rows
        .checked_mul(cols)
        .is_none_or(|len| len > tensor_utils::complex_tensor_element_len(&tensor))
    {
        return Err(runtime_error_with_detail(
            ctx,
            ctx.internal,
            "complex tensor shape exceeds backing data length",
        ));
    }
    Ok(MatrixInput::DenseComplex {
        rows,
        cols,
        data: tensor_utils::complex_tensor_into_values_complex64(tensor)
            .into_iter()
            .map(|value| (value.re, value.im))
            .collect(),
    })
}

fn matrix_from_logical(logical: LogicalArray, ctx: BuiltinContext) -> BuiltinResult<MatrixInput> {
    let Some((rows, cols)) = matrix_dims_or_false(&logical.shape) else {
        return Ok(MatrixInput::TooManyDimensions);
    };
    if rows
        .checked_mul(cols)
        .is_none_or(|len| len > logical.data.len())
    {
        return Err(runtime_error_with_detail(
            ctx,
            ctx.internal,
            "logical array shape exceeds backing data length",
        ));
    }
    Ok(MatrixInput::DenseReal {
        rows,
        cols,
        data: logical
            .data
            .into_iter()
            .map(|value| if value != 0 { 1.0 } else { 0.0 })
            .collect(),
    })
}

fn matrix_dims_or_false(shape: &[usize]) -> Option<(usize, usize)> {
    match shape.len() {
        0 => Some((1, 1)),
        1 => Some((1, shape[0])),
        _ if shape[2..].iter().any(|&dim| dim != 1) => None,
        _ => Some((shape[0], shape[1])),
    }
}

fn dense_real_satisfies(
    rows: usize,
    cols: usize,
    data: &[f64],
    predicate: StructurePredicate,
) -> bool {
    scan_dense(
        rows,
        cols,
        |row, col| {
            let value = data[row + col * rows];
            value != 0.0 || value.is_nan()
        },
        predicate,
    )
}

fn dense_integer_satisfies(
    rows: usize,
    cols: usize,
    data: &[IntValue],
    predicate: StructurePredicate,
) -> bool {
    scan_dense(
        rows,
        cols,
        |row, col| !data[row + col * rows].is_zero(),
        predicate,
    )
}

fn dense_complex_satisfies(
    rows: usize,
    cols: usize,
    data: &[(f64, f64)],
    predicate: StructurePredicate,
) -> bool {
    scan_dense(
        rows,
        cols,
        |row, col| {
            let (re, im) = data[row + col * rows];
            !(re == 0.0 && im == 0.0)
        },
        predicate,
    )
}

fn scan_dense(
    rows: usize,
    cols: usize,
    mut is_nonzero: impl FnMut(usize, usize) -> bool,
    predicate: StructurePredicate,
) -> bool {
    for col in 0..cols {
        for row in 0..rows {
            if is_forbidden_nonzero(row, col, predicate) && is_nonzero(row, col) {
                return false;
            }
        }
    }
    true
}

fn sparse_satisfies(sparse: &SparseTensor, predicate: StructurePredicate) -> bool {
    for col in 0..sparse.cols {
        for idx in sparse.col_ptrs[col]..sparse.col_ptrs[col + 1] {
            let row = sparse.row_indices[idx];
            let value = sparse
                .numeric_value_at(idx)
                .expect("sparse structure keeps value storage aligned");
            if is_forbidden_nonzero(row, col, predicate) && (!value.is_zero() || !value.is_finite())
            {
                return false;
            }
        }
    }
    true
}

fn is_forbidden_nonzero(row: usize, col: usize, predicate: StructurePredicate) -> bool {
    match predicate {
        StructurePredicate::Diagonal => row != col,
        StructurePredicate::LowerTriangular => row < col,
        StructurePredicate::UpperTriangular => row > col,
    }
}

fn runtime_error_with_detail(
    ctx: BuiltinContext,
    error: &'static BuiltinErrorDescriptor,
    detail: impl std::fmt::Display,
) -> RuntimeError {
    let mut builder =
        build_runtime_error(format!("{}: {}", error.message, detail)).with_builtin(ctx.name);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
mod tests;

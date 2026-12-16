//! MATLAB-compatible `pagetranspose` builtin.

use crate::builtins::array::shape::permute::{
    permute_complex_tensor, permute_gpu, permute_logical_array, permute_string_array,
    permute_tensor,
};
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ProviderHook, ReductionNaN, ResidencyPolicy, ScalarType, ShapeRequirements,
};
use crate::builtins::common::tensor;
use crate::builtins::math::linalg::ops::transpose_sparse_tensor;
#[cfg(test)]
use crate::builtins::math::linalg::type_resolvers::page_transpose_type;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_builtins::BuiltinErrorDescriptor;

#[cfg(test)]
use runmat_builtins::PAGETRANSPOSE_DESCRIPTOR;
use runmat_builtins::{
    PAGETRANSPOSE_ERROR_INTERNAL, PAGETRANSPOSE_ERROR_INVALID_ARGUMENT,
    PAGETRANSPOSE_ERROR_INVALID_INPUT,
};
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, Value};

const NAME: &str = "pagetranspose";

#[runmat_macros::register_gpu_spec(
    builtin_path = "crate::builtins::math::linalg::ops::pagetranspose"
)]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: NAME,
    op_kind: GpuOpKind::Custom("permute"),
    supported_precisions: &[
        ScalarType::F32,
        ScalarType::F64,
        ScalarType::I32,
        ScalarType::Bool,
    ],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[ProviderHook::Custom("permute")],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes:
        "Equivalent to permute(X,[2 1 3:ndims(X)]); uses the provider permute hook when available and otherwise falls back to gather->host transpose->upload.",
};

#[runmat_macros::register_fusion_spec(
    builtin_path = "crate::builtins::math::linalg::ops::pagetranspose"
)]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: NAME,
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "Page-wise transpose acts as a fusion boundary because it changes array layout.",
};

fn builtin_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    builtin_error_with_message(error.message, error)
}

fn builtin_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn invalid_argument(message: impl Into<String>) -> RuntimeError {
    builtin_error_with_message(message, &PAGETRANSPOSE_ERROR_INVALID_ARGUMENT)
}

fn invalid_input(message: impl Into<String>) -> RuntimeError {
    builtin_error_with_message(message, &PAGETRANSPOSE_ERROR_INVALID_INPUT)
}

fn internal_error(message: impl Into<String>) -> RuntimeError {
    builtin_error_with_message(message, &PAGETRANSPOSE_ERROR_INTERNAL)
}

#[runtime_builtin(
    name = "pagetranspose",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::linalg::ops::pagetranspose"
)]
pub(super) async fn pagetranspose_builtin(
    mut args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let value = match args.len() {
        0 => return Err(builtin_error(&PAGETRANSPOSE_ERROR_INVALID_ARGUMENT)),
        1 => args
            .pop_front()
            .expect("validated single transpose argument"),
        _ => return Err(invalid_argument("pagetranspose: too many input arguments")),
    };
    pagetranspose_value(value).await
}

async fn pagetranspose_value(value: Value) -> BuiltinResult<Value> {
    match value {
        Value::GpuTensor(handle) => {
            let order = page_transpose_order(handle.shape().len());
            permute_gpu(NAME, handle, &order).await
        }
        Value::Tensor(t) => {
            let order = page_transpose_order_for_shape_len(t.shape().len());
            Ok(tensor::tensor_into_value(permute_tensor(NAME, t, &order)?))
        }
        Value::SparseTensor(s) => Ok(Value::SparseTensor(
            transpose_sparse_tensor(s, false)
                .map_err(|e| internal_error(format!("{NAME}: {e}")))?,
        )),
        Value::ComplexTensor(ct) => {
            let order = page_transpose_order_for_shape_len(ct.shape().len());
            Ok(Value::ComplexTensor(permute_complex_tensor(
                NAME, ct, &order,
            )?))
        }
        Value::LogicalArray(la) => {
            let order = page_transpose_order_for_shape_len(la.shape.len());
            Ok(Value::LogicalArray(permute_logical_array(
                NAME, la, &order,
            )?))
        }
        Value::CharArray(ca) => Ok(Value::CharArray(pagetranspose_char_array(ca)?)),
        Value::StringArray(sa) => {
            let order = page_transpose_order_for_shape_len(sa.shape.len());
            Ok(Value::StringArray(permute_string_array(NAME, sa, &order)?))
        }
        Value::Cell(ca) => Ok(Value::Cell(pagetranspose_cell_array(ca)?)),
        Value::Struct(s) => Ok(Value::Struct(s)),
        Value::StructArray(array) => {
            let mut order = (0..array.shape().len()).collect::<Vec<_>>();
            order.swap(0, 1);
            crate::aggregate::structure::operations::permute(array, &order)
                .map(Value::StructArray)
                .map_err(|error| {
                    crate::aggregate::structure::operations::remap(error, |message| {
                        internal_error(format!("{NAME}: {message}"))
                    })
                })
        }
        Value::Complex(re, im) => Ok(Value::Complex(re, im)),
        Value::Num(n) => Ok(Value::Num(n)),
        Value::Int(i) => Ok(Value::Int(i)),
        Value::Bool(b) => Ok(Value::Bool(b)),
        Value::String(s) => Ok(Value::String(s.into())),
        other => Err(invalid_input(format!(
            "pagetranspose: unsupported input type {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
    }
}

fn page_transpose_order(rank: usize) -> Vec<usize> {
    page_transpose_order_for_shape_len(rank)
}

fn page_transpose_order_for_shape_len(rank: usize) -> Vec<usize> {
    let rank = rank.max(2);
    let mut order: Vec<usize> = (1..=rank).collect();
    order.swap(0, 1);
    order
}

fn pagetranspose_cell_array(ca: CellArray) -> BuiltinResult<CellArray> {
    if ca.shape.len() > 2 {
        let order = page_transpose_order_for_shape_len(ca.shape.len());
        let (data, shape, _, _) = ca.into_parts();
        let (data, shape) = permute_cell_data(&data, &shape, &order)?;
        return CellArray::new_with_shape(data, shape)
            .map_err(|e| internal_error(format!("{NAME}: {e}")));
    }

    let rows = ca.rows;
    let cols = ca.cols;
    let mut out = Vec::with_capacity(ca.data().len());
    for r_out in 0..cols {
        for c_out in 0..rows {
            let src = c_out * cols + r_out;
            out.push(ca.data()[src].clone());
        }
    }
    CellArray::new(out, cols, rows).map_err(|e| internal_error(format!("{NAME}: {e}")))
}

fn pagetranspose_char_array(ca: runmat_value::CharArray) -> BuiltinResult<runmat_value::CharArray> {
    let rows = ca.rows;
    let cols = ca.cols;
    if ca.data().is_empty() {
        return runmat_value::CharArray::from_code_units(Vec::new(), cols, rows)
            .map_err(|e| internal_error(format!("{NAME}: {e}")));
    }
    let mut out = vec![runmat_value::Utf16CodeUnit::from_raw(0); ca.data().len()];
    for r in 0..rows {
        for c in 0..cols {
            let src = r * cols + c;
            let dst = c * rows + r;
            if src < ca.data().len() && dst < out.len() {
                out[dst] = ca.data()[src];
            }
        }
    }
    runmat_value::CharArray::from_code_units(out, cols, rows)
        .map_err(|e| internal_error(format!("{NAME}: {e}")))
}

fn permute_cell_data(
    data: &[Value],
    shape: &[usize],
    order: &[usize],
) -> BuiltinResult<(Vec<Value>, Vec<usize>)> {
    let mut src_shape = shape.to_vec();
    if src_shape.len() < order.len() {
        src_shape.extend(std::iter::repeat_n(1, order.len() - src_shape.len()));
    }
    let total = src_shape
        .iter()
        .try_fold(1usize, |acc, dim| acc.checked_mul(*dim));
    if total != Some(data.len()) {
        return Err(internal_error(format!(
            "{NAME}: cell data length does not match shape product"
        )));
    }

    let zero_based: Vec<usize> = order.iter().map(|idx| idx - 1).collect();
    let mut dst_shape = vec![0usize; order.len()];
    for (dst_dim, &src_dim) in zero_based.iter().enumerate() {
        dst_shape[dst_dim] = src_shape[src_dim];
    }

    let src_strides = compute_strides(&src_shape);
    let dst_total: usize = dst_shape.iter().product();
    let mut dst_coords = vec![0usize; order.len()];
    let mut src_coords = vec![0usize; order.len()];
    let mut out = Vec::with_capacity(dst_total);

    for dst_index in 0..dst_total {
        let mut rem = dst_index;
        for (dim, &size) in dst_shape.iter().enumerate() {
            dst_coords[dim] = if size == 0 { 0 } else { rem % size };
            if size != 0 {
                rem /= size;
            }
        }
        for (dst_dim, &src_dim) in zero_based.iter().enumerate() {
            src_coords[src_dim] = dst_coords[dst_dim];
        }
        let src_index = src_coords
            .iter()
            .enumerate()
            .map(|(dim, coord)| coord * src_strides[dim])
            .sum::<usize>();
        out.push(data[src_index].clone());
    }

    Ok((out, dst_shape))
}

fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = Vec::with_capacity(shape.len());
    let mut stride = 1usize;
    for &dim in shape {
        strides.push(stride);
        stride = stride.saturating_mul(dim);
    }
    strides
}

#[cfg(test)]
mod tests;

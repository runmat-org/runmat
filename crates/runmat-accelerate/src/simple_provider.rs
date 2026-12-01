use crate::host_lu::{lu_factor_host, LuHostFactors};
mod allocation_state;
use allocation_state::{integer_registry, numeric_registry, registry};
mod arithmetic;
mod constructors;
mod deep_learning_activation;
mod dimensional_extrema;
mod dot;
mod elementwise_extrema;
mod gather;
mod iir;
mod imfilter;
mod integer_floating_sum;
mod linalg;
mod logarithms;
mod logical;
mod matmul;
mod median;
mod nan;
mod numeric_download;
mod numeric_reduction;
#[cfg(test)]
mod owning_routes;
mod power;
mod random_child;
mod remainder;
mod select;
mod view_plan;
mod structural_move;
mod unary;
use crate::sortrows_host::{sort_rows_host, SortRowsHostOutputs};
use crate::telemetry::AccelTelemetry;
use anyhow::{anyhow, ensure, Result};
use once_cell::sync::OnceCell;
use runmat_accelerate_api::{
    AccelDownloadFuture, AccelIntegerDownloadFuture, AccelNumericDownloadFuture, AccelProvider,
    AccelProviderFuture, CorrcoefOptions, CovarianceOptions, FindDirection, FspecialRequest,
    GpuTensorHandle, GpuTensorStorage, HostIntegerDataOwned, HostIntegerTensorOwned,
    HostIntegerTensorView, HostNumericDataOwned, HostNumericDataView, HostNumericTensorOwned,
    HostNumericTensorView, HostTensorOwned, HostTensorView, ImfilterOptions, IntegerElementType,
    NumericElementType, PagefunRequest, ProviderAdamUpdateRequest, ProviderAdamUpdateResult,
    ProviderBandwidth, ProviderBitModulationRequest, ProviderBlackScholesPriceRequest,
    ProviderBlackScholesPriceResult, ProviderCholResult, ProviderCondNorm, ProviderConv1dOptions,
    ProviderConvMode, ProviderConvOrientation, ProviderCovarianceToCorrelationResult,
    ProviderCrossentropyMode, ProviderCrossentropyRequest, ProviderCrossentropyResult,
    ProviderEigResult, ProviderFindResult, ProviderHermitianKind, ProviderIirFilterOptions,
    ProviderIirFilterResult, ProviderInterp1Extrapolation, ProviderInterp1Method,
    ProviderInterp1Request, ProviderInvOptions, ProviderLinsolveOptions, ProviderLinsolveResult,
    ProviderLuResult, ProviderModulationRequest, ProviderMovingWindowEndpoints,
    ProviderMovingWindowOp, ProviderMovingWindowRequest, ProviderNanMode, ProviderNdgridRequest,
    ProviderNdgridResult, ProviderNormOrder, ProviderPinvOptions, ProviderPolyderQuotient,
    ProviderPrecision, ProviderQrOptions, ProviderQrResult, ProviderScanDirection,
    ProviderStdNormalization, ProviderSymmetryKind, ProviderTrapezoidSpacing, SetdiffOptions,
    SetdiffResult, SortComparison, SortResult, SortRowsColumnSpec, UniqueOptions, UniqueResult,
};
use runmat_runtime::builtins::array::sorting_sets::unique;
use runmat_runtime::builtins::common::broadcast::{
    broadcast_index as runtime_broadcast_index, broadcast_shapes as runtime_broadcast_shapes,
    compute_strides as runtime_compute_strides,
};
use runmat_runtime::builtins::stats::summary::{
    corrcoef_from_tensors as runtime_corrcoef_from_tensors,
    cov_from_tensors as runtime_cov_from_tensors, CovWeightSpec,
};
use runmat_runtime::RuntimeError;
use runmat_value::{ComplexTensor, Tensor, Value};

use runmat_runtime::builtins::math::linalg::ops::{
    dot_host_real_for_provider, mldivide_host_real_for_provider, mrdivide_host_real_for_provider,
};
use runmat_runtime::builtins::math::linalg::solve::cond::cond_host_real_for_provider;
use runmat_runtime::builtins::math::linalg::solve::inv::inv_host_real_for_provider;
use runmat_runtime::builtins::math::linalg::solve::linsolve::linsolve_host_real_for_provider;
use runmat_runtime::builtins::math::linalg::solve::norm::norm_host_real_for_provider;
use runmat_runtime::builtins::math::linalg::solve::pinv::pinv_host_real_for_provider;
use runmat_runtime::builtins::math::linalg::solve::rank_host_real_for_provider;
use runmat_runtime::builtins::math::linalg::solve::rcond::rcond_host_real_for_provider;
use runmat_runtime::builtins::math::linalg::structure::bandwidth::bandwidth_host_real_data;
use runmat_runtime::builtins::math::linalg::structure::ishermitian::ishermitian_host_real_data;
use runmat_runtime::builtins::math::linalg::structure::issymmetric::issymmetric_host_real_data;
use runmat_runtime::builtins::math::linalg::structure::symrcm::symrcm_host_real_data;
use runmat_runtime::builtins::math::reduction::{
    diff_tensor_host, gradient_complex_tensor_host, gradient_complex_tensor_host_with_coordinates,
    gradient_real_tensor_host, gradient_real_tensor_host_with_coordinates,
};
use std::cmp::Ordering as CmpOrdering;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

#[path = "simple_provider/sparse/mod.rs"]
mod sparse;

const PROVIDER_DEFAULT_SEED: u64 = 0x9e3779b97f4a7c15;
const PROVIDER_ID_BLOCK_SIZE: u64 = 1_000_000_000;

#[derive(Debug, Clone, PartialEq)]
enum InProcessNumericData {
    F64(Vec<f64>),
    F32(Vec<f32>),
    Integer(HostIntegerDataOwned),
}

impl InProcessNumericData {
    fn from_view(data: HostNumericDataView<'_>) -> Self {
        match data {
            HostNumericDataView::F64(values) => Self::F64(values.to_vec()),
            HostNumericDataView::F32(values) => Self::F32(values.to_vec()),
            HostNumericDataView::I8(values) => {
                Self::Integer(HostIntegerDataOwned::I8(values.to_vec()))
            }
            HostNumericDataView::I16(values) => {
                Self::Integer(HostIntegerDataOwned::I16(values.to_vec()))
            }
            HostNumericDataView::I32(values) => {
                Self::Integer(HostIntegerDataOwned::I32(values.to_vec()))
            }
            HostNumericDataView::I64(values) => {
                Self::Integer(HostIntegerDataOwned::I64(values.to_vec()))
            }
            HostNumericDataView::U8(values) => {
                Self::Integer(HostIntegerDataOwned::U8(values.to_vec()))
            }
            HostNumericDataView::U16(values) => {
                Self::Integer(HostIntegerDataOwned::U16(values.to_vec()))
            }
            HostNumericDataView::U32(values) => {
                Self::Integer(HostIntegerDataOwned::U32(values.to_vec()))
            }
            HostNumericDataView::U64(values) => {
                Self::Integer(HostIntegerDataOwned::U64(values.to_vec()))
            }
        }
    }

    fn into_host_numeric(self) -> HostNumericDataOwned {
        match self {
            Self::F64(values) => HostNumericDataOwned::F64(values),
            Self::F32(values) => HostNumericDataOwned::F32(values),
            Self::Integer(values) => values.into(),
        }
    }

    fn byte_len(&self) -> u64 {
        match self {
            Self::F64(values) => std::mem::size_of_val(values.as_slice()) as u64,
            Self::F32(values) => std::mem::size_of_val(values.as_slice()) as u64,
            Self::Integer(values) => integer_data_bytes(values),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::F64(values) => values.len(),
            Self::F32(values) => values.len(),
            Self::Integer(values) => match values {
                HostIntegerDataOwned::I8(values) => values.len(),
                HostIntegerDataOwned::I16(values) => values.len(),
                HostIntegerDataOwned::I32(values) => values.len(),
                HostIntegerDataOwned::I64(values) => values.len(),
                HostIntegerDataOwned::U8(values) => values.len(),
                HostIntegerDataOwned::U16(values) => values.len(),
                HostIntegerDataOwned::U32(values) => values.len(),
                HostIntegerDataOwned::U64(values) => values.len(),
            },
        }
    }
}

fn diagonalize_vector_values<T: Copy + Default>(
    values: &[T],
    offset: isize,
    out_rows: usize,
    out_cols: usize,
) -> Result<Vec<T>> {
    let total = out_rows
        .checked_mul(out_cols)
        .ok_or_else(|| anyhow!("diag: result size exceeds limits"))?;
    let mut output = vec![T::default(); total];
    for (index, value) in values.iter().copied().enumerate() {
        let (row, column) = diagonal_target_index(index, offset);
        if row < out_rows && column < out_cols {
            output[row + column * out_rows] = value;
        }
    }
    Ok(output)
}

fn extract_diagonal_values<T: Copy>(
    values: &[T],
    rows: usize,
    offset: isize,
    diagonal_len: usize,
) -> Result<Vec<T>> {
    let mut output = Vec::with_capacity(diagonal_len);
    for index in 0..diagonal_len {
        let (row, column) = diagonal_source_index(index, offset);
        let linear = column
            .checked_mul(rows)
            .and_then(|base| row.checked_add(base))
            .ok_or_else(|| anyhow!("diag: source index exceeds provider limits"))?;
        output.push(
            values
                .get(linear)
                .copied()
                .ok_or_else(|| anyhow!("diag: source shape exceeds physical buffer length"))?,
        );
    }
    Ok(output)
}

fn diagonalize_numeric_data(
    data: &InProcessNumericData,
    offset: isize,
    out_rows: usize,
    out_cols: usize,
) -> Result<InProcessNumericData> {
    macro_rules! diagonalize_integer {
        ($variant:ident, $values:expr) => {
            InProcessNumericData::Integer(HostIntegerDataOwned::$variant(
                diagonalize_vector_values($values, offset, out_rows, out_cols)?,
            ))
        };
    }
    Ok(match data {
        InProcessNumericData::F64(values) => InProcessNumericData::F64(diagonalize_vector_values(
            values, offset, out_rows, out_cols,
        )?),
        InProcessNumericData::F32(values) => InProcessNumericData::F32(diagonalize_vector_values(
            values, offset, out_rows, out_cols,
        )?),
        InProcessNumericData::Integer(values) => match values {
            HostIntegerDataOwned::I8(values) => diagonalize_integer!(I8, values),
            HostIntegerDataOwned::I16(values) => diagonalize_integer!(I16, values),
            HostIntegerDataOwned::I32(values) => diagonalize_integer!(I32, values),
            HostIntegerDataOwned::I64(values) => diagonalize_integer!(I64, values),
            HostIntegerDataOwned::U8(values) => diagonalize_integer!(U8, values),
            HostIntegerDataOwned::U16(values) => diagonalize_integer!(U16, values),
            HostIntegerDataOwned::U32(values) => diagonalize_integer!(U32, values),
            HostIntegerDataOwned::U64(values) => diagonalize_integer!(U64, values),
        },
    })
}

fn extract_numeric_diagonal(
    data: &InProcessNumericData,
    rows: usize,
    offset: isize,
    diagonal_len: usize,
) -> Result<InProcessNumericData> {
    macro_rules! extract_integer {
        ($variant:ident, $values:expr) => {
            InProcessNumericData::Integer(HostIntegerDataOwned::$variant(extract_diagonal_values(
                $values,
                rows,
                offset,
                diagonal_len,
            )?))
        };
    }
    Ok(match data {
        InProcessNumericData::F64(values) => {
            InProcessNumericData::F64(extract_diagonal_values(values, rows, offset, diagonal_len)?)
        }
        InProcessNumericData::F32(values) => {
            InProcessNumericData::F32(extract_diagonal_values(values, rows, offset, diagonal_len)?)
        }
        InProcessNumericData::Integer(values) => match values {
            HostIntegerDataOwned::I8(values) => extract_integer!(I8, values),
            HostIntegerDataOwned::I16(values) => extract_integer!(I16, values),
            HostIntegerDataOwned::I32(values) => extract_integer!(I32, values),
            HostIntegerDataOwned::I64(values) => extract_integer!(I64, values),
            HostIntegerDataOwned::U8(values) => extract_integer!(U8, values),
            HostIntegerDataOwned::U16(values) => extract_integer!(U16, values),
            HostIntegerDataOwned::U32(values) => extract_integer!(U32, values),
            HostIntegerDataOwned::U64(values) => extract_integer!(U64, values),
        },
    })
}

static NEXT_PROVIDER_ID_BASE: AtomicU64 = AtomicU64::new(PROVIDER_ID_BLOCK_SIZE);

fn cast_f64_to_integer_data(values: &[f64], target: IntegerElementType) -> HostIntegerDataOwned {
    match target {
        IntegerElementType::I8 => HostIntegerDataOwned::I8(
            values
                .iter()
                .map(|&value| cast_f64_to_signed(value, i8::MIN as f64, i8::MAX as f64) as i8)
                .collect(),
        ),
        IntegerElementType::I16 => HostIntegerDataOwned::I16(
            values
                .iter()
                .map(|&value| cast_f64_to_signed(value, i16::MIN as f64, i16::MAX as f64) as i16)
                .collect(),
        ),
        IntegerElementType::I32 => HostIntegerDataOwned::I32(
            values
                .iter()
                .map(|&value| cast_f64_to_signed(value, i32::MIN as f64, i32::MAX as f64) as i32)
                .collect(),
        ),
        IntegerElementType::I64 => HostIntegerDataOwned::I64(
            values
                .iter()
                .map(|&value| cast_f64_to_signed(value, i64::MIN as f64, i64::MAX as f64))
                .collect(),
        ),
        IntegerElementType::U8 => HostIntegerDataOwned::U8(
            values
                .iter()
                .map(|&value| cast_f64_to_unsigned(value, u8::MAX as f64) as u8)
                .collect(),
        ),
        IntegerElementType::U16 => HostIntegerDataOwned::U16(
            values
                .iter()
                .map(|&value| cast_f64_to_unsigned(value, u16::MAX as f64) as u16)
                .collect(),
        ),
        IntegerElementType::U32 => HostIntegerDataOwned::U32(
            values
                .iter()
                .map(|&value| cast_f64_to_unsigned(value, u32::MAX as f64) as u32)
                .collect(),
        ),
        IntegerElementType::U64 => HostIntegerDataOwned::U64(
            values
                .iter()
                .map(|&value| cast_f64_to_unsigned(value, u64::MAX as f64))
                .collect(),
        ),
    }
}

fn cast_integer_data_to_integer(
    data: &HostIntegerDataOwned,
    target: IntegerElementType,
) -> HostIntegerDataOwned {
    match target {
        IntegerElementType::I8 => HostIntegerDataOwned::I8(
            integer_data_as_i128(data)
                .into_iter()
                .map(|value| value.clamp(i8::MIN as i128, i8::MAX as i128) as i8)
                .collect(),
        ),
        IntegerElementType::I16 => HostIntegerDataOwned::I16(
            integer_data_as_i128(data)
                .into_iter()
                .map(|value| value.clamp(i16::MIN as i128, i16::MAX as i128) as i16)
                .collect(),
        ),
        IntegerElementType::I32 => HostIntegerDataOwned::I32(
            integer_data_as_i128(data)
                .into_iter()
                .map(|value| value.clamp(i32::MIN as i128, i32::MAX as i128) as i32)
                .collect(),
        ),
        IntegerElementType::I64 => HostIntegerDataOwned::I64(
            integer_data_as_i128(data)
                .into_iter()
                .map(|value| value.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
                .collect(),
        ),
        IntegerElementType::U8 => HostIntegerDataOwned::U8(
            integer_data_as_u128(data)
                .into_iter()
                .map(|value| value.min(u8::MAX as u128) as u8)
                .collect(),
        ),
        IntegerElementType::U16 => HostIntegerDataOwned::U16(
            integer_data_as_u128(data)
                .into_iter()
                .map(|value| value.min(u16::MAX as u128) as u16)
                .collect(),
        ),
        IntegerElementType::U32 => HostIntegerDataOwned::U32(
            integer_data_as_u128(data)
                .into_iter()
                .map(|value| value.min(u32::MAX as u128) as u32)
                .collect(),
        ),
        IntegerElementType::U64 => HostIntegerDataOwned::U64(
            integer_data_as_u128(data)
                .into_iter()
                .map(|value| value.min(u64::MAX as u128) as u64)
                .collect(),
        ),
    }
}

fn integer_data_as_i128(data: &HostIntegerDataOwned) -> Vec<i128> {
    match data {
        HostIntegerDataOwned::I8(values) => values.iter().map(|&value| value as i128).collect(),
        HostIntegerDataOwned::I16(values) => values.iter().map(|&value| value as i128).collect(),
        HostIntegerDataOwned::I32(values) => values.iter().map(|&value| value as i128).collect(),
        HostIntegerDataOwned::I64(values) => values.iter().map(|&value| value as i128).collect(),
        HostIntegerDataOwned::U8(values) => values.iter().map(|&value| value as i128).collect(),
        HostIntegerDataOwned::U16(values) => values.iter().map(|&value| value as i128).collect(),
        HostIntegerDataOwned::U32(values) => values.iter().map(|&value| value as i128).collect(),
        HostIntegerDataOwned::U64(values) => values
            .iter()
            .map(|&value| (value as u128).min(i128::MAX as u128) as i128)
            .collect(),
    }
}

fn integer_data_as_u128(data: &HostIntegerDataOwned) -> Vec<u128> {
    match data {
        HostIntegerDataOwned::I8(values) => {
            values.iter().map(|&value| value.max(0) as u128).collect()
        }
        HostIntegerDataOwned::I16(values) => {
            values.iter().map(|&value| value.max(0) as u128).collect()
        }
        HostIntegerDataOwned::I32(values) => {
            values.iter().map(|&value| value.max(0) as u128).collect()
        }
        HostIntegerDataOwned::I64(values) => {
            values.iter().map(|&value| value.max(0) as u128).collect()
        }
        HostIntegerDataOwned::U8(values) => values.iter().map(|&value| value as u128).collect(),
        HostIntegerDataOwned::U16(values) => values.iter().map(|&value| value as u128).collect(),
        HostIntegerDataOwned::U32(values) => values.iter().map(|&value| value as u128).collect(),
        HostIntegerDataOwned::U64(values) => values.iter().map(|&value| value as u128).collect(),
    }
}

fn cast_f64_to_signed(value: f64, min: f64, max: f64) -> i64 {
    if value.is_nan() {
        0
    } else if value.is_infinite() {
        if value.is_sign_negative() {
            min as i64
        } else {
            max as i64
        }
    } else {
        value.round().clamp(min, max) as i64
    }
}

fn cast_f64_to_unsigned(value: f64, max: f64) -> u64 {
    if value.is_nan() || value.is_sign_negative() {
        0
    } else if value.is_infinite() {
        max as u64
    } else {
        value.round().clamp(0.0, max) as u64
    }
}

fn integer_data_bytes(data: &HostIntegerDataOwned) -> u64 {
    match data {
        HostIntegerDataOwned::I8(values) => std::mem::size_of_val(values.as_slice()) as u64,
        HostIntegerDataOwned::I16(values) => std::mem::size_of_val(values.as_slice()) as u64,
        HostIntegerDataOwned::I32(values) => std::mem::size_of_val(values.as_slice()) as u64,
        HostIntegerDataOwned::I64(values) => std::mem::size_of_val(values.as_slice()) as u64,
        HostIntegerDataOwned::U8(values) => std::mem::size_of_val(values.as_slice()) as u64,
        HostIntegerDataOwned::U16(values) => std::mem::size_of_val(values.as_slice()) as u64,
        HostIntegerDataOwned::U32(values) => std::mem::size_of_val(values.as_slice()) as u64,
        HostIntegerDataOwned::U64(values) => std::mem::size_of_val(values.as_slice()) as u64,
    }
}

fn integer_data_len(data: &HostIntegerDataOwned) -> usize {
    match data {
        HostIntegerDataOwned::I8(values) => values.len(),
        HostIntegerDataOwned::I16(values) => values.len(),
        HostIntegerDataOwned::I32(values) => values.len(),
        HostIntegerDataOwned::I64(values) => values.len(),
        HostIntegerDataOwned::U8(values) => values.len(),
        HostIntegerDataOwned::U16(values) => values.len(),
        HostIntegerDataOwned::U32(values) => values.len(),
        HostIntegerDataOwned::U64(values) => values.len(),
    }
}

fn gather_integer_data(
    data: &HostIntegerDataOwned,
    indices: &[u32],
) -> Result<HostIntegerDataOwned> {
    macro_rules! gather {
        ($values:expr, $owned:ident) => {{
            let mut out = Vec::with_capacity(indices.len());
            for (pos, &idx) in indices.iter().enumerate() {
                let lin = idx as usize;
                let value = $values.get(lin).copied().ok_or_else(|| {
                    anyhow!(
                        "gather_linear: integer index {} (position {}) out of bounds (logical_len={})",
                        lin,
                        pos,
                        $values.len()
                    )
                })?;
                out.push(value);
            }
            Ok(HostIntegerDataOwned::$owned(out))
        }};
    }

    match data {
        HostIntegerDataOwned::I8(values) => gather!(values, I8),
        HostIntegerDataOwned::I16(values) => gather!(values, I16),
        HostIntegerDataOwned::I32(values) => gather!(values, I32),
        HostIntegerDataOwned::I64(values) => gather!(values, I64),
        HostIntegerDataOwned::U8(values) => gather!(values, U8),
        HostIntegerDataOwned::U16(values) => gather!(values, U16),
        HostIntegerDataOwned::U32(values) => gather!(values, U32),
        HostIntegerDataOwned::U64(values) => gather!(values, U64),
    }
}

fn scatter_integer_data(
    target: &mut HostIntegerDataOwned,
    indices: &[u32],
    values: &HostIntegerDataOwned,
) -> Result<()> {
    macro_rules! scatter {
        ($target:expr, $values:expr) => {{
            ensure!(
                $values.len() == indices.len(),
                "scatter_linear: integer values length {} does not match index count {}",
                $values.len(),
                indices.len()
            );
            let target_len = $target.len();
            for (pos, &idx) in indices.iter().enumerate() {
                let lin = idx as usize;
                let target = $target.get_mut(lin).ok_or_else(|| {
                    anyhow!(
                        "scatter_linear: integer index {} (position {}) out of bounds for target logical len {}",
                        lin,
                        pos,
                        target_len
                    )
                })?;
                *target = $values[pos];
            }
            Ok(())
        }};
    }

    match (target, values) {
        (HostIntegerDataOwned::I8(target), HostIntegerDataOwned::I8(values)) => {
            scatter!(target, values)
        }
        (HostIntegerDataOwned::I16(target), HostIntegerDataOwned::I16(values)) => {
            scatter!(target, values)
        }
        (HostIntegerDataOwned::I32(target), HostIntegerDataOwned::I32(values)) => {
            scatter!(target, values)
        }
        (HostIntegerDataOwned::I64(target), HostIntegerDataOwned::I64(values)) => {
            scatter!(target, values)
        }
        (HostIntegerDataOwned::U8(target), HostIntegerDataOwned::U8(values)) => {
            scatter!(target, values)
        }
        (HostIntegerDataOwned::U16(target), HostIntegerDataOwned::U16(values)) => {
            scatter!(target, values)
        }
        (HostIntegerDataOwned::U32(target), HostIntegerDataOwned::U32(values)) => {
            scatter!(target, values)
        }
        (HostIntegerDataOwned::U64(target), HostIntegerDataOwned::U64(values)) => {
            scatter!(target, values)
        }
        (target, values) => Err(anyhow!(
            "scatter_linear: integer storage mismatch target={:?} values={:?}",
            target.element_type(),
            values.element_type()
        )),
    }
}

fn scatter_floating_data<T: Copy>(
    target: &mut [T],
    indices: &[u32],
    values: &[T],
    lane_factor: usize,
) -> Result<()> {
    let expected_values = indices
        .len()
        .checked_mul(lane_factor)
        .ok_or_else(|| anyhow!("functional scatter: RHS length overflow"))?;
    ensure!(
        values.len() == expected_values && target.len().is_multiple_of(lane_factor),
        "functional scatter: physical lane geometry mismatch"
    );
    let target_len = target.len() / lane_factor;
    for (position, &index) in indices.iter().enumerate() {
        let index = index as usize;
        ensure!(
            index < target_len,
            "functional scatter: index out of bounds"
        );
        let output_start = index * lane_factor;
        let value_start = position * lane_factor;
        target[output_start..output_start + lane_factor]
            .copy_from_slice(&values[value_start..value_start + lane_factor]);
    }
    Ok(())
}

fn reduce_integer_data_dim(
    data: &HostIntegerDataOwned,
    shape: &[usize],
    dim: usize,
    is_product: bool,
) -> Result<(HostIntegerDataOwned, Vec<usize>)> {
    ensure!(
        dim < shape.len(),
        "native integer reduction: dimension out of bounds"
    );
    let expected_len = shape.iter().try_fold(1usize, |acc, &extent| {
        acc.checked_mul(extent)
            .ok_or_else(|| anyhow!("native integer reduction: shape too large"))
    })?;
    ensure!(
        integer_data_len(data) == expected_len,
        "native integer reduction: data length does not match shape"
    );
    let mut output_shape = shape.to_vec();
    output_shape[dim] = 1;
    let output_len = output_shape.iter().try_fold(1usize, |acc, &extent| {
        acc.checked_mul(extent)
            .ok_or_else(|| anyhow!("native integer reduction: output shape too large"))
    })?;
    let mut output_strides = vec![1usize; output_shape.len()];
    let mut stride = 1usize;
    for (index, &extent) in output_shape.iter().enumerate() {
        output_strides[index] = stride;
        stride = stride
            .checked_mul(extent.max(1))
            .ok_or_else(|| anyhow!("native integer reduction: output strides too large"))?;
    }
    macro_rules! reduce {
        ($values:expr, $owned:ident, $zero:expr, $one:expr) => {{
            let identity = if is_product { $one } else { $zero };
            let mut out = vec![identity; output_len];
            let mut coords = vec![0usize; shape.len()];
            for (linear, &value) in $values.iter().enumerate() {
                let mut remainder = linear;
                for (axis, &extent) in shape.iter().enumerate() {
                    if extent == 0 {
                        coords[axis] = 0;
                    } else {
                        coords[axis] = remainder % extent;
                        remainder /= extent;
                    }
                }
                let mut out_index = 0usize;
                for (axis, &coord) in coords.iter().enumerate() {
                    if axis != dim {
                        out_index += coord * output_strides[axis];
                    }
                }
                out[out_index] = if is_product {
                    out[out_index].saturating_mul(value)
                } else {
                    out[out_index].saturating_add(value)
                };
            }
            (HostIntegerDataOwned::$owned(out), output_shape.clone())
        }};
    }
    Ok(match data {
        HostIntegerDataOwned::I8(values) => reduce!(values, I8, 0_i8, 1_i8),
        HostIntegerDataOwned::I16(values) => reduce!(values, I16, 0_i16, 1_i16),
        HostIntegerDataOwned::I32(values) => reduce!(values, I32, 0_i32, 1_i32),
        HostIntegerDataOwned::I64(values) => reduce!(values, I64, 0_i64, 1_i64),
        HostIntegerDataOwned::U8(values) => reduce!(values, U8, 0_u8, 1_u8),
        HostIntegerDataOwned::U16(values) => reduce!(values, U16, 0_u16, 1_u16),
        HostIntegerDataOwned::U32(values) => reduce!(values, U32, 0_u32, 1_u32),
        HostIntegerDataOwned::U64(values) => reduce!(values, U64, 0_u64, 1_u64),
    })
}

/// Reduce an exact integer buffer along one matrix dimension without routing
/// values through the provider's f64 registry.  The index output deliberately
/// remains f64 because MATLAB reduction indices are double-valued.
fn reduce_integer_extrema_data_dim(
    data: &HostIntegerDataOwned,
    shape: &[usize],
    dim: usize,
    is_min: bool,
) -> Result<(HostIntegerDataOwned, Vec<f64>, Vec<usize>)> {
    ensure!(
        shape.len() == 2,
        "native integer extrema: only 2D tensors supported"
    );
    ensure!(
        dim <= 1,
        "native integer extrema: only dims 0 or 1 supported"
    );
    let rows = shape[0];
    let cols = shape[1];
    ensure!(
        integer_data_len(data) == rows.saturating_mul(cols),
        "native integer extrema: data length does not match shape"
    );
    ensure!(
        rows != 0 && cols != 0,
        "native integer extrema: empty inputs use the host fallback"
    );
    let output_shape = if dim == 0 {
        vec![1, cols]
    } else {
        vec![rows, 1]
    };
    macro_rules! reduce {
        ($values:expr, $owned:ident) => {{
            let output_len = if dim == 0 { cols } else { rows };
            let mut out = vec![$values[0]; output_len];
            let mut indices = vec![1.0; output_len];
            if dim == 0 {
                for col in 0..cols {
                    let mut best = $values[col * rows];
                    for row in 1..rows {
                        let value = $values[row + col * rows];
                        if (is_min && value < best) || (!is_min && value > best) {
                            best = value;
                            indices[col] = (row + 1) as f64;
                        }
                    }
                    out[col] = best;
                }
            } else {
                for row in 0..rows {
                    let mut best = $values[row];
                    for col in 1..cols {
                        let value = $values[row + col * rows];
                        if (is_min && value < best) || (!is_min && value > best) {
                            best = value;
                            indices[row] = (col + 1) as f64;
                        }
                    }
                    out[row] = best;
                }
            }
            (
                HostIntegerDataOwned::$owned(out),
                indices,
                output_shape.clone(),
            )
        }};
    }
    Ok(match data {
        HostIntegerDataOwned::I8(values) => reduce!(values, I8),
        HostIntegerDataOwned::I16(values) => reduce!(values, I16),
        HostIntegerDataOwned::I32(values) => reduce!(values, I32),
        HostIntegerDataOwned::I64(values) => reduce!(values, I64),
        HostIntegerDataOwned::U8(values) => reduce!(values, U8),
        HostIntegerDataOwned::U16(values) => reduce!(values, U16),
        HostIntegerDataOwned::U32(values) => reduce!(values, U32),
        HostIntegerDataOwned::U64(values) => reduce!(values, U64),
    })
}

fn reduce_integer_mean_data_dim(
    data: &HostIntegerDataOwned,
    shape: &[usize],
    dim: usize,
) -> Result<(HostIntegerDataOwned, Vec<usize>)> {
    ensure!(
        dim < shape.len(),
        "native integer mean: dimension out of bounds"
    );
    let expected_len = shape.iter().try_fold(1usize, |acc, &extent| {
        acc.checked_mul(extent)
            .ok_or_else(|| anyhow!("native integer mean: shape too large"))
    })?;
    ensure!(
        integer_data_len(data) == expected_len,
        "native integer mean: data length does not match shape"
    );
    let mut output_shape = shape.to_vec();
    output_shape[dim] = 1;
    let output_len = output_shape.iter().try_fold(1usize, |acc, &extent| {
        acc.checked_mul(extent)
            .ok_or_else(|| anyhow!("native integer mean: output shape too large"))
    })?;
    let mut output_strides = vec![1usize; output_shape.len()];
    let mut stride = 1usize;
    for (index, &extent) in output_shape.iter().enumerate() {
        output_strides[index] = stride;
        stride = stride
            .checked_mul(extent.max(1))
            .ok_or_else(|| anyhow!("native integer mean: output strides too large"))?;
    }
    let rows = shape[dim];

    macro_rules! reduce_signed {
        ($values:expr, $owned:ident, $ty:ty) => {{
            let mut sums = vec![0i128; output_len];
            let mut counts = vec![0usize; output_len];
            let mut coords = vec![0usize; shape.len()];
            for (linear, &value) in $values.iter().enumerate() {
                let mut remainder = linear;
                for (axis, &extent) in shape.iter().enumerate() {
                    if extent == 0 {
                        coords[axis] = 0;
                    } else {
                        coords[axis] = remainder % extent;
                        remainder /= extent;
                    }
                }
                let mut out_index = 0usize;
                for (axis, &coord) in coords.iter().enumerate() {
                    if axis != dim {
                        out_index += coord * output_strides[axis];
                    }
                }
                sums[out_index] += value as i128;
                counts[out_index] += 1;
            }
            let out = sums
                .into_iter()
                .zip(counts)
                .map(|(sum, count)| rounded_signed_mean_i128(sum, count) as $ty)
                .collect();
            (HostIntegerDataOwned::$owned(out), output_shape.clone())
        }};
    }
    macro_rules! reduce_unsigned {
        ($values:expr, $owned:ident, $ty:ty) => {{
            let mut sums = vec![0u128; output_len];
            let mut counts = vec![0usize; output_len];
            let mut coords = vec![0usize; shape.len()];
            for (linear, &value) in $values.iter().enumerate() {
                let mut remainder = linear;
                for (axis, &extent) in shape.iter().enumerate() {
                    if extent == 0 {
                        coords[axis] = 0;
                    } else {
                        coords[axis] = remainder % extent;
                        remainder /= extent;
                    }
                }
                let mut out_index = 0usize;
                for (axis, &coord) in coords.iter().enumerate() {
                    if axis != dim {
                        out_index += coord * output_strides[axis];
                    }
                }
                sums[out_index] += value as u128;
                counts[out_index] += 1;
            }
            let out = sums
                .into_iter()
                .zip(counts)
                .map(|(sum, count)| rounded_unsigned_mean_u128(sum, count) as $ty)
                .collect();
            (HostIntegerDataOwned::$owned(out), output_shape.clone())
        }};
    }
    if rows == 0 || output_len == 0 {
        return Ok(match data {
            HostIntegerDataOwned::I8(_) => {
                (HostIntegerDataOwned::I8(vec![0; output_len]), output_shape)
            }
            HostIntegerDataOwned::I16(_) => {
                (HostIntegerDataOwned::I16(vec![0; output_len]), output_shape)
            }
            HostIntegerDataOwned::I32(_) => {
                (HostIntegerDataOwned::I32(vec![0; output_len]), output_shape)
            }
            HostIntegerDataOwned::I64(_) => {
                (HostIntegerDataOwned::I64(vec![0; output_len]), output_shape)
            }
            HostIntegerDataOwned::U8(_) => {
                (HostIntegerDataOwned::U8(vec![0; output_len]), output_shape)
            }
            HostIntegerDataOwned::U16(_) => {
                (HostIntegerDataOwned::U16(vec![0; output_len]), output_shape)
            }
            HostIntegerDataOwned::U32(_) => {
                (HostIntegerDataOwned::U32(vec![0; output_len]), output_shape)
            }
            HostIntegerDataOwned::U64(_) => {
                (HostIntegerDataOwned::U64(vec![0; output_len]), output_shape)
            }
        });
    }
    Ok(match data {
        HostIntegerDataOwned::I8(values) => reduce_signed!(values, I8, i8),
        HostIntegerDataOwned::I16(values) => reduce_signed!(values, I16, i16),
        HostIntegerDataOwned::I32(values) => reduce_signed!(values, I32, i32),
        HostIntegerDataOwned::I64(values) => reduce_signed!(values, I64, i64),
        HostIntegerDataOwned::U8(values) => reduce_unsigned!(values, U8, u8),
        HostIntegerDataOwned::U16(values) => reduce_unsigned!(values, U16, u16),
        HostIntegerDataOwned::U32(values) => reduce_unsigned!(values, U32, u32),
        HostIntegerDataOwned::U64(values) => reduce_unsigned!(values, U64, u64),
    })
}

fn reduce_integer_mean_data_dims(
    data: &HostIntegerDataOwned,
    shape: &[usize],
    dims: &[usize],
) -> Result<(HostIntegerDataOwned, Vec<usize>)> {
    if dims.len() == 1 {
        return reduce_integer_mean_data_dim(data, shape, dims[0]);
    }
    let mut reduced = vec![false; shape.len()];
    for &dim in dims {
        ensure!(
            dim < shape.len(),
            "native integer mean: dimension out of bounds"
        );
        reduced[dim] = true;
    }
    if !reduced.iter().any(|&value| value) {
        return Ok((data.clone(), shape.to_vec()));
    }
    let expected_len = shape.iter().try_fold(1usize, |acc, &extent| {
        acc.checked_mul(extent)
            .ok_or_else(|| anyhow!("native integer mean: shape too large"))
    })?;
    ensure!(
        integer_data_len(data) == expected_len,
        "native integer mean: data length does not match shape"
    );
    let mut output_shape = shape.to_vec();
    for (dim, extent) in output_shape.iter_mut().enumerate() {
        if reduced[dim] {
            *extent = 1;
        }
    }
    let output_len = output_shape.iter().try_fold(1usize, |acc, &extent| {
        acc.checked_mul(extent)
            .ok_or_else(|| anyhow!("native integer mean: output shape too large"))
    })?;
    let mut output_strides = vec![1usize; output_shape.len()];
    let mut stride = 1usize;
    for (index, &extent) in output_shape.iter().enumerate() {
        output_strides[index] = stride;
        stride = stride
            .checked_mul(extent.max(1))
            .ok_or_else(|| anyhow!("native integer mean: output strides too large"))?;
    }
    macro_rules! reduce_signed {
        ($values:expr, $owned:ident, $ty:ty) => {{
            let mut sums = vec![0i128; output_len];
            let mut counts = vec![0usize; output_len];
            let mut coords = vec![0usize; shape.len()];
            for (linear, &value) in $values.iter().enumerate() {
                let mut remainder = linear;
                for (axis, &extent) in shape.iter().enumerate() {
                    coords[axis] = if extent == 0 {
                        0
                    } else {
                        let coord = remainder % extent;
                        remainder /= extent;
                        coord
                    };
                }
                let mut out_index = 0usize;
                for (axis, &coord) in coords.iter().enumerate() {
                    if !reduced[axis] {
                        out_index += coord * output_strides[axis];
                    }
                }
                sums[out_index] += value as i128;
                counts[out_index] += 1;
            }
            let out = sums
                .into_iter()
                .zip(counts)
                .map(|(sum, count)| rounded_signed_mean_i128(sum, count) as $ty)
                .collect();
            (HostIntegerDataOwned::$owned(out), output_shape.clone())
        }};
    }
    macro_rules! reduce_unsigned {
        ($values:expr, $owned:ident, $ty:ty) => {{
            let mut sums = vec![0u128; output_len];
            let mut counts = vec![0usize; output_len];
            let mut coords = vec![0usize; shape.len()];
            for (linear, &value) in $values.iter().enumerate() {
                let mut remainder = linear;
                for (axis, &extent) in shape.iter().enumerate() {
                    coords[axis] = if extent == 0 {
                        0
                    } else {
                        let coord = remainder % extent;
                        remainder /= extent;
                        coord
                    };
                }
                let mut out_index = 0usize;
                for (axis, &coord) in coords.iter().enumerate() {
                    if !reduced[axis] {
                        out_index += coord * output_strides[axis];
                    }
                }
                sums[out_index] += value as u128;
                counts[out_index] += 1;
            }
            let out = sums
                .into_iter()
                .zip(counts)
                .map(|(sum, count)| rounded_unsigned_mean_u128(sum, count) as $ty)
                .collect();
            (HostIntegerDataOwned::$owned(out), output_shape.clone())
        }};
    }
    Ok(match data {
        HostIntegerDataOwned::I8(values) => reduce_signed!(values, I8, i8),
        HostIntegerDataOwned::I16(values) => reduce_signed!(values, I16, i16),
        HostIntegerDataOwned::I32(values) => reduce_signed!(values, I32, i32),
        HostIntegerDataOwned::I64(values) => reduce_signed!(values, I64, i64),
        HostIntegerDataOwned::U8(values) => reduce_unsigned!(values, U8, u8),
        HostIntegerDataOwned::U16(values) => reduce_unsigned!(values, U16, u16),
        HostIntegerDataOwned::U32(values) => reduce_unsigned!(values, U32, u32),
        HostIntegerDataOwned::U64(values) => reduce_unsigned!(values, U64, u64),
    })
}

fn rounded_signed_mean_i128(sum: i128, count: usize) -> i128 {
    if count == 0 {
        return 0;
    }
    let divisor = count as i128;
    let quotient = sum / divisor;
    let remainder = sum % divisor;
    if remainder.unsigned_abs() * 2 >= count as u128 {
        quotient + remainder.signum()
    } else {
        quotient
    }
}

fn rounded_unsigned_mean_u128(sum: u128, count: usize) -> u128 {
    if count == 0 {
        return 0;
    }
    let divisor = count as u128;
    let quotient = sum / divisor;
    let remainder = sum % divisor;
    if remainder * 2 >= divisor {
        quotient + 1
    } else {
        quotient
    }
}

fn scan_integer_data_dim(
    data: &HostIntegerDataOwned,
    shape: &[usize],
    dim: usize,
    op: u32,
    direction: ProviderScanDirection,
) -> Result<(HostIntegerDataOwned, Option<Vec<f64>>)> {
    ensure!(
        dim < shape.len(),
        "native integer cumulative scan: dimension out of bounds"
    );
    ensure!(op <= 3, "native integer cumulative scan: invalid operation");
    let expected_len = shape.iter().try_fold(1usize, |acc, &extent| {
        acc.checked_mul(extent)
            .ok_or_else(|| anyhow!("native integer cumulative scan: shape too large"))
    })?;
    ensure!(
        integer_data_len(data) == expected_len,
        "native integer cumulative scan: data length does not match shape"
    );
    if expected_len == 0 {
        let empty = match data {
            HostIntegerDataOwned::I8(_) => HostIntegerDataOwned::I8(Vec::new()),
            HostIntegerDataOwned::I16(_) => HostIntegerDataOwned::I16(Vec::new()),
            HostIntegerDataOwned::I32(_) => HostIntegerDataOwned::I32(Vec::new()),
            HostIntegerDataOwned::I64(_) => HostIntegerDataOwned::I64(Vec::new()),
            HostIntegerDataOwned::U8(_) => HostIntegerDataOwned::U8(Vec::new()),
            HostIntegerDataOwned::U16(_) => HostIntegerDataOwned::U16(Vec::new()),
            HostIntegerDataOwned::U32(_) => HostIntegerDataOwned::U32(Vec::new()),
            HostIntegerDataOwned::U64(_) => HostIntegerDataOwned::U64(Vec::new()),
        };
        return Ok((empty, (op >= 2).then(Vec::new)));
    }

    let segment_len = shape[dim];
    if segment_len == 0 {
        let empty = match data {
            HostIntegerDataOwned::I8(_) => HostIntegerDataOwned::I8(Vec::new()),
            HostIntegerDataOwned::I16(_) => HostIntegerDataOwned::I16(Vec::new()),
            HostIntegerDataOwned::I32(_) => HostIntegerDataOwned::I32(Vec::new()),
            HostIntegerDataOwned::I64(_) => HostIntegerDataOwned::I64(Vec::new()),
            HostIntegerDataOwned::U8(_) => HostIntegerDataOwned::U8(Vec::new()),
            HostIntegerDataOwned::U16(_) => HostIntegerDataOwned::U16(Vec::new()),
            HostIntegerDataOwned::U32(_) => HostIntegerDataOwned::U32(Vec::new()),
            HostIntegerDataOwned::U64(_) => HostIntegerDataOwned::U64(Vec::new()),
        };
        return Ok((empty, (op >= 2).then(Vec::new)));
    }
    let stride_before = shape[..dim].iter().try_fold(1usize, |acc, &extent| {
        acc.checked_mul(extent.max(1))
            .ok_or_else(|| anyhow!("native integer cumulative scan: stride overflow"))
    })?;
    let stride_after = shape[dim + 1..].iter().try_fold(1usize, |acc, &extent| {
        acc.checked_mul(extent.max(1))
            .ok_or_else(|| anyhow!("native integer cumulative scan: stride overflow"))
    })?;
    let block = stride_before
        .checked_mul(segment_len)
        .ok_or_else(|| anyhow!("native integer cumulative scan: block overflow"))?;

    macro_rules! scan_arithmetic {
        ($values:expr, $owned:ident, $zero:expr, $one:expr, $method:ident) => {{
            let identity = if op == 1 { $one } else { $zero };
            let mut output = vec![identity; $values.len()];
            for after in 0..stride_after {
                let base = after * block;
                for before in 0..stride_before {
                    let mut accumulator = identity;
                    match direction {
                        ProviderScanDirection::Forward => {
                            for offset in 0..segment_len {
                                let index = base + before + offset * stride_before;
                                accumulator = accumulator.$method($values[index]);
                                output[index] = accumulator;
                            }
                        }
                        ProviderScanDirection::Reverse => {
                            for offset in (0..segment_len).rev() {
                                let index = base + before + offset * stride_before;
                                accumulator = accumulator.$method($values[index]);
                                output[index] = accumulator;
                            }
                        }
                    }
                }
            }
            (HostIntegerDataOwned::$owned(output), None)
        }};
    }

    macro_rules! scan_extrema {
        ($values:expr, $owned:ident) => {{
            let mut output = vec![$values[0]; $values.len()];
            let mut indices = vec![0.0f64; $values.len()];
            for after in 0..stride_after {
                let base = after * block;
                for before in 0..stride_before {
                    let mut current_index = 0usize;
                    let mut has_value = false;
                    macro_rules! step {
                        ($offset:expr) => {{
                            let index = base + before + $offset * stride_before;
                            if !has_value
                                || if op == 2 {
                                    $values[index] < $values[current_index]
                                } else {
                                    $values[index] > $values[current_index]
                                }
                            {
                                current_index = index;
                                has_value = true;
                            }
                            output[index] = $values[current_index];
                            indices[index] =
                                ((current_index - base - before) / stride_before + 1) as f64;
                        }};
                    }
                    match direction {
                        ProviderScanDirection::Forward => {
                            for offset in 0..segment_len {
                                step!(offset);
                            }
                        }
                        ProviderScanDirection::Reverse => {
                            for offset in (0..segment_len).rev() {
                                step!(offset);
                            }
                        }
                    }
                }
            }
            (HostIntegerDataOwned::$owned(output), Some(indices))
        }};
    }

    Ok(match (data, op) {
        (HostIntegerDataOwned::I8(values), 0) => {
            scan_arithmetic!(values, I8, 0_i8, 1_i8, saturating_add)
        }
        (HostIntegerDataOwned::I16(values), 0) => {
            scan_arithmetic!(values, I16, 0_i16, 1_i16, saturating_add)
        }
        (HostIntegerDataOwned::I32(values), 0) => {
            scan_arithmetic!(values, I32, 0_i32, 1_i32, saturating_add)
        }
        (HostIntegerDataOwned::I64(values), 0) => {
            scan_arithmetic!(values, I64, 0_i64, 1_i64, saturating_add)
        }
        (HostIntegerDataOwned::U8(values), 0) => {
            scan_arithmetic!(values, U8, 0_u8, 1_u8, saturating_add)
        }
        (HostIntegerDataOwned::U16(values), 0) => {
            scan_arithmetic!(values, U16, 0_u16, 1_u16, saturating_add)
        }
        (HostIntegerDataOwned::U32(values), 0) => {
            scan_arithmetic!(values, U32, 0_u32, 1_u32, saturating_add)
        }
        (HostIntegerDataOwned::U64(values), 0) => {
            scan_arithmetic!(values, U64, 0_u64, 1_u64, saturating_add)
        }
        (HostIntegerDataOwned::I8(values), 1) => {
            scan_arithmetic!(values, I8, 0_i8, 1_i8, saturating_mul)
        }
        (HostIntegerDataOwned::I16(values), 1) => {
            scan_arithmetic!(values, I16, 0_i16, 1_i16, saturating_mul)
        }
        (HostIntegerDataOwned::I32(values), 1) => {
            scan_arithmetic!(values, I32, 0_i32, 1_i32, saturating_mul)
        }
        (HostIntegerDataOwned::I64(values), 1) => {
            scan_arithmetic!(values, I64, 0_i64, 1_i64, saturating_mul)
        }
        (HostIntegerDataOwned::U8(values), 1) => {
            scan_arithmetic!(values, U8, 0_u8, 1_u8, saturating_mul)
        }
        (HostIntegerDataOwned::U16(values), 1) => {
            scan_arithmetic!(values, U16, 0_u16, 1_u16, saturating_mul)
        }
        (HostIntegerDataOwned::U32(values), 1) => {
            scan_arithmetic!(values, U32, 0_u32, 1_u32, saturating_mul)
        }
        (HostIntegerDataOwned::U64(values), 1) => {
            scan_arithmetic!(values, U64, 0_u64, 1_u64, saturating_mul)
        }
        (HostIntegerDataOwned::I8(values), 2 | 3) => scan_extrema!(values, I8),
        (HostIntegerDataOwned::I16(values), 2 | 3) => scan_extrema!(values, I16),
        (HostIntegerDataOwned::I32(values), 2 | 3) => scan_extrema!(values, I32),
        (HostIntegerDataOwned::I64(values), 2 | 3) => scan_extrema!(values, I64),
        (HostIntegerDataOwned::U8(values), 2 | 3) => scan_extrema!(values, U8),
        (HostIntegerDataOwned::U16(values), 2 | 3) => scan_extrema!(values, U16),
        (HostIntegerDataOwned::U32(values), 2 | 3) => scan_extrema!(values, U32),
        (HostIntegerDataOwned::U64(values), 2 | 3) => scan_extrema!(values, U64),
        _ => return Err(anyhow!("native integer cumulative scan: invalid operation")),
    })
}

const POLYDER_EPS: f64 = 1.0e-12;
const FACTORIAL_MAX_HOST: usize = 170;
const GAMMALN_LN_SQRT_TWO_PI: f64 = 0.918_938_533_204_672_7;
const GAMMALN_LANCZOS_G: f64 = 7.0;
const GAMMALN_SMALL_REFLECTION_CUTOFF: f64 = 1.0e-305;
const GAMMALN_LANCZOS_COEFFS: [f64; 8] = [
    676.5203681218851,
    -1259.1392167224028,
    771.3234287776531,
    -176.6150291621406,
    12.507343278686905,
    -0.13857109526572012,
    9.984_369_578_019_572e-6,
    1.5056327351493116e-7,
];

#[derive(Clone, Copy)]
enum WindowKind {
    Hann,
    Hamming,
    Blackman,
}

fn generate_window_data(kind: WindowKind, len: usize, periodic: bool) -> Result<Vec<f64>> {
    Ok(match len {
        0 => Vec::new(),
        1 => vec![1.0],
        _ => {
            let effective_len = if periodic {
                len.checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("window length exceeds supported range"))?
            } else {
                len
            };
            let denom = (effective_len - 1) as f64;
            let mut data = (0..effective_len)
                .map(|idx| match kind {
                    WindowKind::Hann => 0.5 - 0.5 * window_cospi(2.0 * idx as f64 / denom),
                    WindowKind::Hamming => 0.54 - 0.46 * window_cospi(2.0 * idx as f64 / denom),
                    WindowKind::Blackman => {
                        let first = 2.0 * idx as f64 / denom;
                        let second = 4.0 * idx as f64 / denom;
                        0.42 - 0.5 * window_cospi(first) + 0.08 * window_cospi(second)
                    }
                })
                .collect::<Vec<_>>();
            if periodic {
                data.pop();
            }
            data
        }
    })
}

fn window_cospi(value: f64) -> f64 {
    let doubled = value * 2.0;
    let rounded = doubled.round();
    if doubled == rounded {
        return match rounded.rem_euclid(4.0) {
            0.0 => 1.0,
            1.0 | 3.0 => 0.0,
            2.0 => -1.0,
            _ => unreachable!("finite half turn has a modulo-four residue"),
        };
    }
    let cycle = value.rem_euclid(2.0);
    let reduced = if cycle > 1.0 { 2.0 - cycle } else { cycle };
    (std::f64::consts::PI * reduced).cos()
}
const FACTORIAL_INT_TOL: f64 = 1.0e-10;

fn sinc_scalar_host(value: f64) -> f64 {
    if value == 0.0 {
        return 1.0;
    }
    if value.is_finite() && value.fract() == 0.0 {
        return 0.0;
    }
    let scaled = std::f64::consts::PI * value;
    scaled.sin() / scaled
}

fn erf_scalar_host(value: f64) -> f64 {
    libm::erf(value)
}

fn erfcinv_scalar_host(value: f64) -> f64 {
    if value.is_nan() {
        return f64::NAN;
    }
    if !(0.0..=2.0).contains(&value) {
        return f64::NAN;
    }
    if value == 0.0 {
        return f64::INFINITY;
    }
    if value == 2.0 {
        return f64::NEG_INFINITY;
    }
    if value == 1.0 {
        return 0.0;
    }
    if value > 1.0 {
        return -erfcinv_positive_tail_host(2.0 - value);
    }
    erfcinv_positive_tail_host(value)
}

fn erfcinv_positive_tail_host(target: f64) -> f64 {
    let mut lo = 0.0;
    let mut hi = 1.0;
    while hi < 32.0 && libm::erfc(hi) > target {
        lo = hi;
        hi *= 2.0;
    }
    if libm::erfc(hi) > target {
        return hi;
    }

    for _ in 0..110 {
        let mid = 0.5 * (lo + hi);
        if libm::erfc(mid) > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn gammaln_scalar_host(value: f64) -> f64 {
    if value.is_nan() {
        return f64::NAN;
    }
    if value == 0.0 || value == f64::INFINITY {
        return f64::INFINITY;
    }
    if value < 0.0 {
        return f64::NAN;
    }
    if value < GAMMALN_SMALL_REFLECTION_CUTOFF {
        return -value.ln();
    }
    if value < 0.5 {
        return std::f64::consts::PI.ln()
            - (std::f64::consts::PI * value).sin().ln()
            - lanczos_gammaln_scalar_host(1.0 - value);
    }
    lanczos_gammaln_scalar_host(value)
}

fn lanczos_gammaln_scalar_host(value: f64) -> f64 {
    let z_minus_one = value - 1.0;
    let mut sum = 0.999_999_999_999_809_9;
    for (idx, coeff) in GAMMALN_LANCZOS_COEFFS.iter().enumerate() {
        sum += coeff / (z_minus_one + (idx + 1) as f64);
    }
    let t = z_minus_one + GAMMALN_LANCZOS_G + 0.5;
    GAMMALN_LN_SQRT_TWO_PI + (z_minus_one + 0.5) * t.ln() - t + sum.ln()
}

fn sinc_complex_host(re: f64, im: f64) -> (f64, f64) {
    if im == 0.0 {
        return (sinc_scalar_host(re), 0.0);
    }

    let scaled_re = std::f64::consts::PI * re;
    let scaled_im = std::f64::consts::PI * im;
    let num_re = scaled_re.sin() * scaled_im.cosh();
    let num_im = scaled_re.cos() * scaled_im.sinh();
    let denom_norm = scaled_re.mul_add(scaled_re, scaled_im * scaled_im);
    (
        (num_re * scaled_re + num_im * scaled_im) / denom_norm,
        (num_im * scaled_re - num_re * scaled_im) / denom_norm,
    )
}

fn sin_complex_host(re: f64, im: f64) -> (f64, f64) {
    (re.sin() * im.cosh(), re.cos() * im.sinh())
}

fn cos_complex_host(re: f64, im: f64) -> (f64, f64) {
    (re.cos() * im.cosh(), -re.sin() * im.sinh())
}

fn sinh_complex_host(re: f64, im: f64) -> (f64, f64) {
    (re.sinh() * im.cos(), re.cosh() * im.sin())
}

fn cosh_complex_host(re: f64, im: f64) -> (f64, f64) {
    (re.cosh() * im.cos(), re.sinh() * im.sin())
}

fn tan_complex_host(re: f64, im: f64) -> (f64, f64) {
    let two_re = 2.0 * re;
    let two_im = 2.0 * im;
    let inv_cosh = 1.0 / two_im.cosh();
    let denom = 1.0 + two_re.cos() * inv_cosh;
    ((two_re.sin() * inv_cosh) / denom, two_im.tanh() / denom)
}

fn sign_scalar_host(value: f64) -> f64 {
    if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else if value == 0.0 {
        0.0
    } else {
        value
    }
}

fn sign_complex_host(re: f64, im: f64) -> (f64, f64) {
    if re == 0.0 && im == 0.0 {
        return (0.0, 0.0);
    }
    if re.is_nan() || im.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    let re_inf = re.is_infinite();
    let im_inf = im.is_infinite();
    if re_inf || im_inf {
        let real = if re_inf { re.signum() } else { 0.0 };
        let imag = if im_inf { im.signum() } else { 0.0 };
        let norm = (real * real + imag * imag).sqrt();
        if norm == 0.0 {
            return (real, imag);
        }
        return (real / norm, imag / norm);
    }
    let scale = re.abs().max(im.abs());
    if scale == 0.0 {
        return (0.0, 0.0);
    }
    let nr = re / scale;
    let ni = im / scale;
    let magnitude = (nr * nr + ni * ni).sqrt();
    if magnitude == 0.0 {
        (0.0, 0.0)
    } else {
        (nr / magnitude, ni / magnitude)
    }
}

fn heaviside_scalar_host(value: f64) -> f64 {
    if value > 0.0 {
        1.0
    } else if value < 0.0 {
        0.0
    } else if value == 0.0 {
        0.5
    } else {
        value
    }
}

fn runtime_flow_to_provider_error(
    err: RuntimeError,
) -> runmat_accelerate_api::ProviderExecutionError {
    runmat_accelerate_api::ProviderExecutionError::from_source(err)
}

#[derive(Clone, Copy)]
enum PolyOrientation {
    Scalar,
    Row,
    Column,
}

fn poly_orientation_from_shape(shape: &[usize]) -> Result<PolyOrientation> {
    let mut non_unit = 0usize;
    let mut orientation = PolyOrientation::Scalar;
    for (idx, &dim) in shape.iter().enumerate() {
        if dim > 1 {
            non_unit += 1;
            orientation = if idx == 0 {
                PolyOrientation::Column
            } else {
                PolyOrientation::Row
            };
        }
    }
    if non_unit > 1 {
        Err(anyhow!("polyder: coefficient inputs must be vectors"))
    } else {
        Ok(orientation)
    }
}

fn poly_shape_for_len(orientation: PolyOrientation, len: usize) -> Vec<usize> {
    if len <= 1 {
        return vec![1, 1];
    }
    match orientation {
        PolyOrientation::Scalar | PolyOrientation::Row => vec![1, len],
        PolyOrientation::Column => vec![len, 1],
    }
}

fn poly_trim_slice(coeffs: &[f64]) -> Vec<f64> {
    if coeffs.is_empty() {
        return vec![0.0];
    }
    if let Some(idx) = coeffs.iter().position(|c| c.abs() > POLYDER_EPS) {
        coeffs[idx..].to_vec()
    } else {
        vec![0.0]
    }
}

fn poly_raw_derivative(coeffs: &[f64]) -> Vec<f64> {
    if coeffs.len() <= 1 {
        return vec![0.0];
    }
    let mut out = Vec::with_capacity(coeffs.len() - 1);
    let mut power = coeffs.len() - 1;
    for coeff in coeffs.iter().take(coeffs.len() - 1) {
        out.push(*coeff * power as f64);
        power -= 1;
    }
    out
}

fn poly_integral_real(coeffs: &[f64], constant: f64) -> Vec<f64> {
    if coeffs.is_empty() {
        return vec![constant];
    }
    let mut out = Vec::with_capacity(coeffs.len() + 1);
    for (idx, &coeff) in coeffs.iter().enumerate() {
        let power = (coeffs.len() - idx) as f64;
        if power == 0.0 {
            out.push(0.0);
        } else {
            out.push(coeff / power);
        }
    }
    out.push(constant);
    out
}

fn poly_integral_complex_interleaved(coeffs: &[f64], constant: f64) -> Result<Vec<f64>> {
    ensure!(
        coeffs.len().is_multiple_of(2),
        "polyint: complex-interleaved buffer has odd length"
    );
    let logical_len = coeffs.len() / 2;
    if logical_len == 0 {
        return Ok(vec![constant, 0.0]);
    }
    let mut out = Vec::with_capacity((logical_len + 1) * 2);
    for idx in 0..logical_len {
        let power = (logical_len - idx) as f64;
        out.push(coeffs[idx * 2] / power);
        out.push(coeffs[idx * 2 + 1] / power);
    }
    out.push(constant);
    out.push(0.0);
    Ok(out)
}

fn logical_len_for_shape(context: &str, shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape
        .iter()
        .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))
        .ok_or_else(|| anyhow!("{context}: shape product overflow"))
}

fn ensure_storage_len(
    context: &str,
    data: &[f64],
    shape: &[usize],
    storage: &GpuTensorStorage,
) -> Result<usize> {
    let logical_len = logical_len_for_shape(context, shape)?;
    let expected = match storage {
        GpuTensorStorage::Real => logical_len,
        GpuTensorStorage::ComplexInterleaved => logical_len
            .checked_mul(2)
            .ok_or_else(|| anyhow!("{context}: storage length overflow"))?,
    };
    ensure!(
        data.len() == expected,
        "{context}: storage length does not match logical shape"
    );
    Ok(logical_len)
}

fn require_non_integer_elementwise_inputs(
    operation: &'static str,
    left: &GpuTensorHandle,
    right: &GpuTensorHandle,
) -> Result<()> {
    if runmat_accelerate_api::handle_integer_type(left).is_some()
        || runmat_accelerate_api::handle_integer_type(right).is_some()
    {
        return Err(runmat_accelerate_api::unsupported_provider_operation(
            format!("{operation}: native integer inputs are not supported by this provider"),
        ));
    }
    Ok(())
}

fn elementwise_pow_broadcast_data(
    context: &str,
    lhs: &[f64],
    lhs_storage: GpuTensorStorage,
    lhs_shape: &[usize],
    rhs: &[f64],
    rhs_storage: GpuTensorStorage,
    rhs_shape: &[usize],
) -> Result<(Vec<f64>, Vec<usize>)> {
    ensure!(
        lhs_storage == GpuTensorStorage::Real && rhs_storage == GpuTensorStorage::Real,
        "{context}: complex pow is not supported by the simple provider"
    );
    ensure_storage_len(context, lhs, lhs_shape, &lhs_storage)?;
    ensure_storage_len(context, rhs, rhs_shape, &rhs_storage)?;
    let shape = runtime_broadcast_shapes(context, lhs_shape, rhs_shape).map_err(|e| anyhow!(e))?;
    let logical_len = shape.iter().copied().product::<usize>();
    let lhs_strides = runtime_compute_strides(lhs_shape);
    let rhs_strides = runtime_compute_strides(rhs_shape);
    let mut out = Vec::with_capacity(logical_len);
    for idx in 0..logical_len {
        let lhs_idx = runtime_broadcast_index(idx, &shape, lhs_shape, &lhs_strides);
        let rhs_idx = runtime_broadcast_index(idx, &shape, rhs_shape, &rhs_strides);
        out.push(lhs[lhs_idx].powf(rhs[rhs_idx]));
    }
    Ok((out, shape))
}

fn poly_convolve_real(a: &[f64], b: &[f64]) -> Vec<f64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut result = vec![0.0; a.len() + b.len() - 1];
    for (i, &ai) in a.iter().enumerate() {
        for (j, &bj) in b.iter().enumerate() {
            result[i + j] += ai * bj;
        }
    }
    result
}

fn poly_add_real(a: &[f64], b: &[f64]) -> Vec<f64> {
    let len = a.len().max(b.len());
    let mut result = vec![0.0; len];
    for (idx, &value) in a.iter().enumerate() {
        result[len - a.len() + idx] += value;
    }
    for (idx, &value) in b.iter().enumerate() {
        result[len - b.len() + idx] += value;
    }
    result
}

fn poly_sub_real(a: &[f64], b: &[f64]) -> Vec<f64> {
    let len = a.len().max(b.len());
    let mut result = vec![0.0; len];
    for (idx, &value) in a.iter().enumerate() {
        result[len - a.len() + idx] += value;
    }
    for (idx, &value) in b.iter().enumerate() {
        result[len - b.len() + idx] -= value;
    }
    result
}

fn rng_state() -> &'static Mutex<u64> {
    static RNG: OnceCell<Mutex<u64>> = OnceCell::new();
    RNG.get_or_init(|| Mutex::new(0x9e3779b97f4a7c15))
}

fn factorial_scalar_host(value: f64) -> f64 {
    if value.is_nan() {
        return f64::NAN;
    }
    if value == 0.0 {
        return 1.0;
    }
    if value.is_infinite() {
        return if value.is_sign_positive() {
            f64::INFINITY
        } else {
            f64::NAN
        };
    }
    if value < 0.0 {
        return f64::NAN;
    }
    let rounded = value.round();
    if (value - rounded).abs() > FACTORIAL_INT_TOL {
        return f64::NAN;
    }
    if rounded < 0.0 {
        return f64::NAN;
    }
    let n = rounded as usize;
    if n > FACTORIAL_MAX_HOST {
        return f64::INFINITY;
    }
    if n == 0 {
        return 1.0;
    }
    let mut acc = 1.0f64;
    for k in 2..=n {
        acc *= k as f64;
    }
    acc
}

fn tensor_to_weight_vector(tensor: &Tensor) -> Result<Vec<f64>> {
    if tensor.shape().len() > 2 {
        return Err(anyhow!("covariance: weight vector must be 1-D"));
    }
    let rows = tensor.rows();
    let cols = tensor.cols();
    if rows != 1 && cols != 1 {
        return Err(anyhow!(
            "covariance: weight vector must be 1-D (received shape {}x{})",
            rows,
            cols
        ));
    }
    let values = tensor.materialize_f64();
    if values.iter().any(|value| !value.is_finite()) {
        return Err(runmat_accelerate_api::CovarianceWeightDomainError::NonFinite.into());
    }
    if values.iter().any(|value| *value < 0.0) {
        return Err(runmat_accelerate_api::CovarianceWeightDomainError::Negative.into());
    }
    Ok(values)
}

fn next_uniform(state: &mut u64) -> f64 {
    const MULTIPLIER: u64 = 6364136223846793005;
    const INCREMENT: u64 = 1;
    const SHIFT: u32 = 11;
    const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);

    *state = state.wrapping_mul(MULTIPLIER).wrapping_add(INCREMENT);
    let bits = *state >> SHIFT;
    (bits as f64) * SCALE
}

fn next_normal_pair(state: &mut u64) -> (f64, f64) {
    let mut u1 = next_uniform(state);
    if u1 <= 0.0 {
        u1 = f64::MIN_POSITIVE;
    }
    let u2 = next_uniform(state);
    let radius = (-2.0 * u1.ln()).sqrt();
    let angle = 2.0 * std::f64::consts::PI * u2;
    (radius * angle.cos(), radius * angle.sin())
}

pub struct InProcessProvider {
    device_id: u32,
    next_id: AtomicU64,
    id_limit: u64,
    telemetry: AccelTelemetry,
    sparse: sparse::SparseState,
    capability_snapshot: OnceCell<runmat_accelerate_api::RetainedProviderCapability>,
}

impl InProcessProvider {
    pub fn new() -> Self {
        let device_id = runmat_accelerate_api::next_device_id();
        let id_base = NEXT_PROVIDER_ID_BASE
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current.checked_add(PROVIDER_ID_BLOCK_SIZE)
            })
            .expect("in-process provider id range exhausted");
        let provider = Self {
            device_id,
            next_id: AtomicU64::new(id_base),
            id_limit: id_base
                .checked_add(PROVIDER_ID_BLOCK_SIZE)
                .expect("in-process provider id range exhausted"),
            telemetry: AccelTelemetry::new(),
            sparse: sparse::SparseState::default(),
            capability_snapshot: OnceCell::new(),
        };
        let mut snapshot = crate::placement::in_process_capability_snapshot(&provider);
        snapshot.sparse = Some(sparse::capabilities());
        // Construction has exclusive access; this cannot race a later revision.
        let retained = runmat_accelerate_api::RetainedProviderCapability::new(snapshot)
            .expect("provider capability snapshot must serialize");
        let _ = provider.capability_snapshot.set(retained);
        provider
    }

    fn allocate_sparse_id(&self) -> Result<u64> {
        self.next_id
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                if current < self.id_limit {
                    current.checked_add(1)
                } else {
                    None
                }
            })
            .map_err(|_| anyhow!("in-process provider id range exhausted"))
    }

    fn next_allocation_identity(
        &self,
    ) -> Result<runmat_accelerate_api::allocation::AllocationIdentity> {
        let id = self
            .next_id
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                (current < self.id_limit).then(|| current + 1)
            })
            .map_err(|_| anyhow!("in-process provider allocation identity space is exhausted"))?;
        Ok(runmat_accelerate_api::allocation::AllocationIdentity::new(
            self.device_id,
            id,
            1,
        ))
    }

    fn allocate_produced(
        &self,
        data: InProcessNumericData,
        shape: Vec<usize>,
        storage: GpuTensorStorage,
        logical: bool,
    ) -> Result<GpuTensorHandle> {
        self.allocate_produced_observed(data, shape, storage, logical, None)
    }

    fn allocate_produced_observed(
        &self,
        data: InProcessNumericData,
        shape: Vec<usize>,
        storage: GpuTensorStorage,
        logical: bool,
        allocated: Option<&std::cell::Cell<bool>>,
    ) -> Result<GpuTensorHandle> {
        let staged = numeric_registry().stage(
            self.next_allocation_identity()?,
            data,
            shape,
            storage,
            logical,
        )?;
        if let Some(allocated) = allocated {
            allocated.set(true);
        }
        staged.publish()
    }

    fn allocate_tensor(&self, data: Vec<f64>, shape: Vec<usize>) -> Result<GpuTensorHandle> {
        self.allocate_tensor_with_storage(data, shape, GpuTensorStorage::Real)
    }

    fn allocate_logical_tensor(
        &self,
        data: Vec<f64>,
        shape: Vec<usize>,
    ) -> Result<GpuTensorHandle> {
        self.allocate_produced(
            InProcessNumericData::F64(data),
            shape,
            GpuTensorStorage::Real,
            true,
        )
    }

    fn allocate_tensor_with_storage(
        &self,
        data: Vec<f64>,
        shape: Vec<usize>,
        storage: GpuTensorStorage,
    ) -> Result<GpuTensorHandle> {
        self.allocate_produced(InProcessNumericData::F64(data), shape, storage, false)
    }

    fn allocate_numeric_data(
        &self,
        data: InProcessNumericData,
        shape: Vec<usize>,
        storage: GpuTensorStorage,
    ) -> Result<GpuTensorHandle> {
        self.allocate_produced(data, shape, storage, false)
    }

    /// Shared in-process upload routine for the typed raw hook and legacy
    /// host-upload adapters. The raw hook remains the provider contract.
    pub fn upload_numeric_host(&self, host: &HostNumericTensorView) -> Result<GpuTensorHandle> {
        host.validate()?;
        let data = InProcessNumericData::from_view(host.data);
        self.telemetry.record_upload_bytes(data.byte_len());
        let output = self.allocate_numeric_data(data, host.shape.to_vec(), host.storage)?;
        let operation = runmat_accelerate_api::ProviderOperationIdentity::new("transfer.upload");
        if let Some(recorder) = runmat_accelerate_api::observation::current_provider_observation()
            .filter(|recorder| recorder.expects_operation(&operation))
        {
            recorder.confirm_provider_execution(self.device_id, &operation);
        }
        Ok(output)
    }

    fn allocate_integer_tensor(
        &self,
        data: HostIntegerDataOwned,
        shape: Vec<usize>,
    ) -> Result<GpuTensorHandle> {
        self.telemetry
            .record_upload_bytes(integer_data_bytes(&data));
        self.allocate_produced(
            InProcessNumericData::Integer(data),
            shape,
            GpuTensorStorage::Real,
            false,
        )
    }

    fn cast_float(
        &self,
        input: &GpuTensorHandle,
        target: NumericElementType,
    ) -> Result<GpuTensorHandle> {
        let storage = input.physical().storage();
        ensure!(
            matches!(
                storage,
                GpuTensorStorage::Real | GpuTensorStorage::ComplexInterleaved
            ),
            "floating cast requires real or interleaved complex storage"
        );
        let guard = numeric_registry()
            .lock_for(self.device_id)
            .map_err(|_| anyhow!("in-process allocation owner is poisoned"))?;
        let data = guard
            .get(input)
            .ok_or_else(|| anyhow!("floating cast input is not a live owned allocation"))?;
        let logical = guard
            .producer_is_logical(input)
            .ok_or_else(|| anyhow!("floating cast producer facts unavailable"))?;
        if input.physical().element_type() == target && !logical {
            drop(guard);
            return input
                .with_view(input.view().clone().with_logical(false))
                .map_err(Into::into);
        }
        let output = match (target, data) {
            (NumericElementType::F32, InProcessNumericData::F32(data)) => {
                InProcessNumericData::F32(data.clone())
            }
            (NumericElementType::F32, InProcessNumericData::F64(data)) => {
                InProcessNumericData::F32(data.iter().map(|v| *v as f32).collect())
            }
            (NumericElementType::F64, InProcessNumericData::F32(data)) => {
                InProcessNumericData::F64(data.iter().map(|v| f64::from(*v)).collect())
            }
            (NumericElementType::F64, InProcessNumericData::F64(data)) => {
                InProcessNumericData::F64(data.clone())
            }
            _ => {
                return Err(runmat_accelerate_api::unsupported_provider_operation(
                    "in-process floating cast input representation is unsupported",
                ))
            }
        };
        drop(guard);
        self.allocate_numeric_data(output, input.shape().to_vec(), storage)
    }

    fn complex_constructor_shape(
        &self,
        real: &GpuTensorHandle,
        real_len: usize,
        imag: &GpuTensorHandle,
        imag_len: usize,
    ) -> Result<Vec<usize>> {
        if real.shape() == imag.shape() {
            Ok(real.shape().to_vec())
        } else if real_len == 1 {
            Ok(imag.shape().to_vec())
        } else if imag_len == 1 {
            Ok(real.shape().to_vec())
        } else {
            Err(anyhow!("complex_from_real_imag: shape mismatch"))
        }
    }

    fn load_polynomial(&self, handle: &GpuTensorHandle) -> Result<(Vec<f64>, PolyOrientation)> {
        let data = {
            let guard = registry(self.device_id).lock().unwrap();
            guard
                .get(handle)
                .cloned()
                .ok_or_else(|| anyhow!("polyder: unknown tensor handle {}", handle.buffer_id()))?
        };
        let orientation = poly_orientation_from_shape(handle.shape())?;
        let coeffs = if data.is_empty() { vec![0.0] } else { data };
        Ok((coeffs, orientation))
    }

    fn allocate_polynomial(
        &self,
        coeffs: Vec<f64>,
        orientation: PolyOrientation,
    ) -> Result<GpuTensorHandle> {
        let shape = poly_shape_for_len(orientation, coeffs.len());
        self.allocate_tensor(coeffs, shape)
    }
}

impl Default for InProcessProvider {
    fn default() -> Self {
        Self::new()
    }
}

fn normalize_shape(shape: &[usize]) -> Vec<usize> {
    match shape.len() {
        0 => vec![1, 1],
        1 => {
            let n = shape[0];
            vec![n, n]
        }
        _ => shape.to_vec(),
    }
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

fn provider_broadcast_index(
    mut linear: usize,
    request: &ProviderBlackScholesPriceRequest<'_>,
    input_idx: usize,
) -> Result<usize> {
    let input = request
        .inputs
        .get(input_idx)
        .ok_or_else(|| anyhow!("black_scholes_price: missing input {}", input_idx + 1))?;
    ensure!(
        input.shape.len() == request.output_shape.len()
            && input.strides.len() == request.output_shape.len(),
        "black_scholes_price: input {} broadcast metadata rank mismatch",
        input_idx + 1
    );
    let mut offset = 0usize;
    for dim in 0..request.output_shape.len() {
        let out_extent = request.output_shape[dim];
        let coord = if out_extent == 0 {
            0
        } else {
            linear % out_extent
        };
        if out_extent != 0 {
            linear /= out_extent;
        }
        let in_extent = input.shape[dim];
        let mapped = if in_extent == 1 || out_extent == 0 {
            0
        } else {
            coord
        };
        offset = offset
            .checked_add(mapped.saturating_mul(input.strides[dim]))
            .ok_or_else(|| anyhow!("black_scholes_price: broadcast offset overflow"))?;
    }
    Ok(offset)
}

fn provider_black_scholes_price_pair(
    price: f64,
    strike: f64,
    rate: f64,
    time: f64,
    volatility: f64,
    yield_rate: f64,
) -> (f64, f64) {
    if !(price.is_finite()
        && strike.is_finite()
        && rate.is_finite()
        && time.is_finite()
        && volatility.is_finite()
        && yield_rate.is_finite()
        && price >= 0.0
        && strike > 0.0
        && time >= 0.0
        && volatility >= 0.0)
    {
        return (f64::NAN, f64::NAN);
    }
    if time == 0.0 || volatility == 0.0 {
        let forward_price = price * (-yield_rate * time).exp();
        let discounted_strike = strike * (-rate * time).exp();
        return (
            (forward_price - discounted_strike).max(0.0),
            (discounted_strike - forward_price).max(0.0),
        );
    }

    let sqrt_time = time.sqrt();
    let d1 = ((price / strike).ln() + (rate - yield_rate + 0.5 * volatility * volatility) * time)
        / (volatility * sqrt_time);
    let d2 = d1 - volatility * sqrt_time;
    let discounted_price = price * (-yield_rate * time).exp();
    let discounted_strike = strike * (-rate * time).exp();
    (
        discounted_price * provider_normcdf(d1) - discounted_strike * provider_normcdf(d2),
        discounted_strike * provider_normcdf(-d2) - discounted_price * provider_normcdf(-d1),
    )
}

fn provider_normcdf(value: f64) -> f64 {
    0.5 * (1.0 + libm::erf(value / std::f64::consts::SQRT_2))
}

fn provider_covariance_shape(shape: &[usize]) -> Result<(usize, usize)> {
    match shape.len() {
        0 => Ok((1, 1)),
        1 => Ok((shape[0], 1)),
        2 => Ok((shape[0], shape[1])),
        _ => Err(anyhow!(
            "covariance_to_correlation: covariance matrix must be two-dimensional"
        )),
    }
}

fn provider_validate_covariance_matrix(data: &[f64], rows: usize, cols: usize) -> Result<()> {
    ensure!(
        rows == cols,
        "covariance_to_correlation: covariance matrix must be square"
    );
    ensure!(
        data.len()
            == rows
                .checked_mul(cols)
                .ok_or_else(|| anyhow!("covariance_to_correlation: matrix size overflow"))?,
        "covariance_to_correlation: shape does not match buffer length"
    );
    for value in data {
        if value.is_nan() {
            continue;
        }
        ensure!(
            value.is_finite(),
            "covariance_to_correlation: covariance matrix must contain finite values or NaN"
        );
    }
    for idx in 0..rows {
        let variance = data[idx + idx * rows];
        ensure!(
            variance >= 0.0,
            "covariance_to_correlation: covariance matrix diagonal entries must be nonnegative"
        );
    }
    for col in 0..cols {
        for row in 0..col {
            let a = data[row + col * rows];
            let b = data[col + row * rows];
            if a.is_nan() && b.is_nan() {
                continue;
            }
            ensure!(
                !(a.is_nan() || b.is_nan()),
                "covariance_to_correlation: covariance matrix must be symmetric"
            );
            let tol = 1.0e-10 * a.abs().max(b.abs()).max(1.0);
            ensure!(
                (a - b).abs() <= tol,
                "covariance_to_correlation: covariance matrix must be symmetric"
            );
            let variance_row = data[row + row * rows];
            let variance_col = data[col + col * rows];
            if variance_row.is_nan() || variance_col.is_nan() {
                continue;
            }
            let max_covariance = (variance_row * variance_col).sqrt();
            let bound_tol = 1.0e-10 * max_covariance.max(a.abs()).max(1.0);
            ensure!(
                a.abs() <= max_covariance + bound_tol,
                "covariance_to_correlation: covariance magnitude exceeds variance bounds"
            );
        }
    }
    Ok(())
}

fn provider_covariance_to_correlation(data: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut sigma = Vec::with_capacity(n);
    for idx in 0..n {
        sigma.push(data[idx + idx * n].sqrt());
    }

    let mut correlation = vec![0.0; n * n];
    for col in 0..n {
        for row in 0..n {
            let denom = sigma[row] * sigma[col];
            let idx = row + col * n;
            correlation[idx] = if denom == 0.0 {
                f64::NAN
            } else {
                data[idx] / denom
            };
        }
    }
    (correlation, sigma)
}

struct ProviderAdamUpdateScalars {
    iteration: usize,
    learn_rate: f64,
    gradient_decay_factor: f64,
    squared_gradient_decay_factor: f64,
    epsilon: f64,
}

fn provider_adam_update_values(
    parameters: &[f64],
    gradient: &[f64],
    average_grad: &[f64],
    average_sq_grad: &[f64],
    scalars: ProviderAdamUpdateScalars,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    ensure!(
        scalars.iteration > 0,
        "adam_update: iteration must be positive"
    );
    ensure!(
        scalars.learn_rate > 0.0 && scalars.learn_rate.is_finite(),
        "adam_update: learnRate must be positive and finite"
    );
    ensure!(
        (0.0..1.0).contains(&scalars.gradient_decay_factor)
            && scalars.gradient_decay_factor.is_finite(),
        "adam_update: gradient decay factor must be in [0, 1)"
    );
    ensure!(
        (0.0..1.0).contains(&scalars.squared_gradient_decay_factor)
            && scalars.squared_gradient_decay_factor.is_finite(),
        "adam_update: squared gradient decay factor must be in [0, 1)"
    );
    ensure!(
        scalars.epsilon > 0.0 && scalars.epsilon.is_finite(),
        "adam_update: epsilon must be positive and finite"
    );
    ensure!(
        parameters.len() == gradient.len()
            && parameters.len() == average_grad.len()
            && parameters.len() == average_sq_grad.len(),
        "adam_update: input lengths must match"
    );
    ensure!(
        parameters.iter().all(|value| value.is_finite())
            && gradient.iter().all(|value| value.is_finite())
            && average_grad.iter().all(|value| value.is_finite())
            && average_sq_grad.iter().all(|value| value.is_finite()),
        "adam_update: inputs must contain finite values"
    );

    let iteration = scalars.iteration as f64;
    let grad_correction = 1.0 - scalars.gradient_decay_factor.powf(iteration);
    let sq_grad_correction = 1.0 - scalars.squared_gradient_decay_factor.powf(iteration);
    ensure!(
        grad_correction > 0.0 && sq_grad_correction > 0.0,
        "adam_update: decay factors and iteration produced invalid bias correction"
    );

    let mut updated_parameters = Vec::with_capacity(parameters.len());
    let mut updated_average_grad = Vec::with_capacity(parameters.len());
    let mut updated_average_sq_grad = Vec::with_capacity(parameters.len());
    for idx in 0..parameters.len() {
        let grad = gradient[idx];
        let avg_grad = scalars.gradient_decay_factor * average_grad[idx]
            + (1.0 - scalars.gradient_decay_factor) * grad;
        let avg_sq_grad = scalars.squared_gradient_decay_factor * average_sq_grad[idx]
            + (1.0 - scalars.squared_gradient_decay_factor) * grad * grad;
        let corrected_grad = avg_grad / grad_correction;
        let corrected_sq_grad = avg_sq_grad / sq_grad_correction;
        let step =
            scalars.learn_rate * corrected_grad / (corrected_sq_grad.sqrt() + scalars.epsilon);
        let updated = parameters[idx] - step;
        ensure!(
            updated.is_finite() && avg_grad.is_finite() && avg_sq_grad.is_finite(),
            "adam_update: update produced a non-finite value"
        );
        updated_parameters.push(updated);
        updated_average_grad.push(avg_grad);
        updated_average_sq_grad.push(avg_sq_grad);
    }

    Ok((
        updated_parameters,
        updated_average_grad,
        updated_average_sq_grad,
    ))
}

fn provider_crossentropy_terms(
    predictions: &[f64],
    targets: &[f64],
    weights: Option<&[f64]>,
    mask: Option<&[f64]>,
    mode: ProviderCrossentropyMode,
) -> Result<Vec<f64>> {
    ensure!(
        predictions.len() == targets.len(),
        "crossentropy_terms: predictions and targets must have the same length"
    );
    ensure!(
        !predictions.is_empty(),
        "crossentropy_terms: predictions must not be empty"
    );
    ensure!(
        predictions.iter().all(|value| value.is_finite())
            && targets.iter().all(|value| value.is_finite()),
        "crossentropy_terms: inputs must contain finite values"
    );
    if let Some(weights) = weights {
        ensure!(
            weights.len() == predictions.len(),
            "crossentropy_terms: weights must match prediction shape"
        );
        ensure!(
            weights
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0),
            "crossentropy_terms: weights must contain finite nonnegative values"
        );
    }
    if let Some(mask) = mask {
        ensure!(
            mask.len() == predictions.len(),
            "crossentropy_terms: mask must match prediction shape"
        );
        ensure!(
            mask.iter()
                .all(|value| value.is_finite() && (*value == 0.0 || *value == 1.0)),
            "crossentropy_terms: mask must contain binary 0 or 1 values"
        );
    }

    let eps = 1.0e-12;
    let mut losses = Vec::with_capacity(predictions.len());
    for (idx, (&prediction, &target)) in predictions.iter().zip(targets.iter()).enumerate() {
        ensure!(
            (0.0..=1.0).contains(&target),
            "crossentropy_terms: targets must be probabilities in the range [0, 1]"
        );
        let clipped = prediction.clamp(eps, 1.0 - eps);
        let mut loss = match mode {
            ProviderCrossentropyMode::SingleLabel => -target * clipped.ln(),
            ProviderCrossentropyMode::MultiLabel => {
                -target * clipped.ln() - (1.0 - target) * (1.0 - clipped).ln()
            }
        };
        if let Some(weights) = weights {
            loss *= weights[idx];
        }
        if let Some(mask) = mask {
            loss *= mask[idx];
        }
        ensure!(
            loss.is_finite(),
            "crossentropy_terms: loss produced a non-finite value"
        );
        losses.push(loss);
    }
    Ok(losses)
}

fn product(shape: &[usize]) -> usize {
    shape.iter().copied().product()
}

#[derive(Clone, Copy)]
struct MovingAccum {
    count: usize,
    sum: f64,
    prod: f64,
    min: f64,
    max: f64,
    mean: f64,
    m2: f64,
    has_value: bool,
}

impl MovingAccum {
    fn new() -> Self {
        Self {
            count: 0,
            sum: 0.0,
            prod: 1.0,
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            m2: 0.0,
            has_value: false,
        }
    }

    fn push(&mut self, value: f64) {
        self.count += 1;
        self.sum += value;
        self.prod *= value;
        if self.has_value {
            self.min = self.min.min(value);
            self.max = self.max.max(value);
        } else {
            self.min = value;
            self.max = value;
            self.has_value = true;
        }
        let delta = value - self.mean;
        self.mean += delta / self.count as f64;
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
    }

    fn push_repeated(&mut self, value: f64, repeat: usize) {
        if repeat == 0 {
            return;
        }
        self.sum += value * repeat as f64;
        self.prod *= value.powf(repeat as f64);
        if self.has_value {
            self.min = self.min.min(value);
            self.max = self.max.max(value);
        } else {
            self.min = value;
            self.max = value;
            self.has_value = true;
        }
        if self.count == 0 {
            self.count = repeat;
            self.mean = value;
            self.m2 = 0.0;
            return;
        }
        let old_count = self.count;
        let new_count = old_count + repeat;
        let delta = value - self.mean;
        self.mean += delta * repeat as f64 / new_count as f64;
        self.m2 += delta * delta * old_count as f64 * repeat as f64 / new_count as f64;
        self.count = new_count;
    }

    fn finish(self, op: ProviderMovingWindowOp, normalization: ProviderStdNormalization) -> f64 {
        if self.count == 0 {
            return match op {
                ProviderMovingWindowOp::Sum => 0.0,
                ProviderMovingWindowOp::Prod => 1.0,
                ProviderMovingWindowOp::Mean
                | ProviderMovingWindowOp::Min
                | ProviderMovingWindowOp::Max
                | ProviderMovingWindowOp::Median
                | ProviderMovingWindowOp::Std
                | ProviderMovingWindowOp::Var => f64::NAN,
            };
        }
        match op {
            ProviderMovingWindowOp::Sum => self.sum,
            ProviderMovingWindowOp::Mean => self.sum / self.count as f64,
            ProviderMovingWindowOp::Prod => self.prod,
            ProviderMovingWindowOp::Min => self.min,
            ProviderMovingWindowOp::Max => self.max,
            ProviderMovingWindowOp::Median => f64::NAN,
            ProviderMovingWindowOp::Std | ProviderMovingWindowOp::Var => {
                let denom = match normalization {
                    ProviderStdNormalization::Sample if self.count > 1 => self.count - 1,
                    ProviderStdNormalization::Sample => self.count,
                    ProviderStdNormalization::Population => self.count,
                };
                let variance = self.m2 / denom as f64;
                if matches!(op, ProviderMovingWindowOp::Std) {
                    variance.sqrt()
                } else {
                    variance
                }
            }
        }
    }
}

fn simple_moving_window(
    device: u32,
    request: &ProviderMovingWindowRequest<'_>,
) -> Result<(Vec<f64>, Vec<usize>)> {
    ensure!(
        runmat_accelerate_api::handle_storage(request.input) == GpuTensorStorage::Real,
        "moving_window: complex tensors are not supported"
    );
    let input_data = {
        let guard = registry(device).lock().unwrap();
        guard
            .get(request.input)
            .ok_or_else(|| anyhow!("buffer not found: {}", request.input.buffer_id()))?
            .clone()
    };
    let mut input_shape = request.input.shape().to_vec();
    if request.dim >= input_shape.len() {
        input_shape.resize(request.dim + 1, 1);
    }
    ensure!(
        request.dim < input_shape.len() && request.dim < request.output_shape.len(),
        "moving_window: dimension exceeds tensor rank"
    );
    ensure!(
        input_data.len() == product(&input_shape),
        "moving_window: input buffer length does not match shape"
    );
    let output_len = product(request.output_shape);
    let axis_len = input_shape[request.dim];
    let out_axis_len = request.output_shape[request.dim];
    let stride_before = product(&input_shape[..request.dim]);
    let stride_after = product(&input_shape[request.dim + 1..]);
    let mut output = vec![0.0; output_len];
    let mut median_values = matches!(request.op, ProviderMovingWindowOp::Median).then(Vec::new);

    for after in 0..stride_after {
        for out_pos in 0..out_axis_len {
            let center = if matches!(request.endpoints, ProviderMovingWindowEndpoints::Discard) {
                out_pos + request.before
            } else {
                out_pos
            };
            let start = center as isize - request.before as isize;
            let end = center as isize + request.after as isize;
            let in_start = start.max(0) as usize;
            let in_end = if axis_len == 0 {
                0
            } else {
                (end.min(axis_len as isize - 1) + 1) as usize
            };
            let fill_count = match request.endpoints {
                ProviderMovingWindowEndpoints::Fill(_) => {
                    let left = if start < 0 { (-start) as usize } else { 0 };
                    let right = if end >= axis_len as isize {
                        (end - axis_len as isize + 1) as usize
                    } else {
                        0
                    };
                    left + right
                }
                ProviderMovingWindowEndpoints::Shrink | ProviderMovingWindowEndpoints::Discard => 0,
            };
            for before in 0..stride_before {
                let out_idx =
                    before + out_pos * stride_before + after * stride_before * out_axis_len;
                let mut acc = MovingAccum::new();
                if let Some(values) = median_values.as_mut() {
                    values.clear();
                }
                let mut saw_nan = false;
                let mut median_fill = None;
                for pos in in_start..in_end {
                    let idx = before + pos * stride_before + after * stride_before * axis_len;
                    let value = input_data[idx];
                    if value.is_nan() {
                        if request.nan_mode == ProviderNanMode::Include {
                            saw_nan = true;
                            break;
                        }
                        continue;
                    }
                    if let Some(values) = median_values.as_mut() {
                        values.push(value);
                    } else {
                        acc.push(value);
                    }
                }
                if !saw_nan {
                    if let ProviderMovingWindowEndpoints::Fill(fill) = request.endpoints {
                        if fill_count > 0 {
                            if fill.is_nan() {
                                if request.nan_mode == ProviderNanMode::Include {
                                    saw_nan = true;
                                }
                            } else if median_values.is_some() {
                                median_fill = Some((fill, fill_count));
                            } else {
                                acc.push_repeated(fill, fill_count);
                            }
                        }
                    }
                }
                output[out_idx] = if saw_nan {
                    f64::NAN
                } else if let Some(values) = median_values.as_mut() {
                    compute_provider_median(values, median_fill)
                } else {
                    acc.finish(request.op, request.normalization)
                };
            }
        }
    }

    Ok((output, request.output_shape.to_vec()))
}

fn compute_provider_median(values: &mut [f64], fill: Option<(f64, usize)>) -> f64 {
    if values.is_empty() && fill.map_or(0, |(_, count)| count) == 0 {
        return f64::NAN;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(CmpOrdering::Equal));
    let (fill, fill_count) = fill.unwrap_or((0.0, 0));
    let total = values.len() + fill_count;
    let mid = total / 2;
    if total % 2 == 1 {
        kth_with_repeated_fill(values, fill, fill_count, mid)
    } else {
        (kth_with_repeated_fill(values, fill, fill_count, mid - 1)
            + kth_with_repeated_fill(values, fill, fill_count, mid))
            / 2.0
    }
}

fn kth_with_repeated_fill(sorted: &[f64], fill: f64, fill_count: usize, k: usize) -> f64 {
    let less = sorted.partition_point(|value| *value < fill);
    let equal = sorted[less..].partition_point(|value| *value == fill);
    if k < less {
        sorted[k]
    } else if k < less + equal + fill_count {
        fill
    } else {
        sorted[k - fill_count]
    }
}

fn interp1_value(
    x: &[f64],
    y: &[f64],
    xq: f64,
    method: ProviderInterp1Method,
    extrapolation: ProviderInterp1Extrapolation,
    fill_value: f64,
) -> f64 {
    if !xq.is_finite() {
        return f64::NAN;
    }
    match method {
        ProviderInterp1Method::Linear => {
            let Some(piece) = interp1_interval_index(
                x,
                xq,
                matches!(extrapolation, ProviderInterp1Extrapolation::Extrapolate),
            ) else {
                return interp1_out_of_range(extrapolation, fill_value);
            };
            let h = x[piece + 1] - x[piece];
            let t = (xq - x[piece]) / h;
            y[piece] + t * (y[piece + 1] - y[piece])
        }
        ProviderInterp1Method::Nearest => {
            if xq < x[0] {
                return match extrapolation {
                    ProviderInterp1Extrapolation::Extrapolate => y[0],
                    _ => interp1_out_of_range(extrapolation, fill_value),
                };
            }
            if xq > x[x.len() - 1] {
                return match extrapolation {
                    ProviderInterp1Extrapolation::Extrapolate => y[y.len() - 1],
                    _ => interp1_out_of_range(extrapolation, fill_value),
                };
            }
            match x.binary_search_by(|probe| probe.partial_cmp(&xq).unwrap()) {
                Ok(index) => y[index],
                Err(index) => {
                    let left = index.saturating_sub(1);
                    let right = index.min(x.len() - 1);
                    if (xq - x[left]).abs() <= (x[right] - xq).abs() {
                        y[left]
                    } else {
                        y[right]
                    }
                }
            }
        }
    }
}

fn interp1_interval_index(x: &[f64], xq: f64, allow_extrapolation: bool) -> Option<usize> {
    if xq < x[0] {
        return allow_extrapolation.then_some(0);
    }
    let last = x.len() - 1;
    if xq > x[last] {
        return allow_extrapolation.then_some(last - 1);
    }
    if xq == x[last] {
        return Some(last - 1);
    }
    match x.binary_search_by(|probe| probe.partial_cmp(&xq).unwrap()) {
        Ok(index) => Some(index.min(last - 1)),
        Err(index) if index > 0 && index < x.len() => Some(index - 1),
        _ => None,
    }
}

fn interp1_out_of_range(extrapolation: ProviderInterp1Extrapolation, fill_value: f64) -> f64 {
    match extrapolation {
        ProviderInterp1Extrapolation::Value => fill_value,
        ProviderInterp1Extrapolation::Nan | ProviderInterp1Extrapolation::Extrapolate => f64::NAN,
    }
}

fn shapes_compatible(expected: &[usize], actual: &[usize]) -> bool {
    let max_len = expected.len().max(actual.len());
    for i in 0..max_len {
        let e = expected.get(i).copied().unwrap_or(1);
        let a = actual.get(i).copied().unwrap_or(1);
        if e != a {
            return false;
        }
    }
    true
}

fn permute_data<T: Copy + Default>(
    data: &[T],
    shape: &[usize],
    order: &[usize],
    lane_factor: usize,
) -> Result<(Vec<T>, Vec<usize>)> {
    ensure!(!order.is_empty(), "permute: order must not be empty");
    ensure!(lane_factor > 0, "permute: lane factor must be positive");
    let rank = order.len();
    ensure!(
        shape.len() <= rank,
        "permute: order length must be at least the number of dimensions"
    );
    let mut seen = vec![false; rank];
    for &dim in order {
        ensure!(dim < rank, "permute: invalid dimension index {}", dim + 1);
        ensure!(
            !seen[dim],
            "permute: duplicate dimension index {} encountered",
            dim + 1
        );
        seen[dim] = true;
    }
    ensure!(
        seen.iter().all(|v| *v),
        "permute: order must include every dimension exactly once"
    );

    let mut src_shape = shape.to_vec();
    if src_shape.len() < rank {
        src_shape.extend(std::iter::repeat_n(1, rank - src_shape.len()));
    }

    let total = logical_len_for_shape("permute", &src_shape)?
        .checked_mul(lane_factor)
        .ok_or_else(|| anyhow!("permute: shape/product exceeds supported size"))?;
    ensure!(
        total == data.len(),
        "permute: shape/product mismatch ({} vs {})",
        total,
        data.len()
    );

    let mut dst_shape = vec![0usize; rank];
    for (dst_dim, &src_dim) in order.iter().enumerate() {
        dst_shape[dst_dim] = src_shape[src_dim];
    }
    if total == 0 {
        return Ok((Vec::new(), dst_shape));
    }

    let mut kernel_src_shape = Vec::with_capacity(rank + usize::from(lane_factor > 1));
    let mut kernel_dst_shape = Vec::with_capacity(rank + usize::from(lane_factor > 1));
    let mut kernel_order = Vec::with_capacity(rank + usize::from(lane_factor > 1));
    if lane_factor > 1 {
        kernel_src_shape.push(lane_factor);
        kernel_dst_shape.push(lane_factor);
        kernel_order.push(0);
        kernel_src_shape.extend(src_shape.iter().copied());
        kernel_dst_shape.extend(dst_shape.iter().copied());
        kernel_order.extend(order.iter().map(|&dim| dim + 1));
    } else {
        kernel_src_shape.extend(src_shape.iter().copied());
        kernel_dst_shape.extend(dst_shape.iter().copied());
        kernel_order.extend(order.iter().copied());
    }

    let kernel_rank = kernel_order.len();
    let src_strides = compute_strides(&kernel_src_shape);
    let dst_total = product(&kernel_dst_shape);
    let mut out = vec![T::default(); dst_total];
    let mut dst_coords = vec![0usize; kernel_rank];
    let mut src_coords = vec![0usize; kernel_rank];

    for (dst_index, out_value) in out.iter_mut().enumerate() {
        let mut rem = dst_index;
        for (dim, &size) in kernel_dst_shape.iter().enumerate() {
            if size == 0 {
                dst_coords[dim] = 0;
            } else {
                dst_coords[dim] = rem % size;
                rem /= size;
            }
        }
        for (dst_dim, &src_dim) in kernel_order.iter().enumerate() {
            src_coords[src_dim] = dst_coords[dst_dim];
        }
        let mut src_index = 0usize;
        for (dim, &coord) in src_coords.iter().enumerate() {
            src_index += coord * src_strides[dim];
        }
        *out_value = data[src_index];
    }

    Ok((out, dst_shape))
}

fn permute_integer_data(
    data: &HostIntegerDataOwned,
    shape: &[usize],
    order: &[usize],
) -> Result<(HostIntegerDataOwned, Vec<usize>)> {
    macro_rules! permute {
        ($values:expr, $kind:ident) => {
            permute_data($values, shape, order, 1)
                .map(|(values, shape)| (HostIntegerDataOwned::$kind(values), shape))
        };
    }
    match data {
        HostIntegerDataOwned::I8(values) => permute!(values, I8),
        HostIntegerDataOwned::I16(values) => permute!(values, I16),
        HostIntegerDataOwned::I32(values) => permute!(values, I32),
        HostIntegerDataOwned::I64(values) => permute!(values, I64),
        HostIntegerDataOwned::U8(values) => permute!(values, U8),
        HostIntegerDataOwned::U16(values) => permute!(values, U16),
        HostIntegerDataOwned::U32(values) => permute!(values, U32),
        HostIntegerDataOwned::U64(values) => permute!(values, U64),
    }
}

fn flip_data<T: Copy>(data: &[T], shape: &[usize], axes: &[usize]) -> Result<Vec<T>> {
    let ext_shape = shape;
    let total = logical_len_for_shape("flip", shape)?;
    ensure!(
        total == data.len(),
        "flip: shape/product mismatch ({} vs {})",
        total,
        data.len()
    );
    let geometry = runmat_types::geometry::FlipGeometry::new(shape, axes);
    let flip_flags = geometry.reversed_axes();
    if !geometry.has_effect() {
        return Ok(data.to_vec());
    }
    let mut out = Vec::with_capacity(total);
    for idx in 0..total {
        let mut coords = unravel_index(idx, ext_shape);
        for (axis, flag) in flip_flags.iter().enumerate() {
            if *flag && ext_shape[axis] > 1 {
                coords[axis] = ext_shape[axis] - 1 - coords[axis];
            }
        }
        let src_idx = ravel_index(&coords, ext_shape);
        out.push(data[src_idx]);
    }
    Ok(out)
}

fn flip_integer_data(
    data: &HostIntegerDataOwned,
    shape: &[usize],
    axes: &[usize],
) -> Result<HostIntegerDataOwned> {
    macro_rules! flip {
        ($values:expr, $kind:ident) => {
            flip_data($values, shape, axes).map(HostIntegerDataOwned::$kind)
        };
    }
    match data {
        HostIntegerDataOwned::I8(values) => flip!(values, I8),
        HostIntegerDataOwned::I16(values) => flip!(values, I16),
        HostIntegerDataOwned::I32(values) => flip!(values, I32),
        HostIntegerDataOwned::I64(values) => flip!(values, I64),
        HostIntegerDataOwned::U8(values) => flip!(values, U8),
        HostIntegerDataOwned::U16(values) => flip!(values, U16),
        HostIntegerDataOwned::U32(values) => flip!(values, U32),
        HostIntegerDataOwned::U64(values) => flip!(values, U64),
    }
}

fn conv1d_output_shape(len: usize, orientation: ProviderConvOrientation) -> Vec<usize> {
    match (orientation, len) {
        (ProviderConvOrientation::Row, 0) => vec![1, 0],
        (ProviderConvOrientation::Row, _) => vec![1, len],
        (ProviderConvOrientation::Column, 0) => vec![0, 1],
        (ProviderConvOrientation::Column, _) => vec![len, 1],
    }
}

fn convolve_real(signal: &[f64], kernel: &[f64]) -> Result<Vec<f64>> {
    if signal.is_empty() || kernel.is_empty() {
        return Ok(Vec::new());
    }
    let full_len = signal
        .len()
        .checked_add(kernel.len())
        .and_then(|v| v.checked_sub(1))
        .ok_or_else(|| anyhow!("conv1d: length overflow"))?;
    let mut out = vec![0.0; full_len];
    for (i, &ai) in signal.iter().enumerate() {
        for (j, &bj) in kernel.iter().enumerate() {
            out[i + j] += ai * bj;
        }
    }
    Ok(out)
}

fn apply_conv_mode_real(
    full: &[f64],
    mode: ProviderConvMode,
    len_a: usize,
    len_b: usize,
) -> Vec<f64> {
    match mode {
        ProviderConvMode::Full => full.to_vec(),
        ProviderConvMode::Same => {
            if len_a == 0 {
                return Vec::new();
            }
            let start = if len_b == 0 { 0 } else { len_b / 2 };
            let end = (start + len_a).min(full.len());
            if start >= end {
                Vec::new()
            } else {
                full[start..end].to_vec()
            }
        }
        ProviderConvMode::Valid => {
            if len_b == 0 {
                return vec![0.0; len_a];
            }
            if len_a < len_b {
                Vec::new()
            } else {
                let start = len_b - 1;
                let valid_len = len_a - len_b + 1;
                let end = (start + valid_len).min(full.len());
                if start >= end {
                    Vec::new()
                } else {
                    full[start..end].to_vec()
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn conv2d_full_real(
    signal: &[f64],
    signal_rows: usize,
    signal_cols: usize,
    kernel: &[f64],
    kernel_rows: usize,
    kernel_cols: usize,
    full_rows: usize,
    full_cols: usize,
) -> Vec<f64> {
    let mut out = vec![0.0; full_rows * full_cols];
    for sc in 0..signal_cols {
        for sr in 0..signal_rows {
            let aval = signal[sc * signal_rows + sr];
            if aval == 0.0 {
                continue;
            }
            for kc in 0..kernel_cols {
                let out_c = sc + kc;
                for kr in 0..kernel_rows {
                    let out_r = sr + kr;
                    // The output-index sum already implements the convolution
                    // formula; reversing the kernel here would compute correlation.
                    let kval = kernel[kc * kernel_rows + kr];
                    out[out_c * full_rows + out_r] += aval * kval;
                }
            }
        }
    }
    out
}

fn slice_matrix_real(
    full: &[f64],
    full_rows: usize,
    full_cols: usize,
    row_start: usize,
    row_end: usize,
    col_start: usize,
    col_end: usize,
) -> (Vec<f64>, usize, usize) {
    let row_end = row_end.min(full_rows);
    let col_end = col_end.min(full_cols);
    if row_start >= row_end || col_start >= col_end {
        let rows = row_end.saturating_sub(row_start);
        let cols = col_end.saturating_sub(col_start);
        return (vec![0.0; rows * cols], rows, cols);
    }
    let rows = row_end - row_start;
    let cols = col_end - col_start;
    let mut out = vec![0.0; rows * cols];
    for c in 0..cols {
        for r in 0..rows {
            let src = (col_start + c) * full_rows + (row_start + r);
            let dst = c * rows + r;
            out[dst] = full[src];
        }
    }
    (out, rows, cols)
}

#[allow(clippy::too_many_arguments)]
fn apply_conv2_mode_real_2d(
    full: &[f64],
    full_rows: usize,
    full_cols: usize,
    mode: ProviderConvMode,
    a_rows: usize,
    a_cols: usize,
    b_rows: usize,
    b_cols: usize,
) -> (Vec<f64>, usize, usize) {
    match mode {
        ProviderConvMode::Full => (full.to_vec(), full_rows, full_cols),
        ProviderConvMode::Same => {
            if a_rows == 0 || a_cols == 0 {
                return (Vec::new(), a_rows, a_cols);
            }
            let row_start = b_rows / 2;
            let col_start = b_cols / 2;
            slice_matrix_real(
                full,
                full_rows,
                full_cols,
                row_start,
                row_start + a_rows,
                col_start,
                col_start + a_cols,
            )
        }
        ProviderConvMode::Valid => {
            if a_rows < b_rows || a_cols < b_cols {
                (Vec::new(), 0, 0)
            } else {
                let rows = a_rows - b_rows + 1;
                let cols = a_cols - b_cols + 1;
                let row_start = b_rows.saturating_sub(1);
                let col_start = b_cols.saturating_sub(1);
                slice_matrix_real(
                    full,
                    full_rows,
                    full_cols,
                    row_start,
                    row_start + rows,
                    col_start,
                    col_start + cols,
                )
            }
        }
    }
}

fn tensor_from_value(label: &str, value: Value) -> Result<Tensor> {
    match value {
        Value::Tensor(tensor) if tensor.integer_storage().is_some() => Err(anyhow!(
            "{label}: native integer tensor requires a typed provider result path; refusing f64 fallback"
        )),
        Value::Tensor(tensor) => Ok(tensor),
        Value::Num(n) => Tensor::new(vec![n], vec![1, 1]).map_err(|e| anyhow!("{label}: {e}")),
        Value::Int(_) => Err(anyhow!(
            "{label}: native integer scalar requires a typed provider result path; refusing f64 fallback"
        )),
        Value::Bool(b) => Tensor::new(vec![if b { 1.0 } else { 0.0 }], vec![1, 1])
            .map_err(|e| anyhow!("{label}: {e}")),
        Value::ComplexTensor(_) => Err(anyhow!(
            "{label}: complex outputs are not supported by the in-process provider"
        )),
        other => Err(anyhow!("{label}: unexpected value {other:?}")),
    }
}

#[derive(Clone, Copy)]
enum TriangularPart {
    Lower,
    Upper,
}

fn triangular_data<T: Copy + Default>(
    label: &'static str,
    mut data: Vec<T>,
    shape: &[usize],
    offset: isize,
    part: TriangularPart,
) -> Result<Vec<T>> {
    if data.is_empty() {
        return Ok(data);
    }
    let rows = shape.first().copied().unwrap_or(1);
    let cols = shape.get(1).copied().unwrap_or(1);
    let plane = rows.saturating_mul(cols);
    if plane == 0 {
        ensure!(
            data.is_empty(),
            "{label}: shape/product mismatch ({} vs {})",
            0,
            data.len()
        );
        return Ok(data);
    }
    let pages = if shape.len() <= 2 {
        1usize
    } else {
        shape[2..].iter().product::<usize>()
    };
    if pages == 0 {
        ensure!(
            data.is_empty(),
            "{label}: shape/product mismatch ({} vs {})",
            0,
            data.len()
        );
        return Ok(data);
    }
    let expected = plane
        .checked_mul(pages)
        .ok_or_else(|| anyhow!("{label}: dimension product overflow"))?;
    ensure!(
        expected == data.len(),
        "{label}: shape/product mismatch ({} vs {})",
        expected,
        data.len()
    );
    for page in 0..pages {
        let base = page * plane;
        for col in 0..cols {
            let col_base = base + col * rows;
            for row in 0..rows {
                let keep = match part {
                    TriangularPart::Lower => (row as i128) - (col as i128) + (offset as i128) >= 0,
                    TriangularPart::Upper => (col as i128) - (row as i128) >= offset as i128,
                };
                if !keep {
                    data[col_base + row] = T::default();
                }
            }
        }
    }
    Ok(data)
}

fn triangular_numeric_data(
    label: &'static str,
    data: InProcessNumericData,
    shape: &[usize],
    offset: isize,
    part: TriangularPart,
) -> Result<InProcessNumericData> {
    match data {
        InProcessNumericData::F32(values) => Ok(InProcessNumericData::F32(triangular_data(
            label, values, shape, offset, part,
        )?)),
        InProcessNumericData::F64(values) => Ok(InProcessNumericData::F64(triangular_data(
            label, values, shape, offset, part,
        )?)),
        InProcessNumericData::Integer(_) => Err(anyhow!(
            "{label}: handle metadata disagrees with its native floating storage"
        )),
    }
}

fn circshift_data<T: Copy + Default>(
    data: &[T],
    shape: &[usize],
    shifts: &[isize],
) -> Result<Vec<T>> {
    ensure!(
        shape.len() == shifts.len(),
        "circshift: shift vector length must match tensor rank"
    );
    let mut total = 1usize;
    for &dim in shape {
        total = total
            .checked_mul(dim)
            .ok_or_else(|| anyhow!("circshift: requested output exceeds maximum size"))?;
    }
    ensure!(
        total == data.len(),
        "circshift: shape/product mismatch ({} vs {})",
        total,
        data.len()
    );
    if data.is_empty() {
        return Ok(Vec::new());
    }

    let mut normalized = Vec::with_capacity(shape.len());
    for (len, &shift) in shape.iter().zip(shifts.iter()) {
        if *len <= 1 {
            normalized.push(0usize);
            continue;
        }
        let len_isize = *len as isize;
        let mut value = shift % len_isize;
        if value < 0 {
            value += len_isize;
        }
        normalized.push(value as usize);
    }
    if normalized.iter().all(|&s| s == 0) {
        return Ok(data.to_vec());
    }

    let strides = compute_strides(shape);
    let mut out = vec![T::default(); data.len()];
    for (idx, out_value) in out.iter_mut().enumerate() {
        let coords = unravel_index(idx, shape);
        let mut src_idx = 0usize;
        for (axis, &coord) in coords.iter().enumerate() {
            let len = shape[axis];
            let stride = strides[axis];
            if len <= 1 || normalized[axis] == 0 {
                src_idx += coord * stride;
            } else {
                let shift = normalized[axis] % len;
                let src_coord = (coord + len - shift) % len;
                src_idx += src_coord * stride;
            }
        }
        *out_value = data[src_idx];
    }
    Ok(out)
}

fn circshift_integer_data(
    data: &HostIntegerDataOwned,
    shape: &[usize],
    shifts: &[isize],
) -> Result<HostIntegerDataOwned> {
    macro_rules! circshift {
        ($values:expr, $kind:ident) => {
            circshift_data($values, shape, shifts).map(HostIntegerDataOwned::$kind)
        };
    }
    match data {
        HostIntegerDataOwned::I8(values) => circshift!(values, I8),
        HostIntegerDataOwned::I16(values) => circshift!(values, I16),
        HostIntegerDataOwned::I32(values) => circshift!(values, I32),
        HostIntegerDataOwned::I64(values) => circshift!(values, I64),
        HostIntegerDataOwned::U8(values) => circshift!(values, U8),
        HostIntegerDataOwned::U16(values) => circshift!(values, U16),
        HostIntegerDataOwned::U32(values) => circshift!(values, U32),
        HostIntegerDataOwned::U64(values) => circshift!(values, U64),
    }
}

fn unravel_index(mut index: usize, shape: &[usize]) -> Vec<usize> {
    let mut coords = Vec::with_capacity(shape.len());
    for &extent in shape {
        if extent == 0 {
            coords.push(0);
        } else {
            coords.push(index % extent);
            index /= extent;
        }
    }
    coords
}

fn ravel_index(coords: &[usize], shape: &[usize]) -> usize {
    let mut index = 0usize;
    let mut stride = 1usize;
    for (coord, extent) in coords.iter().zip(shape.iter()) {
        if *extent > 0 {
            index += coord * stride;
            stride *= extent;
        }
    }
    index
}

fn checked_total(shape: &[usize]) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize, |acc, dim| {
        acc.checked_mul(*dim)
            .ok_or_else(|| anyhow!("repmat: requested output exceeds maximum size"))
    })
}

fn repmat_numeric<T: Copy>(
    data: &[T],
    shape: &[usize],
    reps: &[usize],
) -> Result<(Vec<T>, Vec<usize>)> {
    ensure!(
        !reps.is_empty(),
        "repmat: replication factors must be specified"
    );
    let orig_rank = if shape.is_empty() { 1 } else { shape.len() };
    let rank = if reps.len() == 1 {
        orig_rank.max(2)
    } else {
        orig_rank.max(reps.len())
    };

    let mut base_shape = vec![1usize; rank];
    for (idx, &dim) in shape.iter().enumerate() {
        if idx < rank {
            base_shape[idx] = dim;
        }
    }

    let mut factors = vec![1usize; rank];
    if reps.len() == 1 {
        factors.fill(reps[0]);
    } else {
        for (idx, &factor) in reps.iter().enumerate() {
            if idx < rank {
                factors[idx] = factor;
            }
        }
    }

    let mut new_shape = Vec::with_capacity(rank);
    for i in 0..rank {
        let scaled = base_shape[i]
            .checked_mul(factors[i])
            .ok_or_else(|| anyhow!("repmat: requested output exceeds maximum size"))?;
        new_shape.push(scaled);
    }

    let orig_total = checked_total(&base_shape)?;
    ensure!(
        orig_total == data.len() || (orig_total == 0 && data.is_empty()),
        "repmat: internal shape mismatch (expected {} elements, found {})",
        orig_total,
        data.len()
    );

    let new_total = checked_total(&new_shape)?;
    if new_total == 0 {
        return Ok((Vec::new(), new_shape));
    }

    let strides = compute_strides(&base_shape);
    let mut out = Vec::with_capacity(new_total);
    for idx in 0..new_total {
        let mut rem = idx;
        let mut src_index = 0usize;
        for dim in 0..rank {
            let dim_size = new_shape[dim];
            let coord = rem % dim_size;
            rem /= dim_size;
            let base = base_shape[dim];
            let orig_coord = if base == 0 { 0 } else { coord % base };
            src_index += orig_coord * strides[dim];
        }
        out.push(data[src_index]);
    }
    Ok((out, new_shape))
}

fn repmat_integer_data(
    data: &HostIntegerDataOwned,
    shape: &[usize],
    reps: &[usize],
) -> Result<(HostIntegerDataOwned, Vec<usize>)> {
    macro_rules! repmat {
        ($values:expr, $kind:ident) => {
            repmat_numeric($values, shape, reps)
                .map(|(values, shape)| (HostIntegerDataOwned::$kind(values), shape))
        };
    }
    match data {
        HostIntegerDataOwned::I8(values) => repmat!(values, I8),
        HostIntegerDataOwned::I16(values) => repmat!(values, I16),
        HostIntegerDataOwned::I32(values) => repmat!(values, I32),
        HostIntegerDataOwned::I64(values) => repmat!(values, I64),
        HostIntegerDataOwned::U8(values) => repmat!(values, U8),
        HostIntegerDataOwned::U16(values) => repmat!(values, U16),
        HostIntegerDataOwned::U32(values) => repmat!(values, U32),
        HostIntegerDataOwned::U64(values) => repmat!(values, U64),
    }
}

fn repmat_complex_interleaved<T: Copy>(
    data: &[T],
    shape: &[usize],
    reps: &[usize],
) -> Result<(Vec<T>, Vec<usize>)> {
    ensure!(
        data.len().is_multiple_of(2),
        "repmat: complex-interleaved buffer has odd length"
    );

    let mut storage_shape = Vec::with_capacity(shape.len() + 1);
    storage_shape.push(2);
    storage_shape.extend_from_slice(shape);

    let mut storage_reps = Vec::with_capacity(reps.len() + 1);
    storage_reps.push(1);
    if reps.len() == 1 {
        storage_reps.extend(std::iter::repeat_n(reps[0], shape.len().max(2)));
    } else {
        storage_reps.extend_from_slice(reps);
    }

    let (tiled, mut storage_output_shape) = repmat_numeric(data, &storage_shape, &storage_reps)?;
    if !storage_output_shape.is_empty() {
        storage_output_shape.remove(0);
    }
    Ok((tiled, storage_output_shape))
}

fn coerce_sub2ind_value(value: f64, dim_number: usize, dim_size: usize) -> Result<usize> {
    if !value.is_finite() {
        return Err(anyhow!(
            "sub2ind: subscript in dimension {} must be finite",
            dim_number
        ));
    }
    let rounded = value.round();
    if (rounded - value).abs() > f64::EPSILON {
        return Err(anyhow!(
            "sub2ind: subscript in dimension {} must be an integer",
            dim_number
        ));
    }
    if rounded < 1.0 || rounded > dim_size as f64 {
        return Err(anyhow!(
            "sub2ind: subscript {} exceeds dimension {} (size {})",
            rounded as isize,
            dim_number,
            dim_size
        ));
    }
    Ok(rounded as usize)
}

fn identity_data(shape: &[usize]) -> Vec<f64> {
    let shape = normalize_shape(shape);
    let total: usize = shape.iter().copied().product();
    let mut data = vec![0.0; total];
    if shape.is_empty() {
        return data;
    }
    let rows = shape[0];
    let cols = shape[1];
    let diag_len = rows.min(cols);
    if diag_len == 0 {
        return data;
    }
    let strides = compute_strides(&shape);
    let extra_dims = &shape[2..];
    let extra_count = if extra_dims.is_empty() {
        1
    } else {
        extra_dims.iter().copied().product()
    };
    let mut coords = vec![0usize; shape.len()];
    for mut extra_idx in 0..extra_count {
        for (offset, size) in extra_dims.iter().copied().enumerate() {
            let dim = offset + 2;
            if size == 0 {
                coords[dim] = 0;
                continue;
            }
            coords[dim] = extra_idx % size;
            extra_idx /= size;
        }
        for diag in 0..diag_len {
            coords[0] = diag;
            coords[1] = diag;
            let mut linear = 0usize;
            for (dim, &coord) in coords.iter().enumerate() {
                linear += coord * strides[dim];
            }
            data[linear] = 1.0;
        }
    }
    data
}

fn offset_abs(offset: isize) -> usize {
    if offset >= 0 {
        offset as usize
    } else {
        let magnitude = -(offset as i128);
        magnitude as usize
    }
}

fn diag_matrix_size(len: usize, offset: isize) -> Result<(usize, usize)> {
    let shift = offset_abs(offset);
    let size = len
        .checked_add(shift)
        .ok_or_else(|| anyhow!("diag: result dimension exceeds limits"))?;
    let total = size
        .checked_mul(size)
        .ok_or_else(|| anyhow!("diag: result size exceeds limits"))?;
    Ok((size, total))
}

fn diagonal_length(rows: usize, cols: usize, offset: isize) -> usize {
    if rows == 0 || cols == 0 {
        return 0;
    }
    if offset >= 0 {
        let shift = offset as usize;
        if shift >= cols {
            0
        } else {
            rows.min(cols - shift)
        }
    } else {
        let shift = offset_abs(offset);
        if shift >= rows {
            0
        } else {
            (rows - shift).min(cols)
        }
    }
}

fn diagonal_target_index(idx: usize, offset: isize) -> (usize, usize) {
    if offset >= 0 {
        (idx, idx + offset as usize)
    } else {
        (idx + offset_abs(offset), idx)
    }
}

fn diagonal_source_index(idx: usize, offset: isize) -> (usize, usize) {
    if offset >= 0 {
        (idx, idx + offset as usize)
    } else {
        (idx + offset_abs(offset), idx)
    }
}

fn ensure_diag_shape(label: &str, shape: &[usize]) -> Result<()> {
    if shape.len() > 2 && shape.iter().skip(2).any(|&d| d != 1) {
        Err(anyhow!("{label}: input must be 2-D"))
    } else {
        Ok(())
    }
}

fn rows_cols(shape: &[usize]) -> (usize, usize) {
    match shape.len() {
        0 => (1, 1),
        1 => (shape[0], 1),
        _ => (shape[0], shape[1]),
    }
}

fn is_vector_like(rows: usize, cols: usize, dims: usize) -> bool {
    rows == 1 || cols == 1 || dims <= 1
}

enum SimpleTrapezoidSpacing {
    Unit,
    Scalar(f64),
    Vector(Vec<f64>),
    Tensor(Vec<f64>),
}

fn simple_trapezoid(
    device: u32,
    input: &GpuTensorHandle,
    dim: usize,
    spacing: ProviderTrapezoidSpacing<'_>,
    cumulative: bool,
) -> Result<(Vec<f64>, Vec<usize>)> {
    let input_storage = runmat_accelerate_api::handle_storage(input);
    let lane_factor = match input_storage {
        GpuTensorStorage::Real => 1usize,
        GpuTensorStorage::ComplexInterleaved => 2usize,
    };
    let (data, spacing_data) = {
        let guard = registry(device).lock().unwrap();
        let data = guard
            .get(input)
            .ok_or_else(|| anyhow!("trapezoid: unknown tensor handle {}", input.buffer_id()))?
            .clone();
        let spacing_data = match spacing {
            ProviderTrapezoidSpacing::Unit => SimpleTrapezoidSpacing::Unit,
            ProviderTrapezoidSpacing::Scalar(value) => SimpleTrapezoidSpacing::Scalar(value),
            ProviderTrapezoidSpacing::ScalarHandle(handle) => {
                ensure!(
                    runmat_accelerate_api::handle_storage(handle) == GpuTensorStorage::Real,
                    "trapezoid: spacing tensor must be real"
                );
                let values = guard.get(handle).ok_or_else(|| {
                    anyhow!("trapezoid: unknown spacing handle {}", handle.buffer_id())
                })?;
                SimpleTrapezoidSpacing::Scalar(
                    values
                        .first()
                        .copied()
                        .ok_or_else(|| anyhow!("trapezoid: scalar spacing is empty"))?,
                )
            }
            ProviderTrapezoidSpacing::Vector(handle) => {
                ensure!(
                    runmat_accelerate_api::handle_storage(handle) == GpuTensorStorage::Real,
                    "trapezoid: spacing vector must be real"
                );
                SimpleTrapezoidSpacing::Vector(
                    guard
                        .get(handle)
                        .ok_or_else(|| {
                            anyhow!("trapezoid: unknown spacing handle {}", handle.buffer_id())
                        })?
                        .clone(),
                )
            }
            ProviderTrapezoidSpacing::Tensor(handle) => {
                ensure!(
                    runmat_accelerate_api::handle_storage(handle) == GpuTensorStorage::Real,
                    "trapezoid: spacing tensor must be real"
                );
                SimpleTrapezoidSpacing::Tensor(
                    guard
                        .get(handle)
                        .ok_or_else(|| {
                            anyhow!("trapezoid: unknown spacing handle {}", handle.buffer_id())
                        })?
                        .clone(),
                )
            }
        };
        (data, spacing_data)
    };

    let mut shape = if input.shape().is_empty() {
        ensure!(
            data.len() % lane_factor == 0,
            "trapezoid: input raw length is not divisible by lane factor"
        );
        vec![data.len() / lane_factor]
    } else {
        input.shape().to_vec()
    };
    let stored_rank = shape.len();
    let virtual_axis = dim >= stored_rank;
    let dim = dim.min(stored_rank);
    if virtual_axis {
        shape.push(1);
    }
    let logical_len = shape.iter().copied().product::<usize>();
    let expected_raw_len = logical_len
        .checked_mul(lane_factor)
        .ok_or_else(|| anyhow!("trapezoid: input length overflow"))?;
    ensure!(
        data.len() == expected_raw_len,
        "trapezoid: input raw length mismatch (shape implies {} logical elements, buffer has {}, lane factor {})",
        logical_len,
        data.len(),
        lane_factor
    );
    let len_dim = shape[dim];
    let stride_before = if dim == 0 {
        1usize
    } else {
        shape[..dim].iter().copied().product::<usize>().max(1)
    };
    let stride_after = if dim + 1 >= shape.len() {
        1usize
    } else {
        shape[dim + 1..].iter().copied().product::<usize>().max(1)
    };
    match &spacing_data {
        SimpleTrapezoidSpacing::Vector(values) => ensure!(
            values.len() >= len_dim,
            "trapezoid: spacing vector is shorter than integration dimension"
        ),
        SimpleTrapezoidSpacing::Tensor(values) => ensure!(
            values.len() >= logical_len,
            "trapezoid: spacing tensor is smaller than input"
        ),
        SimpleTrapezoidSpacing::Unit | SimpleTrapezoidSpacing::Scalar(_) => {}
    }

    let interval_width = |idx0: usize, idx1: usize, k: usize| -> f64 {
        match &spacing_data {
            SimpleTrapezoidSpacing::Unit => 1.0,
            SimpleTrapezoidSpacing::Scalar(value) => *value,
            SimpleTrapezoidSpacing::Vector(values) => values[k + 1] - values[k],
            SimpleTrapezoidSpacing::Tensor(values) => values[idx1] - values[idx0],
        }
    };

    let block = stride_before * len_dim;
    if cumulative {
        let mut output = vec![0.0; data.len()];
        if len_dim > 0 && !output.is_empty() {
            for after in 0..stride_after {
                let base = after * block;
                for before in 0..stride_before {
                    let first_idx = base + before;
                    for lane in 0..lane_factor {
                        output[first_idx * lane_factor + lane] = 0.0;
                        let mut acc = 0.0;
                        for k in 0..len_dim.saturating_sub(1) {
                            let idx0 = base + before + k * stride_before;
                            let idx1 = idx0 + stride_before;
                            let width = interval_width(idx0, idx1, k);
                            let raw0 = idx0 * lane_factor + lane;
                            let raw1 = idx1 * lane_factor + lane;
                            acc += 0.5 * width * (data[raw0] + data[raw1]);
                            output[raw1] = acc;
                        }
                    }
                }
            }
        }
        if virtual_axis {
            shape.truncate(stored_rank);
        }
        return Ok((output, shape));
    }

    let mut output_shape = shape;
    output_shape[dim] = 1;
    if virtual_axis {
        output_shape.truncate(stored_rank);
    }
    let output_logical_len = output_shape.iter().copied().product::<usize>();
    let output_raw_len = output_logical_len
        .checked_mul(lane_factor)
        .ok_or_else(|| anyhow!("trapezoid: output length overflow"))?;
    let mut output = vec![0.0; output_raw_len];
    if len_dim > 1 && !output.is_empty() {
        for after in 0..stride_after {
            let base = after * block;
            for before in 0..stride_before {
                for lane in 0..lane_factor {
                    let mut acc = 0.0;
                    for k in 0..(len_dim - 1) {
                        let idx0 = base + before + k * stride_before;
                        let idx1 = idx0 + stride_before;
                        let width = interval_width(idx0, idx1, k);
                        let raw0 = idx0 * lane_factor + lane;
                        let raw1 = idx1 * lane_factor + lane;
                        acc += 0.5 * width * (data[raw0] + data[raw1]);
                    }
                    let out_idx = after * stride_before + before;
                    output[out_idx * lane_factor + lane] = acc;
                }
            }
        }
    }
    Ok((output, output_shape))
}

impl AccelProvider for InProcessProvider {
    fn provider_view_chain_capability(
        &self,
        anchor: &GpuTensorHandle,
        chain: &runmat_accelerate_api::ProviderViewChain,
    ) -> Result<runmat_accelerate_api::ProviderViewCapability> {
        self.admit_view_chain(anchor, chain)
    }

    fn resident_network_adjoint_supported(
        &self,
        stages: &[runmat_accelerate_api::ProviderResidentAdjointStage],
        precision: ProviderPrecision,
    ) -> bool {
        matches!(precision, ProviderPrecision::F32 | ProviderPrecision::F64)
            && stages.iter().all(|stage| match stage {
                runmat_accelerate_api::ProviderResidentAdjointStage::Dense
                | runmat_accelerate_api::ProviderResidentAdjointStage::SoftmaxRows => true,
                runmat_accelerate_api::ProviderResidentAdjointStage::Activation(operation) => {
                    self.activation_adjoint_supported(*operation, precision)
                }
                runmat_accelerate_api::ProviderResidentAdjointStage::LayerNorm
                | runmat_accelerate_api::ProviderResidentAdjointStage::Pool1D
                | runmat_accelerate_api::ProviderResidentAdjointStage::Conv1D => false,
            })
    }
    fn deep_learning_feed_forward_stage_capability(
        &self,
        anchor: &GpuTensorHandle,
        stage: runmat_accelerate_api::DeepLearningFeedForwardStage,
    ) -> Result<runmat_accelerate_api::DeepLearningFeedForwardCapability> {
        use runmat_accelerate_api::{
            DeepLearningFeedForwardCapability as C, DeepLearningFeedForwardStage as S,
        };
        let guard = numeric_registry()
            .lock_for(self.device_id)
            .map_err(|_| anyhow!("feed-forward allocation owner is poisoned"))?;
        let payload = guard
            .get(anchor)
            .ok_or_else(|| anyhow!("feed-forward anchor is not a live buffer"))?;
        if runmat_accelerate_api::handle_storage(anchor) != GpuTensorStorage::Real
            || runmat_accelerate_api::handle_is_logical(anchor)
            || runmat_accelerate_api::handle_integer_type(anchor).is_some()
        {
            return Ok(C::UnsupportedOperation);
        }
        let native = matches!(
            (payload, runmat_accelerate_api::handle_precision(anchor)),
            (
                InProcessNumericData::F32(_),
                Some(runmat_accelerate_api::ProviderPrecision::F32)
            ) | (
                InProcessNumericData::F64(_),
                Some(runmat_accelerate_api::ProviderPrecision::F64)
            )
        );
        if !native {
            return Ok(C::UnsupportedOperation);
        }
        let valid = match stage {
            S::Transpose2D { rows, columns }
            | S::Permute2D { rows, columns }
            | S::SoftmaxRows { rows, columns } => rows.checked_mul(columns).is_some(),
            S::Dense {
                batch,
                input_channels,
                output_channels,
            } => {
                batch.checked_mul(input_channels).is_some()
                    && batch.checked_mul(output_channels).is_some()
                    && input_channels.checked_mul(output_channels).is_some()
            }
            S::Relu { .. } | S::Elu { .. } => true,
        };
        Ok(if valid { C::Ready } else { C::ResourceLimit })
    }

    fn device_id(&self) -> u32 {
        self.device_id
    }

    fn spawn_handle_concurrency(&self) -> runmat_accelerate_api::SpawnHandleConcurrency {
        runmat_accelerate_api::SpawnHandleConcurrency::SynchronizedMutation
    }

    fn capability_snapshot(&self) -> runmat_accelerate_api::ProviderCapabilitySnapshot {
        self.capability_snapshot
            .get()
            .expect("provider capability snapshot initialized at construction")
            .snapshot()
            .clone()
    }

    fn capability_snapshot_ref(
        &self,
    ) -> Option<&runmat_accelerate_api::ProviderCapabilitySnapshot> {
        self.capability_snapshot
            .get()
            .map(runmat_accelerate_api::RetainedProviderCapability::snapshot)
    }

    fn capability_snapshot_digest(&self) -> Option<runmat_execution::Digest> {
        self.capability_snapshot
            .get()
            .map(runmat_accelerate_api::RetainedProviderCapability::digest)
    }

    fn query_feasibility(
        &self,
        query: &runmat_accelerate_api::ProviderFeasibilityQuery,
    ) -> runmat_accelerate_api::ProviderFeasibility {
        crate::placement::in_process_feasibility(self, query)
    }

    fn upload_physical_evidence(
        &self,
        query: &runmat_accelerate_api::ProviderFeasibilityQuery,
    ) -> Option<runmat_accelerate_api::ProviderUploadPhysicalEvidence> {
        use runmat_accelerate_api::{
            ProviderElementType, ProviderFeasibility, ProviderOperationFamily, ProviderResidency,
            ProviderStorage, ProviderWorkload,
        };
        use runmat_execution::ResourceByteBound;
        if query.operation.0 != "transfer.upload"
            || query.family != ProviderOperationFamily::Upload
            || query.inputs.len() != 1
            || query.outputs.len() != 1
            || query.workload
                != (ProviderWorkload {
                    requested_outputs: Some(1),
                    ..ProviderWorkload::default()
                })
        {
            return None;
        }
        let input = &query.inputs[0];
        let output = &query.outputs[0];
        if input.residency != ProviderResidency::Host
            || output.residency != ProviderResidency::Device
            || input.element_type != output.element_type
            || input.storage != output.storage
            || input.layout != output.layout
            || input.shape != output.shape
            || output.storage
                != match output.element_type {
                    ProviderElementType::ComplexF32 | ProviderElementType::ComplexF64 => {
                        ProviderStorage::DenseComplexInterleaved
                    }
                    _ => ProviderStorage::DenseReal,
                }
        {
            return None;
        }
        let ProviderFeasibility::Supported { estimate } = self.query_feasibility(query) else {
            return None;
        };
        let output_requested_bytes = output.checked_byte_len()?;
        if estimate.output_bytes != Some(output_requested_bytes) {
            return None;
        }
        // This provider copies directly into one native output allocation.
        // There is no staging buffer or device command queue.
        Some(runmat_accelerate_api::ProviderUploadPhysicalEvidence {
            output_requested_bytes,
            host_workspace_bytes: ResourceByteBound::Known(0),
            provider_scratch_bytes: ResourceByteBound::Known(0),
            completion_queue_slots: 0,
        })
    }

    fn operation_observation_capability(
        &self,
        query: &runmat_accelerate_api::ProviderFeasibilityQuery,
    ) -> runmat_accelerate_api::observation::ProviderObservationCapability {
        use runmat_accelerate_api::observation::{
            ProviderObservationCapability, ProviderObservationOverhead,
        };
        let observed_arithmetic = query.family
            == runmat_accelerate_api::ProviderOperationFamily::Elementwise
            && arithmetic::Operation::for_identity(&query.operation).is_some();
        if !(observed_arithmetic
            || matches!(
                query.operation.0.as_str(),
                "conv"
                    | "conv2"
                    | "transfer.upload"
                    | runmat_accelerate_api::random::PROVIDER_GPU_RANDOM_OPERATION
                    | runmat_accelerate_api::random::PROVIDER_GPU_INTEGER_OPERATION
            ))
            || !self.query_feasibility(query).is_supported()
        {
            return ProviderObservationCapability::Unsupported;
        }
        // These in-process hooks finish all computation and publication before
        // returning. No asynchronous submission or callback is outstanding.
        ProviderObservationCapability::Supported(ProviderObservationOverhead {
            submissions: 0,
            requested_peak_buffer_bytes: 0,
            clear_commands: 0,
            map_callbacks: 0,
            wgpu_compute_query: None,
        })
    }

    fn begin_operation_observation(
        &self,
        query: &runmat_accelerate_api::ProviderFeasibilityQuery,
    ) -> runmat_accelerate_api::observation::ProviderObservationSupport {
        use runmat_accelerate_api::observation::{
            ProviderObservationCapability, ProviderObservationSupport, ProviderOperationReceipt,
        };
        match self.operation_observation_capability(query) {
            ProviderObservationCapability::Supported(_) => {
                ProviderObservationSupport::Observed(ProviderOperationReceipt::new())
            }
            ProviderObservationCapability::Unsupported => ProviderObservationSupport::Unsupported,
        }
    }

    fn query_sparse_feasibility(
        &self,
        query: &runmat_accelerate_api::SparseFeasibilityQuery,
    ) -> runmat_accelerate_api::SparseFeasibility {
        sparse::feasibility(query)
    }

    fn placement_resources(&self) -> runmat_execution::ProviderResourceSnapshot {
        runmat_execution::ProviderResourceSnapshot {
            device_id: self.device_id,
            capacity_bytes: None,
            live_bytes: self.sparse.live_bytes(),
            reclaimable_bytes: 0,
            scratch_available_bytes: None,
            queue_depth: None,
            queue_limit: None,
            lost: false,
            epoch: 1,
        }
    }

    fn estimate_sparse_cost(
        &self,
        query: &runmat_accelerate_api::SparseCostQuery,
    ) -> Option<runmat_accelerate_api::ProviderCostEstimate> {
        sparse::cost(query)
    }

    fn upload_sparse_pattern(
        &self,
        pattern: runmat_accelerate_api::HostCsrPatternView<'_>,
    ) -> Result<runmat_accelerate_api::SparsePatternHandle> {
        self.sparse
            .upload_pattern(self.device_id, self.allocate_sparse_id()?, pattern)
    }

    fn bind_sparse_values(
        &self,
        pattern: &runmat_accelerate_api::SparsePatternHandle,
        values: &HostNumericTensorView<'_>,
    ) -> Result<runmat_accelerate_api::SparseMatrixHandle> {
        self.sparse
            .bind_values(self.device_id, self.allocate_sparse_id()?, pattern, *values)
    }

    fn free_sparse_pattern(
        &self,
        pattern: &runmat_accelerate_api::SparsePatternHandle,
    ) -> Result<()> {
        self.sparse.free_pattern(self.device_id, pattern)
    }

    fn free_sparse_matrix(&self, matrix: &runmat_accelerate_api::SparseMatrixHandle) -> Result<()> {
        self.sparse.free_matrix(self.device_id, matrix)
    }

    fn sparse_spmv<'a>(
        &'a self,
        request: &'a runmat_accelerate_api::SparseSpmvRequest<'a>,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        sparse::spmv(self, request)
    }

    fn prepare_sparse_preconditioner<'a>(
        &'a self,
        request: &'a runmat_accelerate_api::SparsePreconditionerRequest<'a>,
    ) -> AccelProviderFuture<'a, runmat_accelerate_api::SparsePreconditionerHandle> {
        sparse::prepare_preconditioner(self, request)
    }

    fn free_sparse_preconditioner(
        &self,
        preconditioner: &runmat_accelerate_api::SparsePreconditionerHandle,
    ) -> Result<()> {
        self.sparse
            .free_preconditioner(self.device_id, preconditioner)
    }

    fn apply_sparse_preconditioner<'a>(
        &'a self,
        request: &'a runmat_accelerate_api::SparsePreconditionerApplyRequest<'a>,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        sparse::apply_preconditioner(self, request)
    }

    fn sparse_krylov_solve<'a>(
        &'a self,
        request: &'a runmat_accelerate_api::SparseKrylovRequest<'a>,
    ) -> AccelProviderFuture<'a, runmat_accelerate_api::SparseKrylovResult> {
        sparse::krylov_solve(self, request)
    }

    fn gather_linear(
        &self,
        source: &GpuTensorHandle,
        indices: &[u32],
        output_shape: &[usize],
    ) -> Result<GpuTensorHandle> {
        // Authenticate the owner and lease before distinguishing physical storage.
        let guard = numeric_registry()
            .lock_for(self.device_id)
            .map_err(|_| anyhow!("gather_linear: allocation owner is poisoned"))?;
        ensure!(guard.get(source).is_some(), "gather_linear: unknown buffer");
        drop(guard);

        if let Some(integer_type) = runmat_accelerate_api::handle_integer_type(source) {
            let output_len = output_shape
                .iter()
                .try_fold(1usize, |acc, &extent| acc.checked_mul(extent))
                .ok_or_else(|| anyhow!("gather_linear: integer output shape product overflow"))?;
            ensure!(
                output_len == indices.len(),
                "gather_linear: integer index count {} does not match output size {}",
                indices.len(),
                output_len
            );
            let data = {
                let guard = integer_registry(self.device_id)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                guard.get(source).cloned().ok_or_else(|| {
                    anyhow!(
                        "gather_linear: unknown integer buffer {}",
                        source.buffer_id()
                    )
                })?
            };
            ensure!(
                data.element_type() == integer_type,
                "gather_linear: integer metadata {:?} does not match buffer {:?}",
                integer_type,
                data.element_type()
            );
            let out = gather_integer_data(&data, indices)?;
            self.telemetry.record_upload_bytes(integer_data_bytes(&out));
            return self.allocate_produced(
                InProcessNumericData::Integer(out),
                output_shape.to_vec(),
                GpuTensorStorage::Real,
                runmat_accelerate_api::handle_is_logical(source),
            );
        }

        let storage = runmat_accelerate_api::handle_storage(source);
        let lane_factor = match storage {
            GpuTensorStorage::Real => 1usize,
            GpuTensorStorage::ComplexInterleaved => 2usize,
        };
        let source_elements = source
            .shape()
            .iter()
            .try_fold(1usize, |count, &extent| count.checked_mul(extent))
            .ok_or_else(|| anyhow!("gather_linear: source shape product overflow"))?;
        let output_elements = output_shape
            .iter()
            .try_fold(1usize, |count, &extent| count.checked_mul(extent))
            .ok_or_else(|| anyhow!("gather_linear: output shape product overflow"))?;
        let data = {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .map_err(|_| anyhow!("gather_linear: allocation owner is poisoned"))?;
            guard
                .get(source)
                .cloned()
                .ok_or_else(|| anyhow!("gather_linear: unknown buffer {}", source.buffer_id()))?
        };
        let result = match (source.physical().element_type(), data) {
            (NumericElementType::F32, InProcessNumericData::F32(data)) => {
                InProcessNumericData::F32(gather::floating_elements(
                    &data,
                    lane_factor,
                    source_elements,
                    indices,
                    output_elements,
                )?)
            }
            (NumericElementType::F64, InProcessNumericData::F64(data)) => {
                InProcessNumericData::F64(gather::floating_elements(
                    &data,
                    lane_factor,
                    source_elements,
                    indices,
                    output_elements,
                )?)
            }
            (declared, payload) => {
                return Err(anyhow!(
                    "gather_linear: physical element type {:?} does not match payload {:?}",
                    declared,
                    payload
                ));
            }
        };
        self.allocate_produced(
            result,
            output_shape.to_vec(),
            storage,
            runmat_accelerate_api::handle_is_logical(source),
        )
    }

    fn scatter_linear(
        &self,
        target: &GpuTensorHandle,
        indices: &[u32],
        values: &GpuTensorHandle,
    ) -> Result<()> {
        // Authenticate every allocation before distinguishing unsupported storage.
        {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .map_err(|_| anyhow!("scatter_linear: allocation owner is poisoned"))?;
            for input in [target, values] {
                ensure!(guard.get(input).is_some(), "scatter_linear: unknown buffer");
            }
            if [target, values]
                .iter()
                .any(|input| input.physical().element_type() == NumericElementType::F32)
            {
                return Err(runmat_accelerate_api::unsupported_provider_operation(
                    "scatter_linear: F32 storage requires a typed kernel",
                ));
            }
        }

        match (
            runmat_accelerate_api::handle_integer_type(target),
            runmat_accelerate_api::handle_integer_type(values),
        ) {
            (Some(target_type), Some(values_type)) => {
                ensure!(
                    target_type == values_type,
                    "scatter_linear: integer type mismatch target={:?} values={:?}",
                    target_type,
                    values_type
                );
                let values_data = {
                    let guard = integer_registry(self.device_id)
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    guard.get(values).cloned().ok_or_else(|| {
                        anyhow!(
                            "scatter_linear: unknown integer values buffer {}",
                            values.buffer_id()
                        )
                    })?
                };
                ensure!(
                    values_data.element_type() == values_type,
                    "scatter_linear: integer values metadata {:?} does not match buffer {:?}",
                    values_type,
                    values_data.element_type()
                );
                let mut guard = integer_registry(self.device_id)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let target_data =
                    guard
                        .get_mut_for_write(target, &values_data)
                        .ok_or_else(|| {
                            anyhow!(
                                "scatter_linear: unknown integer target buffer {}",
                                target.buffer_id()
                            )
                        })?;
                ensure!(
                    target_data.element_type() == target_type,
                    "scatter_linear: integer target metadata {:?} does not match buffer {:?}",
                    target_type,
                    target_data.element_type()
                );
                scatter_integer_data(target_data, indices, &values_data)?;
                return Ok(());
            }
            (Some(_), None) | (None, Some(_)) => {
                return Err(anyhow!(
                    "scatter_linear: cannot mix exact integer and floating buffers"
                ));
            }
            (None, None) => {}
        }

        let target_storage = runmat_accelerate_api::handle_storage(target);
        let values_storage = runmat_accelerate_api::handle_storage(values);
        ensure!(
            target_storage == values_storage,
            "scatter_linear: storage mismatch target={:?} values={:?}",
            target_storage,
            values_storage
        );
        let lane_factor = match target_storage {
            GpuTensorStorage::Real => 1usize,
            GpuTensorStorage::ComplexInterleaved => 2usize,
        };
        let values_data = {
            let guard = registry(self.device_id)
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.get(values).cloned().ok_or_else(|| {
                anyhow!(
                    "scatter_linear: unknown values buffer {}",
                    values.buffer_id()
                )
            })?
        };
        ensure!(
            values_data.len() == indices.len() * lane_factor,
            "scatter_linear: values raw length {} does not match index count {} for lane factor {}",
            values_data.len(),
            indices.len(),
            lane_factor
        );
        let mut guard = registry(self.device_id)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let target_buf = guard
            .get_mut_for_write(target, &values_data)
            .ok_or_else(|| {
                anyhow!(
                    "scatter_linear: unknown target buffer {}",
                    target.buffer_id()
                )
            })?;
        ensure!(
            target_buf.len() % lane_factor == 0,
            "scatter_linear: target length {} is not aligned to storage lane factor {}",
            target_buf.len(),
            lane_factor
        );
        let target_logical_len = target_buf.len() / lane_factor;
        for (pos, &idx) in indices.iter().enumerate() {
            let lin = idx as usize;
            ensure!(
                lin < target_logical_len,
                "scatter_linear: index {} (position {}) out of bounds for target logical len {}",
                lin,
                pos,
                target_logical_len
            );
            let target_start = lin * lane_factor;
            let values_start = pos * lane_factor;
            target_buf[target_start..target_start + lane_factor]
                .copy_from_slice(&values_data[values_start..values_start + lane_factor]);
        }
        Ok(())
    }

    fn scatter_linear_functional<'a>(
        &'a self,
        target: &'a GpuTensorHandle,
        indices: &'a [u32],
        values: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let data = (|| -> Result<InProcessNumericData> {
                let guard = numeric_registry()
                    .lock_for(self.device_id)
                    .map_err(|_| anyhow!("functional scatter: allocation owner is poisoned"))?;
                let target_data = guard
                    .get(target)
                    .ok_or_else(|| anyhow!("functional scatter: unknown target allocation"))?;
                let values_data = guard
                    .get(values)
                    .ok_or_else(|| anyhow!("functional scatter: unknown RHS allocation"))?;
                ensure!(
                    target.physical().element_type() == values.physical().element_type()
                        && runmat_accelerate_api::handle_storage(target)
                            == runmat_accelerate_api::handle_storage(values)
                        && runmat_accelerate_api::handle_is_logical(target)
                            == runmat_accelerate_api::handle_is_logical(values),
                    "functional scatter: physical class, storage, or logical flag mismatch"
                );
                let lane_factor = match runmat_accelerate_api::handle_storage(target) {
                    GpuTensorStorage::Real => 1,
                    GpuTensorStorage::ComplexInterleaved => 2,
                };
                let mut output = target_data.clone();
                match (&mut output, values_data) {
                    (
                        InProcessNumericData::Integer(target),
                        InProcessNumericData::Integer(values),
                    ) => {
                        scatter_integer_data(target, indices, values)?;
                    }
                    (InProcessNumericData::F64(target), InProcessNumericData::F64(values)) => {
                        scatter_floating_data(target, indices, values, lane_factor)?;
                    }
                    (InProcessNumericData::F32(target), InProcessNumericData::F32(values)) => {
                        scatter_floating_data(target, indices, values, lane_factor)?;
                    }
                    _ => return Err(anyhow!("functional scatter: payload class mismatch")),
                }
                Ok(output)
            })()?;
            self.allocate_produced(
                data,
                target.shape().to_vec(),
                runmat_accelerate_api::handle_storage(target),
                runmat_accelerate_api::handle_is_logical(target),
            )
            .map_err(|error| {
                runmat_accelerate_api::ProviderExecutionError::from(error).with_unproven_effects()
            })
        })
    }

    fn precision(&self) -> ProviderPrecision {
        ProviderPrecision::F64
    }

    fn upload_numeric_raw(
        &self,
        host: &HostNumericTensorView,
    ) -> runmat_accelerate_api::ProviderExecutionResult<GpuTensorHandle> {
        Ok(self.upload_numeric_host(host)?)
    }

    fn upload_logical_raw(
        &self,
        host: &runmat_accelerate_api::HostLogicalTensorView<'_>,
    ) -> runmat_accelerate_api::ProviderExecutionResult<GpuTensorHandle> {
        host.validate()?;
        let data = host
            .data
            .iter()
            .map(|value| f64::from(*value))
            .collect::<Vec<_>>();
        self.telemetry
            .record_upload_bytes(std::mem::size_of_val(data.as_slice()) as u64);
        let output = self
            .allocate_produced(
                InProcessNumericData::F64(data),
                host.shape.to_vec(),
                GpuTensorStorage::Real,
                true,
            )
            .map_err(|error| {
                runmat_accelerate_api::ProviderExecutionError::from(error).with_unproven_effects()
            })?;
        let operation = runmat_accelerate_api::ProviderOperationIdentity::new("transfer.upload");
        if let Some(recorder) = runmat_accelerate_api::observation::current_provider_observation()
            .filter(|recorder| recorder.expects_operation(&operation))
        {
            recorder.confirm_provider_execution(self.device_id, &operation);
        }
        Ok(output)
    }

    fn download_numeric<'a>(
        &'a self,
        handle: &'a GpuTensorHandle,
    ) -> AccelNumericDownloadFuture<'a> {
        Box::pin(self.download_registry_numeric(handle, None, None))
    }

    fn download_numeric_admitted<'a>(
        &'a self,
        source: &'a GpuTensorHandle,
        claim: std::sync::Arc<dyn runmat_execution::resource::RetainedHostAllocationClaim>,
    ) -> AccelNumericDownloadFuture<'a> {
        Box::pin(self.download_registry_numeric(source, Some(claim), None))
    }

    fn prepare_numeric_download_stage(
        &self,
        source: &GpuTensorHandle,
        query: &runmat_accelerate_api::ProviderFeasibilityQuery,
        claim: std::sync::Arc<dyn runmat_execution::resource::RetainedHostAllocationClaim>,
    ) -> anyhow::Result<runmat_accelerate_api::PreparedNumericDownloadStage> {
        self.prepare_registry_numeric_download(source, query, claim)
    }

    fn download_numeric_admitted_stage<'a>(
        &'a self,
        source: &'a GpuTensorHandle,
        stage: runmat_accelerate_api::PreparedNumericDownloadStage,
    ) -> AccelNumericDownloadFuture<'a> {
        let claim = stage.completion_claim();
        Box::pin(self.download_registry_numeric(source, Some(claim), Some(stage)))
    }

    fn download_numeric_completion_host_bound(
        &self,
        source: &GpuTensorHandle,
    ) -> runmat_execution::ResourceByteBound {
        self.registry_numeric_download_completion_bound(source)
    }

    fn query_numeric_download_feasibility(
        &self,
        source: &GpuTensorHandle,
        query: &runmat_accelerate_api::ProviderFeasibilityQuery,
    ) -> runmat_accelerate_api::ProviderFeasibility {
        self.native_numeric_download_feasibility(source, query)
    }

    fn download_numeric_host_workspace_bound(
        &self,
        handle: &GpuTensorHandle,
    ) -> runmat_execution::ResourceByteBound {
        // The registry clone is moved into the returned host payload. The
        // returned shape is one additional owned Vec.
        runmat_accelerate_api::checked_numeric_download_host_payload_bytes(handle)
            .and_then(|payload| {
                u64::try_from(
                    handle
                        .shape()
                        .len()
                        .checked_mul(std::mem::size_of::<usize>())?,
                )
                .ok()
                .and_then(|shape| payload.checked_add(shape))
            })
            .map(runmat_execution::ResourceByteBound::Known)
            .unwrap_or(runmat_execution::ResourceByteBound::Unavailable(
                runmat_execution::ResourceBoundUnavailable::NoScratchBound,
            ))
    }

    fn download_numeric_provider_scratch_bound(
        &self,
        _handle: &GpuTensorHandle,
    ) -> runmat_execution::ResourceByteBound {
        // The in-process registry clone becomes the returned host payload;
        // there is no separate device or mapped staging allocation.
        runmat_execution::ResourceByteBound::Known(0)
    }

    fn download_numeric_queue_slots(&self, _handle: &GpuTensorHandle) -> u32 {
        // Registry cloning is synchronous and submits no provider queue work.
        0
    }

    fn upload(&self, host: &HostTensorView) -> Result<GpuTensorHandle> {
        self.upload_numeric_host(&HostNumericTensorView {
            data: HostNumericDataView::F64(host.data),
            shape: host.shape,
            storage: GpuTensorStorage::Real,
        })
    }

    fn download<'a>(&'a self, h: &'a GpuTensorHandle) -> AccelDownloadFuture<'a> {
        Box::pin(async move {
            let data = numeric_registry()
                .lock_for(self.device_id)
                .unwrap_or_else(|error| error.into_inner())
                .get(h)
                .cloned()
                .ok_or_else(|| anyhow!("buffer not found: {}", h.buffer_id()))?;
            let (data, bytes) = match data {
                InProcessNumericData::F64(values) => {
                    let bytes = std::mem::size_of_val(values.as_slice()) as u64;
                    (values, bytes)
                }
                InProcessNumericData::F32(values) => {
                    let bytes = std::mem::size_of_val(values.as_slice()) as u64;
                    (values.into_iter().map(f64::from).collect(), bytes)
                }
                InProcessNumericData::Integer(_) => {
                    return Err(anyhow!(
                        "integer buffer {} requires download_integer or download_numeric",
                        h.buffer_id()
                    ));
                }
            };
            self.telemetry.record_download_bytes(bytes);
            Ok(HostTensorOwned {
                data,
                shape: h.shape().to_vec(),
                storage: runmat_accelerate_api::handle_storage(h),
            })
        })
    }

    fn upload_integer(&self, host: &HostIntegerTensorView) -> Result<GpuTensorHandle> {
        self.upload_numeric_host(&(*host).into())
    }

    fn download_integer<'a>(&'a self, h: &'a GpuTensorHandle) -> AccelIntegerDownloadFuture<'a> {
        Box::pin(async move {
            let data = integer_registry(self.device_id)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(h)
                .cloned()
                .ok_or_else(|| anyhow!("integer buffer not found: {}", h.buffer_id()))?;
            self.telemetry
                .record_download_bytes(integer_data_bytes(&data));
            Ok(HostIntegerTensorOwned {
                data,
                shape: h.shape().to_vec(),
            })
        })
    }

    fn acquire_live(
        &self,
        wire: &runmat_accelerate_api::allocation::GpuTensorWireDescriptor,
    ) -> Result<GpuTensorHandle, runmat_accelerate_api::allocation::AllocationAcquisitionError>
    {
        if wire.allocation.device_id() != self.device_id {
            return Err(runmat_accelerate_api::allocation::AllocationAcquisitionError::WrongOwner);
        }
        numeric_registry().acquire(wire)
    }

    fn device_info(&self) -> String {
        "in-process provider (host registry)".to_string()
    }

    fn device_info_struct(&self) -> runmat_accelerate_api::ApiDeviceInfo {
        runmat_accelerate_api::ApiDeviceInfo {
            device_id: self.device_id,
            name: "InProcess".into(),
            vendor: "RunMat".to_string(),
            memory_bytes: None,
            backend: Some("inprocess".to_string()),
        }
    }

    fn ndgrid(&self, request: &ProviderNdgridRequest<'_>) -> Result<ProviderNdgridResult> {
        ensure!(request.output_count > 0, "ndgrid: missing outputs");
        ensure!(
            request.output_count <= request.axes.len(),
            "ndgrid: too many outputs for axes"
        );
        ensure!(!request.output_shape.is_empty(), "ndgrid: missing shape");
        ensure!(
            request.output_count <= request.output_shape.len(),
            "ndgrid: output rank does not cover requested axes"
        );

        let total = request
            .output_shape
            .iter()
            .copied()
            .try_fold(1usize, |acc, extent| acc.checked_mul(extent))
            .ok_or_else(|| anyhow!("ndgrid: tensor size exceeds provider limits"))?;
        let strides = compute_strides(request.output_shape);
        let axis_data = {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .unwrap_or_else(|error| error.into_inner());
            let mut axes = Vec::with_capacity(request.output_count);
            for (dim, axis) in request.axes.iter().take(request.output_count).enumerate() {
                let data = guard
                    .get(axis.handle)
                    .cloned()
                    .ok_or_else(|| anyhow!("ndgrid: unknown buffer {}", axis.handle.buffer_id()))?;
                if axis.handle.physical().storage() == GpuTensorStorage::ComplexInterleaved {
                    return Err(runmat_accelerate_api::unsupported_provider_operation(
                        "ndgrid: complex axes are not supported",
                    ));
                }
                let data_len = match &data {
                    InProcessNumericData::F64(values) => values.len(),
                    InProcessNumericData::F32(values) => values.len(),
                    InProcessNumericData::Integer(_) => {
                        return Err(runmat_accelerate_api::unsupported_provider_operation(
                            "ndgrid: integer axes require typed host fallback",
                        ));
                    }
                };
                let expected = request.output_shape.get(dim).copied().unwrap_or(1);
                ensure!(
                    data_len == expected,
                    "ndgrid: axis {} length {} does not match output extent {}",
                    dim + 1,
                    data_len,
                    expected
                );
                axes.push(data);
            }
            axes
        };

        let mut outputs = Vec::with_capacity(request.output_count);
        for dim in 0..request.output_count {
            let axis = &axis_data[dim];
            let stride = strides[dim];
            let extent = request.output_shape[dim];
            let coordinate = |linear_idx: usize| {
                if extent == 0 {
                    0
                } else {
                    (linear_idx / stride) % extent
                }
            };
            let payload = match axis {
                InProcessNumericData::F64(axis) => {
                    let mut out = Vec::with_capacity(total);
                    for linear_idx in 0..total {
                        out.push(axis.get(coordinate(linear_idx)).copied().unwrap_or(0.0));
                    }
                    InProcessNumericData::F64(out)
                }
                InProcessNumericData::F32(axis) => {
                    let mut out = Vec::with_capacity(total);
                    for linear_idx in 0..total {
                        out.push(axis.get(coordinate(linear_idx)).copied().unwrap_or(0.0));
                    }
                    InProcessNumericData::F32(out)
                }
                InProcessNumericData::Integer(_) => unreachable!("filtered above"),
            };
            let handle = self.allocate_produced(
                payload,
                request.output_shape.to_vec(),
                GpuTensorStorage::Real,
                runmat_accelerate_api::handle_is_logical(request.axes[dim].handle),
            )?;
            outputs.push(handle);
        }

        Ok(ProviderNdgridResult { outputs })
    }

    fn black_scholes_price(
        &self,
        request: &ProviderBlackScholesPriceRequest<'_>,
    ) -> Result<ProviderBlackScholesPriceResult> {
        ensure!(
            request.inputs.len() == 6,
            "black_scholes_price: expected six inputs"
        );
        let expected_len = request
            .output_shape
            .iter()
            .copied()
            .try_fold(1usize, |acc, extent| acc.checked_mul(extent))
            .ok_or_else(|| anyhow!("black_scholes_price: output size exceeds provider limits"))?;
        ensure!(
            expected_len == request.len,
            "black_scholes_price: output length does not match shape"
        );

        {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .map_err(|_| anyhow!("black_scholes_price: allocation owner is poisoned"))?;
            for input in request.inputs {
                ensure!(
                    guard.get(input.handle).is_some(),
                    "black_scholes_price: unknown buffer"
                );
            }
            if request.inputs.iter().any(|input| {
                input.handle.physical().storage() != GpuTensorStorage::Real
                    || input.handle.physical().element_type() != NumericElementType::F64
            }) {
                return Err(runmat_accelerate_api::unsupported_provider_operation(
                    "black_scholes_price: kernel requires real F64 storage",
                ));
            }
        }
        let input_data = {
            let guard = registry(self.device_id)
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let mut inputs = Vec::with_capacity(request.inputs.len());
            for (idx, input) in request.inputs.iter().enumerate() {
                ensure!(
                    runmat_accelerate_api::handle_storage(input.handle)
                        != GpuTensorStorage::ComplexInterleaved,
                    "black_scholes_price: complex input {} is not supported",
                    idx + 1
                );
                let data = guard.get(input.handle).cloned().ok_or_else(|| {
                    anyhow!(
                        "black_scholes_price: unknown buffer {}",
                        input.handle.buffer_id()
                    )
                })?;
                ensure!(
                    data.len() == product(input.shape),
                    "black_scholes_price: input {} shape does not match buffer length",
                    idx + 1
                );
                inputs.push(data);
            }
            inputs
        };

        let mut call = Vec::with_capacity(request.len);
        let mut put = Vec::with_capacity(request.len);
        for linear_idx in 0..request.len {
            let price = input_data[0][provider_broadcast_index(linear_idx, request, 0)?];
            let strike = input_data[1][provider_broadcast_index(linear_idx, request, 1)?];
            let rate = input_data[2][provider_broadcast_index(linear_idx, request, 2)?];
            let time = input_data[3][provider_broadcast_index(linear_idx, request, 3)?];
            let volatility = input_data[4][provider_broadcast_index(linear_idx, request, 4)?];
            let yield_rate = input_data[5][provider_broadcast_index(linear_idx, request, 5)?];
            let priced = provider_black_scholes_price_pair(
                price, strike, rate, time, volatility, yield_rate,
            );
            call.push(priced.0);
            put.push(priced.1);
        }

        Ok(ProviderBlackScholesPriceResult {
            call: self.allocate_tensor(call, request.output_shape.to_vec())?,
            put: self.allocate_tensor(put, request.output_shape.to_vec())?,
        })
    }

    fn adam_update(
        &self,
        request: &ProviderAdamUpdateRequest<'_>,
    ) -> Result<ProviderAdamUpdateResult> {
        // The optimizer below reads the legacy F64 registry and allocates F64
        // results. Native single inputs live in a separate typed registry; let
        // the runtime use its precision-preserving host path for that class.
        if [
            Some(request.parameters),
            Some(request.gradient),
            request.average_grad,
            request.average_sq_grad,
        ]
        .into_iter()
        .flatten()
        .any(|handle| {
            runmat_accelerate_api::handle_precision(handle) != Some(ProviderPrecision::F64)
        }) {
            return Err(runmat_accelerate_api::unsupported_provider_operation(
                "adam_update requires native double storage",
            ));
        }
        let parameters_entry_shape = request.parameters.shape().to_vec();
        let parameter_len = product(&parameters_entry_shape);
        ensure!(
            parameter_len > 0,
            "adam_update: parameters must not be empty"
        );
        ensure!(
            runmat_accelerate_api::handle_storage(request.parameters)
                != GpuTensorStorage::ComplexInterleaved
                && runmat_accelerate_api::handle_storage(request.gradient)
                    != GpuTensorStorage::ComplexInterleaved
                && request.average_grad.is_none_or(|handle| {
                    runmat_accelerate_api::handle_storage(handle)
                        != GpuTensorStorage::ComplexInterleaved
                })
                && request.average_sq_grad.is_none_or(|handle| {
                    runmat_accelerate_api::handle_storage(handle)
                        != GpuTensorStorage::ComplexInterleaved
                }),
            "adam_update: complex optimizer tensors are not supported"
        );

        let (parameters, gradient, average_grad, average_sq_grad) = {
            let guard = registry(self.device_id)
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let parameters = guard
                .get(request.parameters)
                .cloned()
                .ok_or_else(|| anyhow!("adam_update: unknown parameters buffer"))?;
            let gradient = guard
                .get(request.gradient)
                .cloned()
                .ok_or_else(|| anyhow!("adam_update: unknown gradient buffer"))?;
            let average_grad = match request.average_grad {
                Some(handle) => guard
                    .get(handle)
                    .cloned()
                    .ok_or_else(|| anyhow!("adam_update: unknown averageGrad buffer"))?,
                None => vec![0.0; parameter_len],
            };
            let average_sq_grad = match request.average_sq_grad {
                Some(handle) => guard
                    .get(handle)
                    .cloned()
                    .ok_or_else(|| anyhow!("adam_update: unknown averageSqGrad buffer"))?,
                None => vec![0.0; parameter_len],
            };
            (parameters, gradient, average_grad, average_sq_grad)
        };

        ensure!(
            parameters.len() == parameter_len,
            "adam_update: parameter shape does not match buffer length"
        );
        ensure!(
            request.gradient.shape() == parameters_entry_shape
                && request
                    .average_grad
                    .is_none_or(|handle| handle.shape() == parameters_entry_shape)
                && request
                    .average_sq_grad
                    .is_none_or(|handle| handle.shape() == parameters_entry_shape),
            "adam_update: optimizer tensors must match parameter shape"
        );

        let (parameters, average_grad, average_sq_grad) = provider_adam_update_values(
            &parameters,
            &gradient,
            &average_grad,
            &average_sq_grad,
            ProviderAdamUpdateScalars {
                iteration: request.iteration,
                learn_rate: request.learn_rate,
                gradient_decay_factor: request.gradient_decay_factor,
                squared_gradient_decay_factor: request.squared_gradient_decay_factor,
                epsilon: request.epsilon,
            },
        )?;

        Ok(ProviderAdamUpdateResult {
            parameters: self.allocate_tensor(parameters, parameters_entry_shape.clone())?,
            average_grad: self.allocate_tensor(average_grad, parameters_entry_shape.clone())?,
            average_sq_grad: self.allocate_tensor(average_sq_grad, parameters_entry_shape)?,
        })
    }

    fn crossentropy_terms(
        &self,
        request: &ProviderCrossentropyRequest<'_>,
    ) -> Result<ProviderCrossentropyResult> {
        let shape = request.predictions.shape().to_vec();
        let len = product(&shape);
        ensure!(len > 0, "crossentropy_terms: predictions must not be empty");
        ensure!(
            request.targets.shape() == shape,
            "crossentropy_terms: targets must match prediction shape"
        );
        ensure!(
            request.weights.is_none_or(|handle| handle.shape() == shape)
                && request.mask.is_none_or(|handle| handle.shape() == shape),
            "crossentropy_terms: weights and mask must match prediction shape"
        );
        ensure!(
            runmat_accelerate_api::handle_storage(request.predictions)
                != GpuTensorStorage::ComplexInterleaved
                && runmat_accelerate_api::handle_storage(request.targets)
                    != GpuTensorStorage::ComplexInterleaved
                && request.weights.is_none_or(|handle| {
                    runmat_accelerate_api::handle_storage(handle)
                        != GpuTensorStorage::ComplexInterleaved
                })
                && request.mask.is_none_or(|handle| {
                    runmat_accelerate_api::handle_storage(handle)
                        != GpuTensorStorage::ComplexInterleaved
                }),
            "crossentropy_terms: complex inputs are not supported"
        );

        let precision = runmat_accelerate_api::handle_precision(request.predictions)
            .ok_or_else(|| anyhow!("crossentropy_terms: floating predictions required"))?;
        ensure!(
            [Some(request.targets), request.weights, request.mask]
                .into_iter()
                .flatten()
                .all(|handle| runmat_accelerate_api::handle_precision(handle) == Some(precision)),
            "crossentropy_terms: operands must share floating precision"
        );
        let (predictions, targets, weights, mask) = {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .map_err(|_| anyhow!("crossentropy_terms: allocation owner is poisoned"))?;
            let read = |handle: &GpuTensorHandle| -> Result<Vec<f64>> {
                match guard.get(handle) {
                    Some(InProcessNumericData::F64(values)) => Ok(values.clone()),
                    Some(InProcessNumericData::F32(values)) => {
                        Ok(values.iter().copied().map(f64::from).collect())
                    }
                    Some(InProcessNumericData::Integer(_)) => Err(anyhow!(
                        "crossentropy_terms: integer storage is unsupported"
                    )),
                    None => Err(anyhow!(
                        "crossentropy_terms: input is not a live owned allocation"
                    )),
                }
            };
            (
                read(request.predictions)?,
                read(request.targets)?,
                request.weights.map(&read).transpose()?,
                request.mask.map(&read).transpose()?,
            )
        };
        ensure!(
            predictions.len() == len
                && targets.len() == len
                && weights.as_ref().is_none_or(|data| data.len() == len)
                && mask.as_ref().is_none_or(|data| data.len() == len),
            "crossentropy_terms: tensor shapes do not match buffer lengths"
        );

        let losses = provider_crossentropy_terms(
            &predictions,
            &targets,
            weights.as_deref(),
            mask.as_deref(),
            request.mode,
        )?;
        let data = match precision {
            ProviderPrecision::F32 => {
                InProcessNumericData::F32(losses.into_iter().map(|value| value as f32).collect())
            }
            ProviderPrecision::F64 => InProcessNumericData::F64(losses),
        };
        Ok(ProviderCrossentropyResult {
            losses: self.allocate_numeric_data(data, shape, GpuTensorStorage::Real)?,
        })
    }

    fn telemetry_snapshot(&self) -> runmat_accelerate_api::ProviderTelemetry {
        self.telemetry.snapshot(0, 0, 0, 0, None)
    }

    fn reset_telemetry(&self) {
        self.telemetry.reset();
    }

    fn sort_rows<'a>(
        &'a self,
        handle: &'a GpuTensorHandle,
        columns: &'a [SortRowsColumnSpec],
        comparison: SortComparison,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, Option<SortResult>> {
        let pending = async move {
            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard
                    .get(handle)
                    .cloned()
                    .ok_or_else(|| anyhow!("sortrows: unknown buffer {}", handle.buffer_id()))?
            };
            let SortRowsHostOutputs {
                values,
                indices,
                indices_shape,
            } = sort_rows_host(&data, handle.shape(), columns, comparison)?;
            Ok(SortResult {
                values: HostTensorOwned {
                    data: values,
                    shape: handle.shape().to_vec(),
                    storage: GpuTensorStorage::Real,
                },
                indices: HostTensorOwned {
                    data: indices,
                    shape: indices_shape,
                    storage: GpuTensorStorage::Real,
                },
            })
        };
        Box::pin(async move {
            pending.await.map(Some).map_err(
                |cause: runmat_accelerate_api::ProviderExecutionError| {
                    cause.with_unproven_effects()
                },
            )
        })
    }

    fn polyder_single<'a>(
        &'a self,
        polynomial: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            {
                let guard = numeric_registry()
                    .lock_for(self.device_id)
                    .map_err(|_| anyhow!("polyder_single: allocation owner is poisoned"))?;
                {
                    let input = polynomial;
                    ensure!(guard.get(input).is_some(), "polyder_single: unknown buffer");
                }
                if [polynomial].iter().any(|input| {
                    input.physical().element_type() != NumericElementType::F64
                        || input.physical().storage() != GpuTensorStorage::Real
                }) {
                    return Err(runmat_accelerate_api::unsupported_provider_operation(
                        "polyder_single: kernel cannot consume this physical storage",
                    ));
                }
            }

            let (coeffs, orientation) = self.load_polynomial(polynomial)?;
            let raw = poly_raw_derivative(&coeffs);
            let trimmed = poly_trim_slice(&raw);
            self.allocate_polynomial(trimmed, orientation)
        })
    }

    fn polyder_product<'a>(
        &'a self,
        p: &'a GpuTensorHandle,
        q: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            {
                let guard = numeric_registry()
                    .lock_for(self.device_id)
                    .map_err(|_| anyhow!("polyder_product: allocation owner is poisoned"))?;
                for input in [p, q] {
                    ensure!(
                        guard.get(input).is_some(),
                        "polyder_product: unknown buffer"
                    );
                }
                if [p, q].iter().any(|input| {
                    input.physical().element_type() != NumericElementType::F64
                        || input.physical().storage() != GpuTensorStorage::Real
                }) {
                    return Err(runmat_accelerate_api::unsupported_provider_operation(
                        "polyder_product: kernel cannot consume this physical storage",
                    ));
                }
            }

            let (p_coeffs, orientation) = self.load_polynomial(p)?;
            let (q_coeffs, _) = self.load_polynomial(q)?;
            let dp = poly_raw_derivative(&p_coeffs);
            let dq = poly_raw_derivative(&q_coeffs);
            let term1 = poly_convolve_real(&dp, &q_coeffs);
            let term2 = poly_convolve_real(&p_coeffs, &dq);
            let sum = poly_add_real(&term1, &term2);
            let trimmed = poly_trim_slice(&sum);
            self.allocate_polynomial(trimmed, orientation)
        })
    }

    fn polyder_quotient<'a>(
        &'a self,
        u: &'a GpuTensorHandle,
        v: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, ProviderPolyderQuotient> {
        Box::pin(async move {
            {
                let guard = numeric_registry()
                    .lock_for(self.device_id)
                    .map_err(|_| anyhow!("polyder_quotient: allocation owner is poisoned"))?;
                for input in [u, v] {
                    ensure!(
                        guard.get(input).is_some(),
                        "polyder_quotient: unknown buffer"
                    );
                }
                if [u, v].iter().any(|input| {
                    input.physical().element_type() != NumericElementType::F64
                        || input.physical().storage() != GpuTensorStorage::Real
                }) {
                    return Err(runmat_accelerate_api::unsupported_provider_operation(
                        "polyder_quotient: kernel cannot consume this physical storage",
                    ));
                }
            }

            let (u_coeffs, orientation_u) = self.load_polynomial(u)?;
            let (v_coeffs, orientation_v) = self.load_polynomial(v)?;
            let du = poly_raw_derivative(&u_coeffs);
            let dv = poly_raw_derivative(&v_coeffs);
            let term1 = poly_convolve_real(&du, &v_coeffs);
            let term2 = poly_convolve_real(&u_coeffs, &dv);
            let numerator_vec = poly_trim_slice(&poly_sub_real(&term1, &term2));
            let denominator_vec = poly_trim_slice(&poly_convolve_real(&v_coeffs, &v_coeffs));
            let numerator = self.allocate_polynomial(numerator_vec, orientation_u)?;
            let denominator = self.allocate_polynomial(denominator_vec, orientation_v)?;
            Ok(ProviderPolyderQuotient {
                numerator,
                denominator,
            })
        })
    }

    fn polyint(&self, polynomial: &GpuTensorHandle, constant: f64) -> Result<GpuTensorHandle> {
        {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .map_err(|_| anyhow!("polyint: allocation owner is poisoned"))?;
            {
                let input = polynomial;
                ensure!(guard.get(input).is_some(), "polyint: unknown buffer");
            }
            if [polynomial]
                .iter()
                .any(|input| input.physical().element_type() != NumericElementType::F64)
            {
                return Err(runmat_accelerate_api::unsupported_provider_operation(
                    "polyint: kernel cannot consume this physical storage",
                ));
            }
        }

        let orientation = poly_orientation_from_shape(polynomial.shape())?;
        let coeffs = {
            let guard = registry(self.device_id).lock().unwrap();
            guard.get(polynomial).cloned().ok_or_else(|| {
                anyhow!("polyint: unknown tensor handle {}", polynomial.buffer_id())
            })?
        };
        let storage = runmat_accelerate_api::handle_storage(polynomial);
        match storage {
            GpuTensorStorage::Real => {
                let integrated = poly_integral_real(&coeffs, constant);
                self.allocate_polynomial(integrated, orientation)
            }
            GpuTensorStorage::ComplexInterleaved => {
                let integrated = poly_integral_complex_interleaved(&coeffs, constant)?;
                let logical_len = integrated.len() / 2;
                let shape = match orientation {
                    PolyOrientation::Row => vec![1, logical_len],
                    PolyOrientation::Column => vec![logical_len, 1],
                    PolyOrientation::Scalar => vec![1, logical_len],
                };
                self.allocate_tensor_with_storage(
                    integrated,
                    shape,
                    GpuTensorStorage::ComplexInterleaved,
                )
            }
        }
    }

    fn diag_from_vector(&self, vector: &GpuTensorHandle, offset: isize) -> Result<GpuTensorHandle> {
        ensure_diag_shape("diag", vector.shape())?;

        let (rows, cols) = rows_cols(vector.shape());
        ensure!(
            is_vector_like(rows, cols, vector.shape().len()),
            "diag: input must be a vector"
        );

        let len = {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .unwrap_or_else(|error| error.into_inner());
            guard
                .get(vector)
                .map(InProcessNumericData::len)
                .ok_or_else(|| anyhow!("diag: unknown buffer {}", vector.buffer_id()))?
        };
        if runmat_accelerate_api::handle_storage(vector) != GpuTensorStorage::Real {
            return Err(runmat_accelerate_api::unsupported_provider_operation(
                "diag: complex input is not supported by this provider hook",
            ));
        }
        let (size, _) = diag_matrix_size(len, offset)?;
        self.diag_from_vector_sized(vector, offset, size, size)
    }

    fn diag_from_vector_sized(
        &self,
        vector: &GpuTensorHandle,
        offset: isize,
        out_rows: usize,
        out_cols: usize,
    ) -> Result<GpuTensorHandle> {
        ensure_diag_shape("diag", vector.shape())?;

        let (rows, cols) = rows_cols(vector.shape());
        ensure!(
            is_vector_like(rows, cols, vector.shape().len()),
            "diag: input must be a vector"
        );

        let data = {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .unwrap_or_else(|error| error.into_inner());
            guard
                .get(vector)
                .cloned()
                .ok_or_else(|| anyhow!("diag: unknown buffer {}", vector.buffer_id()))?
        };
        if runmat_accelerate_api::handle_storage(vector) != GpuTensorStorage::Real {
            return Err(runmat_accelerate_api::unsupported_provider_operation(
                "diag: complex input is not supported by this provider hook",
            ));
        }
        let output = diagonalize_numeric_data(&data, offset, out_rows, out_cols)?;
        self.allocate_produced(
            output,
            vec![out_rows, out_cols],
            GpuTensorStorage::Real,
            vector.view().is_logical(),
        )
    }

    fn diag_extract(&self, matrix: &GpuTensorHandle, offset: isize) -> Result<GpuTensorHandle> {
        ensure_diag_shape("diag", matrix.shape())?;

        let (rows, cols) = rows_cols(matrix.shape());
        ensure!(
            !is_vector_like(rows, cols, matrix.shape().len()),
            "diag: matrix input required"
        );
        let diag_len = diagonal_length(rows, cols, offset);
        let data = {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .unwrap_or_else(|error| error.into_inner());
            guard
                .get(matrix)
                .cloned()
                .ok_or_else(|| anyhow!("diag: unknown buffer {}", matrix.buffer_id()))?
        };
        if runmat_accelerate_api::handle_storage(matrix) != GpuTensorStorage::Real {
            return Err(runmat_accelerate_api::unsupported_provider_operation(
                "diag: complex input is not supported by this provider hook",
            ));
        }
        let output = extract_numeric_diagonal(&data, rows, offset, diag_len)?;
        self.allocate_produced(
            output,
            vec![diag_len, 1],
            GpuTensorStorage::Real,
            matrix.view().is_logical(),
        )
    }

    fn tril<'a>(
        &'a self,
        handle: &'a GpuTensorHandle,
        offset: isize,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            if runmat_accelerate_api::handle_storage(handle) != GpuTensorStorage::Real
                || runmat_accelerate_api::handle_integer_type(handle).is_some()
                || runmat_accelerate_api::handle_is_logical(handle)
            {
                return Err(runmat_accelerate_api::ProviderExecutionError::from(
                    runmat_accelerate_api::unsupported_provider_operation(
                        "tril: provider kernel requires real floating storage",
                    ),
                ));
            }
            let data = {
                let guard = numeric_registry()
                    .lock_for(self.device_id)
                    .map_err(|_| anyhow!("tril: allocation owner is poisoned"))
                    .map_err(runmat_accelerate_api::ProviderExecutionError::from)?;
                guard
                    .get(handle)
                    .cloned()
                    .ok_or_else(|| anyhow!("tril: unknown tensor handle {}", handle.buffer_id()))
                    .map_err(runmat_accelerate_api::ProviderExecutionError::from)?
            };
            let masked = triangular_numeric_data(
                "tril",
                data,
                handle.shape(),
                offset,
                TriangularPart::Lower,
            )
            .map_err(runmat_accelerate_api::ProviderExecutionError::from)?;
            let allocated = std::cell::Cell::new(false);
            self.allocate_produced_observed(
                masked,
                handle.shape().to_vec(),
                GpuTensorStorage::Real,
                false,
                Some(&allocated),
            )
            .map_err(|error| {
                let error = runmat_accelerate_api::ProviderExecutionError::from(error);
                if allocated.get() {
                    error.after_effect()
                } else {
                    error
                }
            })
        })
    }

    fn triu<'a>(
        &'a self,
        handle: &'a GpuTensorHandle,
        offset: isize,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            if runmat_accelerate_api::handle_storage(handle) != GpuTensorStorage::Real
                || runmat_accelerate_api::handle_integer_type(handle).is_some()
                || runmat_accelerate_api::handle_is_logical(handle)
            {
                return Err(runmat_accelerate_api::ProviderExecutionError::from(
                    runmat_accelerate_api::unsupported_provider_operation(
                        "triu: provider kernel requires real floating storage",
                    ),
                ));
            }
            let data = {
                let guard = numeric_registry()
                    .lock_for(self.device_id)
                    .map_err(|_| anyhow!("triu: allocation owner is poisoned"))
                    .map_err(runmat_accelerate_api::ProviderExecutionError::from)?;
                guard
                    .get(handle)
                    .cloned()
                    .ok_or_else(|| anyhow!("triu: unknown tensor handle {}", handle.buffer_id()))
                    .map_err(runmat_accelerate_api::ProviderExecutionError::from)?
            };
            let masked = triangular_numeric_data(
                "triu",
                data,
                handle.shape(),
                offset,
                TriangularPart::Upper,
            )
            .map_err(runmat_accelerate_api::ProviderExecutionError::from)?;
            let allocated = std::cell::Cell::new(false);
            self.allocate_produced_observed(
                masked,
                handle.shape().to_vec(),
                GpuTensorStorage::Real,
                false,
                Some(&allocated),
            )
            .map_err(|error| {
                let error = runmat_accelerate_api::ProviderExecutionError::from(error);
                if allocated.get() {
                    error.after_effect()
                } else {
                    error
                }
            })
        })
    }

    fn issymmetric(
        &self,
        matrix: &GpuTensorHandle,
        kind: ProviderSymmetryKind,
        tolerance: f64,
    ) -> Result<bool> {
        {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .map_err(|_| anyhow!("issymmetric: allocation owner is poisoned"))?;
            ensure!(guard.get(matrix).is_some(), "issymmetric: unknown buffer");
            if matrix.physical().element_type() != NumericElementType::F64
                || matrix.physical().storage() != GpuTensorStorage::Real
            {
                return Err(runmat_accelerate_api::unsupported_provider_operation(
                    "issymmetric: real F64 kernel cannot consume this physical storage",
                ));
            }
        }

        let data = {
            let guard = registry(self.device_id).lock().unwrap();
            guard.get(matrix).cloned().ok_or_else(|| {
                anyhow!("issymmetric: unknown tensor handle {}", matrix.buffer_id())
            })?
        };
        let skew = matches!(kind, ProviderSymmetryKind::Skew);
        issymmetric_host_real_data(matrix.shape(), &data, skew, tolerance).map_err(|e| anyhow!(e))
    }

    fn ishermitian<'a>(
        &'a self,
        matrix: &'a GpuTensorHandle,
        kind: ProviderHermitianKind,
        tolerance: f64,
    ) -> AccelProviderFuture<'a, bool> {
        Box::pin(async move {
            {
                let guard = numeric_registry()
                    .lock_for(self.device_id)
                    .map_err(|_| anyhow!("ishermitian: allocation owner is poisoned"))?;
                ensure!(guard.get(matrix).is_some(), "ishermitian: unknown buffer");
                if matrix.physical().element_type() != NumericElementType::F64
                    || matrix.physical().storage() != GpuTensorStorage::Real
                {
                    return Err(runmat_accelerate_api::unsupported_provider_operation(
                        "ishermitian: real F64 kernel cannot consume this physical storage",
                    ));
                }
            }

            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard.get(matrix).cloned().ok_or_else(|| {
                    anyhow!("ishermitian: unknown tensor handle {}", matrix.buffer_id())
                })?
            };
            let skew = matches!(kind, ProviderHermitianKind::Skew);
            ishermitian_host_real_data(matrix.shape(), &data, skew, tolerance)
                .map_err(|e| anyhow!(e))
        })
    }

    fn bandwidth(&self, matrix: &GpuTensorHandle) -> Result<ProviderBandwidth> {
        {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .map_err(|_| anyhow!("bandwidth: allocation owner is poisoned"))?;
            ensure!(guard.get(matrix).is_some(), "bandwidth: unknown buffer");
            if matrix.physical().element_type() != NumericElementType::F64
                || matrix.physical().storage() != GpuTensorStorage::Real
            {
                return Err(runmat_accelerate_api::unsupported_provider_operation(
                    "bandwidth: real F64 kernel cannot consume this physical storage",
                ));
            }
        }

        let data = {
            let guard = registry(self.device_id).lock().unwrap();
            guard
                .get(matrix)
                .cloned()
                .ok_or_else(|| anyhow!("bandwidth: unknown tensor handle {}", matrix.buffer_id()))?
        };
        let (lower, upper) =
            bandwidth_host_real_data(matrix.shape(), &data).map_err(|e| anyhow!(e))?;
        Ok(ProviderBandwidth {
            lower: lower as u32,
            upper: upper as u32,
        })
    }

    fn sym_rcm<'a>(&'a self, matrix: &'a GpuTensorHandle) -> AccelProviderFuture<'a, Vec<usize>> {
        Box::pin(async move {
            {
                let guard = numeric_registry()
                    .lock_for(self.device_id)
                    .map_err(|_| anyhow!("sym_rcm: allocation owner is poisoned"))?;
                ensure!(guard.get(matrix).is_some(), "sym_rcm: unknown buffer");
                if matrix.physical().element_type() != NumericElementType::F64
                    || matrix.physical().storage() != GpuTensorStorage::Real
                {
                    return Err(runmat_accelerate_api::unsupported_provider_operation(
                        "sym_rcm: real F64 kernel cannot consume this physical storage",
                    ));
                }
            }

            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard.get(matrix).cloned().ok_or_else(|| {
                    anyhow!("symrcm: unknown tensor handle {}", matrix.buffer_id())
                })?
            };
            symrcm_host_real_data(matrix.shape(), &data).map_err(|e| anyhow!(e))
        })
    }

    fn read_scalar(&self, h: &GpuTensorHandle, linear_index: usize) -> Result<f64> {
        let guard = registry(self.device_id)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let buf = guard
            .get(h)
            .ok_or_else(|| anyhow!("read_scalar: unknown buffer {}", h.buffer_id()))?;
        if linear_index >= buf.len() {
            return Err(anyhow!(
                "read_scalar: index {} out of bounds (len {})",
                linear_index + 1,
                buf.len()
            ));
        }
        Ok(buf[linear_index])
    }

    fn zeros(&self, shape: &[usize]) -> Result<GpuTensorHandle> {
        let len: usize = shape.iter().copied().product();
        self.allocate_tensor(vec![0.0; len], shape.to_vec())
    }

    fn zeros_with_storage(
        &self,
        shape: &[usize],
        storage: GpuTensorStorage,
    ) -> Result<GpuTensorHandle> {
        let logical_len: usize = shape.iter().copied().product();
        let lane_factor = match storage {
            GpuTensorStorage::Real => 1usize,
            GpuTensorStorage::ComplexInterleaved => 2usize,
        };
        let raw_len = logical_len
            .checked_mul(lane_factor)
            .ok_or_else(|| anyhow!("zeros_with_storage: tensor size overflow"))?;
        self.allocate_tensor_with_storage(vec![0.0; raw_len], shape.to_vec(), storage)
    }

    fn zeros_like(
        &self,
        prototype: &GpuTensorHandle,
        shape: &[usize],
    ) -> runmat_accelerate_api::ProviderExecutionResult<Option<GpuTensorHandle>> {
        self.zeros_like_constructor(prototype, shape)
    }

    fn logical_fill(
        &self,
        shape: &[usize],
        value: bool,
    ) -> runmat_accelerate_api::ProviderExecutionResult<Option<GpuTensorHandle>> {
        self.logical_fill_constructor(shape, value)
    }

    fn fill(
        &self,
        shape: &[usize],
        value: f64,
    ) -> runmat_accelerate_api::ProviderExecutionResult<Option<GpuTensorHandle>> {
        self.fill_constructor(shape, value)
    }

    fn fill_like(
        &self,
        prototype: &GpuTensorHandle,
        value: f64,
    ) -> runmat_accelerate_api::ProviderExecutionResult<Option<GpuTensorHandle>> {
        self.fill_like_constructor(prototype, value)
    }

    fn zeros_integer_like(
        &self,
        prototype: &GpuTensorHandle,
        shape: &[usize],
    ) -> Result<GpuTensorHandle> {
        let element_type =
            runmat_accelerate_api::handle_integer_type(prototype).ok_or_else(|| {
                anyhow!("zeros_integer_like requires a native integer gpuArray prototype")
            })?;
        let len = shape.iter().try_fold(1usize, |total, &dim| {
            total
                .checked_mul(dim)
                .ok_or_else(|| anyhow!("zeros_integer_like: tensor size overflow"))
        })?;
        let data = match element_type {
            IntegerElementType::I8 => HostIntegerDataOwned::I8(vec![0; len]),
            IntegerElementType::I16 => HostIntegerDataOwned::I16(vec![0; len]),
            IntegerElementType::I32 => HostIntegerDataOwned::I32(vec![0; len]),
            IntegerElementType::I64 => HostIntegerDataOwned::I64(vec![0; len]),
            IntegerElementType::U8 => HostIntegerDataOwned::U8(vec![0; len]),
            IntegerElementType::U16 => HostIntegerDataOwned::U16(vec![0; len]),
            IntegerElementType::U32 => HostIntegerDataOwned::U32(vec![0; len]),
            IntegerElementType::U64 => HostIntegerDataOwned::U64(vec![0; len]),
        };
        self.allocate_integer_tensor(data, shape.to_vec())
    }

    fn ones(
        &self,
        shape: &[usize],
    ) -> runmat_accelerate_api::ProviderExecutionResult<Option<GpuTensorHandle>> {
        self.ones_constructor(shape)
    }

    fn ones_like(
        &self,
        prototype: &GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionResult<Option<GpuTensorHandle>> {
        self.fill_like(prototype, 1.0)
    }

    fn eye(&self, shape: &[usize]) -> Result<GpuTensorHandle> {
        let shape = normalize_shape(shape);
        let data = identity_data(&shape);
        self.allocate_tensor_with_storage(data, shape, GpuTensorStorage::Real)
    }

    fn eye_like(&self, prototype: &GpuTensorHandle) -> Result<GpuTensorHandle> {
        self.eye(prototype.shape())
    }

    fn linspace(&self, start: f64, stop: f64, count: usize) -> Result<GpuTensorHandle> {
        let data = if count == 0 {
            Vec::new()
        } else if count == 1 {
            vec![stop]
        } else {
            let step = (stop - start) / ((count - 1) as f64);
            let mut seq = Vec::with_capacity(count);
            for idx in 0..count {
                seq.push(start + (idx as f64) * step);
            }
            if let Some(last) = seq.last_mut() {
                *last = stop;
            }
            seq
        };

        self.allocate_tensor(data, vec![1, count])
    }

    fn sequence(
        &self,
        request: &runmat_accelerate_api::ProviderSequenceRequest,
    ) -> runmat_accelerate_api::ProviderExecutionResult<Option<GpuTensorHandle>> {
        self.sequence_constructor(request)
    }

    fn propose_gpu_random(
        &self,
        request: &runmat_accelerate_api::random::GpuRandomRequest<'_>,
    ) -> runmat_accelerate_api::ProviderExecutionResult<
        Option<runmat_accelerate_api::random::GpuRandomPhysicalProposal>,
    > {
        Ok(self.propose_child_random(request))
    }

    fn execute_gpu_random(
        &self,
        request: &runmat_accelerate_api::random::GpuRandomRequest<'_>,
        metadata: Option<&dyn runmat_execution::resource::ProviderHostMetadataAdmission>,
    ) -> runmat_accelerate_api::ProviderExecutionResult<GpuTensorHandle> {
        self.execute_child_random(request, metadata)
    }

    fn propose_gpu_integer(
        &self,
        request: &runmat_accelerate_api::random::GpuIntegerRequest<'_>,
    ) -> runmat_accelerate_api::ProviderExecutionResult<
        Option<runmat_accelerate_api::random::GpuRandomPhysicalProposal>,
    > {
        Ok(self.propose_child_integer(request))
    }

    fn execute_gpu_integer(
        &self,
        request: &runmat_accelerate_api::random::GpuIntegerRequest<'_>,
        metadata: Option<&dyn runmat_execution::resource::ProviderHostMetadataAdmission>,
    ) -> runmat_accelerate_api::ProviderExecutionResult<GpuTensorHandle> {
        self.execute_child_integer(request, metadata)
    }

    fn random_uniform(&self, shape: &[usize]) -> Result<GpuTensorHandle> {
        let len: usize = shape.iter().copied().product();
        let mut data = vec![0.0; len];
        {
            let mut guard = rng_state().lock().unwrap_or_else(|e| e.into_inner());
            for slot in &mut data {
                *slot = next_uniform(&mut guard);
            }
        }

        self.allocate_tensor_with_storage(data, shape.to_vec(), GpuTensorStorage::Real)
    }

    fn random_normal(&self, shape: &[usize]) -> Result<GpuTensorHandle> {
        let len: usize = shape.iter().copied().product();
        let mut data = Vec::with_capacity(len);
        if len > 0 {
            let mut guard = rng_state().lock().unwrap_or_else(|e| e.into_inner());
            while data.len() < len {
                let (z0, z1) = next_normal_pair(&mut guard);
                data.push(z0);
                if data.len() < len {
                    data.push(z1);
                }
            }
        }

        self.allocate_tensor_with_storage(data, shape.to_vec(), GpuTensorStorage::Real)
    }

    fn random_exponential(&self, mu: f64, shape: &[usize]) -> Result<GpuTensorHandle> {
        let len: usize = shape.iter().copied().product();
        let mut data = vec![0.0f64; len];
        {
            let mut guard = rng_state().lock().unwrap_or_else(|e| e.into_inner());
            for slot in &mut data {
                let u = next_uniform(&mut guard).max(f64::MIN_POSITIVE);
                *slot = -mu * u.ln();
            }
        }
        self.allocate_tensor_with_storage(data, shape.to_vec(), GpuTensorStorage::Real)
    }

    fn random_normrnd(&self, mu: f64, sigma: f64, shape: &[usize]) -> Result<GpuTensorHandle> {
        let len: usize = shape.iter().copied().product();
        let mut data = Vec::with_capacity(len);
        if len > 0 {
            let mut guard = rng_state().lock().unwrap_or_else(|e| e.into_inner());
            while data.len() < len {
                let (z0, z1) = next_normal_pair(&mut guard);
                data.push(mu + sigma * z0);
                if data.len() < len {
                    data.push(mu + sigma * z1);
                }
            }
        }
        self.allocate_tensor_with_storage(data, shape.to_vec(), GpuTensorStorage::Real)
    }

    fn random_unifrnd(&self, a: f64, b: f64, shape: &[usize]) -> Result<GpuTensorHandle> {
        let len: usize = shape.iter().copied().product();
        let mut data = vec![0.0f64; len];
        {
            let mut guard = rng_state().lock().unwrap_or_else(|e| e.into_inner());
            for slot in &mut data {
                *slot = a + (b - a) * next_uniform(&mut guard);
            }
        }
        self.allocate_tensor_with_storage(data, shape.to_vec(), GpuTensorStorage::Real)
    }

    fn set_rng_state(&self, state: u64) -> Result<()> {
        let mut guard = rng_state()
            .lock()
            .map_err(|_| anyhow::anyhow!("set_rng_state: RNG mutex poisoned"))?;
        *guard = if state == 0 {
            PROVIDER_DEFAULT_SEED
        } else {
            state
        };
        Ok(())
    }

    fn fspecial(&self, request: &FspecialRequest) -> Result<GpuTensorHandle> {
        let spec =
            runmat_runtime::builtins::image::filters::fspecial::spec_from_request(&request.filter);
        let tensor = spec.generate_tensor().map_err(|err| anyhow!(err))?;
        self.allocate_tensor(tensor.materialize_f64(), tensor.shape().to_vec())
    }

    fn imfilter<'a>(
        &'a self,
        image: &'a GpuTensorHandle,
        kernel: &'a GpuTensorHandle,
        options: &'a ImfilterOptions,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_imfilter(image, kernel, options) })
    }

    fn random_permutation(
        &self,
        n: usize,
        k: usize,
    ) -> runmat_accelerate_api::ProviderExecutionResult<GpuTensorHandle> {
        (|| -> Result<GpuTensorHandle> {
            ensure!(k <= n, "randperm: K must satisfy 0 <= K <= N");
            let k = k.min(n);
            let mut values: Vec<f64> = if n == 0 {
                Vec::new()
            } else {
                (1..=n).map(|v| v as f64).collect()
            };

            if k > 0 {
                let mut guard = rng_state().lock().unwrap_or_else(|e| e.into_inner());
                for i in 0..k {
                    let span = n - i;
                    if span == 0 {
                        break;
                    }
                    let mut u = next_uniform(&mut guard);
                    if u >= 1.0 {
                        u = 0.9999999999999999;
                    }
                    let mut offset = (u * span as f64).floor() as usize;
                    if offset >= span {
                        offset = span - 1;
                    }
                    let j = i + offset;
                    values.swap(i, j);
                }
            }

            if values.len() > k {
                values.truncate(k);
            }

            self.allocate_tensor_with_storage(values, vec![1, k], GpuTensorStorage::Real)
        })()
        .map_err(|cause| {
            runmat_accelerate_api::ProviderExecutionError::from(cause).with_unproven_effects()
        })
    }

    fn random_permutation_like(
        &self,
        _prototype: &GpuTensorHandle,
        n: usize,
        k: usize,
    ) -> runmat_accelerate_api::ProviderExecutionResult<GpuTensorHandle> {
        self.random_permutation(n, k)
    }

    fn covariance<'a>(
        &'a self,
        matrix: &'a GpuTensorHandle,
        second: Option<&'a GpuTensorHandle>,
        weights: Option<&'a GpuTensorHandle>,
        options: &'a CovarianceOptions,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let host_matrix = <Self as AccelProvider>::download(self, matrix).await?;
            let left = Tensor::new(host_matrix.data.clone(), host_matrix.shape.clone())
                .map_err(|e| anyhow!("covariance: {e}"))?;

            let right = if let Some(handle) = second {
                let host = <Self as AccelProvider>::download(self, handle).await?;
                Some(
                    Tensor::new(host.data.clone(), host.shape.clone())
                        .map_err(|e| anyhow!("covariance: {e}"))?,
                )
            } else {
                None
            };

            let weight_spec = if let Some(handle) = weights {
                let host = <Self as AccelProvider>::download(self, handle).await?;
                let tensor = Tensor::new(host.data.clone(), host.shape.clone())
                    .map_err(|e| anyhow!("covariance: {e}"))?;
                let vec = tensor_to_weight_vector(&tensor)?;
                CovWeightSpec::Vector(vec)
            } else {
                CovWeightSpec::Scalar(options.normalization)
            };

            let result = runtime_cov_from_tensors(left, right, options.rows, weight_spec)
                .map_err(runtime_flow_to_provider_error)?;

            let result_data = result.materialize_f64();
            let view = HostTensorView {
                data: &result_data,
                shape: result.shape(),
            };
            self.upload(&view).map_err(Into::into)
        })
    }

    fn corrcoef<'a>(
        &'a self,
        matrix: &'a GpuTensorHandle,
        options: &'a CorrcoefOptions,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let host = <Self as AccelProvider>::download(self, matrix).await?;
            let tensor = Tensor::new(host.data.clone(), host.shape.clone())
                .map_err(|e| anyhow!("corrcoef: {e}"))?;
            let result =
                runtime_corrcoef_from_tensors(tensor, None, options.normalization, options.rows)
                    .map_err(runtime_flow_to_provider_error)?;
            let result_data = result.materialize_f64();
            let view = HostTensorView {
                data: &result_data,
                shape: result.shape(),
            };
            self.upload(&view).map_err(Into::into)
        })
    }

    fn covariance_to_correlation(
        &self,
        matrix: &GpuTensorHandle,
    ) -> Result<ProviderCovarianceToCorrelationResult> {
        {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .map_err(|_| anyhow!("covariance_to_correlation: allocation owner is poisoned"))?;
            ensure!(
                guard.get(matrix).is_some(),
                "covariance_to_correlation: unknown buffer"
            );
            if matrix.physical().storage() != GpuTensorStorage::Real
                || matrix.physical().element_type() != NumericElementType::F64
            {
                return Err(runmat_accelerate_api::unsupported_provider_operation(
                    "covariance_to_correlation: kernel requires real F64 storage",
                ));
            }
        }
        let (data, shape) = {
            let guard = registry(self.device_id)
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let data = guard
                .get(matrix)
                .cloned()
                .ok_or_else(|| anyhow!("covariance_to_correlation: unknown buffer"))?;
            (data, matrix.shape().to_vec())
        };
        let (rows, cols) = provider_covariance_shape(&shape)?;
        provider_validate_covariance_matrix(&data, rows, cols)?;
        let (correlation, sigma) = provider_covariance_to_correlation(&data, rows);
        Ok(ProviderCovarianceToCorrelationResult {
            correlation: self.allocate_tensor(correlation, vec![rows, cols])?,
            sigma: self.allocate_tensor(sigma, vec![rows, 1])?,
        })
    }

    fn elem_rem<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.floating_remainder_impl(a, b, runmat_types::FloatingRemainderKind::Remainder)
                .map_err(runmat_accelerate_api::ProviderExecutionError::from)
        })
    }

    fn elem_mod<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.floating_remainder_impl(a, b, runmat_types::FloatingRemainderKind::Modulus)
                .map_err(runmat_accelerate_api::ProviderExecutionError::from)
        })
    }

    fn elem_add<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.native_binary(a, b, arithmetic::Operation::Add)
                .map_err(runmat_accelerate_api::ProviderExecutionError::from)
        })
    }

    fn resident_select_supported(&self, plan: &runmat_accelerate_api::ResidentSelectPlan) -> bool {
        matches!(
            plan.element_type(),
            NumericElementType::F32 | NumericElementType::F64
        )
    }

    fn resident_mask_capability(
        &self,
        plan: &runmat_accelerate_api::ResidentMaskPlan,
    ) -> runmat_accelerate_api::ResidentMaskCapability {
        Self::mask_capability(plan)
    }

    fn resident_mask<'a>(
        &'a self,
        plan: &'a runmat_accelerate_api::ResidentMaskPlan,
        input: &'a GpuTensorHandle,
        keep: Option<&'a GpuTensorHandle>,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.mask_impl(plan, input, keep).map_err(Into::into) })
    }

    fn select<'a>(
        &'a self,
        mask: &'a GpuTensorHandle,
        then_value: &'a GpuTensorHandle,
        else_value: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.select_impl(mask, then_value, else_value) })
    }

    fn elem_mul<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.native_binary(a, b, arithmetic::Operation::Mul)
                .map_err(runmat_accelerate_api::ProviderExecutionError::from)
        })
    }

    fn elem_max<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.native_elem_max(a, b)
                .map_err(runmat_accelerate_api::ProviderExecutionError::from)
        })
    }

    fn elem_sub<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.native_binary(a, b, arithmetic::Operation::Sub)
                .map_err(runmat_accelerate_api::ProviderExecutionError::from)
        })
    }

    fn elem_div<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.native_binary(a, b, arithmetic::Operation::Div)
                .map_err(runmat_accelerate_api::ProviderExecutionError::from)
        })
    }

    fn elem_pow<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            (|| -> anyhow::Result<GpuTensorHandle> {
                require_non_integer_elementwise_inputs("elem_pow", a, b)?;
                let (out, shape) = {
                    let guard = registry(self.device_id).lock().unwrap();
                    let abuf = guard
                        .get(a)
                        .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
                    let bbuf = guard
                        .get(b)
                        .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", b.buffer_id()))?;
                    elementwise_pow_broadcast_data(
                        "elem_pow",
                        abuf,
                        runmat_accelerate_api::handle_storage(a),
                        a.shape(),
                        bbuf,
                        runmat_accelerate_api::handle_storage(b),
                        b.shape(),
                    )?
                };
                self.allocate_tensor(out, shape)
            })()
            .map_err(runmat_accelerate_api::ProviderExecutionError::from)
        })
    }

    fn classify_real_power<'a>(
        &'a self,
        base: &'a GpuTensorHandle,
        exponent: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, runmat_accelerate_api::PowerResultDomain> {
        Box::pin(async move { self.classify_real_power_impl(base, exponent) })
    }

    fn real_power_in_domain<'a>(
        &'a self,
        base: &'a GpuTensorHandle,
        exponent: &'a GpuTensorHandle,
        domain: runmat_accelerate_api::PowerResultDomain,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.real_power_in_domain_impl(base, exponent, domain) })
    }

    fn complex_from_real<'a>(
        &'a self,
        real: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            ensure!(
                runmat_accelerate_api::handle_storage(real) != GpuTensorStorage::ComplexInterleaved,
                "complex_from_real requires a real-valued input"
            );
            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard
                    .get(real)
                    .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", real.buffer_id()))?
                    .clone()
            };
            let logical_len = real
                .shape()
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
                .ok_or_else(|| anyhow!("complex_from_real: input shape overflow"))?;
            ensure!(
                logical_len == data.len(),
                "complex_from_real: input data length does not match shape"
            );
            let out_capacity = data
                .len()
                .checked_mul(2)
                .ok_or_else(|| anyhow!("complex_from_real: output length overflow"))?;
            let mut out = Vec::with_capacity(out_capacity);
            for re in data {
                out.push(re);
                out.push(0.0);
            }
            self.allocate_tensor_with_storage(
                out,
                real.shape().to_vec(),
                GpuTensorStorage::ComplexInterleaved,
            )
        })
    }

    fn complex_from_real_imag<'a>(
        &'a self,
        real: &'a GpuTensorHandle,
        imag: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            ensure!(
                runmat_accelerate_api::handle_storage(real) != GpuTensorStorage::ComplexInterleaved
                    && runmat_accelerate_api::handle_storage(imag)
                        != GpuTensorStorage::ComplexInterleaved,
                "complex_from_real_imag requires real-valued inputs"
            );
            let (real_data, imag_data) = {
                let guard = registry(self.device_id).lock().unwrap();
                let real_data = guard
                    .get(real)
                    .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", real.buffer_id()))?
                    .clone();
                let imag_data = guard
                    .get(imag)
                    .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", imag.buffer_id()))?
                    .clone();
                (real_data, imag_data)
            };
            let real_logical_len = real
                .shape()
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
                .ok_or_else(|| anyhow!("complex_from_real_imag: real input shape overflow"))?;
            let imag_logical_len = imag
                .shape()
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
                .ok_or_else(|| anyhow!("complex_from_real_imag: imaginary input shape overflow"))?;
            ensure!(
                real_data.len() == real_logical_len,
                "complex_from_real_imag: real input data length does not match shape"
            );
            ensure!(
                imag_data.len() == imag_logical_len,
                "complex_from_real_imag: imaginary input data length does not match shape"
            );
            let out_shape =
                self.complex_constructor_shape(real, real_logical_len, imag, imag_logical_len)?;
            let logical_len = out_shape
                .iter()
                .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
                .ok_or_else(|| anyhow!("complex_from_real_imag: output shape overflow"))?;
            let real_scalar = real_logical_len == 1;
            let imag_scalar = imag_logical_len == 1;
            ensure!(
                real_scalar || real_data.len() == logical_len,
                "complex_from_real_imag: real input data length does not match output shape"
            );
            ensure!(
                imag_scalar || imag_data.len() == logical_len,
                "complex_from_real_imag: imaginary input data length does not match output shape"
            );
            let out_capacity = logical_len
                .checked_mul(2)
                .ok_or_else(|| anyhow!("complex_from_real_imag: output length overflow"))?;
            let mut out = Vec::with_capacity(out_capacity);
            for i in 0..logical_len {
                out.push(real_data[if real_scalar { 0 } else { i }]);
                out.push(imag_data[if imag_scalar { 0 } else { i }]);
            }
            self.allocate_tensor_with_storage(out, out_shape, GpuTensorStorage::ComplexInterleaved)
        })
    }

    fn modulate_constellation<'a>(
        &'a self,
        request: ProviderModulationRequest<'a>,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            (|| -> Result<GpuTensorHandle> {
                {
                    let guard = numeric_registry().lock_for(self.device_id).map_err(|_| {
                        anyhow!("modulate_constellation: allocation owner is poisoned")
                    })?;
                    ensure!(
                        guard.get(request.input).is_some(),
                        "modulate_constellation: unknown buffer"
                    );
                    if request.input.physical().element_type() != NumericElementType::F64 {
                        return Err(runmat_accelerate_api::unsupported_provider_operation(
                            "modulate_constellation: kernel requires F64 symbol storage",
                        ));
                    }
                }
                ensure!(
                    runmat_accelerate_api::handle_storage(request.input)
                        != GpuTensorStorage::ComplexInterleaved,
                    "modulate_constellation requires a real-valued symbol input"
                );
                ensure!(
                    !request.constellation.is_empty()
                        && request.constellation.len().is_multiple_of(2),
                    "modulate_constellation requires interleaved real/imag constellation pairs"
                );
                let order = request.constellation.len() / 2;
                let data = {
                    let guard = registry(self.device_id).lock().unwrap();
                    guard
                        .get(request.input)
                        .ok_or_else(|| {
                            anyhow::anyhow!("buffer not found: {}", request.input.buffer_id())
                        })?
                        .clone()
                };
                let logical_len = request
                    .input
                    .shape()
                    .iter()
                    .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
                    .ok_or_else(|| anyhow!("modulate_constellation: input shape overflow"))?;
                ensure!(
                    logical_len == data.len(),
                    "modulate_constellation: input data length does not match shape"
                );
                let mut out =
                    Vec::with_capacity(logical_len.checked_mul(2).ok_or_else(|| {
                        anyhow!("modulate_constellation: output length overflow")
                    })?);
                for value in data {
                    ensure!(
                        value.is_finite(),
                        "modulate_constellation: symbols must be finite integers"
                    );
                    ensure!(
                        value >= 0.0 && value.fract() == 0.0,
                        "modulate_constellation: symbols must be nonnegative integers"
                    );
                    let symbol = value as usize;
                    ensure!(
                        symbol < order,
                        "modulate_constellation: symbols must be in range"
                    );
                    let point = symbol * 2;
                    out.push(request.constellation[point]);
                    out.push(request.constellation[point + 1]);
                }
                let handle = self.allocate_tensor_with_storage(
                    out,
                    request.input.shape().to_vec(),
                    GpuTensorStorage::ComplexInterleaved,
                )?;
                Ok(handle)
            })()
            .map_err(runmat_accelerate_api::ProviderExecutionError::from)
        })
    }

    fn modulate_bits_constellation<'a>(
        &'a self,
        request: ProviderBitModulationRequest<'a>,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            (|| -> Result<GpuTensorHandle> {
                {
                    let guard = numeric_registry().lock_for(self.device_id).map_err(|_| {
                        anyhow!("modulate_bits_constellation: allocation owner is poisoned")
                    })?;
                    ensure!(
                        guard.get(request.input).is_some(),
                        "modulate_bits_constellation: unknown buffer"
                    );
                    if request.input.physical().element_type() != NumericElementType::F64 {
                        return Err(runmat_accelerate_api::unsupported_provider_operation(
                            "modulate_bits_constellation: kernel requires F64 symbol storage",
                        ));
                    }
                }
                ensure!(
                    runmat_accelerate_api::handle_storage(request.input)
                        != GpuTensorStorage::ComplexInterleaved,
                    "modulate_bits_constellation requires a real-valued bit input"
                );
                ensure!(
                !request.constellation.is_empty() && request.constellation.len().is_multiple_of(2),
                "modulate_bits_constellation requires interleaved real/imag constellation pairs"
            );
                ensure!(
                    request.input_rows > 0 && request.bits_per_symbol > 0,
                    "modulate_bits_constellation: invalid bit grouping"
                );
                ensure!(
                    request.input_rows.is_multiple_of(request.bits_per_symbol),
                    "modulate_bits_constellation: bit rows must be a multiple of bits_per_symbol"
                );
                let order = request.constellation.len() / 2;
                let data = {
                    let guard = registry(self.device_id).lock().unwrap();
                    guard
                        .get(request.input)
                        .ok_or_else(|| {
                            anyhow::anyhow!("buffer not found: {}", request.input.buffer_id())
                        })?
                        .clone()
                };
                let logical_len = request
                    .input
                    .shape()
                    .iter()
                    .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
                    .ok_or_else(|| anyhow!("modulate_bits_constellation: input shape overflow"))?;
                ensure!(
                    logical_len == data.len(),
                    "modulate_bits_constellation: input data length does not match shape"
                );
                ensure!(
                request.input.shape().first().copied() == Some(request.input_rows),
                "modulate_bits_constellation: input_rows must match the input leading dimension"
            );
                ensure!(
                    logical_len.is_multiple_of(request.input_rows),
                    "modulate_bits_constellation: bit input shape is inconsistent"
                );
                let output_rows = request.input_rows / request.bits_per_symbol;
                let channels = logical_len / request.input_rows;
                let output_len = output_rows
                    .checked_mul(channels)
                    .ok_or_else(|| anyhow!("modulate_bits_constellation: output shape overflow"))?;
                let out_capacity = output_len.checked_mul(2).ok_or_else(|| {
                    anyhow!("modulate_bits_constellation: output length overflow")
                })?;
                let mut out = Vec::with_capacity(out_capacity);
                for channel in 0..channels {
                    let channel_offset = channel * request.input_rows;
                    for group in 0..output_rows {
                        let mut symbol = 0usize;
                        for bit_idx in 0..request.bits_per_symbol {
                            let value =
                                data[channel_offset + group * request.bits_per_symbol + bit_idx];
                            ensure!(
                                value.is_finite(),
                                "modulate_bits_constellation: bits must be finite"
                            );
                            ensure!(
                                value == 0.0 || value == 1.0,
                                "modulate_bits_constellation: bits must be 0 or 1"
                            );
                            symbol = (symbol << 1) | value as usize;
                        }
                        ensure!(
                            symbol < order,
                            "modulate_bits_constellation: symbols must be in range"
                        );
                        let point = symbol * 2;
                        out.push(request.constellation[point]);
                        out.push(request.constellation[point + 1]);
                    }
                }
                let mut output_shape = request.input.shape().to_vec();
                if output_shape.is_empty() {
                    output_shape.push(output_rows);
                    output_shape.push(1);
                } else {
                    output_shape[0] = output_rows;
                }
                let handle = self.allocate_tensor_with_storage(
                    out,
                    output_shape,
                    GpuTensorStorage::ComplexInterleaved,
                )?;
                Ok(handle)
            })()
            .map_err(runmat_accelerate_api::ProviderExecutionError::from)
        })
    }

    fn elem_ne<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.binary_predicate_execution(
                a,
                b,
                logical::BinaryPredicate::Compare(runmat_builtins::RelationalOperator::NotEqual),
            )
        })
    }
    fn elem_ge<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.binary_predicate_execution(
                a,
                b,
                logical::BinaryPredicate::Compare(
                    runmat_builtins::RelationalOperator::GreaterThanOrEqual,
                ),
            )
        })
    }

    fn elem_le<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.binary_predicate_execution(
                a,
                b,
                logical::BinaryPredicate::Compare(
                    runmat_builtins::RelationalOperator::LessThanOrEqual,
                ),
            )
        })
    }

    fn elem_lt<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.binary_predicate_execution(
                a,
                b,
                logical::BinaryPredicate::Compare(runmat_builtins::RelationalOperator::LessThan),
            )
        })
    }

    fn elem_gt<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.binary_predicate_execution(
                a,
                b,
                logical::BinaryPredicate::Compare(runmat_builtins::RelationalOperator::GreaterThan),
            )
        })
    }

    fn elem_eq<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.binary_predicate_execution(
                a,
                b,
                logical::BinaryPredicate::Compare(runmat_builtins::RelationalOperator::Equal),
            )
        })
    }
    fn logical_and(&self, a: &GpuTensorHandle, b: &GpuTensorHandle) -> Result<GpuTensorHandle> {
        self.binary_predicate_impl(a, b, logical::BinaryPredicate::And)
    }

    fn logical_or(&self, a: &GpuTensorHandle, b: &GpuTensorHandle) -> Result<GpuTensorHandle> {
        self.binary_predicate_impl(a, b, logical::BinaryPredicate::Or)
    }

    fn logical_xor(&self, a: &GpuTensorHandle, b: &GpuTensorHandle) -> Result<GpuTensorHandle> {
        self.binary_predicate_impl(a, b, logical::BinaryPredicate::Xor)
    }

    fn logical_not(&self, a: &GpuTensorHandle) -> Result<GpuTensorHandle> {
        self.unary_predicate_impl(a, logical::UnaryPredicate::Not)
    }
    fn logical_isreal(&self, a: &GpuTensorHandle) -> Result<bool> {
        {
            let guard = registry(self.device_id).lock().unwrap();
            guard
                .get(a)
                .ok_or_else(|| anyhow!("logical_isreal: unknown buffer {}", a.buffer_id()))?;
        }
        Ok(runmat_accelerate_api::handle_storage(a) != GpuTensorStorage::ComplexInterleaved)
    }

    fn logical_isfinite(&self, a: &GpuTensorHandle) -> Result<GpuTensorHandle> {
        self.unary_predicate_impl(a, logical::UnaryPredicate::Finite)
    }

    fn logical_isnan(&self, a: &GpuTensorHandle) -> Result<GpuTensorHandle> {
        self.unary_predicate_impl(a, logical::UnaryPredicate::Nan)
    }

    fn logical_isinf(&self, a: &GpuTensorHandle) -> Result<GpuTensorHandle> {
        self.unary_predicate_impl(a, logical::UnaryPredicate::Infinite)
    }

    fn map_nan_to_zero(
        &self,
        input: &GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionResult<GpuTensorHandle> {
        self.nan_map_impl(input, nan::NanMap::Zero)
            .map_err(Into::into)
    }

    fn not_nan_mask(&self, input: &GpuTensorHandle) -> Result<GpuTensorHandle> {
        self.nan_map_impl(input, nan::NanMap::NumericMask)
    }
    fn elem_hypot<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let bbuf = guard
                .get(b)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", b.buffer_id()))?;
            if a.shape() != b.shape() {
                return Err(anyhow::anyhow!("shape mismatch"));
            }
            let mut out = vec![0.0; abuf.len()];
            for i in 0..abuf.len() {
                out[i] = if abuf[i].is_nan() || bbuf[i].is_nan() {
                    f64::NAN
                } else {
                    abuf[i].hypot(bbuf[i])
                };
            }
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }
    fn elem_atan2<'a>(
        &'a self,
        y: &'a GpuTensorHandle,
        x: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let ybuf = guard
                .get(y)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", y.buffer_id()))?;
            let xbuf = guard
                .get(x)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", x.buffer_id()))?;
            if y.shape() != x.shape() {
                return Err(anyhow::anyhow!("shape mismatch"));
            }
            let mut out = vec![0.0; ybuf.len()];
            for idx in 0..ybuf.len() {
                out[idx] = if ybuf[idx] == 0.0 && xbuf[idx] == 0.0 && xbuf[idx].is_sign_negative() {
                    0.0
                } else {
                    ybuf[idx].atan2(xbuf[idx])
                };
            }
            drop(guard);
            self.allocate_tensor_with_storage(out, y.shape().to_vec(), GpuTensorStorage::Real)
        })
    }

    fn unary_sin<'a>(&'a self, a: &'a GpuTensorHandle) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_unary(a, unary::Unary::Sin) })
    }
    fn unary_sinc<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let storage = runmat_accelerate_api::handle_storage(a);
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = if storage == GpuTensorStorage::ComplexInterleaved {
                ensure!(
                    abuf.len() % 2 == 0,
                    "unary_sinc: complex-interleaved buffer has odd length"
                );
                let mut out = Vec::with_capacity(abuf.len());
                for pair in abuf.chunks_exact(2) {
                    let (re, im) = sinc_complex_host(pair[0], pair[1]);
                    out.push(re);
                    out.push(im);
                }
                out
            } else {
                abuf.iter().copied().map(sinc_scalar_host).collect()
            };
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), storage)
        })
    }
    fn unary_gamma<'a>(
        &'a self,
        _a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            Err(runmat_accelerate_api::unsupported_provider_operation(
                "unary_gamma not supported by provider",
            ))
        })
    }
    fn unary_gammaln<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            ensure!(
                runmat_accelerate_api::handle_storage(a) != GpuTensorStorage::ComplexInterleaved,
                "unary_gammaln does not support complex-interleaved buffers"
            );
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().copied().map(gammaln_scalar_host).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }
    fn unary_erf<'a>(&'a self, a: &'a GpuTensorHandle) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            ensure!(
                runmat_accelerate_api::handle_storage(a) != GpuTensorStorage::ComplexInterleaved,
                "unary_erf does not support complex-interleaved buffers"
            );
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().copied().map(erf_scalar_host).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }
    fn unary_erfcinv<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            ensure!(
                runmat_accelerate_api::handle_storage(a) != GpuTensorStorage::ComplexInterleaved,
                "unary_erfcinv does not support complex-interleaved buffers"
            );
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().copied().map(erfcinv_scalar_host).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }
    fn unary_factorial<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().copied().map(factorial_scalar_host).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }
    fn unary_asinh<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().map(|&x| x.asinh()).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }
    fn unary_sinh<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let storage = runmat_accelerate_api::handle_storage(a);
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = if storage == GpuTensorStorage::ComplexInterleaved {
                ensure!(
                    abuf.len() % 2 == 0,
                    "unary_sinh: complex-interleaved buffer has odd length"
                );
                let mut out = Vec::with_capacity(abuf.len());
                for pair in abuf.chunks_exact(2) {
                    let (re, im) = sinh_complex_host(pair[0], pair[1]);
                    out.push(re);
                    out.push(im);
                }
                out
            } else {
                abuf.iter().map(|&x| x.sinh()).collect()
            };
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), storage)
        })
    }
    fn unary_cosh<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let storage = runmat_accelerate_api::handle_storage(a);
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = if storage == GpuTensorStorage::ComplexInterleaved {
                ensure!(
                    abuf.len() % 2 == 0,
                    "unary_cosh: complex-interleaved buffer has odd length"
                );
                let mut out = Vec::with_capacity(abuf.len());
                for pair in abuf.chunks_exact(2) {
                    let (re, im) = cosh_complex_host(pair[0], pair[1]);
                    out.push(re);
                    out.push(im);
                }
                out
            } else {
                abuf.iter().map(|&x| x.cosh()).collect()
            };
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), storage)
        })
    }

    fn unary_asin<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().map(|&x| x.asin()).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }
    fn unary_acos<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().map(|&x| x.acos()).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }
    fn unary_acosh<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().map(|&x| x.acosh()).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }

    fn unary_tan<'a>(&'a self, a: &'a GpuTensorHandle) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let storage = runmat_accelerate_api::handle_storage(a);
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = if storage == GpuTensorStorage::ComplexInterleaved {
                ensure!(
                    abuf.len() % 2 == 0,
                    "unary_tan: complex-interleaved buffer has odd length"
                );
                let mut out = Vec::with_capacity(abuf.len());
                for pair in abuf.chunks_exact(2) {
                    let (re, im) = tan_complex_host(pair[0], pair[1]);
                    out.push(re);
                    out.push(im);
                }
                out
            } else {
                abuf.iter().map(|&x| x.tan()).collect()
            };
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), storage)
        })
    }
    fn unary_tanh<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().map(|&x| x.tanh()).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }

    fn unary_atan<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().map(|&x| x.atan()).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }
    fn unary_atanh<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().map(|&x| x.atanh()).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }

    fn unary_ceil<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().map(|&x| x.ceil()).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }

    fn unary_floor<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().map(|&x| x.floor()).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }

    fn unary_round<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().map(|&x| x.round()).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }

    fn round_digits<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        digits: i32,
        significant: bool,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            (|| -> Result<GpuTensorHandle> {
                use runmat_runtime::builtins::math::rounding::digits::{
                    decimal_f64 as round_decimals, significant_f64 as round_significant,
                };
                if significant && digits <= 0 {
                    anyhow::bail!("round significant digits must be positive");
                }

                let guard = registry(self.device_id).lock().unwrap();
                let abuf = guard
                    .get(a)
                    .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
                let out: Vec<f64> = abuf
                    .iter()
                    .map(|&x| {
                        if significant {
                            round_significant(x, digits)
                        } else {
                            round_decimals(x, digits)
                        }
                    })
                    .collect();
                drop(guard);
                self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
            })()
            .map_err(|error| {
                runmat_accelerate_api::ProviderExecutionError::from(error).with_unproven_effects()
            })
        })
    }

    fn unary_fix<'a>(&'a self, a: &'a GpuTensorHandle) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf
                .iter()
                .map(|&x| {
                    if !x.is_finite() {
                        x
                    } else {
                        let truncated = x.trunc();
                        if truncated == 0.0 {
                            0.0
                        } else {
                            truncated
                        }
                    }
                })
                .collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }

    fn unary_cos<'a>(&'a self, a: &'a GpuTensorHandle) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_unary(a, unary::Unary::Cos) })
    }

    fn unary_angle<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = if runmat_accelerate_api::handle_storage(a)
                == GpuTensorStorage::ComplexInterleaved
            {
                ensure!(
                    abuf.len() % 2 == 0,
                    "unary_angle: complex-interleaved buffer has odd length"
                );
                abuf.chunks_exact(2)
                    .map(|pair| pair[1].atan2(pair[0]))
                    .collect()
            } else {
                abuf.iter().map(|&x| 0.0f64.atan2(x)).collect()
            };
            drop(guard);
            self.allocate_tensor(out, a.shape().to_vec())
        })
    }

    fn unary_real<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard
                    .get(a)
                    .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?
                    .clone()
            };
            if runmat_accelerate_api::handle_storage(a) != GpuTensorStorage::ComplexInterleaved {
                return self.allocate_tensor(data, a.shape().to_vec());
            }
            ensure!(
                data.len() % 2 == 0,
                "unary_real: complex-interleaved buffer has odd length"
            );
            let out = data.chunks_exact(2).map(|pair| pair[0]).collect();
            self.allocate_tensor(out, a.shape().to_vec())
        })
    }

    fn unary_imag<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard
                    .get(a)
                    .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?
                    .clone()
            };
            if runmat_accelerate_api::handle_storage(a) != GpuTensorStorage::ComplexInterleaved {
                return self.allocate_tensor(vec![0.0; data.len()], a.shape().to_vec());
            }
            ensure!(
                data.len() % 2 == 0,
                "unary_imag: complex-interleaved buffer has odd length"
            );
            let out = data.chunks_exact(2).map(|pair| pair[1]).collect();
            self.allocate_tensor(out, a.shape().to_vec())
        })
    }

    fn unary_abs<'a>(&'a self, a: &'a GpuTensorHandle) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_unary(a, unary::Unary::Abs) })
    }

    fn unary_sign<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let storage = runmat_accelerate_api::handle_storage(a);
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = if storage == GpuTensorStorage::ComplexInterleaved {
                ensure!(
                    abuf.len() % 2 == 0,
                    "unary_sign: complex-interleaved buffer has odd length"
                );
                let mut out = Vec::with_capacity(abuf.len());
                for pair in abuf.chunks_exact(2) {
                    let (re, im) = sign_complex_host(pair[0], pair[1]);
                    out.push(re);
                    out.push(im);
                }
                out
            } else {
                abuf.iter().copied().map(sign_scalar_host).collect()
            };
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), storage)
        })
    }

    fn unary_conj<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, Option<GpuTensorHandle>> {
        Box::pin(async move { self.conjugate_optional(a) })
    }

    fn unary_heaviside<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().copied().map(heaviside_scalar_host).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }

    fn unary_exp<'a>(&'a self, a: &'a GpuTensorHandle) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_unary(a, unary::Unary::Exp) })
    }

    fn unary_expm1<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_unary(a, unary::Unary::Expm1) })
    }

    fn activation_relu<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_relu(a) })
    }

    fn activation_elu<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        alpha: f64,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_elu(a, alpha) })
    }

    fn activation_adjoint_supported(
        &self,
        operation: runmat_accelerate_api::ProviderActivationAdjoint,
        precision: ProviderPrecision,
    ) -> bool {
        matches!(precision, ProviderPrecision::F32 | ProviderPrecision::F64)
            && match operation {
                runmat_accelerate_api::ProviderActivationAdjoint::Relu => true,
                runmat_accelerate_api::ProviderActivationAdjoint::Elu { alpha } => {
                    alpha.is_finite()
                        && alpha >= 0.0
                        && (precision != ProviderPrecision::F32 || (alpha as f32).is_finite())
                }
            }
    }

    fn activation_adjoint<'a>(
        &'a self,
        input: &'a GpuTensorHandle,
        upstream: &'a GpuTensorHandle,
        operation: runmat_accelerate_api::ProviderActivationAdjoint,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_activation_adjoint(input, upstream, operation) })
    }

    fn activation_softmax_rows<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_softmax_rows(a).map_err(Into::into) })
    }

    fn unary_log<'a>(&'a self, a: &'a GpuTensorHandle) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_unary(a, unary::Unary::Log) })
    }

    fn unary_log2<'a>(
        &'a self,
        input: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.logarithm(input, logarithms::Logarithm::Binary) })
    }

    fn unary_log10<'a>(
        &'a self,
        input: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.logarithm(input, logarithms::Logarithm::Common) })
    }

    fn unary_log1p<'a>(
        &'a self,
        input: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.logarithm(input, logarithms::Logarithm::OnePlus) })
    }

    fn unary_sqrt<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_unary(a, unary::Unary::Sqrt) })
    }

    fn unary_double<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.cast_float(a, NumericElementType::F64)
                .map_err(Into::into)
        })
    }

    fn unary_single<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.cast_float(a, NumericElementType::F32)
                .map_err(Into::into)
        })
    }

    fn unary_pow2<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf.iter().map(|&x| x.exp2()).collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }

    fn unary_nextpow2<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out: Vec<f64> = abuf
                .iter()
                .map(|&x| {
                    let ax = x.abs();
                    if ax == 0.0 {
                        0.0
                    } else {
                        ax.log2().ceil()
                    }
                })
                .collect();
            drop(guard);
            self.allocate_tensor_with_storage(out, a.shape().to_vec(), GpuTensorStorage::Real)
        })
    }

    fn pow2_scale(
        &self,
        mantissa: &GpuTensorHandle,
        exponent: &GpuTensorHandle,
    ) -> Result<GpuTensorHandle> {
        let guard = registry(self.device_id).lock().unwrap();
        let mbuf = guard
            .get(mantissa)
            .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", mantissa.buffer_id()))?;
        let ebuf = guard
            .get(exponent)
            .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", exponent.buffer_id()))?;
        if mantissa.shape() != exponent.shape() {
            return Err(anyhow::anyhow!("shape mismatch"));
        }
        let mut out = vec![0.0f64; mbuf.len()];
        for i in 0..mbuf.len() {
            out[i] = mbuf[i] * ebuf[i].exp2();
        }
        drop(guard);
        self.allocate_tensor_with_storage(out, mantissa.shape().to_vec(), GpuTensorStorage::Real)
    }

    fn scalar_add(&self, a: &GpuTensorHandle, scalar: f64) -> Result<GpuTensorHandle> {
        self.native_scalar(a, scalar, arithmetic::Operation::Add, false)
    }

    fn scalar_sub(&self, a: &GpuTensorHandle, scalar: f64) -> Result<GpuTensorHandle> {
        self.native_scalar(a, scalar, arithmetic::Operation::Sub, false)
    }

    fn scalar_mul(&self, a: &GpuTensorHandle, scalar: f64) -> Result<GpuTensorHandle> {
        self.native_scalar(a, scalar, arithmetic::Operation::Mul, false)
    }

    fn scalar_max(&self, a: &GpuTensorHandle, scalar: f64) -> Result<GpuTensorHandle> {
        let storage = runmat_accelerate_api::handle_storage(a);
        ensure!(
            storage == GpuTensorStorage::Real,
            "scalar_max: complex inputs are not supported"
        );
        let out = {
            let guard = registry(self.device_id).lock().unwrap();
            let abuf = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            ensure_storage_len("scalar_max", abuf, a.shape(), &storage)?;
            abuf.iter().map(|&value| value.max(scalar)).collect()
        };
        self.allocate_tensor_with_storage(out, a.shape().to_vec(), storage)
    }

    fn scalar_div(&self, a: &GpuTensorHandle, scalar: f64) -> Result<GpuTensorHandle> {
        self.native_scalar(a, scalar, arithmetic::Operation::Div, false)
    }

    fn scalar_rsub(&self, a: &GpuTensorHandle, scalar: f64) -> Result<GpuTensorHandle> {
        self.native_scalar(a, scalar, arithmetic::Operation::Sub, true)
    }

    fn scalar_rdiv(&self, a: &GpuTensorHandle, scalar: f64) -> Result<GpuTensorHandle> {
        self.native_scalar(a, scalar, arithmetic::Operation::Div, true)
    }

    fn transpose(&self, a: &GpuTensorHandle) -> Result<GpuTensorHandle> {
        let storage = a.physical().storage();
        let lanes = if storage == GpuTensorStorage::ComplexInterleaved {
            2
        } else {
            1
        };
        let (data, shape) = {
            let guard = numeric_registry()
                .lock_for(self.device_id)
                .map_err(|_| anyhow!("in-process allocation owner is poisoned"))?;
            let data = guard
                .get(a)
                .ok_or_else(|| anyhow!("transpose input is not a live owned allocation"))?;
            if a.shape().len() != 2 {
                return Err(runmat_accelerate_api::unsupported_provider_operation(
                    "transpose: only 2D supported",
                ));
            }
            match data {
                InProcessNumericData::F32(values) => {
                    let (values, shape) = permute_data(values, a.shape(), &[1, 0], lanes)?;
                    (InProcessNumericData::F32(values), shape)
                }
                InProcessNumericData::F64(values) => {
                    let (values, shape) = permute_data(values, a.shape(), &[1, 0], lanes)?;
                    (InProcessNumericData::F64(values), shape)
                }
                InProcessNumericData::Integer(values) => {
                    let (values, shape) = permute_integer_data(values, a.shape(), &[1, 0])?;
                    (InProcessNumericData::Integer(values), shape)
                }
            }
        };
        self.allocate_produced(
            data,
            shape,
            storage,
            runmat_accelerate_api::handle_is_logical(a),
        )
    }
    fn conv1d(
        &self,
        signal: &GpuTensorHandle,
        kernel: &GpuTensorHandle,
        options: ProviderConv1dOptions,
    ) -> Result<GpuTensorHandle> {
        let operation = runmat_accelerate_api::ProviderOperationIdentity::new("conv");
        let observed = runmat_accelerate_api::observation::current_provider_observation()
            .filter(|recorder| recorder.expects_operation(&operation));
        let result = (|| -> Result<GpuTensorHandle> {
            let signal_len: usize = signal.shape().iter().copied().product();
            let kernel_len: usize = kernel.shape().iter().copied().product();

            if signal_len == 0 {
                let shape = conv1d_output_shape(0, options.orientation);
                return self.allocate_tensor(Vec::new(), shape);
            }
            if kernel_len == 0 {
                let data = if matches!(options.mode, ProviderConvMode::Valid) {
                    vec![0.0; signal_len]
                } else {
                    Vec::new()
                };
                let shape = conv1d_output_shape(data.len(), options.orientation);
                return self.allocate_tensor(data, shape);
            }

            if matches!(options.mode, ProviderConvMode::Valid) && signal_len < kernel_len {
                let shape = conv1d_output_shape(0, options.orientation);
                return self.allocate_tensor(Vec::new(), shape);
            }

            let (signal_data, kernel_data) = {
                let guard = registry(self.device_id).lock().unwrap();
                let signal_buf = guard.get(signal).cloned().ok_or_else(|| {
                    anyhow!("conv1d: unknown signal buffer {}", signal.buffer_id())
                })?;
                let kernel_buf = guard.get(kernel).cloned().ok_or_else(|| {
                    anyhow!("conv1d: unknown kernel buffer {}", kernel.buffer_id())
                })?;
                (signal_buf, kernel_buf)
            };

            ensure!(
                signal_data.len() == signal_len,
                "conv1d: signal length mismatch (shape implies {}, buffer has {})",
                signal_len,
                signal_data.len()
            );
            ensure!(
                kernel_data.len() == kernel_len,
                "conv1d: kernel length mismatch (shape implies {}, buffer has {})",
                kernel_len,
                kernel_data.len()
            );

            let full = convolve_real(&signal_data, &kernel_data)?;
            let shaped = apply_conv_mode_real(&full, options.mode, signal_len, kernel_len);
            let shape = conv1d_output_shape(shaped.len(), options.orientation);
            self.allocate_tensor(shaped, shape)
        })();
        if result.is_ok() {
            if let Some(recorder) = observed {
                recorder.confirm_provider_execution(self.device_id, &operation);
            }
        }
        result
    }
    fn conv2d(
        &self,
        signal: &GpuTensorHandle,
        kernel: &GpuTensorHandle,
        mode: ProviderConvMode,
    ) -> Result<GpuTensorHandle> {
        let operation = runmat_accelerate_api::ProviderOperationIdentity::new("conv2");
        let observed = runmat_accelerate_api::observation::current_provider_observation()
            .filter(|recorder| recorder.expects_operation(&operation));
        let result = (|| -> Result<GpuTensorHandle> {
            ensure_diag_shape("conv2d", signal.shape())?;
            ensure_diag_shape("conv2d", kernel.shape())?;
            let (signal_rows, signal_cols) = rows_cols(signal.shape());
            let (kernel_rows, kernel_cols) = rows_cols(kernel.shape());

            let signal_len: usize = signal.shape().iter().copied().product();
            let kernel_len: usize = kernel.shape().iter().copied().product();

            let empty_shape = match mode {
                ProviderConvMode::Full | ProviderConvMode::Valid => vec![0, 0],
                ProviderConvMode::Same => vec![signal_rows, signal_cols],
            };

            if signal_len == 0
                || kernel_len == 0
                || signal_rows == 0
                || signal_cols == 0
                || kernel_rows == 0
                || kernel_cols == 0
            {
                let len = empty_shape.iter().copied().product::<usize>();
                return self.allocate_tensor(vec![0.0; len], empty_shape);
            }

            let (signal_data, kernel_data) = {
                let guard = registry(self.device_id).lock().unwrap();
                let signal_buf = guard.get(signal).cloned().ok_or_else(|| {
                    anyhow!("conv2d: unknown signal buffer {}", signal.buffer_id())
                })?;
                let kernel_buf = guard.get(kernel).cloned().ok_or_else(|| {
                    anyhow!("conv2d: unknown kernel buffer {}", kernel.buffer_id())
                })?;
                (signal_buf, kernel_buf)
            };

            ensure!(
                signal_data.len() == signal_len,
                "conv2d: signal length mismatch (shape implies {}, buffer has {})",
                signal_len,
                signal_data.len()
            );
            ensure!(
                kernel_data.len() == kernel_len,
                "conv2d: kernel length mismatch (shape implies {}, buffer has {})",
                kernel_len,
                kernel_data.len()
            );

            let full_rows = signal_rows
                .checked_add(kernel_rows)
                .and_then(|v| v.checked_sub(1))
                .ok_or_else(|| anyhow!("conv2d: row size overflow"))?;
            let full_cols = signal_cols
                .checked_add(kernel_cols)
                .and_then(|v| v.checked_sub(1))
                .ok_or_else(|| anyhow!("conv2d: column size overflow"))?;
            full_rows
                .checked_mul(full_cols)
                .ok_or_else(|| anyhow!("conv2d: output size overflow"))?;
            let full = conv2d_full_real(
                &signal_data,
                signal_rows,
                signal_cols,
                &kernel_data,
                kernel_rows,
                kernel_cols,
                full_rows,
                full_cols,
            );

            let (shaped, out_rows, out_cols) = apply_conv2_mode_real_2d(
                &full,
                full_rows,
                full_cols,
                mode,
                signal_rows,
                signal_cols,
                kernel_rows,
                kernel_cols,
            );
            self.allocate_tensor(shaped, vec![out_rows, out_cols])
        })();
        if result.is_ok() {
            if let Some(recorder) = observed {
                recorder.confirm_provider_execution(self.device_id, &operation);
            }
        }
        result
    }
    fn iir_filter<'a>(
        &'a self,
        coefficients: runmat_accelerate_api::ProviderIirCoefficientSource<'a>,
        x: &'a GpuTensorHandle,
        options: ProviderIirFilterOptions,
    ) -> AccelProviderFuture<'a, ProviderIirFilterResult> {
        Box::pin(async move {
            let ProviderIirFilterOptions { dim, zi } = options;

            let signal_elems = product(x.shape());
            let x_storage = runmat_accelerate_api::handle_storage(x);
            let lane_factor = match x_storage {
                GpuTensorStorage::Real => 1usize,
                GpuTensorStorage::ComplexInterleaved => 2usize,
            };
            let signal_lanes = signal_elems
                .checked_mul(lane_factor)
                .ok_or_else(|| anyhow!("iir_filter: signal length overflow"))?;
            let zi_shape = zi.as_ref().map(|handle| handle.shape().to_vec());

            let signal_physical = x.physical().element_type();
            let (b_data, a_data, x_data, zi_data) = {
                let guard = numeric_registry()
                    .lock_for(self.device_id)
                    .map_err(|_| anyhow!("iir_filter: allocation owner is poisoned"))?;
                let resident_coefficient = |handle: &GpuTensorHandle, role: &'static str| {
                    ensure!(
                        runmat_accelerate_api::handle_storage(handle) == GpuTensorStorage::Real
                            && runmat_accelerate_api::handle_integer_type(handle).is_none()
                            && !runmat_accelerate_api::handle_is_logical(handle),
                        "iir_filter: {role} must be real floating storage"
                    );
                    let data = iir::floating_payload(
                        handle,
                        guard.get(handle).ok_or_else(|| {
                            anyhow!("iir_filter: unknown {role} buffer {}", handle.buffer_id())
                        })?,
                    )?;
                    ensure!(
                        data.len() == product(handle.shape()) && !data.is_empty(),
                        "iir_filter: {role} length does not match its resident geometry"
                    );
                    Ok::<Vec<f64>, anyhow::Error>(data)
                };
                let (b_buf, a_buf) = match &coefficients {
                    runmat_accelerate_api::ProviderIirCoefficientSource::Resident {
                        numerator,
                        denominator,
                    } => (
                        resident_coefficient(numerator, "numerator")?,
                        resident_coefficient(denominator, "denominator")?,
                    ),
                    runmat_accelerate_api::ProviderIirCoefficientSource::UnitDenominatorFir {
                        numerator,
                    } => (resident_coefficient(numerator, "numerator")?, vec![1.0]),
                    runmat_accelerate_api::ProviderIirCoefficientSource::Prepared(prepared) => (
                        {
                            ensure!(
                                !prepared.numerator().shares_allocation_with(x)
                                    && !prepared.denominator().shares_allocation_with(x),
                                "iir_filter: prepared coefficients alias the signal"
                            );
                            resident_coefficient(prepared.numerator(), "prepared numerator")?
                        },
                        resident_coefficient(prepared.denominator(), "prepared denominator")?,
                    ),
                };
                let x_buf = iir::floating_payload(
                    x,
                    guard.get(x).ok_or_else(|| {
                        anyhow!("iir_filter: unknown signal buffer {}", x.buffer_id())
                    })?,
                )?;
                ensure!(
                    x_buf.len() == signal_lanes,
                    "iir_filter: signal raw length mismatch (shape implies {} logical elements, buffer has {}, lane factor {})",
                    signal_elems,
                    x_buf.len(),
                    lane_factor
                );
                let zi_buf = if let Some(ref zi_handle) = zi {
                    ensure!(
                        runmat_accelerate_api::handle_storage(zi_handle) == x_storage,
                        "iir_filter: initial conditions storage must match the signal"
                    );
                    Some(iir::floating_payload(
                        zi_handle,
                        guard.get(zi_handle).ok_or_else(|| {
                            anyhow!(
                                "iir_filter: unknown initial state buffer {}",
                                zi_handle.buffer_id()
                            )
                        })?,
                    )?)
                } else {
                    None
                };
                (b_buf, a_buf, x_buf, zi_buf)
            };

            ensure!(
                !a_data.is_empty() && a_data[0] != 0.0,
                "iir_filter: denominator coefficient a(1) must be non-zero"
            );

            let mut shape_ext = x.shape().to_vec();
            if dim >= shape_ext.len() {
                shape_ext.extend(std::iter::repeat_n(1, dim + 1 - shape_ext.len()));
            }
            let dim_idx = dim;
            let dim_len = shape_ext.get(dim_idx).copied().unwrap_or(1);

            let leading = if dim_idx == 0 {
                1
            } else {
                shape_ext[..dim_idx].iter().copied().product()
            };
            let trailing = if dim_idx + 1 >= shape_ext.len() {
                1
            } else {
                shape_ext[dim_idx + 1..].iter().copied().product()
            };
            let channel_count = leading * trailing;

            let nb = b_data.len();
            let na = a_data.len();
            let order = nb.max(na);
            let state_len = order.saturating_sub(1);
            let state_shape =
                runmat_accelerate_api::provider_iir_state_shape(&shape_ext, dim_idx, state_len)?;
            let expected_states = state_len.saturating_mul(channel_count);
            let expected_state_lanes = expected_states
                .checked_mul(lane_factor)
                .ok_or_else(|| anyhow!("iir_filter: state length overflow"))?;

            if let Some(ref shape) = zi_shape {
                ensure!(
                    shapes_compatible(&state_shape, shape),
                    "iir_filter: initial conditions are not compatible with the signal shape"
                );
                let zi_dim = shape.first().copied().unwrap_or(1);
                ensure!(
                    zi_dim == state_len,
                    "iir_filter: initial conditions must have {} states along the leading state dimension",
                    state_len
                );
            }

            let mut states = if state_len == 0 {
                Vec::new()
            } else if let Some(ref zi_buf) = zi_data {
                ensure!(
                    zi_buf.len() == expected_state_lanes,
                    "iir_filter: initial state vector raw length mismatch (expected {}, found {})",
                    expected_state_lanes,
                    zi_buf.len()
                );
                zi_buf.clone()
            } else {
                vec![0.0; expected_state_lanes]
            };

            let (b_norm, a_norm) = match coefficients {
                runmat_accelerate_api::ProviderIirCoefficientSource::Prepared(_) => {
                    (b_data, a_data)
                }
                runmat_accelerate_api::ProviderIirCoefficientSource::Resident { .. }
                | runmat_accelerate_api::ProviderIirCoefficientSource::UnitDenominatorFir {
                    ..
                } => {
                    let mut b_norm = vec![0.0f64; order];
                    let mut a_norm = vec![0.0f64; order];
                    let a0 = a_data[0];
                    for i in 0..order {
                        let b_coeff = if i < nb { b_data[i] } else { 0.0 };
                        b_norm[i] = b_coeff / a0;
                        if i == 0 {
                            a_norm[0] = 1.0;
                        } else {
                            let a_coeff = if i < na { a_data[i] } else { 0.0 };
                            a_norm[i] = a_coeff / a0;
                        }
                    }
                    (b_norm, a_norm)
                }
            };

            let mut output = vec![0.0f64; x_data.len()];

            if state_len == 0 {
                let gain = b_norm[0];
                for (dst, &src) in output.iter_mut().zip(x_data.iter()) {
                    *dst = gain * src;
                }
            } else if dim_len == 0 || channel_count == 0 {
                // No samples to process; states remain unchanged.
            } else {
                for t in 0..trailing {
                    let base = t
                        .checked_mul(dim_len)
                        .and_then(|v| v.checked_mul(leading))
                        .ok_or_else(|| anyhow!("iir_filter: index overflow"))?;
                    for l in 0..leading {
                        let channel_idx = t
                            .checked_mul(leading)
                            .and_then(|v| v.checked_add(l))
                            .ok_or_else(|| anyhow!("iir_filter: index overflow"))?;
                        if channel_idx >= channel_count {
                            continue;
                        }
                        let state_base = channel_idx
                            .checked_mul(state_len)
                            .and_then(|v| v.checked_mul(lane_factor))
                            .ok_or_else(|| anyhow!("iir_filter: state index overflow"))?;
                        for step in 0..dim_len {
                            let idx = base
                                .checked_add(l)
                                .and_then(|v| v.checked_add(step.saturating_mul(leading)))
                                .ok_or_else(|| anyhow!("iir_filter: signal index overflow"))?;
                            if idx >= signal_elems {
                                break;
                            }
                            let raw_idx = idx
                                .checked_mul(lane_factor)
                                .ok_or_else(|| anyhow!("iir_filter: signal index overflow"))?;
                            for lane in 0..lane_factor {
                                let x_n = x_data[raw_idx + lane];
                                let y = b_norm[0] * x_n
                                    + states.get(state_base + lane).copied().unwrap_or(0.0);
                                output[raw_idx + lane] = y;
                                for i in 1..order {
                                    let state_i = state_base + i * lane_factor + lane;
                                    let next_state =
                                        if i < state_len { states[state_i] } else { 0.0 };
                                    let new_state = b_norm[i] * x_n + next_state - a_norm[i] * y;
                                    states[state_base + (i - 1) * lane_factor + lane] = new_state;
                                }
                            }
                        }
                    }
                }
            }

            let final_state_data = if state_len == 0 { Vec::new() } else { states };

            let output_handle = self.allocate_produced(
                iir::output_payload(output, signal_physical)?,
                x.shape().to_vec(),
                x_storage,
                false,
            )?;
            let final_state_handle = self.allocate_produced(
                iir::output_payload(final_state_data, signal_physical)?,
                state_shape,
                x_storage,
                false,
            )?;

            Ok(ProviderIirFilterResult {
                output: output_handle,
                final_state: Some(final_state_handle),
            })
        })
    }
    fn iir_zero_phase<'a>(
        &'a self,
        request: &'a runmat_accelerate_api::ProviderIirZeroPhaseRequest<'a>,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move { crate::iir_zero_phase::execute(self, request).await })
    }
    fn permute(
        &self,
        handle: &GpuTensorHandle,
        order: &[usize],
    ) -> runmat_accelerate_api::ProviderExecutionResult<Option<GpuTensorHandle>> {
        self.permute_structural(handle, order)
    }

    fn flip(
        &self,
        handle: &GpuTensorHandle,
        axes: &[usize],
    ) -> runmat_accelerate_api::ProviderExecutionResult<Option<GpuTensorHandle>> {
        self.flip_structural(handle, axes)
    }

    fn supports_circshift(&self, handle: &GpuTensorHandle, shifts: &[isize]) -> bool {
        if handle.device_id() != self.device_id
            || handle.allocation_lease().validate_live().is_err()
            || runmat_accelerate_api::handle_is_logical(handle)
            || runmat_accelerate_api::handle_storage(handle) != GpuTensorStorage::Real
            || runmat_accelerate_api::handle_transpose_info(handle).is_some()
            || !runmat_accelerate_api::provider_for_handle(handle)
                .is_some_and(|owner| runmat_accelerate_api::same_provider_instance(owner, self))
        {
            return false;
        }
        let length = if runmat_accelerate_api::handle_integer_type(handle).is_some() {
            integer_registry(self.device_id)
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .get(handle)
                .map(|data| match data {
                    HostIntegerDataOwned::I8(values) => values.len(),
                    HostIntegerDataOwned::I16(values) => values.len(),
                    HostIntegerDataOwned::I32(values) => values.len(),
                    HostIntegerDataOwned::I64(values) => values.len(),
                    HostIntegerDataOwned::U8(values) => values.len(),
                    HostIntegerDataOwned::U16(values) => values.len(),
                    HostIntegerDataOwned::U32(values) => values.len(),
                    HostIntegerDataOwned::U64(values) => values.len(),
                })
        } else {
            registry(self.device_id)
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .get(handle)
                .map(|data| data.len())
        };
        let Some(length) = length else {
            return false;
        };
        let mut shape = handle.shape().to_vec();
        shape.resize(shape.len().max(shifts.len()), 1);
        shape
            .iter()
            .all(|dimension| *dimension <= isize::MAX as usize)
            && shape
                .iter()
                .try_fold(1usize, |count, dimension| count.checked_mul(*dimension))
                == Some(length)
    }

    fn circshift(&self, handle: &GpuTensorHandle, shifts: &[isize]) -> Result<GpuTensorHandle> {
        if runmat_accelerate_api::handle_integer_type(handle).is_some() {
            let data = integer_registry(self.device_id)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(handle)
                .cloned()
                .ok_or_else(|| {
                    anyhow!(
                        "circshift: unknown integer tensor handle {}",
                        handle.buffer_id()
                    )
                })?;
            let mut shape = handle.shape().to_vec();
            if shifts.len() > shape.len() {
                shape.extend(std::iter::repeat_n(1, shifts.len() - shape.len()));
            }
            let mut full_shifts = vec![0isize; shape.len()];
            full_shifts[..shifts.len()].copy_from_slice(shifts);
            return self.allocate_integer_tensor(
                circshift_integer_data(&data, &shape, &full_shifts)?,
                shape,
            );
        }
        let data = {
            let guard = registry(self.device_id).lock().unwrap();
            guard
                .get(handle)
                .ok_or_else(|| anyhow!("circshift: unknown tensor handle {}", handle.buffer_id()))?
                .clone()
        };
        let mut shape = handle.shape().to_vec();
        if shifts.len() > shape.len() {
            shape.extend(std::iter::repeat_n(1, shifts.len() - shape.len()));
        }
        let mut full_shifts = vec![0isize; shape.len()];
        for (idx, &shift) in shifts.iter().enumerate() {
            if idx < full_shifts.len() {
                full_shifts[idx] = shift;
            }
        }
        let rotated = circshift_data(&data, &shape, &full_shifts)?;
        self.allocate_tensor(rotated, shape)
    }

    fn hann_window(&self, len: usize, periodic: bool) -> Result<GpuTensorHandle> {
        self.allocate_tensor(
            generate_window_data(WindowKind::Hann, len, periodic)?,
            vec![len, 1],
        )
    }

    fn hamming_window(&self, len: usize, periodic: bool) -> Result<GpuTensorHandle> {
        self.allocate_tensor(
            generate_window_data(WindowKind::Hamming, len, periodic)?,
            vec![len, 1],
        )
    }

    fn blackman_window(&self, len: usize, periodic: bool) -> Result<GpuTensorHandle> {
        self.allocate_tensor(
            generate_window_data(WindowKind::Blackman, len, periodic)?,
            vec![len, 1],
        )
    }

    fn diff_dim(
        &self,
        handle: &GpuTensorHandle,
        order: usize,
        dim: usize,
    ) -> runmat_accelerate_api::ProviderExecutionResult<Option<GpuTensorHandle>> {
        // Pure metadata admission: decline before registry reads, staging, or execution.
        if runmat_accelerate_api::handle_integer_type(handle).is_some()
            || runmat_accelerate_api::handle_is_logical(handle)
            || runmat_accelerate_api::handle_precision(handle) != Some(self.precision())
            || runmat_accelerate_api::handle_storage(handle) != GpuTensorStorage::Real
        {
            return Ok(None);
        }

        (|| -> anyhow::Result<GpuTensorHandle> {
            if order == 0 {
                return Ok(handle.clone());
            }
            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard
                    .get(handle)
                    .ok_or_else(|| {
                        anyhow!("diff_dim: unknown tensor handle {}", handle.buffer_id())
                    })?
                    .clone()
            };
            let tensor =
                Tensor::new(data, handle.shape().to_vec()).map_err(|e| anyhow!("diff_dim: {e}"))?;
            let diffed = diff_tensor_host(tensor, order, Some(dim + 1))
                .map_err(|e| anyhow!("diff_dim: {e}"))?;
            let shape = diffed.shape().to_vec();
            self.allocate_tensor(diffed.materialize_f64(), shape)
        })()
        .map(Some)
        .map_err(|source| {
            runmat_accelerate_api::ProviderExecutionError::from(source).with_unproven_effects()
        })
    }

    fn gradient_dim(
        &self,
        handle: &GpuTensorHandle,
        dim: usize,
        spacing: f64,
    ) -> runmat_accelerate_api::ProviderExecutionResult<Option<GpuTensorHandle>> {
        // Pure metadata admission: decline before registry reads, staging, or execution.
        if runmat_accelerate_api::handle_integer_type(handle).is_some()
            || runmat_accelerate_api::handle_is_logical(handle)
            || runmat_accelerate_api::handle_precision(handle) != Some(self.precision())
        {
            return Ok(None);
        }

        (|| -> anyhow::Result<GpuTensorHandle> {
            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard
                    .get(handle)
                    .ok_or_else(|| {
                        anyhow!("gradient_dim: unknown tensor handle {}", handle.buffer_id())
                    })?
                    .clone()
            };
            if runmat_accelerate_api::handle_storage(handle) == GpuTensorStorage::ComplexInterleaved
            {
                ensure!(
                    data.len() % 2 == 0,
                    "gradient_dim: complex-interleaved buffer has odd length"
                );
                let complex_data = data
                    .chunks_exact(2)
                    .map(|pair| (pair[0], pair[1]))
                    .collect::<Vec<_>>();
                let tensor = ComplexTensor::new(complex_data, handle.shape().to_vec())
                    .map_err(|e| anyhow!("gradient_dim: {e}"))?;
                let gradiented = gradient_complex_tensor_host(tensor, dim + 1, spacing)
                    .map_err(|e| anyhow!(e))?;
                let shape = gradiented.shape().to_vec();
                let data = gradiented.materialize_f64();
                let mut interleaved = Vec::with_capacity(data.len() * 2);
                for (re, im) in data {
                    interleaved.push(re);
                    interleaved.push(im);
                }
                return self.allocate_tensor_with_storage(
                    interleaved,
                    shape,
                    GpuTensorStorage::ComplexInterleaved,
                );
            }

            let tensor = Tensor::new(data, handle.shape().to_vec())
                .map_err(|e| anyhow!("gradient_dim: {e}"))?;
            let gradiented =
                gradient_real_tensor_host(tensor, dim + 1, spacing).map_err(|e| anyhow!(e))?;
            let shape = gradiented.shape().to_vec();
            self.allocate_tensor(gradiented.materialize_f64(), shape)
        })()
        .map(Some)
        .map_err(|source| {
            runmat_accelerate_api::ProviderExecutionError::from(source).with_unproven_effects()
        })
    }

    fn gradient_dim_with_coordinates(
        &self,
        handle: &GpuTensorHandle,
        dim: usize,
        coordinates: &GpuTensorHandle,
    ) -> Result<GpuTensorHandle> {
        let (data, coordinate_data) = {
            let guard = registry(self.device_id).lock().unwrap();
            let data = guard
                .get(handle)
                .ok_or_else(|| {
                    anyhow!(
                        "gradient_dim_with_coordinates: unknown tensor handle {}",
                        handle.buffer_id()
                    )
                })?
                .clone();
            let coordinate_data = guard
                .get(coordinates)
                .ok_or_else(|| {
                    anyhow!(
                        "gradient_dim_with_coordinates: unknown coordinates handle {}",
                        coordinates.buffer_id()
                    )
                })?
                .clone();
            (data, coordinate_data)
        };
        ensure!(
            runmat_accelerate_api::handle_storage(coordinates) == GpuTensorStorage::Real,
            "gradient_dim_with_coordinates: coordinates must be real"
        );
        if runmat_accelerate_api::handle_storage(handle) == GpuTensorStorage::ComplexInterleaved {
            ensure!(
                data.len() % 2 == 0,
                "gradient_dim_with_coordinates: complex-interleaved buffer has odd length"
            );
            let complex_data = data
                .chunks_exact(2)
                .map(|pair| (pair[0], pair[1]))
                .collect::<Vec<_>>();
            let tensor = ComplexTensor::new(complex_data, handle.shape().to_vec())
                .map_err(|e| anyhow!("gradient_dim_with_coordinates: {e}"))?;
            let gradiented =
                gradient_complex_tensor_host_with_coordinates(tensor, dim + 1, coordinate_data)
                    .map_err(|e| anyhow!(e))?;
            let shape = gradiented.shape().to_vec();
            let data = gradiented.materialize_f64();
            let mut interleaved = Vec::with_capacity(data.len() * 2);
            for (re, im) in data {
                interleaved.push(re);
                interleaved.push(im);
            }
            return self.allocate_tensor_with_storage(
                interleaved,
                shape,
                GpuTensorStorage::ComplexInterleaved,
            );
        }

        let tensor = Tensor::new(data, handle.shape().to_vec())
            .map_err(|e| anyhow!("gradient_dim_with_coordinates: {e}"))?;
        let gradiented =
            gradient_real_tensor_host_with_coordinates(tensor, dim + 1, coordinate_data)
                .map_err(|e| anyhow!(e))?;
        let shape = gradiented.shape().to_vec();
        self.allocate_tensor(gradiented.materialize_f64(), shape)
    }

    fn unique<'a>(
        &'a self,
        handle: &'a GpuTensorHandle,
        options: &'a UniqueOptions,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, Option<UniqueResult>> {
        let pending = async move {
            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard
                    .get(handle)
                    .ok_or_else(|| anyhow!("unique: unknown tensor handle {}", handle.buffer_id()))?
                    .clone()
            };
            let tensor =
                Tensor::new(data, handle.shape().to_vec()).map_err(|e| anyhow!("unique: {e}"))?;
            let eval = match unique::unique_numeric_from_tensor(tensor, options) {
                Ok(eval) => eval,
                Err(err) => {
                    return Err(runmat_accelerate_api::ProviderExecutionError::from_source(
                        err,
                    ));
                }
            };
            match eval.into_numeric_unique_result() {
                Ok(result) => Ok(result),
                Err(err) => Err(runmat_accelerate_api::ProviderExecutionError::from_source(
                    err,
                )),
            }
        };
        Box::pin(async move {
            pending.await.map(Some).map_err(
                |cause: runmat_accelerate_api::ProviderExecutionError| {
                    cause.with_unproven_effects()
                },
            )
        })
    }

    fn setdiff<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
        options: &'a SetdiffOptions,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, Option<SetdiffResult>> {
        let pending = async move {
            if runmat_accelerate_api::handle_integer_type(a).is_some()
                || runmat_accelerate_api::handle_integer_type(b).is_some()
            {
                return Err(runmat_accelerate_api::unsupported_provider_operation(
                    "setdiff: resident integer inputs require exact runtime fallback",
                )
                .into());
            }
            let data_a = {
                let guard = registry(self.device_id).lock().unwrap();
                guard
                    .get(a)
                    .cloned()
                    .ok_or_else(|| anyhow!("setdiff: unknown tensor handle {}", a.buffer_id()))?
            };
            let data_b = {
                let guard = registry(self.device_id).lock().unwrap();
                guard
                    .get(b)
                    .cloned()
                    .ok_or_else(|| anyhow!("setdiff: unknown tensor handle {}", b.buffer_id()))?
            };
            let tensor_a =
                Tensor::new(data_a, a.shape().to_vec()).map_err(|e| anyhow!("setdiff: {e}"))?;
            let tensor_b =
                Tensor::new(data_b, b.shape().to_vec()).map_err(|e| anyhow!("setdiff: {e}"))?;
            let eval = match runmat_runtime::builtins::array::sorting_sets::setdiff::setdiff_numeric_from_tensors(
                tensor_a, tensor_b, options,
            ) {
                Ok(eval) => eval,
                Err(err) => {
                    return Err(runmat_accelerate_api::ProviderExecutionError::from_source(err));
                }
            };
            match eval.into_numeric_setdiff_result() {
                Ok(result) => Ok(result),
                Err(err) => Err(runmat_accelerate_api::ProviderExecutionError::from_source(
                    err,
                )),
            }
        };
        Box::pin(async move {
            pending.await.map(Some).map_err(
                |cause: runmat_accelerate_api::ProviderExecutionError| {
                    cause.with_unproven_effects()
                },
            )
        })
    }

    fn repmat(
        &self,
        handle: &GpuTensorHandle,
        reps: &[usize],
    ) -> runmat_accelerate_api::ProviderExecutionResult<Option<GpuTensorHandle>> {
        self.replicate_structural(handle, reps)
    }

    fn dot<'a>(
        &'a self,
        lhs: &'a GpuTensorHandle,
        rhs: &'a GpuTensorHandle,
        dim: Option<usize>,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_dot(lhs, rhs, dim) })
    }

    fn reduce_sum<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            if runmat_accelerate_api::handle_integer_type(a).is_some() {
                return self.floating_integer_sum(a, None).map_err(Into::into);
            }
            self.ordinary_numeric_sum(a, None).map_err(Into::into)
        })
    }

    fn reduce_sum_dim<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        dim: usize,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            if runmat_accelerate_api::handle_integer_type(a).is_some() {
                return self.floating_integer_sum(a, Some(dim)).map_err(Into::into);
            }
            self.ordinary_numeric_sum(a, Some(dim)).map_err(Into::into)
        })
    }

    fn real_sum_native_dim_supported(&self, precision: ProviderPrecision) -> bool {
        matches!(precision, ProviderPrecision::F32 | ProviderPrecision::F64)
    }

    fn reduce_real_sum_native_dim<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        dim: usize,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_real_sum_dim(a, dim).map_err(Into::into) })
    }

    fn reduce_integer_sum_native<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let mut current = a.clone();
            for dim in 0..a.shape().len() {
                current = self.reduce_integer_sum_native_dim(&current, dim).await?;
            }
            Ok(current)
        })
    }

    fn reduce_integer_sum_native_dim<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        dim: usize,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let data = integer_registry(self.device_id)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(a)
                .cloned()
                .ok_or_else(|| anyhow!("integer buffer not found: {}", a.buffer_id()))?;
            let (out, shape) = reduce_integer_data_dim(&data, a.shape(), dim, false)?;
            self.allocate_integer_tensor(out, shape)
        })
    }

    fn reduce_prod<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, Option<GpuTensorHandle>> {
        // Pure metadata admission: decline before registry reads, staging, or execution.
        if runmat_accelerate_api::handle_integer_type(a).is_some()
            || runmat_accelerate_api::handle_is_logical(a)
            || runmat_accelerate_api::handle_precision(a) != Some(self.precision())
            || runmat_accelerate_api::handle_storage(a) != GpuTensorStorage::Real
        {
            return Box::pin(async { Ok(None) });
        }

        Box::pin(async move {
            (async {
                let guard = registry(self.device_id).lock().unwrap();
                let abuf = guard
                    .get(a)
                    .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
                let p: f64 = abuf.iter().product();
                drop(guard);
                self.allocate_tensor_with_storage(vec![p], vec![1, 1], GpuTensorStorage::Real)
            })
            .await
            .map(Some)
            .map_err(|source| {
                runmat_accelerate_api::ProviderExecutionError::from(source).with_unproven_effects()
            })
        })
    }

    fn reduce_prod_dim<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        dim: usize,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, Option<GpuTensorHandle>> {
        // Pure metadata admission: decline before registry reads, staging, or execution.
        if runmat_accelerate_api::handle_integer_type(a).is_some()
            || runmat_accelerate_api::handle_is_logical(a)
            || runmat_accelerate_api::handle_precision(a) != Some(self.precision())
            || runmat_accelerate_api::handle_storage(a) != GpuTensorStorage::Real
            || a.shape().len() != 2
            || dim > 1
        {
            return Box::pin(async { Ok(None) });
        }

        Box::pin(async move {
            (async {
                let rows = a.shape()[0];
                let cols = a.shape()[1];
                let guard = registry(self.device_id).lock().unwrap();
                let abuf = guard
                    .get(a)
                    .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
                let out = if dim == 0 {
                    let mut v = vec![1.0f64; cols];
                    for c in 0..cols {
                        let mut prod = 1.0;
                        for r in 0..rows {
                            prod *= abuf[r + c * rows];
                        }
                        v[c] = prod;
                    }
                    v
                } else {
                    let mut v = vec![1.0f64; rows];
                    for r in 0..rows {
                        let mut prod = 1.0;
                        for c in 0..cols {
                            prod *= abuf[r + c * rows];
                        }
                        v[r] = prod;
                    }
                    v
                };
                drop(guard);
                let shape = if dim == 0 {
                    vec![1, cols]
                } else {
                    vec![rows, 1]
                };
                self.allocate_tensor(out, shape)
            })
            .await
            .map(Some)
            .map_err(|source| {
                runmat_accelerate_api::ProviderExecutionError::from(source).with_unproven_effects()
            })
        })
    }

    fn reduce_integer_prod_native<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, Option<GpuTensorHandle>> {
        Box::pin(async move {
            let mut current = a.clone();
            for dim in 0..a.shape().len() {
                let next = self.reduce_integer_prod_native_dim(&current, dim).await?;
                let Some(next) = next else {
                    return Err(runmat_accelerate_api::ProviderExecutionError::from(
                        runmat_accelerate_api::unsupported_provider_operation(
                            "native product declined after entering its reduction pipeline",
                        ),
                    )
                    .with_unproven_effects());
                };
                current = next;
            }
            Ok(Some(current))
        })
    }

    fn reduce_integer_prod_native_dim<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        dim: usize,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, Option<GpuTensorHandle>> {
        Box::pin(async move {
            (async {
                let data = integer_registry(self.device_id)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(a)
                    .cloned()
                    .ok_or_else(|| anyhow!("integer buffer not found: {}", a.buffer_id()))?;
                let (out, shape) = reduce_integer_data_dim(&data, a.shape(), dim, true)?;
                self.allocate_integer_tensor(out, shape)
            })
            .await
            .map(Some)
            .map_err(|source| {
                runmat_accelerate_api::ProviderExecutionError::from(source).with_unproven_effects()
            })
        })
    }

    fn reduce_integer_mean_native<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let dims: Vec<usize> = (0..a.shape().len()).collect();
            self.reduce_integer_mean_native_dims(a, &dims).await
        })
    }

    fn reduce_integer_mean_native_dim<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        dim: usize,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let data = integer_registry(self.device_id)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(a)
                .cloned()
                .ok_or_else(|| anyhow!("integer buffer not found: {}", a.buffer_id()))?;
            let (out, shape) = reduce_integer_mean_data_dim(&data, a.shape(), dim)?;
            self.allocate_integer_tensor(out, shape)
        })
    }

    fn reduce_integer_mean_native_dims<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        dims_zero_based: &'a [usize],
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let data = integer_registry(self.device_id)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(a)
                .cloned()
                .ok_or_else(|| anyhow!("integer buffer not found: {}", a.buffer_id()))?;
            let (out, shape) = reduce_integer_mean_data_dims(&data, a.shape(), dims_zero_based)?;
            self.allocate_integer_tensor(out, shape)
        })
    }

    fn cast_to_integer<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        target: IntegerElementType,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let integer_data = {
                integer_registry(self.device_id)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(a)
                    .cloned()
            };
            if let Some(data) = integer_data {
                let out = cast_integer_data_to_integer(&data, target);
                return self
                    .allocate_integer_tensor(out, a.shape().to_vec())
                    .map_err(runmat_accelerate_api::ProviderExecutionError::from);
            }
            let data = {
                registry(self.device_id)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(a)
                    .cloned()
            }
            .ok_or_else(|| anyhow!("buffer not found: {}", a.buffer_id()))?;
            let out = cast_f64_to_integer_data(&data, target);
            self.allocate_integer_tensor(out, a.shape().to_vec())
                .map_err(runmat_accelerate_api::ProviderExecutionError::from)
        })
    }

    fn reduce_mean<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, Option<GpuTensorHandle>> {
        Box::pin(async move {
            if !self.mean_hook_admitted(a, None).map_err(|error| {
                runmat_accelerate_api::ProviderExecutionError::from(error).with_unproven_effects()
            })? {
                return Ok(None);
            }
            let result: Result<GpuTensorHandle> = async {
                if runmat_accelerate_api::handle_integer_type(a).is_some() {
                    return self.reduce_integer_mean_native(a).await;
                }
                self.admit_mean_storage(a)?;
                let guard = registry(self.device_id).lock().unwrap();
                let abuf = guard
                    .get(a)
                    .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
                let mean = if abuf.is_empty() {
                    0.0
                } else {
                    abuf.iter().sum::<f64>() / (abuf.len() as f64)
                };
                drop(guard);
                self.allocate_tensor_with_storage(vec![mean], vec![1, 1], GpuTensorStorage::Real)
            }
            .await;
            result.map(Some).map_err(|error| {
                runmat_accelerate_api::ProviderExecutionError::from(error).with_unproven_effects()
            })
        })
    }

    fn reduce_mean_dim<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        dim: usize,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, Option<GpuTensorHandle>> {
        Box::pin(async move {
            if !self.mean_hook_admitted(a, Some(dim)).map_err(|error| {
                runmat_accelerate_api::ProviderExecutionError::from(error).with_unproven_effects()
            })? {
                return Ok(None);
            }
            let result: Result<GpuTensorHandle> = async {
                if runmat_accelerate_api::handle_integer_type(a).is_some() {
                    return self.reduce_integer_mean_native_dim(a, dim).await;
                }
                self.native_mean_dim(a, dim)
            }
            .await;
            result.map(Some).map_err(|error| {
                runmat_accelerate_api::ProviderExecutionError::from(error).with_unproven_effects()
            })
        })
    }

    fn reduce_any<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        omit_nan: bool,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard
                    .get(a)
                    .cloned()
                    .ok_or_else(|| anyhow!("reduce_any: unknown tensor handle {}", a.buffer_id()))?
            };
            let mut truthy = false;
            for v in &data {
                if v.is_nan() {
                    if !omit_nan {
                        truthy = true;
                        break;
                    }
                } else if *v != 0.0 {
                    truthy = true;
                    break;
                }
            }
            let result = if truthy { 1.0 } else { 0.0 };
            self.allocate_logical_tensor(vec![result], vec![1, 1])
        })
    }

    fn reduce_any_dim<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        dim: usize,
        omit_nan: bool,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            if a.shape().len() != 2 {
                return Err(anyhow!("reduce_any_dim: only 2D supported"));
            }
            let rows = a.shape()[0];
            let cols = a.shape()[1];
            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard.get(a).cloned().ok_or_else(|| {
                    anyhow!("reduce_any_dim: unknown tensor handle {}", a.buffer_id())
                })?
            };
            let (out, shape) = if dim == 0 {
                let mut v = vec![0.0f64; cols];
                for c in 0..cols {
                    let mut truth = false;
                    for r in 0..rows {
                        let val = data[r + c * rows];
                        if val.is_nan() {
                            if !omit_nan {
                                truth = true;
                                break;
                            }
                        } else if val != 0.0 {
                            truth = true;
                            break;
                        }
                    }
                    v[c] = if truth { 1.0 } else { 0.0 };
                }
                (v, vec![1, cols])
            } else if dim == 1 {
                let mut v = vec![0.0f64; rows];
                for r in 0..rows {
                    let mut truth = false;
                    for c in 0..cols {
                        let val = data[r + c * rows];
                        if val.is_nan() {
                            if !omit_nan {
                                truth = true;
                                break;
                            }
                        } else if val != 0.0 {
                            truth = true;
                            break;
                        }
                    }
                    v[r] = if truth { 1.0 } else { 0.0 };
                }
                (v, vec![rows, 1])
            } else {
                return Err(anyhow!("reduce_any_dim: invalid dimension {}", dim));
            };
            self.allocate_logical_tensor(out, shape)
        })
    }

    fn reduce_all<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        omit_nan: bool,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard
                    .get(a)
                    .cloned()
                    .ok_or_else(|| anyhow!("reduce_all: unknown tensor handle {}", a.buffer_id()))?
            };
            let mut all_true = true;
            let mut saw_value = false;
            for v in &data {
                if v.is_nan() {
                    if omit_nan {
                        continue;
                    }
                } else {
                    saw_value = true;
                    if *v == 0.0 {
                        all_true = false;
                        break;
                    }
                    continue;
                }
            }
            if omit_nan && !saw_value {
                all_true = true;
            }
            let result = if all_true { 1.0 } else { 0.0 };
            self.allocate_logical_tensor(vec![result], vec![1, 1])
        })
    }

    fn reduce_all_dim<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        dim: usize,
        omit_nan: bool,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            if a.shape().len() != 2 {
                return Err(anyhow!("reduce_all_dim: only 2D supported"));
            }
            let rows = a.shape()[0];
            let cols = a.shape()[1];
            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard.get(a).cloned().ok_or_else(|| {
                    anyhow!("reduce_all_dim: unknown tensor handle {}", a.buffer_id())
                })?
            };
            let (out, shape) = if dim == 0 {
                let mut v = vec![0.0f64; cols];
                for c in 0..cols {
                    let mut all_true = true;
                    let mut saw_value = false;
                    for r in 0..rows {
                        let val = data[r + c * rows];
                        if val.is_nan() {
                            if omit_nan {
                                continue;
                            }
                        } else {
                            saw_value = true;
                            if val == 0.0 {
                                all_true = false;
                                break;
                            }
                            continue;
                        }
                    }
                    if omit_nan && !saw_value {
                        all_true = true;
                    }
                    v[c] = if all_true { 1.0 } else { 0.0 };
                }
                (v, vec![1, cols])
            } else if dim == 1 {
                let mut v = vec![0.0f64; rows];
                for r in 0..rows {
                    let mut all_true = true;
                    let mut saw_value = false;
                    for c in 0..cols {
                        let val = data[r + c * rows];
                        if val.is_nan() {
                            if omit_nan {
                                continue;
                            }
                        } else {
                            saw_value = true;
                            if val == 0.0 {
                                all_true = false;
                                break;
                            }
                            continue;
                        }
                    }
                    if omit_nan && !saw_value {
                        all_true = true;
                    }
                    v[r] = if all_true { 1.0 } else { 0.0 };
                }
                (v, vec![rows, 1])
            } else {
                return Err(anyhow!("reduce_all_dim: invalid dimension {}", dim));
            };
            self.allocate_logical_tensor(out, shape)
        })
    }

    fn reduce_median<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_median(a, None) })
    }

    fn reduce_median_dim<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        dim: usize,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { self.native_median(a, Some(dim)) })
    }

    fn moving_window<'a>(
        &'a self,
        request: &'a ProviderMovingWindowRequest<'a>,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let (output, shape) = simple_moving_window(self.device_id, request)?;
            self.allocate_tensor(output, shape)
        })
    }

    fn reduce_min<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.native_extremum(a, true).map_err(|error| {
                runmat_accelerate_api::ProviderExecutionError::from(error).with_unproven_effects()
            })
        })
    }

    fn reduce_min_dim<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        dim: usize,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, runmat_accelerate_api::ReduceDimResult>
    {
        Box::pin(async move {
            self.native_dimensional_extremum(a, dim, true)
                .map_err(|error| {
                    runmat_accelerate_api::ProviderExecutionError::from(error)
                        .with_unproven_effects()
                })
        })
    }

    fn reduce_max<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            self.native_extremum(a, false).map_err(|error| {
                runmat_accelerate_api::ProviderExecutionError::from(error).with_unproven_effects()
            })
        })
    }

    fn reduce_max_dim<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        dim: usize,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, runmat_accelerate_api::ReduceDimResult>
    {
        Box::pin(async move {
            self.native_dimensional_extremum(a, dim, false)
                .map_err(|error| {
                    runmat_accelerate_api::ProviderExecutionError::from(error)
                        .with_unproven_effects()
                })
        })
    }

    fn cumsum_scan<'a>(
        &'a self,
        _input: &'a GpuTensorHandle,
        _dim: usize,
        _direction: ProviderScanDirection,
        _nan_mode: ProviderNanMode,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, Option<GpuTensorHandle>> {
        Box::pin(async { Ok(None) })
    }

    fn integer_cumsum_scan<'a>(
        &'a self,
        input: &'a GpuTensorHandle,
        dim: usize,
        direction: ProviderScanDirection,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, Option<GpuTensorHandle>> {
        Box::pin(async move {
            (|| -> anyhow::Result<GpuTensorHandle> {
                let data = integer_registry(self.device_id)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(input)
                    .cloned()
                    .ok_or_else(|| anyhow!("integer buffer not found: {}", input.buffer_id()))?;
                let (values, _) = scan_integer_data_dim(&data, input.shape(), dim, 0, direction)?;
                self.allocate_integer_tensor(values, input.shape().to_vec())
            })()
            .map(Some)
            .map_err(Into::into)
        })
    }

    fn integer_cumprod_scan<'a>(
        &'a self,
        input: &'a GpuTensorHandle,
        dim: usize,
        direction: ProviderScanDirection,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, Option<GpuTensorHandle>> {
        Box::pin(async move {
            (|| -> anyhow::Result<GpuTensorHandle> {
                let data = integer_registry(self.device_id)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(input)
                    .cloned()
                    .ok_or_else(|| anyhow!("integer buffer not found: {}", input.buffer_id()))?;
                let (values, _) = scan_integer_data_dim(&data, input.shape(), dim, 1, direction)?;
                self.allocate_integer_tensor(values, input.shape().to_vec())
            })()
            .map(Some)
            .map_err(Into::into)
        })
    }

    fn trapz_dim(
        &self,
        input: &GpuTensorHandle,
        dim: usize,
        spacing: ProviderTrapezoidSpacing<'_>,
    ) -> runmat_accelerate_api::ProviderExecutionResult<Option<GpuTensorHandle>> {
        // Pure metadata admission: decline before registry reads, staging, or execution.
        if runmat_accelerate_api::handle_integer_type(input).is_some()
            || runmat_accelerate_api::handle_is_logical(input)
            || runmat_accelerate_api::handle_precision(input) != Some(self.precision())
        {
            return Ok(None);
        }

        (|| -> anyhow::Result<GpuTensorHandle> {
            let (output, shape) = simple_trapezoid(self.device_id, input, dim, spacing, false)?;
            self.allocate_tensor_with_storage(
                output,
                shape,
                runmat_accelerate_api::handle_storage(input),
            )
        })()
        .map(Some)
        .map_err(|source| {
            runmat_accelerate_api::ProviderExecutionError::from(source).with_unproven_effects()
        })
    }

    fn cumtrapz_dim(
        &self,
        input: &GpuTensorHandle,
        dim: usize,
        spacing: ProviderTrapezoidSpacing<'_>,
    ) -> runmat_accelerate_api::ProviderExecutionResult<Option<GpuTensorHandle>> {
        // Pure metadata admission: decline before registry reads, staging, or execution.
        if runmat_accelerate_api::handle_integer_type(input).is_some()
            || runmat_accelerate_api::handle_is_logical(input)
            || runmat_accelerate_api::handle_precision(input) != Some(self.precision())
        {
            return Ok(None);
        }

        (|| -> anyhow::Result<GpuTensorHandle> {
            let (output, shape) = simple_trapezoid(self.device_id, input, dim, spacing, true)?;
            self.allocate_tensor_with_storage(
                output,
                shape,
                runmat_accelerate_api::handle_storage(input),
            )
        })()
        .map(Some)
        .map_err(|source| {
            runmat_accelerate_api::ProviderExecutionError::from(source).with_unproven_effects()
        })
    }

    fn cummin_scan<'a>(
        &'a self,
        _input: &'a GpuTensorHandle,
        _dim: usize,
        _direction: ProviderScanDirection,
        _nan_mode: ProviderNanMode,
        _demand: runmat_accelerate_api::ProviderExtremaDemand,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<
        'a,
        Option<runmat_accelerate_api::ProviderCumminResult>,
    > {
        Box::pin(async { Ok(None) })
    }

    fn integer_cummin_scan<'a>(
        &'a self,
        input: &'a GpuTensorHandle,
        dim: usize,
        direction: ProviderScanDirection,
        _demand: runmat_accelerate_api::ProviderExtremaDemand,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<
        'a,
        Option<runmat_accelerate_api::ProviderCumminResult>,
    > {
        Box::pin(async move {
            (|| -> anyhow::Result<runmat_accelerate_api::ProviderCumminResult> {
                let data = integer_registry(self.device_id)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(input)
                    .cloned()
                    .ok_or_else(|| anyhow!("integer buffer not found: {}", input.buffer_id()))?;
                let (values, indices) =
                    scan_integer_data_dim(&data, input.shape(), dim, 2, direction)?;
                Ok(runmat_accelerate_api::ProviderCumminResult {
                    values: self.allocate_integer_tensor(values, input.shape().to_vec())?,
                    indices: self
                        .allocate_tensor(indices.unwrap_or_default(), input.shape().to_vec())?,
                })
            })()
            .map(Some)
            .map_err(Into::into)
        })
    }

    fn integer_cummax_scan<'a>(
        &'a self,
        input: &'a GpuTensorHandle,
        dim: usize,
        direction: ProviderScanDirection,
        _demand: runmat_accelerate_api::ProviderExtremaDemand,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<
        'a,
        Option<runmat_accelerate_api::ProviderCummaxResult>,
    > {
        Box::pin(async move {
            (|| -> anyhow::Result<runmat_accelerate_api::ProviderCummaxResult> {
                let data = integer_registry(self.device_id)
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(input)
                    .cloned()
                    .ok_or_else(|| anyhow!("integer buffer not found: {}", input.buffer_id()))?;
                let (values, indices) =
                    scan_integer_data_dim(&data, input.shape(), dim, 3, direction)?;
                Ok(runmat_accelerate_api::ProviderCummaxResult {
                    values: self.allocate_integer_tensor(values, input.shape().to_vec())?,
                    indices: self
                        .allocate_tensor(indices.unwrap_or_default(), input.shape().to_vec())?,
                })
            })()
            .map(Some)
            .map_err(Into::into)
        })
    }

    fn supports_find(
        &self,
        a: &GpuTensorHandle,
        _limit: Option<usize>,
        direction: FindDirection,
    ) -> bool {
        matches!(direction, FindDirection::First)
            && runmat_accelerate_api::handle_precision(a) == Some(ProviderPrecision::F64)
            && runmat_accelerate_api::handle_storage(a)
                == runmat_accelerate_api::GpuTensorStorage::Real
            && runmat_accelerate_api::handle_integer_type(a).is_none()
            && !runmat_accelerate_api::handle_is_logical(a)
    }

    fn find(
        &self,
        a: &GpuTensorHandle,
        limit: Option<usize>,
        direction: FindDirection,
    ) -> Result<ProviderFindResult> {
        let shape = a.shape().to_vec();
        let row_extent = shape.first().copied().unwrap_or(1).max(1);
        let (indices, rows, cols, values) = {
            let guard = registry(self.device_id).lock().unwrap();
            let data = guard
                .get(a)
                .ok_or_else(|| anyhow::anyhow!("buffer not found: {}", a.buffer_id()))?;
            let total = data.len();
            let cap = match direction {
                FindDirection::First => limit.unwrap_or(total),
                FindDirection::Last => limit.unwrap_or(1),
            }
            .min(total);

            let mut indices = Vec::new();
            let mut rows_out = Vec::new();
            let mut cols_out = Vec::new();
            let mut values_out = Vec::new();

            if cap == 0 || total == 0 {
                (indices, rows_out, cols_out, values_out)
            } else {
                match direction {
                    FindDirection::First => {
                        for (idx, &value) in data.iter().enumerate() {
                            if value != 0.0 {
                                indices.push((idx + 1) as f64);
                                rows_out.push(((idx % row_extent) + 1) as f64);
                                cols_out.push(((idx / row_extent) + 1) as f64);
                                values_out.push(value);
                                if indices.len() >= cap {
                                    break;
                                }
                            }
                        }
                    }
                    FindDirection::Last => {
                        for (idx, &value) in data.iter().enumerate().rev() {
                            if value != 0.0 {
                                indices.push((idx + 1) as f64);
                                rows_out.push(((idx % row_extent) + 1) as f64);
                                cols_out.push(((idx / row_extent) + 1) as f64);
                                values_out.push(value);
                                if indices.len() >= cap {
                                    break;
                                }
                            }
                        }
                    }
                }
                (indices, rows_out, cols_out, values_out)
            }
        };

        let count = indices.len();
        let shape_out = vec![count, 1];
        let linear = self.allocate_tensor(indices, shape_out.clone())?;
        let rows_handle = self.allocate_tensor(rows, shape_out.clone())?;
        let cols_handle = self.allocate_tensor(cols, shape_out.clone())?;
        let values_handle = self.allocate_tensor(values, shape_out)?;

        Ok(ProviderFindResult {
            linear,
            rows: rows_handle,
            cols: cols_handle,
            values: Some(values_handle),
        })
    }

    fn lu<'a>(&'a self, a: &'a GpuTensorHandle) -> AccelProviderFuture<'a, ProviderLuResult> {
        Box::pin(async move {
            {
                let guard = numeric_registry()
                    .lock_for(self.device_id)
                    .map_err(|_| anyhow!("lu: allocation owner is poisoned"))?;
                ensure!(guard.get(a).is_some(), "lu: unknown buffer");
                if a.physical().element_type() != NumericElementType::F64
                    || a.physical().storage() != GpuTensorStorage::Real
                {
                    return Err(runmat_accelerate_api::unsupported_provider_operation(
                        "lu: real F64 kernel cannot consume this physical storage",
                    ));
                }
            }
            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard
                    .get(a)
                    .cloned()
                    .ok_or_else(|| anyhow!("lu: unknown buffer {}", a.buffer_id()))?
            };
            let LuHostFactors {
                combined,
                lower,
                upper,
                perm_matrix,
                pivot_vector,
                combined_shape,
                lower_shape,
                upper_shape,
                perm_shape,
                pivot_shape,
            } = lu_factor_host(&data, a.shape())?;
            let combined = self.allocate_tensor(combined, combined_shape)?;
            let lower = self.allocate_tensor(lower, lower_shape)?;
            let upper = self.allocate_tensor(upper, upper_shape)?;
            let perm_matrix = self.allocate_tensor(perm_matrix, perm_shape)?;
            let perm_vector = self.allocate_tensor(pivot_vector, pivot_shape)?;
            Ok(ProviderLuResult {
                combined,
                lower,
                upper,
                perm_matrix,
                perm_vector,
            })
        })
    }

    fn chol<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        lower: bool,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, ProviderCholResult> {
        Box::pin(async move {
            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard
                    .get(a)
                    .cloned()
                    .ok_or_else(|| anyhow!("chol: unknown buffer {}", a.buffer_id()))?
            };
            let tensor = Tensor::new(data, a.shape().to_vec()).map_err(|e| anyhow!("chol: {e}"))?;
            let mut args = Vec::new();
            if lower {
                args.push(Value::from("lower"));
            }
            let eval = runmat_runtime::builtins::math::linalg::factor::chol::evaluate(
                Value::Tensor(tensor),
                runmat_runtime::call::FunctionArgumentView::from_slice(&args),
            )
            .await
            .map_err(runtime_flow_to_provider_error)?;
            let factor_tensor = tensor_from_value("chol", eval.factor())?;
            let factor = self.allocate_tensor(
                factor_tensor.materialize_f64(),
                factor_tensor.shape().to_vec(),
            )?;
            Ok(ProviderCholResult {
                factor,
                info: eval.flag_index() as u32,
            })
        })
    }

    fn qr<'a>(
        &'a self,
        handle: &'a GpuTensorHandle,
        options: ProviderQrOptions,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, ProviderQrResult> {
        Box::pin(async move {
            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard
                    .get(handle)
                    .cloned()
                    .ok_or_else(|| anyhow!("qr: unknown buffer {}", handle.buffer_id()))?
            };
            let tensor =
                Tensor::new(data, handle.shape().to_vec()).map_err(|e| anyhow!("qr: {e}"))?;
            let eval = runmat_runtime::builtins::math::linalg::factor::qr::evaluate_provider(
                Value::Tensor(tensor),
                options,
            )
            .await
            .map_err(runtime_flow_to_provider_error)?;
            let upload = |value| -> Result<GpuTensorHandle> {
                let tensor = tensor_from_value("qr", value)?;
                self.allocate_tensor(tensor.materialize_f64(), tensor.shape().to_vec())
            };
            match options.outputs {
                runmat_accelerate_api::ProviderQrOutputs::R => Ok(ProviderQrResult::R {
                    r: upload(eval.r())?,
                }),
                runmat_accelerate_api::ProviderQrOutputs::Qr => Ok(ProviderQrResult::Qr {
                    q: upload(eval.q())?,
                    r: upload(eval.r())?,
                }),
                runmat_accelerate_api::ProviderQrOutputs::Qrp(_) => Ok(ProviderQrResult::Qrp {
                    q: upload(eval.q())?,
                    r: upload(eval.r())?,
                    permutation: upload(eval.permutation())?,
                }),
                runmat_accelerate_api::ProviderQrOutputs::FullEnvelope => {
                    Ok(ProviderQrResult::FullEnvelope {
                        q: upload(eval.q())?,
                        r: upload(eval.r())?,
                        perm_matrix: upload(eval.permutation_matrix())?,
                        perm_vector: upload(eval.permutation_vector())?,
                    })
                }
            }
        })
    }

    fn matmul<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move { matmul::multiply(self, a, b) })
    }

    fn matmul_epilogue<'a>(
        &'a self,
        a: &'a GpuTensorHandle,
        b: &'a GpuTensorHandle,
        ep: &'a runmat_accelerate_api::MatmulEpilogue,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let result: anyhow::Result<GpuTensorHandle> = async {
                // Compute plain matmul first
                let base = self.matmul(a, b).await?;
                let (rows, cols) = (base.shape()[0], base.shape()[1]);
                let mut data = {
                    let guard = registry(self.device_id).lock().unwrap();
                    guard.get(&base).cloned().ok_or_else(|| {
                        anyhow!("matmul_epilogue: unknown buffer {}", base.buffer_id())
                    })?
                };

                // Load optional scales from registry
                let row_scale: Option<Vec<f64>> = if let Some(ref h) = ep.row_scale {
                    let guard = registry(self.device_id).lock().unwrap();
                    Some(guard.get(h).cloned().ok_or_else(|| {
                        anyhow!(
                            "matmul_epilogue: unknown row scale buffer {}",
                            h.buffer_id()
                        )
                    })?)
                } else {
                    None
                };
                let col_scale: Option<Vec<f64>> = if let Some(ref h) = ep.col_scale {
                    let guard = registry(self.device_id).lock().unwrap();
                    Some(guard.get(h).cloned().ok_or_else(|| {
                        anyhow!(
                            "matmul_epilogue: unknown col scale buffer {}",
                            h.buffer_id()
                        )
                    })?)
                } else {
                    None
                };
                let mut diag_output: Option<Vec<f64>> = if let Some(ref h) = ep.diag_output {
                    let guard = registry(self.device_id).lock().unwrap();
                    let vec = guard.get(h).cloned().ok_or_else(|| {
                        anyhow!(
                            "matmul_epilogue: unknown diag output buffer {}",
                            h.buffer_id()
                        )
                    })?;
                    Some(vec)
                } else {
                    None
                };
                if let Some(ref diag) = diag_output {
                    let expected = rows.min(cols);
                    if diag.len() < expected {
                        return Err(anyhow!(
                            "matmul_epilogue: diag_output length {} insufficient for diag size {}",
                            diag.len(),
                            expected
                        ));
                    }
                }

                // Preserve each ordered affine operation, then row/column scales.
                for j in 0..cols {
                    for i in 0..rows {
                        let idx = i + j * rows;
                        let mut v = ep.affine.apply(data[idx]);
                        if let Some(ref rs) = row_scale {
                            let s = *rs.get(i).unwrap_or(&1.0);
                            v = match ep.row_op {
                                runmat_accelerate_api::ScaleOp::Multiply => v * s,
                                runmat_accelerate_api::ScaleOp::Divide => v / s,
                            };
                        }
                        if let Some(ref cs) = col_scale {
                            let s = *cs.get(j).unwrap_or(&1.0);
                            v = match ep.col_op {
                                runmat_accelerate_api::ScaleOp::Multiply => v * s,
                                runmat_accelerate_api::ScaleOp::Divide => v / s,
                            };
                        }
                        if let Some(min_v) = ep.clamp_min {
                            v = {
                                if v.is_nan() || min_v.is_nan() {
                                    f64::NAN
                                } else if min_v > v
                                    || (min_v == 0.0 && v == 0.0 && min_v.is_sign_positive())
                                {
                                    min_v
                                } else {
                                    v
                                }
                            };
                        }
                        if let Some(max_v) = ep.clamp_max {
                            v = {
                                if v.is_nan() || max_v.is_nan() {
                                    f64::NAN
                                } else if max_v < v
                                    || (max_v == 0.0 && v == 0.0 && max_v.is_sign_negative())
                                {
                                    max_v
                                } else {
                                    v
                                }
                            };
                        }
                        if let Some(pow_v) = ep.pow_exponent {
                            v = if v.is_nan() || pow_v.is_nan() {
                                f64::NAN
                            } else {
                                v.powf(pow_v)
                            };
                        }
                        if let Some(ref mut diag) = diag_output {
                            if i == j && i < diag.len() {
                                diag[i] = v;
                            }
                        }
                        data[idx] = v;
                    }
                }

                if let (Some(values), Some(target)) = (diag_output, ep.diag_output.as_ref()) {
                    let mut guard = registry(self.device_id)
                        .lock()
                        .map_err(|_| anyhow!("in-process allocation owner is poisoned"))?;
                    let destination =
                        guard.get_mut_for_write(target, &values).ok_or_else(|| {
                            anyhow!("matmul epilogue diagonal destination is incompatible")
                        })?;
                    ensure!(
                        destination.len() == values.len(),
                        "matmul epilogue diagonal destination length mismatch"
                    );
                    destination.copy_from_slice(&values);
                }
                self.allocate_tensor(data, base.shape().to_vec())
            }
            .await;
            result.map_err(|error| {
                runmat_accelerate_api::ProviderExecutionError::from(error).with_unproven_effects()
            })
        })
    }

    fn matmul_power_step<'a>(
        &'a self,
        lhs: &'a GpuTensorHandle,
        rhs: &'a GpuTensorHandle,
        ep: &'a runmat_accelerate_api::PowerStepEpilogue,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let base = self.matmul(lhs, rhs).await?;
            let rows = base.shape()[0];
            let cols = base.shape()[1];
            let mut data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard.get(&base).cloned().ok_or_else(|| {
                    anyhow!("matmul_power_step: unknown buffer {}", base.buffer_id())
                })?
            };
            let mut norms = vec![0.0f64; cols];
            for (col, norm) in norms.iter_mut().enumerate().take(cols) {
                let mut acc = 0.0f64;
                for row in 0..rows {
                    let idx = row + col * rows;
                    let val = data[idx];
                    acc += val * val;
                }
                acc += ep.epsilon;
                *norm = acc.sqrt();
            }
            for (col, norm) in norms.iter().enumerate().take(cols) {
                for row in 0..rows {
                    let idx = row + col * rows;
                    data[idx] /= norm;
                }
            }
            self.allocate_tensor(data, base.shape().to_vec())
        })
    }

    fn image_normalize<'a>(
        &'a self,
        input: &'a GpuTensorHandle,
        desc: &'a runmat_accelerate_api::ImageNormalizeDescriptor,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            ensure!(
                desc.epsilon.is_finite(),
                "image_normalize: epsilon must be finite"
            );
            ensure!(
                desc.epsilon >= 0.0,
                "image_normalize: epsilon must be non-negative"
            );
            ensure!(
                input.shape().len() == 3,
                "image_normalize: expected 3-D tensor, got {:?}",
                input.shape()
            );
            ensure!(
                input.shape()[0] == desc.batch
                    && input.shape()[1] == desc.height
                    && input.shape()[2] == desc.width,
                "image_normalize: descriptor dims {:?} do not match tensor shape {:?}",
                (desc.batch, desc.height, desc.width),
                input.shape()
            );

            if input.physical().element_type() == NumericElementType::F32 {
                let data = {
                    let guard = numeric_registry()
                        .lock_for(self.device_id)
                        .map_err(|_| anyhow!("in-process allocation owner is poisoned"))?;
                    match guard.get(input) {
                        Some(InProcessNumericData::F32(values)) => values.clone(),
                        _ => return Err(runmat_accelerate_api::unsupported_provider_operation(
                            "image_normalize: native single input is not a live owned allocation",
                        )),
                    }
                };
                let batch = desc.batch;
                let plane = desc.height * desc.width;
                let mut output = vec![0.0f32; data.len()];
                if plane != 0 {
                    for b in 0..batch {
                        let mut sum = 0.0f32;
                        for index in 0..plane {
                            sum += data[b + batch * index];
                        }
                        let mean = sum / plane as f32;
                        let mut squared_sum = 0.0f32;
                        for index in 0..plane {
                            let diff = data[b + batch * index] - mean;
                            squared_sum += diff * diff;
                        }
                        let sigma = (squared_sum / plane as f32 + desc.epsilon as f32).sqrt();
                        let inverse_sigma = if sigma > 0.0 { 1.0 / sigma } else { 0.0 };
                        for index in 0..plane {
                            let offset = b + batch * index;
                            let mut value = (data[offset] - mean) * inverse_sigma;
                            if let Some(gain) = desc.gain {
                                value *= gain as f32;
                            }
                            if let Some(bias) = desc.bias {
                                value += bias as f32;
                            }
                            if desc.clamp_zero {
                                value = value.max(0.0);
                            }
                            if let Some(gamma) = desc.gamma {
                                value = value.powf(gamma as f32);
                            }
                            output[offset] = value;
                        }
                    }
                }
                return self.allocate_numeric_data(
                    InProcessNumericData::F32(output),
                    input.shape().to_vec(),
                    GpuTensorStorage::Real,
                );
            }

            let data = {
                let guard = registry(self.device_id).lock().unwrap();
                guard.get(input).cloned().ok_or_else(|| {
                    anyhow!("image_normalize: unknown buffer {}", input.buffer_id())
                })?
            };

            let batch = desc.batch;
            let height = desc.height;
            let width = desc.width;
            let plane = height * width;
            if plane == 0 {
                return self.allocate_tensor(vec![], input.shape().to_vec());
            }

            let stride_h = batch;
            let stride_w = batch * height;

            let gain = desc.gain.unwrap_or(1.0);
            let bias = desc.bias.unwrap_or(0.0);
            let gamma = desc.gamma;

            let mut output = data.clone();

            for b in 0..batch {
                let mut sum = 0.0;
                for w in 0..width {
                    let base_w = w * stride_w;
                    for h in 0..height {
                        let idx = b + h * stride_h + base_w;
                        sum += data[idx];
                    }
                }
                let mean = sum / plane as f64;

                let mut sq_sum = 0.0;
                for w in 0..width {
                    let base_w = w * stride_w;
                    for h in 0..height {
                        let idx = b + h * stride_h + base_w;
                        let diff = data[idx] - mean;
                        sq_sum += diff * diff;
                    }
                }
                let variance = sq_sum / plane as f64;
                let sigma = (variance + desc.epsilon).sqrt();
                let inv_sigma = if sigma > 0.0 { 1.0 / sigma } else { 0.0 };

                for w in 0..width {
                    let base_w = w * stride_w;
                    for h in 0..height {
                        let idx = b + h * stride_h + base_w;
                        let mut value = (data[idx] - mean) * inv_sigma;
                        if desc.gain.is_some() {
                            value *= gain;
                        }
                        if desc.bias.is_some() {
                            value += bias;
                        }
                        if desc.clamp_zero {
                            value = value.max(0.0);
                        }
                        if let Some(gamma) = gamma {
                            value = value.powf(gamma);
                        }
                        output[idx] = value;
                    }
                }
            }

            self.allocate_tensor(output, input.shape().to_vec())
        })
    }

    fn pagefun(&self, _request: &PagefunRequest) -> Result<GpuTensorHandle> {
        Err(runmat_accelerate_api::unsupported_provider_operation(
            "pagefun: in-process provider does not implement GPU page operations",
        ))
    }

    fn linsolve<'a>(
        &'a self,
        lhs: &'a GpuTensorHandle,
        rhs: &'a GpuTensorHandle,
        options: &'a ProviderLinsolveOptions,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, ProviderLinsolveResult> {
        Box::pin(async move {
            let start = Instant::now();
            let (lhs_data, rhs_data) = {
                let guard = registry(self.device_id).lock().unwrap();
                let lhs_buf = guard
                    .get(lhs)
                    .cloned()
                    .ok_or_else(|| anyhow!("linsolve: unknown buffer {}", lhs.buffer_id()))?;
                let rhs_buf = guard
                    .get(rhs)
                    .cloned()
                    .ok_or_else(|| anyhow!("linsolve: unknown buffer {}", rhs.buffer_id()))?;
                (lhs_buf, rhs_buf)
            };
            self.telemetry
                .record_download_bytes((lhs_data.len() * std::mem::size_of::<f64>()) as u64);
            self.telemetry
                .record_download_bytes((rhs_data.len() * std::mem::size_of::<f64>()) as u64);

            let lhs_tensor = Tensor::new(lhs_data, lhs.shape().to_vec())
                .map_err(|e| anyhow!("linsolve: {e}"))?;
            let rhs_tensor = Tensor::new(rhs_data, rhs.shape().to_vec())
                .map_err(|e| anyhow!("linsolve: {e}"))?;

            let (solution, rcond) =
                linsolve_host_real_for_provider(&lhs_tensor, &rhs_tensor, options)
                    .map_err(|e| anyhow!("{e}"))?;
            self.telemetry.record_linsolve_duration(start.elapsed());
            self.telemetry
                .record_solve_fallback("linsolve:host_reupload");
            self.telemetry
                .record_upload_bytes((solution.len() * std::mem::size_of::<f64>()) as u64);

            let shape = solution.shape().to_vec();
            let data = solution.materialize_f64();
            let handle = self.allocate_tensor(data, shape)?;
            Ok(ProviderLinsolveResult {
                solution: handle,
                reciprocal_condition: rcond,
            })
        })
    }

    fn inv<'a>(
        &'a self,
        matrix: &'a GpuTensorHandle,
        _options: ProviderInvOptions,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let tensor = self.real_floating_linalg_input(matrix)?;
            let result = inv_host_real_for_provider(&tensor).map_err(linalg::host_error)?;
            self.publish_real_floating_linalg_tensor(result)
        })
    }

    fn pinv<'a>(
        &'a self,
        matrix: &'a GpuTensorHandle,
        options: ProviderPinvOptions,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let tensor = self.real_floating_linalg_input(matrix)?;
            let result = pinv_host_real_for_provider(&tensor, options.tolerance)
                .map_err(linalg::host_error)?;
            self.publish_real_floating_linalg_tensor(result)
        })
    }

    fn cond<'a>(
        &'a self,
        matrix: &'a GpuTensorHandle,
        norm: ProviderCondNorm,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let tensor = self.real_floating_linalg_input(matrix)?;
            let cond_value =
                cond_host_real_for_provider(&tensor, norm).map_err(linalg::host_error)?;
            self.publish_real_floating_linalg_scalar(cond_value, tensor.numeric_dtype())
        })
    }

    fn norm<'a>(
        &'a self,
        tensor: &'a GpuTensorHandle,
        order: ProviderNormOrder,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let host_tensor = self.real_floating_linalg_input(tensor)?;
            let value =
                norm_host_real_for_provider(&host_tensor, order).map_err(linalg::host_error)?;
            self.publish_real_floating_linalg_scalar(value, host_tensor.numeric_dtype())
        })
    }

    fn interp1<'a>(
        &'a self,
        request: &'a ProviderInterp1Request<'a>,
    ) -> AccelProviderFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            ensure!(
                request.sample_len >= 2,
                "interp1: sample_len must be at least 2"
            );
            ensure!(
                request.series_count >= 1,
                "interp1: series_count must be positive"
            );
            let output_len = request
                .query_len
                .checked_mul(request.series_count)
                .ok_or_else(|| anyhow!("interp1: output length overflow"))?;
            ensure!(
                product(request.output_shape) == output_len,
                "interp1: output shape does not match query/series count"
            );
            let (x, y, xq) = {
                let guard = registry(self.device_id).lock().unwrap();
                let x = guard.get(request.x).cloned().ok_or_else(|| {
                    anyhow!("interp1: unknown X buffer {}", request.x.buffer_id())
                })?;
                let y = guard.get(request.y).cloned().ok_or_else(|| {
                    anyhow!("interp1: unknown Y buffer {}", request.y.buffer_id())
                })?;
                let xq = guard.get(request.xq).cloned().ok_or_else(|| {
                    anyhow!("interp1: unknown Xq buffer {}", request.xq.buffer_id())
                })?;
                (x, y, xq)
            };
            ensure!(
                x.len() == request.sample_len,
                "interp1: X length does not match sample_len"
            );
            ensure!(
                y.len()
                    == request
                        .series_count
                        .checked_mul(request.sample_len)
                        .ok_or_else(|| anyhow!("interp1: Y length overflow"))?,
                "interp1: Y length does not match sample/series count"
            );
            ensure!(
                xq.len() == request.query_len,
                "interp1: Xq length does not match query_len"
            );

            let mut out = Vec::with_capacity(output_len);
            for series in 0..request.series_count {
                let start = series * request.sample_len;
                let samples = &y[start..start + request.sample_len];
                for &query in &xq {
                    out.push(interp1_value(
                        &x,
                        samples,
                        query,
                        request.method,
                        request.extrapolation,
                        request.extrapolation_value,
                    ));
                }
            }
            self.allocate_tensor(out, request.output_shape.to_vec())
        })
    }

    fn rank<'a>(
        &'a self,
        matrix: &'a GpuTensorHandle,
        tolerance: Option<f64>,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let tensor = self.real_floating_linalg_input(matrix)?;
            let rank =
                rank_host_real_for_provider(&tensor, tolerance).map_err(linalg::host_error)? as f64;
            self.publish_real_floating_linalg_scalar(rank, runmat_value::NumericDType::F64)
        })
    }

    fn rcond<'a>(
        &'a self,
        matrix: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let tensor = self.real_floating_linalg_input(matrix)?;
            let estimate = rcond_host_real_for_provider(&tensor).map_err(linalg::host_error)?;
            self.publish_real_floating_linalg_scalar(estimate, tensor.numeric_dtype())
        })
    }

    fn mldivide<'a>(
        &'a self,
        lhs: &'a GpuTensorHandle,
        rhs: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let start = Instant::now();
            let (lhs_data, rhs_data) = {
                let guard = registry(self.device_id).lock().unwrap();
                let lhs_buf = guard
                    .get(lhs)
                    .cloned()
                    .ok_or_else(|| anyhow!("mldivide: unknown buffer {}", lhs.buffer_id()))?;
                let rhs_buf = guard
                    .get(rhs)
                    .cloned()
                    .ok_or_else(|| anyhow!("mldivide: unknown buffer {}", rhs.buffer_id()))?;
                (lhs_buf, rhs_buf)
            };
            self.telemetry
                .record_download_bytes((lhs_data.len() * std::mem::size_of::<f64>()) as u64);
            self.telemetry
                .record_download_bytes((rhs_data.len() * std::mem::size_of::<f64>()) as u64);

            let lhs_tensor = Tensor::new(lhs_data, lhs.shape().to_vec())
                .map_err(|e| anyhow!("mldivide: {e}"))?;
            let rhs_tensor = Tensor::new(rhs_data, rhs.shape().to_vec())
                .map_err(|e| anyhow!("mldivide: {e}"))?;

            let result = mldivide_host_real_for_provider(&lhs_tensor, &rhs_tensor)
                .map_err(|e| anyhow!("{e}"))?;
            self.telemetry.record_mldivide_duration(start.elapsed());
            self.telemetry
                .record_solve_fallback("mldivide:host_reupload");
            self.telemetry
                .record_upload_bytes((result.len() * std::mem::size_of::<f64>()) as u64);

            let shape = result.shape().to_vec();
            let data = result.materialize_f64();
            self.allocate_tensor(data, shape).map_err(Into::into)
        })
    }

    fn mrdivide<'a>(
        &'a self,
        lhs: &'a GpuTensorHandle,
        rhs: &'a GpuTensorHandle,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            let start = Instant::now();
            let (lhs_data, rhs_data) = {
                let guard = registry(self.device_id).lock().unwrap();
                let lhs_buf = guard
                    .get(lhs)
                    .cloned()
                    .ok_or_else(|| anyhow!("mrdivide: unknown buffer {}", lhs.buffer_id()))?;
                let rhs_buf = guard
                    .get(rhs)
                    .cloned()
                    .ok_or_else(|| anyhow!("mrdivide: unknown buffer {}", rhs.buffer_id()))?;
                (lhs_buf, rhs_buf)
            };
            self.telemetry
                .record_download_bytes((lhs_data.len() * std::mem::size_of::<f64>()) as u64);
            self.telemetry
                .record_download_bytes((rhs_data.len() * std::mem::size_of::<f64>()) as u64);

            let lhs_tensor = Tensor::new(lhs_data, lhs.shape().to_vec())
                .map_err(|e| anyhow!("mrdivide: {e}"))?;
            let rhs_tensor = Tensor::new(rhs_data, rhs.shape().to_vec())
                .map_err(|e| anyhow!("mrdivide: {e}"))?;

            let result = mrdivide_host_real_for_provider(&lhs_tensor, &rhs_tensor)
                .map_err(|e| anyhow!("{e}"))?;
            self.telemetry.record_mrdivide_duration(start.elapsed());
            self.telemetry
                .record_solve_fallback("mrdivide:host_reupload");
            self.telemetry
                .record_upload_bytes((result.len() * std::mem::size_of::<f64>()) as u64);

            let shape = result.shape().to_vec();
            let data = result.materialize_f64();
            self.allocate_tensor(data, shape).map_err(Into::into)
        })
    }

    fn eig<'a>(
        &'a self,
        _a: &'a GpuTensorHandle,
        _compute_left: bool,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, ProviderEigResult> {
        Box::pin(async move {
            Err(runmat_accelerate_api::unsupported_provider_operation(
                "eig: not supported by in-process provider",
            )
            .into())
        })
    }

    fn sub2ind<'a>(
        &'a self,
        dims: &'a [usize],
        strides: &'a [usize],
        inputs: &'a [&'a GpuTensorHandle],
        scalar_mask: &'a [bool],
        len: usize,
        output_shape: &'a [usize],
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            (|| -> Result<_> {
                if inputs.len() != dims.len() || inputs.len() != scalar_mask.len() {
                    return Err(anyhow::anyhow!(
                        "sub2ind: expected {} subscripts for {} dimensions",
                        dims.len(),
                        dims.len()
                    ));
                }
                let expected_len: usize = output_shape.iter().copied().product();
                if expected_len != len {
                    return Err(anyhow::anyhow!(
                        "sub2ind: output shape does not match subscript sizes"
                    ));
                }
                if len == 0 {
                    return self.allocate_tensor(Vec::new(), output_shape.to_vec());
                }

                let mut host_values: Vec<Vec<f64>> = Vec::with_capacity(inputs.len());
                {
                    let guard = registry(self.device_id).lock().unwrap();
                    for handle in inputs {
                        let data = guard
                            .get(handle)
                            .ok_or_else(|| {
                                anyhow::anyhow!("sub2ind: unknown buffer {}", handle.buffer_id())
                            })?
                            .clone();
                        host_values.push(data);
                    }
                }

                let mut output = Vec::with_capacity(len);
                for idx in 0..len {
                    let mut offset: usize = 0;
                    for (dim_index, ((&dim_size, &stride), data)) in dims
                        .iter()
                        .zip(strides.iter())
                        .zip(host_values.iter())
                        .enumerate()
                    {
                        let raw = if scalar_mask[dim_index] {
                            *data.first().unwrap_or(&0.0)
                        } else {
                            data[idx]
                        };
                        let coerced = coerce_sub2ind_value(raw, dim_index + 1, dim_size)?;
                        let term = coerced
                            .checked_sub(1)
                            .and_then(|base| base.checked_mul(stride))
                            .ok_or_else(|| {
                                anyhow::anyhow!("sub2ind: computed index exceeds platform limits")
                            })?;
                        offset = offset.checked_add(term).ok_or_else(|| {
                            anyhow::anyhow!("sub2ind: computed index exceeds platform limits")
                        })?;
                    }
                    output.push((offset + 1) as f64);
                }

                self.allocate_tensor_with_storage(
                    output,
                    output_shape.to_vec(),
                    GpuTensorStorage::Real,
                )
            })()
            .map_err(runmat_accelerate_api::ProviderExecutionError::from)
        })
    }

    fn fused_elementwise<'a>(
        &'a self,
        _shader: &'a str,
        _requirements: runmat_accelerate_api::ProviderShaderRequirements,
        _inputs: &'a [GpuTensorHandle],
        _output_shape: &'a [usize],
        _len: usize,
        output_class: runmat_accelerate_api::ProviderElementType,
    ) -> runmat_accelerate_api::ProviderExecutionFuture<'a, GpuTensorHandle> {
        Box::pin(async move {
            runmat_accelerate_api::validate_fused_output_classes(
                self.precision(),
                &[output_class],
            )?;
            Err(runmat_accelerate_api::unsupported_provider_operation(
                "fused_elementwise not supported by in-process provider",
            )
            .into())
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
static INSTANCE: OnceCell<InProcessProvider> = OnceCell::new();

#[cfg(target_arch = "wasm32")]
thread_local! {
    // The API retains one provider façade per worker. Its allocation records
    // remain lease-owned and are removed independently of this façade lifetime.
    static INSTANCE: std::cell::OnceCell<&'static InProcessProvider> = const { std::cell::OnceCell::new() };
}

fn inprocess_instance() -> &'static InProcessProvider {
    #[cfg(not(target_arch = "wasm32"))]
    {
        INSTANCE.get_or_init(InProcessProvider::new)
    }
    #[cfg(target_arch = "wasm32")]
    {
        INSTANCE.with(|slot| *slot.get_or_init(|| Box::leak(Box::new(InProcessProvider::new()))))
    }
}

/// Register the in-process provider as the global acceleration provider.
/// Safe to call multiple times; only the first call installs the provider.
pub fn register_inprocess_provider() {
    let provider = inprocess_instance();
    #[cfg(not(test))]
    unsafe {
        // Safety: we intentionally install a reference with 'static lifetime. Always reassert.
        runmat_accelerate_api::register_provider(provider)
    };
    runmat_accelerate_api::set_thread_provider(Some(provider));
}

/// Reset the in-process provider RNG to its default seed (test-only helper).
pub fn reset_inprocess_rng() {
    if let Ok(mut guard) = rng_state().lock() {
        *guard = 0x9e3779b97f4a7c15;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::executor::block_on;
    use runmat_accelerate_api::{
        HostIntegerDataView, IntegerElementType, ProviderBlackScholesPriceInput, ProviderNdgridAxis,
    };
    use runmat_value::{IntValue, IntegerStorage};

    #[test]
    fn hann_provider_has_exact_cospi_cardinal_coefficients() {
        let provider = InProcessProvider::new();
        for (length, periodic, expected) in [
            (5, false, vec![0.0, 0.5, 1.0, 0.5, 0.0]),
            (4, true, vec![0.0, 0.5, 1.0, 0.5]),
        ] {
            let handle = provider.hann_window(length, periodic).unwrap();
            let output = block_on(provider.download(&handle)).unwrap();
            assert_eq!(output.shape, vec![length, 1]);
            assert_eq!(output.data, expected);
        }
    }

    #[test]
    fn modulation_rejects_near_integer_symbols_and_bits() {
        let provider = InProcessProvider::new();
        let constellation = [1.0, 0.0, -1.0, 0.0];
        let near_one = 1.0 + 1.0e-10;

        let symbol_input = provider
            .upload(&HostTensorView {
                data: &[near_one],
                shape: &[1, 1],
            })
            .unwrap();
        let symbol_error = block_on(provider.modulate_constellation(ProviderModulationRequest {
            input: &symbol_input,
            constellation: &constellation,
        }))
        .unwrap_err();
        assert!(symbol_error.to_string().contains("nonnegative integers"));

        let bit_input = provider
            .upload(&HostTensorView {
                data: &[near_one],
                shape: &[1, 1],
            })
            .unwrap();
        let bit_error = block_on(provider.modulate_bits_constellation(
            ProviderBitModulationRequest {
                input: &bit_input,
                input_rows: 1,
                bits_per_symbol: 1,
                constellation: &constellation,
            },
        ))
        .unwrap_err();
        assert!(bit_error.to_string().contains("bits must be 0 or 1"));
    }

    #[test]
    fn logical_native_single_does_not_hide_foreign_owner() {
        let provider = InProcessProvider::new();
        let other = InProcessProvider::new();
        let input = provider
            .upload_numeric(&HostNumericTensorView {
                data: runmat_accelerate_api::HostNumericDataView::F32(&[1.0]),
                shape: &[1, 1],
                storage: GpuTensorStorage::Real,
            })
            .unwrap();
        let result = provider.logical_not(&input).unwrap();
        assert!(result.view().is_logical());
        assert_eq!(
            block_on(provider.download(&result)).unwrap().data,
            vec![0.0]
        );
        let foreign = other
            .upload(&HostTensorView {
                data: &[1.0],
                shape: &[1, 1],
            })
            .unwrap();
        assert!(!runmat_accelerate_api::is_unsupported_provider_operation(
            &provider.logical_and(&input, &foreign).unwrap_err()
        ));
    }

    #[test]
    fn diagonal_outputs_preserve_logical_producer_and_independent_ownership() {
        let provider = InProcessProvider::new();
        let input = provider
            .upload_logical(&runmat_accelerate_api::HostLogicalTensorView {
                data: &[1, 0, 1],
                shape: &[3, 1],
            })
            .unwrap();
        let matrix = provider.diag_from_vector(&input, 0).unwrap();
        let output = provider.diag_extract(&matrix, 0).unwrap();
        let empty = provider.diag_extract(&matrix, 9).unwrap();
        for result in [&matrix, &output, &empty] {
            assert!(result.view().is_logical());
            assert!(!result.shares_allocation_with(&input));
        }
        drop(input);
        drop(matrix);
        assert_eq!(
            block_on(provider.download(&output)).unwrap().data,
            vec![1.0, 0.0, 1.0]
        );
        assert_eq!(empty.shape(), &[0, 1]);
        let zero = provider
            .upload_logical(&runmat_accelerate_api::HostLogicalTensorView {
                data: &[],
                shape: &[0, 1],
            })
            .unwrap();
        assert!(provider
            .diag_from_vector_sized(&zero, 0, 0, 0)
            .unwrap()
            .view()
            .is_logical());
    }

    #[test]
    fn shared_numeric_registry_round_trips_every_native_class_and_layout() {
        let provider = InProcessProvider::new();
        let cases = vec![
            HostNumericDataOwned::F64(vec![1.0, 2.0, 3.0, 4.0]),
            HostNumericDataOwned::F32(vec![1.0, 2.0, 3.0, 4.0]),
            HostNumericDataOwned::F64(vec![]),
            HostNumericDataOwned::F32(vec![]),
            HostNumericDataOwned::I8(vec![i8::MIN, -1, 1, i8::MAX]),
            HostNumericDataOwned::I16(vec![i16::MIN, -1, 1, i16::MAX]),
            HostNumericDataOwned::I32(vec![i32::MIN, -1, 1, i32::MAX]),
            HostNumericDataOwned::I64(vec![i64::MIN, -1, 1, i64::MAX]),
            HostNumericDataOwned::U8(vec![0, 1, 2, u8::MAX]),
            HostNumericDataOwned::U16(vec![0, 1, 2, u16::MAX]),
            HostNumericDataOwned::U32(vec![0, 1, 2, u32::MAX]),
            HostNumericDataOwned::U64(vec![0, 1, 9_007_199_254_740_993, u64::MAX]),
        ];

        for data in cases {
            let scalar_count = data.as_view().len();
            for (shape, storage) in [
                (vec![1, scalar_count], GpuTensorStorage::Real),
                (
                    vec![1, scalar_count / 2],
                    GpuTensorStorage::ComplexInterleaved,
                ),
            ] {
                let expected_type = data.element_type();
                let transfer = HostNumericTensorView {
                    data: data.as_view(),
                    shape: &shape,
                    storage,
                };
                if matches!(
                    expected_type,
                    NumericElementType::F32 | NumericElementType::F64
                ) {
                    use runmat_accelerate_api::{
                        class_preserving_upload_query, ProviderElementType as E, ProviderLayout,
                        ProviderRepresentation, ProviderResidency, ProviderStorage as S,
                    };
                    let (element_type, representation_storage, scalar_bytes) =
                        match (expected_type, storage) {
                            (NumericElementType::F32, GpuTensorStorage::Real) => {
                                (E::F32, S::DenseReal, 4)
                            }
                            (NumericElementType::F64, GpuTensorStorage::Real) => {
                                (E::F64, S::DenseReal, 8)
                            }
                            (NumericElementType::F32, GpuTensorStorage::ComplexInterleaved) => {
                                (E::ComplexF32, S::DenseComplexInterleaved, 4)
                            }
                            (NumericElementType::F64, GpuTensorStorage::ComplexInterleaved) => {
                                (E::ComplexF64, S::DenseComplexInterleaved, 8)
                            }
                            _ => unreachable!(),
                        };
                    let mut query = class_preserving_upload_query(vec![ProviderRepresentation {
                        element_type,
                        storage: representation_storage,
                        layout: ProviderLayout::ColumnMajorContiguous,
                        shape: shape.iter().map(|&d| d as u64).collect(),
                        residency: ProviderResidency::Device,
                    }])
                    .unwrap();
                    let evidence = provider
                        .upload_physical_evidence(&query)
                        .expect("native direct-copy evidence");
                    assert_eq!(
                        evidence.output_requested_bytes,
                        (scalar_count * scalar_bytes) as u64
                    );
                    assert_eq!(
                        evidence.host_workspace_bytes,
                        runmat_execution::ResourceByteBound::Known(0)
                    );
                    assert_eq!(
                        evidence.provider_scratch_bytes,
                        runmat_execution::ResourceByteBound::Known(0)
                    );
                    assert_eq!(evidence.completion_queue_slots, 0);
                    query.inputs[0].shape[0] = 2;
                    assert!(provider.upload_physical_evidence(&query).is_none());
                    query.inputs[0].shape[0] = 1;
                    let wrong_storage = if representation_storage == S::DenseReal {
                        S::DenseComplexInterleaved
                    } else {
                        S::DenseReal
                    };
                    query.inputs[0].storage = wrong_storage;
                    query.outputs[0].storage = wrong_storage;
                    assert!(provider.upload_physical_evidence(&query).is_none());
                }
                let handle = provider
                    .upload_numeric(&transfer)
                    .expect("shared native upload");
                assert_eq!(handle.descriptor().element_type, Some(expected_type));
                assert_eq!(handle.descriptor().storage, Some(storage));
                assert_eq!(runmat_accelerate_api::handle_storage(&handle), storage);
                assert_eq!(
                    runmat_accelerate_api::handle_class_identity(&handle),
                    Some(expected_type.class_identity())
                );
                assert_eq!(
                    runmat_accelerate_api::handle_precision(&handle),
                    expected_type.precision()
                );
                assert_eq!(
                    runmat_accelerate_api::handle_integer_type(&handle),
                    expected_type.integer_type()
                );

                let downloaded =
                    block_on(provider.download_numeric(&handle)).expect("shared native download");
                assert_eq!(downloaded.data, data);
                assert_eq!(downloaded.shape, shape);
                assert_eq!(downloaded.storage, storage);

                let wire = handle.wire_descriptor();
                handle.release().expect("release shared numeric buffer");
                assert!(provider.acquire_live(&wire).is_err());
            }
        }
    }

    #[test]
    fn diag_hooks_preserve_native_single_and_wide_integer_storage() {
        let provider = InProcessProvider::new();

        let single = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F32(&[1.25, -2.5]),
                shape: &[1, 2],
                storage: GpuTensorStorage::Real,
            })
            .expect("single upload");
        let single_matrix = provider
            .diag_from_vector(&single, 0)
            .expect("single diagonal construction");
        assert_eq!(
            single_matrix.descriptor().element_type,
            Some(NumericElementType::F32)
        );
        let single_download =
            block_on(provider.download_numeric(&single_matrix)).expect("single diagonal download");
        assert_eq!(
            single_download.data,
            HostNumericDataOwned::F32(vec![1.25, 0.0, 0.0, -2.5])
        );

        let wide_values = [9_007_199_254_740_993, u64::MAX];
        let wide = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::U64(&wide_values),
                shape: &[1, 2],
                storage: GpuTensorStorage::Real,
            })
            .expect("wide integer upload");
        let wide_matrix = provider
            .diag_from_vector(&wide, 0)
            .expect("wide integer diagonal construction");
        assert_eq!(
            wide_matrix.descriptor().element_type,
            Some(NumericElementType::U64)
        );
        let wide_download =
            block_on(provider.download_numeric(&wide_matrix)).expect("wide diagonal download");
        assert_eq!(
            wide_download.data,
            HostNumericDataOwned::U64(vec![wide_values[0], 0, 0, wide_values[1]])
        );

        let extracted = provider
            .diag_extract(&wide_matrix, 0)
            .expect("wide integer diagonal extraction");
        let extracted_download =
            block_on(provider.download_numeric(&extracted)).expect("wide extraction download");
        assert_eq!(
            extracted_download.data,
            HostNumericDataOwned::U64(wide_values.to_vec())
        );

        let mut forged_shape = wide_matrix.wire_descriptor();
        forged_shape.view = forged_shape.view.with_shape(vec![3, 3]);
        assert!(
            provider.acquire_live(&forged_shape).is_err(),
            "forged shape must be rejected before physical storage access"
        );

        for handle in [single, single_matrix, wide, wide_matrix, extracted] {
            handle.release().expect("release diagonal buffer");
        }
    }

    #[test]
    fn triangular_hooks_preserve_native_real_precision_and_input_ownership() {
        let provider = InProcessProvider::new();
        let shape = [2, 3];

        for (input, expected_type, lower, upper) in [
            (
                HostNumericDataOwned::F32(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                NumericElementType::F32,
                HostNumericDataOwned::F32(vec![1.0, 2.0, 0.0, 4.0, 0.0, 0.0]),
                HostNumericDataOwned::F32(vec![0.0, 0.0, 3.0, 0.0, 5.0, 6.0]),
            ),
            (
                HostNumericDataOwned::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                NumericElementType::F64,
                HostNumericDataOwned::F64(vec![1.0, 2.0, 0.0, 4.0, 0.0, 0.0]),
                HostNumericDataOwned::F64(vec![0.0, 0.0, 3.0, 0.0, 5.0, 6.0]),
            ),
        ] {
            let source = provider
                .upload_numeric(&HostNumericTensorView {
                    data: input.as_view(),
                    shape: &shape,
                    storage: GpuTensorStorage::Real,
                })
                .expect("native triangular source upload");
            let lower_handle = block_on(provider.tril(&source, 0)).expect("native tril");
            let upper_handle = block_on(provider.triu(&source, 1)).expect("native triu");

            assert_eq!(lower_handle.descriptor().element_type, Some(expected_type));
            assert_eq!(upper_handle.descriptor().element_type, Some(expected_type));
            assert!(!lower_handle.shares_allocation_with(&source));
            assert!(!upper_handle.shares_allocation_with(&source));
            assert_eq!(
                block_on(provider.download_numeric(&lower_handle))
                    .expect("native tril download")
                    .data,
                lower
            );
            assert_eq!(
                block_on(provider.download_numeric(&upper_handle))
                    .expect("native triu download")
                    .data,
                upper
            );
            assert_eq!(
                block_on(provider.download_numeric(&source))
                    .expect("native triangular source download")
                    .data,
                input
            );

            for handle in [source, lower_handle, upper_handle] {
                handle.release().expect("release triangular buffer");
            }
        }
    }

    #[test]
    fn old_download_projects_native_single_without_storing_an_f64_mirror() {
        let provider = InProcessProvider::new();
        let values = [1.25_f32, -2.5, f32::MAX];
        let handle = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F32(&values),
                shape: &[1, 3],
                storage: GpuTensorStorage::Real,
            })
            .expect("native single upload");

        {
            let guard = numeric_registry()
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            assert_eq!(
                guard.get(&handle),
                Some(&InProcessNumericData::F32(values.to_vec()))
            );
        }
        let projected = block_on(provider.download(&handle)).expect("old single projection");
        assert_eq!(
            projected.data,
            values.into_iter().map(f64::from).collect::<Vec<_>>()
        );
        assert!(matches!(
            numeric_registry()
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .get(&handle),
            Some(InProcessNumericData::F32(_))
        ));
        handle.release().expect("release native single buffer");
    }

    #[test]
    fn gather_linear_keeps_native_single_physical_storage() {
        let provider = InProcessProvider::new();
        let input = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F32(&[1.25, -2.5, 3.75]),
                shape: &[1, 3],
                storage: GpuTensorStorage::Real,
            })
            .expect("native single input");
        let selected = provider
            .gather_linear(&input, &[2, 0, 2], &[3, 1])
            .expect("native single gather");
        assert_eq!(
            block_on(provider.download_numeric(&selected))
                .expect("selected values")
                .data,
            HostNumericDataOwned::F32(vec![3.75, 1.25, 3.75])
        );
        assert!(matches!(
            numeric_registry()
                .lock_for(provider.device_id)
                .expect("numeric registry")
                .get(&selected),
            Some(InProcessNumericData::F32(_))
        ));
        assert!(provider.gather_linear(&input, &[3], &[1, 1]).is_err());
        assert!(provider.gather_linear(&input, &[0], &[2, 1]).is_err());
        selected.release().expect("release gathered output");
        input.release().expect("release input");
    }

    #[test]
    fn conv1d_valid_empty_kernel_returns_signal_length_zeros() {
        let provider = InProcessProvider::new();
        let signal = provider
            .upload(&HostTensorView {
                data: &[1.0, 2.0, 3.0],
                shape: &[3, 1],
            })
            .unwrap();
        let kernel = provider
            .upload(&HostTensorView {
                data: &[],
                shape: &[0, 1],
            })
            .unwrap();
        let output = provider
            .conv1d(
                &signal,
                &kernel,
                ProviderConv1dOptions {
                    mode: ProviderConvMode::Valid,
                    orientation: ProviderConvOrientation::Column,
                },
            )
            .unwrap();
        let output = block_on(provider.download(&output)).unwrap();
        assert_eq!(output.shape, vec![3, 1]);
        assert_eq!(output.data, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn conv1d_same_even_kernel_uses_matlab_alignment() {
        let provider = InProcessProvider::new();
        let signal = provider
            .upload(&HostTensorView {
                data: &[1.0, 2.0, 3.0, 4.0, 5.0],
                shape: &[1, 5],
            })
            .unwrap();
        let kernel = provider
            .upload(&HostTensorView {
                data: &[1.0, 2.0, 3.0, 4.0],
                shape: &[1, 4],
            })
            .unwrap();
        let output = provider
            .conv1d(
                &signal,
                &kernel,
                ProviderConv1dOptions {
                    mode: ProviderConvMode::Same,
                    orientation: ProviderConvOrientation::Row,
                },
            )
            .unwrap();
        let output = block_on(provider.download(&output)).unwrap();
        assert_eq!(output.shape, vec![1, 5]);
        assert_eq!(output.data, vec![10.0, 20.0, 30.0, 34.0, 31.0]);
    }

    #[test]
    fn simple_provider_broadcast_canonicalizes_one_dimensional_row_shorthand() {
        let provider = InProcessProvider::new();
        let left = provider
            .allocate_tensor(vec![1.0, 2.0, 3.0], vec![3])
            .unwrap();
        let right = provider
            .allocate_tensor(vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0], vec![1, 3, 2])
            .unwrap();
        let output = block_on(provider.elem_add(&left, &right)).expect("row shorthand broadcast");
        assert_eq!(output.shape(), &[1, 3, 2]);
        assert_eq!(
            block_on(provider.download(&output)).unwrap().data,
            vec![11.0, 22.0, 33.0, 41.0, 52.0, 63.0]
        );
        assert_eq!(output.physical().storage(), GpuTensorStorage::Real);
    }

    #[test]
    fn float_result_materializer_rejects_native_integers() {
        let scalar = tensor_from_value("qr", Value::Int(IntValue::U64(u64::MAX)))
            .expect_err("wide integer scalar must not use f64");
        assert!(scalar.to_string().contains("typed provider result path"));

        let tensor = Tensor::new_integer(IntegerStorage::I64(vec![i64::MIN, i64::MAX]), vec![1, 2])
            .expect("integer tensor");
        let tensor = tensor_from_value("qr", Value::Tensor(tensor))
            .expect_err("integer tensor must not use f64");
        assert!(tensor.to_string().contains("typed provider result path"));
    }

    fn complex_handle(
        provider: &InProcessProvider,
        values: &[(f64, f64)],
        shape: &[usize],
    ) -> GpuTensorHandle {
        let mut interleaved = Vec::with_capacity(values.len() * 2);
        for &(re, im) in values {
            interleaved.push(re);
            interleaved.push(im);
        }
        let handle = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F64(&interleaved),
                shape,
                storage: GpuTensorStorage::ComplexInterleaved,
            })
            .expect("upload complex");
        handle
    }

    fn real_handle(
        provider: &InProcessProvider,
        values: &[f64],
        shape: &[usize],
    ) -> GpuTensorHandle {
        provider
            .upload(&HostTensorView {
                data: values,
                shape,
            })
            .expect("upload real")
    }

    #[test]
    fn inprocess_native_integer_sum_prod_hooks_preserve_class() {
        let provider = InProcessProvider::new();
        let handle = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::I8(&[100, 50, -20, 3]),
                shape: &[2, 2],
            })
            .expect("upload native integer");
        let sum = block_on(provider.reduce_integer_sum_native_dim(&handle, 0))
            .expect("native integer sum dim");
        let prod = block_on(provider.reduce_integer_prod_native(&handle))
            .expect("native integer prod")
            .expect("provider accepted numerical operation");
        assert_eq!(
            block_on(provider.download_integer(&sum))
                .expect("download sum")
                .data,
            HostIntegerDataOwned::I8(vec![127, -17])
        );
        assert_eq!(
            block_on(provider.download_integer(&prod))
                .expect("download prod")
                .data,
            HostIntegerDataOwned::I8(vec![-128])
        );
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&sum),
            Some(runmat_accelerate_api::IntegerElementType::I8)
        );
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&prod),
            Some(runmat_accelerate_api::IntegerElementType::I8)
        );
    }

    #[test]
    fn inprocess_integer_shape_moves_stay_exact_and_out_of_f64_registry() {
        let provider = InProcessProvider::new();
        let input = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::U64(&[
                    u64::MAX,
                    (1_u64 << 63) + 1,
                    (1_u64 << 63) + 3,
                    7,
                ]),
                shape: &[2, 2],
            })
            .expect("upload exact uint64");

        let permuted = provider
            .permute(&input, &[1, 0])
            .expect("permute")
            .expect("supported");
        let flipped = provider
            .flip(&permuted, &[0])
            .expect("flip")
            .expect("admitted flip");
        let shifted = provider.circshift(&flipped, &[1, 0]).expect("circshift");
        let tiled = provider
            .repmat(&shifted, &[1, 2])
            .expect("repmat")
            .expect("supported");

        for handle in [&permuted, &flipped, &shifted, &tiled] {
            assert_eq!(
                runmat_accelerate_api::handle_integer_type(handle),
                Some(IntegerElementType::U64)
            );
            assert!(
                registry(provider.device_id())
                    .lock()
                    .unwrap()
                    .get(handle)
                    .is_none(),
                "integer shape operation must not allocate an f64 mirror"
            );
        }
        assert_eq!(permuted.shape(), vec![2, 2]);
        assert_eq!(shifted.shape(), vec![2, 2]);
        assert_eq!(tiled.shape(), vec![2, 4]);
        assert_eq!(
            block_on(provider.download_integer(&tiled))
                .expect("download exact uint64 shape result")
                .data,
            HostIntegerDataOwned::U64(vec![
                u64::MAX,
                (1_u64 << 63) + 3,
                (1_u64 << 63) + 1,
                7,
                u64::MAX,
                (1_u64 << 63) + 3,
                (1_u64 << 63) + 1,
                7
            ])
        );
        let complex = provider
            .upload_numeric_raw(&HostNumericTensorView {
                data: HostNumericDataView::F32(&[1.0, 7.0, 2.0, 8.0]),
                shape: &[1, 2],
                storage: GpuTensorStorage::ComplexInterleaved,
            })
            .unwrap();
        let tiled = provider.repmat(&complex, &[2]).unwrap().unwrap();
        assert_eq!(tiled.shape(), &[2, 4]);
        assert_eq!(tiled.physical().element_type(), NumericElementType::F32);
        assert_eq!(
            block_on(provider.download_numeric(&tiled)).unwrap().data,
            HostNumericDataOwned::F32(vec![
                1.0, 7.0, 1.0, 7.0, 2.0, 8.0, 2.0, 8.0, 1.0, 7.0, 1.0, 7.0, 2.0, 8.0, 2.0, 8.0
            ])
        );
        let permuted = provider.permute(&complex, &[1, 0]).unwrap().unwrap();
        assert_eq!(permuted.shape(), &[2, 1]);
        assert_eq!(
            block_on(provider.download_numeric(&permuted)).unwrap().data,
            HostNumericDataOwned::F32(vec![1.0, 7.0, 2.0, 8.0])
        );
        let logical = provider
            .upload_logical_raw(&runmat_accelerate_api::HostLogicalTensorView {
                data: &[1, 0],
                shape: &[1, 2],
            })
            .unwrap();
        for output in [
            provider.permute(&logical, &[1, 0]).unwrap().unwrap(),
            provider.repmat(&logical, &[2, 1]).unwrap().unwrap(),
        ] {
            assert!(output.view().is_logical());
            assert_eq!(
                output.physical().element_type(),
                logical.physical().element_type()
            );
        }
    }

    #[test]
    fn inprocess_trapezoid_virtual_axes_preserve_shape_complexity_and_empty_storage() {
        let provider = InProcessProvider::new();
        for (data, shape) in [(&[1., 2., 3., 4.][..], &[1, 2][..]), (&[][..], &[0, 2][..])] {
            let input = provider
                .upload_numeric(&runmat_accelerate_api::HostNumericTensorView {
                    data: runmat_accelerate_api::HostNumericDataView::F64(data),
                    shape,
                    storage: GpuTensorStorage::ComplexInterleaved,
                })
                .unwrap();
            for dimension in [2, usize::MAX] {
                for output in [
                    provider.trapz_dim(&input, dimension, ProviderTrapezoidSpacing::Unit),
                    provider.cumtrapz_dim(&input, dimension, ProviderTrapezoidSpacing::Unit),
                ] {
                    let output = output.unwrap().expect("virtual-axis provider route");
                    assert_eq!(output.shape(), shape);
                    assert_eq!(
                        runmat_accelerate_api::handle_precision(&output),
                        runmat_accelerate_api::handle_precision(&input)
                    );
                    let host = futures::executor::block_on(provider.download(&output)).unwrap();
                    assert_eq!(host.storage, GpuTensorStorage::ComplexInterleaved);
                    assert_eq!(host.data, vec![0.; data.len()]);
                    output.release().unwrap();
                }
            }
            input.release().unwrap();
        }
    }

    #[test]
    fn inprocess_ordinary_sum_is_floating_while_native_integer_sum_saturates() {
        let provider = InProcessProvider::new();
        let input = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::U64(&[(1_u64 << 63) + 1, (1_u64 << 63) + 3, 7, 9]),
                shape: &[2, 2],
            })
            .expect("upload uint64");

        let sum = block_on(provider.reduce_sum(&input)).expect("ordinary uint64 sum");
        let native_sum =
            block_on(provider.reduce_integer_sum_native(&input)).expect("native uint64 sum");
        assert!(block_on(provider.reduce_prod(&input)).unwrap().is_none());
        let product = block_on(provider.reduce_integer_prod_native(&input))
            .expect("native uint64 product")
            .expect("provider accepted numerical operation");
        let mean = block_on(provider.reduce_mean_dim(&input, 0))
            .expect("public uint64 mean")
            .expect("admitted integer mean");

        assert_eq!(runmat_accelerate_api::handle_integer_type(&sum), None);
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&native_sum),
            Some(IntegerElementType::U64)
        );
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&product),
            Some(IntegerElementType::U64)
        );
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&mean),
            Some(IntegerElementType::U64)
        );
        assert_eq!(
            block_on(provider.download_numeric(&sum))
                .expect("download ordinary uint64 sum")
                .data,
            HostNumericDataOwned::F64(vec![2.0 * ((1_u64 << 63) as f64)])
        );
        assert_eq!(
            block_on(provider.download_integer(&native_sum))
                .expect("download native uint64 sum")
                .data,
            HostIntegerDataOwned::U64(vec![u64::MAX])
        );
        assert_eq!(
            block_on(provider.download_integer(&product))
                .expect("download uint64 product")
                .data,
            HostIntegerDataOwned::U64(vec![u64::MAX])
        );
        assert_eq!(
            block_on(provider.download_integer(&mean))
                .expect("download uint64 mean")
                .data,
            HostIntegerDataOwned::U64(vec![(1_u64 << 63) + 2, 8])
        );
    }

    #[test]
    fn inprocess_integer_extrema_hooks_keep_wide_values_resident_and_exact() {
        let provider = InProcessProvider::new();
        let unsigned = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::U64(&[u64::MAX, 1_u64 << 63, 9, 7]),
                shape: &[2, 2],
            })
            .expect("upload uint64 extrema input");
        let signed = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::I64(&[i64::MIN, -7, i64::MAX, 3]),
                shape: &[2, 2],
            })
            .expect("upload int64 extrema input");
        let downloads_before = provider.telemetry_snapshot().download_bytes;

        let min = block_on(provider.reduce_min_dim(&unsigned, 0)).expect("uint64 min");
        let max = block_on(provider.reduce_max_dim(&signed, 1)).expect("int64 max");

        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&min.values),
            Some(IntegerElementType::U64)
        );
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&max.values),
            Some(IntegerElementType::I64)
        );
        assert_eq!(
            provider.telemetry_snapshot().download_bytes,
            downloads_before
        );
        assert_eq!(
            block_on(provider.download_integer(&min.values))
                .expect("download uint64 min")
                .data,
            HostIntegerDataOwned::U64(vec![1_u64 << 63, 7])
        );
        assert_eq!(
            block_on(provider.download_integer(&max.values))
                .expect("download int64 max")
                .data,
            HostIntegerDataOwned::I64(vec![i64::MAX, 3])
        );
        assert_eq!(
            block_on(provider.download(&min.indices))
                .expect("download min indices")
                .data,
            vec![2.0, 2.0]
        );
        assert_eq!(
            block_on(provider.download(&max.indices))
                .expect("download max indices")
                .data,
            vec![2.0, 2.0]
        );
    }

    #[test]
    fn inprocess_native_integer_sum_prod_hooks_reduce_nd_shapes() {
        let provider = InProcessProvider::new();
        let values: Vec<u16> = (1..=12).collect();
        let handle = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::U16(&values),
                shape: &[2, 3, 2],
            })
            .expect("upload native integer ndarray");
        let sum_pages = block_on(provider.reduce_integer_sum_native_dim(&handle, 2))
            .expect("sum across third dimension");
        let sum_all =
            block_on(provider.reduce_integer_sum_native(&handle)).expect("sum across all dims");
        let prod_all = block_on(provider.reduce_integer_prod_native(&handle))
            .expect("prod across all dims")
            .expect("provider accepted numerical operation");
        assert_eq!(
            block_on(provider.download_integer(&sum_pages))
                .expect("download page sums")
                .data,
            HostIntegerDataOwned::U16(vec![8, 10, 12, 14, 16, 18])
        );
        assert_eq!(sum_pages.shape(), vec![2, 3, 1]);
        assert_eq!(
            block_on(provider.download_integer(&sum_all))
                .expect("download global sum")
                .data,
            HostIntegerDataOwned::U16(vec![78])
        );
        assert_eq!(sum_all.shape(), vec![1, 1, 1]);
        assert_eq!(
            block_on(provider.download_integer(&prod_all))
                .expect("download global product")
                .data,
            HostIntegerDataOwned::U16(vec![u16::MAX])
        );
        assert_eq!(prod_all.shape(), vec![1, 1, 1]);
    }

    #[test]
    fn inprocess_native_integer_cumulative_hooks_preserve_class_and_direction() {
        let provider = InProcessProvider::new();
        let handle = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::I8(&[120, 10, 2, 4, -5, 3]),
                shape: &[3, 2],
            })
            .expect("upload native integer");
        let forward =
            block_on(provider.integer_cumsum_scan(&handle, 0, ProviderScanDirection::Forward))
                .unwrap()
                .expect("integer cumsum");
        let reverse =
            block_on(provider.integer_cumprod_scan(&handle, 0, ProviderScanDirection::Reverse))
                .unwrap()
                .expect("integer cumprod reverse");
        assert_eq!(
            block_on(provider.download_integer(&forward))
                .expect("download cumsum")
                .data,
            HostIntegerDataOwned::I8(vec![120, 127, 127, 4, -1, 2])
        );
        assert_eq!(
            block_on(provider.download_integer(&reverse))
                .expect("download cumprod")
                .data,
            HostIntegerDataOwned::I8(vec![127, 20, 2, -60, -15, 3])
        );
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&forward),
            Some(runmat_accelerate_api::IntegerElementType::I8)
        );
        assert_eq!(
            runmat_accelerate_api::handle_integer_type(&reverse),
            Some(runmat_accelerate_api::IntegerElementType::I8)
        );
    }

    #[test]
    fn inprocess_native_integer_cumulative_extrema_return_indices() {
        let provider = InProcessProvider::new();
        let handle = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::U16(&[4, 2, 2, 7, 3, 7, 9, 9, 1, 8, 8, 0]),
                shape: &[2, 3, 2],
            })
            .expect("upload native integer ndarray");
        let mins = block_on(provider.integer_cummin_scan(
            &handle,
            1,
            ProviderScanDirection::Forward,
            runmat_accelerate_api::ProviderExtremaDemand::ValuesOnly,
        ))
        .unwrap()
        .expect("integer cummin");
        let maxes = block_on(provider.integer_cummax_scan(
            &handle,
            2,
            ProviderScanDirection::Reverse,
            runmat_accelerate_api::ProviderExtremaDemand::ValuesOnly,
        ))
        .unwrap()
        .expect("integer cummax reverse");
        assert_eq!(
            block_on(provider.download_integer(&mins.values))
                .expect("download cummin values")
                .data,
            HostIntegerDataOwned::U16(vec![4, 2, 2, 2, 2, 2, 9, 9, 1, 8, 1, 0])
        );
        assert_eq!(mins.values.shape(), vec![2, 3, 2]);
        assert_eq!(
            registry(provider.device_id())
                .lock()
                .unwrap()
                .get(&mins.indices)
                .cloned()
                .expect("cummin indices"),
            vec![1.0, 1.0, 2.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0]
        );
        assert_eq!(
            block_on(provider.download_integer(&maxes.values))
                .expect("download cummax values")
                .data,
            HostIntegerDataOwned::U16(vec![9, 9, 2, 8, 8, 7, 9, 9, 1, 8, 8, 0])
        );
        assert_eq!(
            registry(provider.device_id())
                .lock()
                .unwrap()
                .get(&maxes.indices)
                .cloned()
                .expect("cummax indices"),
            vec![2.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
        );
    }

    #[test]
    fn inprocess_native_integer_mean_preserves_64bit_precision_and_vecdim_rounding() {
        let provider = InProcessProvider::new();
        let large = 1_u64 << 63;
        let unsigned = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::U64(&[large + 1, large + 3, 7, 9]),
                shape: &[2, 2],
            })
            .expect("upload uint64 mean input");
        let signed = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::I64(&[-2, -3, 10, 13]),
                shape: &[2, 2],
            })
            .expect("upload int64 mean input");
        let vecdim_input = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::I16(&[1, 1, 1, 3]),
                shape: &[2, 2],
            })
            .expect("upload int16 vecdim mean input");
        let unsigned_dim0 = block_on(provider.reduce_integer_mean_native_dim(&unsigned, 0))
            .expect("uint64 mean dim 0");
        let signed_dim0 = block_on(provider.reduce_integer_mean_native_dim(&signed, 0))
            .expect("int64 mean dim 0");
        let vecdim = block_on(provider.reduce_integer_mean_native_dims(&vecdim_input, &[0, 1]))
            .expect("int16 mean vecdim");
        assert_eq!(
            block_on(provider.download_integer(&unsigned_dim0))
                .expect("download uint64 mean")
                .data,
            HostIntegerDataOwned::U64(vec![large + 2, 8])
        );
        assert_eq!(
            block_on(provider.download_integer(&signed_dim0))
                .expect("download int64 mean")
                .data,
            HostIntegerDataOwned::I64(vec![-3, 12])
        );
        assert_eq!(
            block_on(provider.download_integer(&vecdim))
                .expect("download vecdim mean")
                .data,
            HostIntegerDataOwned::I16(vec![2])
        );
        assert_eq!(vecdim.shape(), vec![1, 1]);
    }

    #[test]
    fn inprocess_native_integer_mean_covers_all_classes_and_empty_reductions() {
        let provider = InProcessProvider::new();
        macro_rules! check {
            ($view:ident, $owned:ident, $ty:ty, $element_type:expr) => {{
                let values: [$ty; 4] = [1 as $ty, 2 as $ty, 3 as $ty, 4 as $ty];
                let input = provider
                    .upload_integer(&HostIntegerTensorView {
                        data: HostIntegerDataView::$view(&values),
                        shape: &[2, 2],
                    })
                    .expect("upload integer mean values");
                let dim0 = block_on(provider.reduce_integer_mean_native_dim(&input, 0))
                    .expect("mean dim 0");
                let dim1 = block_on(provider.reduce_integer_mean_native_dim(&input, 1))
                    .expect("mean dim 1");
                let global =
                    block_on(provider.reduce_integer_mean_native(&input)).expect("mean global");
                assert_eq!(
                    block_on(provider.download_integer(&dim0))
                        .expect("download mean dim 0")
                        .data,
                    HostIntegerDataOwned::$owned(vec![2 as $ty, 4 as $ty])
                );
                assert_eq!(
                    block_on(provider.download_integer(&dim1))
                        .expect("download mean dim 1")
                        .data,
                    HostIntegerDataOwned::$owned(vec![2 as $ty, 3 as $ty])
                );
                assert_eq!(
                    block_on(provider.download_integer(&global))
                        .expect("download global mean")
                        .data,
                    HostIntegerDataOwned::$owned(vec![3 as $ty])
                );
                assert_eq!(dim0.shape(), vec![1, 2]);
                assert_eq!(dim1.shape(), vec![2, 1]);
                assert_eq!(global.shape(), vec![1, 1]);
                assert_eq!(
                    runmat_accelerate_api::handle_integer_type(&dim0),
                    Some($element_type)
                );
                assert_eq!(
                    runmat_accelerate_api::handle_integer_type(&global),
                    Some($element_type)
                );

                let empty_values: [$ty; 0] = [];
                let empty = provider
                    .upload_integer(&HostIntegerTensorView {
                        data: HostIntegerDataView::$view(&empty_values),
                        shape: &[0, 3],
                    })
                    .expect("upload empty integer mean values");
                let empty_dim0 = block_on(provider.reduce_integer_mean_native_dim(&empty, 0))
                    .expect("mean empty dim 0");
                assert_eq!(empty_dim0.shape(), vec![1, 3]);
                assert_eq!(
                    block_on(provider.download_integer(&empty_dim0))
                        .expect("download empty mean")
                        .data,
                    HostIntegerDataOwned::$owned(vec![0 as $ty, 0 as $ty, 0 as $ty])
                );
                assert_eq!(
                    runmat_accelerate_api::handle_integer_type(&empty_dim0),
                    Some($element_type)
                );
            }};
        }

        check!(I8, I8, i8, IntegerElementType::I8);
        check!(I16, I16, i16, IntegerElementType::I16);
        check!(I32, I32, i32, IntegerElementType::I32);
        check!(I64, I64, i64, IntegerElementType::I64);
        check!(U8, U8, u8, IntegerElementType::U8);
        check!(U16, U16, u16, IntegerElementType::U16);
        check!(U32, U32, u32, IntegerElementType::U32);
        check!(U64, U64, u64, IntegerElementType::U64);
    }

    #[test]
    fn inprocess_integer_cast_covers_all_target_classes_and_exact_native_inputs() {
        let provider = InProcessProvider::new();
        let real = provider
            .upload(&HostTensorView {
                data: &[-129.6, -1.0, 4.4, 5.6, f64::NAN, f64::INFINITY],
                shape: &[2, 3],
            })
            .expect("upload real cast input");
        let signed = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::I64(&[-1, 0, i64::MAX]),
                shape: &[1, 3],
            })
            .expect("upload signed integer cast input");
        let unsigned = provider
            .upload_integer(&HostIntegerTensorView {
                data: HostIntegerDataView::U64(&[0, 1_u64 << 63, u64::MAX]),
                shape: &[1, 3],
            })
            .expect("upload unsigned integer cast input");

        macro_rules! check_real {
            ($target:expr, $owned:ident, $expected:expr) => {{
                let output = block_on(provider.cast_to_integer(&real, $target))
                    .expect("resident real-to-integer cast");
                assert_eq!(
                    runmat_accelerate_api::handle_integer_type(&output),
                    Some($target)
                );
                assert_eq!(output.shape(), vec![2, 3]);
                assert_eq!(
                    block_on(provider.download_integer(&output))
                        .expect("download integer cast")
                        .data,
                    HostIntegerDataOwned::$owned($expected)
                );
            }};
        }

        check_real!(
            IntegerElementType::I8,
            I8,
            vec![i8::MIN, -1, 4, 6, 0, i8::MAX]
        );
        check_real!(
            IntegerElementType::I16,
            I16,
            vec![-130, -1, 4, 6, 0, i16::MAX]
        );
        check_real!(
            IntegerElementType::I32,
            I32,
            vec![-130, -1, 4, 6, 0, i32::MAX]
        );
        check_real!(
            IntegerElementType::I64,
            I64,
            vec![-130, -1, 4, 6, 0, i64::MAX]
        );
        check_real!(IntegerElementType::U8, U8, vec![0, 0, 4, 6, 0, u8::MAX]);
        check_real!(IntegerElementType::U16, U16, vec![0, 0, 4, 6, 0, u16::MAX]);
        check_real!(IntegerElementType::U32, U32, vec![0, 0, 4, 6, 0, u32::MAX]);
        check_real!(IntegerElementType::U64, U64, vec![0, 0, 4, 6, 0, u64::MAX]);

        let to_u64 = block_on(provider.cast_to_integer(&signed, IntegerElementType::U64))
            .expect("resident int64-to-uint64 cast");
        let to_i64 = block_on(provider.cast_to_integer(&unsigned, IntegerElementType::I64))
            .expect("resident uint64-to-int64 cast");
        assert_eq!(
            block_on(provider.download_integer(&to_u64))
                .expect("download uint64")
                .data,
            HostIntegerDataOwned::U64(vec![0, 0, i64::MAX as u64])
        );
        assert_eq!(
            block_on(provider.download_integer(&to_i64))
                .expect("download int64")
                .data,
            HostIntegerDataOwned::I64(vec![0, i64::MAX, i64::MAX])
        );
    }

    #[test]
    fn inprocess_handles_keep_provider_device_identity() {
        runmat_accelerate_api::clear_provider();
        let provider_a: &'static InProcessProvider = Box::leak(Box::new(InProcessProvider::new()));
        let provider_b: &'static InProcessProvider = Box::leak(Box::new(InProcessProvider::new()));

        unsafe {
            runmat_accelerate_api::register_provider(provider_a);
            runmat_accelerate_api::register_provider(provider_b);
        }

        let handle_a = real_handle(provider_a, &[1.0, 2.0], &[2, 1]);
        let handle_b = real_handle(provider_b, &[3.0, 4.0], &[2, 1]);

        assert_ne!(provider_a.device_id(), provider_b.device_id());
        assert_eq!(handle_a.device_id(), provider_a.device_id());
        assert_eq!(handle_b.device_id(), provider_b.device_id());
        assert_eq!(
            runmat_accelerate_api::provider_for_handle(&handle_a)
                .expect("provider for first handle")
                .device_id(),
            provider_a.device_id()
        );
        assert_eq!(
            runmat_accelerate_api::provider_for_handle(&handle_b)
                .expect("provider for second handle")
                .device_id(),
            provider_b.device_id()
        );

        runmat_accelerate_api::clear_provider();
    }

    #[test]
    fn inprocess_rejects_foreign_live_handles_without_retiring_either_owner() {
        let provider = InProcessProvider::new();
        let handle = real_handle(&provider, &[1.0, 2.0], &[2, 1]);
        let other = InProcessProvider::new();
        let foreign = real_handle(&other, &[3.0, 4.0], &[2, 1]);
        assert!(block_on(provider.download(&foreign)).is_err());
        assert!(provider.acquire_live(&foreign.wire_descriptor()).is_err());
        assert_eq!(block_on(other.download(&foreign)).unwrap().data, [3.0, 4.0]);
        block_on(provider.download(&handle)).expect("the locally owned buffer must remain live");
        handle.release().expect("release local handle");
    }

    fn assert_complex_close(
        provider: &InProcessProvider,
        handle: &GpuTensorHandle,
        expected: &[(f64, f64)],
        expected_shape: &[usize],
    ) {
        assert_eq!(
            runmat_accelerate_api::handle_storage(handle),
            GpuTensorStorage::ComplexInterleaved
        );
        let host = block_on(provider.download(handle)).expect("download complex");
        assert_eq!(host.storage, GpuTensorStorage::ComplexInterleaved);
        assert_eq!(host.shape, expected_shape);
        assert_eq!(host.data.len(), expected.len() * 2);
        for (idx, &(re, im)) in expected.iter().enumerate() {
            assert!(
                (host.data[idx * 2] - re).abs() < 1e-12,
                "real lane {idx}: got {}, expected {re}",
                host.data[idx * 2]
            );
            assert!(
                (host.data[idx * 2 + 1] - im).abs() < 1e-12,
                "imag lane {idx}: got {}, expected {im}",
                host.data[idx * 2 + 1]
            );
        }
    }

    fn assert_real_close(
        provider: &InProcessProvider,
        handle: &GpuTensorHandle,
        expected: &[f64],
        expected_shape: &[usize],
    ) {
        assert_eq!(
            runmat_accelerate_api::handle_storage(handle),
            GpuTensorStorage::Real
        );
        let host = block_on(provider.download(handle)).expect("download real");
        assert_eq!(host.storage, GpuTensorStorage::Real);
        assert_eq!(host.shape, expected_shape);
        assert_eq!(host.data.len(), expected.len());
        for (idx, (&actual, &expected)) in host.data.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-12,
                "lane {idx}: got {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn moving_window_provider_reduces_count_windows_without_download_fallback() {
        let provider = InProcessProvider::new();
        let input = real_handle(&provider, &[1.0, 2.0, f64::NAN, 4.0], &[1, 4]);
        let sum = block_on(provider.moving_window(&ProviderMovingWindowRequest {
            input: &input,
            output_shape: &[1, 4],
            dim: 1,
            before: 1,
            after: 1,
            op: ProviderMovingWindowOp::Sum,
            endpoints: ProviderMovingWindowEndpoints::Shrink,
            nan_mode: ProviderNanMode::Omit,
            normalization: ProviderStdNormalization::Sample,
        }))
        .expect("movsum provider");
        assert_real_close(&provider, &sum, &[3.0, 3.0, 6.0, 4.0], &[1, 4]);

        let var_input = real_handle(&provider, &[1.0, 2.0], &[1, 2]);
        let var = block_on(provider.moving_window(&ProviderMovingWindowRequest {
            input: &var_input,
            output_shape: &[1, 2],
            dim: 1,
            before: 1,
            after: 1,
            op: ProviderMovingWindowOp::Var,
            endpoints: ProviderMovingWindowEndpoints::Fill(0.0),
            nan_mode: ProviderNanMode::Include,
            normalization: ProviderStdNormalization::Sample,
        }))
        .expect("movvar provider");
        assert_real_close(&provider, &var, &[1.0, 1.0], &[1, 2]);

        let median_input = real_handle(&provider, &[1.0, f64::NAN, 3.0, 9.0], &[1, 4]);
        let median = block_on(provider.moving_window(&ProviderMovingWindowRequest {
            input: &median_input,
            output_shape: &[1, 4],
            dim: 1,
            before: 1,
            after: 1,
            op: ProviderMovingWindowOp::Median,
            endpoints: ProviderMovingWindowEndpoints::Shrink,
            nan_mode: ProviderNanMode::Omit,
            normalization: ProviderStdNormalization::Sample,
        }))
        .expect("movmedian provider");
        assert_real_close(&provider, &median, &[1.0, 2.0, 6.0, 6.0], &[1, 4]);
    }

    #[test]
    fn ndgrid_expands_resident_axes_column_major() {
        let provider = InProcessProvider::new();
        let x = real_handle(&provider, &[1.0, 2.0], &[1, 2]);
        let y = real_handle(&provider, &[10.0, 20.0, 30.0], &[3, 1]);
        let axes = [
            ProviderNdgridAxis { handle: &x },
            ProviderNdgridAxis { handle: &y },
        ];

        let result = provider
            .ndgrid(&ProviderNdgridRequest {
                axes: &axes,
                output_shape: &[2, 3],
                output_count: 2,
            })
            .expect("ndgrid");

        assert_eq!(result.outputs.len(), 2);
        assert_real_close(
            &provider,
            &result.outputs[0],
            &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
            &[2, 3],
        );
        assert_real_close(
            &provider,
            &result.outputs[1],
            &[10.0, 10.0, 20.0, 20.0, 30.0, 30.0],
            &[2, 3],
        );
    }

    #[test]
    fn ndgrid_preserves_native_single_storage_without_side_metadata() {
        let provider = InProcessProvider::new();
        let x_values = [1.25_f32, 2.5];
        let y_values = [10.0_f32, 20.0, 30.0];
        let x = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F32(&x_values),
                shape: &[1, 2],
                storage: GpuTensorStorage::Real,
            })
            .expect("upload native single x");
        let y = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F32(&y_values),
                shape: &[3, 1],
                storage: GpuTensorStorage::Real,
            })
            .expect("upload native single y");
        let axes = [
            ProviderNdgridAxis { handle: &x },
            ProviderNdgridAxis { handle: &y },
        ];
        let result = provider
            .ndgrid(&ProviderNdgridRequest {
                axes: &axes,
                output_shape: &[2, 3],
                output_count: 2,
            })
            .expect("native single ndgrid");

        for output in &result.outputs {
            assert_eq!(
                output.descriptor().element_type,
                Some(NumericElementType::F32)
            );
            assert_eq!(output.descriptor().storage, Some(GpuTensorStorage::Real));
        }
        let x_output = block_on(provider.download_numeric(&result.outputs[0]))
            .expect("download native single x grid");
        let y_output = block_on(provider.download_numeric(&result.outputs[1]))
            .expect("download native single y grid");
        assert_eq!(
            x_output.data,
            HostNumericDataOwned::F32(vec![1.25, 2.5, 1.25, 2.5, 1.25, 2.5])
        );
        assert_eq!(
            y_output.data,
            HostNumericDataOwned::F32(vec![10.0, 10.0, 20.0, 20.0, 30.0, 30.0])
        );
    }

    #[test]
    fn interp1_evaluates_resident_linear_series() {
        let provider = InProcessProvider::new();
        let x = real_handle(&provider, &[1.0, 2.0, 3.0], &[1, 3]);
        let y = real_handle(&provider, &[10.0, 20.0, 40.0, 100.0, 200.0, 400.0], &[3, 2]);
        let xq = real_handle(&provider, &[1.2, 2.5], &[1, 2]);
        let output_shape = [1, 2, 2];

        let result = block_on(provider.interp1(&ProviderInterp1Request {
            x: &x,
            y: &y,
            xq: &xq,
            sample_len: 3,
            series_count: 2,
            query_len: 2,
            output_shape: &output_shape,
            method: ProviderInterp1Method::Linear,
            extrapolation: ProviderInterp1Extrapolation::Nan,
            extrapolation_value: f64::NAN,
        }))
        .expect("interp1");

        assert_real_close(
            &provider,
            &result,
            &[12.0, 30.0, 120.0, 300.0],
            &output_shape,
        );
    }

    #[test]
    fn black_scholes_price_expands_resident_inputs() {
        let provider = InProcessProvider::new();
        let shape = [1, 2];
        let price = real_handle(&provider, &[100.0, 105.0], &shape);
        let strike = real_handle(&provider, &[95.0, 95.0], &shape);
        let rate = real_handle(&provider, &[0.10], &[1, 1]);
        let time = real_handle(&provider, &[0.25], &[1, 1]);
        let volatility = real_handle(&provider, &[0.50], &[1, 1]);
        let yield_rate = real_handle(&provider, &[0.0], &[1, 1]);
        let scalar_shape = [1, 1];
        let scalar_strides = compute_strides(&scalar_shape);
        let vector_strides = compute_strides(&shape);
        let inputs = [
            ProviderBlackScholesPriceInput {
                handle: &price,
                shape: &shape,
                strides: &vector_strides,
            },
            ProviderBlackScholesPriceInput {
                handle: &strike,
                shape: &shape,
                strides: &vector_strides,
            },
            ProviderBlackScholesPriceInput {
                handle: &rate,
                shape: &scalar_shape,
                strides: &scalar_strides,
            },
            ProviderBlackScholesPriceInput {
                handle: &time,
                shape: &scalar_shape,
                strides: &scalar_strides,
            },
            ProviderBlackScholesPriceInput {
                handle: &volatility,
                shape: &scalar_shape,
                strides: &scalar_strides,
            },
            ProviderBlackScholesPriceInput {
                handle: &yield_rate,
                shape: &scalar_shape,
                strides: &scalar_strides,
            },
        ];

        let result = provider
            .black_scholes_price(&ProviderBlackScholesPriceRequest {
                inputs: &inputs,
                output_shape: &shape,
                len: 2,
            })
            .expect("black scholes price");

        assert_real_close(
            &provider,
            &result.call,
            &[13.695272738608132, 17.20102099239761],
            &shape,
        );
        assert_real_close(
            &provider,
            &result.put,
            &[6.3497143812997265, 4.855462635089204],
            &shape,
        );
    }

    #[test]
    fn adam_update_returns_resident_optimizer_state() {
        let provider = InProcessProvider::new();
        let shape = [1, 3];
        let parameters = real_handle(&provider, &[1.0, 2.0, 3.0], &shape);
        let gradient = real_handle(&provider, &[0.1, -0.2, 0.3], &shape);

        let result = provider
            .adam_update(&ProviderAdamUpdateRequest {
                parameters: &parameters,
                gradient: &gradient,
                average_grad: None,
                average_sq_grad: None,
                iteration: 1,
                learn_rate: 0.01,
                gradient_decay_factor: 0.9,
                squared_gradient_decay_factor: 0.999,
                epsilon: 1.0e-8,
            })
            .expect("adam update");

        assert_real_close(
            &provider,
            &result.parameters,
            &[0.990000001, 2.0099999995, 2.9900000003333334],
            &shape,
        );
        assert_real_close(
            &provider,
            &result.average_grad,
            &[0.01, -0.02, 0.03],
            &shape,
        );
        assert_real_close(
            &provider,
            &result.average_sq_grad,
            &[0.00001, 0.00004, 0.00009],
            &shape,
        );
    }

    #[test]
    fn adam_update_single_storage_requests_typed_fallback_without_provider_effects() {
        let provider = InProcessProvider::new();
        let shape = [1, 2];
        let parameters = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F32(&[1.0, 2.0]),
                shape: &shape,
                storage: GpuTensorStorage::Real,
            })
            .expect("single parameters upload");
        let gradient = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F32(&[0.1, -0.2]),
                shape: &shape,
                storage: GpuTensorStorage::Real,
            })
            .expect("single gradient upload");
        let telemetry_before = provider.telemetry_snapshot();
        let error = provider
            .adam_update(&ProviderAdamUpdateRequest {
                parameters: &parameters,
                gradient: &gradient,
                average_grad: None,
                average_sq_grad: None,
                iteration: 1,
                learn_rate: 0.01,
                gradient_decay_factor: 0.9,
                squared_gradient_decay_factor: 0.999,
                epsilon: 1.0e-8,
            })
            .expect_err("the F64-only provider must not widen single storage");
        assert!(runmat_accelerate_api::is_unsupported_provider_operation(
            &error
        ));
        let telemetry_after = provider.telemetry_snapshot();
        assert_eq!(telemetry_after.upload_bytes, telemetry_before.upload_bytes);
        assert_eq!(
            telemetry_after.download_bytes,
            telemetry_before.download_bytes
        );
    }

    #[test]
    fn crossentropy_terms_return_resident_losses() {
        let provider = InProcessProvider::new();
        let shape = [1, 2];
        let predictions = real_handle(&provider, &[0.8, 0.2], &shape);
        let targets = real_handle(&provider, &[1.0, 0.0], &shape);

        let result = provider
            .crossentropy_terms(&ProviderCrossentropyRequest {
                predictions: &predictions,
                targets: &targets,
                weights: None,
                mask: None,
                mode: ProviderCrossentropyMode::SingleLabel,
            })
            .expect("crossentropy terms");
        assert_real_close(&provider, &result.losses, &[-0.8_f64.ln(), 0.0], &shape);

        let result = provider
            .crossentropy_terms(&ProviderCrossentropyRequest {
                predictions: &predictions,
                targets: &targets,
                weights: None,
                mask: None,
                mode: ProviderCrossentropyMode::MultiLabel,
            })
            .expect("multilabel crossentropy terms");
        assert_real_close(
            &provider,
            &result.losses,
            &[-0.8_f64.ln(), -0.8_f64.ln()],
            &shape,
        );

        let weights = real_handle(&provider, &[2.0, 3.0], &shape);
        let mask = real_handle(&provider, &[1.0, 0.0], &shape);
        let result = provider
            .crossentropy_terms(&ProviderCrossentropyRequest {
                predictions: &predictions,
                targets: &targets,
                weights: Some(&weights),
                mask: Some(&mask),
                mode: ProviderCrossentropyMode::MultiLabel,
            })
            .expect("weighted masked crossentropy terms");
        assert_real_close(
            &provider,
            &result.losses,
            &[-2.0 * 0.8_f64.ln(), 0.0],
            &shape,
        );
    }

    #[test]
    fn covariance_to_correlation_returns_resident_outputs() {
        let provider = InProcessProvider::new();
        let shape = [2, 2];
        let covariance = real_handle(&provider, &[4.0, 2.0, 2.0, 9.0], &shape);

        let result = provider
            .covariance_to_correlation(&covariance)
            .expect("covariance to correlation");

        assert_real_close(
            &provider,
            &result.correlation,
            &[1.0, 1.0 / 3.0, 1.0 / 3.0, 1.0],
            &shape,
        );
        assert_real_close(&provider, &result.sigma, &[2.0, 3.0], &[2, 1]);
    }

    #[test]
    fn covariance_to_correlation_rejects_invalid_covariance() {
        let provider = InProcessProvider::new();
        let shape = [2, 2];
        let asymmetric = real_handle(&provider, &[1.0, 0.1, 0.2, 1.0], &shape);

        let err = provider
            .covariance_to_correlation(&asymmetric)
            .expect_err("invalid covariance");

        assert!(err.to_string().contains("symmetric"));
    }

    #[test]
    fn reduce_dim1_reduces_row_vector_to_scalar() {
        let provider = InProcessProvider::new();
        let data = [3.0, 1.0, 5.0];
        let handle = provider
            .upload(&HostTensorView {
                data: &data,
                shape: &[1, 3],
            })
            .expect("upload");

        let min_result =
            futures::executor::block_on(provider.reduce_min_dim(&handle, 1)).expect("min dim1");
        let min_values =
            futures::executor::block_on(provider.download(&min_result.values)).expect("min values");
        let min_indices = futures::executor::block_on(provider.download(&min_result.indices))
            .expect("min indices");
        assert_eq!(min_values.shape, vec![1, 1]);
        assert_eq!(min_values.data, vec![1.0]);
        assert_eq!(min_indices.shape, vec![1, 1]);
        assert_eq!(min_indices.data, vec![2.0]);

        let max_result =
            futures::executor::block_on(provider.reduce_max_dim(&handle, 1)).expect("max dim1");
        let max_values =
            futures::executor::block_on(provider.download(&max_result.values)).expect("max values");
        let max_indices = futures::executor::block_on(provider.download(&max_result.indices))
            .expect("max indices");
        assert_eq!(max_values.shape, vec![1, 1]);
        assert_eq!(max_values.data, vec![5.0]);
        assert_eq!(max_indices.shape, vec![1, 1]);
        assert_eq!(max_indices.data, vec![3.0]);

        let prod_result = futures::executor::block_on(provider.reduce_prod_dim(&handle, 1))
            .expect("prod dim1")
            .expect("provider accepted numerical operation");
        let prod_values =
            futures::executor::block_on(provider.download(&prod_result)).expect("prod values");
        assert_eq!(prod_values.shape, vec![1, 1]);
        assert_eq!(prod_values.data, vec![15.0]);

        let mean_result = futures::executor::block_on(provider.reduce_mean_dim(&handle, 1))
            .expect("mean dim1")
            .expect("admitted mean");
        let mean_values =
            futures::executor::block_on(provider.download(&mean_result)).expect("mean values");
        assert_eq!(mean_values.shape, vec![1, 1]);
        assert_eq!(mean_values.data, vec![3.0]);

        let median_result = futures::executor::block_on(provider.reduce_median_dim(&handle, 1))
            .expect("median dim1");
        let median_values =
            futures::executor::block_on(provider.download(&median_result)).expect("median values");
        assert_eq!(median_values.shape, vec![1, 1]);
        assert_eq!(median_values.data, vec![3.0]);
    }

    #[test]
    fn upload_facts_are_immutable_and_stale_wire_cannot_acquire() {
        let provider = InProcessProvider::new();
        let data = [1.0, 2.0, 3.0];
        let handle = provider
            .upload(&HostTensorView {
                data: &data,
                shape: &[1, 3],
            })
            .expect("upload");

        let wire = handle.wire_descriptor();
        let mut invalid = wire.clone();
        invalid.view = invalid.view.with_logical(true);
        assert!(provider.acquire_live(&invalid).is_err());
        assert_eq!(
            runmat_accelerate_api::handle_precision(&handle),
            Some(ProviderPrecision::F64)
        );
        assert_eq!(
            runmat_accelerate_api::handle_storage(&handle),
            GpuTensorStorage::Real
        );
        assert!(!runmat_accelerate_api::handle_is_logical(&handle));

        handle.release().expect("release");
        assert!(provider.acquire_live(&wire).is_err());
    }

    #[test]
    fn complex_elementwise_arithmetic_preserves_storage() {
        let provider = InProcessProvider::new();
        let shape = [1, 2];
        let a = complex_handle(&provider, &[(1.0, 2.0), (-3.0, 0.5)], &shape);
        let b = complex_handle(&provider, &[(4.0, -1.0), (2.0, 3.0)], &shape);

        let add = block_on(provider.elem_add(&a, &b)).expect("add");
        let sub = block_on(provider.elem_sub(&a, &b)).expect("sub");
        let mul = block_on(provider.elem_mul(&a, &b)).expect("mul");
        let div = block_on(provider.elem_div(&a, &b)).expect("div");

        assert_complex_close(&provider, &add, &[(5.0, 1.0), (-1.0, 3.5)], &shape);
        assert_complex_close(&provider, &sub, &[(-3.0, 3.0), (-5.0, -2.5)], &shape);
        assert_complex_close(&provider, &mul, &[(6.0, 7.0), (-7.5, -8.0)], &shape);
        assert_complex_close(
            &provider,
            &div,
            &[(2.0 / 17.0, 9.0 / 17.0), (-4.5 / 13.0, 10.0 / 13.0)],
            &shape,
        );
    }

    #[test]
    fn linear_gather_and_scatter_copy_complex_logical_elements() {
        let provider = InProcessProvider::new();
        let source = complex_handle(
            &provider,
            &[(1.0, 10.0), (2.0, 20.0), (3.0, 30.0), (4.0, 40.0)],
            &[1, 4],
        );

        let gathered = provider
            .gather_linear(&source, &[1, 3], &[1, 2])
            .expect("gather complex");
        assert_complex_close(&provider, &gathered, &[(2.0, 20.0), (4.0, 40.0)], &[1, 2]);

        let target = provider
            .zeros_with_storage(&[1, 4], GpuTensorStorage::ComplexInterleaved)
            .expect("complex zeros");
        provider
            .scatter_linear(&target, &[0, 2], &gathered)
            .expect("scatter complex");
        assert_complex_close(
            &provider,
            &target,
            &[(2.0, 20.0), (0.0, 0.0), (4.0, 40.0), (0.0, 0.0)],
            &[1, 4],
        );
        let functional = block_on(provider.scatter_linear_functional(&target, &[1, 3], &gathered))
            .expect("functional complex scatter");
        assert!(!functional.shares_allocation_with(&target));
        assert!(!functional.shares_allocation_with(&gathered));
        assert_complex_close(
            &provider,
            &functional,
            &[(2.0, 20.0), (2.0, 20.0), (4.0, 40.0), (4.0, 40.0)],
            &[1, 4],
        );
        assert_complex_close(
            &provider,
            &target,
            &[(2.0, 20.0), (0.0, 0.0), (4.0, 40.0), (0.0, 0.0)],
            &[1, 4],
        );
    }

    #[test]
    fn linear_gather_and_scatter_preserve_all_native_integer_classes() {
        let provider = InProcessProvider::new();
        macro_rules! check {
            ($view:ident, $owned:ident, $values:expr, $expected:expr) => {{
                let source = provider
                    .upload_integer(&HostIntegerTensorView {
                        data: HostIntegerDataView::$view(&$values),
                        shape: &[1, 3],
                    })
                    .expect("upload integer source");
                let gathered = provider
                    .gather_linear(&source, &[2, 0], &[1, 2])
                    .expect("gather integer values");
                assert_eq!(
                    runmat_accelerate_api::handle_integer_type(&gathered),
                    runmat_accelerate_api::handle_integer_type(&source)
                );
                assert_eq!(
                    block_on(provider.download_integer(&gathered))
                        .expect("download gathered")
                        .data,
                    HostIntegerDataOwned::$owned(vec![($expected)[0], ($expected)[1]])
                );

                let target = provider
                    .upload_integer(&HostIntegerTensorView {
                        data: HostIntegerDataView::$view(&[0 as _, 0 as _, 0 as _]),
                        shape: &[1, 3],
                    })
                    .expect("upload integer target");
                provider
                    .scatter_linear(&target, &[0, 2], &gathered)
                    .expect("scatter integer values");
                assert_eq!(
                    block_on(provider.download_integer(&target))
                        .expect("download target")
                        .data,
                    HostIntegerDataOwned::$owned(vec![($expected)[0], 0, ($expected)[1]])
                );
                let functional =
                    block_on(provider.scatter_linear_functional(&target, &[1, 2], &gathered))
                        .expect("functional integer scatter");
                assert!(!functional.shares_allocation_with(&target));
                assert_eq!(
                    block_on(provider.download_integer(&functional))
                        .expect("download functional output")
                        .data,
                    HostIntegerDataOwned::$owned(vec![
                        ($expected)[0],
                        ($expected)[0],
                        ($expected)[1]
                    ])
                );
                assert_eq!(
                    block_on(provider.download_integer(&target))
                        .expect("download retained target")
                        .data,
                    HostIntegerDataOwned::$owned(vec![($expected)[0], 0, ($expected)[1]])
                );
            }};
        }

        check!(I8, I8, [i8::MIN, -1, i8::MAX], [i8::MAX, i8::MIN]);
        check!(I16, I16, [i16::MIN, -1, i16::MAX], [i16::MAX, i16::MIN]);
        check!(I32, I32, [i32::MIN, -1, i32::MAX], [i32::MAX, i32::MIN]);
        check!(I64, I64, [i64::MIN, -1, i64::MAX], [i64::MAX, i64::MIN]);
        check!(U8, U8, [0, 1, u8::MAX], [u8::MAX, 0]);
        check!(U16, U16, [0, 1, u16::MAX], [u16::MAX, 0]);
        check!(U32, U32, [0, 1, u32::MAX], [u32::MAX, 0]);
        check!(U64, U64, [0, 1, u64::MAX], [u64::MAX, 0]);
    }

    #[test]
    fn iir_filter_preserves_complex_storage_and_filters_lanes() {
        let provider = InProcessProvider::new();
        let b = real_handle(&provider, &[1.0, 1.0], &[1, 2]);
        let a = real_handle(&provider, &[1.0], &[1, 1]);
        let x = complex_handle(&provider, &[(1.0, 10.0), (2.0, 20.0), (3.0, 30.0)], &[1, 3]);

        let result = block_on(provider.iir_filter(
            runmat_accelerate_api::ProviderIirCoefficientSource::Resident {
                numerator: &b,
                denominator: &a,
            },
            &x,
            ProviderIirFilterOptions { dim: 1, zi: None },
        ))
        .expect("iir filter");

        assert_complex_close(
            &provider,
            &result.output,
            &[(1.0, 10.0), (3.0, 30.0), (5.0, 50.0)],
            &[1, 3],
        );
        assert_complex_close(
            &provider,
            &result.final_state.unwrap(),
            &[(3.0, 30.0)],
            &[1, 1],
        );
    }

    #[test]
    fn iir_filter_preserves_native_single_signal_and_state_storage() {
        let provider = InProcessProvider::new();
        let b = real_handle(&provider, &[0.5, 0.5], &[1, 2]);
        let a = real_handle(&provider, &[1.0], &[1, 1]);
        let x = provider
            .upload_numeric(&HostNumericTensorView {
                data: HostNumericDataView::F32(&[1.0, 3.0, 5.0]),
                shape: &[1, 3],
                storage: GpuTensorStorage::Real,
            })
            .expect("single signal");
        let result = block_on(provider.iir_filter(
            runmat_accelerate_api::ProviderIirCoefficientSource::Resident {
                numerator: &b,
                denominator: &a,
            },
            &x,
            ProviderIirFilterOptions { dim: 1, zi: None },
        ))
        .expect("single IIR result");
        let final_state = result.final_state.expect("final state");
        assert_eq!(
            block_on(provider.download_numeric(&result.output))
                .expect("single output")
                .data,
            HostNumericDataOwned::F32(vec![0.5, 2.0, 4.0])
        );
        assert_eq!(
            block_on(provider.download_numeric(&final_state))
                .expect("single final state")
                .data,
            HostNumericDataOwned::F32(vec![2.5])
        );
        assert!(matches!(
            numeric_registry()
                .lock_for(provider.device_id)
                .expect("numeric registry")
                .get(&result.output),
            Some(InProcessNumericData::F32(_))
        ));
        final_state.release().expect("release state");
        result.output.release().expect("release result");
        x.release().expect("release input");
        a.release().expect("release denominator");
        b.release().expect("release numerator");
    }

    #[test]
    fn mixed_real_complex_elementwise_arithmetic_preserves_storage() {
        let provider = InProcessProvider::new();
        let shape = [1, 2];
        let real = real_handle(&provider, &[2.0, -4.0], &shape);
        let complex = complex_handle(&provider, &[(1.0, 3.0), (-2.0, 0.5)], &shape);

        let add = block_on(provider.elem_add(&real, &complex)).expect("add");
        let mul = block_on(provider.elem_mul(&real, &complex)).expect("mul");
        let div = block_on(provider.elem_div(&real, &complex)).expect("div");

        assert_complex_close(&provider, &add, &[(3.0, 3.0), (-6.0, 0.5)], &shape);
        assert_complex_close(&provider, &mul, &[(2.0, 6.0), (8.0, -2.0)], &shape);
        assert_complex_close(
            &provider,
            &div,
            &[(0.2, -0.6), (32.0 / 17.0, 8.0 / 17.0)],
            &shape,
        );
    }

    #[test]
    fn real_elementwise_arithmetic_supports_matlab_broadcasting() {
        let provider = InProcessProvider::new();
        let a = real_handle(&provider, &[1.0, 2.0], &[2, 1]);
        let b = real_handle(&provider, &[10.0, 20.0, 30.0], &[1, 3]);

        let add = block_on(provider.elem_add(&a, &b)).expect("add");
        let sub = block_on(provider.elem_sub(&a, &b)).expect("sub");
        let mul = block_on(provider.elem_mul(&a, &b)).expect("mul");
        let div = block_on(provider.elem_div(&a, &b)).expect("div");
        let pow = block_on(provider.elem_pow(&a, &b)).expect("pow");

        assert_real_close(
            &provider,
            &add,
            &[11.0, 12.0, 21.0, 22.0, 31.0, 32.0],
            &[2, 3],
        );
        assert_real_close(
            &provider,
            &sub,
            &[-9.0, -8.0, -19.0, -18.0, -29.0, -28.0],
            &[2, 3],
        );
        assert_real_close(
            &provider,
            &mul,
            &[10.0, 20.0, 20.0, 40.0, 30.0, 60.0],
            &[2, 3],
        );
        assert_real_close(
            &provider,
            &div,
            &[0.1, 0.2, 0.05, 0.1, 1.0 / 30.0, 2.0 / 30.0],
            &[2, 3],
        );
        assert_real_close(
            &provider,
            &pow,
            &[1.0, 1024.0, 1.0, 1_048_576.0, 1.0, 1_073_741_824.0],
            &[2, 3],
        );
    }

    #[test]
    fn complex_elementwise_arithmetic_supports_scalar_broadcasting() {
        let provider = InProcessProvider::new();
        let complex = complex_handle(&provider, &[(1.0, 2.0), (-3.0, 0.5)], &[1, 2]);
        let scalar = real_handle(&provider, &[2.0], &[1, 1]);

        let add = block_on(provider.elem_add(&complex, &scalar)).expect("add");
        let mul = block_on(provider.elem_mul(&scalar, &complex)).expect("mul");

        assert_complex_close(&provider, &add, &[(3.0, 2.0), (-1.0, 0.5)], &[1, 2]);
        assert_complex_close(&provider, &mul, &[(2.0, 4.0), (-6.0, 1.0)], &[1, 2]);
    }

    #[test]
    fn complex_scalar_arithmetic_preserves_storage() {
        let provider = InProcessProvider::new();
        let handle = complex_handle(&provider, &[(1.0, 2.0), (-4.0, 0.5)], &[1, 2]);

        let add = provider.scalar_add(&handle, 3.0).expect("scalar add");
        let sub = provider.scalar_sub(&handle, 3.0).expect("scalar sub");
        let rsub = provider.scalar_rsub(&handle, 3.0).expect("scalar rsub");
        let mul = provider.scalar_mul(&handle, 2.0).expect("scalar mul");
        let div = provider.scalar_div(&handle, 2.0).expect("scalar div");
        let rdiv = provider.scalar_rdiv(&handle, 2.0).expect("scalar rdiv");

        assert_complex_close(&provider, &add, &[(4.0, 2.0), (-1.0, 0.5)], &[1, 2]);
        assert_complex_close(&provider, &sub, &[(-2.0, 2.0), (-7.0, 0.5)], &[1, 2]);
        assert_complex_close(&provider, &rsub, &[(2.0, -2.0), (7.0, -0.5)], &[1, 2]);
        assert_complex_close(&provider, &mul, &[(2.0, 4.0), (-8.0, 1.0)], &[1, 2]);
        assert_complex_close(&provider, &div, &[(0.5, 1.0), (-2.0, 0.25)], &[1, 2]);
        assert_complex_close(
            &provider,
            &rdiv,
            &[(0.4, -0.8), (-32.0 / 65.0, -4.0 / 65.0)],
            &[1, 2],
        );
    }

    #[test]
    fn complex_unary_trig_preserves_storage() {
        let provider = InProcessProvider::new();
        let values = [(0.5, 0.75), (2.0, -0.25)];
        let handle = complex_handle(&provider, &values, &[1, 2]);

        let sin = block_on(provider.unary_sin(&handle)).expect("sin");
        let cos = block_on(provider.unary_cos(&handle)).expect("cos");
        let tan = block_on(provider.unary_tan(&handle)).expect("tan");

        assert_complex_close(
            &provider,
            &sin,
            &values.map(|(re, im)| sin_complex_host(re, im)),
            &[1, 2],
        );
        assert_complex_close(
            &provider,
            &cos,
            &values.map(|(re, im)| cos_complex_host(re, im)),
            &[1, 2],
        );
        assert_complex_close(
            &provider,
            &tan,
            &values.map(|(re, im)| tan_complex_host(re, im)),
            &[1, 2],
        );
    }

    #[test]
    fn expm1_is_precise_for_tiny_real_values_and_real_exp_hooks_reject_complex() {
        let provider = InProcessProvider::new();
        let real = real_handle(&provider, &[1.0e-16, -1.0e-16], &[1, 2]);
        let output = block_on(provider.unary_expm1(&real)).expect("expm1");
        assert_real_close(
            &provider,
            &output,
            &[1.0e-16_f64.exp_m1(), (-1.0e-16_f64).exp_m1()],
            &[1, 2],
        );

        let complex = complex_handle(&provider, &[(1.0, 2.0)], &[1, 1]);
        assert!(block_on(provider.unary_exp(&complex)).is_err());
        assert!(block_on(provider.unary_expm1(&complex)).is_err());
    }
}

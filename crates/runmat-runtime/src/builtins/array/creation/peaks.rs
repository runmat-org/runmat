//! MATLAB-compatible `peaks` builtin for RunMat.
//!
//! `peaks` is a sample-data function that evaluates a well-known 3-D test surface over an n×n
//! grid spanning [-3, 3] × [-3, 3].  The formula is:
//!
//! ```text
//! Z = 3*(1-x)^2 * exp(-x^2 - (y+1)^2)
//!     - 10*(x/5 - x^3 - y^5) * exp(-x^2 - y^2)
//!     - 1/3 * exp(-(x+1)^2 - y^2)
//! ```
//!
//! Call forms
//! ----------
//! * `peaks`        – 49×49 Z matrix (MATLAB default)
//! * `peaks(n)`     – n×n Z matrix over the standard [-3,3] grid
//! * `peaks(X, Y)`  – evaluate at caller-supplied coordinate matrices
//! * `[X,Y,Z] = peaks(…)` – also return the coordinate matrices
//!
//! GPU acceleration
//! ----------------
//! When a GPU provider is active the `peaks(n)` and `peaks(X_gpu, Y_gpu)` forms
//! dispatch to dedicated WGSL compute shaders that evaluate the formula directly
//! on the device.  The `[X, Y, Z] = peaks(n)` multi-output form constructs X and
//! Y via the existing meshgrid GPU path and obtains Z from the peaks shader.

#[cfg(test)]
use runmat_builtins::shape_rules::element_count_if_known;
#[cfg(test)]
use runmat_builtins::{LiteralValue, ResolveContext, Type};
use runmat_builtins::{PEAKS_EXPLICIT_GPU_INPUT_EXTENSION, PEAKS_TYPED_INTEGER_N_EXTENSION};
use runmat_macros::runtime_builtin;
use runmat_value::{IntValue, Tensor, Value};

use crate::build_runtime_error;
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ProviderHook, ReductionNaN, ResidencyPolicy, ScalarType, ShapeRequirements,
};
use crate::builtins::common::{gpu_helpers, tensor};

const DEFAULT_N: usize = 49;

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::array::creation::peaks")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "peaks",
    op_kind: GpuOpKind::Custom("array_construct"),
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[ProviderHook::Custom("peaks"), ProviderHook::Custom("peaks_xy")],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "The peaks(n) and peaks(X,Y) forms dispatch to dedicated WGSL shaders. The host path is used as fallback and for multi-output [X,Y,Z] coordinate grids.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::array::creation::peaks")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "peaks",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "peaks materialises a dense matrix and is not fused with other operations.",
};

fn builtin_error(message: impl Into<String>) -> crate::RuntimeError {
    build_runtime_error(message).with_builtin("peaks").build()
}

#[cfg(test)]
fn peaks_type(args: &[Type], ctx: &ResolveContext) -> Type {
    match args {
        [] => Type::tensor_with_shape(vec![DEFAULT_N, DEFAULT_N]),
        [arg] => peaks_n_type(arg, ctx),
        [x, y] => peaks_xy_type(x, y),
        _ => Type::Unknown,
    }
}

#[cfg(test)]
fn peaks_n_type(arg: &Type, ctx: &ResolveContext) -> Type {
    if let Some(n) = peaks_literal_n(ctx) {
        return Type::Tensor {
            shape: Some(vec![Some(n), Some(n)]),
        };
    }

    match arg {
        Type::Num | Type::Int | Type::Bool => Type::Tensor {
            shape: Some(vec![None, None]),
        },
        Type::Tensor { shape: Some(shape) } | Type::Logical { shape: Some(shape) } => {
            let element_count = element_count_if_known(shape);
            if element_count != Some(1) && element_count.is_some() {
                Type::Unknown
            } else {
                Type::Tensor {
                    shape: Some(vec![None, None]),
                }
            }
        }
        Type::Tensor { shape: None } | Type::Logical { shape: None } => Type::Tensor {
            shape: Some(vec![None, None]),
        },
        Type::Unknown => Type::Unknown,
        _ => Type::Unknown,
    }
}

#[cfg(test)]
fn peaks_xy_type(x: &Type, y: &Type) -> Type {
    let Some(x_shape) = peaks_xy_input_shape(x) else {
        return Type::Unknown;
    };
    let Some(y_shape) = peaks_xy_input_shape(y) else {
        return Type::Unknown;
    };
    let Some(shape) = same_size_shape(&x_shape, &y_shape) else {
        return Type::Unknown;
    };
    Type::Tensor { shape: Some(shape) }
}

#[cfg(test)]
fn peaks_literal_n(ctx: &ResolveContext) -> Option<usize> {
    match ctx.literal_args.first() {
        Some(LiteralValue::Number(value)) => {
            if !value.is_finite() {
                return None;
            }
            let rounded = value.round();
            if rounded < 0.0 || (rounded - value).abs() > 1e-9 {
                return None;
            }
            if rounded > usize::MAX as f64 || (usize::BITS == 64 && rounded == usize::MAX as f64) {
                return None;
            }
            Some(rounded as usize)
        }
        Some(LiteralValue::Bool(value)) => Some(usize::from(*value)),
        _ => None,
    }
}

#[cfg(test)]
fn peaks_xy_input_shape(ty: &Type) -> Option<Vec<Option<usize>>> {
    match ty {
        Type::Num => Some(vec![Some(1), Some(1)]),
        Type::Tensor { shape: Some(shape) } => peaks_matrix_shape(shape),
        Type::Tensor { shape: None } => Some(vec![None, None]),
        Type::Unknown => Some(vec![None, None]),
        _ => None,
    }
}

#[cfg(test)]
fn peaks_matrix_shape(shape: &[Option<usize>]) -> Option<Vec<Option<usize>>> {
    match shape {
        [] => Some(vec![Some(1), Some(1)]),
        [n] => Some(vec![Some(1), *n]),
        [rows, cols] => Some(vec![*rows, *cols]),
        _ => None,
    }
}

#[cfg(test)]
fn same_size_shape(lhs: &[Option<usize>], rhs: &[Option<usize>]) -> Option<Vec<Option<usize>>> {
    if lhs.len() != rhs.len() {
        return None;
    }

    let mut out = Vec::with_capacity(lhs.len());
    for (left, right) in lhs.iter().zip(rhs.iter()) {
        match (left, right) {
            (Some(a), Some(b)) if a != b => return None,
            (Some(a), _) | (_, Some(a)) => out.push(Some(*a)),
            (None, None) => out.push(None),
        }
    }
    Some(out)
}

#[runtime_builtin(
    name = "peaks",
    binding_variant = "default",
    builtin_path = "crate::builtins::array::creation::peaks"
)]
async fn peaks_builtin(rest: crate::call::BuiltinArguments) -> crate::BuiltinResult<Value> {
    if rest
        .first()
        .is_some_and(crate::builtins::common::validation::value_has_native_integer_class)
        && rest.len() == 1
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &PEAKS_TYPED_INTEGER_N_EXTENSION,
            "peaks",
        )?;
    }
    if rest.iter().any(|value| {
        matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_explicit(handle))
    }) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &PEAKS_EXPLICIT_GPU_INPUT_EXTENSION,
            "peaks",
        )?;
    }
    let out_count = crate::output_count::current_output_count();

    if matches!(out_count, Some(n) if n > 3) {
        return Err(builtin_error(
            "peaks: too many output arguments; maximum is 3",
        ));
    }

    match rest.len() {
        // peaks  or  peaks()
        0 => peaks_from_n(DEFAULT_N, out_count).await,

        // peaks(n)
        1 => {
            let n = parse_scalar_n(&rest[0]).await?;
            peaks_from_n(n, out_count).await
        }

        // peaks(X, Y)
        2 => peaks_from_xy(&rest[0], &rest[1], out_count).await,

        _ => Err(builtin_error("peaks: expected 0, 1, or 2 input arguments")),
    }
}

/// Generate the peaks surface for an n×n standard grid, trying the GPU provider first.
async fn peaks_from_n(n: usize, out_count: Option<usize>) -> crate::BuiltinResult<Value> {
    let wants_multi = matches!(out_count, Some(2) | Some(3));

    // Single-Z case: try the GPU peaks shader directly.
    if !wants_multi {
        if let Some(provider) = runmat_accelerate_api::provider() {
            if let Ok(handle) = provider.peaks(n) {
                return Ok(Value::GpuTensor(handle));
            }
        }
    }

    // Host computation (also used for multi-output [X, Y, Z]).
    let (x_flat, y_flat) = make_axis(n);
    let (x_mat, y_mat) = make_grids(&x_flat, &y_flat, n, n);
    let z_mat = compute_z(&x_mat, &y_mat, n, n);

    // For multi-output, try to upload all three matrices to the GPU.
    if wants_multi {
        if let Some(provider) = runmat_accelerate_api::provider() {
            let shape = [n, n];
            let x_view = runmat_accelerate_api::HostTensorView {
                data: &x_mat,
                shape: &shape,
            };
            let y_view = runmat_accelerate_api::HostTensorView {
                data: &y_mat,
                shape: &shape,
            };
            let z_view = runmat_accelerate_api::HostTensorView {
                data: &z_mat,
                shape: &shape,
            };
            if let (Ok(xh), Ok(yh), Ok(zh)) = (
                provider.upload(&x_view),
                provider.upload(&y_view),
                provider.upload(&z_view),
            ) {
                return Ok(match out_count {
                    Some(3) => Value::output_list(vec![
                        Value::GpuTensor(xh),
                        Value::GpuTensor(yh),
                        Value::GpuTensor(zh),
                    ]),
                    _ => Value::output_list(vec![Value::GpuTensor(xh), Value::GpuTensor(yh)]),
                });
            }
        }
    }

    build_output(x_mat, y_mat, z_mat, n, n, out_count)
}

/// Evaluate the peaks formula at caller-supplied X and Y values.
async fn peaks_from_xy(
    x_val: &Value,
    y_val: &Value,
    out_count: Option<usize>,
) -> crate::BuiltinResult<Value> {
    // GPU fast path: both inputs already on device.
    if let (Value::GpuTensor(x_handle), Value::GpuTensor(y_handle)) = (x_val, y_val) {
        if let Some(provider) = runmat_accelerate_api::provider() {
            if let Ok(z_handle) = provider.peaks_xy(x_handle, y_handle) {
                return match out_count {
                    Some(3) => Ok(Value::output_list(vec![
                        Value::GpuTensor(x_handle.clone()),
                        Value::GpuTensor(y_handle.clone()),
                        Value::GpuTensor(z_handle),
                    ])),
                    Some(2) => Ok(Value::output_list(vec![
                        Value::GpuTensor(x_handle.clone()),
                        Value::GpuTensor(y_handle.clone()),
                    ])),
                    _ => Ok(Value::GpuTensor(z_handle)),
                };
            }
        }
        // Provider absent or failed: gather to host and continue.
        let x_tensor = gpu_helpers::gather_tensor_async(x_handle).await?;
        let y_tensor = gpu_helpers::gather_tensor_async(y_handle).await?;
        return peaks_from_host_tensors(x_tensor, y_tensor, out_count);
    }

    // Mixed-residency: at least one input is a GpuTensor but not both (the
    // both-GPU case was handled above).  Gather whichever side is on the device
    // so the host formula can run.  Emit a targeted error when gathering fails
    // rather than letting the type-match below produce a confusing message.
    if matches!(x_val, Value::GpuTensor(_)) || matches!(y_val, Value::GpuTensor(_)) {
        let x_tensor = gather_tensor_or_gpu(x_val).await?;
        let y_tensor = gather_tensor_or_gpu(y_val).await?;
        return peaks_from_host_tensors(x_tensor, y_tensor, out_count);
    }

    // Host path.
    let x_tensor = gather_tensor(x_val).await?;
    let y_tensor = gather_tensor(y_val).await?;
    peaks_from_host_tensors(x_tensor, y_tensor, out_count)
}

fn peaks_from_host_tensors(
    x_tensor: Tensor,
    y_tensor: Tensor,
    out_count: Option<usize>,
) -> crate::BuiltinResult<Value> {
    let _ = matrix_shape(&x_tensor)?;
    let _ = matrix_shape(&y_tensor)?;
    let output_shape = crate::builtins::common::broadcast::broadcast_shapes(
        "peaks",
        x_tensor.shape(),
        y_tensor.shape(),
    )
    .map_err(|_| builtin_error("peaks: X and Y must have compatible sizes"))?;
    let x_data = tensor::tensor_values_f64_cow(&x_tensor);
    let y_data = tensor::tensor_values_f64_cow(&y_tensor);
    let x_strides = crate::builtins::common::broadcast::compute_strides(x_tensor.shape());
    let y_strides = crate::builtins::common::broadcast::compute_strides(y_tensor.shape());
    let output_len = output_shape.iter().product();
    let mut z_mat = Vec::with_capacity(output_len);
    for index in 0..output_len {
        let x_index = crate::builtins::common::broadcast::broadcast_index(
            index,
            &output_shape,
            x_tensor.shape(),
            &x_strides,
        );
        let y_index = crate::builtins::common::broadcast::broadcast_index(
            index,
            &output_shape,
            y_tensor.shape(),
            &y_strides,
        );
        z_mat.push(peaks_at(x_data[x_index], y_data[y_index]));
    }
    build_xy_output(x_tensor, y_tensor, z_mat, output_shape, out_count)
}

// ---------------------------------------------------------------------------
// Grid construction
// ---------------------------------------------------------------------------

/// Linearly-spaced values from -3 to 3 (n points) for both axes.
fn make_axis(n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![3.0], vec![3.0]);
    }
    let axis: Vec<f64> = (0..n)
        .map(|i| -3.0 + 6.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    (axis.clone(), axis)
}

/// Build flat X and Y coordinate matrices stored column-major.
///
/// meshgrid(x_axis, y_axis): X[row,col] = x_axis[col], Y[row,col] = y_axis[row].
/// Column-major: element (row, col) lives at index `row + col * rows`.
fn make_grids(x_axis: &[f64], y_axis: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Vec<f64>) {
    let size = rows * cols;
    let mut x_mat = vec![0.0f64; size];
    let mut y_mat = vec![0.0f64; size];
    for col in 0..cols {
        for row in 0..rows {
            x_mat[row + col * rows] = *x_axis.get(col).unwrap_or(&0.0);
            y_mat[row + col * rows] = *y_axis.get(row).unwrap_or(&0.0);
        }
    }
    (x_mat, y_mat)
}

// ---------------------------------------------------------------------------
// Surface formula
// ---------------------------------------------------------------------------

#[inline]
fn peaks_at(x: f64, y: f64) -> f64 {
    3.0 * (1.0 - x).powi(2) * (-(x.powi(2)) - (y + 1.0).powi(2)).exp()
        - 10.0 * (x / 5.0 - x.powi(3) - y.powi(5)) * (-(x.powi(2)) - y.powi(2)).exp()
        - 1.0 / 3.0 * (-(x + 1.0).powi(2) - y.powi(2)).exp()
}

fn compute_z(x_mat: &[f64], y_mat: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let _ = (rows, cols);
    x_mat
        .iter()
        .zip(y_mat.iter())
        .map(|(&x, &y)| peaks_at(x, y))
        .collect()
}

// ---------------------------------------------------------------------------
// Output helpers
// ---------------------------------------------------------------------------

fn build_output(
    x_flat: Vec<f64>,
    y_flat: Vec<f64>,
    z_flat: Vec<f64>,
    rows: usize,
    cols: usize,
    out_count: Option<usize>,
) -> crate::BuiltinResult<Value> {
    let shape = vec![rows, cols];

    match out_count {
        // Caller explicitly requested 3 outputs: [X, Y, Z] = peaks(…)
        Some(3) => {
            let x_val = make_tensor(x_flat, shape.clone())?;
            let y_val = make_tensor(y_flat, shape.clone())?;
            let z_val = make_tensor(z_flat, shape)?;
            Ok(Value::output_list(vec![x_val, y_val, z_val]))
        }
        // Caller requested 2 outputs: [X, Y] = peaks(…) — unusual but allowed
        Some(2) => {
            let x_val = make_tensor(x_flat, shape.clone())?;
            let y_val = make_tensor(y_flat, shape)?;
            Ok(Value::output_list(vec![x_val, y_val]))
        }
        // Default single output: Z = peaks(…)
        _ => make_tensor(z_flat, shape),
    }
}

fn build_xy_output(
    x: Tensor,
    y: Tensor,
    z: Vec<f64>,
    z_shape: Vec<usize>,
    out_count: Option<usize>,
) -> crate::BuiltinResult<Value> {
    match out_count {
        Some(3) => Ok(Value::output_list(vec![
            tensor::tensor_into_value(x),
            tensor::tensor_into_value(y),
            make_tensor(z, z_shape)?,
        ])),
        Some(2) => Ok(Value::output_list(vec![
            tensor::tensor_into_value(x),
            tensor::tensor_into_value(y),
        ])),
        _ => make_tensor(z, z_shape),
    }
}

fn make_tensor(data: Vec<f64>, shape: Vec<usize>) -> crate::BuiltinResult<Value> {
    if shape.contains(&0) {
        return Tensor::new(Vec::new(), shape)
            .map(tensor::tensor_into_value)
            .map_err(|e| builtin_error(format!("peaks: {e}")));
    }
    Tensor::new(data, shape)
        .map(tensor::tensor_into_value)
        .map_err(|e| builtin_error(format!("peaks: {e}")))
}

// ---------------------------------------------------------------------------
// Argument parsing
// ---------------------------------------------------------------------------

async fn parse_scalar_n(value: &Value) -> crate::BuiltinResult<usize> {
    if let Value::GpuTensor(handle) = value {
        let tensor = gpu_helpers::gather_tensor_async(handle)
            .await
            .map_err(|e| builtin_error(format!("peaks: {e}")))?;
        return parse_scalar_n_host(&Value::Tensor(tensor)).await;
    }
    parse_scalar_n_host(value).await
}

async fn parse_scalar_n_host(value: &Value) -> crate::BuiltinResult<usize> {
    if let Value::Int(value) = value {
        return parse_integer_n(value);
    }
    if let Value::Tensor(tensor) = value {
        if !tensor::is_scalar_tensor(tensor) {
            return Err(builtin_error("peaks: n must be a numeric scalar"));
        }
        if let Some(storage) = tensor.integer_storage() {
            return parse_integer_n(
                &storage
                    .value_at(0)
                    .expect("scalar integer storage has one element"),
            );
        }
    }
    let Some(raw) = tensor::scalar_f64_from_value_async(value)
        .await
        .map_err(|e| builtin_error(format!("peaks: {e}")))?
    else {
        return Err(builtin_error("peaks: n must be a numeric scalar"));
    };
    if !raw.is_finite() {
        return Err(builtin_error("peaks: n must be finite"));
    }
    let rounded = raw.round();
    if (rounded - raw).abs() > 1e-6 {
        return Err(builtin_error("peaks: n must be an integer"));
    }
    if rounded <= 1.0 {
        return Err(builtin_error(
            "peaks: scalar n must be an integer greater than 1",
        ));
    }
    if rounded > usize::MAX as f64 || (usize::BITS == 64 && rounded == usize::MAX as f64) {
        return Err(builtin_error("peaks: n is too large for this platform"));
    }
    Ok(rounded as usize)
}

fn parse_integer_n(value: &IntValue) -> crate::BuiltinResult<usize> {
    let parsed = value
        .try_to_usize()
        .ok_or_else(|| builtin_error("peaks: n is outside the supported platform range"))?;
    if parsed <= 1 {
        return Err(builtin_error(
            "peaks: scalar n must be an integer greater than 1",
        ));
    }
    Ok(parsed)
}

async fn gather_tensor(value: &Value) -> crate::BuiltinResult<Tensor> {
    match value {
        Value::Tensor(t) => Ok(t.clone()),
        Value::Num(v) => {
            Tensor::new(vec![*v], vec![1, 1]).map_err(|e| builtin_error(format!("peaks: {e}")))
        }
        Value::Int(value) => {
            let storage = match value {
                IntValue::I8(value) => runmat_value::IntegerStorage::I8(vec![*value]),
                IntValue::I16(value) => runmat_value::IntegerStorage::I16(vec![*value]),
                IntValue::I32(value) => runmat_value::IntegerStorage::I32(vec![*value]),
                IntValue::I64(value) => runmat_value::IntegerStorage::I64(vec![*value]),
                IntValue::U8(value) => runmat_value::IntegerStorage::U8(vec![*value]),
                IntValue::U16(value) => runmat_value::IntegerStorage::U16(vec![*value]),
                IntValue::U32(value) => runmat_value::IntegerStorage::U32(vec![*value]),
                IntValue::U64(value) => runmat_value::IntegerStorage::U64(vec![*value]),
            };
            Tensor::new_integer(storage, vec![1, 1])
                .map_err(|e| builtin_error(format!("peaks: {e}")))
        }
        _ => Err(builtin_error("peaks: X and Y must be numeric matrices")),
    }
}

/// Like [`gather_tensor`] but also handles `Value::GpuTensor` by copying the
/// device buffer back to the host.  Used for the mixed-residency path in
/// [`peaks_from_xy`] where only one of the two inputs lives on the GPU.
async fn gather_tensor_or_gpu(value: &Value) -> crate::BuiltinResult<Tensor> {
    match value {
        Value::GpuTensor(handle) => gpu_helpers::gather_tensor_async(handle)
            .await
            .map_err(|e| builtin_error(format!("peaks: could not gather GPU tensor to host: {e}"))),
        other => gather_tensor(other).await,
    }
}

fn matrix_shape(tensor: &Tensor) -> crate::BuiltinResult<(usize, usize)> {
    match tensor.shape() {
        [rows, cols] => Ok((*rows, *cols)),
        [n] => Ok((1, *n)),
        _ => Err(builtin_error("peaks: X and Y must be 2-D matrices")),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests;

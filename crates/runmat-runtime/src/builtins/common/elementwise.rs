//! Element-wise operations for matrices and scalars
//!
//! This module implements language-compatible element-wise operations (.*,  ./,  .^)
//! These operations work element-by-element on matrices and support scalar broadcasting.

use crate::builtins::common::matrix::matrix_power;
use crate::builtins::common::tensor as tensor_utils;
use crate::builtins::math::elementwise::integer_arithmetic::{try_integer_binary, IntegerBinaryOp};
use runmat_value::{
    ComplexElement, ComplexStorage, ComplexTensor, IntValue, IntegerStorage, NumericStorage,
    Tensor, Value,
};

fn admit_binary_provider_result(
    output: runmat_accelerate_api::GpuTensorHandle,
    left: &runmat_accelerate_api::GpuTensorHandle,
    right: &runmat_accelerate_api::GpuTensorHandle,
    provider: &'static dyn runmat_accelerate_api::AccelProvider,
    operation: &'static str,
) -> crate::BuiltinResult<Value> {
    use crate::builtins::common::{broadcast::BroadcastPlan, gpu_helpers};
    use runmat_accelerate_api::{GpuTensorStorage, ProviderPrecision};
    let shape = BroadcastPlan::new(left.shape(), right.shape())
        .map_err(|error| {
            crate::build_runtime_error(format!("{operation}: {error}"))
                .with_builtin(operation)
                .build()
        })?
        .output_shape()
        .to_vec();
    let left_integer = runmat_accelerate_api::handle_integer_type(left);
    let right_integer = runmat_accelerate_api::handle_integer_type(right);
    let integer = if left_integer == right_integer {
        left_integer
    } else {
        None
    };
    let precision = if integer.is_some() {
        None
    } else {
        match (
            runmat_accelerate_api::handle_precision(left),
            runmat_accelerate_api::handle_precision(right),
        ) {
            (Some(ProviderPrecision::F32), Some(_)) | (Some(_), Some(ProviderPrecision::F32)) => {
                Some(ProviderPrecision::F32)
            }
            (Some(ProviderPrecision::F64), Some(ProviderPrecision::F64)) => {
                Some(ProviderPrecision::F64)
            }
            _ => None,
        }
    };
    let storage = if [left, right].iter().any(|handle| {
        runmat_accelerate_api::handle_storage(handle) == GpuTensorStorage::ComplexInterleaved
    }) {
        GpuTensorStorage::ComplexInterleaved
    } else {
        GpuTensorStorage::Real
    };
    let contract = gpu_helpers::BinaryGpuOutputContract {
        shape,
        storage,
        precision,
        integer,
        logical: false,
        alias: gpu_helpers::GpuOutputAliasPolicy::RequireDistinctAllocation,
    };
    if !gpu_helpers::binary_gpu_output_matches(&output, left, right, provider, &contract) {
        let error = crate::build_runtime_error(format!(
            "{operation}: provider returned invalid binary output"
        ))
        .with_builtin(operation)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build();
        return Err(gpu_helpers::reject_gpu_output(output, error));
    }
    let output = gpu_helpers::propagate_owned_output_provenance(output, [left, right])?;
    gpu_helpers::resident_gpu_value(output)
}

fn complex_pow_scalar(base_re: f64, base_im: f64, exp_re: f64, exp_im: f64) -> (f64, f64) {
    if base_re == 0.0 && base_im == 0.0 && exp_re == 0.0 && exp_im == 0.0 {
        return (1.0, 0.0);
    }
    if base_re == 0.0 && base_im == 0.0 && exp_im == 0.0 && exp_re > 0.0 {
        return (0.0, 0.0);
    }
    let r = (base_re.hypot(base_im)).max(0.0);
    if r == 0.0 {
        return (0.0, 0.0);
    }
    let theta = base_im.atan2(base_re);
    let ln_r = r.ln();
    let a = exp_re * ln_r - exp_im * theta;
    let b = exp_re * theta + exp_im * ln_r;
    let mag = a.exp();
    (mag * b.cos(), mag * b.sin())
}

fn complex_pow_scalar_f32(base_re: f32, base_im: f32, exp_re: f32, exp_im: f32) -> (f32, f32) {
    if base_re == 0.0 && base_im == 0.0 && exp_re == 0.0 && exp_im == 0.0 {
        return (1.0, 0.0);
    }
    if base_re == 0.0 && base_im == 0.0 && exp_im == 0.0 && exp_re > 0.0 {
        return (0.0, 0.0);
    }
    let radius = base_re.hypot(base_im).max(0.0);
    if radius == 0.0 {
        return (0.0, 0.0);
    }
    let theta = base_im.atan2(base_re);
    let log_radius = radius.ln();
    let real = exp_re * log_radius - exp_im * theta;
    let imag = exp_re * theta + exp_im * log_radius;
    let magnitude = real.exp();
    (magnitude * imag.cos(), magnitude * imag.sin())
}

fn scalar_real_value(value: &Value) -> Option<f64> {
    match value {
        Value::Num(n) => Some(*n),
        Value::Int(i) => Some(power_domain_scalar_from_integer(i)),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::Tensor(t) if tensor_utils::is_scalar_tensor(t) => {
            Some(tensor_utils::tensor_value_f64(t, 0))
        }
        _ => None,
    }
}

fn scalar_complex_value(value: &Value) -> Option<(f64, f64)> {
    match value {
        Value::Complex(re, im) => Some((*re, *im)),
        Value::ComplexTensor(t) if tensor_utils::is_scalar_complex_tensor(t) => {
            let value = tensor_utils::complex_tensor_value_complex64(t, 0);
            Some((value.re, value.im))
        }
        _ => None,
    }
}

enum PromotedComplexTensorValues<'a> {
    Raw(&'a [ComplexElement<f64>]),
    Exact(Vec<num_complex::Complex64>),
}

impl PromotedComplexTensorValues<'_> {
    fn len(&self) -> usize {
        match self {
            Self::Raw(values) => values.len(),
            Self::Exact(values) => values.len(),
        }
    }

    fn value_at(&self, index: usize) -> (f64, f64) {
        match self {
            Self::Raw(values) => values[index].into(),
            Self::Exact(values) => {
                let value = values[index];
                (value.re, value.im)
            }
        }
    }
}

fn promoted_complex_tensor_values(
    tensor: &runmat_value::ComplexTensor,
) -> PromotedComplexTensorValues<'_> {
    if let Some(values) = tensor.as_f64_slice() {
        PromotedComplexTensorValues::Raw(values)
    } else {
        PromotedComplexTensorValues::Exact(tensor_utils::complex_tensor_values_complex64(tensor))
    }
}

fn provider_scalar_from_integer(value: &IntValue) -> f64 {
    value.to_f64()
}

fn power_domain_scalar_from_integer(value: &IntValue) -> f64 {
    value.to_f64()
}

fn scalar_power_value(base: &Value, exponent: &Value) -> Option<Value> {
    let base_is_complex = matches!(base, Value::Complex(_, _) | Value::ComplexTensor(_));
    let exp_is_complex = matches!(exponent, Value::Complex(_, _) | Value::ComplexTensor(_));
    let base_val =
        scalar_complex_value(base).or_else(|| scalar_real_value(base).map(|v| (v, 0.0)))?;
    let exp_val =
        scalar_complex_value(exponent).or_else(|| scalar_real_value(exponent).map(|v| (v, 0.0)))?;
    let (br, bi) = base_val;
    let (er, ei) = exp_val;
    if base_is_complex || exp_is_complex || bi != 0.0 || ei != 0.0 {
        let (re, im) = complex_pow_scalar(br, bi, er, ei);
        return Some(Value::Complex(re, im));
    }
    let pow = br.powf(er);
    if pow.is_nan() {
        let (re, im) = complex_pow_scalar(br, 0.0, er, 0.0);
        Some(Value::Complex(re, im))
    } else {
        Some(Value::Num(pow))
    }
}

async fn to_host_value(v: &Value) -> Result<Value, String> {
    match v {
        Value::GpuTensor(h) => {
            if runmat_accelerate_api::provider_for_handle(h).is_some() {
                let gathered = crate::dispatcher::gather_if_needed_async(v)
                    .await
                    .map_err(|e| e.to_string())?;
                Ok(gathered)
            } else {
                // Fallback: zeros tensor with same shape
                let total: usize = h.shape().iter().product();
                Ok(Value::Tensor(
                    Tensor::new(vec![0.0; total], h.shape().to_vec()).map_err(|e| e.to_string())?,
                ))
            }
        }
        other => Ok(other.clone()),
    }
}

/// Element-wise negation: -A
/// Supports scalars and matrices
pub fn elementwise_neg(a: &Value) -> Result<Value, String> {
    match a {
        Value::Num(x) => Ok(Value::Num(-x)),
        Value::Complex(re, im) => Ok(Value::Complex(-*re, -*im)),
        Value::Int(value) => Ok(Value::Int(negate_integer_scalar(value.clone()))),
        Value::Bool(b) => Ok(Value::Bool(!b)), // Boolean negation
        Value::Tensor(m) => {
            let shape = m.shape().to_vec();
            let storage = m.clone().into_numeric_storage()?;
            let negated = match storage {
                NumericStorage::F64(values) => {
                    NumericStorage::F64(values.into_iter().map(|value| -value).collect())
                }
                NumericStorage::F32(values) => {
                    NumericStorage::F32(values.into_iter().map(|value| -value).collect())
                }
                storage => NumericStorage::from_integer_storage(negate_integer_storage(
                    &storage
                        .into_integer_storage()
                        .expect("non-floating numeric storage is integer"),
                )),
            };
            Tensor::from_numeric_storage(negated, shape).map(Value::Tensor)
        }
        _ => Err(format!(
            "Negation not supported for type: -{__vt_a}",
            __vt_a = crate::value_text!(a)
        )),
    }
}

fn negate_integer_scalar(value: IntValue) -> IntValue {
    match value {
        IntValue::I8(value) => IntValue::I8(value.saturating_neg()),
        IntValue::I16(value) => IntValue::I16(value.saturating_neg()),
        IntValue::I32(value) => IntValue::I32(value.saturating_neg()),
        IntValue::I64(value) => IntValue::I64(value.saturating_neg()),
        IntValue::U8(_) => IntValue::U8(0),
        IntValue::U16(_) => IntValue::U16(0),
        IntValue::U32(_) => IntValue::U32(0),
        IntValue::U64(_) => IntValue::U64(0),
    }
}

fn negate_integer_storage(storage: &IntegerStorage) -> IntegerStorage {
    match storage {
        IntegerStorage::I8(values) => {
            IntegerStorage::I8(values.iter().map(|value| value.saturating_neg()).collect())
        }
        IntegerStorage::I16(values) => {
            IntegerStorage::I16(values.iter().map(|value| value.saturating_neg()).collect())
        }
        IntegerStorage::I32(values) => {
            IntegerStorage::I32(values.iter().map(|value| value.saturating_neg()).collect())
        }
        IntegerStorage::I64(values) => {
            IntegerStorage::I64(values.iter().map(|value| value.saturating_neg()).collect())
        }
        IntegerStorage::U8(values) => IntegerStorage::U8(vec![0; values.len()]),
        IntegerStorage::U16(values) => IntegerStorage::U16(vec![0; values.len()]),
        IntegerStorage::U32(values) => IntegerStorage::U32(vec![0; values.len()]),
        IntegerStorage::U64(values) => IntegerStorage::U64(vec![0; values.len()]),
    }
}

/// Element-wise multiplication: A .* B
/// Supports matrix-matrix, matrix-scalar, and scalar-matrix operations
#[async_recursion::async_recursion(?Send)]
pub async fn elementwise_mul(a: &Value, b: &Value) -> crate::BuiltinResult<Value> {
    // GPU+scalar: keep on device if provider supports scalar mul
    if let Some(p) = runmat_accelerate_api::provider() {
        match (a, b) {
            (Value::GpuTensor(ga), Value::Num(s)) => {
                if let Ok(hc) = p.scalar_mul(ga, *s) {
                    return Ok(Value::GpuTensor(hc));
                }
            }
            (Value::Num(s), Value::GpuTensor(gb)) => {
                if let Ok(hc) = p.scalar_mul(gb, *s) {
                    return Ok(Value::GpuTensor(hc));
                }
            }
            (Value::GpuTensor(ga), Value::Int(i)) => {
                if let Ok(hc) = p.scalar_mul(ga, provider_scalar_from_integer(i)) {
                    return Ok(Value::GpuTensor(hc));
                }
            }
            (Value::Int(i), Value::GpuTensor(gb)) => {
                if let Ok(hc) = p.scalar_mul(gb, provider_scalar_from_integer(i)) {
                    return Ok(Value::GpuTensor(hc));
                }
            }
            _ => {}
        }
    }
    // If exactly one is GPU and no scalar fast-path, gather to host and recurse
    if matches!(a, Value::GpuTensor(_)) ^ matches!(b, Value::GpuTensor(_)) {
        let ah = to_host_value(a).await?;
        let bh = to_host_value(b).await?;
        return elementwise_mul(&ah, &bh).await;
    }
    if let (Value::GpuTensor(ha), Value::GpuTensor(hb)) = (a, b) {
        if let Ok(p) =
            crate::builtins::common::gpu_helpers::exact_provider_for_binary_inputs(ha, hb)
        {
            match p.elem_mul(ha, hb).await {
                Ok(hc) => return admit_binary_provider_result(hc, ha, hb, p, "times"),
                Err(error) if error.is_unsupported() => {}
                Err(error) => {
                    let diagnostic = crate::build_runtime_error(format!(
                        "times: provider execution failed: {error}"
                    ))
                    .with_builtin("times")
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .build();
                    return Err(crate::runtime_error::with_provider_execution_source(
                        diagnostic, error,
                    ));
                }
            }
        }
    }
    if let Some(result) = try_integer_binary(a, b, IntegerBinaryOp::Multiply, "times")? {
        return Ok(result);
    }
    let host: Result<Value, String> = match (a, b) {
        // Complex scalars
        (Value::Complex(ar, ai), Value::Complex(br, bi)) => {
            Ok(Value::Complex(ar * br - ai * bi, ar * bi + ai * br))
        }
        (Value::Complex(ar, ai), Value::Num(s)) => Ok(Value::Complex(ar * s, ai * s)),
        (Value::Num(s), Value::Complex(br, bi)) => Ok(Value::Complex(s * br, s * bi)),
        // Scalar-scalar case
        (Value::Num(x), Value::Num(y)) => Ok(Value::Num(x * y)),

        // Matrix-scalar cases (broadcasting)
        (Value::Tensor(m), Value::Num(s)) => multiply_real_tensor_scalar(m, *s),
        (Value::Num(s), Value::Tensor(m)) => multiply_real_tensor_scalar(m, *s),

        // Matrix-matrix case
        (Value::Tensor(m1), Value::Tensor(m2)) => {
            if m1.rows() != m2.rows() || m1.cols() != m2.cols() {
                return Err(format!(
                    "Matrix dimensions must agree for element-wise multiplication: {}x{} .* {}x{}",
                    m1.rows(),
                    m1.cols(),
                    m2.rows(),
                    m2.cols()
                )
                .into());
            }
            multiply_real_tensors(m1, m2)
        }

        // Complex tensors
        (Value::ComplexTensor(m1), Value::ComplexTensor(m2)) => {
            if m1.rows() != m2.rows() || m1.cols() != m2.cols() {
                return Err(format!(
                    "Matrix dimensions must agree for element-wise multiplication: {}x{} .* {}x{}",
                    m1.rows(),
                    m1.cols(),
                    m2.rows(),
                    m2.cols()
                )
                .into());
            }
            multiply_complex_tensors(m1, m2)
        }
        (Value::ComplexTensor(m), Value::Num(s)) => multiply_complex_tensor_scalar(m, *s),
        (Value::Num(s), Value::ComplexTensor(m)) => multiply_complex_tensor_scalar(m, *s),

        _ => Err(format!(
            "Element-wise multiplication not supported for types: {__vt_a} .* {__vt_b}",
            __vt_a = crate::value_text!(a),
            __vt_b = crate::value_text!(b)
        )),
    };
    host.map_err(Into::into)
}

fn multiply_real_tensor_scalar(tensor: &Tensor, scalar: f64) -> Result<Value, String> {
    let shape = tensor.shape().to_vec();
    let storage = tensor.clone().into_numeric_storage()?;
    let output = match storage {
        NumericStorage::F64(values) => {
            NumericStorage::F64(values.into_iter().map(|value| value * scalar).collect())
        }
        NumericStorage::F32(values) => {
            let scalar = scalar as f32;
            NumericStorage::F32(values.into_iter().map(|value| value * scalar).collect())
        }
        _ => {
            return Err(
                "element-wise integer multiplication did not use the exact integer path".into(),
            )
        }
    };
    Tensor::from_numeric_storage(output, shape).map(Value::Tensor)
}

fn multiply_real_tensors(lhs: &Tensor, rhs: &Tensor) -> Result<Value, String> {
    let shape = lhs.shape().to_vec();
    let lhs = lhs.clone().into_numeric_storage()?;
    let rhs = rhs.clone().into_numeric_storage()?;
    let output = match (lhs, rhs) {
        (NumericStorage::F64(lhs), NumericStorage::F64(rhs)) => NumericStorage::F64(
            lhs.into_iter()
                .zip(rhs)
                .map(|(left, right)| left * right)
                .collect(),
        ),
        (NumericStorage::F32(lhs), NumericStorage::F32(rhs)) => NumericStorage::F32(
            lhs.into_iter()
                .zip(rhs)
                .map(|(left, right)| left * right)
                .collect(),
        ),
        (NumericStorage::F32(lhs), NumericStorage::F64(rhs)) => NumericStorage::F32(
            lhs.into_iter()
                .zip(rhs)
                .map(|(left, right)| (f64::from(left) * right) as f32)
                .collect(),
        ),
        (NumericStorage::F64(lhs), NumericStorage::F32(rhs)) => NumericStorage::F32(
            lhs.into_iter()
                .zip(rhs)
                .map(|(left, right)| (left * f64::from(right)) as f32)
                .collect(),
        ),
        _ => {
            return Err(
                "element-wise integer multiplication did not use the exact integer path".into(),
            )
        }
    };
    Tensor::from_numeric_storage(output, shape).map(Value::Tensor)
}

fn multiply_complex_tensors(lhs: &ComplexTensor, rhs: &ComplexTensor) -> Result<Value, String> {
    let shape = lhs.shape().to_vec();
    let output = match (lhs.complex_storage(), rhs.complex_storage()) {
        (ComplexStorage::F64(lhs), ComplexStorage::F64(rhs)) => ComplexStorage::F64(
            lhs.iter()
                .zip(rhs)
                .map(|(&ComplexElement(ar, ai), &ComplexElement(br, bi))| {
                    (ar * br - ai * bi, ar * bi + ai * br)
                })
                .collect(),
        ),
        (ComplexStorage::F32(lhs), ComplexStorage::F32(rhs)) => ComplexStorage::F32(
            lhs.iter()
                .zip(rhs)
                .map(|(&ComplexElement(ar, ai), &ComplexElement(br, bi))| {
                    (ar * br - ai * bi, ar * bi + ai * br)
                })
                .collect(),
        ),
        (ComplexStorage::F32(lhs), ComplexStorage::F64(rhs)) => ComplexStorage::F32(
            lhs.iter()
                .zip(rhs)
                .map(|(&ComplexElement(ar, ai), &ComplexElement(br, bi))| {
                    let ar = f64::from(ar);
                    let ai = f64::from(ai);
                    ((ar * br - ai * bi) as f32, (ar * bi + ai * br) as f32)
                })
                .collect(),
        ),
        (ComplexStorage::F64(lhs), ComplexStorage::F32(rhs)) => ComplexStorage::F32(
            lhs.iter()
                .zip(rhs)
                .map(|(&ComplexElement(ar, ai), &ComplexElement(br, bi))| {
                    let br = f64::from(br);
                    let bi = f64::from(bi);
                    ((ar * br - ai * bi) as f32, (ar * bi + ai * br) as f32)
                })
                .collect(),
        ),
        _ => return multiply_promoted_complex_tensors(lhs, rhs),
    };
    ComplexTensor::from_complex_storage(output, shape).map(Value::ComplexTensor)
}

fn multiply_promoted_complex_tensors(
    lhs: &ComplexTensor,
    rhs: &ComplexTensor,
) -> Result<Value, String> {
    let lhs_values = promoted_complex_tensor_values(lhs);
    let rhs_values = promoted_complex_tensor_values(rhs);
    let mut output = Vec::with_capacity(lhs_values.len());
    for index in 0..lhs_values.len() {
        let (ar, ai) = lhs_values.value_at(index);
        let (br, bi) = rhs_values.value_at(index);
        output.push((ar * br - ai * bi, ar * bi + ai * br));
    }
    ComplexTensor::new(output, lhs.shape().to_vec()).map(Value::ComplexTensor)
}

fn multiply_complex_tensor_scalar(tensor: &ComplexTensor, scalar: f64) -> Result<Value, String> {
    let shape = tensor.shape().to_vec();
    let output = match tensor.complex_storage() {
        ComplexStorage::F64(values) => ComplexStorage::F64(
            values
                .iter()
                .map(|&ComplexElement(real, imag)| (real * scalar, imag * scalar))
                .collect(),
        ),
        ComplexStorage::F32(values) => {
            let scalar = scalar as f32;
            ComplexStorage::F32(
                values
                    .iter()
                    .map(|&ComplexElement(real, imag)| (real * scalar, imag * scalar))
                    .collect(),
            )
        }
        ComplexStorage::Integer(_) => {
            return multiply_promoted_complex_tensor_scalar(tensor, scalar)
        }
    };
    ComplexTensor::from_complex_storage(output, shape).map(Value::ComplexTensor)
}

fn multiply_promoted_complex_tensor_scalar(
    tensor: &ComplexTensor,
    scalar: f64,
) -> Result<Value, String> {
    let values = promoted_complex_tensor_values(tensor);
    let output = (0..values.len())
        .map(|index| {
            let (real, imag) = values.value_at(index);
            (real * scalar, imag * scalar)
        })
        .collect();
    ComplexTensor::new(output, tensor.shape().to_vec()).map(Value::ComplexTensor)
}

// elementwise_add has been retired in favor of the `plus` builtin

// elementwise_sub has been retired in favor of the `minus` builtin

/// Element-wise division: A ./ B
/// Supports matrix-matrix, matrix-scalar, and scalar-matrix operations
#[async_recursion::async_recursion(?Send)]
pub async fn elementwise_div(a: &Value, b: &Value) -> crate::BuiltinResult<Value> {
    // GPU+scalar: use scalar div when form is G ./ s or left-scalar s ./ G
    if let Some(p) = runmat_accelerate_api::provider() {
        match (a, b) {
            (Value::GpuTensor(ga), Value::Num(s)) => {
                if let Ok(hc) = p.scalar_div(ga, *s) {
                    return Ok(Value::GpuTensor(hc));
                }
            }
            (Value::GpuTensor(ga), Value::Int(i)) => {
                if let Ok(hc) = p.scalar_div(ga, provider_scalar_from_integer(i)) {
                    return Ok(Value::GpuTensor(hc));
                }
            }
            (Value::Num(s), Value::GpuTensor(gb)) => {
                if let Ok(hc) = p.scalar_rdiv(gb, *s) {
                    return Ok(Value::GpuTensor(hc));
                }
            }
            (Value::Int(i), Value::GpuTensor(gb)) => {
                if let Ok(hc) = p.scalar_rdiv(gb, provider_scalar_from_integer(i)) {
                    return Ok(Value::GpuTensor(hc));
                }
            }
            _ => {}
        }
    }
    if matches!(a, Value::GpuTensor(_)) ^ matches!(b, Value::GpuTensor(_)) {
        let ah = to_host_value(a).await?;
        let bh = to_host_value(b).await?;
        return elementwise_div(&ah, &bh).await;
    }
    if let (Value::GpuTensor(ha), Value::GpuTensor(hb)) = (a, b) {
        if let Ok(p) =
            crate::builtins::common::gpu_helpers::exact_provider_for_binary_inputs(ha, hb)
        {
            match p.elem_div(ha, hb).await {
                Ok(hc) => return admit_binary_provider_result(hc, ha, hb, p, "rdivide"),
                Err(error) if error.is_unsupported() => {}
                Err(error) => {
                    let diagnostic = crate::build_runtime_error(format!(
                        "rdivide: provider execution failed: {error}"
                    ))
                    .with_builtin("rdivide")
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .build();
                    return Err(crate::runtime_error::with_provider_execution_source(
                        diagnostic, error,
                    ));
                }
            }
        }
    }
    if let Some(result) = try_integer_binary(a, b, IntegerBinaryOp::Divide, "rdivide")? {
        return Ok(result);
    }
    let host: Result<Value, String> = match (a, b) {
        // Complex scalars
        (Value::Complex(ar, ai), Value::Complex(br, bi)) => {
            if *br == 0.0 && *bi == 0.0 {
                return Ok(Value::Num(f64::NAN));
            }
            let (re, im) = super::complex_arithmetic::divide_f64((*ar, *ai), (*br, *bi));
            Ok(Value::Complex(re, im))
        }
        (Value::Complex(ar, ai), Value::Num(s)) => Ok(Value::Complex(ar / s, ai / s)),
        (Value::Num(s), Value::Complex(br, bi)) => {
            if *br == 0.0 && *bi == 0.0 {
                return Ok(Value::Num(f64::NAN));
            }
            let (re, im) = super::complex_arithmetic::divide_f64((*s, 0.0), (*br, *bi));
            Ok(Value::Complex(re, im))
        }
        // Scalar-scalar case
        (Value::Num(x), Value::Num(y)) => {
            if *y == 0.0 {
                Ok(Value::Num(f64::INFINITY * x.signum()))
            } else {
                Ok(Value::Num(x / y))
            }
        }
        // Matrix-scalar cases (broadcasting)
        (Value::Tensor(m), Value::Num(s)) => divide_real_tensor_scalar(m, *s),
        (Value::Num(s), Value::Tensor(m)) => divide_scalar_real_tensor(*s, m),

        // Matrix-matrix case
        (Value::Tensor(m1), Value::Tensor(m2)) => {
            if m1.rows() != m2.rows() || m1.cols() != m2.cols() {
                return Err(format!(
                    "Matrix dimensions must agree for element-wise division: {}x{} ./ {}x{}",
                    m1.rows(),
                    m1.cols(),
                    m2.rows(),
                    m2.cols()
                )
                .into());
            }
            divide_real_tensors(m1, m2)
        }

        // Complex tensors
        (Value::ComplexTensor(m1), Value::ComplexTensor(m2)) => {
            if m1.rows() != m2.rows() || m1.cols() != m2.cols() {
                return Err(format!(
                    "Matrix dimensions must agree for element-wise division: {}x{} ./ {}x{}",
                    m1.rows(),
                    m1.cols(),
                    m2.rows(),
                    m2.cols()
                )
                .into());
            }
            divide_complex_tensors(m1, m2)
        }
        (Value::ComplexTensor(m), Value::Num(s)) => divide_complex_tensor_scalar(m, *s),
        (Value::Num(s), Value::ComplexTensor(m)) => divide_scalar_complex_tensor(*s, m),

        _ => Err(format!(
            "Element-wise division not supported for types: {__vt_a} ./ {__vt_b}",
            __vt_a = crate::value_text!(a),
            __vt_b = crate::value_text!(b)
        )),
    };
    host.map_err(Into::into)
}

fn divide_real_tensor_scalar(tensor: &Tensor, scalar: f64) -> Result<Value, String> {
    let shape = tensor.shape().to_vec();
    let storage = tensor.clone().into_numeric_storage()?;
    let output = match storage {
        NumericStorage::F64(values) => NumericStorage::F64(
            values
                .into_iter()
                .map(|value| divide_real_value_f64(value, scalar))
                .collect(),
        ),
        NumericStorage::F32(values) => {
            let scalar = scalar as f32;
            NumericStorage::F32(
                values
                    .into_iter()
                    .map(|value| divide_real_value_f32(value, scalar))
                    .collect(),
            )
        }
        _ => return Err("element-wise integer division did not use the exact integer path".into()),
    };
    Tensor::from_numeric_storage(output, shape).map(Value::Tensor)
}

fn divide_scalar_real_tensor(scalar: f64, tensor: &Tensor) -> Result<Value, String> {
    let shape = tensor.shape().to_vec();
    let storage = tensor.clone().into_numeric_storage()?;
    let output = match storage {
        NumericStorage::F64(values) => NumericStorage::F64(
            values
                .into_iter()
                .map(|value| divide_real_value_f64(scalar, value))
                .collect(),
        ),
        NumericStorage::F32(values) => {
            let scalar = scalar as f32;
            NumericStorage::F32(
                values
                    .into_iter()
                    .map(|value| divide_real_value_f32(scalar, value))
                    .collect(),
            )
        }
        _ => return Err("element-wise integer division did not use the exact integer path".into()),
    };
    Tensor::from_numeric_storage(output, shape).map(Value::Tensor)
}

fn divide_real_tensors(lhs: &Tensor, rhs: &Tensor) -> Result<Value, String> {
    let shape = lhs.shape().to_vec();
    let lhs = lhs.clone().into_numeric_storage()?;
    let rhs = rhs.clone().into_numeric_storage()?;
    let output = match (lhs, rhs) {
        (NumericStorage::F64(lhs), NumericStorage::F64(rhs)) => NumericStorage::F64(
            lhs.into_iter()
                .zip(rhs)
                .map(|(left, right)| divide_real_value_f64(left, right))
                .collect(),
        ),
        (NumericStorage::F32(lhs), NumericStorage::F32(rhs)) => NumericStorage::F32(
            lhs.into_iter()
                .zip(rhs)
                .map(|(left, right)| divide_real_value_f32(left, right))
                .collect(),
        ),
        (NumericStorage::F32(lhs), NumericStorage::F64(rhs)) => NumericStorage::F32(
            lhs.into_iter()
                .zip(rhs)
                .map(|(left, right)| divide_real_value_f64(f64::from(left), right) as f32)
                .collect(),
        ),
        (NumericStorage::F64(lhs), NumericStorage::F32(rhs)) => NumericStorage::F32(
            lhs.into_iter()
                .zip(rhs)
                .map(|(left, right)| divide_real_value_f64(left, f64::from(right)) as f32)
                .collect(),
        ),
        _ => return Err("element-wise integer division did not use the exact integer path".into()),
    };
    Tensor::from_numeric_storage(output, shape).map(Value::Tensor)
}

fn divide_real_value_f64(numerator: f64, denominator: f64) -> f64 {
    if denominator == 0.0 {
        f64::INFINITY * numerator.signum()
    } else {
        numerator / denominator
    }
}

fn divide_real_value_f32(numerator: f32, denominator: f32) -> f32 {
    if denominator == 0.0 {
        f32::INFINITY * numerator.signum()
    } else {
        numerator / denominator
    }
}

fn divide_complex_tensors(lhs: &ComplexTensor, rhs: &ComplexTensor) -> Result<Value, String> {
    let shape = lhs.shape().to_vec();
    let output = match (lhs.complex_storage(), rhs.complex_storage()) {
        (ComplexStorage::F64(lhs), ComplexStorage::F64(rhs)) => ComplexStorage::F64(
            lhs.iter()
                .zip(rhs)
                .map(|(&left, &right)| divide_complex_value_f64(left.into(), right.into()))
                .collect(),
        ),
        (ComplexStorage::F32(lhs), ComplexStorage::F32(rhs)) => ComplexStorage::F32(
            lhs.iter()
                .zip(rhs)
                .map(|(&left, &right)| divide_complex_value_f32(left.into(), right.into()))
                .collect(),
        ),
        (ComplexStorage::F32(lhs), ComplexStorage::F64(rhs)) => ComplexStorage::F32(
            lhs.iter()
                .zip(rhs)
                .map(|(&ComplexElement(ar, ai), &right)| {
                    let (real, imag) =
                        divide_complex_value_f64((f64::from(ar), f64::from(ai)), right.into());
                    (real as f32, imag as f32)
                })
                .collect(),
        ),
        (ComplexStorage::F64(lhs), ComplexStorage::F32(rhs)) => ComplexStorage::F32(
            lhs.iter()
                .zip(rhs)
                .map(|(&left, &ComplexElement(br, bi))| {
                    let (real, imag) =
                        divide_complex_value_f64(left.into(), (f64::from(br), f64::from(bi)));
                    (real as f32, imag as f32)
                })
                .collect(),
        ),
        _ => return divide_promoted_complex_tensors(lhs, rhs),
    };
    ComplexTensor::from_complex_storage(output, shape).map(Value::ComplexTensor)
}

fn divide_promoted_complex_tensors(
    lhs: &ComplexTensor,
    rhs: &ComplexTensor,
) -> Result<Value, String> {
    let lhs_values = promoted_complex_tensor_values(lhs);
    let rhs_values = promoted_complex_tensor_values(rhs);
    let output = (0..lhs_values.len())
        .map(|index| {
            divide_complex_value_f64(lhs_values.value_at(index), rhs_values.value_at(index))
        })
        .collect();
    ComplexTensor::new(output, lhs.shape().to_vec()).map(Value::ComplexTensor)
}

fn divide_complex_tensor_scalar(tensor: &ComplexTensor, scalar: f64) -> Result<Value, String> {
    let shape = tensor.shape().to_vec();
    let output = match tensor.complex_storage() {
        ComplexStorage::F64(values) => ComplexStorage::F64(
            values
                .iter()
                .map(|&ComplexElement(real, imag)| (real / scalar, imag / scalar))
                .collect(),
        ),
        ComplexStorage::F32(values) => {
            let scalar = scalar as f32;
            ComplexStorage::F32(
                values
                    .iter()
                    .map(|&ComplexElement(real, imag)| (real / scalar, imag / scalar))
                    .collect(),
            )
        }
        ComplexStorage::Integer(_) => return divide_promoted_complex_tensor_scalar(tensor, scalar),
    };
    ComplexTensor::from_complex_storage(output, shape).map(Value::ComplexTensor)
}

fn divide_promoted_complex_tensor_scalar(
    tensor: &ComplexTensor,
    scalar: f64,
) -> Result<Value, String> {
    let values = promoted_complex_tensor_values(tensor);
    let output = (0..values.len())
        .map(|index| {
            let (real, imag) = values.value_at(index);
            (real / scalar, imag / scalar)
        })
        .collect();
    ComplexTensor::new(output, tensor.shape().to_vec()).map(Value::ComplexTensor)
}

fn divide_scalar_complex_tensor(scalar: f64, tensor: &ComplexTensor) -> Result<Value, String> {
    let shape = tensor.shape().to_vec();
    let output = match tensor.complex_storage() {
        ComplexStorage::F64(values) => ComplexStorage::F64(
            values
                .iter()
                .map(|&denominator| divide_complex_value_f64((scalar, 0.0), denominator.into()))
                .collect(),
        ),
        ComplexStorage::F32(values) => {
            let scalar = scalar as f32;
            ComplexStorage::F32(
                values
                    .iter()
                    .map(|&denominator| divide_complex_value_f32((scalar, 0.0), denominator.into()))
                    .collect(),
            )
        }
        ComplexStorage::Integer(_) => return divide_scalar_promoted_complex_tensor(scalar, tensor),
    };
    ComplexTensor::from_complex_storage(output, shape).map(Value::ComplexTensor)
}

fn divide_scalar_promoted_complex_tensor(
    scalar: f64,
    tensor: &ComplexTensor,
) -> Result<Value, String> {
    let values = promoted_complex_tensor_values(tensor);
    let output = (0..values.len())
        .map(|index| divide_complex_value_f64((scalar, 0.0), values.value_at(index)))
        .collect();
    ComplexTensor::new(output, tensor.shape().to_vec()).map(Value::ComplexTensor)
}

fn divide_complex_value_f64(numerator: (f64, f64), denominator: (f64, f64)) -> (f64, f64) {
    super::complex_arithmetic::divide_f64(numerator, denominator)
}

fn divide_complex_value_f32(numerator: (f32, f32), denominator: (f32, f32)) -> (f32, f32) {
    super::complex_arithmetic::divide_f32(numerator, denominator)
}

/// Regular power operation: A ^ B  
/// For matrices, this is matrix exponentiation (A^n where n is integer)
/// For scalars, this is regular exponentiation
#[derive(Debug)]
pub enum MatrixPowerEvaluationError {
    InvalidExponent(String),
    Matrix(crate::builtins::common::matrix::MatrixPowerError),
    IntegerArithmetic(String),
    UnsupportedOperands(String),
}

impl std::fmt::Display for MatrixPowerEvaluationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidExponent(message)
            | Self::IntegerArithmetic(message)
            | Self::UnsupportedOperands(message) => formatter.write_str(message),
            Self::Matrix(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for MatrixPowerEvaluationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Matrix(error) => Some(error),
            _ => None,
        }
    }
}

impl From<crate::builtins::common::matrix::MatrixPowerError> for MatrixPowerEvaluationError {
    fn from(error: crate::builtins::common::matrix::MatrixPowerError) -> Self {
        Self::Matrix(error)
    }
}

pub fn power(a: &Value, b: &Value) -> Result<Value, String> {
    power_typed(a, b).map_err(|error| error.to_string())
}

pub(crate) fn power_typed(a: &Value, b: &Value) -> Result<Value, MatrixPowerEvaluationError> {
    // A 1-by-1 double array is a scalar operand of `^`, as in `A^[2]`.
    let scalar = |value: &Value| match value {
        Value::Tensor(tensor) if tensor.shape().iter().all(|&extent| extent == 1) => tensor
            .as_f64_slice()
            .and_then(|values| values.first().copied())
            .map(Value::Num),
        _ => None,
    };
    if let Some(b) = scalar(b) {
        return power_typed(a, &b);
    }
    if let (Some(a), Value::Num(_) | Value::Complex(_, _)) = (scalar(a), b) {
        return power_typed(&a, b);
    }
    if scalar_power_integer_candidate(a) && scalar_power_integer_candidate(b) {
        if let Some(result) = try_integer_binary(a, b, IntegerBinaryOp::Power, "power")
            .map_err(MatrixPowerEvaluationError::IntegerArithmetic)?
        {
            return Ok(result);
        }
    }
    if let Some(result) = scalar_power_value(a, b) {
        return Ok(result);
    }
    match (a, b) {
        // Scalar cases - include complex
        (Value::Complex(ar, ai), Value::Complex(br, bi)) => {
            let (r, i) = complex_pow_scalar(*ar, *ai, *br, *bi);
            Ok(Value::Complex(r, i))
        }
        (Value::Complex(ar, ai), Value::Num(y)) => {
            let (r, i) = complex_pow_scalar(*ar, *ai, *y, 0.0);
            Ok(Value::Complex(r, i))
        }
        (Value::Num(x), Value::Complex(br, bi)) => {
            let (r, i) = complex_pow_scalar(*x, 0.0, *br, *bi);
            Ok(Value::Complex(r, i))
        }
        // Scalar cases - real only
        (Value::Num(x), Value::Num(y)) => Ok(Value::Num(x.powf(*y))),

        // Matrix^scalar case - matrix exponentiation
        (Value::Tensor(m), Value::Num(s)) => {
            let result = matrix_power(m, matrix_power_exponent_from_f64(*s)?)?;
            Ok(Value::Tensor(result))
        }
        (Value::Tensor(m), Value::Int(s)) => {
            let result = matrix_power(m, matrix_power_exponent_from_int(s)?)?;
            Ok(Value::Tensor(result))
        }

        // Complex matrix^integer case
        (Value::ComplexTensor(m), Value::Num(s)) => {
            let result = crate::builtins::common::matrix::complex_matrix_power(
                m,
                matrix_power_exponent_from_f64(*s)?,
            )?;
            Ok(Value::ComplexTensor(result))
        }
        (Value::ComplexTensor(m), Value::Int(s)) => {
            let result = crate::builtins::common::matrix::complex_matrix_power(
                m,
                matrix_power_exponent_from_int(s)?,
            )?;
            Ok(Value::ComplexTensor(result))
        }

        // Other cases not supported for regular matrix power
        _ => Err(MatrixPowerEvaluationError::UnsupportedOperands(format!(
            "Power operation not supported for types: {__vt_a} ^ {__vt_b}",
            __vt_a = crate::value_text!(a),
            __vt_b = crate::value_text!(b)
        ))),
    }
}

fn scalar_power_integer_candidate(value: &Value) -> bool {
    match value {
        Value::Int(_) | Value::Num(_) | Value::Bool(_) => true,
        Value::Tensor(tensor) => tensor_utils::is_scalar_tensor(tensor),
        Value::LogicalArray(array) => array.data.len() == 1,
        _ => false,
    }
}

fn matrix_power_exponent_from_f64(value: f64) -> Result<i32, MatrixPowerEvaluationError> {
    if !value.is_finite() || value.fract() != 0.0 {
        return Err(MatrixPowerEvaluationError::InvalidExponent(
            "Matrix power requires integer exponent".to_string(),
        ));
    }
    if value < i32::MIN as f64 || value > i32::MAX as f64 {
        return Err(MatrixPowerEvaluationError::InvalidExponent(
            "Matrix power exponent is outside the supported int32 range".to_string(),
        ));
    }
    Ok(value as i32)
}

fn matrix_power_exponent_from_int(value: &IntValue) -> Result<i32, MatrixPowerEvaluationError> {
    value.try_to_i32().ok_or_else(|| {
        MatrixPowerEvaluationError::InvalidExponent(
            "Matrix power exponent is outside the supported int32 range".to_string(),
        )
    })
}

/// Element-wise power: A .^ B
/// Supports matrix-matrix, matrix-scalar, and scalar-matrix operations
pub fn elementwise_pow(a: &Value, b: &Value) -> Result<Value, String> {
    if let Some(result) = try_integer_binary(a, b, IntegerBinaryOp::Power, "power")? {
        return Ok(result);
    }
    match (a, b) {
        // Complex scalar cases
        (Value::Complex(ar, ai), Value::Complex(br, bi)) => {
            let (r, i) = complex_pow_scalar(*ar, *ai, *br, *bi);
            Ok(Value::Complex(r, i))
        }
        (Value::Complex(ar, ai), Value::Num(y)) => {
            let (r, i) = complex_pow_scalar(*ar, *ai, *y, 0.0);
            Ok(Value::Complex(r, i))
        }
        (Value::Num(x), Value::Complex(br, bi)) => {
            let (r, i) = complex_pow_scalar(*x, 0.0, *br, *bi);
            Ok(Value::Complex(r, i))
        }
        // Scalar-scalar case
        (Value::Num(x), Value::Num(y)) => Ok(Value::Num(x.powf(*y))),

        // Matrix-scalar cases (broadcasting)
        (Value::Tensor(m), Value::Num(s)) => power_real_tensor_scalar(m, *s),
        (Value::Num(s), Value::Tensor(m)) => power_scalar_real_tensor(*s, m),

        // Matrix-matrix case
        (Value::Tensor(m1), Value::Tensor(m2)) => {
            if m1.rows() != m2.rows() || m1.cols() != m2.cols() {
                return Err(format!(
                    "Matrix dimensions must agree for element-wise power: {}x{} .^ {}x{}",
                    m1.rows(),
                    m1.cols(),
                    m2.rows(),
                    m2.cols()
                ));
            }
            power_real_tensors(m1, m2)
        }

        // Complex tensor element-wise power
        (Value::ComplexTensor(m1), Value::ComplexTensor(m2)) => {
            if m1.rows() != m2.rows() || m1.cols() != m2.cols() {
                return Err(format!(
                    "Matrix dimensions must agree for element-wise power: {}x{} .^ {}x{}",
                    m1.rows(),
                    m1.cols(),
                    m2.rows(),
                    m2.cols()
                ));
            }
            power_complex_tensors(m1, m2)
        }
        (Value::ComplexTensor(m), Value::Num(s)) => power_complex_tensor_scalar(m, (*s, 0.0)),
        (Value::ComplexTensor(m), Value::Complex(br, bi)) => {
            power_complex_tensor_scalar(m, (*br, *bi))
        }
        (Value::Num(s), Value::ComplexTensor(m)) => power_scalar_complex_tensor((*s, 0.0), m),
        (Value::Complex(br, bi), Value::ComplexTensor(m)) => {
            power_scalar_complex_tensor((*br, *bi), m)
        }

        _ => Err(format!(
            "Element-wise power not supported for types: {__vt_a} .^ {__vt_b}",
            __vt_a = crate::value_text!(a),
            __vt_b = crate::value_text!(b)
        )),
    }
}

fn power_real_tensor_scalar(tensor: &Tensor, exponent: f64) -> Result<Value, String> {
    let shape = tensor.shape().to_vec();
    let storage = tensor.clone().into_numeric_storage()?;
    let output = match storage {
        NumericStorage::F64(values) => NumericStorage::F64(
            values
                .into_iter()
                .map(|value| value.powf(exponent))
                .collect(),
        ),
        NumericStorage::F32(values) => {
            let exponent = exponent as f32;
            NumericStorage::F32(
                values
                    .into_iter()
                    .map(|value| value.powf(exponent))
                    .collect(),
            )
        }
        _ => return Err("element-wise integer power did not use the exact integer path".into()),
    };
    Tensor::from_numeric_storage(output, shape).map(Value::Tensor)
}

fn power_scalar_real_tensor(base: f64, tensor: &Tensor) -> Result<Value, String> {
    let shape = tensor.shape().to_vec();
    let storage = tensor.clone().into_numeric_storage()?;
    let output = match storage {
        NumericStorage::F64(values) => {
            NumericStorage::F64(values.into_iter().map(|value| base.powf(value)).collect())
        }
        NumericStorage::F32(values) => {
            let base = base as f32;
            NumericStorage::F32(values.into_iter().map(|value| base.powf(value)).collect())
        }
        _ => return Err("element-wise integer power did not use the exact integer path".into()),
    };
    Tensor::from_numeric_storage(output, shape).map(Value::Tensor)
}

fn power_real_tensors(base: &Tensor, exponent: &Tensor) -> Result<Value, String> {
    let shape = base.shape().to_vec();
    let base = base.clone().into_numeric_storage()?;
    let exponent = exponent.clone().into_numeric_storage()?;
    let output = match (base, exponent) {
        (NumericStorage::F64(base), NumericStorage::F64(exponent)) => NumericStorage::F64(
            base.into_iter()
                .zip(exponent)
                .map(|(base, exponent)| base.powf(exponent))
                .collect(),
        ),
        (NumericStorage::F32(base), NumericStorage::F32(exponent)) => NumericStorage::F32(
            base.into_iter()
                .zip(exponent)
                .map(|(base, exponent)| base.powf(exponent))
                .collect(),
        ),
        (NumericStorage::F32(base), NumericStorage::F64(exponent)) => NumericStorage::F32(
            base.into_iter()
                .zip(exponent)
                .map(|(base, exponent)| f64::from(base).powf(exponent) as f32)
                .collect(),
        ),
        (NumericStorage::F64(base), NumericStorage::F32(exponent)) => NumericStorage::F32(
            base.into_iter()
                .zip(exponent)
                .map(|(base, exponent)| base.powf(f64::from(exponent)) as f32)
                .collect(),
        ),
        _ => return Err("element-wise integer power did not use the exact integer path".into()),
    };
    Tensor::from_numeric_storage(output, shape).map(Value::Tensor)
}

fn power_complex_tensors(base: &ComplexTensor, exponent: &ComplexTensor) -> Result<Value, String> {
    let shape = base.shape().to_vec();
    let output = match (base.complex_storage(), exponent.complex_storage()) {
        (ComplexStorage::F64(base), ComplexStorage::F64(exponent)) => ComplexStorage::F64(
            base.iter()
                .zip(exponent)
                .map(|(&ComplexElement(br, bi), &ComplexElement(er, ei))| {
                    complex_pow_scalar(br, bi, er, ei)
                })
                .collect(),
        ),
        (ComplexStorage::F32(base), ComplexStorage::F32(exponent)) => ComplexStorage::F32(
            base.iter()
                .zip(exponent)
                .map(|(&ComplexElement(br, bi), &ComplexElement(er, ei))| {
                    complex_pow_scalar_f32(br, bi, er, ei)
                })
                .collect(),
        ),
        (ComplexStorage::F32(base), ComplexStorage::F64(exponent)) => ComplexStorage::F32(
            base.iter()
                .zip(exponent)
                .map(|(&ComplexElement(br, bi), &ComplexElement(er, ei))| {
                    let (real, imag) = complex_pow_scalar(f64::from(br), f64::from(bi), er, ei);
                    (real as f32, imag as f32)
                })
                .collect(),
        ),
        (ComplexStorage::F64(base), ComplexStorage::F32(exponent)) => ComplexStorage::F32(
            base.iter()
                .zip(exponent)
                .map(|(&ComplexElement(br, bi), &ComplexElement(er, ei))| {
                    let (real, imag) = complex_pow_scalar(br, bi, f64::from(er), f64::from(ei));
                    (real as f32, imag as f32)
                })
                .collect(),
        ),
        _ => return power_promoted_complex_tensors(base, exponent),
    };
    ComplexTensor::from_complex_storage(output, shape).map(Value::ComplexTensor)
}

fn power_promoted_complex_tensors(
    base: &ComplexTensor,
    exponent: &ComplexTensor,
) -> Result<Value, String> {
    let base_values = promoted_complex_tensor_values(base);
    let exponent_values = promoted_complex_tensor_values(exponent);
    let output = (0..base_values.len())
        .map(|index| {
            let (br, bi) = base_values.value_at(index);
            let (er, ei) = exponent_values.value_at(index);
            complex_pow_scalar(br, bi, er, ei)
        })
        .collect();
    ComplexTensor::new(output, base.shape().to_vec()).map(Value::ComplexTensor)
}

fn power_complex_tensor_scalar(
    base: &ComplexTensor,
    exponent: (f64, f64),
) -> Result<Value, String> {
    let shape = base.shape().to_vec();
    let output = match base.complex_storage() {
        ComplexStorage::F64(values) => ComplexStorage::F64(
            values
                .iter()
                .map(|&ComplexElement(br, bi)| complex_pow_scalar(br, bi, exponent.0, exponent.1))
                .collect(),
        ),
        ComplexStorage::F32(values) => {
            let exponent = (exponent.0 as f32, exponent.1 as f32);
            ComplexStorage::F32(
                values
                    .iter()
                    .map(|&ComplexElement(br, bi)| {
                        complex_pow_scalar_f32(br, bi, exponent.0, exponent.1)
                    })
                    .collect(),
            )
        }
        ComplexStorage::Integer(_) => return power_promoted_complex_tensor_scalar(base, exponent),
    };
    ComplexTensor::from_complex_storage(output, shape).map(Value::ComplexTensor)
}

fn power_promoted_complex_tensor_scalar(
    base: &ComplexTensor,
    exponent: (f64, f64),
) -> Result<Value, String> {
    let values = promoted_complex_tensor_values(base);
    let output = (0..values.len())
        .map(|index| {
            let (br, bi) = values.value_at(index);
            complex_pow_scalar(br, bi, exponent.0, exponent.1)
        })
        .collect();
    ComplexTensor::new(output, base.shape().to_vec()).map(Value::ComplexTensor)
}

fn power_scalar_complex_tensor(
    base: (f64, f64),
    exponent: &ComplexTensor,
) -> Result<Value, String> {
    let shape = exponent.shape().to_vec();
    let output = match exponent.complex_storage() {
        ComplexStorage::F64(values) => ComplexStorage::F64(
            values
                .iter()
                .map(|&ComplexElement(er, ei)| complex_pow_scalar(base.0, base.1, er, ei))
                .collect(),
        ),
        ComplexStorage::F32(values) => {
            let base = (base.0 as f32, base.1 as f32);
            ComplexStorage::F32(
                values
                    .iter()
                    .map(|&ComplexElement(er, ei)| complex_pow_scalar_f32(base.0, base.1, er, ei))
                    .collect(),
            )
        }
        ComplexStorage::Integer(_) => return power_scalar_promoted_complex_tensor(base, exponent),
    };
    ComplexTensor::from_complex_storage(output, shape).map(Value::ComplexTensor)
}

fn power_scalar_promoted_complex_tensor(
    base: (f64, f64),
    exponent: &ComplexTensor,
) -> Result<Value, String> {
    let values = promoted_complex_tensor_values(exponent);
    let output = (0..values.len())
        .map(|index| {
            let (er, ei) = values.value_at(index);
            complex_pow_scalar(base.0, base.1, er, ei)
        })
        .collect();
    ComplexTensor::new(output, exponent.shape().to_vec()).map(Value::ComplexTensor)
}

// Element-wise operations are not directly exposed as runtime builtins because they need
// to handle multiple types (Value enum variants). Instead, they are called directly from
// the interpreter and JIT compiler using the elementwise_* functions above.

#[cfg(test)]
mod tests;

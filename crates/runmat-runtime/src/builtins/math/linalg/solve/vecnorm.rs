//! MATLAB-compatible `vecnorm` builtin.

use runmat_accelerate_api::GpuTensorHandle;
#[cfg(test)]
use runmat_builtins::VECNORM_DESCRIPTOR;
use runmat_builtins::{
    BuiltinErrorDescriptor, VECNORM_ERROR_INTERNAL, VECNORM_ERROR_INVALID_ARGUMENT,
    VECNORM_ERROR_INVALID_INPUT, VECNORM_INTEGER_INPUT_EXTENSION, VECNORM_INTEGER_ORDER_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{ComplexTensor, IntValue, NumericDType, Tensor, Value};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ScalarType, ShapeRequirements,
};
use crate::builtins::common::{gpu_helpers, tensor};
use crate::builtins::math::linalg::solve::norm::{root_sum_of_squares, NormOrder};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const NAME: &str = "vecnorm";

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::linalg::solve::vecnorm")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: NAME,
    op_kind: GpuOpKind::Reduction,
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: Some(1024),
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "RunMat gathers GPU tensors, computes vector-wise norms on the host, and uploads the result when a provider is active.",
};

#[runmat_macros::register_fusion_spec(
    builtin_path = "crate::builtins::math::linalg::solve::vecnorm"
)]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: NAME,
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: true,
    notes: "Vector-wise norm is a shape-changing reduction and currently executes through the runtime path.",
};

fn error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn argument_error(message: impl Into<String>) -> RuntimeError {
    error_with_message(message, &VECNORM_ERROR_INVALID_ARGUMENT)
}

fn input_error(message: impl Into<String>) -> RuntimeError {
    error_with_message(message, &VECNORM_ERROR_INVALID_INPUT)
}

fn internal_error(message: impl Into<String>) -> RuntimeError {
    error_with_message(message, &VECNORM_ERROR_INTERNAL)
}

fn map_control_flow(err: RuntimeError) -> RuntimeError {
    if err.message() == "interaction pending..." {
        return build_runtime_error("interaction pending...")
            .with_builtin(NAME)
            .build();
    }
    let mut builder = build_runtime_error(err.message()).with_builtin(NAME);
    if let Some(identifier) = err.identifier() {
        builder = builder.with_identifier(identifier.to_string());
    }
    if let Some(task_id) = err.context.task_id.clone() {
        builder = builder.with_task_id(task_id);
    }
    if !err.context.call_stack.is_empty() {
        builder = builder.with_call_stack(err.context.call_stack.clone());
    }
    if let Some(phase) = err.context.phase.clone() {
        builder = builder.with_phase(phase);
    }
    builder.with_source(err).build()
}

#[runtime_builtin(
    name = "vecnorm",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::linalg::solve::vecnorm"
)]
async fn vecnorm_builtin(
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if !matches!(&value, Value::ComplexTensor(_)) {
        crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
            &value,
            &VECNORM_INTEGER_INPUT_EXTENSION,
            NAME,
            "input",
        )
        .await?;
    }
    if let Some(order) = rest.first() {
        crate::builtins::common::validation::ensure_runmat_integer_f64_boundary(
            order,
            &VECNORM_INTEGER_ORDER_EXTENSION,
            NAME,
            "norm order",
        )
        .await?;
    }
    let args = VecnormArgs::parse(rest.view())?;
    match value {
        Value::GpuTensor(handle) => vecnorm_gpu(handle, args).await,
        Value::ComplexTensor(tensor) => {
            crate::builtins::common::validation::reject_typed_complex_integer_tensor(
                &tensor, NAME,
            )?;
            let result = vecnorm_complex_tensor(&tensor, args)?;
            Ok(tensor::tensor_into_value(result))
        }
        Value::Complex(re, im) => {
            let tensor = ComplexTensor::new(vec![(re, im)], vec![1, 1]).map_err(input_error)?;
            let result = vecnorm_complex_tensor(&tensor, args)?;
            Ok(tensor::tensor_into_value(result))
        }
        other => {
            let tensor = tensor::value_into_tensor_for(NAME, other).map_err(input_error)?;
            let result = vecnorm_real_tensor(&tensor, args)?;
            Ok(tensor::tensor_into_value(result))
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct VecnormArgs {
    order: NormOrder,
    dim: Option<usize>,
}

impl VecnormArgs {
    fn parse(args: crate::call::FunctionArgumentView<'_>) -> BuiltinResult<Self> {
        match args.len() {
            0 => Ok(Self {
                order: NormOrder::Two,
                dim: None,
            }),
            1 => Ok(Self {
                order: parse_order(&args[0])?,
                dim: None,
            }),
            2 => Ok(Self {
                order: parse_order(&args[0])?,
                dim: Some(parse_dim(&args[1])?),
            }),
            _ => Err(argument_error(format!(
                "{NAME}: expected A, A,p, or A,p,dim."
            ))),
        }
    }
}

async fn vecnorm_gpu(handle: GpuTensorHandle, args: VecnormArgs) -> BuiltinResult<Value> {
    let tensor = gpu_helpers::gather_tensor_async(&handle)
        .await
        .map_err(map_control_flow)?;
    let result = vecnorm_real_tensor(&tensor, args)?;
    gpu_helpers::restore_class_preserving_value(&handle, tensor::tensor_into_value(result), NAME)
        .map_err(map_control_flow)
}

fn vecnorm_real_tensor(tensor: &Tensor, args: VecnormArgs) -> BuiltinResult<Tensor> {
    let dim = resolve_dim(tensor.shape(), args.dim);
    let dtype = if tensor.numeric_dtype() == NumericDType::F32 {
        NumericDType::F32
    } else {
        NumericDType::F64
    };
    let result = reduce_magnitudes(
        tensor.shape(),
        dim,
        args.order,
        // The compatibility gate proves that any accepted integer extension
        // can enter this floating norm domain without rounding.
        |index| tensor::tensor_value_f64(tensor, index).abs(),
        dtype,
    )?;
    Ok(result)
}

fn vecnorm_complex_tensor(tensor: &ComplexTensor, args: VecnormArgs) -> BuiltinResult<Tensor> {
    let dim = resolve_dim(tensor.shape(), args.dim);
    let dtype = if tensor.numeric_dtype() == NumericDType::F32 {
        NumericDType::F32
    } else {
        NumericDType::F64
    };
    let values = tensor.materialize_f64();
    reduce_magnitudes(
        tensor.shape(),
        dim,
        args.order,
        |index| values[index].0.hypot(values[index].1),
        dtype,
    )
}

fn reduce_magnitudes<F>(
    shape: &[usize],
    dim: usize,
    order: NormOrder,
    mut magnitude_at: F,
    dtype: NumericDType,
) -> BuiltinResult<Tensor>
where
    F: FnMut(usize) -> f64,
{
    let len: usize = shape.iter().product();
    if len == 0 {
        let out_shape = output_shape(shape, dim);
        let out_len: usize = out_shape.iter().product();
        return Tensor::new_with_dtype(vec![0.0; out_len], out_shape, dtype)
            .map_err(|err| internal_error(format!("{NAME}: {err}")));
    }

    let rank = shape.len();
    if rank == 0 || dim >= rank || shape[dim] == 1 {
        let data = (0..len)
            .map(|index| cast_output(magnitude_at(index), dtype))
            .collect();
        return Tensor::new_with_dtype(data, shape.to_vec(), dtype)
            .map_err(|err| internal_error(format!("{NAME}: {err}")));
    }

    let strides = strides_for(shape);
    let out_shape = output_shape(shape, dim);
    let out_len: usize = out_shape.iter().product();
    let dim_len = shape[dim];
    let dim_stride = strides[dim];
    let mut data = Vec::with_capacity(out_len);
    let mut coordinates = vec![0usize; rank];

    for out_linear in 0..out_len {
        unravel_index(out_linear, &out_shape, &mut coordinates);
        let base = coordinates
            .iter()
            .zip(strides.iter())
            .map(|(coord, stride)| coord * stride)
            .sum::<usize>();
        let mut magnitudes = Vec::with_capacity(dim_len);
        for offset in 0..dim_len {
            magnitudes.push(magnitude_at(base + offset * dim_stride));
        }
        let value = vector_norm(&magnitudes, order)?;
        data.push(cast_output(value, dtype));
    }

    Tensor::new_with_dtype(data, out_shape, dtype)
        .map_err(|err| internal_error(format!("{NAME}: {err}")))
}

fn vector_norm(magnitudes: &[f64], order: NormOrder) -> BuiltinResult<f64> {
    if magnitudes.iter().any(|value| value.is_nan()) {
        return Ok(f64::NAN);
    }
    match order {
        NormOrder::Default => unreachable!("vecnorm resolves default order while parsing"),
        NormOrder::Two | NormOrder::Fro => Ok(root_sum_of_squares(magnitudes)),
        NormOrder::One => Ok(magnitudes.iter().sum()),
        NormOrder::Inf => Ok(magnitudes
            .iter()
            .fold(0.0, |acc, &value| if value > acc { value } else { acc })),
        NormOrder::P(p) => Ok(scaled_p_norm(magnitudes, p)),
        NormOrder::NegInf | NormOrder::Zero | NormOrder::Nuc => Err(argument_error(format!(
            "{NAME}: p must be a positive scalar or Inf."
        ))),
    }
}

fn scaled_p_norm(magnitudes: &[f64], p: f64) -> f64 {
    let mut scale = 0.0_f64;
    for &value in magnitudes {
        if value.is_infinite() {
            return f64::INFINITY;
        }
        if value > scale {
            scale = value;
        }
    }
    if scale == 0.0 {
        return 0.0;
    }
    let sum: f64 = magnitudes
        .iter()
        .map(|&value| (value / scale).powf(p))
        .sum();
    scale * sum.powf(1.0 / p)
}

fn output_shape(shape: &[usize], dim: usize) -> Vec<usize> {
    let mut out = shape.to_vec();
    if dim < out.len() {
        out[dim] = 1;
    }
    out
}

fn resolve_dim(shape: &[usize], explicit: Option<usize>) -> usize {
    if let Some(dim) = explicit {
        return dim - 1;
    }
    if shape.is_empty() {
        return 0;
    }
    shape.iter().position(|&size| size != 1).unwrap_or(0)
}

fn strides_for(shape: &[usize]) -> Vec<usize> {
    let mut strides = Vec::with_capacity(shape.len());
    let mut stride = 1usize;
    for &dim in shape {
        strides.push(stride);
        stride = stride.saturating_mul(dim);
    }
    strides
}

fn unravel_index(mut linear: usize, shape: &[usize], out: &mut [usize]) {
    for (coord, &dim) in out.iter_mut().zip(shape.iter()) {
        if dim == 0 {
            *coord = 0;
        } else {
            *coord = linear % dim;
            linear /= dim;
        }
    }
}

fn parse_order(value: &Value) -> BuiltinResult<NormOrder> {
    match value {
        Value::Num(value) => parse_numeric_order(*value),
        Value::Int(value) => parse_integer_order(value),
        Value::Tensor(tensor) => {
            if tensor::is_scalar_tensor(tensor) {
                if let Some(integer) = tensor
                    .integer_storage()
                    .and_then(|storage| storage.value_at(0))
                {
                    parse_integer_order(&integer)
                } else {
                    parse_numeric_order(scalar_tensor_f64(tensor))
                }
            } else {
                Err(argument_error(format!(
                    "{NAME}: p must be a positive scalar or Inf."
                )))
            }
        }
        Value::Bool(_) | Value::LogicalArray(_) => Err(argument_error(format!(
            "{NAME}: p must be a positive numeric scalar or Inf."
        ))),
        Value::Complex(_, _) | Value::ComplexTensor(_) => {
            Err(argument_error(format!("{NAME}: p must be real-valued.")))
        }
        Value::GpuTensor(_) => Err(argument_error(format!(
            "{NAME}: p cannot be a GPU-resident tensor."
        ))),
        other => {
            let _ = other;
            Err(argument_error(format!(
                "{NAME}: p must be a positive numeric scalar or Inf."
            )))
        }
    }
}

fn parse_numeric_order(raw: f64) -> BuiltinResult<NormOrder> {
    if raw.is_nan() || raw <= 0.0 {
        return Err(argument_error(format!(
            "{NAME}: p must be a positive numeric scalar or Inf."
        )));
    }
    if raw.is_infinite() {
        if raw.is_sign_positive() {
            return Ok(NormOrder::Inf);
        }
        return Err(argument_error(format!(
            "{NAME}: p must be a positive numeric scalar or Inf."
        )));
    }
    if approx_eq(raw, 1.0) {
        return Ok(NormOrder::One);
    }
    if approx_eq(raw, 2.0) {
        return Ok(NormOrder::Two);
    }
    Ok(NormOrder::P(raw))
}

fn parse_integer_order(value: &IntValue) -> BuiltinResult<NormOrder> {
    let raw = exact_integer_as_f64(value).ok_or_else(|| {
        argument_error(format!(
            "{NAME}: p integer is outside the exact double range."
        ))
    })?;
    parse_numeric_order(raw)
}

fn exact_integer_as_f64(value: &IntValue) -> Option<f64> {
    const MAX_EXACT_INTEGER: u64 = 1 << 53;
    match value {
        IntValue::I8(v) => Some(*v as f64),
        IntValue::I16(v) => Some(*v as f64),
        IntValue::I32(v) => Some(*v as f64),
        IntValue::I64(v) if v.unsigned_abs() <= MAX_EXACT_INTEGER => Some(*v as f64),
        IntValue::U8(v) => Some(*v as f64),
        IntValue::U16(v) => Some(*v as f64),
        IntValue::U32(v) => Some(*v as f64),
        IntValue::U64(v) if *v <= MAX_EXACT_INTEGER => Some(*v as f64),
        _ => None,
    }
}

fn parse_dim(value: &Value) -> BuiltinResult<usize> {
    if let Some(integer) = tensor::scalar_integer_value(value) {
        return integer
            .try_to_usize()
            .filter(|dim| *dim >= 1)
            .ok_or_else(|| {
                argument_error(format!(
                    "{NAME}: dim must be a positive integer numeric scalar."
                ))
            });
    }
    let raw = match value {
        Value::Num(value) => *value,
        Value::Tensor(tensor) if tensor::is_scalar_tensor(tensor) => {
            tensor::tensor_value_f64(tensor, 0)
        }
        Value::Bool(_) | Value::LogicalArray(_) => {
            return Err(argument_error(format!(
                "{NAME}: dim must be a positive integer numeric scalar."
            )));
        }
        Value::Complex(_, _) | Value::ComplexTensor(_) => {
            return Err(argument_error(format!("{NAME}: dim must be real-valued.")));
        }
        Value::GpuTensor(_) => {
            return Err(argument_error(format!(
                "{NAME}: dim cannot be a GPU-resident tensor."
            )));
        }
        other => {
            return Err(argument_error(format!(
                "{NAME}: dim must be a positive integer numeric scalar, got {__vt_other}.",
                __vt_other = crate::value_text!(other)
            )));
        }
    };

    if !raw.is_finite() || raw < 1.0 {
        return Err(argument_error(format!(
            "{NAME}: dim must be a positive integer numeric scalar."
        )));
    }
    let rounded = raw.round();
    if (rounded - raw).abs() > f64::EPSILON {
        return Err(argument_error(format!(
            "{NAME}: dim must be a positive integer numeric scalar."
        )));
    }
    if rounded > usize::MAX as f64 || (usize::BITS == 64 && rounded == usize::MAX as f64) {
        return Err(argument_error(format!(
            "{NAME}: dim must be a positive integer numeric scalar."
        )));
    }
    Ok(rounded as usize)
}

fn scalar_tensor_f64(tensor: &Tensor) -> f64 {
    if let Some(integer) = tensor
        .integer_storage()
        .and_then(|storage| storage.value_at(0))
    {
        return integer.to_f64();
    }
    tensor::tensor_value_f64(tensor, 0)
}

fn approx_eq(a: f64, b: f64) -> bool {
    (a - b).abs() <= f64::EPSILON * (a.abs() + b.abs() + 1.0)
}

fn cast_output(value: f64, dtype: NumericDType) -> f64 {
    if dtype == NumericDType::F32 {
        (value as f32) as f64
    } else {
        value
    }
}

#[cfg(test)]
mod tests;

//! `X = fma(A, B, C)`: `A.*B + C` with a single rounding.
//!
//! The double and single forms live here: each element is one fused
//! multiply-add in the class of the result (`f64::mul_add` or
//! `f32::mul_add`), so the product is never rounded on its own. Operands
//! follow MATLAB's floating class rule: any single operand makes the result
//! single, and double operands are first rounded to single. Sizes combine by
//! implicit expansion. A gpuArray operand is gathered, the fused result is
//! computed on the host, and the result returns to that operand's device.
//!
//! Half operands never reach this owner directly: the half emulation owner
//! (`HalfEmulation::Combining`) rounds single and double operands to half,
//! widens every operand exactly to double, calls this owner, and rounds the
//! double result once to half. Products of two half values are exact in
//! double and every finite half sum spans fewer than 53 bits, so the double
//! fused result rounds to the correctly rounded half result.

use runmat_value::{NumericStorage, Tensor, Value};

use crate::builtins::common::{broadcast::BroadcastPlan, resident_output, tensor};
use crate::BuiltinResult;

const NAME: &str = "fma";

fn error(identifier: &'static str, message: impl Into<String>) -> crate::RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin(NAME)
        .with_identifier(identifier)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn invalid_input(position: &str, detail: &str) -> crate::RuntimeError {
    error(
        "RunMat:fma:InvalidInput",
        format!("fma: {position} must be a real single, double or half array; {detail}"),
    )
}

#[runmat_macros::runtime_builtin(
    name = "fma",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::elementwise::floating_conversions::fma"
)]
async fn fma_builtin(a: Value, b: Value, c: Value) -> BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(), Some(count) if count > 1) {
        return Err(error(
            "RunMat:fma:TooManyOutputs",
            "fma: only one output is defined",
        ));
    }
    let resident: Vec<_> = [&a, &b, &c]
        .into_iter()
        .filter_map(|value| match value {
            Value::GpuTensor(handle) => Some(handle.clone()),
            _ => None,
        })
        .collect();
    let output_source = crate::builtins::common::gpu_helpers::select_resident_output_source(
        resident.iter().cloned(),
        NAME,
    )?;
    let mut operands = Vec::with_capacity(3);
    for (value, position) in [(a, "A"), (b, "B"), (c, "C")] {
        let value = match value {
            Value::GpuTensor(_) => crate::dispatcher::gather_if_needed_async(&value).await?,
            other => other,
        };
        operands.push(operand(value, position)?);
    }
    let result = evaluate(operands)?;
    let protected: Vec<_> = resident.iter().collect();
    resident_output::restore_to_source_provider_protecting(
        result,
        output_source.as_ref(),
        &protected,
    )
}

/// One admitted operand: its values in the operand's own class and its shape.
#[derive(Debug)]
pub(crate) enum Operand {
    Double(Vec<f64>, Vec<usize>),
    Single(Vec<f32>, Vec<usize>),
}

impl Operand {
    fn shape(&self) -> &[usize] {
        match self {
            Self::Double(_, shape) | Self::Single(_, shape) => shape,
        }
    }

    fn single_values(&self) -> Vec<f32> {
        match self {
            Self::Double(values, _) => values.iter().map(|&value| value as f32).collect(),
            Self::Single(values, _) => values.clone(),
        }
    }
}

pub(crate) fn operand(value: Value, position: &str) -> BuiltinResult<Operand> {
    match value {
        Value::Num(number) => Ok(Operand::Double(vec![number], vec![1, 1])),
        Value::Tensor(tensor) => {
            let shape = tensor.shape().to_vec();
            match tensor
                .into_numeric_storage()
                .map_err(|detail| invalid_input(position, &detail))?
            {
                NumericStorage::F64(values) => Ok(Operand::Double(values, shape)),
                NumericStorage::F32(values) => Ok(Operand::Single(values, shape)),
                storage => Err(invalid_input(
                    position,
                    &format!("{} is an integer class", storage.class_name()),
                )),
            }
        }
        Value::Int(integer) => Err(invalid_input(
            position,
            &format!("{} is an integer class", integer.class_name()),
        )),
        Value::Bool(_) | Value::LogicalArray(_) => Err(invalid_input(position, "it is logical")),
        Value::CharArray(_) => Err(invalid_input(position, "it is char")),
        Value::Complex(_, _) | Value::ComplexTensor(_) => {
            Err(invalid_input(position, "it is complex"))
        }
        Value::SparseTensor(_) => Err(invalid_input(position, "it is sparse")),
        other => Err(invalid_input(
            position,
            &format!(
                "it is {}",
                crate::builtins::introspection::class_identity::class_name_for_value(&other)
            ),
        )),
    }
}

/// `A.*B + C` with one rounding per element, by implicit expansion.
pub(crate) fn evaluate(operands: Vec<Operand>) -> BuiltinResult<Value> {
    let [a, b, c]: [Operand; 3] = operands
        .try_into()
        .map_err(|_| error("RunMat:fma:InvalidInput", "fma: expected three operands"))?;
    let mismatch = |detail: String| error("RunMat:fma:SizeMismatch", format!("fma: {detail}"));
    let product = BroadcastPlan::new(a.shape(), b.shape()).map_err(mismatch)?;
    let pairs: Vec<(usize, usize)> = product
        .iter()
        .map(|(_, left, right)| (left, right))
        .collect();
    let sum = BroadcastPlan::new(product.output_shape(), c.shape()).map_err(mismatch)?;
    let shape = sum.output_shape().to_vec();
    let single = [&a, &b, &c]
        .iter()
        .any(|operand| matches!(operand, Operand::Single(..)));
    let storage = if single {
        let (a, b, c) = (a.single_values(), b.single_values(), c.single_values());
        NumericStorage::F32(
            sum.iter()
                .map(|(_, ab, k)| {
                    let (i, j) = pairs[ab];
                    a[i].mul_add(b[j], c[k])
                })
                .collect(),
        )
    } else {
        let values = |operand: Operand| match operand {
            Operand::Double(values, _) => values,
            Operand::Single(values, _) => values.into_iter().map(f64::from).collect(),
        };
        let (a, b, c) = (values(a), values(b), values(c));
        NumericStorage::F64(
            sum.iter()
                .map(|(_, ab, k)| {
                    let (i, j) = pairs[ab];
                    a[i].mul_add(b[j], c[k])
                })
                .collect(),
        )
    };
    let tensor = Tensor::from_numeric_storage(storage, shape)
        .map_err(|detail| error("RunMat:fma:InvalidInput", format!("fma: {detail}")))?;
    Ok(tensor::tensor_into_value(tensor))
}

#[cfg(test)]
#[path = "fma_tests.rs"]
mod tests;

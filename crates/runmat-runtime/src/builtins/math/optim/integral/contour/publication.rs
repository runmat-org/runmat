//! Checked, cooperative publication of complex-capable quadrature estimates.

use runmat_value::{
    ComplexElement, ComplexStorage, ComplexTensor, HostComplexBuffer, Tensor, Value,
};

use super::{invalid, resource_error, COMPONENT_CHUNK};
use crate::builtins::math::optim::quadrature::{QuadratureCooperation, ScaledComplex};
use crate::BuiltinResult;

pub(super) async fn zero(
    len: usize,
    shape: Vec<usize>,
    complex: bool,
    cooperation: &mut QuadratureCooperation,
) -> BuiltinResult<Value> {
    if complex {
        let mut values = Vec::new();
        values.try_reserve_exact(len).map_err(resource_error)?;
        while values.len() < len {
            let next = values.len().saturating_add(COMPONENT_CHUNK).min(len);
            let completed = next - values.len();
            values.resize(next, ComplexElement(0.0, 0.0));
            cooperation.completed(completed as u64).await?;
        }
        cooperation.completed(0).await?;
        complex_tensor(values, shape)
    } else {
        let mut values = Vec::new();
        values.try_reserve_exact(len).map_err(resource_error)?;
        while values.len() < len {
            let next = values.len().saturating_add(COMPONENT_CHUNK).min(len);
            let completed = next - values.len();
            values.resize(next, 0.0);
            cooperation.completed(completed as u64).await?;
        }
        cooperation.completed(0).await?;
        real_tensor(values, shape)
    }
}

pub(super) async fn estimate(
    estimates: &[ScaledComplex],
    shape: Vec<usize>,
    sign: f64,
    array_valued: bool,
    complex: bool,
    cooperation: &mut QuadratureCooperation,
) -> BuiltinResult<Value> {
    if !array_valued {
        cooperation.completed(0).await?;
        let value = estimates
            .first()
            .ok_or_else(|| invalid("missing scalar result"))?;
        let (real, imaginary) = value
            .to_pair()
            .ok_or_else(|| invalid("quadrature result is not representable as finite double"))?;
        return Ok(if complex {
            Value::Complex(sign * real, sign * imaginary)
        } else {
            Value::Num(sign * real)
        });
    }
    if complex {
        let mut values = Vec::new();
        values
            .try_reserve_exact(estimates.len())
            .map_err(resource_error)?;
        for (index, value) in estimates.iter().enumerate() {
            let (real, imaginary) = value.to_pair().ok_or_else(|| {
                invalid("quadrature result is not representable as finite double")
            })?;
            values.push(ComplexElement(sign * real, sign * imaginary));
            if (index + 1).is_multiple_of(COMPONENT_CHUNK) {
                cooperation.completed(COMPONENT_CHUNK as u64).await?;
            }
        }
        cooperation
            .completed((estimates.len() % COMPONENT_CHUNK) as u64)
            .await?;
        complex_tensor(values, shape)
    } else {
        let mut values = Vec::new();
        values
            .try_reserve_exact(estimates.len())
            .map_err(resource_error)?;
        for (index, value) in estimates.iter().enumerate() {
            let (real, _) = value.to_pair().ok_or_else(|| {
                invalid("quadrature result is not representable as finite double")
            })?;
            values.push(sign * real);
            if (index + 1).is_multiple_of(COMPONENT_CHUNK) {
                cooperation.completed(COMPONENT_CHUNK as u64).await?;
            }
        }
        cooperation
            .completed((estimates.len() % COMPONENT_CHUNK) as u64)
            .await?;
        real_tensor(values, shape)
    }
}

fn complex_tensor(values: Vec<ComplexElement<f64>>, shape: Vec<usize>) -> BuiltinResult<Value> {
    ComplexTensor::from_complex_storage(
        ComplexStorage::F64(HostComplexBuffer::from_elements(values)),
        shape,
    )
    .map(Value::ComplexTensor)
    .map_err(|cause| invalid(format!("complex result geometry: {cause}")))
}

fn real_tensor(values: Vec<f64>, shape: Vec<usize>) -> BuiltinResult<Value> {
    Tensor::new(values, shape)
        .map(Value::Tensor)
        .map_err(|cause| invalid(format!("real result geometry: {cause}")))
}

#[cfg(test)]
mod tests;

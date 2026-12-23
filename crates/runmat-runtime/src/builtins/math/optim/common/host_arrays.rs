//! Solver-owned binary64 traversal of authoritative host storage.

use runmat_value::{IntegerStorage, Tensor};

use super::ScalarCooperation;
use crate::BuiltinResult;

// Charge one unit for each source value visited; this is not an elapsed-time estimate.
const VALUES_PER_CHECKPOINT: usize = 4096;

pub(crate) async fn tensor_values(
    tensor: &Tensor,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<Vec<f64>> {
    if let Some(values) = tensor.as_f64_slice() {
        return convert(values, |value| value, cooperation).await;
    }
    if let Some(values) = tensor.as_f32_slice() {
        return convert(values, f64::from, cooperation).await;
    }
    match tensor
        .integer_storage()
        .expect("real numeric tensor storage")
    {
        IntegerStorage::I8(values) => convert(values, f64::from, cooperation).await,
        IntegerStorage::I16(values) => convert(values, f64::from, cooperation).await,
        IntegerStorage::I32(values) => convert(values, f64::from, cooperation).await,
        IntegerStorage::I64(values) => convert(values, |value| value as f64, cooperation).await,
        IntegerStorage::U8(values) => convert(values, f64::from, cooperation).await,
        IntegerStorage::U16(values) => convert(values, f64::from, cooperation).await,
        IntegerStorage::U32(values) => convert(values, f64::from, cooperation).await,
        IntegerStorage::U64(values) => convert(values, |value| value as f64, cooperation).await,
    }
}

pub(crate) async fn logical_values(
    values: &[u8],
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<Vec<f64>> {
    convert(
        values,
        |value| if value == 0 { 0.0 } else { 1.0 },
        cooperation,
    )
    .await
}

async fn convert<T: Copy>(
    values: &[T],
    convert: impl Fn(T) -> f64,
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<Vec<f64>> {
    cooperation.completed(0).await?;
    let mut output = Vec::with_capacity(values.len());
    for chunk in values.chunks(VALUES_PER_CHECKPOINT) {
        output.extend(chunk.iter().copied().map(&convert));
        runmat_value::record_host_copy(
            runmat_value::HostCopyReason::OwnedMaterialization,
            chunk.len() * std::mem::size_of::<f64>(),
        );
        cooperation.completed(chunk.len() as u64).await?;
    }
    Ok(output)
}

pub(crate) async fn first_nonfinite(
    values: &[f64],
    cooperation: &mut ScalarCooperation,
) -> BuiltinResult<Option<f64>> {
    cooperation.completed(0).await?;
    for chunk in values.chunks(VALUES_PER_CHECKPOINT) {
        if let Some(value) = chunk.iter().find(|value| !value.is_finite()) {
            return Ok(Some(*value));
        }
        cooperation.completed(chunk.len() as u64).await?;
    }
    Ok(None)
}

#[cfg(test)]
mod tests;

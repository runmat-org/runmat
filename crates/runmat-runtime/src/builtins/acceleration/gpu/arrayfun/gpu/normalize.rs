use super::super::error::arrayfun_flow;
use super::super::input::ArrayData;
use super::super::output::{maybe_upload_uniform, UniformCollector};
use crate::execution::RootedValue;
use crate::{gather_if_needed_async, BuiltinResult};
use runmat_value::Value;

pub(super) async fn uniform(
    result: RootedValue,
    shape: &[usize],
    inputs: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    if let Value::GpuTensor(handle) = result.value() {
        if handle.shape() == shape {
            return Ok(result);
        }
    }
    // Normalize canonical scalar collapse/host fallback with the ordinary
    // mapping collector, preserving integer widths and complex single storage.
    let data = ArrayData::from_value(gather_if_needed_async(result.value()).await?)?;
    let len = shape
        .iter()
        .try_fold(1usize, |count, dimension| count.checked_mul(*dimension))
        .ok_or_else(|| arrayfun_flow("arrayfun: output shape exceeds addressable storage"))?;
    let source_len = data
        .shape_vec()
        .iter()
        .try_fold(1usize, |count, d| count.checked_mul(*d));
    if source_len != Some(len) {
        return Err(arrayfun_flow(
            "arrayfun: batched callback returned an unexpected number of elements",
        ));
    }
    let mut collector = UniformCollector::Pending;
    for index in 0..len {
        collector.push(&data.value_at(index)?)?;
    }
    let resident = inputs
        .iter()
        .filter_map(|value| match value {
            Value::GpuTensor(handle) => Some(handle.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    RootedValue::new(maybe_upload_uniform(collector.finish(shape)?, &resident)?)
        .map_err(|error| error.into_runtime_error())
}

#[cfg(test)]
mod tests;

use runmat_accelerate_api::GpuTensorHandle;
use runmat_value::{IntegerStorage, Tensor, Value};

use crate::builtins::common::tensor as tensor_utils;
use crate::builtins::plotting::common::gather_tensor_from_gpu_async;
use crate::builtins::plotting::plotting_error;
use crate::BuiltinResult;

mod selection;
pub(crate) use selection::select_native;

#[derive(Clone, Debug)]
pub enum NumericInput {
    Host(Tensor),
    Gpu(GpuTensorHandle),
}

impl NumericInput {
    /// Infer one-based coordinates through exactly the same native scalar,
    /// tensor and device shape owner as explicit coordinate pairs. Callers keep
    /// their established empty-series minimum (zero or one) explicit.
    pub fn implicit_x(
        value: &Value,
        builtin: &'static str,
        minimum_len: usize,
    ) -> BuiltinResult<Value> {
        let len = Self::from_value(value.clone(), builtin)?
            .len()
            .max(minimum_len);
        let data = (1..=len).map(|index| index as f64).collect();
        Tensor::new(data, vec![len])
            .map(Value::Tensor)
            .map_err(|error| plotting_error(builtin, error))
    }

    pub fn from_value(value: Value, builtin: &'static str) -> BuiltinResult<Self> {
        match value {
            Value::GpuTensor(handle) => Ok(Self::Gpu(handle)),
            Value::Num(v) => Ok(Self::Host(scalar_tensor(v))),
            Value::Int(v) => Ok(Self::Host(
                Tensor::new_integer(IntegerStorage::from_scalar(v), vec![1, 1])
                    .expect("integer scalar tensor shape"),
            )),
            Value::Bool(v) => Ok(Self::Host(scalar_tensor(if v { 1.0 } else { 0.0 }))),
            other => {
                let tensor = Tensor::try_from(&other)
                    .map_err(|e| plotting_error(builtin, format!("{builtin}: {e}")))?;
                Ok(Self::Host(tensor))
            }
        }
    }

    pub fn gpu_handle(&self) -> Option<&GpuTensorHandle> {
        match self {
            Self::Gpu(handle) => Some(handle),
            Self::Host(_) => None,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Host(tensor) => tensor_utils::tensor_element_len(tensor),
            Self::Gpu(handle) => handle.shape().iter().product(),
        }
    }

    pub async fn into_tensor_async(self, builtin: &'static str) -> BuiltinResult<Tensor> {
        match self {
            Self::Host(tensor) => Ok(tensor),
            Self::Gpu(handle) => gather_tensor_from_gpu_async(handle, builtin).await,
        }
    }
}

fn scalar_tensor(value: f64) -> Tensor {
    Tensor::new(vec![value], vec![1]).expect("scalar tensor shape")
}

#[cfg(test)]
mod tests;

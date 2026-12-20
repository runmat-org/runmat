use crate::indexing::plan::build_index_plan;
use crate::indexing::read_slice::{
    read_complex_slice_from_plan, read_gpu_slice_from_plan, read_sparse_slice_from_plan,
    read_tensor_slice_from_plan,
};
use crate::indexing::selectors::SliceSelector;
use crate::RuntimeError;
use runmat_value::Value;

/// Reads scalar paren indices without converting selector values through `f64`.
///
/// The runtime's generic indexing API predates typed integer storage and accepts
/// floating-point selectors. Keep using it for its broader legacy surface, but
/// route storage-aware values through the VM slice plan so both the selector and
/// the selected integer payload retain their exact representation.
pub async fn generic_index(base: &Value, indices: &[usize]) -> Result<Value, RuntimeError> {
    if let Some(array) = super::object::half::payload(base) {
        let context = crate::context::legacy::active();
        return super::object::half::read_scalar_indices(
            context.as_ref(),
            array,
            indices.len(),
            |i| Ok(indices[i]),
        );
    }
    if matches!(base, Value::SparseTensor(sparse) if sparse.integer_storage().is_some()) {
        crate::compatibility::ensure_sparse_integer_extension_enabled("indexed access")?;
    }
    if matches!(indices.len(), 1 | 2) {
        let selectors: Vec<SliceSelector> =
            indices.iter().copied().map(SliceSelector::Scalar).collect();
        match base {
            Value::Tensor(tensor) if tensor.integer_storage().is_some() => {
                let plan = build_index_plan(&selectors, indices.len(), tensor.shape())?;
                return read_tensor_slice_from_plan(tensor, &plan);
            }
            Value::ComplexTensor(tensor) if tensor.integer_storage().is_some() => {
                let plan = build_index_plan(&selectors, indices.len(), tensor.shape())?;
                return read_complex_slice_from_plan(tensor, &plan);
            }
            Value::SparseTensor(sparse) if sparse.integer_storage().is_some() => {
                let plan = build_index_plan(&selectors, indices.len(), &sparse.shape())?;
                return read_sparse_slice_from_plan(sparse, &plan);
            }
            Value::GpuTensor(handle)
                if runmat_accelerate_api::handle_integer_type(handle).is_some() =>
            {
                let plan = build_index_plan(&selectors, indices.len(), handle.shape())?;
                return read_gpu_slice_from_plan(handle, &plan);
            }
            _ => {}
        }
    }

    let floating_indices: Vec<f64> = indices.iter().map(|&index| index as f64).collect();
    crate::perform_indexing(base, &floating_indices).await
}

#[cfg(test)]
mod tests;

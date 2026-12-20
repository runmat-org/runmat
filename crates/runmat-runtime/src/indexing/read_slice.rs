use crate::indexing::plan::{build_index_plan, IndexPlan};
use crate::indexing::selectors::{build_slice_selectors, SliceSelector};
use crate::RuntimeError;
use runmat_value::{ComplexTensor, SparseTensor, StringArray, Tensor, Value};

pub(super) mod payload;
pub(in crate::indexing) mod sparse;
pub use sparse::SparseReadZeroPolicy;

fn map_slice_shape_error(err: impl std::fmt::Display) -> RuntimeError {
    crate::runtime_error::semantic_error(
        "ShapeMismatch",
        format!("shape mismatch for slice result: {err}"),
    )
}

pub async fn read_tensor_slice_1d(
    tensor: &Tensor,
    colon_mask: u32,
    end_mask: u32,
    numeric: &[Value],
) -> Result<Value, RuntimeError> {
    read_tensor_slice_nd(tensor, 1, colon_mask, end_mask, numeric).await
}

pub fn try_tensor_slice_2d_fast_path(
    tensor: &Tensor,
    dims: usize,
    selectors: &[SliceSelector],
) -> Result<Option<Value>, RuntimeError> {
    let context = crate::context::legacy::active();
    try_tensor_slice_2d_fast_path_in_context(context.as_ref(), tensor, dims, selectors)
}

pub fn try_tensor_slice_2d_fast_path_in_context(
    context: Option<&crate::context::RuntimeContext>,
    tensor: &Tensor,
    dims: usize,
    selectors: &[SliceSelector],
) -> Result<Option<Value>, RuntimeError> {
    if dims != 2 {
        return Ok(None);
    }
    let rows = tensor.shape().first().copied().unwrap_or(1);
    let cols = tensor.shape().get(1).copied().unwrap_or(1);
    let owner = crate::indexing::plan::admission::Owner::new(context)?;
    let output_shape = |rows, cols| {
        crate::indexing::plan::admission::shape(context, 2, |dimension| {
            Ok(if dimension == 0 { rows } else { cols })
        })
    };
    match (&selectors[0], &selectors[1]) {
        (SliceSelector::Colon, SliceSelector::Scalar(j)) => {
            let j0 = *j - 1;
            if j0 >= cols {
                return Err(crate::runtime_error::semantic_error(
                    "IndexOutOfBounds",
                    "Index out of bounds",
                ));
            }
            let start = j0 * rows;
            payload::real(
                tensor,
                rows,
                |position| start + position,
                || output_shape(rows, 1),
                context,
            )
            .map(Some)
        }
        (SliceSelector::Scalar(i), SliceSelector::Colon) => {
            let i0 = *i - 1;
            if i0 >= rows {
                return Err(crate::runtime_error::semantic_error(
                    "IndexOutOfBounds",
                    "Index out of bounds",
                ));
            }
            payload::real(
                tensor,
                cols,
                |position| i0 + position * rows,
                || output_shape(1, cols),
                context,
            )
            .map(Some)
        }
        (SliceSelector::Colon, SliceSelector::Indices(js)) => {
            for &j in js {
                owner.check()?;
                let j0 = j - 1;
                if j0 >= cols {
                    return Err(crate::runtime_error::semantic_error(
                        "IndexOutOfBounds",
                        "Index out of bounds",
                    ));
                }
            }
            let count = rows
                .checked_mul(js.len())
                .ok_or_else(|| map_slice_shape_error("selection size overflow"))?;
            payload::real(
                tensor,
                count,
                |position| (js[position / rows] - 1) * rows + position % rows,
                || output_shape(rows, js.len()),
                context,
            )
            .map(Some)
        }
        (SliceSelector::Indices(is), SliceSelector::Colon) => {
            if cols != 0 {
                for &i in is {
                    owner.check()?;
                    let i0 = i - 1;
                    if i0 >= rows {
                        return Err(crate::runtime_error::semantic_error(
                            "IndexOutOfBounds",
                            "Index out of bounds",
                        ));
                    }
                }
            }
            let count = is
                .len()
                .checked_mul(cols)
                .ok_or_else(|| map_slice_shape_error("selection size overflow"))?;
            payload::real(
                tensor,
                count,
                |position| is[position % is.len()] - 1 + (position / is.len()) * rows,
                || output_shape(is.len(), cols),
                context,
            )
            .map(Some)
        }
        _ => Ok(None),
    }
}

pub async fn read_tensor_slice_nd(
    tensor: &Tensor,
    dims: usize,
    colon_mask: u32,
    end_mask: u32,
    numeric: &[Value],
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    read_tensor_slice_nd_in_context(
        context.as_ref(),
        tensor,
        dims,
        colon_mask,
        end_mask,
        numeric,
    )
    .await
}

pub async fn read_tensor_slice_nd_in_context(
    context: Option<&crate::context::RuntimeContext>,
    tensor: &Tensor,
    dims: usize,
    colon_mask: u32,
    end_mask: u32,
    numeric: &[Value],
) -> Result<Value, RuntimeError> {
    let selectors = match context {
        Some(context) => {
            crate::indexing::selectors::build_slice_selectors_in_context(
                context,
                dims,
                colon_mask,
                end_mask,
                numeric,
                tensor.shape(),
            )
            .await?
        }
        None => build_slice_selectors(dims, colon_mask, end_mask, numeric, tensor.shape()).await?,
    };
    if let Some(value) =
        try_tensor_slice_2d_fast_path_in_context(context, tensor, dims, &selectors)?
    {
        return Ok(value);
    }
    let plan = match context {
        Some(context) => crate::indexing::plan::build_index_plan_in_context(
            context,
            &selectors,
            dims,
            tensor.shape(),
        )?,
        None => build_index_plan(&selectors, dims, tensor.shape())?,
    };
    payload::real(
        tensor,
        plan.indices.len(),
        |position| plan.indices[position] as usize,
        || Ok(plan.output_shape),
        context,
    )
}

pub fn read_tensor_slice_from_plan(
    tensor: &Tensor,
    plan: &IndexPlan,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    read_tensor_slice_from_plan_in_context(context.as_ref(), tensor, plan)
}

pub fn read_tensor_slice_from_plan_in_context(
    context: Option<&crate::context::RuntimeContext>,
    tensor: &Tensor,
    plan: &IndexPlan,
) -> Result<Value, RuntimeError> {
    payload::real(
        tensor,
        plan.indices.len(),
        |position| plan.indices[position] as usize,
        || Ok(plan.output_shape.clone()),
        context,
    )
}

/// Keep a one-element selection in its typed array representation. Object-backed
/// arrays replace their physical component without scalarizing and rebuilding it.
pub(crate) fn read_tensor_array_from_plan_in_context(
    context: Option<&crate::context::RuntimeContext>,
    tensor: &Tensor,
    plan: &IndexPlan,
) -> Result<Tensor, RuntimeError> {
    payload::real_tensor(
        tensor,
        plan.indices.len(),
        |position| Ok(plan.indices[position] as usize),
        plan.output_shape.clone(),
        context,
    )
}

fn sparse_output_shape(plan: &IndexPlan) -> Result<(usize, usize), RuntimeError> {
    match plan.output_shape.as_slice() {
        [rows, cols] => Ok((*rows, *cols)),
        [len] => Ok((*len, 1)),
        _ => Err(crate::runtime_error::semantic_error(
            "UnsupportedSparseIndexRank",
            "Sparse indexing currently supports two-dimensional outputs",
        )),
    }
}

fn checked_sparse_numel(sparse: &SparseTensor) -> Result<usize, RuntimeError> {
    sparse.rows.checked_mul(sparse.cols).ok_or_else(|| {
        crate::runtime_error::semantic_error("IndexOutOfBounds", "Sparse dimensions overflow")
    })
}

pub async fn read_sparse_slice(
    sparse: &SparseTensor,
    dims: usize,
    colon_mask: u32,
    end_mask: u32,
    numeric: &[Value],
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    read_sparse_slice_in_context(
        context.as_ref(),
        sparse,
        dims,
        colon_mask,
        end_mask,
        numeric,
    )
    .await
}

pub async fn read_sparse_slice_in_context(
    context: Option<&crate::context::RuntimeContext>,
    sparse: &SparseTensor,
    dims: usize,
    colon_mask: u32,
    end_mask: u32,
    numeric: &[Value],
) -> Result<Value, RuntimeError> {
    if sparse.integer_storage().is_some() {
        crate::compatibility::ensure_sparse_integer_extension_enabled("indexed access")?;
    }
    let selectors =
        sparse_slice_selectors(context, sparse, dims, colon_mask, end_mask, numeric).await?;
    sparse_selectors_in_context(
        context,
        sparse,
        dims,
        &selectors,
        SparseReadZeroPolicy::BySelector,
    )
}

/// Select without materializing dense Cartesian coordinates. The explicit
/// zero policy preserves the caller's established physical component contract.
pub async fn read_sparse_slice_with_policy_in_context(
    context: Option<&crate::context::RuntimeContext>,
    sparse: &SparseTensor,
    dims: usize,
    colon_mask: u32,
    end_mask: u32,
    numeric: &[Value],
    policy: SparseReadZeroPolicy,
) -> Result<Value, RuntimeError> {
    let selectors =
        sparse_slice_selectors(context, sparse, dims, colon_mask, end_mask, numeric).await?;
    preserve_sparse_plan_geometry(sparse, policy)?;
    if sparse.integer_storage().is_some() {
        crate::compatibility::ensure_sparse_integer_extension_enabled("indexed access")?;
    }
    sparse_selectors_in_context(context, sparse, dims, &selectors, policy)
}

async fn sparse_slice_selectors(
    context: Option<&crate::context::RuntimeContext>,
    sparse: &SparseTensor,
    dims: usize,
    colon_mask: u32,
    end_mask: u32,
    numeric: &[Value],
) -> Result<runmat_value::ExactArrayStorage<SliceSelector>, RuntimeError> {
    let shape = [sparse.rows, sparse.cols];
    match context {
        Some(context) => {
            crate::indexing::selectors::build_slice_selectors_in_context(
                context, dims, colon_mask, end_mask, numeric, &shape,
            )
            .await
        }
        None => build_slice_selectors(dims, colon_mask, end_mask, numeric, &shape).await,
    }
}

/// Genuine synchronous host-selector capability. Unsupported selector inputs
/// decline before sparse selection; no future is polled under a native entry.
pub fn try_read_sparse_slice_host_in_context(
    context: &crate::context::RuntimeContext,
    sparse: &SparseTensor,
    dims: usize,
    colon_mask: u32,
    end_mask: u32,
    numeric: &[Value],
    policy: SparseReadZeroPolicy,
) -> Result<Option<Value>, RuntimeError> {
    let shape = [sparse.rows, sparse.cols];
    let Some(selectors) = crate::indexing::selectors::build_slice_selectors_host_in_context(
        context, dims, colon_mask, end_mask, numeric, &shape,
    )?
    else {
        return Ok(None);
    };
    preserve_sparse_plan_geometry(sparse, policy)?;
    if sparse.integer_storage().is_some() {
        crate::compatibility::ensure_sparse_integer_extension_enabled("indexed access")?;
    }
    sparse_selectors_in_context(Some(context), sparse, dims, &selectors, policy).map(Some)
}

fn preserve_sparse_plan_geometry(
    sparse: &SparseTensor,
    policy: SparseReadZeroPolicy,
) -> Result<(), RuntimeError> {
    if policy == SparseReadZeroPolicy::PreserveTypedComponents {
        // Retain the original planned read's checked total geometry without
        // constructing its Cartesian index collection.
        crate::indexing::plan::effective_index_extent(&[sparse.rows, sparse.cols], 1, 0)?;
    }
    Ok(())
}

fn sparse_selectors_in_context(
    context: Option<&crate::context::RuntimeContext>,
    sparse: &SparseTensor,
    dims: usize,
    selectors: &[SliceSelector],
    policy: SparseReadZeroPolicy,
) -> Result<Value, RuntimeError> {
    match dims {
        1 => sparse::linear(
            context,
            sparse,
            selectors
                .first()
                .unwrap_or(&SliceSelector::Indices(Default::default())),
            policy,
        ),
        2 => sparse::matrix(context, sparse, selectors, policy),
        _ => {
            let shape = [sparse.rows, sparse.cols];
            let plan = match context {
                Some(context) => crate::indexing::plan::build_index_plan_in_context(
                    context, selectors, dims, &shape,
                )?,
                None => build_index_plan(selectors, dims, &shape)?,
            };
            sparse::from_plan(context, sparse, &plan)
        }
    }
}

pub fn read_sparse_slice_from_plan(
    sparse: &SparseTensor,
    plan: &IndexPlan,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    read_sparse_slice_from_plan_in_context(context.as_ref(), sparse, plan)
}

pub fn read_sparse_slice_from_plan_in_context(
    context: Option<&crate::context::RuntimeContext>,
    sparse: &SparseTensor,
    plan: &IndexPlan,
) -> Result<Value, RuntimeError> {
    sparse::from_plan(context, sparse, plan)
}

pub async fn read_complex_slice(
    tensor: &ComplexTensor,
    dims: usize,
    colon_mask: u32,
    end_mask: u32,
    numeric: &[Value],
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    read_complex_slice_in_context(
        context.as_ref(),
        tensor,
        dims,
        colon_mask,
        end_mask,
        numeric,
    )
    .await
}

pub async fn read_complex_slice_in_context(
    context: Option<&crate::context::RuntimeContext>,
    tensor: &ComplexTensor,
    dims: usize,
    colon_mask: u32,
    end_mask: u32,
    numeric: &[Value],
) -> Result<Value, RuntimeError> {
    let selectors = match context {
        Some(context) => {
            crate::indexing::selectors::build_slice_selectors_in_context(
                context,
                dims,
                colon_mask,
                end_mask,
                numeric,
                tensor.shape(),
            )
            .await?
        }
        None => build_slice_selectors(dims, colon_mask, end_mask, numeric, tensor.shape()).await?,
    };
    let plan = match context {
        Some(context) => crate::indexing::plan::build_index_plan_in_context(
            context,
            &selectors,
            dims,
            tensor.shape(),
        )?,
        None => build_index_plan(&selectors, dims, tensor.shape())?,
    };
    read_complex_slice_from_plan_in_context(context, tensor, &plan)
}

pub fn read_complex_slice_from_plan(
    tensor: &ComplexTensor,
    plan: &IndexPlan,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    read_complex_slice_from_plan_in_context(context.as_ref(), tensor, plan)
}

pub fn read_complex_slice_from_plan_in_context(
    context: Option<&crate::context::RuntimeContext>,
    tensor: &ComplexTensor,
    plan: &IndexPlan,
) -> Result<Value, RuntimeError> {
    payload::complex(tensor, &plan.indices, plan.output_shape.clone(), context)
}

pub async fn read_gpu_slice(
    handle: &runmat_accelerate_api::GpuTensorHandle,
    dims: usize,
    colon_mask: u32,
    end_mask: u32,
    numeric: &[Value],
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    read_gpu_slice_in_context(
        context.as_ref(),
        handle,
        dims,
        colon_mask,
        end_mask,
        numeric,
    )
    .await
}

pub async fn read_gpu_slice_in_context(
    context: Option<&crate::context::RuntimeContext>,
    handle: &runmat_accelerate_api::GpuTensorHandle,
    dims: usize,
    colon_mask: u32,
    end_mask: u32,
    numeric: &[Value],
) -> Result<Value, RuntimeError> {
    let owner = crate::indexing::plan::admission::Owner::new(context)?;
    let base_shape = handle.shape();
    let selectors = match context {
        Some(context) => {
            owner
                .await_stage(
                    crate::indexing::selectors::build_slice_selectors_in_context(
                        context, dims, colon_mask, end_mask, numeric, base_shape,
                    ),
                )
                .await??
        }
        None => build_slice_selectors(dims, colon_mask, end_mask, numeric, base_shape).await?,
    };
    let plan = match context {
        Some(context) => crate::indexing::plan::build_index_plan_in_context(
            context, &selectors, dims, base_shape,
        )?,
        None => build_index_plan(&selectors, dims, base_shape)?,
    };
    read_gpu_slice_from_plan_in_context(context, handle, &plan)
}

pub fn read_gpu_slice_from_plan(
    handle: &runmat_accelerate_api::GpuTensorHandle,
    plan: &IndexPlan,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    read_gpu_slice_from_plan_in_context(context.as_ref(), handle, plan)
}

pub fn read_gpu_slice_from_plan_in_context(
    context: Option<&crate::context::RuntimeContext>,
    handle: &runmat_accelerate_api::GpuTensorHandle,
    plan: &IndexPlan,
) -> Result<Value, RuntimeError> {
    super::resident::read_with_plan_in_context(context, handle, plan)
}

pub async fn read_string_slice(
    sa: &StringArray,
    dims: usize,
    colon_mask: u32,
    end_mask: u32,
    numeric: &[Value],
) -> Result<Value, RuntimeError> {
    let selectors = build_slice_selectors(dims, colon_mask, end_mask, numeric, &sa.shape).await?;
    let plan = build_index_plan(&selectors, dims, &sa.shape)?;
    gather_string_slice(sa, &plan)
}

pub fn gather_string_slice(sa: &StringArray, plan: &IndexPlan) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    gather_string_slice_in_context(context.as_ref(), sa, plan)
}
pub fn gather_string_slice_in_context(
    context: Option<&crate::context::RuntimeContext>,
    sa: &StringArray,
    plan: &IndexPlan,
) -> Result<Value, RuntimeError> {
    super::value::text::read(context, sa.data(), plan)
}

#[cfg(test)]
mod tests;

//! Joint vecdim fibers reuse checked sum geometry and the single-axis kernel.
use super::*;

pub(super) fn reduce(
    tensor: Tensor,
    mut dims: Vec<usize>,
    nan_mode: ReductionNaN,
) -> BuiltinResult<Tensor> {
    dims.sort_unstable();
    dims.dedup();
    if dims.is_empty() {
        return median_tensor(tensor, MedianAxes::Default, nan_mode, None);
    }
    if dims.contains(&0) {
        return Err(median_invalid_argument("median: dimension must be >= 1"));
    }
    let mut in_bounds = dims
        .iter()
        .copied()
        .filter(|dim| *dim <= tensor.shape().len());
    let Some(first) = in_bounds.next() else {
        return Ok(tensor);
    };
    if in_bounds.next().is_none() {
        return reduce_tensor_median_dim(tensor, first, nan_mode);
    }
    let runtime = crate::context::legacy::active();
    let check = || {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime.as_ref(),
            "median",
            "joint vecdim reorder workspace requires an unrestricted host context",
        )
    };
    check()?;
    let axes = dims
        .into_iter()
        .filter(|dim| *dim <= tensor.shape().len())
        .map(|dim| dim - 1)
        .collect::<Vec<_>>();
    let geometry =
        crate::builtins::math::reduction::sum::reduction_geometry_for_axes(tensor.shape(), &axes)?;
    let output_shape = geometry.output_shape().to_vec();
    let mut indices = Vec::with_capacity(tensor.len());
    for output in 0..geometry.output_len() {
        check()?;
        for ordinal in 0..geometry.factor() {
            if ordinal % 4096 == 0 {
                check()?;
            }
            indices.push(geometry.source(output, ordinal).ok_or_else(|| {
                median_internal_error("joint median fiber exceeds source geometry")
            })?);
        }
    }
    check()?;
    let storage = tensor
        .into_numeric_storage()
        .map_err(median_internal_error)?
        .gather(&indices)
        .map_err(median_internal_error)?;
    // One column contains every element in one joint operating slice. The
    // existing kernel owns sorting, missing policy and exact integer midpoint.
    let columns =
        Tensor::from_numeric_storage(storage, vec![geometry.factor(), geometry.output_len()])
            .map_err(median_internal_error)?;
    let result = reduce_tensor_median_dim(columns, 1, nan_mode)?;
    let result = result
        .reshape(output_shape)
        .map_err(median_internal_error)?;
    check()?;
    Ok(result)
}

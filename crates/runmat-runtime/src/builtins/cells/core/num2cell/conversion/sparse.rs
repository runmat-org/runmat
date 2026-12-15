use runmat_value::{SparseTensor, Value};

use super::super::plan::PartitionPlan;

pub(super) fn convert(
    array: SparseTensor,
    dimensions: &[usize],
    runtime: Option<&crate::context::RuntimeContext>,
) -> crate::BuiltinResult<Value> {
    let plan = PartitionPlan::new(&array.shape(), dimensions)?;
    let cells = plan
        .groups()
        .map(|indices| {
            crate::indexing::read_slice::sparse_block(
                runtime,
                &array,
                plan.slice_shape[0],
                plan.slice_shape[1],
                indices?.into_iter(),
            )
        })
        .collect::<crate::BuiltinResult<Vec<_>>>()?;
    super::output(&plan, cells)
}

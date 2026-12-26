use crate::builtins::common::tensor::tensor_element_len;
use crate::indexing::integer_assignment;
use crate::indexing::plan::IndexPlan;
use crate::runtime_error::semantic_error as mex;
use crate::RuntimeError;
use runmat_value::{
    ComplexTensor, NumericDType, NumericScalar, NumericStorage, SparseTensor, StringArray, Tensor,
    Value,
};

fn map_slice_shape_error(context: &str, err: impl std::fmt::Display) -> RuntimeError {
    mex("ShapeMismatch", format!("{context}: {err}"))
}

fn dense_delete_dimensions(shape: &[usize]) -> (usize, usize) {
    match shape {
        [] => (0, 0),
        [cols] => (1, *cols),
        [rows, cols, ..] => (*rows, *cols),
    }
}

pub(crate) fn is_empty_delete_rhs(value: &Value) -> bool {
    matches!(
        value,
        Value::Tensor(t)
            if {
                let (rows, cols) = dense_delete_dimensions(t.shape());
                tensor_element_len(t) == 0 || rows == 0 || cols == 0
            }
    ) || matches!(
        value,
        Value::ComplexTensor(t)
            if t.is_empty() || t.rows() == 0 || t.cols() == 0
    )
}

/// Linear deletion `A(k) = []`: a vector keeps its orientation (`1×0` or
/// `0×1` once a vector of two or more elements is emptied); any other array
/// becomes a row vector. `A(:) = []` and emptying a scalar give `0×0`.
pub(crate) fn linear_deleted_shape(
    source_shape: &[usize],
    remaining: usize,
    colon: bool,
) -> Vec<usize> {
    let (rows, cols) = dense_delete_dimensions(source_shape);
    let total = crate::indexing::plan::total_len_from_shape(source_shape);
    let vector = crate::builtins::common::shape::effective_rank(source_shape) <= 2
        && (rows == 1 || cols == 1);
    if remaining == 0 && (colon || total <= 1) {
        vec![0, 0]
    } else if vector && rows != 1 {
        vec![remaining, 1]
    } else {
        vec![1, remaining]
    }
}

/// Output shape of a null assignment `A(subscripts) = []` over `source_shape`
/// (MATLAB "Delete Elements" / "Removing Rows or Columns from a Matrix").
///
/// - One subscript: a vector keeps its orientation; any other array becomes a
///   row vector of the `remaining` survivors (0×0 when none survive).
/// - Several subscripts: every subscript but one must span its whole extent
///   (a literal `:` or an index list covering it); that one dimension shrinks
///   by its distinct selected positions. Trailing subscripts address the
///   source reshaped to `dims` dimensions, like indexing does. When every
///   subscript spans its extent, the first non-`:` subscript (else the first)
///   is the deleted dimension, so `A(:,:) = []` is 0×n and `x(1,:) = []` on a
///   row vector is 0×n.
///
/// Survivors keep column-major source order for every geometry, so callers
/// fill their payloads by skipping the deleted linear positions.
pub(crate) fn deleted_shape(
    plan: &IndexPlan,
    source_shape: &[usize],
    remaining: usize,
) -> Result<Vec<usize>, RuntimeError> {
    if plan.dims <= 1 {
        let colon = plan.properties.colon_dims & 1 != 0;
        return Ok(linear_deleted_shape(source_shape, remaining, colon));
    }
    let dims = plan.dims;
    let mut view = Vec::with_capacity(dims);
    for dimension in 0..dims {
        view.push(crate::indexing::plan::effective_index_extent(
            source_shape,
            dims,
            dimension,
        )?);
    }
    let mut deleted: Option<(usize, usize)> = None;
    let mut spanning: Option<(usize, usize)> = None;
    let mut selection_stride = 1usize;
    let mut view_stride = 1usize;
    for (dimension, &extent) in view.iter().enumerate() {
        let selected = plan.selection_lengths.get(dimension).copied().unwrap_or(1);
        let colon = dimension < 32 && plan.properties.colon_dims & (1 << dimension) != 0;
        let distinct = if colon || extent == 0 {
            extent
        } else {
            let mut seen = vec![false; extent];
            let mut count = 0;
            for ordinal in 0..selected {
                let linear = plan
                    .indices
                    .get(ordinal * selection_stride)
                    .map(|&index| index as usize)
                    .ok_or_else(|| mex("IndexOutOfBounds", "Index out of bounds"))?;
                let position = (linear / view_stride) % extent;
                if !seen[position] {
                    seen[position] = true;
                    count += 1;
                }
            }
            count
        };
        if distinct < extent {
            if deleted.is_some() {
                return Err(mex(
                    "NullAssignmentNonColonIndex",
                    "A null assignment can have only one non-colon index.",
                ));
            }
            deleted = Some((dimension, distinct));
        } else if !colon && spanning.is_none() {
            spanning = Some((dimension, distinct));
        }
        selection_stride = selection_stride.saturating_mul(selected);
        view_stride = view_stride.saturating_mul(extent);
    }
    let Some((dimension, count)) = deleted.or(spanning) else {
        return Ok(vec![0, 0]);
    };
    let mut shape = view;
    shape[dimension] -= count;
    while shape.len() > 2 && shape.last() == Some(&1) {
        shape.pop();
    }
    if shape.iter().product::<usize>() != remaining {
        return Err(mex(
            "IndexOutOfBounds",
            "Deletion geometry does not match the deleted elements",
        ));
    }
    Ok(shape)
}

/// Survivors (column-major source positions, ascending) and result shape of
/// `A(plan) = []` for classes whose payload is rebuilt element by element.
pub(crate) struct DeletionLayout {
    pub survivors: Vec<usize>,
    pub shape: Vec<usize>,
}

pub(crate) fn deletion_layout(
    plan: &IndexPlan,
    source_shape: &[usize],
) -> Result<DeletionLayout, RuntimeError> {
    let total = crate::indexing::plan::total_len_from_shape(source_shape);
    let mut removed = vec![false; total];
    let mut unique = 0;
    for &index in plan.indices.iter() {
        let position = validated_delete_position(index, total)?;
        if !removed[position] {
            removed[position] = true;
            unique += 1;
        }
    }
    let shape = deleted_shape(plan, source_shape, total - unique)?;
    let survivors = (0..total).filter(|&position| !removed[position]).collect();
    Ok(DeletionLayout { survivors, shape })
}

fn validated_delete_position(index: u32, total: usize) -> Result<usize, RuntimeError> {
    usize::try_from(index)
        .ok()
        .filter(|position| *position < total)
        .ok_or_else(|| mex("IndexOutOfBounds", "Index out of bounds"))
}

/// Canonicalize already validated scratch in place; the returned prefix is
/// unique and descending. Both numeric and logical deletion use this owner.
fn canonicalize_delete_positions_desc(positions: &mut [usize]) -> usize {
    positions.sort_unstable();
    let mut unique = 0;
    for index in 0..positions.len() {
        if unique == 0 || positions[index] != positions[unique - 1] {
            positions[unique] = positions[index];
            unique += 1;
        }
    }
    positions[..unique].reverse();
    unique
}

mod empty_rhs;
mod logical_delete;
pub use logical_delete::{delete_bool_with_plan, delete_logical_with_plan};
mod numeric_delete;
pub(in crate::indexing) use numeric_delete::{
    delete_complex_at_index_in_context, delete_tensor_at_index_in_context,
};
pub use numeric_delete::{delete_complex_with_plan_in_context, delete_tensor_with_plan_in_context};
mod dense_assignment;
mod growth;
pub(in crate::indexing) mod half;
mod host_rhs;
pub(in crate::indexing) mod rhs_shape;
pub(in crate::indexing) mod sparse;
pub use dense_assignment::{
    assign_complex_with_plan_host_in_context, assign_tensor_with_plan_host_in_context,
};
pub(crate) use rhs_shape::AssignmentRhsLayout;
use rhs_shape::{checked_assignment_element_count, validated_assignment_rhs_shape};

/// Validated borrowed native complex interpretation; no payload/stride mirror.
pub struct ComplexRhsView<'a>(host_rhs::HostRhs<'a>);
impl ComplexRhsView<'_> {
    fn tensor_value(&self, ordinal: usize) -> (f64, f64) {
        self.0.complex_at(ordinal)
    }
}
pub fn build_complex_rhs_view<'a>(
    rhs: &'a Value,
    selection_lengths: &[usize],
) -> Result<ComplexRhsView<'a>, RuntimeError> {
    host_rhs::HostRhs::complex(rhs, selection_lengths, false).map(ComplexRhsView)
}
pub fn scatter_complex_with_plan(
    tensor: &mut ComplexTensor,
    plan: &IndexPlan,
    rhs: &ComplexRhsView<'_>,
) -> Result<(), RuntimeError> {
    if rhs.0.len() != plan.indices.len() {
        return Err(mex("ShapeMismatch", "shape mismatch for slice assign"));
    }
    for (ordinal, &destination) in plan.indices.iter().enumerate() {
        let (real, imag) = rhs.tensor_value(ordinal);
        tensor
            .set_f64_assignment_at(destination as usize, real, imag)
            .map_err(|error| map_slice_shape_error("complex slice assign", error))?;
    }
    Ok(())
}

pub use super::value::text::StringRhsView;
mod logical_assignment;
pub use logical_assignment::{
    assign_logical_with_plan_host_in_context, assign_logical_with_plan_in_context,
};

pub fn validate_string_rhs_for_plan(
    rhs: &Value,
    selection_lengths: &[usize],
) -> Result<(), RuntimeError> {
    super::value::text::validate_rhs(rhs, selection_lengths)
}
pub fn build_string_rhs_view(
    rhs: &Value,
    selection_lengths: &[usize],
) -> Result<StringRhsView, RuntimeError> {
    let context = crate::context::legacy::active();
    super::value::text::build_rhs(context.as_ref(), rhs, selection_lengths)
}
pub fn scatter_string_with_plan(
    value: &mut StringArray,
    plan: &IndexPlan,
    view: &StringRhsView,
) -> Result<(), RuntimeError> {
    let context = crate::context::legacy::active();
    super::value::text::scatter_existing(context.as_ref(), value, plan, view)
}
pub fn assign_string_with_plan_in_context(
    context: Option<&crate::context::RuntimeContext>,
    value: StringArray,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    super::value::text::assign(context, value, plan, rhs)
}

pub async fn materialize_rhs_real_for_plan(
    rhs: &Value,
    plan: &IndexPlan,
) -> Result<Vec<f64>, RuntimeError> {
    let host_rhs = crate::dispatcher::gather_if_needed_async(rhs).await?;
    materialize_rhs_real_for_plan_host(&host_rhs, plan)
}

pub fn materialize_rhs_real_for_plan_host(
    rhs: &Value,
    plan: &IndexPlan,
) -> Result<Vec<f64>, RuntimeError> {
    if plan.dims == 1 {
        let count = plan.selection_lengths.first().copied().unwrap_or(0);
        materialize_rhs_linear_real_host(rhs, count)
    } else {
        materialize_rhs_nd_real_host(rhs, &plan.selection_lengths)
    }
}

pub fn scatter_real_with_plan(
    storage: &mut NumericStorage,
    plan: &IndexPlan,
    rhs_values: &[f64],
) -> Result<(), RuntimeError> {
    scatter_real_values(storage, plan, rhs_values.len(), |ordinal| {
        rhs_values[ordinal]
    })
}

fn scatter_real_values(
    storage: &mut NumericStorage,
    plan: &IndexPlan,
    rhs_len: usize,
    mut value_at: impl FnMut(usize) -> f64,
) -> Result<(), RuntimeError> {
    if rhs_len != plan.indices.len() {
        return Err(mex("ShapeMismatch", "shape mismatch for slice assign"));
    }
    for (ordinal, &dst) in plan.indices.iter().enumerate() {
        let value = value_at(ordinal);
        let value = match storage.numeric_dtype() {
            NumericDType::F64 => NumericScalar::F64(value),
            NumericDType::F32 => NumericScalar::F32(value as f32),
            _ => unreachable!("real floating scatter requires floating storage"),
        };
        storage
            .set_value(dst as usize, value)
            .map_err(|error| map_slice_shape_error("slice assign", error))?;
    }
    Ok(())
}

/// Assigns an index-plan selection into a host-resident CSC sparse matrix.
/// Sparse storage owns the batched merge; this module owns MATLAB selector and
/// RHS assignment-shape semantics shared with dense tensor assignment.
pub async fn assign_sparse_with_plan(
    source: SparseTensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    assign_sparse_with_plan_in_context(context.as_ref(), source, plan, rhs).await
}

pub async fn assign_sparse_with_plan_in_context(
    context: Option<&crate::context::RuntimeContext>,
    source: SparseTensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    sparse::assign(context, source, plan, rhs).await
}

pub(in crate::indexing) async fn gather_assignment_rhs_in_context(
    context: Option<&crate::context::RuntimeContext>,
    rhs: &Value,
    integer_target: bool,
) -> Result<Value, RuntimeError> {
    use crate::context::host_allocation::{
        host_allocation_runtime_error, HostAllocationPolicy, HostAllocationReceipt,
    };
    let policy = HostAllocationReceipt::policy(context).map_err(|source| {
        host_allocation_runtime_error(
            context,
            "RunMat:Indexing:PayloadAllocation",
            "assignment RHS download",
            source,
        )
    })?;
    if policy == HostAllocationPolicy::Managed {
        // The existing exact native download/gather owner retains physical
        // callback claims independently of this logical cancellation waiter.
        let host = super::resident::gather_dispatch_value_in_context(rhs, context).await?;
        if let Value::GpuTensor(handle) = rhs {
            if integer_target && runmat_accelerate_api::handle_integer_type(handle).is_some() {
                return match host {
                    Value::Tensor(tensor) if tensor.integer_storage().is_some() => {
                        Ok(Value::Tensor(tensor))
                    }
                    _ => Err(mex(
                        "AccelerationOperationFailed",
                        "Expected a native real integer payload",
                    )),
                };
            }
        }
        return Ok(host);
    }
    if let Value::GpuTensor(handle) = rhs {
        if integer_target && runmat_accelerate_api::handle_integer_type(handle).is_some() {
            return download_integer_tensor_in_context(context, handle)
                .await
                .map(Value::Tensor);
        }
    }
    super::resident::gather_dispatch_value_in_context(rhs, context).await
}

fn preflight_sparse_assignment(
    sparse: &SparseTensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<(), RuntimeError> {
    if sparse.integer_storage().is_some() {
        crate::compatibility::ensure_sparse_integer_extension_enabled("indexed assignment")?;
    }
    // Deletion is a distinct compiler-selected operation. A computed empty RHS
    // may still assign to an empty selection when its shape is compatible.
    if !plan.indices.is_empty() && is_empty_delete_rhs(rhs) {
        return Err(mex(
            "SparseAssignmentUnsupported",
            "Sparse indexed deletion is not yet supported",
        ));
    }
    if plan.indices.is_empty() {
        empty_rhs::validate_sparse_rhs(sparse, rhs, plan)?;
    }
    Ok(())
}

pub fn assign_sparse_with_plan_host(
    source: SparseTensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    assign_sparse_with_plan_host_in_context(context.as_ref(), source, plan, rhs)
}

pub fn assign_sparse_with_plan_host_in_context(
    context: Option<&crate::context::RuntimeContext>,
    source: SparseTensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    sparse::assign_host(context, source, plan, rhs)
}

pub fn delete_sparse_with_plan(
    source: SparseTensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    delete_sparse_with_plan_in_context(context.as_ref(), source, plan, rhs)
}

pub fn delete_sparse_with_plan_in_context(
    context: Option<&crate::context::RuntimeContext>,
    source: SparseTensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    sparse::delete(context, source, plan, rhs)
}

pub async fn assign_tensor_with_plan(
    t: Tensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    assign_tensor_with_plan_in_context(context.as_ref(), t, plan, rhs).await
}

pub async fn assign_tensor_with_plan_in_context(
    context: Option<&crate::context::RuntimeContext>,
    t: Tensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    let owner = crate::indexing::plan::admission::Owner::new(context)?;
    if !matches!(rhs, Value::GpuTensor(_)) || plan.indices.is_empty() {
        return assign_tensor_with_plan_host_in_context(context, t, plan, rhs);
    }
    preflight_tensor_assignment(&t, plan, rhs)?;
    let host_rhs = owner
        .await_stage(gather_assignment_rhs_in_context(
            context,
            rhs,
            t.integer_storage().is_some(),
        ))
        .await??;
    if matches!(host_rhs, Value::Complex(_, _) | Value::ComplexTensor(_)) {
        // Resident RHS gathering did not historically authorize real-target
        // complex promotion; that route is selected by a host complex RHS.
        host_rhs::HostRhs::for_plan(&host_rhs, plan)?;
    }
    owner.check()?;
    assign_tensor_with_plan_host_in_context(context, t, plan, &host_rhs)
}

fn preflight_tensor_assignment(
    t: &Tensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<(), RuntimeError> {
    if plan.indices.is_empty() {
        empty_rhs::validate_real_or_host_complex_rhs(rhs, plan)?;
        return Ok(());
    }
    if matches!(rhs, Value::Complex(_, _) | Value::ComplexTensor(_)) {
        t.validate_shape()
            .map_err(|error| map_slice_shape_error("slice complex promotion", error))?;
        return Ok(());
    }
    let target_len = plan.base_shape.iter().try_fold(1usize, |len, extent| {
        len.checked_mul(*extent).ok_or_else(|| {
            mex(
                "ShapeOverflow",
                "slice assignment target shape overflows usize",
            )
        })
    })?;
    t.validate_shape()
        .map_err(|error| map_slice_shape_error("slice assign", error))?;
    if target_len < t.len() {
        return Err(mex(
            "InvalidAssignmentPlan",
            "slice assignment plan cannot shrink numeric storage",
        ));
    }
    Ok(())
}

pub fn assign_tensor_with_plan_host(
    t: Tensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    assign_tensor_with_plan_host_in_context(context.as_ref(), t, plan, rhs)
}

pub async fn assign_complex_with_plan(
    tensor: ComplexTensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    assign_complex_with_plan_in_context(context.as_ref(), tensor, plan, rhs).await
}

pub async fn assign_complex_with_plan_in_context(
    context: Option<&crate::context::RuntimeContext>,
    tensor: ComplexTensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    let owner = crate::indexing::plan::admission::Owner::new(context)?;
    if !matches!(rhs, Value::GpuTensor(_))
        || plan.indices.is_empty()
        || tensor.integer_storage().is_none()
    {
        return assign_complex_with_plan_host_in_context(context, tensor, plan, rhs);
    }
    let host_rhs = owner
        .await_stage(gather_assignment_rhs_in_context(context, rhs, true))
        .await??;
    owner.check()?;
    assign_complex_with_plan_host_in_context(context, tensor, plan, &host_rhs)
}

pub fn assign_complex_with_plan_host(
    tensor: ComplexTensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    assign_complex_with_plan_host_in_context(context.as_ref(), tensor, plan, rhs)
}

pub fn delete_tensor_with_plan(
    t: Tensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    delete_tensor_with_plan_in_context(context.as_ref(), t, plan, rhs)
}

pub fn delete_complex_with_plan(
    t: ComplexTensor,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Value, RuntimeError> {
    let context = crate::context::legacy::active();
    delete_complex_with_plan_in_context(context.as_ref(), t, plan, rhs)
}

mod resident;
pub use resident::{
    assign_gpu_slice_with_plan, assign_gpu_slice_with_plan_in_context, delete_gpu_slice_with_plan,
    delete_gpu_slice_with_plan_in_context,
};

fn integer_gpu_rhs_indices_for_plan(
    rhs_shape: &[usize],
    plan: &IndexPlan,
) -> Result<Vec<u32>, RuntimeError> {
    let rhs_len = rhs_shape.iter().try_fold(1usize, |len, dimension| {
        len.checked_mul(*dimension)
            .ok_or_else(|| mex("ShapeMismatch", "shape mismatch for slice assign"))
    })?;
    if plan.dims == 1 {
        if rhs_len == plan.indices.len() {
            return (0..rhs_len)
                .map(|index| {
                    u32::try_from(index).map_err(|_| {
                        mex(
                            "AccelerationOperationFailed",
                            "GPU rhs exceeds indexing limits",
                        )
                    })
                })
                .collect();
        }
        if rhs_len == 1 {
            return Ok(vec![0; plan.indices.len()]);
        }
        return Err(mex("ShapeMismatch", "shape mismatch for slice assign"));
    }

    let dims = plan.selection_lengths.len();
    let shape = validated_assignment_rhs_shape(rhs_shape, rhs_len, &plan.selection_lengths)?;
    let mut strides = vec![1usize; dims];
    for dimension in 1..dims {
        strides[dimension] = strides[dimension - 1]
            .checked_mul(shape[dimension - 1].max(1))
            .ok_or_else(|| mex("ShapeMismatch", "shape mismatch for slice assign"))?;
    }
    let mut output = Vec::with_capacity(plan.indices.len());
    let mut coordinates = vec![0usize; dims];
    for _ in 0..plan.indices.len() {
        let mut rhs_index = 0usize;
        for dimension in 0..dims {
            let coordinate = if shape[dimension] == 1 {
                0
            } else {
                coordinates[dimension]
            };
            rhs_index = rhs_index
                .checked_add(
                    coordinate
                        .checked_mul(strides[dimension])
                        .ok_or_else(|| mex("ShapeMismatch", "shape mismatch for slice assign"))?,
                )
                .ok_or_else(|| mex("ShapeMismatch", "shape mismatch for slice assign"))?;
        }
        output.push(u32::try_from(rhs_index).map_err(|_| {
            mex(
                "AccelerationOperationFailed",
                "GPU rhs exceeds indexing limits",
            )
        })?);
        for (dimension, coordinate) in coordinates.iter_mut().enumerate().take(dims) {
            *coordinate += 1;
            if *coordinate < plan.selection_lengths[dimension].max(1) {
                break;
            }
            *coordinate = 0;
        }
    }
    Ok(output)
}

pub async fn materialize_rhs_linear_real(
    rhs: &Value,
    count: usize,
) -> Result<Vec<f64>, RuntimeError> {
    let host_rhs = crate::dispatcher::gather_if_needed_async(rhs).await?;
    materialize_rhs_linear_real_host(&host_rhs, count)
}

pub fn materialize_rhs_linear_real_host(
    rhs: &Value,
    count: usize,
) -> Result<Vec<f64>, RuntimeError> {
    host_rhs::linear(rhs, count)
}

pub async fn materialize_rhs_nd_real(
    rhs: &Value,
    selection_lengths: &[usize],
) -> Result<Vec<f64>, RuntimeError> {
    let rhs_host = crate::dispatcher::gather_if_needed_async(rhs).await?;
    materialize_rhs_nd_real_host(&rhs_host, selection_lengths)
}

pub fn materialize_rhs_nd_real_host(
    rhs: &Value,
    selection_lengths: &[usize],
) -> Result<Vec<f64>, RuntimeError> {
    host_rhs::multidimensional(rhs, selection_lengths)
}

pub(crate) async fn download_integer_tensor_in_context(
    context: Option<&crate::context::RuntimeContext>,
    handle: &runmat_accelerate_api::GpuTensorHandle,
) -> Result<Tensor, RuntimeError> {
    let owner = crate::indexing::plan::admission::Owner::new(context)?;
    match owner
        .await_stage(super::resident::gather_in_context(context, handle))
        .await??
    {
        Value::Tensor(tensor) if tensor.integer_storage().is_some() => Ok(tensor),
        _ => Err(mex(
            "AccelerationOperationFailed",
            "Expected a native real integer payload",
        )),
    }
}

/// Sparse right-hand sides assign through their dense form.
pub fn densify_sparse_rhs(
    context: Option<&crate::context::RuntimeContext>,
    rhs: Value,
) -> Result<Value, RuntimeError> {
    match rhs {
        Value::SparseTensor(sparse) => densify_sparse_in_context(context, &sparse),
        rhs => Ok(rhs),
    }
}

/// The dense form of `sparse`, admitted before its payload is allocated.
pub(crate) fn densify_sparse_in_context(
    context: Option<&crate::context::RuntimeContext>,
    sparse: &SparseTensor,
) -> Result<Value, RuntimeError> {
    use crate::indexing::plan::admission;
    use crate::indexing::read_slice::{payload, sparse::output};
    use runmat_value::ComplexElement;
    let shape = [sparse.rows, sparse.cols];
    let owner = admission::Owner::new(context)?;
    let visit = |write: &mut dyn FnMut(usize, output::Element) -> Result<(), RuntimeError>| {
        let mut work = 0;
        for col in 0..sparse.cols {
            for entry in sparse.col_ptrs[col]..sparse.col_ptrs[col + 1] {
                output::step(&owner, &mut work)?;
                write(
                    sparse.row_indices[entry] + col * sparse.rows,
                    output::element(sparse, entry),
                )?;
            }
        }
        Ok(())
    };
    let class_error = || mex("InvalidSliceAssignmentRhs", "sparse storage class changed");
    if sparse.is_logical() {
        return super::value::primitive_output::logical(context, &shape, |bytes| {
            visit(&mut |index, _| {
                bytes[index] = 1;
                Ok(())
            })
        })
        .map(Value::LogicalArray);
    }
    let dtype = sparse.numeric_dtype().ok_or_else(class_error)?;
    if sparse.is_complex() {
        return payload::output::complex(context, dtype, &shape, |target| {
            visit(&mut |index, element| match element {
                output::Element::Complex32(ComplexElement(re, im)) => {
                    target.set(index, NumericScalar::F32(re), NumericScalar::F32(im))
                }
                output::Element::Complex64(ComplexElement(re, im)) => {
                    target.set(index, NumericScalar::F64(re), NumericScalar::F64(im))
                }
                _ => Err(class_error()),
            })
        })
        .map(Value::ComplexTensor);
    }
    let shape = admission::shape(context, 2, |axis| Ok(shape[axis]))?;
    payload::output::real(context, dtype, shape, |target| {
        visit(&mut |index, element| match element {
            output::Element::Numeric(value) => target.set(index, value),
            _ => Err(class_error()),
        })
    })
    .map(Value::Tensor)
}

/// A complex right-hand side promotes a real double sparse target to complex storage.
pub fn prepare_sparse_assignment(
    context: Option<&crate::context::RuntimeContext>,
    source: SparseTensor,
    rhs: Value,
) -> Result<(SparseTensor, Value), RuntimeError> {
    let rhs = densify_sparse_rhs(context, rhs)?;
    let rhs_complex = match &rhs {
        Value::Complex(_, im) => *im != 0.0,
        Value::ComplexTensor(_) => true,
        _ => false,
    };
    if !rhs_complex || source.is_complex() {
        return Ok((source, rhs));
    }
    let Some(values) = source.as_f64_slice() else {
        return Ok((source, rhs));
    };
    let promoted = SparseTensor::new_complex(
        source.rows,
        source.cols,
        source.col_ptrs.clone(),
        source.row_indices.clone(),
        values.iter().map(|&value| (value, 0.0)).collect(),
    )
    .map_err(|error| mex("InvalidSliceAssignmentRhs", error))?;
    Ok((promoted, rhs))
}

#[cfg(test)]
mod tests;

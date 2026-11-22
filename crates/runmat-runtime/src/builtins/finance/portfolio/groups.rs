//! Authored group rows constrain risky holdings, without changing the
//! separately authored inequality matrix. Both frontiers consume these rows.

use super::*;
use crate::builtins::math::linalg::ops::sparse_factor::{
    sparse_publication_bytes, SparsePublication, SparsePublicationError,
};
use runmat_value::{ExactHostNumericAllocationError, ExactHostSparseClass, SparseTensor};

const MATRIX: Property = Property::GroupMatrix;
const LOWER: Property = Property::LowerGroup;
const UPPER: Property = Property::UpperGroup;
pub(super) const PROPERTIES: [Property; 3] = [MATRIX, LOWER, UPPER];

/// Convert authored logical membership to the documented double matrix.
/// Sparse membership retains its CSC geometry and never becomes dense.
pub(super) async fn matrix_value(
    input: Option<&Value>,
    work: &mut Work<'_>,
) -> BuiltinResult<Option<Value>> {
    match input {
        Some(Value::Bool(value)) => Ok(Some(Value::Num(if *value { 1. } else { 0. }))),
        Some(Value::LogicalArray(array)) => {
            let [rows, columns] = array.shape.as_slice() else {
                return Err(invalid("GroupMatrix must be two-dimensional"));
            };
            if rows.checked_mul(*columns) != Some(array.data.len()) {
                return Err(invalid("GroupMatrix has invalid logical storage"));
            }
            work.tensor([*rows, *columns], |index| {
                if array.data[index] != 0 {
                    1.
                } else {
                    0.
                }
            })
            .await
            .map(Some)
        }
        Some(Value::SparseTensor(sparse)) if sparse.is_logical() => {
            promote_sparse_logical(sparse, work).await.map(Some)
        }
        _ => Ok(None),
    }
}

async fn promote_sparse_logical(
    sparse: &SparseTensor,
    work: &mut Work<'_>,
) -> BuiltinResult<Value> {
    let runtime = work.runtime;
    let nnz = sparse.nnz();
    linear::validate_sparse_matrix(sparse, nnz, work).await?;
    let class = ExactHostSparseClass::Numeric(NumericDType::F64);
    let bytes = sparse_publication_bytes(class, sparse.rows, sparse.cols, nnz)
        .map_err(|cause| allocation(runtime, cause))?;
    let plan = HostAllocationPlan::new(0, bytes).map_err(|cause| allocation(runtime, cause))?;
    let receipt = work
        .captured
        .admit(runtime, plan)
        .map_err(|cause| allocation(runtime, cause))?;
    let map = |source| publication_error(runtime, source);
    let mut output = SparsePublication::with_receipt(
        runtime,
        receipt.as_ref(),
        class,
        sparse.rows,
        sparse.cols,
        nnz,
    )
    .map_err(map)?;
    for (pointer, &value) in sparse.col_ptrs.iter().enumerate() {
        output.pointer(pointer, value).map_err(map)?;
        if pointer % Work::CHUNK == Work::CHUNK - 1 {
            work.completed(Work::CHUNK).await?;
            output.checkpoint(runtime).map_err(map)?;
        }
    }
    for (index, &row) in sparse.row_indices.iter().enumerate() {
        output.entry(index, row, (1., 0.)).map_err(map)?;
        if index % Work::CHUNK == Work::CHUNK - 1 {
            work.completed(Work::CHUNK).await?;
            output.checkpoint(runtime).map_err(map)?;
        }
    }
    output.finish_with(runtime, || work.check(), map).await
}

fn publication_error(runtime: &RuntimeContext, source: SparsePublicationError) -> RuntimeError {
    match source {
        SparsePublicationError::Admission(source) => allocation(runtime, source),
        SparsePublicationError::Execution(source) => {
            source.into_runtime_error_in_context(Some(runtime))
        }
        SparsePublicationError::Invalid(_) => invalid("could not publish sparse GroupMatrix"),
        SparsePublicationError::Allocation => allocation(
            runtime,
            ExactHostNumericAllocationError::AllocationFailed.into(),
        ),
    }
}

pub(super) struct Rows<'a> {
    matrix: &'a Value,
    coefficients: linear::Coefficients<'a>,
    bounds: [Option<Real<'a>>; 2],
}

impl<'a> Rows<'a> {
    pub(super) async fn admit(
        fields: &Fields<'a>,
        work: &mut Work<'_>,
    ) -> BuiltinResult<Option<Self>> {
        let lower = optional_real(fields[LOWER as usize], LOWER)?;
        let upper = optional_real(fields[UPPER as usize], UPPER)?;
        let Some(matrix) = fields[MATRIX as usize].filter(|matrix| !is_empty(matrix)) else {
            return if lower.is_none() && upper.is_none() {
                Ok(None)
            } else {
                Err(invalid("group bounds require GroupMatrix"))
            };
        };
        let coefficients = linear::Coefficients::admit(matrix, work).await?;
        let rows = coefficients.shape()[0];
        for (property, bound) in [(LOWER, lower), (UPPER, upper)] {
            if let Some(bound) = bound {
                let width = bound.asset_extent(property)?;
                if width != 1 && width != rows {
                    return Err(invalid(
                        "group bounds require one value per GroupMatrix row",
                    ));
                }
                bound.validate(property, work).await?;
            }
        }
        if let (Some(lower), Some(upper)) = (lower, upper) {
            let count = lower.parts().0.len().max(upper.parts().0.len());
            for start in (0..count).step_by(Work::CHUNK) {
                let end = count.min(start.saturating_add(Work::CHUNK));
                for index in start..end {
                    if lower.vector_value(index) > upper.vector_value(index) {
                        return Err(invalid("LowerGroup exceeds UpperGroup"));
                    }
                }
                work.completed(end - start).await?;
            }
        }
        Ok(Some(Self {
            matrix,
            coefficients,
            bounds: [lower, upper],
        }))
    }

    pub(super) fn columns(&self) -> usize {
        self.coefficients.shape()[1]
    }

    pub(super) async fn project(&self, work: &mut Work<'_>) -> BuiltinResult<[Option<Value>; 3]> {
        let mut result = [Some(self.matrix.clone()), None, None];
        let rows = self.coefficients.shape()[0];
        for (slot, (property, bound)) in result[1..]
            .iter_mut()
            .zip([LOWER, UPPER].into_iter().zip(self.bounds))
        {
            if let Some(bound) = bound {
                *slot = Some(bound.project(property, rows, work).await?);
            }
        }
        Ok(result)
    }

    #[cfg(test)]
    async fn append(
        &self,
        next: &Rows<'_>,
        work: &mut Work<'_>,
    ) -> BuiltinResult<[Option<Value>; 3]> {
        let old_rows = self.coefficients.shape()[0];
        let rows = old_rows
            .checked_add(next.coefficients.shape()[0])
            .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
        let matrix = linear::stack_coefficients(self.coefficients, next.coefficients, work).await?;
        let mut result = [Some(matrix), None, None];
        for (side, slot) in result[1..].iter_mut().enumerate() {
            let (old, new) = (self.bounds[side], next.bounds[side]);
            if old.is_none() && new.is_none() {
                continue;
            }
            let unbounded = if side == 0 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            *slot = Some(
                work.tensor([rows, 1], |index| {
                    let (source, row) = if index < old_rows {
                        (old, index)
                    } else {
                        (new, index - old_rows)
                    };
                    source.map_or(unbounded, |source| source.vector_value(row))
                })
                .await?,
            );
        }
        Ok(result)
    }

    #[cfg(any(test, feature = "portfolio-qualification"))]
    pub(super) async fn lower(&self, work: &mut Work<'_>) -> BuiltinResult<Option<Lowered<'a>>> {
        if self.bounds.iter().all(Option::is_none) {
            return Ok(None);
        }
        let rows = self.coefficients.shape()[0];
        let mut indices = runmat_value::exact_capacity_vec(rows)
            .map_err(|cause| allocation(work.runtime, cause.into()))?;
        let mut rhs = Vec::new();
        for row in 0..rows {
            let mut pair = [None, None];
            for (side, bound) in self.bounds.into_iter().enumerate() {
                if let Some(bound) = bound
                    .map(|bound| bound.vector_value(row))
                    .filter(|bound| bound.is_finite())
                {
                    pair[side] = Some(rhs.len());
                    rhs.try_reserve(1).map_err(|_| {
                        allocation(
                            work.runtime,
                            ExactHostNumericAllocationError::AllocationFailed.into(),
                        )
                    })?;
                    rhs.push(if side == 0 { -bound } else { bound });
                }
            }
            indices.push(pair);
            if row % Work::CHUNK == Work::CHUNK - 1 {
                work.completed(Work::CHUNK).await?;
            }
        }
        work.completed(rows % Work::CHUNK).await?;
        Ok((!rhs.is_empty()).then_some(Lowered {
            coefficients: self.coefficients,
            indices,
            rhs,
        }))
    }
}

#[cfg(any(test, feature = "portfolio-qualification"))]
pub(super) struct Lowered<'a> {
    coefficients: linear::Coefficients<'a>,
    indices: Vec<[Option<usize>; 2]>,
    rhs: Vec<f64>,
}

#[cfg(any(test, feature = "portfolio-qualification"))]
impl Lowered<'_> {
    pub(super) fn rhs(&self) -> &[f64] {
        &self.rhs
    }

    pub(super) fn column(&self, column: usize) -> linear::Column<'_> {
        self.coefficients.column(column)
    }

    /// Lower and upper rows for one group stay adjacent in original row order.
    pub(super) fn indices(&self, row: usize) -> [Option<usize>; 2] {
        self.indices[row]
    }
}

#[cfg(test)]
pub(super) async fn set(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    update(runtime, args, Update::Replace).await
}

#[cfg(test)]
pub(super) async fn add(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
) -> BuiltinResult<RootedValue> {
    update(runtime, args, Update::Append).await
}

#[derive(Clone, Copy)]
#[cfg(test)]
enum Update {
    Replace,
    Append,
}

#[cfg(test)]
async fn update(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    operation: Update,
) -> BuiltinResult<RootedValue> {
    let name = match operation {
        Update::Replace => "setGroups",
        Update::Append => "addGroups",
    };
    let mut work = Work::capture_for(runtime, name)?;
    let _sources = RootedValueLease::for_values_iterator_in_context(args.iter(), runtime)?;
    work.check()?;
    let Some((source @ Value::Object(receiver), rest)) = args.split_first() else {
        return Err(invalid(
            "group constraint updates require an authored Portfolio receiver",
        ));
    };
    if !(2..=3).contains(&rest.len()) {
        return Err(invalid(
            "a group update expects GroupMatrix, LowerGroup and optional UpperGroup",
        ));
    }
    let mut fields = authored_fields(receiver)?;
    let established = fixed_asset_count(&fields, None)?;
    if matches!(operation, Update::Replace)
        && rest.len() == 2
        && fields[UPPER as usize].is_some_and(|upper| !is_empty(upper))
    {
        // Both documented explicit replacements remain available. The
        // reference does not resolve omission with an existing upper group.
        return Err(invalid(
            "specify UpperGroup or [] when replacing an existing upper group bound",
        ));
    }
    let previous = match operation {
        Update::Replace => None,
        Update::Append => Rows::admit(&fields, &mut work).await?,
    };
    let converted = matrix_value(rest.get(0), &mut work).await?;
    fields[MATRIX as usize] = converted.as_ref().or(rest.get(0));
    fields[LOWER as usize] = rest.get(1);
    fields[UPPER as usize] = rest.get(2);
    let group = Rows::admit(&fields, &mut work).await?;
    let (projected, count) = match group {
        Some(group) => {
            if established.is_some_and(|known| known != group.columns()) {
                return Err(invalid("GroupMatrix column count differs from NumAssets"));
            }
            let projected = if let Some(previous) = previous {
                previous.append(&group, &mut work).await?
            } else {
                group.project(&mut work).await?
            };
            (projected, Some(Value::Num(group.columns() as f64)))
        }
        None if matches!(operation, Update::Append) => {
            return RootedValue::in_captured_context(source.clone(), runtime, &work.captured);
        }
        None => ([None, None, None], None),
    };
    let empty = if projected.iter().any(Option::is_none) {
        match PROPERTIES.into_iter().find_map(|property| {
            receiver
                .property(property.name())
                .filter(|value| is_empty(value))
                .cloned()
        }) {
            Some(empty) => Some(empty),
            None => Some(
                work.tensor([0, 0], |_| unreachable!("empty group fields"))
                    .await?,
            ),
        }
    } else {
        None
    };
    for (property, value) in PROPERTIES.into_iter().zip(&projected) {
        fields[property as usize] = value.as_ref().or(empty.as_ref());
    }
    if let Some(count) = &count {
        fields[Property::NumAssets as usize] = Some(count);
    }
    publish_authored_fields(&work, receiver, fields)
}

#[cfg(test)]
pub(super) fn get(
    runtime: &RuntimeContext,
    args: FunctionArgumentView<'_>,
    products: usize,
) -> BuiltinResult<[Option<RootedValue>; 3]> {
    read_authored_properties(runtime, args, "getGroups", PROPERTIES, products)
}

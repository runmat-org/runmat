//! Stack two admitted constraint blocks without reinterpreting their units,
//! copying unrelated Portfolio fields, or densifying CSC inputs.

use super::super::{
    allocation, invalid, HostAllocationError, HostAllocationPlan, NumericDType, RuntimeContext,
    RuntimeError,
};
use super::{BuiltinResult, Coefficients, Column, Rows, Value, Work};
use crate::builtins::math::linalg::ops::sparse_factor::{
    sparse_publication_bytes, SparsePublication, SparsePublicationError,
};
use runmat_value::{ExactHostNumericAllocationError, ExactHostSparseClass};

pub(super) async fn stack(
    top: &Rows<'_>,
    bottom: &Rows<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<(Value, Value)> {
    let old_rows = top.rows();
    let rows = old_rows
        .checked_add(bottom.rows())
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    let matrix = stack_coefficients(top.coefficients, bottom.coefficients, work).await?;
    let rhs = work
        .tensor([rows, 1], |row| {
            if row < old_rows {
                top.rhs(row)
            } else {
                bottom.rhs(row - old_rows)
            }
        })
        .await?;
    Ok((matrix, rhs))
}

pub(super) async fn stack_coefficients(
    top: Coefficients<'_>,
    bottom: Coefficients<'_>,
    work: &mut Work<'_>,
) -> BuiltinResult<Value> {
    let [old_rows, columns] = top.shape();
    let [new_rows, new_columns] = bottom.shape();
    if columns != new_columns {
        return Err(invalid(
            "cannot append matrices with different asset counts",
        ));
    }
    let rows = old_rows
        .checked_add(new_rows)
        .ok_or_else(|| allocation(work.runtime, HostAllocationError::Overflow))?;
    match (top, bottom) {
        (Coefficients::Dense { data: first, .. }, Coefficients::Dense { data: second, .. }) => {
            work.tensor([rows, columns], |index| {
                let row = index % rows;
                let col = index / rows;
                if row < old_rows {
                    first[col * old_rows + row]
                } else {
                    second[col * new_rows + (row - old_rows)]
                }
            })
            .await
        }
        _ => stack_sparse(top, bottom, rows, columns, work).await,
    }
}

async fn stack_sparse(
    top: Coefficients<'_>,
    bottom: Coefficients<'_>,
    rows: usize,
    columns: usize,
    work: &mut Work<'_>,
) -> BuiltinResult<Value> {
    let runtime = work.runtime;
    let overflow = || allocation(runtime, HostAllocationError::Overflow);
    let class = ExactHostSparseClass::Numeric(NumericDType::F64);
    let nnz = stored_count(top, work)
        .await?
        .checked_add(stored_count(bottom, work).await?)
        .ok_or_else(overflow)?;
    let bytes = sparse_publication_bytes(class, rows, columns, nnz)
        .map_err(|cause| allocation(runtime, cause))?;
    let plan = HostAllocationPlan::new(0, bytes).map_err(|cause| allocation(runtime, cause))?;
    let receipt = work
        .captured
        .admit(runtime, plan)
        .map_err(|cause| allocation(runtime, cause))?;
    let map = |source| publication_error(runtime, source);
    let mut output =
        SparsePublication::with_receipt(runtime, receipt.as_ref(), class, rows, columns, nnz)
            .map_err(map)?;
    let mut written = 0;
    output.pointer(0, written).map_err(map)?;
    for col in 0..columns {
        for (block, offset) in [(top, 0), (bottom, top.shape()[0])] {
            let source = block.column(col);
            let dense = matches!(&source, Column::Dense(_));
            for start in (0..source.len()).step_by(Work::CHUNK) {
                let end = source.len().min(start.saturating_add(Work::CHUNK));
                for index in start..end {
                    let (row, value) = source.at(index);
                    if !dense || value != 0. {
                        output
                            .entry(written, offset + row, (value, 0.))
                            .map_err(map)?;
                        written += 1;
                    }
                }
                work.completed(end - start).await?;
                output.checkpoint(runtime).map_err(map)?;
            }
        }
        output.pointer(col + 1, written).map_err(map)?;
        // An empty column still advances selected cooperation.
        work.completed(1).await?;
    }
    output.finish_with(runtime, || work.check(), map).await
}

async fn stored_count(coefficients: Coefficients<'_>, work: &mut Work<'_>) -> BuiltinResult<usize> {
    match coefficients {
        Coefficients::Sparse { data, .. } => Ok(data.len()),
        Coefficients::Dense { data, .. } => {
            let mut count = 0;
            for chunk in data.chunks(Work::CHUNK) {
                count += chunk.iter().filter(|&&value| value != 0.).count();
                work.completed(chunk.len()).await?;
            }
            Ok(count)
        }
    }
}

fn publication_error(runtime: &RuntimeContext, source: SparsePublicationError) -> RuntimeError {
    match source {
        SparsePublicationError::Admission(source) => allocation(runtime, source),
        SparsePublicationError::Execution(source) => {
            source.into_runtime_error_in_context(Some(runtime))
        }
        SparsePublicationError::Invalid(_) => {
            invalid("could not publish appended sparse constraints")
        }
        SparsePublicationError::Allocation => allocation(
            runtime,
            ExactHostNumericAllocationError::AllocationFailed.into(),
        ),
    }
}

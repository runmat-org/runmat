//! Task-turn-cooperative products over the same validated borrowed views.
//! Only caller-owned output is mutated; yielding never holds a GC or RefCell
//! borrow and never publishes a partial result.
mod work;
mod policy;
use super::LinearOperatorError;
use super::{scalar::LinearOperatorScalar, TypedLinearOperator};
use crate::context::{host_allocation::HostAllocationReceipt, RuntimeContext};
use crate::execution::{CpuCooperationBudget, ExecutionServiceError};
pub(in crate::builtins::math::linalg) use policy::{BorrowedWork, ProductWork, UnmanagedWork};
use runmat_value::ComplexElement;
pub(in crate::builtins::math::linalg) use work::OperatorWork;

#[derive(Debug)]
pub(crate) enum CooperativeOperatorError {
    Operator(LinearOperatorError),
    Execution(ExecutionServiceError),
}
impl From<crate::context::host_allocation::HostAllocationError> for CooperativeOperatorError {
    fn from(error: crate::context::host_allocation::HostAllocationError) -> Self {
        Self::Operator(LinearOperatorError::Admission(error))
    }
}

async fn apply<T: LinearOperatorScalar>(
    operator: &TypedLinearOperator<'_, T>,
    input: &[T],
    output: &mut [T],
    context: &RuntimeContext,
    budget: &mut CpuCooperationBudget,
) -> Result<(), CooperativeOperatorError> {
    if input.len() != operator.cols() || output.len() != operator.rows() {
        return Err(CooperativeOperatorError::Operator(
            LinearOperatorError::DimensionMismatch,
        ));
    }
    HostAllocationReceipt::policy(Some(context))?;
    for chunk in output.chunks_mut(1024) {
        budget
            .checkpoint(chunk.len() as u64)
            .await
            .map_err(CooperativeOperatorError::Execution)?;
        HostAllocationReceipt::policy(Some(context))?;
        chunk.fill(T::zero());
    }
    for (column, &x) in input.iter().enumerate() {
        // Charge column traversal too: a huge, empty CSC is still work.
        if column % 256 == 0 {
            budget
                .checkpoint((input.len() - column).min(256) as u64)
                .await
                .map_err(CooperativeOperatorError::Execution)?;
            HostAllocationReceipt::policy(Some(context))?;
        }
        match operator {
            TypedLinearOperator::Scalar(value) => T::add_product(&mut output[0], *value, x),
            TypedLinearOperator::Dense(matrix) => {
                let start = column * matrix.rows();
                for (block, coefficients) in matrix.as_slice()[start..start + matrix.rows()]
                    .chunks(1024)
                    .enumerate()
                {
                    budget
                        .checkpoint(coefficients.len() as u64)
                        .await
                        .map_err(CooperativeOperatorError::Execution)?;
                    HostAllocationReceipt::policy(Some(context))?;
                    for (offset, &coefficient) in coefficients.iter().enumerate() {
                        T::add_product(&mut output[block * 1024 + offset], coefficient, x);
                    }
                }
            }
            TypedLinearOperator::Sparse(matrix) => {
                let (rows, values) = matrix.column(column);
                for (row_block, value_block) in rows.chunks(1024).zip(values.chunks(1024)) {
                    budget
                        .checkpoint(value_block.len() as u64)
                        .await
                        .map_err(CooperativeOperatorError::Execution)?;
                    HostAllocationReceipt::policy(Some(context))?;
                    for (&row, &coefficient) in row_block.iter().zip(value_block) {
                        T::add_product(&mut output[row], coefficient, x);
                    }
                }
            }
        }
    }
    HostAllocationReceipt::policy(Some(context))?;
    Ok(())
}
macro_rules! cooperative_product {
    ($scalar:ty) => {
        impl TypedLinearOperator<'_, $scalar> {
            pub(crate) async fn apply_cooperatively(
                &self,
                input: &[$scalar],
                output: &mut [$scalar],
                context: &RuntimeContext,
                budget: &mut CpuCooperationBudget,
            ) -> Result<(), CooperativeOperatorError> {
                apply(self, input, output, context, budget).await
            }
        }
    };
}
cooperative_product!(f32);
cooperative_product!(f64);
cooperative_product!(ComplexElement<f32>);
cooperative_product!(ComplexElement<f64>);

#[cfg(test)]
mod tests;

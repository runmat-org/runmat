use super::*;
use runmat_value::{
    exact_capacity_vec, exact_capacity_vec_with, ExactHostTensorAllocation, NumericDType,
    OutputListInitializationError, OutputListStorage,
};

enum Column {
    Admitted(ExactHostTensorAllocation),
    Unbounded(Vec<f64>),
}

impl Column {
    fn values(&mut self) -> &mut [f64] {
        match self {
            Self::Admitted(column) => column.as_f64_slice_mut().expect("f64 score column"),
            Self::Unbounded(values) => values,
        }
    }

    fn finish(self, rows: usize, scope: &ScoringScope<'_>) -> BuiltinResult<Value> {
        match self {
            Self::Admitted(column) => column
                .into_tensor()
                .map_err(|cause| scope.allocation_error(cause)),
            Self::Unbounded(values) => Tensor::new(values, vec![rows, 1]).map_err(error),
        }
        .map(Value::Tensor)
    }
}

pub(super) struct ScoreColumns {
    requested: Option<usize>,
    rows: usize,
    columns: [Option<Column>; 3],
    receipt: Option<HostAllocationReceipt>,
}

impl ScoreColumns {
    pub(super) fn new(
        scope: &ScoringScope<'_>,
        requested: Option<usize>,
        rows: usize,
    ) -> BuiltinResult<Self> {
        let width = requested.unwrap_or(1);
        let shape = [rows, 1];
        let receipt = if width == 0 {
            None
        } else {
            let retained = Self::retained_bytes(shape, width, requested.is_some())
                .map_err(|cause| scope.allocation_error(cause))?;
            scope.admit(
                HostAllocationPlan::new(0, retained)
                    .map_err(|cause| scope.allocation_error(cause))?,
            )?
        };
        let mut columns = [None, None, None];
        for slot in &mut columns[..width] {
            *slot = Some(match (scope.runtime, receipt.as_ref()) {
                (Some(runtime), Some(receipt)) => Column::Admitted(
                    receipt
                        .exact_output_tensor(runtime, NumericDType::F64, &shape)
                        .map_err(|cause| scope.allocation_error(cause))?,
                ),
                (_, None) => Column::Unbounded(
                    exact_capacity_vec_with(rows, |_| 0.0)
                        .map_err(|cause| scope.allocation_error(cause))?,
                ),
                (None, Some(_)) => unreachable!("managed admission requires a runtime"),
            });
        }
        Ok(Self {
            requested,
            rows,
            columns,
            receipt,
        })
    }

    fn retained_bytes(
        shape: [usize; 2],
        width: usize,
        list: bool,
    ) -> Result<u64, HostAllocationError> {
        let tensors = HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &shape)?
            .checked_mul(width as u64)
            .ok_or(HostAllocationError::Overflow)?;
        let list = if list {
            let raw = u64::try_from(OutputListStorage::requested_bytes(width)?)
                .map_err(|_| HostAllocationError::Overflow)?;
            HostAllocationPlan::retained_exact_output_bytes(raw, 1)?
        } else {
            0
        };
        tensors
            .checked_add(list)
            .ok_or(HostAllocationError::Overflow)
    }

    pub(super) fn set(&mut self, row: usize, scores: [f64; 3]) {
        for (column, value) in self.columns.iter_mut().zip(scores) {
            if let Some(column) = column {
                column.values()[row] = value;
            }
        }
    }

    pub(super) fn finish(mut self, scope: &ScoringScope<'_>) -> BuiltinResult<Value> {
        let rows = self.rows;
        let mut finish = |index: usize| {
            self.columns[index]
                .take()
                .expect("requested score column")
                .finish(rows, scope)
        };
        match self.requested {
            None => finish(0),
            Some(0) => Ok(Value::output_list(OutputListStorage::empty())),
            Some(width) => {
                let storage =
                    if let Some((runtime, receipt)) = scope.runtime.zip(self.receipt.as_ref()) {
                        let permit = receipt
                            .output_permit(runtime)
                            .map_err(|cause| scope.allocation_error(cause))?;
                        let storage = OutputListStorage::try_initialize(width, &permit, finish)
                            .map_err(|cause| match cause {
                                OutputListInitializationError::Allocation(cause) => {
                                    scope.allocation_error(cause)
                                }
                                OutputListInitializationError::Element(cause) => cause,
                            })?;
                        receipt
                            .checkpoint(runtime)
                            .map_err(|cause| scope.allocation_error(cause))?;
                        storage
                    } else {
                        let mut values = exact_capacity_vec(width)
                            .map_err(|cause| scope.allocation_error(cause))?;
                        for index in 0..width {
                            values.push(finish(index)?);
                        }
                        OutputListStorage::unbounded(values)
                    };
                Ok(Value::output_list(storage))
            }
        }
    }
}

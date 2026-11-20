//! Host classification reads binary16 storage directly.

use super::{classify_complex_components, ClassificationBoundary};
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan, HostAllocationPolicy, HostAllocationReceipt,
    },
    RuntimeContext,
};
use crate::execution::CpuCooperationBudget;
use crate::{BuiltinResult, RuntimeError};
use runmat_builtins::NumericClassificationPredicate;
use runmat_value::{Binary16, ExactHostLogicalTensorAllocation, HalfArray, LogicalArray, Value};

impl ClassificationBoundary {
    pub(super) async fn classify_half(&self, input: &HalfArray) -> BuiltinResult<Value> {
        let mut operation = HalfClassification::capture(self.name())?;
        if input.len() == 1 {
            let mut result = false;
            operation
                .scan(input, self.predicate, |_, value| {
                    result = value;
                    true
                })
                .await?;
            return Ok(Value::Bool(result));
        }

        let mask = if let Some((runtime, captured, _)) = &operation.selected {
            let retained = HostAllocationPlan::retained_logical_tensor_bytes(input.shape())
                .map_err(|cause| operation.allocation_error(cause))?;
            let plan = HostAllocationPlan::new(0, retained)
                .map_err(|cause| operation.allocation_error(cause))?;
            let receipt = captured
                .admit(runtime, plan)
                .map_err(|cause| operation.allocation_error(cause))?;
            receipt
                .map(|receipt| {
                    receipt.with_output_allocation(runtime, |permit| {
                        ExactHostLogicalTensorAllocation::new(input.shape(), permit)
                    })
                })
                .transpose()
                .map_err(|cause| operation.allocation_error(cause))?
        } else {
            None
        };
        let result = if let Some(mut mask) = mask {
            let data = mask.as_mut_slice();
            operation
                .scan(input, self.predicate, |index, value| {
                    data[index] = u8::from(value);
                    true
                })
                .await?;
            mask.into_array()
                .map_err(|cause| operation.allocation_error(cause.into()))?
        } else {
            let mut data = runmat_value::exact_capacity_vec(input.len())
                .map_err(|cause| operation.allocation_error(cause.into()))?;
            operation
                .scan(input, self.predicate, |_, value| {
                    data.push(u8::from(value));
                    true
                })
                .await?;
            LogicalArray::new(data, input.shared_shape()).map_err(|error| self.internal(error))?
        };
        operation.check()?;
        Ok(Value::LogicalArray(result))
    }
}

pub(in crate::builtins::logical::tests) async fn half_all_finite(
    input: &HalfArray,
) -> BuiltinResult<bool> {
    HalfClassification::capture("allfinite")?
        .scan(
            input,
            NumericClassificationPredicate::Finite,
            |_, finite| finite,
        )
        .await
}

struct HalfClassification {
    operation: &'static str,
    selected: Option<(RuntimeContext, CapturedHostAllocation, CpuCooperationBudget)>,
}

impl HalfClassification {
    fn capture(operation: &'static str) -> BuiltinResult<Self> {
        let selected = crate::context::legacy::active()
            .map(|runtime| {
                let captured = CapturedHostAllocation::capture(&runtime)
                    .map_err(|cause| allocation_error(Some(&runtime), operation, cause))?;
                let budget = runtime.cpu_cooperation();
                Ok::<_, RuntimeError>((runtime, captured, budget))
            })
            .transpose()?;
        let scan = Self {
            operation,
            selected,
        };
        scan.check()?;
        Ok(scan)
    }

    fn allocation_error(&self, cause: HostAllocationError) -> RuntimeError {
        allocation_error(
            self.selected.as_ref().map(|(runtime, _, _)| runtime),
            self.operation,
            cause,
        )
    }

    fn check(&self) -> BuiltinResult<()> {
        if let Some((runtime, captured, _)) = &self.selected {
            captured
                .check(runtime)
                .map_err(|cause| self.allocation_error(cause))
        } else {
            match HostAllocationReceipt::policy(None)
                .map_err(|cause| self.allocation_error(cause))?
            {
                HostAllocationPolicy::Unbounded => Ok(()),
                HostAllocationPolicy::Managed => {
                    Err(self.allocation_error(HostAllocationError::StaleAuthority))
                }
            }
        }
    }

    /// Visit one typed element at a time, stopping when the consumer returns
    /// false. Charge only work actually performed before a short circuit.
    async fn scan(
        &mut self,
        input: &HalfArray,
        predicate: NumericClassificationPredicate,
        mut visit: impl FnMut(usize, bool) -> bool,
    ) -> BuiltinResult<bool> {
        let classify = |component: Binary16| match predicate {
            NumericClassificationPredicate::Finite => component.is_finite(),
            NumericClassificationPredicate::Infinite => component.is_infinite(),
            NumericClassificationPredicate::Nan => component.is_nan(),
        };
        let real = input.as_real_slice();
        let complex = input.as_complex_slice();
        let mut index = 0;
        while index < input.len() {
            self.check()?;
            let limit = self
                .selected
                .as_ref()
                .and_then(|(_, _, budget)| budget.remaining_until_turn())
                .map_or(4096, |remaining| remaining.get().min(4096) as usize);
            let start = index;
            let end = index + (input.len() - index).min(limit);
            let mut keep_going = true;
            while index < end && keep_going {
                let value = match real {
                    Some(real) => classify(real[index]),
                    None => {
                        let element = complex.expect("complex half backing")[index];
                        classify_complex_components(predicate, element.0, element.1, classify)
                    }
                };
                keep_going = visit(index, value);
                index += 1;
            }
            if let Some((runtime, _, budget)) = &mut self.selected {
                budget
                    .checkpoint((index - start) as u64)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
            }
            self.check()?;
            if !keep_going {
                return Ok(false);
            }
        }
        self.check()?;
        Ok(true)
    }
}

fn allocation_error(
    runtime: Option<&RuntimeContext>,
    operation: &'static str,
    cause: HostAllocationError,
) -> RuntimeError {
    host_allocation_runtime_error(
        runtime,
        "RunMat:half:ClassificationAllocation",
        format!("{operation}: half-precision host classification"),
        cause,
    )
}

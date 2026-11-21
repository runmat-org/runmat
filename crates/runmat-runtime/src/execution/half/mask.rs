//! Cooperative binary16 reads and exact logical output admission.

use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan, HostAllocationPolicy, HostAllocationReceipt,
    },
    RuntimeContext,
};
use crate::execution::CpuCooperationBudget;
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{Binary16, ExactHostLogicalTensorAllocation, HalfArray, LogicalArray, Value};

pub(crate) struct HalfMask<'a> {
    operation: &'static str,
    identifier: &'static str,
    selected: Option<(
        &'a RuntimeContext,
        CapturedHostAllocation,
        CpuCooperationBudget,
    )>,
}

impl<'a> HalfMask<'a> {
    pub(crate) fn capture(
        runtime: Option<&'a RuntimeContext>,
        operation: &'static str,
        identifier: &'static str,
    ) -> BuiltinResult<Self> {
        let mut mask = Self {
            operation,
            identifier,
            selected: None,
        };
        if let Some(runtime) = runtime {
            let captured = CapturedHostAllocation::capture(runtime)
                .map_err(|cause| mask.allocation_error(Some(runtime), cause))?;
            mask.selected = Some((runtime, captured, runtime.cpu_cooperation()));
        }
        mask.check()?;
        Ok(mask)
    }

    pub(crate) async fn map(
        &mut self,
        input: &HalfArray,
        evaluate: impl FnMut(Binary16, Option<Binary16>) -> BuiltinResult<bool>,
        invalid_layout: impl FnOnce(String) -> RuntimeError,
    ) -> BuiltinResult<Value> {
        self.check()?;
        if input.len() == 1 {
            let mut result = false;
            self.scan(input, evaluate, |_, value| {
                result = value;
                true
            })
            .await?;
            return Ok(Value::Bool(result));
        }
        let mask = if let Some((runtime, captured, _)) = &self.selected {
            let retained = HostAllocationPlan::retained_logical_tensor_bytes(input.shape())
                .map_err(|cause| self.allocation_error(Some(runtime), cause))?;
            let plan = HostAllocationPlan::new(0, retained)
                .map_err(|cause| self.allocation_error(Some(runtime), cause))?;
            captured
                .admit(runtime, plan)
                .and_then(|receipt| {
                    receipt
                        .map(|receipt| {
                            receipt.with_output_allocation(runtime, |permit| {
                                ExactHostLogicalTensorAllocation::new(input.shape(), permit)
                            })
                        })
                        .transpose()
                })
                .map_err(|cause| self.allocation_error(Some(runtime), cause))?
        } else {
            None
        };
        let result = if let Some(mut mask) = mask {
            let data = mask.as_mut_slice();
            self.scan(input, evaluate, |index, value| {
                data[index] = u8::from(value);
                true
            })
            .await?;
            mask.into_array()
                .map_err(|cause| self.error(cause.into()))?
        } else {
            let mut data = runmat_value::exact_capacity_vec(input.len())
                .map_err(|cause| self.error(cause.into()))?;
            self.scan(input, evaluate, |_, value| {
                data.push(u8::from(value));
                true
            })
            .await?;
            LogicalArray::new(data, input.shared_shape()).map_err(invalid_layout)?
        };
        self.check()?;
        Ok(Value::LogicalArray(result))
    }

    /// Visit one typed element at a time without materializing a wider array.
    /// Stop on a failed conversion or when the visitor declines further work.
    pub(crate) async fn scan(
        &mut self,
        input: &HalfArray,
        mut evaluate: impl FnMut(Binary16, Option<Binary16>) -> BuiltinResult<bool>,
        mut visit: impl FnMut(usize, bool) -> bool,
    ) -> BuiltinResult<bool> {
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
                let (re, im) = match real {
                    Some(real) => (real[index], None),
                    None => {
                        let element = complex.expect("complex half backing")[index];
                        (element.0, Some(element.1))
                    }
                };
                let value = evaluate(re, im)?;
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

    pub(crate) fn check(&self) -> BuiltinResult<()> {
        if let Some((runtime, captured, _)) = &self.selected {
            captured.check(runtime).map_err(|cause| self.error(cause))
        } else {
            match HostAllocationReceipt::policy(None).map_err(|cause| self.error(cause))? {
                HostAllocationPolicy::Unbounded => Ok(()),
                HostAllocationPolicy::Managed => {
                    Err(self.error(HostAllocationError::StaleAuthority))
                }
            }
        }
    }

    fn error(&self, cause: HostAllocationError) -> RuntimeError {
        self.allocation_error(
            self.selected.as_ref().map(|(runtime, _, _)| *runtime),
            cause,
        )
    }

    fn allocation_error(
        &self,
        runtime: Option<&RuntimeContext>,
        cause: HostAllocationError,
    ) -> RuntimeError {
        host_allocation_runtime_error(
            runtime,
            self.identifier,
            format!("{}: half-precision logical output", self.operation),
            cause,
        )
    }
}

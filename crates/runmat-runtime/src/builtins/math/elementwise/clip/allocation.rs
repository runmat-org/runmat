//! Keep clipping's roots, traversal and publication on one original authority.

use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan, HostAllocationPolicy, HostAllocationReceipt,
    },
    RuntimeContext,
};
use crate::execution::{CpuCooperationBudget, RootedValue};
use crate::{BuiltinResult, RuntimeError};
use runmat_value::Value;

pub(in crate::builtins) struct ClipAllocation<'a> {
    pub(super) runtime: Option<&'a RuntimeContext>,
    captured: Option<CapturedHostAllocation>,
}

impl<'a> ClipAllocation<'a> {
    pub(in crate::builtins) fn capture(runtime: Option<&'a RuntimeContext>) -> BuiltinResult<Self> {
        let captured = runtime
            .map(CapturedHostAllocation::capture)
            .transpose()
            .map_err(|cause| allocation(runtime, cause))?;
        let output = Self { runtime, captured };
        output.check(None)?;
        Ok(output)
    }

    pub(super) fn context(&self) -> Option<(&'a RuntimeContext, &CapturedHostAllocation)> {
        self.runtime.zip(self.captured.as_ref())
    }

    pub(in crate::builtins) fn check(
        &self,
        receipt: Option<&HostAllocationReceipt>,
    ) -> BuiltinResult<()> {
        match self.context() {
            Some((runtime, captured)) => captured
                .check(runtime)
                .and_then(|()| receipt.map_or(Ok(()), |receipt| receipt.checkpoint(runtime))),
            None => HostAllocationReceipt::policy(None).and_then(|policy| {
                if policy == HostAllocationPolicy::Unbounded {
                    Ok(())
                } else {
                    Err(HostAllocationError::StaleAuthority)
                }
            }),
        }
        .map_err(|cause| allocation(self.runtime, cause))
    }

    pub(super) fn admit(
        &self,
        plan: HostAllocationPlan,
    ) -> BuiltinResult<Option<HostAllocationReceipt>> {
        self.check(None)?;
        match self.context() {
            Some((runtime, captured)) => captured.admit(runtime, plan),
            None => Ok(None),
        }
        .map_err(|cause| allocation(self.runtime, cause))
    }

    pub(in crate::builtins) fn is_managed(&self) -> bool {
        self.captured
            .as_ref()
            .is_some_and(CapturedHostAllocation::is_managed)
    }

    pub(in crate::builtins) fn budget(&self) -> Option<CpuCooperationBudget> {
        self.context().map(|(runtime, captured)| {
            CpuCooperationBudget::new(runtime.execution().clone(), captured.cancellation_token())
        })
    }

    pub(in crate::builtins) fn root(&self, value: Value) -> BuiltinResult<RootedValue> {
        self.check(None)?;
        let result = match self.context() {
            Some((runtime, captured)) => RootedValue::in_captured_context(value, runtime, captured),
            None => RootedValue::in_optional_context(value, None),
        }?;
        self.check(None)?;
        Ok(result)
    }
}

pub(super) fn allocation(
    runtime: Option<&RuntimeContext>,
    cause: HostAllocationError,
) -> RuntimeError {
    host_allocation_runtime_error(
        runtime,
        "RunMat:clip:AllocationFailed",
        "clip: native selection admission failed",
        cause,
    )
}

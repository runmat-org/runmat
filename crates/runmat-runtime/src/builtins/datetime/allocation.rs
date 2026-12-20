//! Fence legacy calendar scratch until it has a complete finite owner.
use crate::context::host_allocation::{
    host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
    HostAllocationPolicy, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

#[path = "allocation/datenum.rs"]
pub(super) mod datenum;
#[path = "allocation/dateshift.rs"]
pub(super) mod dateshift;
#[path = "allocation/numeric_view.rs"]
pub(super) mod numeric_view;

/// A fixed calendar result keeps its starting allocation policy across host
/// callbacks. Its computation stays on the stack; only the output is admitted.
pub(super) struct FixedCalendarOutput<'a> {
    owner: Option<(&'a RuntimeContext, CapturedHostAllocation)>,
    identifier: &'static str,
    message: &'static str,
}

impl<'a> FixedCalendarOutput<'a> {
    pub(super) fn capture(
        runtime: Option<&'a RuntimeContext>,
        identifier: &'static str,
        message: &'static str,
    ) -> BuiltinResult<Self> {
        let owner = runtime
            .map(|runtime| CapturedHostAllocation::capture(runtime).map(|owner| (runtime, owner)))
            .transpose()
            .map_err(|source| {
                host_allocation_runtime_error(runtime, identifier, message, source)
            })?;
        Ok(Self {
            owner,
            identifier,
            message,
        })
    }

    fn failure(&self, source: HostAllocationError) -> crate::RuntimeError {
        host_allocation_runtime_error(
            self.owner.as_ref().map(|(runtime, _)| *runtime),
            self.identifier,
            self.message,
            source,
        )
    }

    pub(super) fn check(&self) -> BuiltinResult<()> {
        if let Some((runtime, owner)) = &self.owner {
            owner
                .check(runtime)
                .map_err(|source| self.failure(source))?;
        }
        Ok(())
    }

    pub(super) fn numeric(
        &self,
        shape: [usize; 2],
        values: &[f64],
    ) -> BuiltinResult<runmat_value::Value> {
        let failure = |source| self.failure(source);
        if let Some((runtime, owner)) = &self.owner {
            let dtype = runmat_value::NumericDType::F64;
            let bytes =
                HostAllocationPlan::retained_tensor_bytes(dtype, &shape).map_err(failure)?;
            let plan = HostAllocationPlan::new(0, bytes).map_err(failure)?;
            if let Some(receipt) = owner.admit(runtime, plan).map_err(failure)? {
                let mut output = receipt
                    .exact_output_tensor(runtime, dtype, &shape)
                    .map_err(failure)?;
                output
                    .as_f64_slice_mut()
                    .expect("fixed calendar output allocation is double")
                    .copy_from_slice(values);
                let tensor = output
                    .into_tensor()
                    .map_err(|source| failure(source.into()))?;
                receipt.checkpoint(runtime).map_err(failure)?;
                self.check()?;
                return Ok(runmat_value::Value::Tensor(tensor));
            }
        }
        self.check()?;
        let tensor = runmat_value::Tensor::new(values.to_vec(), shape.to_vec())
            .map_err(|source| super::datetime_error(format!("{}: {source}", self.message)))?;
        Ok(runmat_value::Value::Tensor(tensor))
    }
}

/// This retains the invocation context, not an allocation grant. Every policy
/// decision comes from the canonical host allocation owner. An initially
/// unbounded call must still be unbounded after each suspension and at publish.
pub(super) struct UnboundedCalendarWork<'a> {
    runtime: Option<&'a RuntimeContext>,
    builtin: &'static str,
}

impl<'a> UnboundedCalendarWork<'a> {
    pub(super) fn admit(
        runtime: Option<&'a RuntimeContext>,
        builtin: &'static str,
    ) -> BuiltinResult<Self> {
        let work = Self { runtime, builtin };
        work.check()?;
        Ok(work)
    }

    pub(super) fn check(&self) -> BuiltinResult<()> {
        let source = match HostAllocationReceipt::policy(self.runtime) {
            Ok(HostAllocationPolicy::Unbounded) => return Ok(()),
            Ok(HostAllocationPolicy::Managed) => HostAllocationError::MissingManagedOwner,
            Err(source) => source,
        };
        let mut error = host_allocation_runtime_error(
            self.runtime,
            "RunMat:datetime:CalendarWorkspace",
            format!(
                "{}: calendar workspace requires unrestricted allocation; {source}",
                self.builtin
            ),
            source,
        );
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        Err(error)
    }

    /// The producer is evaluated before this call, so even a synchronous
    /// construction observes the current authority again before publication.
    pub(super) fn finish<T>(&self, result: BuiltinResult<T>) -> BuiltinResult<T> {
        let output = result?;
        self.check()?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests;

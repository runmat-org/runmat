//! Construct directly in the final rooted collection's admitted backing.

use runmat_value::{exact_capacity_vec, OutputListInitializationError, OutputListStorage, Value};

use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan,
    },
    RuntimeContext,
};
use crate::RuntimeError;

use super::{RetainedValueRoots, RootedValueAdmissionError, RootedValueHandles, RootedValues};

impl RootedValues {
    /// Admit the final physical collection before invoking `initialize`.
    /// Each returned Value moves directly into its final slot, without an
    /// intermediate Value vector or per-element root registrations.
    ///
    /// The caller MUST keep every source/returned managed Value independently
    /// rooted until this method returns, including across subsequent initializer
    /// calls. This method registers the completed collection's roots only after
    /// all elements have been prepared. It is not a per-child decoding/rooting
    /// API for newly created, otherwise unprotected GC handles.
    /// Allocation failures enter the caller's existing error domain; element
    /// failures are returned unchanged, including executor control transfers.
    pub fn try_initialize_in_context<E: From<RuntimeError>>(
        count: usize,
        runtime: &RuntimeContext,
        initialize: impl FnMut(usize) -> Result<Value, E>,
    ) -> Result<Self, E> {
        let captured = CapturedHostAllocation::capture(runtime)
            .map_err(|source| E::from(initialization_error(runtime, source)))?;
        Self::try_initialize_in_captured_context(count, runtime, &captured, initialize)
    }

    pub(crate) fn try_initialize_in_captured_context<E: From<RuntimeError>>(
        count: usize,
        runtime: &RuntimeContext,
        captured: &CapturedHostAllocation,
        mut initialize: impl FnMut(usize) -> Result<Value, E>,
    ) -> Result<Self, E> {
        let allocation = |source| E::from(initialization_error(runtime, source));
        let raw = OutputListStorage::requested_bytes(count)
            .map_err(|source| allocation(HostAllocationError::Numeric(source)))?;
        let raw = u64::try_from(raw).map_err(|_| allocation(HostAllocationError::Overflow))?;
        let retained =
            HostAllocationPlan::retained_exact_output_bytes(raw, usize::from(count != 0))
                .map_err(allocation)?;
        let plan = HostAllocationPlan::new(0, retained).map_err(allocation)?;
        let receipt = captured.admit(runtime, plan).map_err(allocation)?;

        let check = || captured.check(runtime).map_err(allocation);
        let storage = if let Some(receipt) = &receipt {
            let permit = receipt.output_permit(runtime).map_err(allocation)?;
            let result = OutputListStorage::try_initialize(count, &permit, |index| {
                receipt.checkpoint(runtime).map_err(allocation)?;
                let value = initialize(index)?;
                receipt.checkpoint(runtime).map_err(allocation)?;
                Ok(value)
            });
            match result {
                Ok(storage) => storage,
                Err(OutputListInitializationError::Element(error)) => return Err(error),
                Err(OutputListInitializationError::Allocation(source)) => {
                    return Err(allocation(
                        receipt
                            .checkpoint(runtime)
                            .err()
                            .unwrap_or(HostAllocationError::Numeric(source)),
                    ));
                }
            }
        } else {
            check()?;
            let mut values = exact_capacity_vec(count)
                .map_err(|source| allocation(HostAllocationError::Numeric(source)))?;
            for index in 0..count {
                check()?;
                let value = initialize(index)?;
                check()?;
                values.push(value);
            }
            OutputListStorage::shared_unbounded(values)
        };
        if let Some(receipt) = &receipt {
            receipt.checkpoint(runtime).map_err(allocation)?;
        } else {
            check()?;
        }
        let roots = RootedValueHandles::for_values_and_handles_iterator_captured(
            storage.as_slice().iter(),
            std::iter::empty(),
            runtime,
            captured,
        )
        .map_err(|source| match source {
            RootedValueAdmissionError::Host(source) => allocation(source),
            RootedValueAdmissionError::Gc(source) => {
                E::from(crate::runtime_error::semantic_error_with_source(
                    "RunMat:Call:Arguments",
                    "function argument root admission failed",
                    source,
                ))
            }
        })?;
        let result = Self {
            values: storage,
            _roots: RetainedValueRoots::direct(roots),
        };
        if let Some(receipt) = &receipt {
            receipt.checkpoint(runtime).map_err(allocation)?;
        } else {
            check()?;
        }
        Ok(result)
    }
}

fn initialization_error(runtime: &RuntimeContext, source: HostAllocationError) -> RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:Call:Arguments",
        "rooted collection initialization failed",
        source,
    )
}

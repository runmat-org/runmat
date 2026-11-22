//! Publish canonical categorical values from a caller's already-admitted
//! exact code tensor and a small fixed dictionary.

use super::{categorical_code_fields, invalid_variable, CATEGORICAL_CLASS};
use crate::context::host_allocation::{
    host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError, HostAllocationPlan,
};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_value::{
    ExactArrayInitializationError, ExactArrayStorage, SharedShape, StringArray, StringElement,
    Tensor, Utf8Text,
};

/// Codes must have been constructed under the original captured owner, and
/// must be one-based indices into the fixed, unique, nonempty levels.
pub(crate) fn categorical_from_static_levels_in_captured_context(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
    codes: Tensor,
    levels: &'static [&'static str],
) -> BuiltinResult<RootedValue> {
    let allocation = |cause: HostAllocationError| {
        let mut error = host_allocation_runtime_error(
            Some(runtime),
            "RunMat:categorical:AllocationFailed",
            "categorical dictionary admission failed",
            cause,
        );
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    };
    captured.check(runtime).map_err(allocation)?;
    let shape = [1, levels.len()];
    let bytes = StringArray::requested_bytes_for_new_dimensions(
        levels.len(),
        shape.len(),
        levels.iter().map(|label| label.len()),
    )
    .map_err(|error| allocation(error.into()))?;
    let bytes = u64::try_from(bytes).map_err(|_| allocation(HostAllocationError::Overflow))?;
    let claims = levels
        .len()
        .checked_add(2)
        .ok_or_else(|| allocation(HostAllocationError::Overflow))?;
    let retained =
        HostAllocationPlan::retained_exact_output_bytes(bytes, claims).map_err(allocation)?;
    let plan = HostAllocationPlan::new(0, retained).map_err(allocation)?;
    let categories = if let Some(receipt) = captured.admit(runtime, plan).map_err(allocation)? {
        let permit = receipt.output_permit(runtime).map_err(allocation)?;
        let shape = SharedShape::new_admitted_from_slice(&shape, &permit)
            .map_err(|error| allocation(error.into()))?;
        let data = ExactArrayStorage::try_initialize(levels.len(), &permit, |index| {
            Utf8Text::try_copy_str_exact_with(levels[index], &permit, |_| captured.check(runtime))
                .map(StringElement::Text)
                .map_err(|error| match error {
                    ExactArrayInitializationError::Allocation(cause) => allocation(cause.into()),
                    ExactArrayInitializationError::Element(cause) => allocation(cause),
                })
        })
        .map_err(|error| match error {
            ExactArrayInitializationError::Allocation(cause) => allocation(cause.into()),
            ExactArrayInitializationError::Element(error) => error,
        })?;
        StringArray::from_admitted(data, shape).map_err(invalid_variable)?
    } else {
        StringArray::new(
            levels.iter().map(|label| (*label).to_owned()).collect(),
            shape.to_vec(),
        )
        .map_err(invalid_variable)?
    };
    let fields = categorical_code_fields(codes, categories, false, false);
    crate::execution::object::construct_object_with_metadata_in_captured_context(
        runtime,
        captured,
        CATEGORICAL_CLASS.display_name(),
        fields.iter().map(|(name, value)| (*name, value)),
        None,
        None,
    )
}

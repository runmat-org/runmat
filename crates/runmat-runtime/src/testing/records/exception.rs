//! A local failure retains its original error and its source coordinates.

use runmat_test::result::Diagnostic;
use runmat_value::{
    ExactArrayInitializationError, ExactArrayStorage, ExceptionCauses, ExceptionStack, MException,
    MExceptionParts, Utf8Text, Value,
};

use crate::context::host_allocation::{
    HostAllocationError, HostAllocationPlan, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::runtime_error::RuntimeErrorOwner;
use crate::BuiltinResult;

pub(super) fn value(
    runtime: &RuntimeContext,
    original: Option<&RuntimeErrorOwner>,
    diagnostic: &Diagnostic,
) -> BuiltinResult<Value> {
    let identifier = original
        .and_then(|error| error.identifier())
        .unwrap_or(diagnostic.identifier.as_str());
    let message = original.map_or(diagnostic.message.as_str(), |error| error.message());
    let frame_names = original.map(|error| &error.context);
    let count = frame_names.map_or(0, |context| {
        if context.call_stack.is_empty() {
            context.call_frames.len()
        } else {
            context.call_stack.len()
        }
    });
    let frame_name = |index: usize| {
        let context = frame_names.expect("frame index requires a captured exception");
        if context.call_stack.is_empty() {
            context.call_frames[index].function.as_str()
        } else {
            context.call_stack[index].as_str()
        }
    };
    let error = |source| super::allocation(runtime, source);
    let stack_bytes = ExactArrayStorage::<Utf8Text>::requested_bytes(count)
        .map_err(|source| error(source.into()))?;
    let bytes = stack_bytes
        .checked_add(MException::requested_header_bytes())
        .ok_or_else(|| error(HostAllocationError::Overflow))?;
    let retained = HostAllocationPlan::retained_exact_output_bytes(
        u64::try_from(bytes).map_err(|_| error(HostAllocationError::Overflow))?,
        1 + usize::from(count != 0),
    )
    .map_err(error)?;
    let receipt = HostAllocationReceipt::admit(
        Some(runtime),
        HostAllocationPlan::new(0, retained).map_err(error)?,
    )
    .map_err(error)?;
    let identifier = crate::call::argument_text::copy_str(identifier, Some(runtime))?;
    let message = crate::call::argument_text::copy_str(message, Some(runtime))?;
    let exception = if let Some(receipt) = &receipt {
        let permit = receipt.output_permit(runtime).map_err(error)?;
        let stack = ExactArrayStorage::try_initialize(count, &permit, |index| {
            receipt.checkpoint(runtime).map_err(error)?;
            crate::call::argument_text::copy_str(frame_name(index), Some(runtime))
        })
        .map_err(|source| match source {
            ExactArrayInitializationError::Allocation(source) => error(source.into()),
            ExactArrayInitializationError::Element(source) => source,
        })?;
        let stack = ExceptionStack::try_from_exact_storage(stack).map_err(|_| {
            super::projection("exception stack did not retain its exact backing".into())
        })?;
        let exception = MException::try_from_owned_fields_with_exact_header(
            MExceptionParts {
                identifier,
                message,
                stack,
                causes: ExceptionCauses::from_runtime_error(original.map(AsRef::as_ref)),
                original: original.cloned(),
            },
            &permit,
        )
        .map_err(|source| error(source.into()))?;
        receipt.checkpoint(runtime).map_err(error)?;
        exception
    } else {
        let stack = ExceptionStack::from_unbounded_strings(
            (0..count)
                .map(|index| frame_name(index).to_owned())
                .collect(),
        );
        MException::from_owned_fields(identifier, message, stack, original.cloned())
    };
    Ok(Value::MException(exception))
}

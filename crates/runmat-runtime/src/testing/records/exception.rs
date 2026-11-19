//! A local failure retains its original error and its source coordinates.

use runmat_test::result::Diagnostic;
use runmat_value::{
    ExactArrayInitializationError, ExactArrayStorage, ExceptionStack, MException, MExceptionParts,
    SharedShape, Utf8Text, Value,
};

use crate::context::host_allocation::{
    HostAllocationError, HostAllocationPlan, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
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

pub(super) fn stack(
    runtime: &RuntimeContext,
    original: Option<&RuntimeErrorOwner>,
) -> BuiltinResult<RootedValue> {
    let frames = original.map_or(&[][..], |error| error.context.call_frames.as_slice());
    let count = frames.len();
    let names =
        crate::execution::RootedValues::try_initialize_in_context(count, runtime, |index| {
            super::char_value(runtime, &frames[index].function)
        })?;
    let files =
        crate::execution::RootedValues::try_initialize_in_context(count, runtime, |index| {
            let source = frames[index].diagnostic_source.as_ref();
            super::char_value(runtime, source.map_or("", |source| source.display_name()))
        })?;
    let lines = crate::execution::RootedValues::try_initialize_in_context(
        count,
        runtime,
        |index| -> BuiltinResult<Value> {
            let frame = &frames[index];
            Ok(Value::Num(
                frame
                    .diagnostic_source
                    .as_ref()
                    .and_then(|source| source.line_column(frame.span))
                    .map_or(f64::NAN, |(line, _)| line as f64),
            ))
        },
    )?;
    crate::execution::structure::construct_struct_array_from_values_in_context(
        runtime,
        [
            ("file", &files[..]),
            ("name", &names[..]),
            ("line", &lines[..]),
        ]
        .into_iter(),
        &SharedShape::new_unmanaged(vec![count, 1]),
    )
}

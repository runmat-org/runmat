use crate::builtins::common::character_output::{self, CharacterBuildErrors, CHECKPOINT_CHUNK};
use crate::context::host_allocation::{
    host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
    HostAllocationPolicy, HostAllocationReceipt,
};
use crate::context::RuntimeContext;
use crate::execution::{structure, RootedValue, RootedValues};
use crate::{CallFrame, CallFrameDiagnosticSource, RuntimeError};
use runmat_types::ExceptionProperty;
use runmat_value::{CellArray, CharArray, MException, Utf16CodeUnit, Value};

type Authority<'a> = Option<(&'a RuntimeContext, &'a CapturedHostAllocation)>;

/// Project the public fields from the same immutable exception seen by both
/// member reads and the object report. The printable trace is not source data.
pub(crate) fn exception_property_value(
    runtime: Option<&RuntimeContext>,
    exception: &MException,
    property: ExceptionProperty,
) -> Result<RootedValue, RuntimeError> {
    if let Some(runtime) = runtime {
        let captured =
            CapturedHostAllocation::capture(runtime).map_err(|e| allocation(Some(runtime), e))?;
        return exception_property_value_captured(runtime, &captured, exception, property);
    }
    if HostAllocationReceipt::policy(None).map_err(|e| allocation(None, e))?
        != HostAllocationPolicy::Unbounded
    {
        return Err(allocation(None, HostAllocationError::MissingManagedOwner));
    }
    project(None, exception, property)
}

/// Use the report's original authority for each property, including the
/// children of its stack array. Nothing is recaptured after projection starts.
pub(crate) fn exception_property_value_captured(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
    exception: &MException,
    property: ExceptionProperty,
) -> Result<RootedValue, RuntimeError> {
    let authority = Some((runtime, captured));
    check(authority)?;
    let value = project(authority, exception, property)?;
    check(authority)?;
    Ok(value)
}

fn project(
    authority: Authority<'_>,
    exception: &MException,
    property: ExceptionProperty,
) -> Result<RootedValue, RuntimeError> {
    match property {
        ExceptionProperty::Identifier => {
            root(text_value(authority, &exception.identifier)?, authority)
        }
        ExceptionProperty::Message => root(text_value(authority, &exception.message)?, authority),
        ExceptionProperty::Cause => cause_value(authority, exception),
        ExceptionProperty::Stack => stack_value(authority, exception),
    }
}

fn cause_value(
    authority: Authority<'_>,
    exception: &MException,
) -> Result<RootedValue, RuntimeError> {
    // An operational RuntimeError source is not a MATLAB addCause child.
    let causes = exception.causes.as_slice();
    let rows = causes.len();
    let cols = usize::from(rows != 0 || exception.original().is_some());
    if let Some((runtime, captured)) = authority {
        let values =
            RootedValues::try_initialize_in_captured_context(rows, runtime, captured, |index| {
                Ok::<_, RuntimeError>(Value::MException(causes[index].clone()))
            })?;
        return structure::cell::from_rooted_values_captured(
            runtime,
            captured,
            &[rows, cols],
            values,
        );
    }
    let values = causes.iter().cloned().map(Value::MException).collect();
    let cell = CellArray::new(values, rows, cols).map_err(RuntimeError::new)?;
    root(Value::Cell(cell), None)
}

fn root(value: Value, authority: Authority<'_>) -> Result<RootedValue, RuntimeError> {
    match authority {
        Some((runtime, captured)) => RootedValue::in_captured_context(value, runtime, captured),
        None => RootedValue::new(value).map_err(|e| e.into_runtime_error()),
    }
}

fn text_value(authority: Authority<'_>, text: &str) -> Result<Value, RuntimeError> {
    let Some((runtime, captured)) = authority.filter(|(_, captured)| captured.is_managed()) else {
        return Ok(Value::CharArray(if text.is_empty() {
            CharArray::from_code_units(Vec::new(), 0, 0).expect("empty character array")
        } else {
            CharArray::new_row(text)
        }));
    };
    let mut width = 0;
    for (index, _) in text.encode_utf16().enumerate() {
        if index.is_multiple_of(CHECKPOINT_CHUNK) {
            check(authority)?;
        }
        width = index + 1;
    }
    let shape = [usize::from(width != 0), width];
    let array = character_output::build_captured(
        runtime,
        captured,
        shape.len(),
        width,
        0,
        |axis| Ok(shape[axis]),
        |output, _, receipt| {
            for (index, (slot, unit)) in output.iter_mut().zip(text.encode_utf16()).enumerate() {
                if index.is_multiple_of(CHECKPOINT_CHUNK) {
                    receipt
                        .checkpoint(runtime)
                        .map_err(|e| allocation(Some(runtime), e))?;
                }
                *slot = Utf16CodeUnit::from_raw(unit);
            }
            Ok(())
        },
        CharacterBuildErrors {
            admission: |runtime, e| allocation(Some(runtime), e),
            invalid: RuntimeError::new,
        },
    )?;
    Ok(Value::CharArray(array))
}

fn stack_value(
    authority: Authority<'_>,
    exception: &MException,
) -> Result<RootedValue, RuntimeError> {
    let frames = match exception.original() {
        Some(original) => {
            let context = &original.as_ref().context;
            if context.call_frames_elided != 0 || context.call_frames.is_empty() {
                return Err(stack_unavailable());
            }
            context.call_frames.as_slice()
        }
        None if exception.stack.is_empty() => &[],
        None => return Err(stack_unavailable()),
    };
    // Frames are retained innermost first. The text stack renderer reverses
    // them for display, but the first public stack entry is the throw site.
    structure::construct_generated_structure_owned_captured(
        authority.map(|(runtime, _)| runtime),
        authority.map(|(_, captured)| captured),
        ExceptionProperty::STACK_FIELDS.into_iter(),
        &[frames.len(), 1],
        |field, index| frame_value(authority, &frames[index], field),
    )
}

fn frame_value(
    authority: Authority<'_>,
    frame: &CallFrame,
    field: &str,
) -> Result<Value, RuntimeError> {
    let source = frame
        .diagnostic_source
        .as_ref()
        .ok_or_else(stack_unavailable)?;
    if frame.function.is_empty() || source.display_name().is_empty() {
        return Err(stack_unavailable());
    }
    match field {
        "file" => text_value(authority, source.display_name()),
        "name" => {
            let file = source
                .display_name()
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or_default();
            let function = frame
                .function
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or_default();
            let name = if function == file {
                function.strip_suffix(".m").unwrap_or(&frame.function)
            } else {
                &frame.function
            };
            text_value(authority, name)
        }
        "line" => line_value(authority, source, frame.span),
        _ => Err(stack_unavailable()),
    }
}

fn line_value(
    authority: Authority<'_>,
    source: &CallFrameDiagnosticSource,
    span: Option<(usize, usize)>,
) -> Result<Value, RuntimeError> {
    let line = match source {
        CallFrameDiagnosticSource::Local { text, .. } => {
            // The console display convention clamps an invalid offset. This
            // public coordinate needs the exact span in the retained source.
            let (start, _) = span
                .filter(|&(start, end)| start <= end && end <= text.len())
                .ok_or_else(stack_unavailable)?;
            let mut line = 1_u64;
            for chunk in text.as_bytes()[..start].chunks(CHECKPOINT_CHUNK) {
                check(authority)?;
                line = line
                    .checked_add(chunk.iter().filter(|&&byte| byte == b'\n').count() as u64)
                    .ok_or_else(stack_unavailable)?;
            }
            line
        }
        CallFrameDiagnosticSource::Detached { line, .. } => *line,
        CallFrameDiagnosticSource::DetachedUnknown { .. } => return Err(stack_unavailable()),
    };
    if !(1..=(1_u64 << 53)).contains(&line) {
        return Err(stack_unavailable());
    }
    Ok(Value::Num(line as f64))
}

fn check(authority: Authority<'_>) -> Result<(), RuntimeError> {
    if let Some((runtime, captured)) = authority {
        captured
            .check(runtime)
            .map_err(|e| allocation(Some(runtime), e))?;
    }
    Ok(())
}

fn allocation(runtime: Option<&RuntimeContext>, source: HostAllocationError) -> RuntimeError {
    host_allocation_runtime_error(
        runtime,
        "RunMat:MException:Allocation",
        "exception property destination admission failed",
        source,
    )
}

fn stack_unavailable() -> RuntimeError {
    crate::build_runtime_error("MException.stack: exact source coordinates are unavailable")
        .with_identifier("RunMat:MException:StackUnavailable")
        .build()
}

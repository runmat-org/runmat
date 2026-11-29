//! Internal report preparation and one selected console publication.

use super::super::NestedMember;
use super::{
    check_dynamic_display_definition, dynamic_is_visible, select_subject, unavailable,
    RuntimeContext, RuntimeError, Subject, Value,
};
use crate::builtins::introspection::dynamicprops::dynamic_property_slot;
use crate::console::{
    record_console_line_guarded, record_measured_output, record_measured_output_guarded,
    ConsoleStream,
};
use crate::context::host_allocation::{
    host_allocation_runtime_error, require_unbounded_workspace, CapturedHostAllocation,
    HostAllocationError, HostControlVec,
};
#[cfg(test)]
use crate::execution::RootedValue;
use crate::object::handle_mutation::{HandleMutationError, SelectedHandleMutation};
use crate::object::resolve::exception_property_value_captured;
use runmat_execution::console::MAX_CONSOLE_TEXT_BYTES;
use runmat_types::ExceptionProperty;
use runmat_value::{DisplayPresentation, SelectedReceiverConstant};
use std::fmt;

#[cfg(test)]
pub(super) fn prepare_report(
    runtime: &RuntimeContext,
    value: Value,
) -> Result<impl std::future::Future<Output = Result<(), RuntimeError>>, RuntimeError> {
    let value = report_subject(&value)?.clone();
    let allocation = admit_report(runtime, &value)?;
    let scope = runtime.prepare_poll_scope()?;
    let receiver = RootedValue::in_captured_context(value, runtime, &allocation)?;
    Ok(scope.construct_result_unboxed(move |runtime| async move {
        publish_value(&runtime, &allocation, receiver.value()).await
    }))
}

/// Borrow the exact retained input from the selected Runtime call. Its
/// segmented roots remain live even while a default property getter waits.
pub(super) fn prepare_retained_report<'a>(
    runtime: &'a RuntimeContext,
    arguments: &'a crate::call::BuiltinArguments,
) -> Result<impl std::future::Future<Output = Result<(), RuntimeError>> + 'a, RuntimeError> {
    let value = arguments
        .first()
        .ok_or_else(|| unavailable("selected input is missing"))?;
    let value = report_subject(value)?;
    let allocation = admit_report(runtime, value)?;
    let scope = runtime.prepare_poll_scope()?;
    Ok(scope.construct_result_unboxed(move |runtime| async move {
        publish_value(&runtime, &allocation, value).await
    }))
}

/// An output list (a comma-separated list such as `c{:}` that reaches
/// `details` as one argument) reports its only value, as a call with that
/// value would. An empty list is a call with no input and a longer list is a
/// call with several inputs; `details` accepts exactly one.
fn report_subject(mut value: &Value) -> Result<&Value, RuntimeError> {
    while let Value::OutputList(values) = value {
        value = match values.as_slice() {
            [only] => only,
            [] => {
                return Err(input_count_error(
                    "NotEnoughInputs",
                    "Not enough input arguments.",
                ))
            }
            _ => {
                return Err(input_count_error(
                    "TooManyInputs",
                    "Too many input arguments.",
                ))
            }
        };
    }
    Ok(value)
}

fn input_count_error(suffix: &str, message: &str) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin("details")
        .with_identifier(format!("RunMat:details:{suffix}"))
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn admit_report(
    runtime: &RuntimeContext,
    value: &Value,
) -> Result<CapturedHostAllocation, RuntimeError> {
    let allocation = CapturedHostAllocation::capture(runtime)
        .map_err(|source| allocation_error(runtime, source))?;
    if allocation.is_managed()
        && !supports_managed_intrinsic(value)
        && !crate::builtins::table::is_table_value(value)
        && !matches!(value, Value::Object(object) if object.selected_class().is_some())
        && !matches!(
            value,
            Value::HandleObject(_) | Value::ObjectArray(_) | Value::MException(_) | Value::Job(_)
        )
    {
        require_unbounded_workspace(
            Some(runtime),
            "details",
            "this report has no finite workspace writer",
        )?;
    }
    Ok(allocation)
}

async fn publish_value(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    value: &Value,
) -> Result<(), RuntimeError> {
    check_allocation(runtime, allocation)?;
    if allocation.is_managed() && supports_managed_intrinsic(value) {
        return publish_managed_intrinsic(runtime, allocation, value);
    }
    match value {
        Value::Object(_) if crate::builtins::table::is_table_value(value) => {
            publish_scalar_table(runtime, allocation, value)
        }
        Value::Object(object)
            if object
                .class_name()
                .is(crate::parallel::future::FEVAL_FUTURE_CLASS) =>
        {
            let Some(Value::Task(task)) = crate::parallel::future::execution_value(value) else {
                return Err(unavailable("FevalFuture has no selected task"));
            };
            let members = crate::parallel::introspection::selected_feval_future_display_properties(
                runtime, task,
            )?;
            publish_supported_properties(runtime, allocation, value, members)
        }
        Value::Object(_) | Value::HandleObject(_) | Value::ObjectArray(_) => {
            let subject = select_subject(runtime, value, allocation).await?;
            if allocation.is_managed() {
                return publish_managed_object(runtime, allocation, value, &subject);
            }
            let lines = object_lines(runtime, allocation, value, &subject).await?;
            publish(runtime, allocation, Some(&subject), lines)
        }
        Value::GpuTensor(_) => {
            // The resident view owns its shape and physical class. A report
            // must not download the buffer or render a provider/device ID.
            let mut line = String::new();
            write_intrinsic_metadata(&mut line, value)
                .expect("writing resident metadata to a String");
            publish(runtime, allocation, None, vec![line])
        }
        Value::MException(exception) => publish_exception(runtime, allocation, value, exception),
        Value::Pool(handle) => {
            let members =
                crate::parallel::introspection::selected_pool_display_properties(runtime, handle)?;
            publish_supported_properties(runtime, allocation, value, members)
        }
        Value::Job(handle) => {
            let state =
                crate::parallel::introspection::job_state_name_in_context(runtime, handle).await?;
            publish_job_state(runtime, allocation, state)
        }
        Value::Num(_)
        | Value::Int(_)
        | Value::Tensor(_)
        | Value::SparseTensor(_)
        | Value::Complex(..)
        | Value::ComplexTensor(_)
        | Value::Bool(_)
        | Value::LogicalArray(_)
        | Value::CharArray(_)
        | Value::String(_)
        | Value::StringArray(_)
        | Value::Symbolic(_)
        | Value::SymbolicArray(_)
        | Value::Cell(_)
        | Value::Struct(_)
        | Value::StructArray(_)
        | Value::FunctionHandle(_)
        | Value::ExternalFunctionHandle(_)
        | Value::MethodFunctionHandle(_)
        | Value::BoundFunctionHandle(_)
        | Value::ScopedFunctionHandle(_)
        | Value::Closure(_) => {
            // Use the ordinary renderer, not either overridable display call.
            publish(
                runtime,
                allocation,
                None,
                super::super::format_for_display(value),
            )
        }
        // These representations are not renderer-owned intrinsic values:
        // Value::Display would expose raw addresses and service IDs, so each
        // reads its properties from the owner that serves `obj.Property`.
        Value::Listener(listener) => publish_listener(runtime, allocation, value, listener),
        Value::ClassRef(name) => publish_supported_properties(
            runtime,
            allocation,
            value,
            [("Name", Value::string(name.display_name().to_owned()))],
        ),
        Value::Future(_) | Value::Task(_) => {
            let members = crate::parallel::introspection::selected_execution_display_properties(
                runtime, value,
            )?;
            publish_supported_properties(runtime, allocation, value, members)
        }
        Value::Distributed(handle) => {
            // Like a gpuArray, report the global size without gathering
            // any partition.
            handle.validate().map_err(|error| {
                crate::build_runtime_error(format!("distributed array: {error}"))
                    .with_builtin("details")
                    .with_identifier("RunMat:details:DisplayUnavailable")
                    .build()
            })?;
            let mut header = String::new();
            let shape = handle
                .global_shape
                .iter()
                .map(|extent| usize::try_from(*extent).unwrap_or(usize::MAX))
                .collect::<Vec<_>>();
            super::super::write_dimensions(&mut header, &shape)
                .expect("writing distributed dimensions to a String");
            header.push_str(" distributed array with supported properties:");
            let mut lines = vec![header];
            super::append_member_lines(
                &mut lines,
                "NumPartitions",
                &Value::Num(f64::from(handle.partition_count.0)),
            );
            publish(runtime, allocation, None, lines)
        }
        Value::Composite(handle) => publish_supported_properties(
            runtime,
            allocation,
            value,
            [("Length", Value::Num(f64::from(handle.gang.labs.0)))],
        ),
        Value::Foreign(reference) => publish_supported_properties(
            runtime,
            allocation,
            value,
            [
                (
                    "Family",
                    Value::string(reference.type_identity.family.to_string()),
                ),
                (
                    "Type",
                    Value::string(reference.type_identity.name.to_string()),
                ),
            ],
        ),
        Value::OutputList(_) => Err(unavailable(
            "an output list is a call result, not a value to report",
        )),
    }
}

/// `event.listener` with the properties `getfield` serves; a deleted
/// listener reports only that it is deleted.
fn publish_listener(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    value: &Value,
    listener: &runmat_value::Listener,
) -> Result<(), RuntimeError> {
    check_allocation(runtime, allocation)?;
    let class = crate::builtins::introspection::class_identity::class_name_view(value);
    if !crate::listener_is_valid(listener) {
        return publish(
            runtime,
            allocation,
            None,
            vec![format!("handle to deleted {class}")],
        );
    }
    let mut lines = vec![format!("{class} with properties:")];
    for (shown, field) in [
        ("Source", "Source"),
        ("EventName", "EventName"),
        ("Callback", "Callback"),
        ("Enabled", "Enabled"),
        ("Recursive", "Recursive"),
    ] {
        let member = crate::builtins::structs::core::getfield::listener_field(listener, field)?;
        super::append_member_lines(&mut lines, shown, &member);
    }
    publish(runtime, allocation, None, lines)
}

fn publish_job_state(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    state: &'static str,
) -> Result<(), RuntimeError> {
    let render = |out: &mut dyn fmt::Write| {
        writeln!(
            out,
            "parallel.Job with supported properties:\n  State: \"{state}\""
        )
    };
    if allocation.is_managed() {
        return record_measured_output(runtime, allocation, ConsoleStream::Stdout, render);
    }
    check_allocation(runtime, allocation)?;
    let mut text = String::new();
    render(&mut text).expect("writing selected Job State to a String");
    let _scope = runtime.enter();
    record_console_line_guarded(ConsoleStream::Stdout, text, &|| allocation.check(runtime))
}

fn supports_managed_intrinsic(value: &Value) -> bool {
    matches!(
        value,
        Value::Num(_)
            | Value::Int(_)
            | Value::Tensor(_)
            | Value::SparseTensor(_)
            | Value::Complex(..)
            | Value::ComplexTensor(_)
            | Value::Bool(_)
            | Value::LogicalArray(_)
            | Value::CharArray(_)
            | Value::String(_)
            | Value::StringArray(_)
            | Value::Struct(_)
            | Value::StructArray(_)
            | Value::GpuTensor(_)
    )
}

fn publish_managed_intrinsic(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    value: &Value,
) -> Result<(), RuntimeError> {
    if let Value::String(runmat_value::StringElement::Text(text)) = value {
        // At most two CRLF bytes contract into one newline, and the writer
        // may omit one last separator. Reject clearly oversized inputs
        // before even searching for their first line break.
        if u64::try_from(text.len() / 2).map_or(true, |half| half > console_text_limit(runtime) + 1)
        {
            return Err(unavailable(
                "details report exceeds the selected console text limit",
            ));
        }
    }
    let is_metadata = match value {
        Value::Tensor(value) => crate::builtins::common::tensor::tensor_element_len(value) == 0,
        Value::ComplexTensor(value) => {
            crate::builtins::common::tensor::complex_tensor_element_len(value) == 0
        }
        Value::LogicalArray(value) => value.data.is_empty(),
        Value::CharArray(value) => value.rows == 0 || value.cols == 0,
        Value::StringArray(value) => value.shape.iter().take(2).any(|axis| *axis == 0),
        Value::GpuTensor(_) => true,
        _ => false,
    };
    if is_metadata {
        return record_measured_output(runtime, allocation, ConsoleStream::Stdout, |out| {
            write_intrinsic_metadata(out, value)?;
            out.write_char('\n')
        });
    }
    if super::super::super::record_managed_preview(runtime, allocation, value)? {
        return Ok(());
    }
    Err(unavailable(
        "intrinsic layout has no finite workspace writer",
    ))
}

fn publish_scalar_table(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    value: &Value,
) -> Result<(), RuntimeError> {
    let (name, property) = crate::builtins::table::scalar_display_property(value)?
        .ok_or_else(|| unavailable("table report requires canonical scalar Properties storage"))?;
    let member = NestedMember::new(property)
        .ok_or_else(|| unavailable("the table Properties value has no nested writer"))?;
    let class = crate::builtins::introspection::class_identity::class_name_view(value);
    let presentation = runmat_value::get_display_presentation();
    if allocation.is_managed() {
        return record_measured_output(runtime, allocation, ConsoleStream::Stdout, |out| {
            writeln!(out, "{class} with properties:")?;
            write_member(out, name, &member, presentation)
        });
    }
    let mut lines = vec![format!("{class} with properties:")];
    super::append_member_lines(&mut lines, name, property);
    publish(runtime, allocation, None, lines)
}

fn publish_exception(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    value: &Value,
    exception: &runmat_value::MException,
) -> Result<(), RuntimeError> {
    let project =
        |property| exception_property_value_captured(runtime, allocation, exception, property);
    let [identifier, message, cause, stack] = ExceptionProperty::ALL;
    let members = [
        (identifier, project(identifier)?),
        (message, project(message)?),
        (cause, project(cause)?),
        (stack, project(stack)?),
    ];
    let class = crate::builtins::introspection::class_identity::class_name_view(value);
    if allocation.is_managed() {
        let presentation = runmat_value::get_display_presentation();
        return record_measured_output(runtime, allocation, ConsoleStream::Stdout, |out| {
            writeln!(out, "{class} with properties:")?;
            for (property, value) in &members {
                let member = NestedMember::new(value.value()).ok_or(fmt::Error)?;
                write_member(out, property.name(), &member, presentation)?;
            }
            Ok(())
        });
    }
    let mut lines = vec![format!("{class} with properties:")];
    for (property, member) in &members {
        super::append_member_lines(&mut lines, property.name(), member.value());
    }
    publish(runtime, allocation, None, lines)
}

enum PreparedValue<'a> {
    NameOnly,
    Stored(NestedMember<'a>),
    Constant(&'a SelectedReceiverConstant),
}

fn publish_managed_object(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    value: &Value,
    subject: &Subject<'_>,
) -> Result<(), RuntimeError> {
    if subject.deleted {
        let class = subject.selected.declarations().class().display_name();
        return record_measured_output_guarded(
            runtime,
            allocation,
            ConsoleStream::Stdout,
            || check_object_receiver(runtime, allocation, || subject.check()),
            |out| writeln!(out, "handle to deleted {class}"),
        );
    }
    let handle_snapshot = if let Some(Value::HandleObject(handle)) = subject.scalar {
        let snapshot =
            SelectedHandleMutation::capture(Some(runtime), handle).map_err(
                |error| match error {
                    HandleMutationError::Runtime(error) => error,
                    _ => unavailable("the selected ordinary handle has no live target generation"),
                },
            )?;
        let object = snapshot.original();
        if object.has_native_payload()
            || !object.selected_class().is_some_and(|facts| {
                std::sync::Arc::ptr_eq(facts.declarations(), subject.selected.declarations())
            })
        {
            return Err(unavailable(
                "finite handle properties require exact ordinary stored members",
            ));
        }
        Some(snapshot)
    } else {
        None
    };
    let object = match subject.scalar {
        Some(Value::Object(object)) => Some(object),
        Some(Value::HandleObject(_)) => handle_snapshot
            .as_ref()
            .map(SelectedHandleMutation::original),
        None => None,
        _ => {
            return Err(unavailable(
                "finite scalar reports require a selected value object",
            ))
        }
    };
    let layout = subject.selected.display_layout()?;
    let properties = subject.property_rows(runtime, allocation)?;
    let dynamic_count = handle_snapshot
        .as_ref()
        .map_or(0, |snapshot| snapshot.original().dynamic_property_count());
    let capacity = properties
        .len()
        .checked_add(dynamic_count)
        .ok_or_else(|| allocation_error(runtime, HostAllocationError::Overflow))?;
    let mut members = report_rows(runtime, allocation, capacity)?;
    for row in properties {
        let member = match (object, row.property.constant.as_ref()) {
            (None, _) => PreparedValue::NameOnly,
            (Some(_), Some(constant)) => PreparedValue::Constant(constant),
            (Some(object), None) => {
                let property =
                    subject
                        .selected
                        .stored_display_property(object, row.name, row.property)?;
                let member = NestedMember::new(property)
                    .ok_or_else(|| unavailable("a stored property has no finite nested writer"))?;
                PreparedValue::Stored(member)
            }
        };
        push_row(runtime, &mut members, (row.name.display_name(), member))?;
    }
    if let Some(snapshot) = &handle_snapshot {
        let object = snapshot.original();
        // Store only rows from the same pinned payload. The value slot and
        // its instance visibility are published together by addprop/edit.
        for (name, definition) in object.dynamic_property_definitions() {
            check_dynamic_display_definition(&subject.selected, name, definition)?;
            if !dynamic_is_visible(definition) {
                continue;
            }
            if definition.dependent || definition.get_observable {
                return Err(unavailable(
                    "finite dynamic property reports do not invoke getters or read listeners",
                ));
            }
            let (stored_definition, value) = dynamic_property_slot(object, name)
                .ok_or_else(|| unavailable("the dynamic property definition is unavailable"))?;
            if !std::ptr::eq(stored_definition, definition) {
                return Err(unavailable("the dynamic property definition changed"));
            }
            let value =
                value.ok_or_else(|| unavailable("the dynamic property value is unavailable"))?;
            let member = NestedMember::new(value)
                .ok_or_else(|| unavailable("a dynamic property has no finite nested writer"))?;
            push_row(runtime, &mut members, (name, PreparedValue::Stored(member)))?;
        }
    }

    let inventory = layout.public_method_inventory();
    let methods = sorted_names(runtime, allocation, || {
        inventory
            .declared_public_methods()
            .map(|method| method.owner.method.display_name())
    })?;
    let events = sorted_names(runtime, allocation, || {
        layout
            .declared_public_events()
            .map(|(event, _)| event.name.display_name())
    })?;
    let ancestors = subject.selected.visible_superclasses();
    let mut parents = report_rows(
        runtime,
        allocation,
        ancestors
            .size_hint()
            .1
            .ok_or_else(|| allocation_error(runtime, HostAllocationError::Overflow))?,
    )?;
    for ancestor in ancestors {
        push_row(runtime, &mut parents, ancestor?.display_name())?;
    }
    check_allocation(runtime, allocation)?;
    if handle_snapshot.is_none() {
        subject.check()?;
    }
    let class = layout.class().display_name();
    let presentation = runmat_value::get_display_presentation();
    let check_receiver = || {
        check_object_receiver(runtime, allocation, || {
            if let Some(snapshot) = &handle_snapshot {
                return snapshot
                    .check_current()
                    .map_err(|_| unavailable("the selected handle changed before the report"));
            }
            subject.check_handle_elements()
        })
    };
    record_measured_output_guarded(
        runtime,
        allocation,
        ConsoleStream::Stdout,
        check_receiver,
        |out| {
            if let Value::ObjectArray(array) = value {
                if object.is_none() {
                    super::super::write_dimensions(out, array.shape())?;
                    out.write_char(' ')?;
                }
            }
            out.write_str(class)?;
            if subject.selected.declarations().is_handle_class() {
                out.write_str(" (handle)")?;
            }
            if object.is_none() {
                out.write_str(" array")?;
            }
            if !members.is_empty() {
                out.write_str(" with properties:")?;
            }
            out.write_char('\n')?;
            for (name, member) in members.iter() {
                match member {
                    PreparedValue::NameOnly => writeln!(out, "    {name}")?,
                    PreparedValue::Stored(member) => write_member(out, name, member, presentation)?,
                    PreparedValue::Constant(SelectedReceiverConstant::Text(text)) => {
                        write!(out, "    {name}: ")?;
                        super::super::write_double_quoted(out, text)?;
                        out.write_char('\n')?;
                    }
                    PreparedValue::Constant(constant) => {
                        // The non-text constants are inline Values. Text uses
                        // its retained declaration backing in the arm above.
                        let value = constant.to_value();
                        let member = NestedMember::new(&value).ok_or(fmt::Error)?;
                        write_member(out, name, &member, presentation)?;
                    }
                }
            }
            write_names(out, "Verified public method declarations", &methods)?;
            write_names(out, "Verified public event declarations", &events)?;
            write_names(out, "Superclasses", &parents)
        },
    )
}

fn check_object_receiver(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    check: impl FnOnce() -> Result<(), RuntimeError>,
) -> Result<(), HostAllocationError> {
    if check().is_err() {
        // Preserve cancellation before classifying a changed receiver.
        allocation.check(runtime)?;
        return Err(HostAllocationError::StaleAuthority);
    }
    Ok(())
}

fn write_member(
    out: &mut dyn fmt::Write,
    name: &str,
    member: &NestedMember<'_>,
    presentation: DisplayPresentation,
) -> fmt::Result {
    for row in 0..member.rows() {
        member.write_member_line(out, name, row, presentation)?;
        out.write_char('\n')?;
    }
    Ok(())
}

fn report_rows<T>(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    len: usize,
) -> Result<HostControlVec<T>, RuntimeError> {
    let owner = allocation
        .control_owner()
        .ok_or_else(|| allocation_error(runtime, HostAllocationError::MissingManagedOwner))?;
    HostControlVec::with_capacity(len, Some(&owner))
        .map_err(|source| allocation_error(runtime, source))
}

fn push_row<T>(
    runtime: &RuntimeContext,
    rows: &mut HostControlVec<T>,
    value: T,
) -> Result<(), RuntimeError> {
    rows.try_push(value)
        .map_err(|_| allocation_error(runtime, HostAllocationError::Overflow))
}

fn sorted_names<'a, I: Iterator<Item = &'a str>>(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    names: impl Fn() -> I,
) -> Result<HostControlVec<&'a str>, RuntimeError> {
    let mut result = report_rows(runtime, allocation, names().count())?;
    for name in names() {
        push_row(runtime, &mut result, name)?;
    }
    result.sort_unstable();
    Ok(result)
}

fn write_names(out: &mut dyn fmt::Write, heading: &str, names: &[&str]) -> fmt::Result {
    let Some(first) = names.first() else {
        return Ok(());
    };
    write!(out, "  {heading}: {first}")?;
    let mut last = first;
    for name in &names[1..] {
        if name != last {
            write!(out, ", {name}")?;
            last = name;
        }
    }
    out.write_char('\n')
}

fn write_intrinsic_metadata(out: &mut dyn std::fmt::Write, value: &Value) -> std::fmt::Result {
    if let Value::GpuTensor(handle) = value {
        let class = crate::builtins::introspection::class_identity::class_name_view(value);
        super::super::write_dimensions(out, handle.shape())?;
        return write!(out, " {class}");
    }
    if super::super::write_empty_display(out, value)? {
        Ok(())
    } else {
        Err(std::fmt::Error)
    }
}

fn publish_supported_properties<const N: usize>(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    receiver: &Value,
    members: [(&'static str, Value); N],
) -> Result<(), RuntimeError> {
    check_allocation(runtime, allocation)?;
    let class = crate::builtins::introspection::class_identity::class_name_view(receiver);
    let mut lines = vec![format!("{class} with supported properties:")];
    for (name, value) in members {
        super::append_member_lines(&mut lines, name, &value);
    }
    publish(runtime, allocation, None, lines)
}

#[cfg(test)]
pub(super) fn capture_workspace(
    runtime: &RuntimeContext,
) -> Result<CapturedHostAllocation, RuntimeError> {
    require_unbounded_workspace(
        Some(runtime),
        "details",
        "display reports require an unbounded workspace",
    )?;
    let allocation = CapturedHostAllocation::capture(runtime)
        .map_err(|source| allocation_error(runtime, source))?;
    if allocation.is_managed() {
        return Err(allocation_error(
            runtime,
            HostAllocationError::StaleAuthority,
        ));
    }
    Ok(allocation)
}

pub(super) fn check_allocation(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
) -> Result<(), RuntimeError> {
    allocation
        .check(runtime)
        .map_err(|source| allocation_error(runtime, source))
}

async fn object_lines(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    value: &Value,
    subject: &Subject<'_>,
) -> Result<Vec<String>, RuntimeError> {
    let class = subject.selected.declarations().class().display_name();
    if subject.deleted {
        return Ok(vec![format!("handle to deleted {class}")]);
    }
    let handle = if subject.selected.declarations().is_handle_class() {
        " (handle)"
    } else {
        ""
    };
    // Only the retained declarations can supply facts for this receiver.
    // Keep these plain-text sections scoped to verified authored rows, since
    // the intrinsic and legacy visibility inventories are incomplete.
    let layout = subject.selected.display_layout()?;
    let inventory = layout.public_method_inventory();
    let method_names = inventory
        .declared_public_methods()
        .map(|method| method.owner.method.display_name());
    let event_names = layout
        .declared_public_events()
        .map(|(event, _owner)| event.name.display_name());
    let mut members = Vec::new();
    append_member_names(
        &mut members,
        "Verified public method declarations",
        method_names,
    );
    append_member_names(
        &mut members,
        "Verified public event declarations",
        event_names,
    );
    check_allocation(runtime, allocation)?;

    // This console transport has no typed link action. Present the actual
    // checked superclass list rather than an inert label or a command URL.
    let mut ancestry = String::new();
    for parent in subject.selected.visible_superclasses() {
        let parent = parent?;
        if ancestry.is_empty() {
            ancestry.push_str("  Superclasses: ");
        } else {
            ancestry.push_str(", ");
        }
        ancestry.push_str(parent.display_name());
    }
    let mut properties = subject.property_lines(runtime, allocation).await?;
    let qualifier = match value {
        Value::ObjectArray(array) if array.len() != 1 => {
            let dimensions =
                super::super::dims_to_string(&super::super::canonical_dims(array.shape()));
            format!("{dimensions} {class}{handle} array")
        }
        _ => format!("{class}{handle}"),
    };
    // Documentation and complete inventories still need typed link actions.
    let header = if properties.is_empty() {
        qualifier
    } else {
        format!("{qualifier} with properties:")
    };
    properties.insert(0, header);
    properties.extend(members);
    if !ancestry.is_empty() {
        properties.push(ancestry);
    }
    Ok(properties)
}

fn append_member_names<'a>(
    lines: &mut Vec<String>,
    title: &str,
    names: impl Iterator<Item = &'a str>,
) {
    let mut names = names.collect::<Vec<_>>();
    if names.is_empty() {
        return;
    }
    names.sort_unstable();
    names.dedup();
    lines.push(format!("  {title}: {}", names.join(", ")));
}

fn publish(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    subject: Option<&Subject<'_>>,
    lines: Vec<String>,
) -> Result<(), RuntimeError> {
    let check = || {
        allocation.check(runtime)?;
        if let Some(subject) = subject {
            subject
                .check()
                .map_err(|_| HostAllocationError::StaleAuthority)?;
        }
        allocation.check(runtime)
    };
    check().map_err(|source| allocation_error(runtime, source))?;
    if lines.is_empty() {
        return Ok(());
    }
    let maximum = console_text_limit(runtime);
    let size = lines.iter().try_fold(0_u64, |total, line| {
        total
            .checked_add(u64::try_from(line.len()).ok()?)?
            .checked_add(1)
    });
    if size.is_none_or(|bytes| bytes > maximum) {
        return Err(unavailable(
            "details report exceeds the selected console text limit",
        ));
    }
    check().map_err(|source| allocation_error(runtime, source))?;
    record_console_line_guarded(ConsoleStream::Stdout, lines.join("\n"), &check)
}

fn console_text_limit(runtime: &RuntimeContext) -> u64 {
    runtime
        .service_ports()
        .host()
        .and_then(|host| host.console_limits())
        .map_or(MAX_CONSOLE_TEXT_BYTES, |limits| {
            limits.max_text_bytes.min(MAX_CONSOLE_TEXT_BYTES)
        })
}

pub(super) fn allocation_error(
    runtime: &RuntimeContext,
    cause: HostAllocationError,
) -> RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:details:DisplayAllocation",
        "details report lost its original allocation authority",
        cause,
    )
}

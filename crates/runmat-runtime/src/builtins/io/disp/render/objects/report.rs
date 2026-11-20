//! Internal report preparation and one selected console publication.

use super::{select_subject, unavailable, RuntimeContext, RuntimeError, Subject, Value};
use crate::console::{record_console_line_guarded, ConsoleStream};
use crate::context::host_allocation::{
    host_allocation_runtime_error, require_unbounded_workspace, CapturedHostAllocation,
    HostAllocationError,
};
use crate::execution::RootedValue;
use runmat_execution::console::MAX_CONSOLE_TEXT_BYTES;

pub(super) fn prepare_report(
    runtime: &RuntimeContext,
    value: Value,
) -> Result<impl std::future::Future<Output = Result<(), RuntimeError>>, RuntimeError> {
    let allocation = capture_workspace(runtime)?;
    let scope = runtime.prepare_poll_scope()?;
    let receiver = RootedValue::in_captured_context(value, runtime, &allocation)?;
    Ok(scope.construct_result_unboxed(move |runtime| async move {
        check_allocation(&runtime, &allocation)?;
        let value = receiver.value();
        match value {
            Value::Object(_) | Value::HandleObject(_) | Value::ObjectArray(_) => {
                let subject = select_subject(&runtime, value, &allocation).await?;
                let lines = object_lines(&runtime, &allocation, value, &subject).await?;
                publish(&runtime, &allocation, Some(&subject), lines)
            }
            Value::GpuTensor(handle) => {
                // The resident view owns its shape and physical class. A report
                // must not download the buffer or render a provider/device ID.
                let class = crate::builtins::introspection::class_identity::class_name_view(value);
                let shape = super::super::canonical_dims(handle.shape());
                let dimensions = super::super::dims_to_string(&shape);
                publish(
                    &runtime,
                    &allocation,
                    None,
                    vec![format!("{dimensions} {class}")],
                )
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
                    &runtime,
                    &allocation,
                    None,
                    super::super::format_for_display(value),
                )
            }
            // These representations are not renderer-owned intrinsic values.
            // In particular, rendering a Listener through Value::Display
            // would expose its raw target address rather than its properties.
            Value::Listener(_)
            | Value::ClassRef(_)
            | Value::MException(_)
            | Value::Future(_)
            | Value::Task(_)
            | Value::Pool(_)
            | Value::Job(_)
            | Value::Distributed(_)
            | Value::Composite(_)
            | Value::Foreign(_)
            | Value::OutputList(_) => Err(unavailable(
                "other value representations require their display owner",
            )),
        }
    }))
}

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
    let maximum = runtime
        .service_ports()
        .host()
        .and_then(|host| host.console_limits())
        .map_or(MAX_CONSOLE_TEXT_BYTES, |limits| {
            limits.max_text_bytes.min(MAX_CONSOLE_TEXT_BYTES)
        });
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

fn allocation_error(runtime: &RuntimeContext, cause: HostAllocationError) -> RuntimeError {
    host_allocation_runtime_error(
        Some(runtime),
        "RunMat:details:DisplayAllocation",
        "details report lost its original allocation authority",
        cause,
    )
}

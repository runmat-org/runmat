//! Test-gated default property section for exact issued object receivers.

use super::{append_member_lines, Value};
use crate::class_registry::{display_metadata_unavailable, SelectedReceiverView};
use crate::context::host_allocation::{
    CapturedHostAllocation, HostAllocationError, HostControlVec,
};
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::RuntimeError;
use runmat_types::{MemberAccess, MemberName};
use runmat_value::{
    DynamicPropertyDef, ObjectInstance, SelectedReceiverPropertyDeclaration, Utf8Text,
};
use std::future::Future;

/// Capture the original context before any getter can suspend. The input stays
/// rooted through every getter and through scoped future cancellation/drop.
/// No console publication occurs until a future complete-report owner exists.
#[cfg(test)]
fn selected_object_property_section(
    runtime: &RuntimeContext,
    value: Value,
) -> Result<
    Option<impl std::future::Future<Output = Result<Vec<String>, RuntimeError>>>,
    RuntimeError,
> {
    match &value {
        Value::Object(_) | Value::HandleObject(_) | Value::ObjectArray(_) => {}
        // A value nested in an ordinary container does not select the
        // object-property branch. Leave its display to the caller.
        Value::Cell(_) | Value::Struct(_) | Value::StructArray(_) => return Ok(None),
        _ => {
            return Err(unavailable(
                "other array representations require their display owner",
            ))
        }
    }
    let allocation = report::capture_workspace(runtime)?;
    let scope = runtime.prepare_poll_scope()?;
    let receiver = RootedValue::in_captured_context(value, runtime, &allocation)?;
    Ok(Some(scope.construct_result_unboxed(
        move |runtime| async move {
            select_subject(&runtime, receiver.value(), &allocation)
                .await?
                .property_lines(&runtime, &allocation)
                .await
        },
    )))
}

struct Subject<'a> {
    selected: SelectedReceiverView,
    scalar: Option<&'a Value>,
    handle_elements: Option<HandleElements<'a>>,
    deleted: bool,
    dynamic: Vec<DynamicPropertyDef>,
}

struct HandleElements<'a> {
    values: &'a [Value],
    deleted: HostControlVec<bool>,
}

struct PropertyRow<'a> {
    depth: usize,
    declaration_index: usize,
    name: &'a MemberName,
    property: &'a SelectedReceiverPropertyDeclaration,
}

async fn select_subject<'a>(
    runtime: &RuntimeContext,
    value: &'a Value,
    allocation: &CapturedHostAllocation,
) -> Result<Subject<'a>, RuntimeError> {
    report::check_allocation(runtime, allocation)?;
    let (selected, scalar, deleted, handle_elements) = match value {
        Value::ObjectArray(array) if array.len() != 1 => {
            let (selected, elements) =
                checked_array_declaration(runtime, array, allocation).await?;
            (selected, None, false, elements)
        }
        Value::ObjectArray(array) => {
            let element = &array.data()[0];
            let (selected, deleted) = checked_scalar(element)?;
            if selected.declarations().class() != array.class_name() {
                return Err(unavailable("scalar array has a different nominal class"));
            }
            (selected, Some(element), deleted, None)
        }
        value => {
            let (selected, deleted) = checked_scalar(value)?;
            (selected, Some(value), deleted, None)
        }
    };
    if allocation.is_managed() && selected.declarations().is_handle_class() && scalar.is_some() {
        // Finite rendering captures the complete immutable target generation
        // before reading a live field. A deleted scalar never reads fields.
        // Neither form needs a separate dynamic definition snapshot.
        return Ok(Subject {
            selected,
            scalar,
            handle_elements,
            deleted,
            dynamic: Vec::new(),
        });
    }
    let dynamic = match scalar {
        Some(scalar) if !deleted => with_scalar_instance(scalar, |object| {
            if matches!(scalar, Value::Object(_)) && object.dynamic_property_count() != 0 {
                return Err(unavailable("dynamic properties require a scalar handle"));
            }
            object
                .dynamic_property_definitions()
                .map(|(key, property)| {
                    check_dynamic_display_definition(&selected, key, property)?;
                    if dynamic_is_visible(property) && property.dependent {
                        return Err(unavailable(
                            "dynamic dependent properties require their getter owner",
                        ));
                    }
                    Ok(property.clone())
                })
                .collect::<Result<Vec<_>, _>>()
        })?,
        _ => Vec::new(),
    };
    Ok(Subject {
        selected,
        scalar,
        handle_elements,
        deleted,
        dynamic,
    })
}

impl Subject<'_> {
    fn check_handle_elements(&self) -> Result<(), RuntimeError> {
        // The array and its roots are retained throughout the report. Its
        // ordinary handle targets can nevertheless retire during a yield or
        // host admission. Only class and liveness matter for a names-only
        // report; never read an element's properties or dynamic definitions.
        let Some(elements) = &self.handle_elements else {
            return Ok(());
        };
        for (element, expected_deleted) in elements.values.iter().zip(elements.deleted.iter()) {
            let (current, deleted) = checked_scalar(element)?;
            if deleted != *expected_deleted {
                return Err(unavailable(
                    "an object array element changed liveness during report preparation",
                ));
            }
            if !std::sync::Arc::ptr_eq(self.selected.declarations(), current.declarations()) {
                return Err(unavailable(
                    "an object array element changed its issuing class declaration",
                ));
            }
        }
        Ok(())
    }

    fn check(&self) -> Result<(), RuntimeError> {
        self.check_handle_elements()?;
        if let Some(scalar) = self.scalar {
            let (current, deleted) = checked_scalar(scalar)?;
            if deleted != self.deleted {
                return Err(unavailable(if deleted {
                    "selected handle is no longer live"
                } else {
                    "selected handle validity changed during report preparation"
                }));
            }
            if !std::sync::Arc::ptr_eq(self.selected.declarations(), current.declarations()) {
                return Err(unavailable(
                    "receiver declaration changed during property rendering",
                ));
            }
            if !deleted {
                with_scalar_instance(scalar, |object| {
                    if !object.dynamic_property_definitions().eq(self
                        .dynamic
                        .iter()
                        .map(|definition| (definition.name.as_str(), definition)))
                    {
                        return Err(unavailable(
                            "receiver dynamic properties changed during property rendering",
                        ));
                    }
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    fn property_rows<'a>(
        &'a self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
    ) -> Result<HostControlVec<PropertyRow<'a>>, RuntimeError> {
        let layout = self.selected.display_layout()?;
        let error = |source| report::allocation_error(runtime, source);
        if layout.attributes().is_abstract != Some(false) {
            return Err(unavailable(
                "abstract receiver presentation remains unavailable",
            ));
        }
        let owner = allocation.control_owner();
        let mut properties =
            HostControlVec::with_capacity(layout.properties().count(), owner.as_ref())
                .map_err(error)?;
        for (depth, name, property) in layout.properties() {
            // Mark a nearest declaration seen even if it is not public or
            // visible. Default member lookup never falls back to a hidden or
            // inaccessible member's public ancestor.
            if !layout.is_effective_property(depth, name)
                || property.get_access != MemberAccess::Public
            {
                continue;
            }
            let unknown =
                || display_metadata_unavailable("receiver property display attributes are unknown");
            let facts = property.display.ok_or_else(unknown)?;
            if facts.is_hidden.ok_or_else(unknown)? {
                continue;
            }
            let is_abstract = facts.is_abstract.ok_or_else(unknown)?;
            if is_abstract && depth != 0 {
                continue;
            }
            if is_abstract || (property.is_static && !property.is_constant) {
                return Err(unavailable(
                    "local abstract or nonconstant static property presentation remains unavailable",
                ));
            }
            if property.is_static && self.scalar.is_some() && property.constant.is_none() {
                return Err(unavailable(
                    "scalar static constant has no supported initializer in its issuing declaration",
                ));
            }
            properties
                .try_push(PropertyRow {
                    depth,
                    declaration_index: facts.declaration_index,
                    name,
                    property,
                })
                .map_err(|_| error(HostAllocationError::Overflow))?;
        }
        properties.sort_unstable_by_key(|row| (row.depth, row.declaration_index));
        report::check_allocation(runtime, allocation)?;
        Ok(properties)
    }

    async fn property_lines(
        &self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
    ) -> Result<Vec<String>, RuntimeError> {
        if self.deleted {
            return Ok(Vec::new());
        }
        let properties = self.property_rows(runtime, allocation)?;
        let Some(scalar) = self.scalar else {
            return Ok(properties
                .into_iter()
                .map(|row| format!("    {}", row.name.display_name()))
                .collect());
        };
        let mut lines = Vec::new();
        for PropertyRow { name, property, .. } in properties {
            if let Some(constant) = property.constant.as_ref() {
                report::check_allocation(runtime, allocation)?;
                self.check()?;
                append_member_lines(&mut lines, name.display_name(), &constant.to_value());
                continue;
            }
            let field = crate::call::argument_text::copy_parts_captured(
                &[name.display_name()],
                runtime,
                allocation,
            )?;
            let value = self.read_field(runtime, allocation, scalar, field).await?;
            append_member_lines(&mut lines, name.display_name(), value.value());
        }
        for property in self
            .dynamic
            .iter()
            .filter(|property| dynamic_is_visible(property))
        {
            let value = self
                .read_field(runtime, allocation, scalar, property.name.clone())
                .await?;
            append_member_lines(&mut lines, property.name.as_str(), value.value());
        }
        Ok(lines)
    }

    async fn read_field(
        &self,
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        scalar: &Value,
        name: Utf8Text,
    ) -> Result<RootedValue, RuntimeError> {
        let child = crate::object::resolve::read_default_member_sequence_text_with_optional_access(
            Some(runtime),
            scalar.clone(),
            name,
            false,
            None,
            None,
        );
        let mut child = std::pin::pin!(child);
        let check = || {
            report::check_allocation(runtime, allocation)?;
            self.check()
        };
        let value = std::future::poll_fn(|cx| {
            check()?;
            child.as_mut().poll(cx)
        })
        .await?;
        // A getter may edit access, replace a same-named registry class,
        // delete its handle, or change the invocation. Retire the work before
        // formatting or reading another member if its original facts changed.
        check()?;
        value.try_into_single()
    }
}

async fn checked_array_declaration<'a>(
    runtime: &RuntimeContext,
    array: &'a runmat_value::ObjectArray,
    allocation: &CapturedHostAllocation,
) -> Result<(SelectedReceiverView, Option<HandleElements<'a>>), RuntimeError> {
    const CHUNK: usize = 128;
    let mut selected: Option<SelectedReceiverView> = None;
    let mut accept = |current: SelectedReceiverView| {
        if current.declarations().class() != array.class_name()
            || selected.as_ref().is_some_and(|earlier| {
                !std::sync::Arc::ptr_eq(earlier.declarations(), current.declarations())
            })
        {
            return Err(unavailable(
                "object array mixes distinct class declarations",
            ));
        }
        if selected.is_none() {
            selected = Some(current);
        }
        Ok(())
    };
    let mut cooperation = runtime.cpu_cooperation();
    let mut elements: Option<HandleElements<'a>> = None;
    if array.is_empty() {
        if array.has_unselected_provenance() {
            return Err(unavailable(
                "empty array includes unselected declaration provenance",
            ));
        }
        for chunk in array.selected_provenance().chunks(CHUNK) {
            for facts in chunk {
                accept(crate::class_registry::checked_receiver_facts(facts)?)?;
            }
            array_checkpoint(runtime, allocation, &mut cooperation, chunk.len()).await?;
        }
    } else {
        for chunk in array.data().chunks(CHUNK) {
            for element in chunk {
                // A nonscalar listing describes the class, not any element's
                // dynamic properties or property values.
                let (current, deleted) = checked_scalar(element)?;
                let is_handle = current.declarations().is_handle_class();
                accept(current)?;
                if is_handle {
                    if elements.is_none() {
                        let owner = allocation.control_owner();
                        let states = HostControlVec::with_capacity(array.len(), owner.as_ref())
                            .map_err(|source| report::allocation_error(runtime, source))?;
                        elements = Some(HandleElements {
                            values: array.data(),
                            deleted: states,
                        });
                    }
                    elements
                        .as_mut()
                        .expect("handle observations allocated above")
                        .deleted
                        .try_push(deleted)
                        .map_err(|_| {
                            report::allocation_error(runtime, HostAllocationError::Overflow)
                        })?;
                }
            }
            array_checkpoint(runtime, allocation, &mut cooperation, chunk.len()).await?;
        }
    }
    Ok((
        selected.ok_or_else(|| unavailable("object array has no issuing declaration receipt"))?,
        elements,
    ))
}

async fn array_checkpoint(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    cooperation: &mut crate::execution::CpuCooperationBudget,
    checked: usize,
) -> Result<(), RuntimeError> {
    let turn = cooperation.checkpoint(checked as u64).await;
    report::check_allocation(runtime, allocation)?;
    turn.map_err(|source| source.into_runtime_error_in_context(Some(runtime)))
}

fn checked_scalar(receiver: &Value) -> Result<(SelectedReceiverView, bool), RuntimeError> {
    if let Value::HandleObject(handle) = receiver {
        if handle.class_name == runmat_types::standard::HTML_VIEWER {
            return Err(unavailable("handle uses its own host presentation"));
        }
        let target = runmat_gc::gc_read_value(&handle.target)
            .map_err(|_| unavailable("selected handle target is unavailable"))?;
        let Value::Object(object) = &*target else {
            return Err(unavailable(
                "handle target is not its selected class object",
            ));
        };
        if object.class_name() != handle.class_name.as_identity() {
            return Err(unavailable(
                "handle target is not its selected class object",
            ));
        }
        let selected = checked_class(object, true)?;
        let live = crate::object_handle_flag_valid(object);
        if live == target.is_retired() || (live && !handle.valid) {
            return Err(unavailable(
                "the selected handle target has inconsistent validity",
            ));
        }
        return Ok((selected, !live));
    }
    with_scalar_instance(receiver, |object| {
        Ok((checked_class(object, false)?, false))
    })
}

fn checked_class(
    object: &ObjectInstance,
    is_handle: bool,
) -> Result<SelectedReceiverView, RuntimeError> {
    let selected = crate::class_registry::checked_receiver_projection(object)?
        .ok_or_else(|| unavailable("object has no issuing declaration receipt"))?;
    if selected.declarations().is_handle_class() != is_handle {
        return Err(unavailable(
            "receiver representation differs from its class kind",
        ));
    }
    Ok(selected)
}

fn dynamic_is_visible(definition: &DynamicPropertyDef) -> bool {
    definition.get_access == MemberAccess::Public && !definition.hidden
}

fn check_dynamic_display_definition(
    selected: &SelectedReceiverView,
    name: &str,
    definition: &DynamicPropertyDef,
) -> Result<(), RuntimeError> {
    if name != definition.name.as_str()
        || definition.defining_class.as_identity() != selected.declarations().class()
        || selected.declares_display_property(name)
    {
        return Err(unavailable(
            "dynamic property conflicts with the selected declaration",
        ));
    }
    Ok(())
}

fn with_scalar_instance<T>(
    receiver: &Value,
    inspect: impl FnOnce(&ObjectInstance) -> Result<T, RuntimeError>,
) -> Result<T, RuntimeError> {
    match receiver {
        Value::Object(object) => inspect(object),
        Value::HandleObject(handle) if handle.class_name != runmat_types::standard::HTML_VIEWER => {
            runmat_gc::gc_with_value(&handle.target, |target| match target {
                Value::Object(object) if object.class_name() == handle.class_name.as_identity() => {
                    inspect(object)
                }
                _ => Err(unavailable(
                    "handle target is not its selected class object",
                )),
            })
            .map_err(|_| unavailable("selected handle target is unavailable"))?
        }
        Value::HandleObject(_) => Err(unavailable("handle uses its own host presentation")),
        _ => Err(unavailable(
            "this property-section owner requires a scalar object",
        )),
    }
}

mod report;
pub(crate) mod invocation;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) use invocation::details_binding;
#[cfg(test)]
mod tests;

fn unavailable(detail: &'static str) -> RuntimeError {
    crate::build_runtime_error(detail)
        .with_builtin("details")
        .with_identifier("RunMat:details:DisplayUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

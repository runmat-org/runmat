//! Test-gated default property section for exact issued object receivers.

use super::{append_member_lines, Value};
use crate::class_registry::SelectedReceiverView;
use crate::context::host_allocation::require_unbounded_workspace;
use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::RuntimeError;
use runmat_types::MemberAccess;

/// Capture the original context before any getter can suspend. The input stays
/// rooted through every getter and through scoped future cancellation/drop.
/// No console publication occurs until a future complete-report owner exists.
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
    require_unbounded_workspace(
        Some(runtime),
        "details",
        "object property rendering requires an unbounded workspace",
    )?;
    let scope = runtime.prepare_poll_scope()?;
    let receiver = RootedValue::in_context(value, runtime)?;
    Ok(Some(scope.construct_result_unboxed(
        move |runtime| async move { property_section(&runtime, receiver).await },
    )))
}

async fn property_section(
    runtime: &RuntimeContext,
    receiver: RootedValue,
) -> Result<Vec<String>, RuntimeError> {
    select_subject(runtime, receiver.value())
        .await?
        .property_lines(runtime)
        .await
}

struct Subject<'a> {
    selected: SelectedReceiverView,
    scalar: Option<&'a Value>,
    deleted: bool,
}

async fn select_subject<'a>(
    runtime: &RuntimeContext,
    value: &'a Value,
) -> Result<Subject<'a>, RuntimeError> {
    require_unbounded_workspace(
        Some(runtime),
        "details",
        "object property rendering requires an unbounded workspace",
    )?;
    let (selected, scalar, deleted) = match value {
        Value::ObjectArray(array) if array.len() != 1 => (
            checked_array_declaration(runtime, array).await?,
            None,
            false,
        ),
        Value::ObjectArray(array) => {
            let element = &array.data()[0];
            let (selected, deleted) = checked_scalar(element, true)?;
            if selected.declarations().class() != array.class_name() {
                return Err(unavailable("scalar array has a different nominal class"));
            }
            (selected, Some(element), deleted)
        }
        value => {
            let (selected, deleted) = checked_scalar(value, true)?;
            (selected, Some(value), deleted)
        }
    };
    Ok(Subject {
        selected,
        scalar,
        deleted,
    })
}

impl Subject<'_> {
    fn check(&self) -> Result<(), RuntimeError> {
        if let Some(scalar) = self.scalar {
            let (current, deleted) = checked_scalar(scalar, true)?;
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
        }
        Ok(())
    }

    async fn property_lines(&self, runtime: &RuntimeContext) -> Result<Vec<String>, RuntimeError> {
        if self.deleted {
            return Ok(Vec::new());
        }
        let layout = self.selected.display_layout()?;
        let mut properties = Vec::new();
        for (name, property) in layout.properties() {
            let facts = property.display.expect("checked display attributes");
            if property.get_access == MemberAccess::Public && facts.is_hidden == Some(false) {
                properties.push((facts.declaration_index, name, property));
            }
        }
        properties.sort_unstable_by_key(|(index, _, _)| *index);
        if layout.attributes().is_abstract != Some(false)
            || properties.iter().any(|(_, _, property)| {
                property.is_static
                    || property
                        .display
                        .is_some_and(|display| display.is_abstract != Some(false))
            })
        {
            return Err(unavailable(
                "abstract or static property presentation remains unavailable",
            ));
        }
        let Some(scalar) = self.scalar else {
            return Ok(properties
                .into_iter()
                .map(|(_, name, _)| format!("    {}", name.display_name()))
                .collect());
        };
        let mut lines = Vec::new();
        for (_, name, _) in properties {
            let field =
                crate::call::argument_text::copy_parts(&[name.display_name()], Some(runtime))?;
            let value =
                crate::object::resolve::read_default_member_sequence_text_with_optional_access(
                    Some(runtime),
                    scalar.clone(),
                    field,
                    false,
                    None,
                    None,
                )
                .await?
                .try_into_single()?;
            // A getter may suspend, replace a same-named registry class, or revoke
            // authority. Recheck the actual receiver, never the current class name.
            self.check()?;
            require_unbounded_workspace(
                Some(runtime),
                "details",
                "allocation policy changed during property rendering",
            )?;
            append_member_lines(&mut lines, name.display_name(), value.value());
        }
        Ok(lines)
    }
}

async fn checked_array_declaration(
    runtime: &RuntimeContext,
    array: &runmat_value::ObjectArray,
) -> Result<SelectedReceiverView, RuntimeError> {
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
            array_checkpoint(runtime, &mut cooperation, chunk.len()).await?;
        }
    } else {
        for chunk in array.data().chunks(CHUNK) {
            for element in chunk {
                // A nonscalar listing describes the class, not any element's
                // dynamic properties or property values.
                let (current, deleted) = checked_scalar(element, false)?;
                if deleted {
                    return Err(unavailable(
                        "arrays containing deleted handles require their display owner",
                    ));
                }
                accept(current)?;
            }
            array_checkpoint(runtime, &mut cooperation, chunk.len()).await?;
        }
    }
    selected.ok_or_else(|| unavailable("object array has no issuing declaration receipt"))
}

async fn array_checkpoint(
    runtime: &RuntimeContext,
    cooperation: &mut crate::execution::CpuCooperationBudget,
    checked: usize,
) -> Result<(), RuntimeError> {
    cooperation
        .checkpoint(checked as u64)
        .await
        .map_err(|source| source.into_runtime_error_in_context(Some(runtime)))?;
    require_unbounded_workspace(
        Some(runtime),
        "details",
        "allocation policy changed while checking object array declarations",
    )
}

fn checked_scalar(
    receiver: &Value,
    with_values: bool,
) -> Result<(SelectedReceiverView, bool), RuntimeError> {
    let check = |object: &runmat_value::ObjectInstance, is_handle| {
        let selected = crate::class_registry::checked_receiver_projection(object)?
            .ok_or_else(|| unavailable("object has no issuing declaration receipt"))?;
        if selected.declarations().is_handle_class() != is_handle {
            return Err(unavailable(
                "receiver representation differs from its class kind",
            ));
        }
        Ok((selected, object.dynamic_property_definitions().len() != 0))
    };
    let value_section = |has_dynamic, is_live| {
        if with_values && is_live && has_dynamic {
            return Err(unavailable(
                "dynamic-property presentation remains unavailable",
            ));
        }
        Ok(())
    };
    match receiver {
        Value::Object(object) => {
            let (selected, has_dynamic) = check(object, false)?;
            value_section(has_dynamic, true)?;
            Ok((selected, false))
        }
        Value::HandleObject(handle) if handle.class_name != runmat_types::standard::HTML_VIEWER => {
            // Liveness alone cannot distinguish deletion from an invalid
            // receiver representation. Confirm the exact issued class even
            // when the ordinary handle validity check returns false.
            let (selected, has_dynamic) =
                runmat_gc::gc_with_value(&handle.target, |target| match target {
                    Value::Object(object)
                        if object.class_name() == handle.class_name.as_identity() =>
                    {
                        check(object, true)
                    }
                    _ => Err(unavailable(
                        "handle target is not its selected class object",
                    )),
                })
                .map_err(|_| unavailable("selected handle target is unavailable"))??;
            let deleted = !crate::is_handle_valid(handle);
            value_section(has_dynamic, !deleted)?;
            Ok((selected, deleted))
        }
        Value::HandleObject(_) => Err(unavailable("handle uses its own host presentation")),
        _ => Err(unavailable(
            "this property-section owner requires a scalar object",
        )),
    }
}

mod report;
mod tests;

fn unavailable(detail: &'static str) -> RuntimeError {
    crate::build_runtime_error(detail)
        .with_builtin("details")
        .with_identifier("RunMat:details:DisplayUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

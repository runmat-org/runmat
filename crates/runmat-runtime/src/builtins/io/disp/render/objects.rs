//! Test-gated default property section for an exact issued scalar receiver.

use super::{append_member_lines, Value};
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
) -> Result<impl std::future::Future<Output = Result<Vec<String>, RuntimeError>>, RuntimeError> {
    require_unbounded_workspace(
        Some(runtime),
        "details",
        "object property rendering requires an unbounded workspace",
    )?;
    let scope = runtime.prepare_poll_scope()?;
    let receiver = RootedValue::in_context(value, runtime)?;
    Ok(scope.construct_result_unboxed(move |runtime| async move {
        property_section(&runtime, receiver).await
    }))
}

async fn property_section(
    runtime: &RuntimeContext,
    receiver: RootedValue,
) -> Result<Vec<String>, RuntimeError> {
    require_unbounded_workspace(
        Some(runtime),
        "details",
        "object property rendering requires an unbounded workspace",
    )?;
    let Value::Object(object) = receiver.value() else {
        return Err(unavailable(
            "this property-section owner requires a scalar value object",
        ));
    };
    let selected = crate::class_registry::checked_receiver_projection(object)?
        .ok_or_else(|| unavailable("object has no issuing declaration receipt"))?;
    if selected.declarations().is_handle_class()
        || object.dynamic_property_definitions().next().is_some()
    {
        return Err(unavailable(
            "handle and dynamic-property presentation remains unavailable",
        ));
    }
    let layout = selected.display_layout()?;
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
    let mut lines = Vec::new();
    for (_, name, _) in properties {
        let field = crate::call::argument_text::copy_parts(&[name.display_name()], Some(runtime))?;
        let value = crate::object::resolve::read_default_member_sequence_text_with_optional_access(
            Some(runtime),
            receiver.value().clone(),
            field,
            false,
            None,
            None,
        )
        .await?
        .try_into_single()?;
        // A getter may suspend, replace a same-named registry class, or revoke
        // authority. Recheck the actual receiver, never the current class name.
        crate::class_registry::checked_receiver_projection(object)?;
        require_unbounded_workspace(
            Some(runtime),
            "details",
            "allocation policy changed during property rendering",
        )?;
        append_member_lines(&mut lines, name.display_name(), value.value());
    }
    Ok(lines)
}

mod tests;

fn unavailable(detail: &'static str) -> RuntimeError {
    crate::build_runtime_error(detail)
        .with_builtin("details")
        .with_identifier("RunMat:details:DisplayUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

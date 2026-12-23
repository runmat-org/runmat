use runmat_value::Value;

use super::{base_workspace_error_to_runtime, BaseWorkspaceOwner, WorkspaceDelta};
use crate::workspace::session::SessionVariableAuthority;
use crate::workspace::GlobalBindingTarget;
use crate::RuntimeError;

/// Resolve a name in the logical base workspace without merging its two value
/// owners. A bound global reads from the exact session-variable authority;
/// every other name reads from canonical base storage.
pub fn lookup_logical_base_value(
    owner: &BaseWorkspaceOwner,
    session_variables: &SessionVariableAuthority,
    name: &str,
) -> Result<Option<Value>, RuntimeError> {
    if let Some(target) = owner
        .global_target(name)
        .map_err(base_workspace_error_to_runtime)?
    {
        return match target {
            GlobalBindingTarget::Named(target_name) => {
                session_variables.global_value(target_name.as_str())
            }
            GlobalBindingTarget::LegacySlot(slot) => session_variables.global_slot(slot),
        };
    }
    owner.lookup(name).map_err(base_workspace_error_to_runtime)
}

/// Assign through the logical base workspace while preserving namespace
/// identity. Bound globals remain owned by the session-variable store; local
/// values are committed through the revisioned base-workspace owner.
pub fn assign_logical_base_value(
    owner: &BaseWorkspaceOwner,
    session_variables: &SessionVariableAuthority,
    name: &str,
    value: Value,
) -> Result<(), RuntimeError> {
    crate::execution::validate_storable_value(&value)?;
    if let Some(target) = owner
        .global_target(name)
        .map_err(base_workspace_error_to_runtime)?
    {
        return match target {
            GlobalBindingTarget::Named(target_name) => {
                session_variables.store_global(target_name.as_str(), value)
            }
            GlobalBindingTarget::LegacySlot(slot) => {
                session_variables.store_global_slot(slot, value)
            }
        };
    }
    let mut delta = WorkspaceDelta::new();
    delta
        .assign(name, value)
        .map_err(base_workspace_error_to_runtime)?;
    owner
        .apply(delta)
        .map(|_| ())
        .map_err(base_workspace_error_to_runtime)
}

/// Context-bearing logical base assignment used by production callback
/// boundaries. Local values enter through the same admitted projection owner
/// as executor writes; bound globals remain in the session-variable owner.
pub fn assign_logical_base_value_with_context(
    owner: &BaseWorkspaceOwner,
    session_variables: &SessionVariableAuthority,
    context: &crate::context::RuntimeContext,
    name: &str,
    value: Value,
) -> Result<(), RuntimeError> {
    crate::execution::validate_storable_value(&value)?;
    if let Some(target) = owner
        .global_target(name)
        .map_err(base_workspace_error_to_runtime)?
    {
        return match target {
            GlobalBindingTarget::Named(target_name) => {
                session_variables.store_global_with_context(context, target_name.as_str(), value)
            }
            GlobalBindingTarget::LegacySlot(slot) => {
                session_variables.store_global_slot_with_context(context, slot, value)
            }
        };
    }
    let service = super::BaseWorkspaceProjectionService::new_for_context(
        owner
            .begin_projection()
            .map_err(base_workspace_error_to_runtime)?,
        context,
    );
    crate::context::RuntimeWorkspaceService::assign_with_context(&service, context, name, value)?;
    service.publish_with_context(context).map(|_| ())
}

/// Borrowed counterpart used by call boundaries whose arguments remain owned
/// by the caller. Every finite owner is prepared before any Value alias is
/// formed; explicit unbounded execution retains the legacy clone policy.
pub fn assign_logical_base_value_ref_with_context(
    owner: &BaseWorkspaceOwner,
    session_variables: &SessionVariableAuthority,
    context: &crate::context::RuntimeContext,
    name: &str,
    value: &Value,
) -> Result<(), RuntimeError> {
    crate::execution::validate_storable_value(value)?;
    if let Some(target) = owner
        .global_target(name)
        .map_err(base_workspace_error_to_runtime)?
    {
        return match target {
            GlobalBindingTarget::Named(target_name) => session_variables
                .store_global_ref_with_context(context, target_name.as_str(), value),
            GlobalBindingTarget::LegacySlot(slot) => {
                session_variables.store_global_slot_ref_with_context(context, slot, value)
            }
        };
    }
    let service = super::BaseWorkspaceProjectionService::new_for_context(
        owner
            .begin_projection()
            .map_err(base_workspace_error_to_runtime)?,
        context,
    );
    crate::context::RuntimeWorkspaceService::assign_ref_with_context(
        &service, context, name, value,
    )?;
    service.publish_with_context(context).map(|_| ())
}

#[cfg(test)]
mod tests;

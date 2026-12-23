use std::rc::Rc;

use super::*;
use crate::context::RuntimeContext;
use crate::execution::RuntimeExecutionService;

fn runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
}

#[test]
fn logical_access_preserves_separate_local_and_global_value_owners() {
    let owner = BaseWorkspaceOwner::new();
    let runtime = runtime();
    let variables = runtime.session_variable_authority();

    assign_logical_base_value(&owner, &variables, "local", Value::Num(1.0)).unwrap();
    let mut binding = WorkspaceDelta::new();
    binding.bind_global("global");
    owner.apply(binding).unwrap();
    variables
        .store_global_with_context(&runtime, "global", Value::Num(2.0))
        .unwrap();

    assert_eq!(
        lookup_logical_base_value(&owner, &variables, "local").unwrap(),
        Some(Value::Num(1.0))
    );
    assert_eq!(
        lookup_logical_base_value(&owner, &variables, "global").unwrap(),
        Some(Value::Num(2.0))
    );
    assign_logical_base_value_with_context(&owner, &variables, &runtime, "global", Value::Num(3.0))
        .unwrap();
    assert_eq!(
        variables.global_value("global").unwrap(),
        Some(Value::Num(3.0))
    );
    assert_eq!(owner.lookup("global").unwrap(), None);
}

#[test]
fn logical_access_uses_the_explicit_session_authority() {
    let owner = BaseWorkspaceOwner::new();
    let mut binding = WorkspaceDelta::new();
    binding.bind_global("shared_name");
    owner.apply(binding).unwrap();
    let first_runtime = runtime();
    let second_runtime = runtime();
    let first = first_runtime.session_variable_authority();
    let second = second_runtime.session_variable_authority();
    first
        .store_global_with_context(&first_runtime, "shared_name", Value::Num(1.0))
        .unwrap();
    second
        .store_global_with_context(&second_runtime, "shared_name", Value::Num(2.0))
        .unwrap();

    // A callback may run while another runtime is active. Its explicit
    // authority must determine both the destination and admission owner.
    futures::executor::block_on(second_runtime.scope(async {
        assign_logical_base_value_with_context(
            &owner,
            &first,
            &first_runtime,
            "shared_name",
            Value::Num(3.0),
        )
        .unwrap();
    }));

    assert_eq!(
        lookup_logical_base_value(&owner, &first, "shared_name").unwrap(),
        Some(Value::Num(3.0))
    );
    assert_eq!(
        lookup_logical_base_value(&owner, &second, "shared_name").unwrap(),
        Some(Value::Num(2.0))
    );
}

#[test]
fn retargeted_name_and_slot_bindings_use_the_exact_session_destination() {
    let owner = BaseWorkspaceOwner::new();
    let runtime = runtime();
    let variables = runtime.session_variable_authority();
    variables
        .store_global_with_context(&runtime, "h", Value::Num(1.0))
        .unwrap();
    variables
        .store_global_with_context(&runtime, "j", Value::Num(2.0))
        .unwrap();
    variables
        .store_global_with_context(&runtime, "var_4", Value::Num(9.0))
        .unwrap();
    variables
        .store_global_slot_with_context(&runtime, 4, Value::Num(3.0))
        .unwrap();

    for (target, expected) in [
        (
            GlobalBindingTarget::Named(crate::workspace::WorkspaceName::unbounded("h")),
            1.0,
        ),
        (
            GlobalBindingTarget::Named(crate::workspace::WorkspaceName::unbounded("j")),
            2.0,
        ),
        (GlobalBindingTarget::LegacySlot(4), 3.0),
    ] {
        let mut delta = WorkspaceDelta::new();
        delta.bind_global_target("g", target.clone());
        owner.apply(delta).unwrap();
        assert_eq!(owner.global_target("g").unwrap(), Some(target));
        assert_eq!(
            lookup_logical_base_value(&owner, &variables, "g").unwrap(),
            Some(Value::Num(expected))
        );
    }
    assign_logical_base_value_with_context(&owner, &variables, &runtime, "g", Value::Num(4.0))
        .unwrap();
    assert_eq!(variables.global_slot(4).unwrap(), Some(Value::Num(4.0)));
    assert_eq!(
        variables.global_value("var_4").unwrap(),
        Some(Value::Num(9.0))
    );
}

#[test]
fn closed_base_authority_rejects_bound_global_access_before_side_effects() {
    let owner = BaseWorkspaceOwner::new();
    let runtime = runtime();
    let variables = runtime.session_variable_authority();
    let mut binding = WorkspaceDelta::new();
    binding.bind_global("global");
    owner.apply(binding).unwrap();
    variables
        .store_global_with_context(&runtime, "global", Value::Num(4.0))
        .unwrap();
    owner.close().unwrap();

    let read = lookup_logical_base_value(&owner, &variables, "global").unwrap_err();
    assert_eq!(read.identifier(), Some("RunMat:Workspace:Closed"));
    let write = assign_logical_base_value_with_context(
        &owner,
        &variables,
        &runtime,
        "global",
        Value::Num(5.0),
    )
    .unwrap_err();
    assert_eq!(write.identifier(), Some("RunMat:Workspace:Closed"));
    assert_eq!(
        variables.global_value("global").unwrap(),
        Some(Value::Num(4.0))
    );
}

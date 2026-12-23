use super::*;
use crate::execution::RuntimeExecutionService;
use crate::workspace::{WorkspaceDelta, WorkspaceName};
use std::rc::Rc;

#[test]
fn capture_retains_exact_named_and_slot_targets_across_later_writes() {
    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let base = BaseWorkspaceOwner::new();
    let session = context.session_variable_authority();
    let tensor = runmat_value::Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap();
    let payload = tensor.as_f64_slice().unwrap().as_ptr();
    session
        .store_global_with_context(&context, "target", Value::Tensor(tensor))
        .unwrap();
    session
        .store_global_slot_with_context(&context, 7, Value::Num(7.0))
        .unwrap();
    let mut delta = WorkspaceDelta::new();
    delta.assign("local", Value::Num(1.0)).unwrap();
    delta.bind_global_target(
        "alias",
        GlobalBindingTarget::Named(WorkspaceName::unbounded("target")),
    );
    delta.bind_global_target("slot", GlobalBindingTarget::LegacySlot(7));
    base.apply(delta).unwrap();

    let captured = LogicalWorkspaceGeneration::capture(&context, &base, &session).unwrap();
    let captured_revision = captured.global_revision();
    let Value::Tensor(captured_tensor) = captured.get("alias").unwrap() else {
        panic!("named alias lost its target class");
    };
    assert_eq!(captured_tensor.as_f64_slice().unwrap().as_ptr(), payload);
    assert_eq!(captured.get("slot"), Some(&Value::Num(7.0)));
    assert_eq!(
        captured.iter().map(|(name, _)| name).collect::<Vec<_>>(),
        vec!["alias", "local", "slot"]
    );

    session
        .store_global_with_context(&context, "target", Value::Num(9.0))
        .unwrap();
    session
        .store_global_slot_with_context(&context, 7, Value::Num(8.0))
        .unwrap();
    base.apply({
        let mut next = WorkspaceDelta::new();
        next.assign("local", Value::Num(2.0)).unwrap();
        next
    })
    .unwrap();
    assert_ne!(session.global_revision().unwrap(), captured_revision);
    assert_eq!(captured.get("local"), Some(&Value::Num(1.0)));
    assert_eq!(captured.get("slot"), Some(&Value::Num(7.0)));
    let Value::Tensor(retained) = captured.get("alias").unwrap() else {
        panic!("later session write changed a captured alias");
    };
    assert_eq!(retained.as_f64_slice().unwrap().as_ptr(), payload);
}

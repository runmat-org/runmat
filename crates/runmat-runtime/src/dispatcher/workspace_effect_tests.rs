use super::*;
use runmat_value::{HandleRef, Value};

fn runtime_with_workspace(workspace: Rc<dyn RuntimeWorkspaceService>) -> RuntimeContext {
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let ports = runtime.service_ports().clone().with_workspace(workspace);
    runtime.with_service_ports(ports)
}

#[test]
fn successful_call_reports_exact_retained_workspace_revocation() {
    let owner = crate::workspace::BaseWorkspaceOwner::new();
    let service: Rc<dyn RuntimeWorkspaceService> =
        Rc::new(crate::workspace::BaseWorkspaceService::new(owner.clone()));
    let runtime = runtime_with_workspace(service);
    let fence = PostCallWorkspaceEffectFence::capture(Some(&runtime));
    owner.close().unwrap();

    let error = fence.finish(Ok(Value::Bool(false))).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:Workspace:Closed"));
}

#[test]
fn failed_call_keeps_its_original_cause_after_workspace_revocation() {
    let owner = crate::workspace::BaseWorkspaceOwner::new();
    let service: Rc<dyn RuntimeWorkspaceService> =
        Rc::new(crate::workspace::BaseWorkspaceService::new(owner.clone()));
    let runtime = runtime_with_workspace(service);
    let fence = PostCallWorkspaceEffectFence::capture(Some(&runtime));
    owner.close().unwrap();
    let original =
        crate::runtime_error::semantic_error("RunMat:PostCallFixture", "original call failure");

    let error = fence.finish(Err(original)).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:PostCallFixture"));
}

#[test]
fn authority_free_call_has_no_workspace_side_effect() {
    let result = PostCallWorkspaceEffectFence::capture(None)
        .finish(Ok(Value::Num(7.0)))
        .unwrap();
    assert_eq!(result, Value::Num(7.0));
}

#[test]
fn optional_dispatch_miss_does_not_checkpoint_workspace() {
    let owner = crate::workspace::BaseWorkspaceOwner::new();
    let service: Rc<dyn RuntimeWorkspaceService> =
        Rc::new(crate::workspace::BaseWorkspaceService::new(owner.clone()));
    let runtime = runtime_with_workspace(service);
    owner.close().unwrap();

    let result = PostCallWorkspaceEffectFence::capture(Some(&runtime))
        .finish_optional(Ok(None))
        .unwrap();
    assert_eq!(result, None);
}

#[test]
fn empty_selected_sequence_still_checks_workspace_authority() {
    let owner = crate::workspace::BaseWorkspaceOwner::new();
    let service: Rc<dyn RuntimeWorkspaceService> =
        Rc::new(crate::workspace::BaseWorkspaceService::new(owner.clone()));
    let runtime = runtime_with_workspace(service);
    owner.close().unwrap();

    let error = PostCallWorkspaceEffectFence::capture(Some(&runtime))
        .finish_sequence(Ok(ValueSequence::empty()))
        .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:Workspace:Closed"));
    assert!(PostCallWorkspaceEffectFence::capture(Some(&runtime))
        .finish_optional_sequence(Ok(None))
        .unwrap()
        .is_none());
}

#[test]
fn failed_sequence_keeps_original_error_after_workspace_revocation() {
    let owner = crate::workspace::BaseWorkspaceOwner::new();
    let service: Rc<dyn RuntimeWorkspaceService> =
        Rc::new(crate::workspace::BaseWorkspaceService::new(owner.clone()));
    let runtime = runtime_with_workspace(service);
    owner.close().unwrap();
    let original =
        crate::runtime_error::semantic_error("RunMat:PostCallFixture", "original call failure");

    let (result, outcome) = PostCallWorkspaceEffectFence::capture(Some(&runtime))
        .finish_sequence_observed(Err(original));
    let error = result.unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:PostCallFixture"));
    assert_eq!(outcome, PostCallObservationOutcome::Unattributable);
}

struct CollectingWorkspace {
    initial_roots: std::cell::RefCell<Option<Vec<runmat_gc::ExplicitRoot>>>,
    retained_during_checkpoint: std::cell::Cell<bool>,
    expected_context: std::cell::Cell<Option<crate::context::RuntimeContextLocalId>>,
    handles: Vec<runmat_gc::GcHandle>,
}

impl RuntimeWorkspaceService for CollectingWorkspace {
    fn ensure_effect_authority_with_context(
        &self,
        context: &RuntimeContext,
    ) -> Result<(), RuntimeError> {
        assert_eq!(self.expected_context.get(), Some(context.local_identity()));
        self.ensure_effect_authority()
    }

    fn lookup(&self, _name: &str) -> Option<Value> {
        None
    }

    fn snapshot(&self) -> Vec<(String, Value)> {
        Vec::new()
    }

    fn global_names(&self) -> Vec<String> {
        Vec::new()
    }

    fn ensure_effect_authority(&self) -> Result<(), RuntimeError> {
        for root in self
            .initial_roots
            .borrow_mut()
            .take()
            .expect("one checkpoint")
        {
            root.unroot().expect("release fixture root");
        }
        runmat_gc::gc_collect_major().expect("collect during checkpoint");
        self.retained_during_checkpoint.set(
            self.handles
                .iter()
                .all(|handle| runmat_gc::gc_clone_value(handle).is_ok()),
        );
        Ok(())
    }

    fn assign(&self, _name: &str, _value: Value) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn clear(&self) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn remove(&self, _name: &str) -> Result<(), RuntimeError> {
        Ok(())
    }
}

#[test]
fn every_sequence_output_remains_rooted_during_workspace_reconciliation() {
    runmat_gc::gc_test_context(|| {
        let initial = runmat_gc::gc_allocate_rooted(Value::String("retained".into()))
            .expect("allocate fixture value");
        let handle = initial.handle();
        let second = runmat_gc::gc_allocate_rooted(Value::String("second retained".into()))
            .expect("allocate second fixture value");
        let second_handle = second.handle();
        let service = Rc::new(CollectingWorkspace {
            initial_roots: std::cell::RefCell::new(Some(vec![initial, second])),
            retained_during_checkpoint: std::cell::Cell::new(false),
            expected_context: std::cell::Cell::new(None),
            handles: vec![handle, second_handle],
        });
        let runtime = runtime_with_workspace(service.clone());
        service.expected_context.set(Some(runtime.local_identity()));
        let result = ValueSequence::comma_separated(vec![
            Value::HandleObject(HandleRef {
                class_name: "PostCallFenceFixture".into(),
                target: handle,
                valid: true,
            }),
            Value::HandleObject(HandleRef {
                class_name: "PostCallFenceFixture".into(),
                target: second_handle,
                valid: true,
            }),
        ])
        .expect("checked output sequence");

        let returned = PostCallWorkspaceEffectFence::capture(Some(&runtime))
            .finish_sequence(Ok(result))
            .expect("checkpoint succeeds");
        assert!(service.retained_during_checkpoint.get());
        assert_eq!(
            returned.kind(),
            runmat_value::ValueSequenceKind::CommaSeparated
        );
        assert_eq!(returned.len(), 2);
        assert!(returned
            .iter()
            .all(|value| matches!(value, Value::HandleObject(_))));
    });
}

use super::*;
use runmat_runtime::source_context::lease_source_context_in_context;
use runmat_runtime::workspace::BaseWorkspaceOwner;

const SOURCE: &str =
    "created = 42;\nfunction value = prepared_helper(input)\nvalue = input + 1;\nend\n";

fn compile(lease: &RuntimeSourceLease, registry: &FunctionRegistry) -> DynamicEvalCompileProduct {
    runmat_vm::compile_dynamic_workspace_eval_product(
        "eval",
        SOURCE,
        &std::collections::HashMap::new(),
        registry,
        Some(lease.source_ref()),
        0,
    )
    .expect("compile the single issued script source")
    .expect("nonempty selected product")
}

#[test]
fn immutable_dynamic_preparation_preserves_exact_caller_generation() {
    runmat_gc::gc_test_context(|| {
        let runtime = RuntimeContext::new(Rc::new(
            runmat_runtime::execution::RuntimeExecutionService::new(),
        ));
        let workspace = BaseWorkspaceOwner::new();
        let evaluator = SessionSourceEvaluator::new(workspace.clone(), runtime.local_identity());
        let generation = evaluator.current_generation();
        let registry = generation.registry().unwrap();
        let workspace_revision = workspace.revision().unwrap();
        let lease = lease_source_context_in_context(&runtime, "prepared.m", None, SOURCE).unwrap();
        let admission = CoreDynamicEvalAdmission::new(Rc::downgrade(&evaluator), None, None, None);
        let prepared = admission
            .prepare_product(
                &runtime,
                &lease,
                SOURCE,
                None,
                compile(&lease, &registry),
                &registry,
            )
            .unwrap();
        let selected = runmat_vm::admit_executable_unit(&prepared.canonical_v3).unwrap();
        assert_eq!(
            selected.envelope().manifest.identity.entrypoint_kind,
            runmat_execution::ExecutableEntrypointKind::Script
        );
        assert!(prepared
            .primary
            .source_owner()
            .same_issuance(&prepared.source_owner));
        assert!(Rc::ptr_eq(&generation, &evaluator.current_generation()));
        assert!(Rc::ptr_eq(&registry, &generation.registry().unwrap()));
        assert!(registry.resolve_name("prepared_helper").is_none());
        assert_eq!(workspace.revision().unwrap(), workspace_revision);
        assert!(workspace.snapshot().unwrap().get("created").is_none());
        assert!(runtime.selected_graph_program().is_none());
        drop(prepared);
        assert!(Rc::ptr_eq(&generation, &evaluator.current_generation()));
        assert!(Rc::ptr_eq(&registry, &generation.registry().unwrap()));
        assert_eq!(workspace.revision().unwrap(), workspace_revision);
    });
}

#[test]
fn prepared_dynamic_publication_keeps_existing_provisional_rollback() {
    runmat_gc::gc_test_context(|| {
        let runtime = RuntimeContext::new(Rc::new(
            runmat_runtime::execution::RuntimeExecutionService::new(),
        ));
        let workspace = BaseWorkspaceOwner::new();
        let evaluator = SessionSourceEvaluator::new(workspace.clone(), runtime.local_identity());
        let generation = evaluator.current_generation();
        let registry = generation.registry().unwrap();
        let workspace_revision = workspace.revision().unwrap();
        let lease = lease_source_context_in_context(&runtime, "prepared.m", None, SOURCE).unwrap();
        let admission = CoreDynamicEvalAdmission::new(Rc::downgrade(&evaluator), None, None, None);
        let admitted = admission
            .admit(
                &runtime,
                &lease,
                SOURCE,
                None,
                compile(&lease, &registry),
                &registry,
            )
            .unwrap();
        let provisional = evaluator.current_generation();
        assert!(!Rc::ptr_eq(&generation, &provisional));
        assert!(admitted.runtime.selected_graph_program().is_some());
        // Publication admits code; it must not execute script assignments.
        assert!(workspace.snapshot().unwrap().get("created").is_none());
        drop(admitted);
        assert!(Rc::ptr_eq(&generation, &evaluator.current_generation()));
        // Rollback can replace the registry backing while retaining exact code
        // for escaped handles. It restores the original named generation and
        // invalidates deferred work that captured the failed generation.
        assert!(generation
            .registry()
            .unwrap()
            .resolve_name("prepared_helper")
            .is_none());
        let error = provisional
            .registry()
            .err()
            .expect("the provisional generation must be invalid");
        assert_eq!(
            error.identifier(),
            Some("RunMat:SourceEvaluation:GenerationInvalidated")
        );
        assert_eq!(workspace.revision().unwrap(), workspace_revision);
        assert!(workspace.snapshot().unwrap().get("created").is_none());
    });
}

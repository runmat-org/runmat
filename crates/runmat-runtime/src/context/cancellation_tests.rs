use std::rc::Rc;

use runmat_execution::cancellation::CancellationSource;
use runmat_execution::CancellationReason;

use super::{RuntimeContext, RuntimeServicePorts, RuntimeStartupMode};
use crate::execution::RuntimeExecutionService;

#[test]
fn retained_callback_uses_same_session_caller_environment_and_debug_ancestry() {
    let captured = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    captured
        .install_environment_snapshot(vec![("CALL_ENV".into(), "registration".into())])
        .unwrap();
    let caller_environment =
        runmat_execution::EnvironmentSnapshot::new(vec![("CALL_ENV".into(), "invocation".into())])
            .unwrap();
    let caller = captured
        .clone()
        .with_invocation_environment(&caller_environment)
        .unwrap()
        .with_debug_frame(crate::debug_context::DebugFrame {
            function: "caller".into(),
            source_id: None,
            span: None,
        });
    let projected = captured
        .clone()
        .try_with_inherited_callback_invocation_authority_from(&caller)
        .unwrap()
        .with_debug_frame(crate::debug_context::DebugFrame {
            function: "callback".into(),
            source_id: None,
            span: None,
        });
    {
        let _scope = projected.enter();
        assert_eq!(
            crate::builtins::common::env::var("CALL_ENV").unwrap(),
            "invocation"
        );
        assert_eq!(
            crate::debug_context::current_frames()
                .iter()
                .map(|frame| frame.function.as_str())
                .collect::<Vec<_>>(),
            ["callback", "caller"]
        );
    }
    {
        let _scope = captured.enter();
        assert_eq!(
            crate::builtins::common::env::var("CALL_ENV").unwrap(),
            "registration"
        );
        assert!(crate::debug_context::current_frames().is_empty());
    }
    let foreign = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    assert!(captured
        .try_with_inherited_callback_invocation_authority_from(&foreign)
        .is_none());
}

#[test]
fn fresh_contexts_register_network_property_protocols_without_construction() {
    let first = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let second = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    assert_ne!(first.local_identity(), second.local_identity());
    for context in [first, second] {
        let _guard = context.enter();
        for identity in [
            runmat_types::standard::DL_NETWORK,
            runmat_types::standard::SERIES_NETWORK,
            runmat_types::standard::DAG_NETWORK,
        ] {
            let (learnables, owner) = crate::class_registry::lookup_property(
                &identity.owned(),
                &runmat_types::MemberName::from("Learnables"),
            )
            .expect("fresh context registers dependent Learnables dispatch");
            assert_eq!(owner, identity.owned());
            assert!(learnables.is_dependent);
            assert_eq!(learnables.set_access, runmat_types::MemberAccess::Public);
            let (layers, _) = crate::class_registry::lookup_property(
                &identity.owned(),
                &runmat_types::MemberName::from("Layers"),
            )
            .expect("fresh context registers canonical Layers access");
            assert_eq!(layers.set_access, runmat_types::MemberAccess::Private);
        }
    }
}

#[test]
fn rebinding_invocation_does_not_change_cached_context_generation() {
    let old = CancellationSource::new();
    let context =
        RuntimeContext::with_cancellation(Rc::new(RuntimeExecutionService::new()), old.token());
    let cached = context.clone();
    let fresh = CancellationSource::new();
    let rebound = context.with_cancellation_token(fresh.token());
    assert_eq!(cached.local_identity(), rebound.local_identity());
    old.cancel(CancellationReason::User);
    assert!(cached.is_cancelled());
    assert!(!rebound.is_cancelled());
    fresh.cancel(CancellationReason::Deadline);
    assert_eq!(
        cached.cancellation().reason(),
        Some(CancellationReason::User)
    );
    assert_eq!(
        rebound.cancellation().reason(),
        Some(CancellationReason::Deadline)
    );
}

#[test]
fn cancellation_scopes_restore_parent_and_retire_without_resetting_invocations() {
    let parent = CancellationSource::new();
    let context =
        RuntimeContext::with_cancellation(Rc::new(RuntimeExecutionService::new()), parent.token());
    let outer = CancellationSource::new();
    let scope = context.scoped_cancellation_token(outer.token());
    let retained = context.clone().with_pinned_cancellation();
    let inner = CancellationSource::new();
    let nested = context.scoped_cancellation_token(inner.token());
    inner.cancel(CancellationReason::Deadline);
    assert_eq!(
        context.cancellation().stop_reason(),
        Some(CancellationReason::Deadline)
    );
    drop(nested);
    assert!(!context.is_cancelled());
    outer.cancel(CancellationReason::User);
    assert_eq!(
        context.cancellation().stop_reason(),
        Some(CancellationReason::User)
    );
    let successor = CancellationSource::new();
    scope.retire_to(successor.token());
    assert!(!context.is_cancelled());
    assert_eq!(
        retained.cancellation().stop_reason(),
        Some(CancellationReason::User)
    );
    let restored = context.scoped_cancellation_token(parent.token());
    parent.cancel(CancellationReason::Shutdown);
    assert_eq!(
        context.cancellation().stop_reason(),
        Some(CancellationReason::Shutdown)
    );
    drop(restored);
    assert!(!context.is_cancelled());
}

#[cfg(feature = "plot-core")]
#[test]
fn background_selection_keeps_original_policy_cancellation_and_weak_session() {
    use super::{
        NumericalThreadLimit, RuntimeGraphicsCallbackQueue, RuntimeLanguageMode,
        RuntimeLanguagePolicy,
    };
    use crate::user_functions::{self, BoundFunctionInvoker, FunctionInvoker};
    use std::num::NonZeroUsize;

    let cancellation = CancellationSource::new();
    let original = RuntimeContext::with_cancellation(
        Rc::new(RuntimeExecutionService::new()),
        cancellation.token(),
    )
    .with_dense_evd_thread_limit(NumericalThreadLimit::new(4).unwrap())
    .with_language_policy(RuntimeLanguagePolicy {
        language_mode: RuntimeLanguageMode::Strict,
        extensions_enabled: false,
        top_level_await_enabled: false,
        dynamic_eval_enabled: false,
    });
    let state = Rc::downgrade(original.state());
    let execution = Rc::downgrade(original.execution());
    let session_bound: Rc<BoundFunctionInvoker> = Rc::new(|_, _, _, _, _| unreachable!());
    let session_semantic: Rc<FunctionInvoker> = Rc::new(|_, _, _, _| unreachable!());
    original.set_bound_function_invoker(Some(session_bound.clone()));
    original.state().call.borrow_mut().semantic_invoker = Some(session_semantic.clone());
    let selected = {
        let _parent = original.enter();
        let vm_bound: Rc<BoundFunctionInvoker> = Rc::new(|_, _, _, _, _| unreachable!());
        let vm_semantic: Rc<FunctionInvoker> = Rc::new(|_, _, _, _| unreachable!());
        let _bound =
            user_functions::install_local_bound_function_invoker(vm_bound.clone()).unwrap();
        let _semantic =
            user_functions::install_local_semantic_function_invoker(vm_semantic.clone()).unwrap();
        assert!(Rc::ptr_eq(
            &user_functions::current_bound_function_invoker().unwrap(),
            &vm_bound,
        ));
        assert!(Rc::ptr_eq(
            &user_functions::current_semantic_function_invoker().unwrap(),
            &vm_semantic,
        ));
        original.capture_background_callback(false).unwrap()
    };
    let masked = {
        let _parent = original.enter();
        let _mask = user_functions::clear_semantic_function_invoker().unwrap();
        original.capture_background_callback(false).unwrap()
    };
    let restricted = original
        .clone()
        .without_session_source_lookup()
        .capture_background_callback(false)
        .unwrap();
    let queue = RuntimeGraphicsCallbackQueue::new_for_selected(
        &original,
        NonZeroUsize::new(1).unwrap(),
        NonZeroUsize::new(1).unwrap(),
    );
    let fresh = CancellationSource::new();
    let attachment = original
        .clone()
        .with_dense_evd_thread_limit(NumericalThreadLimit::new(2).unwrap())
        .with_cancellation_token(fresh.token())
        .with_language_policy(RuntimeLanguagePolicy {
            language_mode: RuntimeLanguageMode::RunMat,
            extensions_enabled: true,
            top_level_await_enabled: true,
            dynamic_eval_enabled: true,
        })
        .with_service_ports(
            RuntimeServicePorts::default().with_graphics_callback_queue(queue.downgrade()),
        );
    let restored = selected(&attachment).unwrap();
    // Later session changes cannot replace the callable entry points that
    // were available when the callback was selected.
    original.set_bound_function_invoker(None);
    original.state().call.borrow_mut().semantic_invoker = None;
    {
        let _callback = restored.enter();
        assert!(Rc::ptr_eq(
            &user_functions::current_bound_function_invoker().unwrap(),
            &session_bound,
        ));
        assert!(Rc::ptr_eq(
            &user_functions::current_semantic_function_invoker().unwrap(),
            &session_semantic,
        ));
    }
    {
        let masked = masked(&attachment).unwrap();
        let _callback = masked.enter();
        assert!(user_functions::current_semantic_function_invoker().is_none());
    }
    assert_eq!(
        restored.dense_evd_thread_limit(),
        NumericalThreadLimit::new(4)
    );
    assert_eq!(restored.language_mode(), RuntimeLanguageMode::Strict);
    assert!(!restored.runmat_extensions_enabled());
    assert!(!restored.top_level_await_enabled());
    assert!(!restored.dynamic_eval_enabled());
    assert!(restored.session_source_lookup_allowed());
    assert!(attachment.session_source_lookup_allowed());
    assert!(!restricted(&attachment)
        .unwrap()
        .session_source_lookup_allowed());
    assert!(restored
        .service_ports()
        .graphics_callback_queue()
        .unwrap()
        .points_to(&queue));
    let different_executor = attachment
        .clone()
        .with_execution(Rc::new(RuntimeExecutionService::new()));
    assert!(selected(&different_executor).is_err());
    let foreign = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    assert!(selected(&foreign).is_err());
    cancellation.cancel(CancellationReason::User);
    assert!(
        selected(&attachment).is_err(),
        "later cancellation cannot replace the original token"
    );
    assert!(!attachment.is_cancelled());
    drop((restored, different_executor, attachment, original));
    assert!(
        state.upgrade().is_none(),
        "the retained selection must not own session state"
    );
    assert!(
        execution.upgrade().is_none(),
        "the retained selection must not own the executor"
    );
}

#[test]
fn scoped_interrupt_changes_active_clone_family_and_restores_original() {
    let original = CancellationSource::new();
    let override_source = CancellationSource::new();
    let context = RuntimeContext::with_cancellation(
        Rc::new(RuntimeExecutionService::new()),
        original.token(),
    );
    let clone = context.clone();
    let _active = context.enter();
    {
        let _scope = crate::interrupt::replace_interrupt(Some(override_source.token()));
        override_source.cancel(CancellationReason::User);
        assert!(clone.is_cancelled());
        assert!(crate::interrupt::is_cancelled());
    }
    assert!(!clone.is_cancelled());
    original.cancel(CancellationReason::Shutdown);
    assert!(crate::interrupt::is_cancelled());
}

#[test]
fn parallel_child_retains_origin_token_across_parent_rebinding_and_scoped_override() {
    let source = CancellationSource::new();
    let context =
        RuntimeContext::with_cancellation(Rc::new(RuntimeExecutionService::new()), source.token());
    let child = context
        .fork_parallel_lab(RuntimeServicePorts::default())
        .expect("idle session fork");
    let override_source = CancellationSource::new();
    let _active = context.enter();
    {
        let _scope = crate::interrupt::replace_interrupt(Some(override_source.token()));
        override_source.cancel(CancellationReason::User);
        assert!(context.is_cancelled());
        assert!(!child.is_cancelled());
    }
    source.cancel(CancellationReason::ParentScope);
    assert!(context.is_cancelled());
    assert!(child.is_cancelled());
}

#[test]
fn script_worker_fork_isolates_mutable_owners_without_increasing_numerical_or_local_authority() {
    use crate::context::{NonCapturingPortableHost, NumericalThreadLimit};
    use crate::workspace::{BaseWorkspaceOwner, BaseWorkspaceService};
    struct CallerAnalyzer;
    impl super::RuntimeSourceAnalyzer for CallerAnalyzer {
        fn analyze(
            &self,
            _runtime: RuntimeContext,
            _paths: Vec<std::path::PathBuf>,
            _search_paths: Vec<std::path::PathBuf>,
            _configuration: super::AnalyzerConfiguration,
            _provider_identity: Option<std::sync::Weak<dyn Send + Sync>>,
        ) -> super::RuntimeServiceFuture<Result<Vec<super::AnalyzedSource>, crate::RuntimeError>>
        {
            panic!("caller analyzer must not run in worker isolation fixture")
        }

        fn apply_source_edits(
            &self,
            _runtime: RuntimeContext,
            _original_provider: std::sync::Weak<dyn Send + Sync>,
            _request: super::AnalyzerSourceEdits,
        ) -> super::RuntimeServiceFuture<Result<(), crate::RuntimeError>> {
            panic!("caller edit authority must not run in worker isolation fixture")
        }
    }
    let source = CancellationSource::new();
    let workspace = BaseWorkspaceOwner::new();
    let base = Rc::new(BaseWorkspaceService::new(workspace));
    let context = RuntimeContext::with_startup_mode(
        Rc::new(RuntimeExecutionService::new()),
        source.token(),
        RuntimeStartupMode::Batch,
    )
    .with_dense_evd_thread_limit(NumericalThreadLimit::new(1).unwrap())
    .with_service_ports(
        RuntimeServicePorts::default()
            .with_workspace(base.clone())
            .with_base_workspace(base)
            .with_source_analyzer(Rc::new(CallerAnalyzer))
            .with_host(Rc::new(NonCapturingPortableHost)),
    )
    .with_search_path(std::sync::Arc::new(
        crate::builtins::common::path_state::SearchPath::new("caller-only".into()),
    ));
    context
        .session_variable_authority()
        .store_global_with_context(&context, "caller_global", runmat_value::Value::Num(7.))
        .unwrap();
    context
        .install_environment_snapshot(vec![("CALLER_ONLY".into(), "private".into())])
        .unwrap();
    let lease = crate::source_context::lease_source_context_in_context(
        &context, "caller.m", None, "x = 1;",
    )
    .unwrap();
    context.initialize_computational_thread_policy();
    let automatic = context.computational_thread_maximum();
    let child = context.fork_selected_script_worker().unwrap();
    assert_ne!(context.local_identity(), child.local_identity());
    assert_eq!(child.startup_mode(), RuntimeStartupMode::Batch);
    assert!(Rc::ptr_eq(context.execution(), child.execution()));
    assert_eq!(
        child.dense_evd_thread_limit(),
        context.dense_evd_thread_limit()
    );
    assert_eq!(child.computational_thread_maximum(), automatic);
    assert!(!child
        .session_variable_authority()
        .contains_global("caller_global")
        .unwrap());
    assert!(context
        .session_variable_authority()
        .contains_global("caller_global")
        .unwrap());
    assert!(child.environment_snapshot().is_empty());
    assert!(child.search_path().is_some());
    assert!(child.search_path().unwrap().current_string().is_empty());
    assert_eq!(
        context.search_path().unwrap().current_string(),
        "caller-only"
    );
    assert_eq!(lease.source_ref().resolve_in(&child), None);
    assert!(child.service_ports().workspace().is_none());
    assert!(child.service_ports().base_workspace().is_none());
    assert!(child.service_ports().host().is_none());
    assert!(child.service_ports().source_evaluation().is_none());
    assert!(child.service_ports().source_analyzer().is_none());
    assert!(context.service_ports().source_analyzer().is_some());
    assert!(child.service_ports().program().is_none());
    assert!(matches!(
        child.native_resolution_scope(),
        crate::user_functions::NativeResolutionScope::SelectedClosed
    ));
    assert!(child
        .service_ports()
        .check_selected_local_effect(runmat_types::EffectKind::FilesystemRead)
        .is_err());
    assert!(matches!(
        child
            .service_ports()
            .selected_filesystem_for_active_context(),
        Some(runmat_filesystem::InvocationFilesystemSelection::Denied {
            environment_read: false,
            directory: None
        })
    ));
    source.cancel(CancellationReason::User);
    assert!(child.is_cancelled());
    assert!(context.is_cancelled());
}

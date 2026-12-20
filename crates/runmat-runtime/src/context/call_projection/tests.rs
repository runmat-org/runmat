use super::*;
use crate::context::RuntimeContext;
use crate::execution::RuntimeExecutionService;
use crate::user_functions::{self, DynamicFunctionLoadPhase, DynamicFunctionLoader};
use runmat_types::{ClassIdentity, FunctionSourceRole, SourceId, Span};
use runmat_value::{Value, ValueSequence};
use std::future::Future;
use std::task::{Context, Poll};

fn runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
}

#[test]
fn exact_overlay_tokens_survive_out_of_order_retirement() {
    let owner = PollProjection::legacy(CallProjection::default());
    let first = push_class_access(&owner, Some(ClassIdentity::from("First"))).unwrap();
    let second = push_class_access(&owner, Some(ClassIdentity::from("Second"))).unwrap();
    drop(first);
    assert_eq!(
        owner.borrow().class_access(),
        Some(Some(ClassAccessIdentity::from(ClassIdentity::from(
            "Second"
        ))))
    );
    drop(second);
    assert_eq!(owner.borrow().class_access(), None);
}

#[test]
fn inherited_snapshot_keeps_only_effective_fact() {
    let owner = PollProjection::legacy(CallProjection::default());
    let mut guards = Vec::new();
    for ordinal in 0..128 {
        guards.push(push_active_function(&owner, ordinal).unwrap());
    }
    let child = PollProjection::legacy(owner.borrow().snapshot());
    assert!(child.borrow().active_function.overlays.is_empty());
    assert_eq!(child.borrow().active_function.baseline, Some(127));
    assert_eq!(child.borrow().active_function(), Some(127));
    drop(guards);
    assert_eq!(child.borrow().active_function(), Some(127));
    let child_guard = push_active_function(&child, 129).unwrap();
    assert_eq!(child.borrow().active_function(), Some(129));
    drop(child_guard);
    assert_eq!(child.borrow().active_function(), Some(127));
}

#[test]
fn synchronous_context_masks_and_restores_session_call_fallback() {
    let runtime = runtime();
    runtime.state().call.borrow_mut().semantic_resolver = Some(Arc::new(|_| Some(41)));
    runtime.state().call.borrow_mut().class_access = Some(ClassIdentity::from("SessionClass"));
    let _entered = runtime.enter();
    assert_eq!(
        user_functions::resolve_semantic_function_by_name("name"),
        Some(41)
    );
    let clear = user_functions::install_semantic_function_resolver(None).unwrap();
    let class = crate::dispatcher::push_class_access_context(None).unwrap();
    assert_eq!(
        user_functions::resolve_semantic_function_by_name("name"),
        None
    );
    assert_eq!(crate::dispatcher::class_access_context(), None);
    drop(clear);
    drop(class);
    assert_eq!(
        user_functions::resolve_semantic_function_by_name("name"),
        Some(41)
    );
    assert_eq!(
        crate::dispatcher::class_access_context(),
        Some(ClassAccessIdentity::from(ClassIdentity::from(
            "SessionClass"
        )))
    );
}

#[test]
fn independent_session_and_parallel_lab_reentry_preserve_their_own_selection() {
    let parent = runtime();
    let _entered = parent.enter();
    let _parent_function = user_functions::push_active_semantic_function(11).unwrap();
    let lab = parent
        .fork_parallel_lab(parent.service_ports().clone())
        .expect("idle session fork");
    let independent = runtime();
    for (child, inherited) in [(lab, Some(11)), (independent, None)] {
        let entered = child.enter();
        assert_eq!(
            user_functions::current_active_semantic_function(),
            inherited
        );
        let selected = user_functions::push_active_semantic_function(22).unwrap();
        let nested = parent.enter();
        assert_eq!(user_functions::current_active_semantic_function(), Some(11));
        drop(nested);
        assert_eq!(user_functions::current_active_semantic_function(), Some(22));
        drop(selected);
        assert_eq!(
            user_functions::current_active_semantic_function(),
            inherited
        );
        drop(entered);
        assert_eq!(user_functions::current_active_semantic_function(), Some(11));
    }
}

#[test]
fn two_pending_frames_keep_selected_calls_and_live_session_loader() {
    let runtime = runtime();
    let make = |ordinal: usize,
                runtime: RuntimeContext,
                release: futures::channel::oneshot::Receiver<()>| {
        let selected_runtime = runtime.clone();
        runtime.scope(async move {
            let invoker: Rc<user_functions::FunctionInvoker> =
                Rc::new(move |selected_runtime, _, _, _| {
                    crate::user_functions::admit_user_function_with(
                        selected_runtime.as_ref(),
                        move || async move {
                            crate::execution::RootedValueSequence::new(
                                ValueSequence::single(Value::Num(ordinal as f64)).unwrap(),
                            )
                            .map_err(|error| error.into_runtime_error())
                        },
                    )
                });
            let bound: Rc<user_functions::BoundFunctionInvoker> =
                Rc::new(move |runtime, _, _, _, _lexical_environment| {
                    crate::execution::admit_executable_sequence_with(&runtime, move || async move {
                        crate::execution::RootedValueSequence::new(
                            ValueSequence::single(Value::Num(ordinal as f64)).unwrap(),
                        )
                        .map_err(|error| error.into_runtime_error())
                    })
                });
            let _invoker =
                user_functions::install_local_semantic_function_invoker(Rc::clone(&invoker))
                    .unwrap();
            let _bound =
                user_functions::install_local_bound_function_invoker(Rc::clone(&bound)).unwrap();
            let _resolver =
                user_functions::install_semantic_function_resolver(Some(Arc::new(move |_| {
                    Some(ordinal)
                })))
                .unwrap();
            let _private =
                user_functions::install_scoped_name_target_resolver(Some(Rc::new(move |_| {
                    Some(user_functions::ScopedSemanticNameTarget::Published(
                        runmat_types::FunctionId(ordinal),
                    ))
                })))
                .unwrap();
            let _source = user_functions::install_source_function_catalog(Some(Arc::new(vec![
                user_functions::SourceFunctionInfo {
                    source_text: None,
                    source_id: SourceId(ordinal),
                    name: format!("frame_{ordinal}"),
                    function: ordinal,
                    role: FunctionSourceRole::Primary,
                    binding_origin: None,
                    source_file: None,
                    definition_owners: None,
                },
            ])))
            .unwrap();
            assert_eq!(
                user_functions::source_function_for(ordinal).unwrap().name,
                format!("frame_{ordinal}")
            );
            let candidates: Arc<user_functions::SemanticNameCandidates> = Arc::new(move |_| {
                vec![user_functions::SemanticNameCandidate {
                    function: ordinal,
                    source: None,
                    definition_owner: None,
                }]
            });
            let _candidates =
                user_functions::install_semantic_name_candidates(Some(Arc::clone(&candidates)))
                    .unwrap();
            let fact = user_functions::SourceFunctionInfo {
                source_text: None,
                source_id: SourceId(ordinal),
                name: format!("fact_{ordinal}"),
                function: ordinal,
                role: FunctionSourceRole::Primary,
                binding_origin: None,
                source_file: None,
                definition_owners: None,
            };
            let _facts = user_functions::install_execution_source_resolver(Some(Rc::new(
                user_functions::ExecutionSourceFacts::new(
                    Rc::new(move |function| (function == ordinal).then(|| fact.clone())),
                    Rc::new(|_| Vec::new()),
                    Rc::new(|_| None),
                    Rc::new(|_| None),
                ),
            )))
            .unwrap();
            let _active = user_functions::push_active_semantic_function(ordinal).unwrap();
            let _callsite = crate::callsite::push_callsite(
                None,
                Some(vec![Span {
                    start: ordinal,
                    end: ordinal + 1,
                }]),
            )
            .unwrap();
            let _class = crate::dispatcher::push_class_access_context(Some(ClassIdentity::from(
                format!("Frame{ordinal}"),
            )))
            .unwrap();
            let verify = || {
                assert!(Rc::ptr_eq(
                    &user_functions::current_semantic_function_invoker().unwrap(),
                    &invoker
                ));
                assert!(Rc::ptr_eq(
                    &user_functions::current_bound_function_invoker().unwrap(),
                    &bound
                ));
                assert!(Rc::ptr_eq(
                    &selected_runtime
                        .selected_call_projection()
                        .borrow()
                        .bound_invoker()
                        .unwrap()
                        .unwrap(),
                    &bound
                ));
                assert_eq!(
                    user_functions::resolve_semantic_function_by_name("selected"),
                    Some(ordinal)
                );
                assert_eq!(
                    user_functions::current_scoped_name_target_resolver().unwrap()("private")
                        .unwrap()
                        .function()
                        .0,
                    ordinal
                );
                assert_eq!(
                    user_functions::source_function_for(ordinal).unwrap().name,
                    format!("fact_{ordinal}")
                );
                assert!(Arc::ptr_eq(
                    &user_functions::current_semantic_name_candidates().unwrap(),
                    &candidates
                ));
                assert_eq!(
                    user_functions::current_active_semantic_function(),
                    Some(ordinal)
                );
                assert_eq!(
                    crate::callsite::current_callsite().unwrap().arg_spans[0].start,
                    ordinal
                );
                assert_eq!(
                    crate::dispatcher::class_access_context(),
                    Some(ClassAccessIdentity::from(ClassIdentity::from(format!(
                        "Frame{ordinal}"
                    ))))
                );
            };
            verify();
            let nested = selected_runtime.enter();
            verify();
            drop(nested);
            verify();
            release.await.unwrap();
            verify();
            let nested = selected_runtime.enter();
            verify();
            drop(nested);
            verify();
            let output = user_functions::try_load_and_call_dynamic_function(
                "late".into(),
                crate::call::RootedFunctionArguments::ordinary(
                    crate::execution::RootedValues::in_context(Vec::new(), &selected_runtime)
                        .expect("root the selected loader arguments"),
                ),
                1,
                DynamicFunctionLoadPhase::AfterSemantic,
                None,
            )
            .await
            .break_value()
            .unwrap()
            .unwrap();
            assert_eq!(output.value().as_slice(), &[Value::Num(99.0)]);
        })
    };
    let (first_tx, first_rx) = futures::channel::oneshot::channel();
    let (second_tx, second_rx) = futures::channel::oneshot::channel();
    let mut first = Box::pin(make(1, runtime.clone(), first_rx));
    let mut second = Box::pin(make(2, runtime.clone(), second_rx));
    let waker = futures::task::noop_waker();
    let mut cx = Context::from_waker(&waker);
    assert!(matches!(first.as_mut().poll(&mut cx), Poll::Pending));
    assert!(matches!(second.as_mut().poll(&mut cx), Poll::Pending));
    let loader: Rc<DynamicFunctionLoader> = Rc::new(|runtime, _, _, _, _, _| {
        crate::execution::admit_dynamic_function_load_with(&runtime, || async {
            std::ops::ControlFlow::Break(
                crate::execution::RootedValueSequence::new(
                    ValueSequence::single(Value::Num(99.0)).unwrap(),
                )
                .map_err(|error| error.into_runtime_error()),
            )
        })
    });
    runtime.set_dynamic_function_loader(Some(loader));
    first_tx.send(()).unwrap();
    assert!(matches!(first.as_mut().poll(&mut cx), Poll::Ready(())));
    second_tx.send(()).unwrap();
    assert!(matches!(second.as_mut().poll(&mut cx), Poll::Ready(())));
}

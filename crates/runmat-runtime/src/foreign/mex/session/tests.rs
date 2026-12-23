use super::*;
use crate::execution::RuntimeExecutionService;
use std::sync::atomic::{AtomicBool, Ordering};

#[test]
fn manifested_native_timeout_admission_preserves_unbounded_default() {
    assert!(
        admit_manifested_native_timeout(MexIsolationPolicy::default().invocation_timeout).is_ok()
    );
    for timeout in [
        std::time::Duration::from_nanos(1),
        std::time::Duration::from_secs(60),
    ] {
        let error = admit_manifested_native_timeout(Some(timeout)).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:MEX:TimeoutUnsupported"));
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        assert!(error.message().contains("isolated"));
    }
    let directory = tempfile::tempdir().unwrap();
    let module = directory.path().join("must_not_load.mex");
    // Presence chooses the manifested route; neither these invalid bytes
    // nor a nonexistent module may reach the native loader under a deadline.
    std::fs::write(
        runmat_mex::MexArtifactManifest::path_for_module(&module),
        b"must not be parsed or loaded",
    )
    .unwrap();
    let session = MexRuntimeSession::new();
    session.set_isolation_policy(MexIsolationPolicy {
        invocation_timeout: Some(std::time::Duration::from_millis(1)),
        ..MexIsolationPolicy::default()
    });
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let result = futures::executor::block_on(session.load_selected_and_call(
        module,
        crate::call::RootedFunctionArguments::ordinary(
            crate::execution::RootedValues::new(Vec::new()).unwrap(),
        ),
        0,
        runtime,
    ))
    .unwrap()
    .unwrap_err();
    assert_eq!(result.identifier(), Some("RunMat:MEX:TimeoutUnsupported"));
    assert!(session.native_lane.borrow().is_none());
    assert!(session.native_modules.borrow().is_empty());
    assert!(session.native_values.borrow().is_empty());
}

#[test]
fn selected_mex_outputs_are_rooted_before_decoded_batch_retires() {
    runmat_gc::gc_test_context(|| {
        let first = runmat_gc::gc_allocate_rooted(Value::String("first".into()))
            .expect("allocate first output");
        let second = runmat_gc::gc_allocate_rooted(Value::String("second".into()))
            .expect("allocate second output");
        let handles = [first.handle(), second.handle()];
        let outputs = crate::execution::RootedValues::new(
            handles
                .iter()
                .map(|handle| {
                    Value::HandleObject(runmat_value::HandleRef {
                        class_name: "MexOutput".into(),
                        target: *handle,
                        valid: true,
                    })
                })
                .collect(),
        )
        .expect("root decoded outputs");
        first.unroot().expect("transfer first allocation root");
        second.unroot().expect("transfer second allocation root");

        let expected_addresses = handles.map(|handle| runmat_gc::gc_handle_addr(&handle));
        let observed = Arc::new(AtomicBool::new(false));
        let witness = Arc::clone(&observed);
        let _observer = runmat_gc::RootRetirementObserver::register(Arc::new(move |event| {
            if let runmat_gc::RootRetirement::Explicit(handle) = event {
                if expected_addresses.contains(&runmat_gc::gc_handle_addr(&handle))
                    && !witness.swap(true, Ordering::SeqCst)
                {
                    runmat_gc::gc_collect_major().expect("collect during decoded-root retirement");
                    assert!(runmat_gc::gc_clone_value(&handle).is_ok());
                }
            }
        }))
        .expect("register retirement witness");

        let sequence = finish_invocation(
            RootedMexInvocation {
                outputs,
                warnings: Vec::new(),
                console: String::new(),
            },
            2,
        )
        .expect("finish rooted MEX result");
        assert!(observed.load(Ordering::SeqCst));
        for handle in handles {
            assert!(runmat_gc::gc_clone_value(&handle).is_ok());
        }
        drop(sequence);
    });
}

#[test]
fn native_name_observation_selects_path_without_loading_module() {
    let Some(suffix) = runmat_mex::mex_suffix() else {
        return;
    };
    let temporary = tempfile::tempdir().expect("temporary MEX search root");
    let module = temporary
        .path()
        .join(format!("__native_observe_fixture__.{suffix}"));
    std::fs::write(&module, b"not a loadable MEX").expect("candidate bytes");
    let search = Arc::new(crate::builtins::common::path_state::SearchPath::new(
        temporary.path().to_string_lossy().into_owned(),
    ));
    let runtime =
        RuntimeContext::new(Rc::new(RuntimeExecutionService::new())).with_search_path(search);
    let _scope = crate::context::RuntimeContextGuard::enter(runtime);
    let owner = MexRuntimeSession::new();
    let observed = futures::executor::block_on(owner.observe_name("__native_observe_fixture__"))
        .expect("name search")
        .expect("candidate exists");
    assert!(matches!(observed, MexNameSelection::SearchPath(_)));
    assert_eq!(observed.path(), module.as_path());
    assert!(owner.native_modules.borrow().is_empty());
    assert!(owner.installed_modules.borrow().is_empty());
}

#[test]
fn selected_closed_source_cannot_observe_an_ambient_mex_candidate() {
    let Some(suffix) = runmat_mex::mex_suffix() else {
        return;
    };
    let temporary = tempfile::tempdir().expect("temporary MEX search root");
    let module = temporary
        .path()
        .join(format!("closed_mex_fixture.{suffix}"));
    std::fs::write(&module, b"candidate only").expect("candidate bytes");
    let search = Arc::new(crate::builtins::common::path_state::SearchPath::new(
        temporary.path().to_string_lossy().into_owned(),
    ));
    let owner = Rc::new(MexRuntimeSession::new());
    let runtime =
        RuntimeContext::new(Rc::new(RuntimeExecutionService::new())).with_search_path(search);
    runtime.set_native_name_observer(Some(owner.name_observer()));
    let closed = runtime.with_selected_native_route(None);
    let _scope = crate::context::RuntimeContextGuard::enter(closed);
    let observed = futures::executor::block_on(crate::user_functions::observe_runtime_name(
        "closed_mex_fixture",
        crate::user_functions::RuntimeNameQuery {
            route: crate::user_functions::RuntimeNameRoute::DynamicCall,
            filter: crate::user_functions::RuntimeNameFilter::File,
            all: false,
        },
    ))
    .expect("selected name observation");
    assert!(observed.selected().is_none());
}

#[test]
fn cancelled_invocation_never_reaches_discovery_or_native_code() {
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let runtime = RuntimeContext::with_cancellation(
        Rc::new(RuntimeExecutionService::new()),
        cancellation.token(),
    );
    cancellation.cancel(runmat_execution::CancellationReason::User);
    let result = futures::executor::block_on(Rc::new(MexRuntimeSession::new()).load_and_call(
        "module_that_must_not_be_resolved",
        crate::call::RootedFunctionArguments::ordinary(
            crate::execution::RootedValues::new(Vec::new()).expect("empty arguments"),
        ),
        0,
        runtime,
    ))
    .break_value()
    .expect("pre-cancelled MEX call is handled")
    .expect_err("pre-cancelled MEX call fails");

    assert_eq!(result.identifier(), Some("RunMat:Cancelled"));

    let available = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let text = String::from("selected MEX argument owner");
    let payload = text.as_ptr();
    let missing = futures::executor::block_on(
        Rc::new(MexRuntimeSession::new()).load_installed_and_call(
            "module_not_installed_in_this_owner",
            crate::call::RootedFunctionArguments::ordinary(
                crate::execution::RootedValues::in_context(
                    vec![Value::String(text.into())],
                    &available,
                )
                .expect("root the original MEX argument"),
            ),
            0,
            available,
        ),
    );
    let std::ops::ControlFlow::Continue(arguments) = missing else {
        panic!("missing installed MEX returns original arguments");
    };
    assert_eq!(arguments.len(), 1);
    let Some(Value::String(text)) = arguments.first() else {
        panic!("missing MEX returned original string argument");
    };
    assert_eq!(text.as_str().expect("ordinary text").as_ptr(), payload);
}

#[test]
fn clear_name_matching_is_case_insensitive_and_exact() {
    assert!(path_matches_name(
        Path::new("/tmp/NativeFilter.mexa64"),
        "nativefilter"
    ));
    assert!(!path_matches_name(
        Path::new("/tmp/NativeFilterHelper.mexa64"),
        "nativefilter"
    ));
}

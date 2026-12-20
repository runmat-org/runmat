use super::*;

#[test]
fn service_installation_is_scoped_and_async_safe() {
    let _guard = install_test_services(RuntimeTestServices::new(
        |_caller, suite, _plugins, _text_output| Box::pin(async move { Ok(suite) }),
        |_caller, args| {
            Box::pin(async move {
                let count = args.len();
                Ok(Value::Cell(
                    runmat_value::CellArray::new(args.into_iter().collect(), 1, count).unwrap(),
                ))
            })
        },
        |_caller, args| {
            Box::pin(async move {
                Ok(args
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| Value::output_list(Vec::new())))
            })
        },
    ));
    let suite = Value::String("suite".into());
    assert_eq!(
        futures::executor::block_on(
            run_test_suite_in_context(
                None,
                suite.clone(),
                OutputListStorage::unbounded(Vec::new()),
                TestRunnerOutput::default(),
            )
            .unwrap()
        )
        .unwrap()
        .value(),
        &suite
    );

    runmat_gc::gc_test_context(|| {
        let input = runmat_gc::gc_allocate_rooted(Value::Num(17.0)).unwrap();
        let target = input.handle();
        let queued = run_test_suite_in_context(
            None,
            Value::HandleObject(runmat_value::HandleRef {
                class_name: "QueuedSuite".into(),
                target,
                valid: true,
            }),
            OutputListStorage::empty(),
            TestRunnerOutput::default(),
        )
        .unwrap();
        drop(input);
        runmat_gc::gc_collect_major().unwrap();
        assert!(runmat_gc::gc_with_value(&target, |_| ()).is_ok());
        // The service has never been polled: its captured Value is not
        // itself a GC root. The admitted request must own that lease.
        drop(queued);
        runmat_gc::gc_collect_major().unwrap();
        assert!(runmat_gc::gc_with_value(&target, |_| ()).is_err());
    });
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_service_receives_selected_callers_ancestry_at_admission() {
    use crate::execution::RuntimeExecutionService;
    use crate::foreign::MexCallbackAncestry;

    let parent = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_mex_callback_ancestry(MexCallbackAncestry::from_wire(2).unwrap());
    let unrelated = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let service = RuntimeTestServices::new(
        |_caller, suite, _plugins, _text_output| Box::pin(async move { Ok(suite) }),
        |caller, _args| {
            let depth = caller
                .expect("the caller is selected at admission")
                .mex_callback_ancestry()
                .wire();
            Box::pin(async move { Ok(Value::Num(f64::from(depth))) })
        },
        |_caller, _args| Box::pin(async move { Ok(Value::Num(0.0)) }),
    );
    let observed = futures::executor::block_on(parent.scope(async {
        let _guard = install_test_services(service);
        run_tests(Vec::new()).await.unwrap()
    }));
    assert_eq!(observed, Value::Num(2.0));
    assert_eq!(parent.mex_callback_ancestry().wire(), 2);
    assert_eq!(unrelated.mex_callback_ancestry().wire(), 0);

    let child = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .try_inherit_foreign_callback_lineage_for_child(&parent)
        .expect("the child has independent Runtime owners");
    assert_eq!(child.mex_callback_ancestry().wire(), 2);
    assert!(!Rc::ptr_eq(parent.state(), child.state()));
    assert!(parent
        .clone()
        .try_inherit_foreign_callback_lineage_for_child(&parent)
        .is_none());
}

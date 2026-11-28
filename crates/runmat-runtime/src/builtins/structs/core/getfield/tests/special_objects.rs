use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn getfield_exception_fields() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let ex = MException::new("RunMat:Test".to_string(), "échec ✨".to_string());
    let msg =
        run_getfield(Value::MException(ex.clone()), vec![Value::from("message")]).expect("message");
    assert_eq!(
        msg.value(),
        &Value::CharArray(CharArray::new_row("échec ✨"))
    );
    let ident = run_getfield(
        Value::MException(ex.clone()),
        vec![Value::from("identifier")],
    )
    .expect("identifier");
    assert_eq!(
        ident.value(),
        &Value::CharArray(CharArray::new_row("RunMat:Test"))
    );

    let empty = MException::new(String::new(), String::new());
    for property in ["identifier", "message"] {
        let value = run_getfield(
            Value::MException(empty.clone()),
            vec![Value::from(property)],
        )
        .expect("empty exception property");
        assert_eq!(
            value.value(),
            &Value::CharArray(
                CharArray::from_code_units(Vec::new(), 0, 0).expect("empty character array")
            )
        );
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn getfield_exception_stack_preserves_typed_sources_and_true_empty() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let ex = crate::runtime_error::exception_from_error(
        crate::build_runtime_error("failure")
            .with_identifier("RunMat:Test")
            .with_source(std::io::Error::other("internal provider failure"))
            .with_call_frames(vec![
                crate::CallFrame {
                    function: "worker".into(),
                    source_id: None,
                    span: Some((6, 9)),
                    source_owner: None,
                    diagnostic_source: Some(crate::CallFrameDiagnosticSource::new(
                        "demo.m".into(),
                        "% é\nfail".into(),
                    )),
                },
                crate::CallFrame {
                    function: "main".into(),
                    source_id: None,
                    span: None,
                    source_owner: None,
                    diagnostic_source: Some(crate::CallFrameDiagnosticSource::detached(
                        "main.m".into(),
                        5,
                        3,
                    )),
                },
            ])
            .build(),
    );
    let stack = run_getfield(Value::MException(ex.clone()), vec![Value::from("stack")])
        .expect("typed stack");
    let Value::StructArray(stack) = stack.value() else {
        panic!("expected structure array");
    };
    assert_eq!(stack.shape(), &[2, 1]);
    assert!(stack.field_names().eq(["file", "name", "line"]));
    assert_eq!(
        stack.field_values("file").unwrap(),
        [
            Value::CharArray(CharArray::new_row("demo.m")),
            Value::CharArray(CharArray::new_row("main.m")),
        ]
    );
    assert_eq!(
        stack.field_values("name").unwrap(),
        [
            Value::CharArray(CharArray::new_row("worker")),
            Value::CharArray(CharArray::new_row("main")),
        ]
    );
    assert_eq!(
        stack.field_values("line").unwrap(),
        [Value::Num(2.0), Value::Num(5.0)],
    );
    let cause = run_getfield(Value::MException(ex), vec![Value::from("cause")])
        .expect("an operational provider error is not a language cause");
    assert!(matches!(cause.value(), Value::Cell(cell) if cell.rows == 0 && cell.cols == 1));

    let unthrown = MException::new("RunMat:Test".into(), "failure".into());
    let cause = run_getfield(
        Value::MException(unthrown.clone()),
        vec![Value::from("cause")],
    )
    .unwrap();
    assert!(matches!(cause.value(), Value::Cell(cell) if cell.rows == 0 && cell.cols == 0));
    let empty = run_getfield(Value::MException(unthrown), vec![Value::from("stack")]).unwrap();
    let Value::StructArray(empty) = empty.value() else {
        panic!("unthrown exception must retain a typed empty stack");
    };
    assert_eq!(empty.shape(), &[0, 1]);
    assert!(empty.field_names().eq(["file", "name", "line"]));

    let legacy = MException::from_owned_fields(
        "RunMat:Test".into(),
        "failure".into(),
        MException::stack_from_unbounded(vec!["demo.m:5".into()]),
        None,
    );
    let missing = crate::runtime_error::exception_from_error(
        crate::build_runtime_error("caught without a source basis").build(),
    );
    for unavailable in [legacy, missing] {
        let error =
            run_getfield(Value::MException(unavailable), vec![Value::from("stack")]).unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:MException:StackUnavailable")
        );
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn getfield_invalid_handle_errors() {
    let _gc = runmat_gc::gc_test_guard();
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let target = runmat_gc::gc_allocate(Value::Num(1.0)).expect("gc allocate target");
    let handle = HandleRef {
        class_name: "Demo".into(),
        target,
        valid: false,
    };
    let err = error_message(
        run_getfield(Value::HandleObject(handle), vec![Value::from("x")]).unwrap_err(),
    );
    assert!(err.contains("Invalid or deleted handle object 'Demo'"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn getfield_listener_fields_resolved() {
    let _gc = runmat_gc::gc_test_guard();
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let target = runmat_gc::gc_allocate(Value::Num(7.0)).expect("gc allocate target");
    let callback =
        runmat_gc::gc_allocate(Value::FunctionHandle("cb".into())).expect("gc allocate callback");
    let listener = Listener {
        id: 9,
        target,
        target_class_name: "EventTarget".into(),
        event_name: "tick".into(),
        callback,
        enabled: true,
        valid: true,
    };
    let enabled = run_getfield(
        Value::Listener(listener.clone()),
        vec![Value::from("Enabled")],
    )
    .expect("enabled");
    assert_eq!(enabled.value(), &Value::Bool(true));
    let event_name = run_getfield(
        Value::Listener(listener.clone()),
        vec![Value::from("EventName")],
    )
    .expect("event name");
    assert_eq!(
        event_name.value(),
        &Value::String("tick".to_string().into())
    );
    let callback =
        run_getfield(Value::Listener(listener), vec![Value::from("Callback")]).expect("callback");
    assert!(matches!(callback.value(), Value::FunctionHandle(_)));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn getfield_invalid_listener_rejects_rooted_fields() {
    let _gc = runmat_gc::gc_test_guard();
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let target = runmat_gc::gc_allocate(Value::Num(7.0)).expect("gc allocate target");
    let callback =
        runmat_gc::gc_allocate(Value::FunctionHandle("cb".into())).expect("gc allocate callback");
    let listener = Listener {
        id: 10,
        target,
        target_class_name: "EventTarget".into(),
        event_name: "tick".into(),
        callback,
        enabled: false,
        valid: false,
    };

    let err = error_message(
        run_getfield(
            Value::Listener(listener.clone()),
            vec![Value::from("Callback")],
        )
        .unwrap_err(),
    );
    assert!(err.contains("listener is invalid or deleted"));

    let err = error_message(
        run_getfield(Value::Listener(listener), vec![Value::from("Target")]).unwrap_err(),
    );
    assert!(err.contains("listener is invalid or deleted"));
}

use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn getfield_invalid_handle_errors() {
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
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let target = runmat_gc::gc_allocate(Value::Num(7.0)).expect("gc allocate target");
    let callback =
        runmat_gc::gc_allocate(Value::FunctionHandle("cb".into())).expect("gc allocate callback");
    let listener = Listener {
        lifetime: None,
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
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let target = runmat_gc::gc_allocate(Value::Num(7.0)).expect("gc allocate target");
    let callback =
        runmat_gc::gc_allocate(Value::FunctionHandle("cb".into())).expect("gc allocate callback");
    let listener = Listener {
        lifetime: None,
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

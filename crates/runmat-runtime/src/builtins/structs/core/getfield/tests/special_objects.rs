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
                    function: "main.m".into(),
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

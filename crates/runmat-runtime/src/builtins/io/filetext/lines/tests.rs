use super::*;

fn run(value: impl std::future::Future<Output = BuiltinResult<Value>>) -> BuiltinResult<Value> {
    futures::executor::block_on(value)
}

#[test]
fn readlines_returns_column_string_array() {
    let _guard = runmat_filesystem::provider_override_lock();
    let path = std::env::temp_dir().join("runmat_readlines_test.txt");
    std::fs::write(&path, "a\nb\n").unwrap();
    let value = run(readlines_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::String(
            path.to_string_lossy().into_owned().into(),
        )]),
    ))
    .unwrap();
    match value {
        Value::StringArray(array) => {
            assert_eq!(array.data(), vec!["a", "b"]);
            assert_eq!(array.shape, vec![2, 1]);
        }
        other => panic!("unexpected value {other:?}"),
    }
    let _ = std::fs::remove_file(path);
}

#[test]
fn writelines_writes_each_string_array_element() {
    let _guard = runmat_filesystem::provider_override_lock();
    let path = std::env::temp_dir().join("runmat_writelines_test.txt");
    let lines = StringArray::new(vec!["a".to_string(), "b".to_string()], vec![2, 1]).unwrap();
    run(writelines_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::StringArray(lines),
            Value::String(path.to_string_lossy().into_owned().into()),
        ]),
    ))
    .unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "a\nb\n");
    let _ = std::fs::remove_file(path);
}

#[test]
fn writelines_rejects_integer_input_before_filesystem_access() {
    let error = run(writelines_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Int(runmat_value::IntValue::U8(1)),
            Value::String("unused.txt".into()),
        ]),
    ))
    .expect_err("integer lines are outside the text-only surface");
    assert!(error.message().contains("must be host text values"));
}

#[test]
fn invalid_read_options_precede_missing_file_errors() {
    for options in [
        vec![Value::String("EmptyLineRule".into())],
        vec![
            Value::String("Encoding".into()),
            Value::String("UTF-8".into()),
        ],
        vec![
            Value::String("EmptyLineRule".into()),
            Value::String("invalid".into()),
        ],
    ] {
        let mut args = vec![Value::String("/missing/readlines-admission-test".into())];
        args.extend(options);
        let error = run(readlines_builtin(
            crate::builtins::common::test_support::builtin_arguments(args),
        ))
        .unwrap_err();
        assert!(
            error.message().contains("paired") || error.message().contains("unsupported"),
            "{error}"
        );
    }
}

#[test]
fn invalid_write_options_do_not_modify_existing_file() {
    let _guard = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("unchanged.txt");
    std::fs::write(&path, "original").unwrap();
    for (name, value) in [
        ("WriteMode", "append"),
        ("LineEnding", "invalid"),
        ("Encoding", "UTF-8"),
    ] {
        assert!(run(writelines_builtin(
            crate::builtins::common::test_support::builtin_arguments(vec![
                Value::String("new".into()),
                Value::String(path.to_string_lossy().into_owned().into()),
                Value::String(name.into()),
                Value::String(value.into())
            ])
        ))
        .is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "original");
    }
}

#[test]
fn line_ending_aliases_and_empty_line_rules_are_explicit() {
    for alias in ["windows", "pc", "crlf", "PC"] {
        assert_eq!(
            parse_newline(crate::call::FunctionArgumentView::from_slice(&[
                Value::String("LineEnding".into()),
                Value::String(alias.into())
            ]))
            .unwrap(),
            Some("\r\n".into())
        );
    }
    for alias in ["skip", "omit", "omitempty"] {
        assert!(
            parse_empty_line_rule(crate::call::FunctionArgumentView::from_slice(&[
                Value::String("EmptyLineRule".into()),
                Value::String(alias.into())
            ]))
            .unwrap()
        );
    }
    assert!(
        !parse_empty_line_rule(crate::call::FunctionArgumentView::from_slice(&[
            Value::String("EmptyLineRule".into()),
            Value::String("read".into())
        ]))
        .unwrap()
    );
    assert_eq!(
        split_lines_preserving_content("a\r\n\r\nb\rc\n"),
        vec!["a", "", "b", "c"]
    );
}

#[test]
fn cell_text_uses_shared_matlab_linear_order() {
    let cell = CellArray::new(
        ["a", "b", "c", "d"]
            .into_iter()
            .map(|text| Value::String(text.into()))
            .collect(),
        2,
        2,
    )
    .unwrap();
    assert_eq!(cell_lines(&cell).unwrap(), vec!["a", "c", "b", "d"]);
}

#[test]
fn text_shape_checks_preserve_trailing_singletons_but_reject_pages() {
    let row = Value::CharArray(
        runmat_value::CharArray::from_unicode_scalars_with_shape(vec!['a', 'b'], vec![1, 2, 1])
            .unwrap(),
    );
    let pages = Value::CharArray(
        runmat_value::CharArray::from_unicode_scalars_with_shape(
            vec!['a', 'b', 'c', 'd'],
            vec![1, 2, 2],
        )
        .unwrap(),
    );
    assert_eq!(scalar_text(&row, "readlines", "filename").unwrap(), "ab");
    assert_eq!(lines_from_value(&row).unwrap(), vec!["ab"]);
    assert!(scalar_text(&pages, "readlines", "filename").is_err());
    assert!(lines_from_value(&pages).is_err());
}

#[test]
fn output_bounds_and_byte_count_gate_precede_filesystem_effects() {
    let _lock = runmat_filesystem::provider_override_lock();
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("lines.txt");
    let args = || {
        vec![
            Value::String("alpha".into()),
            Value::String(path.to_string_lossy().into_owned().into()),
        ]
    };
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    {
        let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
        assert_eq!(
            run(writelines_builtin(
                crate::builtins::common::test_support::builtin_arguments(args())
            ))
            .unwrap_err()
            .identifier(),
            WRITELINES_ERROR_OUTPUTS.identifier
        );
        assert_eq!(
            run(readlines_builtin(
                crate::builtins::common::test_support::builtin_arguments(vec![])
            ))
            .unwrap_err()
            .identifier(),
            READLINES_ERROR_OUTPUTS.identifier
        );
    }
    {
        let _outputs = crate::output_count::push_output_count(Some(1)).expect("output-count scope");
        assert_eq!(
            run(writelines_builtin(
                crate::builtins::common::test_support::builtin_arguments(args())
            ))
            .unwrap_err()
            .identifier(),
            WRITELINES_BYTE_COUNT_EXTENSION.error_identifier
        );
        assert!(!path.exists());
    }
    for count in [None, Some(0)] {
        let _outputs = crate::output_count::push_output_count(count).expect("output-count scope");
        assert_eq!(
            run(writelines_builtin(
                crate::builtins::common::test_support::builtin_arguments(args())
            ))
            .unwrap(),
            Value::Num(6.0)
        );
        assert_eq!(std::fs::read(&path).unwrap(), b"alpha\n");
    }
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let _outputs = crate::output_count::push_output_count(Some(1)).expect("output-count scope");
    assert_eq!(
        run(writelines_builtin(
            crate::builtins::common::test_support::builtin_arguments(args())
        ))
        .unwrap(),
        Value::Num(6.0)
    );
}

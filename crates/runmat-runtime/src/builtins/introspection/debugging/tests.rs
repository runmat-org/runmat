use super::*;
use runmat_types::SourceId;
use runmat_value::{CharArray, IntValue, IntegerStorage};

#[test]
fn debug_controls_reject_character_pages_zero_lines_and_excess_outputs() {
    let pages = CharArray::from_unicode_scalars_with_shape(vec!['a', 'b'], vec![1, 1, 2]).unwrap();
    assert!(text_value(&Value::CharArray(pages), "dbtype")
        .unwrap()
        .is_none());
    assert!(parse_line_range(Some(&Value::string("0"))).is_err());
    let _outputs = crate::output_count::push_output_count(Some(1)).unwrap();
    let arguments = || crate::builtins::common::test_support::builtin_arguments(vec![]);
    for error in [
        keyboard_builtin(arguments()).unwrap_err(),
        mlock_builtin(arguments()).unwrap_err(),
        munlock_builtin(arguments()).unwrap_err(),
        futures::executor::block_on(dbclear_builtin(None, arguments())).unwrap_err(),
    ] {
        assert!(error
            .identifier()
            .is_some_and(|id| id.ends_with(":TooManyOutputs")));
    }
}

fn stack_len(value: &Value) -> usize {
    match value {
        Value::Struct(_) => 1,
        Value::StructArray(array) => array.len(),
        other => panic!("expected stack structure array, got {other:?}"),
    }
}

fn stack_element(value: &Value, index: usize) -> StructValue {
    match value {
        Value::Struct(structure) if index == 0 => structure.clone(),
        Value::StructArray(array) => array.get_linear(index).unwrap().to_owned(),
        other => panic!("expected stack structure array, got {other:?}"),
    }
}

#[test]
fn typed_debug_offsets_preserve_platform_representable_uint64() {
    assert_eq!(integer_value(&Value::Int(IntValue::U64(3))), Some(3));
    assert_eq!(
        integer_value(&Value::Int(IntValue::U64(u64::MAX))),
        usize::try_from(u64::MAX).ok()
    );
    assert_eq!(integer_value(&Value::Int(IntValue::I64(-1))), None);
    assert_eq!(integer_value(&Value::Num(1.5)), None);
    assert_eq!(integer_value(&Value::Num(usize::MAX as f64 + 1.0)), None);
    if usize::BITS == 64 {
        assert_eq!(integer_value(&Value::Num(usize::MAX as f64)), None);
    }
}

#[test]
fn dbstack_accepts_every_exact_integer_scalar_class() {
    for storage in [
        IntegerStorage::I8(vec![0]),
        IntegerStorage::I16(vec![0]),
        IntegerStorage::I32(vec![0]),
        IntegerStorage::I64(vec![0]),
        IntegerStorage::U8(vec![0]),
        IntegerStorage::U16(vec![0]),
        IntegerStorage::U32(vec![0]),
        IntegerStorage::U64(vec![0]),
    ] {
        let scalar = Tensor::new_integer(storage, vec![1, 1]).expect("integer scalar");
        assert_eq!(
            parse_dbstack_args(FunctionArgumentView::from_slice(&[Value::Tensor(scalar)])).unwrap(),
            (0, false)
        );
    }
    let scalar_double = Tensor::new(vec![0.0], vec![1, 1]).expect("double scalar");
    assert_eq!(
        parse_dbstack_args(FunctionArgumentView::from_slice(&[Value::Tensor(
            scalar_double
        )]))
        .unwrap(),
        (0, false)
    );
}

#[test]
fn dbstack_accepts_documented_option_orders_and_rejects_duplicates() {
    assert!(parse_dbstack_args(FunctionArgumentView::from_slice(&[
        Value::Num(1.0),
        Value::Num(2.0)
    ]))
    .is_err());
    assert_eq!(
        parse_dbstack_args(FunctionArgumentView::from_slice(&[
            Value::Num(1.0),
            Value::String("-completenames".into())
        ]))
        .unwrap(),
        (1, true)
    );
    assert_eq!(
        parse_dbstack_args(FunctionArgumentView::from_slice(&[
            Value::String("-completenames".into()),
            Value::Num(1.0)
        ]))
        .unwrap(),
        (1, true)
    );
    assert!(parse_dbstack_args(FunctionArgumentView::from_slice(&[
        Value::String("-completenames".into()),
        Value::String("-completenames".into())
    ]))
    .is_err());
    assert!(parse_dbstack_args(FunctionArgumentView::from_slice(&[
        Value::Num(1.0),
        Value::String("-completenames".into()),
        Value::String("-completenames".into())
    ]))
    .is_err());
}

#[test]
fn dbstack_rejects_more_than_two_outputs() {
    let _outputs = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let err = dispatch_dbstack(FunctionArgumentView::from_slice(&[])).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:dbstack:TooManyOutputs"));
}

#[test]
fn dbstack_returns_source_backed_structure_array() {
    let source_id = SourceId(31);
    let _catalog = crate::source_context::replace_source_catalog_with_fullpaths(vec![(
        source_id,
        "worker.m".to_string(),
        Some("/tmp/worker.m".to_string()),
        "function worker\nx = dbstack;\nend\n".to_string(),
    )])
    .expect("debugging source catalog admission");
    let _guard = crate::debug_context::push_frame("worker", Some(source_id), Some((16, 25)));
    let value = dispatch_dbstack(FunctionArgumentView::from_slice(&[])).expect("dbstack");
    assert_eq!(stack_len(&value), 1);
    let st = stack_element(&value, 0);
    assert_eq!(st.fields.get("name"), Some(&Value::String("worker".into())));
    assert_eq!(
        st.fields.get("file"),
        Some(&Value::String("worker.m".into()))
    );
    assert_eq!(st.fields.len(), 3);
    let complete = dispatch_dbstack(FunctionArgumentView::from_slice(&[Value::String(
        "-completenames".into(),
    )]))
    .expect("complete names");
    let complete_frame = stack_element(&complete, 0);
    assert_eq!(
        complete_frame.fields.get("file"),
        Some(&Value::String("/tmp/worker.m".into()))
    );
}

#[test]
fn dbstack_skips_leading_entries() {
    let _outer = crate::debug_context::push_frame("outer", None, None);
    let _inner = crate::debug_context::push_frame("inner", None, None);
    let value =
        dispatch_dbstack(FunctionArgumentView::from_slice(&[Value::Num(1.0)])).expect("dbstack");
    assert_eq!(stack_len(&value), 1);
    let st = stack_element(&value, 0);
    assert_eq!(st.fields.get("name"), Some(&Value::String("outer".into())));
}

#[test]
fn mlock_mislocked_munlock_current_function() {
    let _guard = crate::debug_context::push_frame("locked_fn", None, None);
    dispatch_mlock(FunctionArgumentView::from_slice(&[])).expect("mlock");
    assert_eq!(
        dispatch_mislocked(FunctionArgumentView::from_slice(&[])).expect("mislocked"),
        Value::Bool(true)
    );
    dispatch_munlock(FunctionArgumentView::from_slice(&[Value::String(
        "locked_fn".into(),
    )]))
    .expect("munlock");
    assert_eq!(
        dispatch_mislocked(FunctionArgumentView::from_slice(&[Value::String(
            "locked_fn".into()
        )]))
        .expect("mislocked"),
        Value::Bool(false)
    );
}

#[test]
fn dbstatus_returns_empty_breakpoint_structure() {
    let value = futures::executor::block_on(status::list(
        None,
        FunctionArgumentView::from_slice(&[]),
        true,
    ))
    .expect("dbstatus");
    assert!(
        matches!(value, Value::StructArray(array) if array.is_empty() && array.shape() == [0, 1])
    );
}

#[test]
fn dbtype_reads_source_file_with_line_range() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("demo_dbtype.m");
    std::fs::write(&path, "a = 1;\nb = 2;\nc = 3;\n").expect("write source");
    let result = futures::executor::block_on(dispatch_dbtype(FunctionArgumentView::from_slice(&[
        Value::String(path.to_string_lossy().to_string().into()),
        Value::String("2:3".to_string().into()),
    ])))
    .expect("dbtype");
    assert!(matches!(result, Value::Tensor(t) if t.materialize_f64().is_empty()));
}

#[test]
fn getcallinfo_reports_current_frame() {
    let _guard = crate::debug_context::push_frame("callsite", None, None);
    let value = dispatch_getcallinfo(FunctionArgumentView::from_slice(&[])).expect("getcallinfo");
    let Value::Struct(st) = value else {
        panic!("expected struct");
    };
    assert_eq!(
        st.fields.get("name"),
        Some(&Value::String("callsite".into()))
    );
    let stack = st.fields.get("stack").expect("stack field");
    assert_eq!(stack_len(stack), 1);
    let frame = stack_element(stack, 0);
    assert_eq!(frame.fields.get("name"), st.fields.get("name"));
    assert_eq!(frame.fields.get("file"), st.fields.get("file"));
    assert_eq!(frame.fields.get("line"), st.fields.get("line"));
    assert_eq!(frame.fields.len(), 3);
}

#[test]
fn getcallinfo_preserves_ordered_structure_stack() {
    let _outer = crate::debug_context::push_frame("outer", None, None);
    let _inner = crate::debug_context::push_frame("inner", None, None);
    let Value::Struct(info) =
        dispatch_getcallinfo(FunctionArgumentView::from_slice(&[])).expect("getcallinfo")
    else {
        panic!("expected call information structure");
    };
    let stack = info.fields.get("stack").expect("stack field");
    let Value::StructArray(array) = stack else {
        panic!("expected structure array for two frames");
    };
    assert_eq!(array.shape(), [2, 1]);
    assert_eq!(stack_len(stack), 2);
    for (index, name) in ["inner", "outer"].into_iter().enumerate() {
        assert_eq!(
            stack_element(stack, index).fields.get("name"),
            Some(&Value::String(name.into()))
        );
    }
    assert_eq!(
        info.fields.get("name"),
        Some(&Value::String("inner".into()))
    );
}

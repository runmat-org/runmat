use super::*;
use runmat_value::{IntValue, IntegerStorage};

fn member(name: &str) -> Value {
    crate::object::indexing::standard_substruct_fixture_from_parts(
        crate::OBJECT_INDEX_MEMBER,
        Value::from(name),
    )
    .expect("member path")
}

fn key(value: Value) -> Value {
    crate::object::indexing::standard_substruct_fixture_from_parts(
        OBJECT_INDEX_PAREN,
        Value::Cell(CellArray::new(vec![value], 1, 1).expect("one key")),
    )
    .expect("key path")
}

#[test]
fn table_methods_preserve_typed_variable_and_return_updated_value() {
    let values = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![u64::MAX - 1, u64::MAX]),
            vec![2, 1],
        )
        .expect("typed column"),
    );
    let table = block_on(table_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            values,
            Value::from("VariableNames"),
            Value::Cell(CellArray::new(vec![Value::from("Count")], 1, 1).expect("name")),
        ]),
    ))
    .expect("table");
    let row_times = crate::builtins::duration::duration_object_from_days_tensor(
        None,
        Tensor::new(vec![0.0, 1.0], vec![2, 1]).unwrap(),
        "hh:mm:ss",
    )
    .unwrap();
    let timetable = block_on(timetable_builtin(vec![
        row_times,
        Value::Tensor(
            Tensor::new_integer(
                IntegerStorage::U64(vec![u64::MAX - 1, u64::MAX]),
                vec![2, 1],
            )
            .unwrap(),
        ),
        Value::from("VariableNames"),
        Value::Cell(CellArray::new(vec![Value::from("Count")], 1, 1).unwrap()),
    ]))
    .unwrap();
    for receiver in [table.clone(), timetable] {
        let Value::Object(object) = &receiver else {
            panic!("tabular receiver")
        };
        for name in ["subsref", "subsasgn", "uplus", "uminus"] {
            let (method, _) =
                crate::class_registry::lookup_method(object.class_name(), &name.into())
                    .expect("registered tabular method");
            let expected_class = if matches!(name, "subsref" | "subsasgn") {
                "table"
            } else {
                object.class_name().display_name()
            };
            assert_eq!(method.function_name, format!("{expected_class}.{name}"));
            let bound =
                crate::class_registry::lookup_bound_method(object.class_name(), &name.into())
                    .expect("exact registered tabular callable");
            assert_eq!(bound.callable.display_name().unwrap(), method.function_name);
        }
        for (name, expected) in [
            ("uplus", vec![u64::MAX - 1, u64::MAX]),
            ("uminus", vec![0, 0]),
        ] {
            let transformed = block_on(
                crate::builtins::introspection::call_bound_method::call_bound_method_builtin(
                    None,
                    receiver.clone(),
                    name.into(),
                    Value::from(""),
                    crate::builtins::common::test_support::builtin_arguments(vec![]),
                ),
            )
            .expect("bound unary method");
            let dotted = block_on(
                crate::object::dispatch::call_method_or_member_index_named_with_outputs(
                    receiver.clone(),
                    name.into(),
                    vec![],
                    1,
                    None,
                ),
            )
            .expect("zero-argument dotted unary method")
            .try_into_single()
            .expect("one unary result");
            assert_eq!(dotted.value(), transformed.value());
            // The VM's ReadSubscriptPath route calls the owning table.subsref
            // with both steps, not the direct method/member dispatcher above.
            let path = crate::object::indexing::ObjectSubscriptPath::new(
                crate::object::indexing::ObjectSubscript::dotted_invoke(name, vec![]).into(),
            )
            .unwrap();
            let through_protocol = block_on(table_subsref(
                None,
                receiver.clone(),
                path.to_standard_substruct_value().unwrap(),
            ))
            .expect("full dotted subscript path selects the declared unary method");
            assert_eq!(through_protocol.value(), transformed.value());
            let selected = block_on(transformed.with_owned_async(|value| {
                crate::builtins::introspection::call_bound_method::call_bound_method_builtin(
                    None,
                    value,
                    "subsref".into(),
                    Value::from(""),
                    crate::builtins::common::test_support::builtin_arguments(vec![member("Count")]),
                )
            }))
            .expect("bound indexing after unary operation");
            let Value::Tensor(column) = selected.value() else {
                panic!("typed unary column")
            };
            assert_eq!(
                column.integer_storage(),
                Some(&IntegerStorage::U64(expected))
            );
        }
    }
    let selected =
        block_on(table_subsref(None, table.clone(), member("Count"))).expect("read variable");
    let Value::Tensor(selected) = selected.value() else {
        panic!("expected numeric column");
    };
    assert_eq!(
        selected.integer_storage(),
        Some(&IntegerStorage::U64(vec![u64::MAX - 1, u64::MAX]))
    );

    let replacement = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![1, 2]), vec![2, 1]).expect("replacement"),
    );
    let updated = block_on(table_subsasgn(
        None,
        table.clone(),
        member("Count"),
        replacement,
    ))
    .expect("replace variable");
    let original = block_on(table_subsref(None, table, member("Count"))).expect("original read");
    let modified = updated
        .with_owned(|value| block_on(table_subsref(None, value, member("Count"))))
        .expect("updated read");
    let Value::Tensor(original) = original.value() else {
        panic!("expected original column");
    };
    let Value::Tensor(modified) = modified.value() else {
        panic!("expected updated column");
    };
    assert_eq!(
        original.integer_storage(),
        Some(&IntegerStorage::U64(vec![u64::MAX - 1, u64::MAX]))
    );
    assert_eq!(
        modified.integer_storage(),
        Some(&IntegerStorage::U64(vec![1, 2]))
    );
}

#[test]
fn dictionary_methods_compare_wide_keys_and_keep_original_value() {
    let large_key = Value::Int(IntValue::U64(9_007_199_254_740_993));
    let dictionary = block_on(dictionary_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            large_key.clone(),
            Value::Int(IntValue::U64(u64::MAX)),
        ]),
    ))
    .expect("dictionary");
    let selected = block_on(dictionary_subsref(
        None,
        dictionary.clone(),
        key(large_key.clone()),
    ))
    .expect("lookup");
    assert_eq!(selected, Value::Int(IntValue::U64(u64::MAX)));
    let updated = block_on(dictionary_subsasgn(
        None,
        dictionary.clone(),
        key(large_key.clone()),
        Value::Int(IntValue::U64(3)),
    ))
    .expect("replace");
    assert_eq!(
        block_on(dictionary_subsref(None, dictionary, key(large_key.clone()))).expect("original"),
        Value::Int(IntValue::U64(u64::MAX)),
    );
    assert_eq!(
        updated
            .with_owned(|value| block_on(dictionary_subsref(None, value, key(large_key))))
            .expect("updated"),
        Value::Int(IntValue::U64(3)),
    );
}

#[test]
fn method_receivers_reject_wrong_class_and_invalid_path() {
    let wrong = Value::Num(1.0);
    let valid_path = member("Count");
    assert!(block_on(table_subsref(None, wrong.clone(), valid_path.clone())).is_err());
    assert!(block_on(dictionary_subsref(None, wrong.clone(), valid_path.clone())).is_err());
    assert!(block_on(table_subsasgn(
        None,
        wrong.clone(),
        valid_path.clone(),
        Value::Num(2.0)
    ))
    .is_err());
    assert!(block_on(dictionary_subsasgn(
        None,
        wrong,
        valid_path,
        Value::Num(2.0)
    ))
    .is_err());

    let dictionary = block_on(dictionary_builtin(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect("empty dictionary");
    assert!(block_on(dictionary_subsref(None, dictionary, Value::Num(1.0))).is_err());
}

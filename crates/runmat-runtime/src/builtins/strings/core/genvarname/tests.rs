use super::*;
use futures::executor::block_on;
use runmat_builtins::{BuiltinIntegerAuditKind, GENVARNAME_INTEGER_AUDIT};

#[test]
fn duplicate_suffixes_follow_column_major_order_in_nd_cells() {
    let cell = CellArray::from_column_major(vec![Value::from("A"); 8], vec![2, 2, 2]).unwrap();
    let Value::Cell(result) = call(Value::Cell(cell), vec![]) else {
        panic!("cell output")
    };
    assert_eq!(result.shape, vec![2, 2, 2]);
    let values = result.into_column_major().unwrap();
    for (index, value) in values.iter().enumerate() {
        let expected = if index == 0 {
            "A".to_string()
        } else {
            format!("A{index}")
        };
        assert_eq!(*value, Value::CharArray(CharArray::new_row(&expected)));
    }
}

#[test]
fn nd_character_input_and_excess_outputs_reject() {
    let chars = CharArray::from_unicode_scalars_with_shape(vec!['a', 'b'], vec![1, 1, 2]).unwrap();
    let error = block_on(genvarname_builtin_source(Value::CharArray(chars), vec![])).unwrap_err();
    assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
    let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let error = block_on(genvarname_builtin_source(Value::from("A"), vec![])).unwrap_err();
    assert_eq!(
        error.identifier(),
        GENVARNAME_ERROR_TOO_MANY_OUTPUTS.identifier
    );
}

fn call(value: Value, rest: Vec<Value>) -> Value {
    block_on(genvarname_builtin_source(value, rest)).expect("genvarname")
}

#[test]
fn char_scalar_normalizes_invalid_characters_and_whitespace() {
    let out = call(Value::CharArray(CharArray::new_row("1 a-b")), Vec::new());
    assert_eq!(out, Value::CharArray(CharArray::new_row("x1A0x2Db")));
}

#[test]
fn string_array_preserves_shape_and_makes_names_unique() {
    let input = StringArray::new(
        vec!["A".to_string(), "A".to_string(), "A".to_string()],
        vec![1, 3],
    )
    .unwrap();
    let out = call(Value::StringArray(input), Vec::new());
    let Value::StringArray(array) = out else {
        panic!("expected string array")
    };
    assert_eq!(array.shape, vec![1, 3]);
    assert_eq!(array.data(), vec!["A", "A1", "A2"]);
}

#[test]
fn exclusions_are_reserved_before_input_names() {
    let exclusions = CellArray::new(
        vec![
            Value::CharArray(CharArray::new_row("A")),
            Value::String("A1".to_string().into()),
        ],
        1,
        2,
    )
    .unwrap();
    let out = call(
        Value::String("A".to_string().into()),
        vec![Value::Cell(exclusions)],
    );
    assert_eq!(out, Value::String("A2".to_string().into()));
}

#[test]
fn cellstr_preserves_cell_shape_and_returns_char_rows() {
    let cell = CellArray::new(
        vec![
            Value::CharArray(CharArray::new_row("for")),
            Value::CharArray(CharArray::new_row("has space")),
        ],
        2,
        1,
    )
    .unwrap();
    let out = call(Value::Cell(cell), Vec::new());
    let Value::Cell(cell) = out else {
        panic!("expected cell array")
    };
    assert_eq!(cell.shape, vec![2, 1]);
    assert_eq!(cell.data()[0], Value::CharArray(CharArray::new_row("xFor")));
    assert_eq!(
        cell.data()[1],
        Value::CharArray(CharArray::new_row("hasSpace"))
    );
}

#[test]
fn multirow_char_array_is_not_a_multiple_name_container() {
    let input =
        CharArray::from_unicode_scalars(vec!['a', ' ', ' ', 'a', ' ', ' ', '1', ' ', ' '], 3, 3)
            .unwrap();
    assert!(block_on(genvarname_builtin_source(
        Value::CharArray(input),
        Vec::new()
    ))
    .is_err());
}

#[test]
fn truncates_to_name_length_max_and_keeps_suffix_inside_limit() {
    let long = "a".repeat(MATLAB_NAME_LENGTH_MAX + 10);
    let input = StringArray::new(vec![long.clone(), long], vec![1, 2]).unwrap();
    let out = call(Value::StringArray(input), Vec::new());
    let Value::StringArray(array) = out else {
        panic!("expected string array")
    };
    assert_eq!(
        array.data()[0]
            .as_str()
            .expect("nonmissing generated name")
            .chars()
            .count(),
        MATLAB_NAME_LENGTH_MAX
    );
    assert_eq!(
        array.data()[1]
            .as_str()
            .expect("nonmissing generated name")
            .chars()
            .count(),
        MATLAB_NAME_LENGTH_MAX
    );
    assert_ne!(array.data()[0], array.data()[1]);
    assert!(array.data()[1]
        .as_str()
        .expect("nonmissing generated name")
        .ends_with('1'));
}

#[test]
fn rejects_non_text_input_and_non_scalar_cell_elements() {
    assert!(block_on(genvarname_builtin_source(Value::Num(1.0), Vec::new())).is_err());
    let bad = CellArray::new(
        vec![Value::StringArray(
            StringArray::new(vec!["a".into(), "b".into()], vec![1, 2]).unwrap(),
        )],
        1,
        1,
    )
    .unwrap();
    assert!(block_on(genvarname_builtin_source(Value::Cell(bad), Vec::new())).is_err());
}

#[test]
fn integer_audit_rejects_all_integer_classes_and_resident_numeric_before_gather() {
    assert_eq!(
        GENVARNAME_INTEGER_AUDIT.kind,
        BuiltinIntegerAuditKind::NotApplicable
    );
    for value in [
        Value::Int(runmat_value::IntValue::I8(1)),
        Value::Int(runmat_value::IntValue::I16(1)),
        Value::Int(runmat_value::IntValue::I32(1)),
        Value::Int(runmat_value::IntValue::I64(1)),
        Value::Int(runmat_value::IntValue::U8(1)),
        Value::Int(runmat_value::IntValue::U16(1)),
        Value::Int(runmat_value::IntValue::U32(1)),
        Value::Int(runmat_value::IntValue::U64(1)),
    ] {
        let error = block_on(genvarname_builtin_source(value.clone(), Vec::new()))
            .expect_err("integer name input");
        assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
        let error = block_on(genvarname_builtin_source(
            Value::String("name".into()),
            vec![value],
        ))
        .expect_err("integer exclusion input");
        assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
    }

    let resident = || {
        Value::GpuTensor(
            runmat_accelerate_api::test_support::TestAllocationOwner::new()
                .allocate_zeroed(
                    vec![1, 1],
                    runmat_accelerate_api::NumericElementType::F64,
                    runmat_accelerate_api::GpuTensorStorage::Real,
                )
                .expect("admit unregistered resident fixture")
                .handle,
        )
    };
    let error = block_on(genvarname_builtin_source(resident(), Vec::new()))
        .expect_err("resident name input");
    assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
    let error = block_on(genvarname_builtin_source(
        Value::String("name".into()),
        vec![resident()],
    ))
    .expect_err("resident exclusion input");
    assert_eq!(error.identifier(), ERROR_INVALID_INPUT.identifier);
}

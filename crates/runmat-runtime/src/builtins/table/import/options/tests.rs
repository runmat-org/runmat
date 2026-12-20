use super::*;
use runmat_value::IntegerStorage;

#[test]
fn selected_range_metadata_uses_declared_layout_without_losing_bounds() {
    fn options(names: &[&str], origin: Option<usize>) -> ReadTableOptions {
        ReadTableOptions {
            variable_options: names
                .iter()
                .map(|name| {
                    crate::builtins::io::tabular::import_options::VariableImportOptions::new(
                        (*name).to_string(),
                        "auto".to_string(),
                    )
                })
                .collect(),
            variable_names: Some(names.iter().map(|name| (*name).to_string()).collect()),
            variable_types: Some(vec![ImportVariableType::Auto; names.len()]),
            num_variables: Some(names.len()),
            variable_source_origin: origin,
            range: Some(RangeSpec::parse(&Value::from("C2:D3")).unwrap()),
            ..ReadTableOptions::default()
        }
    }

    let selected = options(&["B", "C"], None).projected_for_rows(2).unwrap();
    assert_eq!(
        selected.variable_names.unwrap(),
        vec!["B".to_string(), "C".to_string()]
    );

    let full = options(&["ID", "A", "B", "C"], None)
        .projected_for_rows(2)
        .unwrap();
    assert_eq!(
        full.variable_names.unwrap(),
        vec!["B".to_string(), "C".to_string()]
    );

    let detected = options(&["B", "C"], Some(2)).projected_for_rows(2).unwrap();
    assert_eq!(
        detected.variable_names.unwrap(),
        vec!["B".to_string(), "C".to_string()]
    );
    assert!(options(&["B", "C"], Some(0)).projected_for_rows(2).is_err());

    assert!(options(&["ID", "A", "B"], None)
        .projected_for_rows(2)
        .is_err());
}

fn integer_storages(values: &[u64]) -> Vec<IntegerStorage> {
    vec![
        IntegerStorage::I8(values.iter().map(|&value| value as i8).collect()),
        IntegerStorage::I16(values.iter().map(|&value| value as i16).collect()),
        IntegerStorage::I32(values.iter().map(|&value| value as i32).collect()),
        IntegerStorage::I64(values.iter().map(|&value| value as i64).collect()),
        IntegerStorage::U8(values.iter().map(|&value| value as u8).collect()),
        IntegerStorage::U16(values.iter().map(|&value| value as u16).collect()),
        IntegerStorage::U32(values.iter().map(|&value| value as u32).collect()),
        IntegerStorage::U64(values.to_vec()),
    ]
}

#[test]
fn range_spec_reads_typed_integer_storage_exactly() {
    let cases = [
        IntegerStorage::I8(vec![2, 3, 4, 5]),
        IntegerStorage::I16(vec![2, 3, 4, 5]),
        IntegerStorage::I32(vec![2, 3, 4, 5]),
        IntegerStorage::I64(vec![2, 3, 4, 5]),
        IntegerStorage::U8(vec![2, 3, 4, 5]),
        IntegerStorage::U16(vec![2, 3, 4, 5]),
        IntegerStorage::U32(vec![2, 3, 4, 5]),
        IntegerStorage::U64(vec![2, 3, 4, 5]),
    ];

    for storage in cases {
        let range = Tensor::new_integer(storage, vec![1, 4]).expect("range");
        let parsed = RangeSpec::parse(&Value::Tensor(range)).expect("typed range");
        assert_eq!(parsed.start_row, 1);
        assert_eq!(parsed.start_col, 2);
        assert_eq!(parsed.end_row, Some(3));
        assert_eq!(parsed.end_col, Some(4));
    }
}

#[test]
fn range_and_sheet_parsers_ignore_poisoned_mirrors_for_every_integer_class() {
    for storage in integer_storages(&[2, 3]) {
        let range = Tensor::new_integer(storage, vec![1, 2]).unwrap();
        let parsed = RangeSpec::parse(&Value::Tensor(range)).unwrap();
        assert_eq!((parsed.start_row, parsed.start_col), (1, 2));
    }
    for storage in integer_storages(&[2]) {
        let sheet = Tensor::new_integer(storage, vec![1, 1]).unwrap();
        assert!(matches!(
            SheetSelector::parse(&Value::Tensor(sheet)).unwrap(),
            SheetSelector::Index(1)
        ));
    }
}

#[test]
fn range_spec_rejects_nonpositive_typed_integer_indices() {
    let range = Tensor::new_integer(IntegerStorage::I16(vec![1, 0]), vec![1, 2]).unwrap();

    assert!(RangeSpec::parse(&Value::Tensor(range)).is_err());
}

#[test]
fn sheet_selector_reads_typed_integer_storage_exactly() {
    let sheet = Tensor::new_integer(IntegerStorage::U16(vec![3]), vec![1, 1]).unwrap();

    match SheetSelector::parse(&Value::Tensor(sheet)).unwrap() {
        SheetSelector::Index(index) => assert_eq!(index, 2),
        SheetSelector::Name(name) => panic!("expected sheet index, got {name}"),
    }
}

#[test]
fn sheet_selector_rejects_invalid_integer_and_double_values() {
    let zero = Tensor::new_integer(IntegerStorage::U16(vec![0]), vec![1, 1]).unwrap();
    assert!(SheetSelector::parse(&Value::Tensor(zero)).is_err());
    assert!(SheetSelector::parse(&Value::Num(1.0e300)).is_err());
}

#[test]
fn data_range_uses_documented_row_grammar_and_exact_integer_storage() {
    for storage in integer_storages(&[2, 5]) {
        let value = Value::Tensor(Tensor::new_integer(storage, vec![1, 2]).unwrap());
        let range = RangeSpec::parse_data_range(&value).unwrap();
        assert_eq!(range.start_row, 1);
        assert_eq!(range.start_col, 0);
        assert_eq!(range.end_row, Some(4));
        assert_eq!(range.end_col, None);
    }
    let scalar = Value::Int(runmat_value::IntValue::U64(3));
    let range = RangeSpec::parse_data_range(&scalar).unwrap();
    assert_eq!(range.start_row, 2);
    assert_eq!(range.end_row, None);
    let disjoint = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U8(vec![1, 2, 4, 5]), vec![2, 2]).unwrap(),
    );
    assert!(RangeSpec::parse_data_range(&disjoint).is_err());
    let column =
        Value::Tensor(Tensor::new_integer(IntegerStorage::U8(vec![1, 2]), vec![2, 1]).unwrap());
    assert!(RangeSpec::parse_data_range(&column).is_err());
    let floating_scalar = Value::Tensor(Tensor::new(vec![3.0], vec![1, 1]).unwrap());
    let range = RangeSpec::parse_data_range(&floating_scalar).unwrap();
    assert_eq!(range.start_row, 2);
    assert_eq!(range.end_row, None);
    let textual = RangeSpec::parse_data_range(&Value::from("A2:B5")).unwrap();
    assert_eq!(textual.start_row, 1);
    assert_eq!(textual.start_col, 0);
    assert_eq!(textual.end_row, Some(4));
    assert_eq!(textual.end_col, Some(1));
}

#[test]
fn expected_num_variables_is_positive_for_every_integer_class() {
    for storage in integer_storages(&[2]) {
        let mut options = ReadTableOptions::default();
        options
            .apply(
                "ExpectedNumVariables",
                &Value::Tensor(Tensor::new_integer(storage, vec![1, 1]).unwrap()),
            )
            .unwrap();
        assert_eq!(options.num_variables, Some(2));
    }
    let mut options = ReadTableOptions::default();
    assert!(options
        .apply(
            "ExpectedNumVariables",
            &Value::Int(runmat_value::IntValue::U8(0)),
        )
        .is_err());
}

#[test]
fn detect_boolean_controls_require_exact_zero_or_one() {
    for storage in integer_storages(&[1]) {
        let value = Value::Tensor(Tensor::new_integer(storage, vec![1, 1]).unwrap());
        assert!(zero_one_bool_scalar(&value, "ReadVariableNames").unwrap());
    }
    assert!(zero_one_bool_scalar(&Value::Int(runmat_value::IntValue::I8(-1)), "flag").is_err());
    assert!(zero_one_bool_scalar(&Value::Num(2.0), "flag").is_err());
    assert!(zero_one_bool_scalar(&Value::from("on"), "flag").is_err());
}

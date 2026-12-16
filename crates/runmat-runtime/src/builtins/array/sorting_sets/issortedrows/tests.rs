use super::*;
use futures::executor::block_on;
use runmat_value::IntegerComplexStorage;
use runmat_value::{CellArray, IntValue, StringArray, Tensor};

fn builtin(value: Value, rest: Vec<Value>) -> crate::BuiltinResult<Value> {
    block_on(issortedrows_builtin(
        value,
        crate::builtins::common::test_support::builtin_arguments(rest),
    ))
}

fn directions(values: &[&str]) -> Value {
    Value::Cell(
        CellArray::new(
            values.iter().map(|value| Value::from(*value)).collect(),
            1,
            values.len(),
        )
        .unwrap(),
    )
}

#[test]
fn issortedrows_compares_typed_complex_uint64_exactly() {
    let sorted = ComplexTensor::new_integer(
        IntegerComplexStorage::new(
            IntegerStorage::U64(vec![u64::MAX - 1, u64::MAX]),
            IntegerStorage::U64(vec![1, 0]),
        )
        .unwrap(),
        vec![2, 1],
    )
    .unwrap();
    assert_eq!(
        builtin(Value::ComplexTensor(sorted), vec![]).unwrap(),
        Value::Bool(true)
    );
}

#[test]
fn issortedrows_detects_sorted_and_unsorted_numeric_rows() {
    let sorted = Value::Tensor(Tensor::new(vec![1.0, 2.0, 1.0, 3.0], vec![2, 2]).unwrap());
    assert_eq!(builtin(sorted, Vec::new()).unwrap(), Value::Bool(true));
    let unsorted = Value::Tensor(Tensor::new(vec![2.0, 1.0, 1.0, 3.0], vec![2, 2]).unwrap());
    assert_eq!(builtin(unsorted, Vec::new()).unwrap(), Value::Bool(false));
    assert_eq!(
        builtin(Value::Num(1.0), Vec::new()).unwrap(),
        Value::Bool(true)
    );
    let row = Tensor::new_integer(IntegerStorage::I16(vec![3, 2, 1]), vec![3]).unwrap();
    assert_eq!(
        builtin(Value::Tensor(row), Vec::new()).unwrap(),
        Value::Bool(true)
    );
}

#[test]
fn issortedrows_supports_all_direction_modes_exactly_for_wide_integers() {
    let ascending = Tensor::new_integer(
        IntegerStorage::U64(vec![0, 9_007_199_254_740_993, u64::MAX, 4, 3, 2]),
        vec![3, 2],
    )
    .unwrap();
    assert_eq!(
        builtin(
            Value::Tensor(ascending.clone()),
            vec![Value::from("strictascend")]
        )
        .unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        builtin(
            Value::Tensor(ascending.clone()),
            vec![Value::from("monotonic")]
        )
        .unwrap(),
        Value::Bool(true)
    );
    let descending = Tensor::new_integer(
        IntegerStorage::U64(vec![u64::MAX, 9_007_199_254_740_993, 0, 2, 3, 4]),
        vec![3, 2],
    )
    .unwrap();
    assert_eq!(
        builtin(
            Value::Tensor(descending),
            vec![Value::from("strictmonotonic")]
        )
        .unwrap(),
        Value::Bool(true)
    );
    let duplicate = Tensor::new_integer(IntegerStorage::I64(vec![1, 1, 2, 2]), vec![2, 2]).unwrap();
    assert_eq!(
        builtin(Value::Tensor(duplicate), vec![Value::from("strictascend")]).unwrap(),
        Value::Bool(false)
    );
}

#[test]
fn issortedrows_accepts_every_integer_class_for_data_and_columns() {
    let data = vec![
        IntegerStorage::I8(vec![1, 2]),
        IntegerStorage::I16(vec![1, 2]),
        IntegerStorage::I32(vec![1, 2]),
        IntegerStorage::I64(vec![1, 2]),
        IntegerStorage::U8(vec![1, 2]),
        IntegerStorage::U16(vec![1, 2]),
        IntegerStorage::U32(vec![1, 2]),
        IntegerStorage::U64(vec![1, 2]),
    ];
    let columns = vec![
        IntegerStorage::I8(vec![1]),
        IntegerStorage::I16(vec![1]),
        IntegerStorage::I32(vec![1]),
        IntegerStorage::I64(vec![1]),
        IntegerStorage::U8(vec![1]),
        IntegerStorage::U16(vec![1]),
        IntegerStorage::U32(vec![1]),
        IntegerStorage::U64(vec![1]),
    ];
    for (data, column) in data.into_iter().zip(columns) {
        let data = Tensor::new_integer(data, vec![2, 1]).unwrap();
        let column = Tensor::new_integer(column, vec![1, 1]).unwrap();
        assert_eq!(
            builtin(
                Value::Tensor(data),
                vec![Value::Tensor(column), Value::from("strictascend")]
            )
            .unwrap(),
            Value::Bool(true)
        );
    }
}

#[test]
fn issortedrows_supports_typed_columns_and_per_column_directions() {
    let values =
        Tensor::new_integer(IntegerStorage::I64(vec![3, 2, 1, 1, 1, 2]), vec![3, 2]).unwrap();
    let columns = Tensor::new_integer(IntegerStorage::U64(vec![1, 2]), vec![1, 2]).unwrap();
    assert_eq!(
        builtin(
            Value::Tensor(values),
            vec![Value::Tensor(columns), directions(&["descend", "ascend"])]
        )
        .unwrap(),
        Value::Bool(true)
    );
}

#[test]
fn explicit_directions_override_column_signs_and_validate_list_length() {
    let values = Tensor::new_integer(IntegerStorage::I16(vec![2, 1, 1, 2]), vec![2, 2]).unwrap();
    let columns = Tensor::new_integer(IntegerStorage::I8(vec![-1, 2]), vec![1, 2]).unwrap();
    assert_eq!(
        builtin(
            Value::Tensor(values.clone()),
            vec![Value::Tensor(columns.clone())]
        )
        .unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        builtin(
            Value::Tensor(values.clone()),
            vec![
                Value::Tensor(columns.clone()),
                directions(&["ascend", "ascend"])
            ]
        )
        .unwrap(),
        Value::Bool(false)
    );
    let error = builtin(
        Value::Tensor(values),
        vec![
            Value::Tensor(columns),
            directions(&["ascend", "ascend", "descend"]),
        ],
    )
    .expect_err("direction length mismatch");
    assert_eq!(error.identifier(), ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn issortedrows_strict_modes_reject_missing_and_excess_outputs() {
    let values = Tensor::new(vec![1.0, f64::NAN], vec![2, 1]).unwrap();
    assert_eq!(
        builtin(Value::Tensor(values), vec![Value::from("strictascend")]).unwrap(),
        Value::Bool(false)
    );
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let error =
        builtin(Value::Int(IntValue::I8(1)), Vec::new()).expect_err("excess output must reject");
    assert_eq!(error.identifier(), ERROR_INVALID_ARGUMENT.identifier);
}

#[test]
fn issortedrows_direction_string_arrays_match_cell_arrays() {
    let values =
        Tensor::new_integer(IntegerStorage::I32(vec![3, 2, 1, 1, 1, 2]), vec![3, 2]).unwrap();
    let directions = Value::StringArray(
        StringArray::new(
            vec!["descend".to_string(), "ascend".to_string()],
            vec![1, 2],
        )
        .unwrap(),
    );
    assert_eq!(
        builtin(Value::Tensor(values), vec![directions]).unwrap(),
        Value::Bool(true)
    );
}

#[test]
fn resident_input_is_mode_gated_before_exact_gather() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let tensor = Tensor::new_integer(
            IntegerStorage::U64(vec![0, 9_007_199_254_740_993, u64::MAX]),
            vec![3, 1],
        )
        .unwrap();
        let handle = gpu_helpers::upload_tensor(provider, &tensor).unwrap();
        {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
            let error = builtin(Value::GpuTensor(handle.clone()), Vec::new())
                .expect_err("MATLAB mode must reject interactive GPU input");
            assert_eq!(error.identifier(), GPU_INPUT_EXTENSION.error_identifier);
        }
        {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
            assert_eq!(
                builtin(Value::GpuTensor(handle), Vec::new()).unwrap(),
                Value::Bool(true)
            );
        }
    });
}

#[test]
fn public_dispatch_does_not_gather_away_issortedrows_resident_gate() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let tensor = Tensor::new_integer(
            IntegerStorage::U64(vec![0, 9_007_199_254_740_993, u64::MAX]),
            vec![3, 1],
        )
        .unwrap();
        let handle = gpu_helpers::upload_tensor(provider, &tensor).unwrap();
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = crate::dispatcher::call_builtin("issortedrows", &[Value::GpuTensor(handle)])
            .expect_err("public dispatch must preserve the resident compatibility gate");
        assert_eq!(error.identifier(), GPU_INPUT_EXTENSION.error_identifier);
    });
}

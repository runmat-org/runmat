use super::*;
use futures::executor::block_on;
use runmat_value::{CellArray, IntegerStorage, Tensor};

fn call(value: Value, selectors: Vec<Value>) -> BuiltinResult<Value> {
    let selectors = crate::execution::RootedValues::new(selectors)
        .expect("ordinary size fixture arguments")
        .into();
    block_on(size_builtin(value, selectors))
}

fn assert_row(value: Value, expected: &[f64]) {
    let Value::Tensor(value) = value else {
        panic!("expected tensor")
    };
    assert_eq!(value.shape(), [1, expected.len()]);
    assert_eq!(value.materialize_f64(), expected);
}

#[test]
fn full_scalar_vector_and_variadic_queries_are_distinct() {
    let tensor = Tensor::new(vec![0.0; 24], vec![2, 3, 4]).unwrap();
    assert_row(
        call(Value::Tensor(tensor.clone()), vec![]).unwrap(),
        &[2.0, 3.0, 4.0],
    );
    assert_eq!(
        call(Value::Tensor(tensor.clone()), vec![Value::Num(2.0)]).unwrap(),
        Value::Num(3.0)
    );
    let dims = Tensor::new(vec![1.0, 3.0], vec![1, 2]).unwrap();
    assert_row(
        call(Value::Tensor(tensor.clone()), vec![Value::Tensor(dims)]).unwrap(),
        &[2.0, 4.0],
    );
    assert_row(
        call(
            Value::Tensor(tensor),
            vec![Value::Num(1.0), Value::Num(3.0)],
        )
        .unwrap(),
        &[2.0, 4.0],
    );
}

#[test]
fn multiple_outputs_collapse_remaining_dimensions() {
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let tensor = Tensor::new(vec![0.0; 60], vec![3, 4, 5]).unwrap();
    assert_eq!(
        call(Value::Tensor(tensor), vec![]).unwrap(),
        Value::output_list(vec![Value::Num(3.0), Value::Num(20.0)])
    );
}

#[test]
fn one_output_omits_trailing_singleton_dimensions() {
    let tensor = Tensor::new(vec![0.0; 6], vec![2, 3, 1, 1]).unwrap();
    assert_row(call(Value::Tensor(tensor), vec![]).unwrap(), &[2.0, 3.0]);
}

#[test]
fn selected_multiple_outputs_must_match_query_count() {
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let tensor = Tensor::new(vec![0.0; 24], vec![2, 3, 4]).unwrap();
    let dims = Tensor::new(vec![1.0, 3.0], vec![1, 2]).unwrap();
    assert_eq!(
        call(Value::Tensor(tensor.clone()), vec![Value::Tensor(dims)]).unwrap(),
        Value::output_list(vec![Value::Num(2.0), Value::Num(4.0)])
    );
    assert!(call(Value::Tensor(tensor), vec![Value::Num(1.0)]).is_err());
}

#[test]
fn empty_and_wide_integer_selectors_preserve_structural_semantics() {
    let tensor = Tensor::new(vec![0.0; 8], vec![2, 4]).unwrap();
    let empty = Tensor::new(vec![], vec![1, 0]).unwrap();
    assert_row(
        call(Value::Tensor(tensor.clone()), vec![Value::Tensor(empty)]).unwrap(),
        &[],
    );
    let wide =
        Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1]).unwrap();
    assert_eq!(
        call(Value::Tensor(tensor), vec![Value::Tensor(wide)]).unwrap(),
        Value::Num(1.0)
    );
}

#[test]
fn cell_table_and_resident_values_use_outer_metadata() {
    let cell = CellArray::new(vec![Value::Num(0.0); 6], 2, 3).unwrap();
    assert_row(call(Value::Cell(cell), vec![]).unwrap(), &[2.0, 3.0]);

    crate::builtins::table::ensure_table_class_registered();
    let table = crate::builtins::table::table_from_columns(
        vec!["A".into(), "B".into()],
        vec![
            Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![3, 1]).unwrap()),
            Value::Tensor(Tensor::new(vec![4.0, 5.0, 6.0], vec![3, 1]).unwrap()),
        ],
    )
    .unwrap();
    assert_row(call(table, vec![]).unwrap(), &[3.0, 2.0]);

    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![7, 9],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .expect("real metadata-only fixture allocation")
        .handle;
    assert_row(call(Value::GpuTensor(handle), vec![]).unwrap(), &[7.0, 9.0]);
}

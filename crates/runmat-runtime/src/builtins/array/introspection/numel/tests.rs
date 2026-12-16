use super::*;
use futures::executor::block_on;
use runmat_value::{CellArray, CharArray, IntegerStorage, Tensor};

fn call(value: Value, selectors: Vec<Value>) -> BuiltinResult<Value> {
    let selectors = crate::execution::RootedValues::new(selectors)
        .expect("ordinary numel fixture arguments")
        .into();
    block_on(numel_builtin(value, selectors))
}

#[test]
fn counts_arrays_cells_characters_tables_and_resident_shapes() {
    let tensor = Tensor::new(vec![0.0; 24], vec![2, 3, 4]).unwrap();
    assert_eq!(
        call(Value::Tensor(tensor), vec![]).unwrap(),
        Value::Num(24.0)
    );
    let cell = CellArray::new(vec![Value::Num(0.0); 6], 2, 3).unwrap();
    assert_eq!(call(Value::Cell(cell), vec![]).unwrap(), Value::Num(6.0));
    let chars = CharArray::from_unicode_scalars("RunMat".chars().collect(), 1, 6).unwrap();
    assert_eq!(
        call(Value::CharArray(chars), vec![]).unwrap(),
        Value::Num(6.0)
    );

    crate::builtins::table::ensure_table_class_registered();
    let table = crate::builtins::table::table_from_columns(
        vec!["A".into(), "B".into()],
        vec![
            Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![3, 1]).unwrap()),
            Value::Tensor(Tensor::new(vec![4.0, 5.0, 6.0], vec![3, 1]).unwrap()),
        ],
    )
    .unwrap();
    assert_eq!(call(table, vec![]).unwrap(), Value::Num(6.0));

    let handle = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            vec![8, 9],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .expect("real metadata-only fixture allocation")
        .handle;
    assert_eq!(
        call(Value::GpuTensor(handle), vec![]).unwrap(),
        Value::Num(72.0)
    );
}

#[test]
fn selector_extension_is_gated_and_exact() {
    let tensor = Tensor::new(vec![0.0; 24], vec![2, 3, 4]).unwrap();
    let strict = crate::compatibility::push_runmat_extensions_enabled(false);
    assert!(call(Value::Tensor(tensor.clone()), vec![Value::Num(1.0)]).is_err());
    drop(strict);

    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    assert_eq!(
        call(
            Value::Tensor(tensor.clone()),
            vec![Value::Num(1.0), Value::Num(3.0)],
        )
        .unwrap(),
        Value::Num(8.0)
    );
    let selectors = Tensor::new_integer(
        IntegerStorage::U64(vec![1, 9_007_199_254_740_993]),
        vec![1, 2],
    )
    .unwrap();
    assert_eq!(
        call(Value::Tensor(tensor), vec![Value::Tensor(selectors)]).unwrap(),
        Value::Num(2.0)
    );
}

#[test]
fn rejects_empty_selector_and_excess_outputs() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let empty = Tensor::new(vec![], vec![1, 0]).unwrap();
    assert!(call(Value::Num(1.0), vec![Value::Tensor(empty)]).is_err());
    let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    assert!(call(Value::Num(1.0), vec![]).is_err());
}

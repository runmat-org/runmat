use super::*;
use runmat_execution::Digest;
use runmat_value::{
    CellArray, CharArray, ComplexTensor, LogicalArray, SparseTensor, StringArray, Tensor,
};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn borrowed_facts_preserve_canonical_bytes_and_decline_unfunded_trees() {
    let mut values = vec![
        Value::Num(1.0),
        Value::Complex(2.0, 3.0),
        Value::Bool(true),
        Value::String("not fact payload".into()),
    ];
    for dims in [vec![], vec![1, 1], vec![0, 2], vec![2, 3]] {
        let len = dims.iter().product();
        values.push(Value::Tensor(
            Tensor::from_f32(vec![0.0; len], dims.clone()).unwrap(),
        ));
        values.push(Value::ComplexTensor(
            ComplexTensor::new(vec![(0.0, 1.0); len], dims).unwrap(),
        ));
    }
    values.extend([
        Value::SparseTensor(SparseTensor::zeros(0, 3)),
        Value::SparseTensor(SparseTensor::zeros_complex_f32(2, 3)),
        Value::Int(IntValue::I8(-1)),
        Value::Int(IntValue::I16(-2)),
        Value::Int(IntValue::I32(-3)),
        Value::Int(IntValue::I64(-4)),
        Value::Int(IntValue::U8(1)),
        Value::Int(IntValue::U16(2)),
        Value::Int(IntValue::U32(3)),
        Value::Int(IntValue::U64(4)),
        Value::CharArray(CharArray::new_row("x💡")),
        Value::LogicalArray(LogicalArray::new(vec![1, 0], vec![1, 2]).unwrap()),
        Value::StringArray(StringArray::new(vec!["x".into()], vec![1, 1]).unwrap()),
    ]);
    let borrowed = BorrowedValueFacts::new(FunctionArgumentView::from_slice(&values)).unwrap();
    let owned: Vec<_> = values.iter().map(value_fact).collect();
    assert_eq!(
        serde_json::to_vec(&borrowed).unwrap(),
        serde_json::to_vec(&owned).unwrap()
    );
    assert_eq!(
        Digest::sha256_serialized(&borrowed).unwrap(),
        Digest::sha256_serialized(&owned).unwrap()
    );
    let references: Vec<_> = values.iter().collect();
    let native = BorrowedValueFacts::from_references(&references).unwrap();
    assert_eq!(
        serde_json::to_vec(&native).unwrap(),
        serde_json::to_vec(&owned).unwrap()
    );
    assert_eq!(
        Digest::sha256_serialized(&native).unwrap(),
        Digest::sha256_serialized(&owned).unwrap()
    );
    let nested = [Value::Cell(
        CellArray::new(vec![Value::Num(1.0)], 1, 1).unwrap(),
    )];
    assert!(BorrowedValueFacts::new(FunctionArgumentView::from_slice(&nested)).is_none());
    assert!(BorrowedValueFacts::from_references(&[&nested[0]]).is_none());
    assert!(BorrowedValueFacts::new(FunctionArgumentView::from_slice(&[])).is_some());
}

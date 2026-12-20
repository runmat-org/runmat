use super::*;
use runmat_value::StructArray;

fn call(value: Value) -> BuiltinResult<Value> {
    struct2cell_builtin(
        value,
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    )
}

#[test]
fn scalar_structure_gives_a_field_column() {
    let mut structure = runmat_value::UnboundedStructValueBuilder::new();
    structure.fields.insert("x".into(), Value::Num(1.0));
    structure.fields.insert("title".into(), Value::from("t"));
    let Value::Cell(cell) = call(Value::Struct(structure.finish())).unwrap() else {
        panic!("cell output")
    };
    assert_eq!(cell.shape(), &[2, 1]);
    assert_eq!(cell.get(0, 0).unwrap(), Value::Num(1.0));
}

#[test]
fn structure_array_puts_fields_first() {
    let elements = (1..=3)
        .map(|index| {
            let mut element = runmat_value::UnboundedStructValueBuilder::new();
            element.fields.insert("a".into(), Value::Num(index as f64));
            element
                .fields
                .insert("b".into(), Value::Num(10.0 * index as f64));
            element.finish()
        })
        .collect();
    let array = StructArray::new(elements, vec![1, 3]).unwrap();
    let Value::Cell(cell) = call(Value::StructArray(array)).unwrap() else {
        panic!("cell output")
    };
    assert_eq!(cell.shape(), &[2, 1, 3]);
    let values: Vec<_> = (0..6).map(|index| cell.data()[index].clone()).collect();
    assert_eq!(values[2], Value::Num(2.0));
    assert_eq!(values[5], Value::Num(30.0));
}

#[test]
fn non_structure_input_is_rejected() {
    let error = call(Value::Num(1.0)).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:struct2cell:InvalidInput"));
}

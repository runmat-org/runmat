use super::*;
use runmat_value::{CellArray, StructArray, Value};

#[test]
fn extension_value_kind_does_not_alias_structure_arrays_with_scalar_structures() {
    let mut first = runmat_value::UnboundedStructValueBuilder::new();
    first.insert("payload", Value::Num(1.0));
    let mut second = runmat_value::UnboundedStructValueBuilder::new();
    second.insert("payload", Value::Num(2.0));
    let second = second.finish();
    let first = first.finish();
    let array = StructArray::with_fields(
        vec!["payload".into()],
        vec![first.clone(), second.clone()],
        vec![2, 1],
    )
    .expect("structure array");

    assert_eq!(
        classify(&Value::Struct(first.clone())),
        RunMatValueKind::Structure
    );
    assert_eq!(
        classify(&Value::StructArray(array)),
        RunMatValueKind::Unknown
    );

    let cell = CellArray::new(vec![Value::Struct(first), Value::Struct(second)], 2, 1)
        .expect("cell of structures");
    assert_eq!(classify(&Value::Cell(cell)), RunMatValueKind::Cell);
}

use super::*;

#[test]
fn nested_transient_sequence_is_not_storable() {
    let value = Value::Cell(
        runmat_value::CellArray::new(vec![Value::output_list(vec![Value::Num(1.0)])], 1, 1)
            .unwrap(),
    );
    assert_eq!(
        validate_storable_value(&value).unwrap_err().identifier(),
        Some("RunMat:TransientSequenceNotStorable")
    );

    let closure = Value::Closure(runmat_value::Closure::from_data(
        runmat_value::ClosureData {
            lexical_environment: None,
            function_name: "synthetic_callback".into(),
            binding: None,
            source_role: runmat_types::FunctionSourceRole::Unknown,
            source_file: None,
            captures: vec![Value::output_list(Vec::new())].into(),
        },
    ));
    assert_eq!(
        validate_storable_value(&closure).unwrap_err().identifier(),
        Some("RunMat:TransientSequenceNotStorable")
    );
}

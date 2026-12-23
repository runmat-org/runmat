use super::*;
use runmat_value::StringArray;

#[test]
fn string_shape_and_output_bound() {
    assert_eq!(
        is_string_scalar_builtin(Value::String("x".into())).unwrap(),
        Value::Bool(true)
    );
    let vector = StringArray::new(vec!["a".into(), "b".into()], vec![1, 2]).unwrap();
    assert_eq!(
        is_string_scalar_builtin(Value::StringArray(vector)).unwrap(),
        Value::Bool(false)
    );
    assert_eq!(
        is_string_scalar_builtin(Value::Num(1.0)).unwrap(),
        Value::Bool(false)
    );
    let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let error =
        is_string_scalar_builtin(Value::String("x".into())).expect_err("fixed output bound");
    assert_eq!(
        error.identifier(),
        IS_STRING_SCALAR_ERROR_TOO_MANY_OUTPUTS.identifier
    );
}

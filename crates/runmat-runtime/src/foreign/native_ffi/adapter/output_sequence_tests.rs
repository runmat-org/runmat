use super::*;

#[test]
fn requested_native_outputs_preserve_zero_one_and_many_cardinalities() {
    let source = vec![Value::Num(1.0), Value::Num(2.0), Value::Num(3.0)];
    assert!(requested_output_sequence(source.clone(), 0)
        .expect("zero outputs")
        .is_empty());
    assert_eq!(
        requested_output_sequence(source.clone(), 1)
            .expect("one output")
            .into_output_storage()
            .as_slice(),
        &[Value::Num(1.0)]
    );
    assert_eq!(
        requested_output_sequence(source.clone(), 3)
            .expect("three outputs")
            .into_output_storage()
            .as_slice(),
        source.as_slice()
    );
    assert!(requested_output_sequence(vec![Value::Num(1.0)], 2).is_err());
}

#[test]
fn nargout_zero_returns_the_first_declared_output_or_none() {
    // calllib(lib, voidfn); returns nothing; calllib(lib, addfn); sets ans.
    assert_eq!(nargout_zero_selection(0, 0), 0);
    assert_eq!(nargout_zero_selection(0, 1), 1);
    assert_eq!(nargout_zero_selection(0, 3), 1);
    // An explicit request is kept and checked against the declaration.
    assert_eq!(nargout_zero_selection(1, 0), 1);
    assert_eq!(nargout_zero_selection(2, 3), 2);
}

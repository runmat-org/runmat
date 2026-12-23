use super::*;

#[test]
fn returns_one_character_and_rejects_excess_outputs() {
    let Value::CharArray(value) = newline_builtin(None).expect("newline") else {
        panic!("newline must return a character array");
    };
    assert_eq!(value.shape(), &[1, 1]);
    assert_eq!(value.data(), &[Utf16CodeUnit::from_raw(10)]);
    let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let error = newline_builtin(None).expect_err("fixed output bound");
    assert_eq!(
        error.identifier(),
        NEWLINE_ERROR_TOO_MANY_OUTPUTS.identifier
    );
}

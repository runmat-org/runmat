use super::*;
use runmat_value::StringArray;

#[test]
fn namelengthmax_returns_current_identifier_limit() {
    assert_eq!(
        namelengthmax_builtin(crate::builtins::common::test_support::builtin_arguments(
            Vec::new()
        ))
        .expect("namelengthmax"),
        Value::Num(2048.0)
    );
}

#[test]
fn namelengthmax_rejects_arguments() {
    assert!(
        namelengthmax_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::Num(1.0)]
        ))
        .is_err()
    );
}

#[test]
fn iskeyword_lists_keywords_as_cell_column() {
    let Value::Cell(cell) = iskeyword_builtin(
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    )
    .expect("iskeyword") else {
        panic!("expected cell")
    };
    assert_eq!(cell.shape, vec![20, 1]);
    assert_eq!(
        cell.data().first(),
        Some(&Value::CharArray(CharArray::new_row("break")))
    );
    assert_eq!(
        cell.data().last(),
        Some(&Value::CharArray(CharArray::new_row("while")))
    );
}

#[test]
fn iskeyword_accepts_string_scalar_and_char_vector() {
    assert_eq!(
        iskeyword_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::String("for".to_string().into())]
        ))
        .expect("keyword"),
        Value::Bool(true)
    );
    assert_eq!(
        iskeyword_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::CharArray(CharArray::new_row("plot"))]
        ))
        .expect("keyword"),
        Value::Bool(false)
    );
    assert_eq!(
        iskeyword_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::StringArray(
                StringArray::new(vec!["end".to_string()], vec![1, 1]).expect("string")
            )]
        ))
        .expect("keyword"),
        Value::Bool(true)
    );
}

#[test]
fn iskeyword_rejects_non_scalar_text_and_other_values() {
    assert!(
        iskeyword_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::StringArray(
                StringArray::new(vec!["for".to_string(), "end".to_string()], vec![1, 2])
                    .expect("string array")
            )]
        ))
        .is_err()
    );
    assert!(
        iskeyword_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::Num(1.0)]
        ))
        .is_err()
    );
}

#[test]
fn identifier_errors_use_their_declared_public_descriptors() {
    let length = namelengthmax_builtin(crate::builtins::common::test_support::builtin_arguments(
        vec![Value::Num(1.0)],
    ))
    .unwrap_err();
    assert_eq!(
        length.identifier(),
        ERROR_NAMELENGTHMAX_ARG_COUNT.identifier
    );
    let predicate = iskeyword_builtin(crate::builtins::common::test_support::builtin_arguments(
        vec![Value::Num(1.0)],
    ))
    .unwrap_err();
    assert_eq!(predicate.identifier(), ERROR_ISKEYWORD_TEXT.identifier);
}

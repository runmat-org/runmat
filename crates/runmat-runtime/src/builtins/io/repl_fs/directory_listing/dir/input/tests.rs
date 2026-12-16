use super::*;

#[test]
fn path_text_uses_effective_rank_without_flattening_pages() {
    for (shape, valid) in [
        (vec![1, 2, 1], true),
        (vec![1, 1, 2], false),
        (vec![2, 1], false),
    ] {
        let value = Value::CharArray(
            runmat_value::CharArray::from_unicode_scalars_with_shape(vec!['a', 'b'], shape)
                .unwrap(),
        );
        assert_eq!(
            text(&value, &runmat_builtins::DIR_ERROR_NAME).is_ok(),
            valid
        );
    }
    let empty = Value::CharArray(
        runmat_value::CharArray::from_unicode_scalars_with_shape(vec![], vec![0, 0]).unwrap(),
    );
    assert!(text(&empty, &runmat_builtins::DIR_ERROR_NAME).is_err());
}

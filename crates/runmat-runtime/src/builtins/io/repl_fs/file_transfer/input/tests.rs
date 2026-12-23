use super::*;

#[test]
fn transfer_text_admission_preserves_rows_and_rejects_pages() {
    for (builtin, descriptor) in [
        ("copyfile", &runmat_builtins::COPYFILE_ERROR_SOURCE_ARG),
        ("movefile", &runmat_builtins::MOVEFILE_ERROR_SOURCE_ARG),
    ] {
        for (shape, valid) in [(vec![1, 2, 1], true), (vec![1, 1, 2], false)] {
            let value = Value::CharArray(
                runmat_value::CharArray::from_unicode_scalars_with_shape(vec!['a', 'b'], shape)
                    .unwrap(),
            );
            assert_eq!(text(&value, descriptor, builtin).is_ok(), valid);
        }
    }
}

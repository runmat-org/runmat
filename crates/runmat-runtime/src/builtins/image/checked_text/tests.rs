use super::*;

#[test]
fn rejects_numeric_and_logical_filename_coercions() {
    assert_eq!(scalar_text(&Value::Num(42.0)).unwrap(), None);
    assert_eq!(scalar_text(&Value::Bool(true)).unwrap(), None);
    assert_eq!(
        scalar_text(&Value::String("part.png".into())).unwrap(),
        Some("part.png".into())
    );
    let supplementary = runmat_value::CharArray::new_row("🦀.png");
    assert_eq!(
        scalar_text(&Value::CharArray(supplementary))
            .unwrap()
            .as_deref(),
        Some("🦀.png")
    );
    let malformed = runmat_value::CharArray::from_code_units(
        vec![runmat_value::Utf16CodeUnit::from_raw(0xd800)],
        1,
        1,
    )
    .unwrap();
    assert!(scalar_text(&Value::CharArray(malformed)).is_err());
}

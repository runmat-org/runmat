use super::*;
use runmat_value::CharArray;

fn error(message: String) -> RuntimeError {
    crate::build_runtime_error(message).build()
}

#[test]
fn scalar_text_distinguishes_pages_from_trailing_singletons() {
    let page = Value::CharArray(
        CharArray::from_unicode_scalars_with_shape(vec!['a', 'b'], vec![1, 1, 2]).unwrap(),
    );
    assert!(scalar_text(&page, "title", error).is_err());
    let row = Value::CharArray(
        CharArray::from_unicode_scalars_with_shape(vec!['a', 'b'], vec![1, 2, 1]).unwrap(),
    );
    assert_eq!(scalar_text(&row, "title", error).unwrap(), "ab");
    let malformed = Value::CharArray(
        CharArray::from_code_units(vec![runmat_value::Utf16CodeUnit::from_raw(0xd800)], 1, 1)
            .unwrap(),
    );
    let failure = try_scalar_text(&malformed, "title", error).unwrap_err();
    assert!(failure
        .source
        .as_deref()
        .unwrap()
        .downcast_ref::<runmat_value::Utf16DecodeError>()
        .is_some());
    assert!(try_scalar_text(&Value::Num(1.0), "title", error)
        .unwrap()
        .is_none());
}

#[test]
fn filter_rows_preserve_pattern_description_pairs_and_reject_pages() {
    let values = vec![
        Value::from("*.m"),
        Value::from("Scripts"),
        Value::from("*.mat"),
        Value::from("Data"),
    ];
    let rows = CellArray::new_with_shape(values.clone(), vec![2, 2, 1]).unwrap();
    let filters = parse_filter_cell(&rows, error).unwrap();
    assert_eq!(filters[0].patterns, vec!["*.m"]);
    assert_eq!(filters[0].description.as_deref(), Some("Scripts"));
    assert_eq!(filters[1].patterns, vec!["*.mat"]);
    assert_eq!(filters[1].description.as_deref(), Some("Data"));
    let pages = CellArray::new_with_shape(values, vec![1, 2, 2]).unwrap();
    assert!(parse_filter_cell(&pages, error).is_err());
}

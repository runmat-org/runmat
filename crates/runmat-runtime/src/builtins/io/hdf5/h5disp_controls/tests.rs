use super::*;

#[test]
fn documented_forms_and_invalid_suffixes() {
    let text = |value: &str| Value::String(value.to_string().into());
    let base = parse(crate::call::FunctionArgumentView::from_slice(&[])).unwrap();
    assert_eq!(base.location, "/");
    assert_eq!(base.mode, H5DispMode::Simple);
    assert!(base.text_encoding.is_none());
    let minimal = parse(crate::call::FunctionArgumentView::from_slice(&[
        text("/data"),
        text("min"),
    ]))
    .unwrap();
    assert_eq!(minimal.location, "/data");
    assert_eq!(minimal.mode, H5DispMode::Min);
    let encoded = parse(crate::call::FunctionArgumentView::from_slice(&[
        text("TextEncoding"),
        text("UTF-8"),
    ]))
    .unwrap();
    assert_eq!(encoded.location, "/");
    assert_eq!(encoded.text_encoding, Some(H5DispTextEncoding::Utf8));
    let full = parse(crate::call::FunctionArgumentView::from_slice(&[
        text("/data"),
        text("simple"),
        text("TextEncoding"),
        text("UTF-8"),
    ]))
    .unwrap();
    assert_eq!(full.location, "/data");
    assert_eq!(full.mode, H5DispMode::Simple);
    assert!(parse(crate::call::FunctionArgumentView::from_slice(&[
        text("/data"),
        text("not-a-mode")
    ]))
    .is_err());
    assert!(parse(crate::call::FunctionArgumentView::from_slice(&[
        text("/data"),
        text("Other"),
        text("UTF-8")
    ]))
    .is_err());
    assert!(parse(crate::call::FunctionArgumentView::from_slice(&[
        text("TextEncoding"),
        text("Latin-1")
    ]))
    .is_err());
}

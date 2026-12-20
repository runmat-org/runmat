use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn xml_names_preserve_unicode_namespace_and_continuation_characters() {
    for name in [
        "root",
        "ns:node",
        "_value-1.2",
        "温度",
        "e\u{301}",
        "a\u{B7}b",
    ] {
        assert_eq!(XmlName::parse(name).expect("valid XML name").as_str(), name);
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn xml_names_reject_empty_invalid_initial_and_markup_characters() {
    for name in [
        "",
        "1root",
        "-root",
        "\u{301}root",
        "two words",
        "a<b",
        "a/b",
        "a=b",
        "a&b",
    ] {
        assert!(XmlName::parse(name).is_err(), "invalid XML name {name:?}");
    }
}

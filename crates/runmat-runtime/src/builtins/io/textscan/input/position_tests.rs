use super::*;
use futures::executor::block_on;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn chunked_utf8_decode_retains_interior_bom_and_exact_boundary() {
    let mut bytes = vec![b'a'; 4096];
    bytes.extend_from_slice(&[0xEF, 0xBB, 0xBF, b'z']);
    let mut cooperation = TextscanCooperation::new(None);
    let decoded =
        block_on(DecodedFileText::decode(&bytes, "UTF-8", &mut cooperation)).expect("decode");
    assert_eq!(decoded.text.chars().count(), 4098);
    assert!(decoded.text.ends_with("\u{FEFF}z"));
    assert_eq!(
        decoded.byte_offset_for_text_pos(4096).expect("offset"),
        4096
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn initial_bom_only_and_four_byte_boundary_have_exact_offsets() {
    let mut cooperation = TextscanCooperation::new(None);
    let only_bom = block_on(DecodedFileText::decode(
        b"\xef\xbb\xbf",
        "UTF-8",
        &mut cooperation,
    ))
    .expect("BOM only");
    assert!(only_bom.text.is_empty());
    assert_eq!(only_bom.byte_offset_for_text_pos(0).expect("after BOM"), 3);

    let mut bytes = vec![b'a'; 4095];
    bytes.extend_from_slice("😀z".as_bytes());
    let decoded = block_on(DecodedFileText::decode(&bytes, "UTF-8", &mut cooperation))
        .expect("four-byte scalar crosses chunk edge");
    assert!(decoded.text.ends_with("😀z"));
    assert_eq!(decoded.byte_offset_for_text_pos(4095).expect("emoji"), 4095);
    assert_eq!(decoded.byte_offset_for_text_pos(4099).expect("z"), 4099);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn decoded_position_requires_exact_character_boundary_or_endpoint() {
    let mut cooperation = TextscanCooperation::new(None);
    let decoded = block_on(DecodedFileText::decode(
        "éz".as_bytes(),
        "UTF-8",
        &mut cooperation,
    ))
    .expect("decode");
    assert_eq!(decoded.byte_offset_for_text_pos(0).expect("first"), 0);
    assert_eq!(decoded.byte_offset_for_text_pos(2).expect("second"), 2);
    assert_eq!(decoded.byte_offset_for_text_pos(3).expect("endpoint"), 3);
    for invalid in [1, 4, usize::MAX] {
        assert_eq!(
            decoded
                .byte_offset_for_text_pos(invalid)
                .expect_err("invalid position")
                .identifier(),
            TEXTSCAN_ERROR_FILE.identifier,
        );
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn malformed_continuation_run_rejects_without_unbounded_extension() {
    let mut bytes = vec![b'a'; 4095];
    bytes.extend(std::iter::repeat_n(0x80, 8192));
    let mut cooperation = TextscanCooperation::new(None);
    let error = block_on(DecodedFileText::decode(&bytes, "UTF-8", &mut cooperation))
        .expect_err("invalid UTF-8");
    assert_eq!(error.identifier(), TEXTSCAN_ERROR_FILE.identifier);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn bom_selected_utf16_and_windows1252_override_map_source_bytes() {
    let mut cooperation = TextscanCooperation::new(None);
    let utf16 = block_on(DecodedFileText::decode(
        &[0xFF, 0xFE, b'1', 0, b'\n', 0, b'2', 0],
        "UTF-8",
        &mut cooperation,
    ))
    .expect("UTF-16 BOM is honored by the prior decoder contract");
    assert_eq!(utf16.text, "1\n2");
    assert_eq!(utf16.byte_offset_for_text_pos(0).expect("first"), 2);
    assert_eq!(utf16.byte_offset_for_text_pos(2).expect("second"), 6);

    let override_encoding = block_on(DecodedFileText::decode(
        b"\xef\xbb\xbf\xc3\xa9z",
        "windows-1252",
        &mut cooperation,
    ))
    .expect("BOM switches encoding once");
    assert_eq!(override_encoding.text, "éz");
    assert_eq!(override_encoding.byte_offset_for_text_pos(2).expect("z"), 5);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn source_position_is_exact_or_rejected_not_clamped() {
    assert_eq!(checked_source_position(17, 3).expect("valid offset"), 20);
    assert_eq!(
        checked_source_position(u64::MAX, 0).expect("endpoint"),
        u64::MAX
    );
    let error = checked_source_position(u64::MAX, 1).expect_err("overflow");
    assert_eq!(error.identifier(), TEXTSCAN_ERROR_FILE.identifier);
}

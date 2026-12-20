use super::*;

fn decoded(raw: &[u8]) -> BuiltinResult<String> {
    let mut cooperation = XmlCooperation::new(None, XmlOperation::XmlRead);
    futures::executor::block_on(decode_document_bytes(raw, &mut cooperation))
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn utf8_bom_is_retained_in_public_source_but_parser_consumes_it() {
    let text = decoded(b"\xEF\xBB\xBF<?xml version='1.0' encoding='UTF-8'?><root/>")
        .expect("UTF-8 BOM source");
    assert!(text.starts_with('\u{FEFF}'));
    let mut cooperation = XmlCooperation::new(None, XmlOperation::XmlRead);
    let root = futures::executor::block_on(super::super::events::parse_xml_document_with_context(
        &text,
        &mut cooperation,
    ))
    .expect("BOM is ignored by event projection");
    assert_eq!(root.name, "root");
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn utf16_bom_and_declared_legacy_encoding_decode_to_unicode() {
    let le = "<?xml version='1.0' encoding='UTF-16'?><root>温度</root>";
    let mut little = vec![0xFF, 0xFE];
    for unit in le.encode_utf16() {
        little.extend_from_slice(&unit.to_le_bytes());
    }
    let decoded_le = decoded(&little).expect("UTF-16LE source");
    assert_eq!(decoded_le, format!("\u{FEFF}{le}"));
    assert_eq!(decoded(&little[2..]).expect("UTF-16LE signature"), le);

    let be = "<?xml version='1.0' encoding='UTF-16BE'?><root>é</root>";
    let mut big = vec![0xFE, 0xFF];
    for unit in be.encode_utf16() {
        big.extend_from_slice(&unit.to_be_bytes());
    }
    assert_eq!(
        decoded(&big).expect("UTF-16BE source"),
        format!("\u{FEFF}{be}")
    );

    let legacy = b"<?xml version='1.0' encoding='windows-1252'?><root>caf\xE9</root>";
    assert_eq!(
        decoded(legacy).expect("declared legacy encoding"),
        "<?xml version='1.0' encoding='windows-1252'?><root>café</root>"
    );
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn mismatched_or_unsupported_source_encoding_retains_typed_cause() {
    for raw in [
        b"\xEF\xBB\xBF<?xml version='1.0' encoding='UTF-16'?><root/>".as_slice(),
        b"<?xml version='1.0' encoding='not-an-encoding'?><root/>".as_slice(),
        b"<?xml version='1.0'?><root>\xFF</root>".as_slice(),
        b"\x00\x00\xFE\xFF".as_slice(),
    ] {
        let error = decoded(raw).expect_err("invalid encoded source");
        assert!(std::error::Error::source(&error)
            .expect("typed source")
            .downcast_ref::<XmlSourceEncodingError>()
            .is_some());
    }
    let mut wrong_endian = vec![0xFE, 0xFF];
    for unit in "<?xml version='1.0' encoding='UTF-16LE'?><root/>".encode_utf16() {
        wrong_endian.extend_from_slice(&unit.to_be_bytes());
    }
    assert!(decoded(&wrong_endian).is_err());
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn long_declared_source_observes_invocation_cancellation() {
    use crate::execution::{CpuCooperationBudget, CpuCooperationPolicy};
    use runmat_execution::cancellation::CancellationSource;
    use runmat_execution::CancellationReason;
    use std::num::NonZeroU64;

    let source = CancellationSource::new();
    let canceller = source.clone();
    let budget = CpuCooperationBudget::with_test_turn(
        CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
        source.token(),
        move || {
            canceller.cancel(CancellationReason::User);
            Box::pin(async { Ok(()) })
        },
    );
    let mut cooperation = XmlCooperation::with_budget(budget, XmlOperation::XmlRead);
    let mut bytes = b"<?xml version='1.0' encoding='windows-1252'?><root>".to_vec();
    bytes.extend(std::iter::repeat_n(b'x', 16 * 1024));
    bytes.extend_from_slice(b"</root>");
    let error = futures::executor::block_on(decode_document_bytes(&bytes, &mut cooperation))
        .expect_err("source decoding must cooperate");
    assert_eq!(error.identifier(), Some("RunMat:xmlread:Cancelled"));
}

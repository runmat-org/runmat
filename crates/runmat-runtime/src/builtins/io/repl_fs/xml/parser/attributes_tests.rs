use super::*;

fn parse_attributes(raw: &str) -> BuiltinResult<BTreeMap<String, String>> {
    let mut cooperation = XmlCooperation::new(None, XmlOperation::XmlRead);
    futures::executor::block_on(parse(raw.as_bytes(), &mut cooperation))
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn quoted_gt_unicode_names_and_entities_preserve_values() {
    let attrs = parse_attributes(" id='a>b' 温度=\"2 &amp; 3\" ").unwrap();
    assert_eq!(attrs.get("id").map(String::as_str), Some("a>b"));
    assert_eq!(attrs.get("温度").map(String::as_str), Some("2 & 3"));
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn incomplete_duplicate_or_unseparated_attributes_are_rejected() {
    for raw in ["a", "a='x' a='y'", "a='x'b='y'", "a=x", "a='x"] {
        assert!(parse_attributes(raw).is_err(), "invalid: {raw}");
    }
    let mut cooperation = XmlCooperation::new(None, XmlOperation::XmlRead);
    let invalid_name = [b'a', 0x80, 0x80, 0x80, 0x80];
    assert!(futures::executor::block_on(name(&invalid_name, &mut cooperation)).is_err());
}

#[test]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn long_single_attribute_observes_execution_cancellation_during_scan() {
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
    let raw = format!(" id='{}'", "x".repeat(16 * 1024));
    let error = futures::executor::block_on(parse(raw.as_bytes(), &mut cooperation))
        .expect_err("large attribute scan should yield");
    assert_eq!(error.identifier(), Some("RunMat:xmlread:Cancelled"));
}

use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn site_identity_and_outcomes_reject_reserved_or_ambiguous_states() {
    let request = NativeSiteRequest {
        function: 7,
        block: 3,
        position: 2,
        phase: NativeSitePhase::STATEMENT,
        ordinal: 1,
        reserved: 0,
    };
    assert_eq!(request.validate(), Ok(()));
    assert_eq!(NativeSiteOutcome::continue_execution().validate(), Ok(()));
    assert_eq!(NativeSiteOutcome::edge(4).validate(), Ok(()));
    assert_eq!(NativeSiteOutcome::exit().validate(), Ok(()));

    let invalid_request = NativeSiteRequest {
        phase: NativeSitePhase(u32::MAX),
        ..request
    };
    assert_eq!(
        invalid_request.validate().unwrap_err().field,
        "native.site.phase"
    );

    let invalid_outcome = NativeSiteOutcome {
        kind: NativeSiteOutcomeKind::CONTINUE,
        edge: 1,
        flags: 0,
        reserved: 0,
    };
    assert_eq!(
        invalid_outcome.validate().unwrap_err().field,
        "native.site_outcome.edge"
    );
}

use super::*;
use crate::context::host_effect::{
    HostEffectLiveAllocationClaim, HostEffectLiveAllocationKind, HostEffectStageReservation,
    ManagedHostEffectLedger, ManagedHostEffectStageReservation,
};
use std::sync::Arc;

struct TestReservation(Arc<ManagedHostEffectStageReservation>);

impl DiagnosticReservation for TestReservation {
    fn reserve_diagnostic_claim(
        &self,
        bytes: usize,
    ) -> Result<HostEffectLiveAllocationClaim, HostEffectAllocationError> {
        self.0
            .reserve_live_exact_claim(HostEffectLiveAllocationKind::Diagnostic, bytes)
    }
}

#[test]
fn exact_text_length_and_spelling_cover_unicode_and_wide_coordinates() {
    for (token, line, column) in [
        ("?", 1, 2),
        ("not-a-number", 100, 20_000),
        ("α☃", usize::MAX, usize::MAX),
    ] {
        let diagnostic = NumericTokenDiagnostic::new(token, line, column);
        let actual = diagnostic.try_render().expect("bounded diagnostic");
        assert_eq!(diagnostic.requested_text_bytes(), Some(actual.len()));
        assert_eq!(
            actual,
            format!(
                "readmatrix: unable to parse numeric value '{}' on line {} column {}",
                token, line, column
            )
        );
    }
}

#[test]
fn float_and_integer_errors_retain_full_charged_text_code_builtin_until_last_drop() {
    let ledger = ManagedHostEffectLedger::new(4096);
    let stage = ledger.reserve_stage(4096).expect("diagnostic envelope");
    let reservation = TestReservation(stage.clone());
    let options = super::super::ReadMatrixOptions::default();
    for integer in [false, true] {
        let error = if integer {
            super::super::parse_integer_numeric_token_with_reservation(
                "αbad",
                &options,
                runmat_value::NumericDType::U64,
                12,
                options.column_from_source(33),
                Some(&reservation),
            )
            .expect_err("invalid integer token")
        } else {
            super::super::parse_numeric_token_with_reservation(
                "αbad",
                &options,
                12,
                options.column_from_source(33),
                Some(&reservation),
            )
            .expect_err("invalid numeric token")
        };
        assert_eq!(
            error.message(),
            "readmatrix: unable to parse numeric value 'αbad' on line 12 column 34"
        );
        assert_eq!(
            error.identifier(),
            READMATRIX_ERROR_NON_NUMERIC_TOKEN.identifier
        );
        assert_eq!(error.context.builtin.as_deref(), Some(BUILTIN));
        assert!(error.source.is_none());
        assert!(error.retained_diagnostic_allocation.is_some());
        let payload = error.message.capacity()
            + error.identifier.as_ref().map_or(0, String::capacity)
            + error.context.builtin.as_ref().unwrap().capacity();
        assert_eq!(
            ledger.snapshot().live_claimed_bytes,
            (payload + stage.live_claim_metadata_bytes()) as u64
        );
        drop(error);
        assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    }
    drop(reservation);
    drop(stage);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn maximum_opened_extent_plan_covers_full_error_and_fixed_metadata() {
    let opened_extent = "αbad,1\n".len();
    let actual = NumericTokenDiagnostic::new("αbad", 1, 1)
        .requested_text_bytes()
        .unwrap()
        + READMATRIX_ERROR_NON_NUMERIC_TOKEN
            .identifier
            .map_or(0, str::len)
        + BUILTIN.len();
    assert!(NumericTokenDiagnostic::maximum_total_bytes(opened_extent).unwrap() >= actual);
}

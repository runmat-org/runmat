use super::*;

#[test]
fn modal_reduced_sweep_is_gated_on_its_reduced_residual_not_its_truncation_balance() {
    // Cantilever modal -> modal_harmonic, 8 modes: reduced residual ~5e-17, full-space
    // balance 0.0923 from truncation.
    let classified = classify_structural_frequency_quality(
        FrequencyAcceptanceSpace::ModalReduced,
        5.0e-17,
        0.0923,
        1.0e-8,
    );
    assert_eq!(classified.solver_convergence, QualityGate::Pass);
    assert_eq!(classified.result_quality, QualityGate::Pass);
    assert!(classified.quality_reasons.is_empty());

    let unconverged = classify_structural_frequency_quality(
        FrequencyAcceptanceSpace::ModalReduced,
        1.0e-6,
        1.0e-12,
        1.0e-8,
    );
    assert_eq!(unconverged.result_quality, QualityGate::Fail);
    assert_eq!(
        unconverged
            .quality_reasons
            .iter()
            .map(|reason| reason.code)
            .collect::<Vec<_>>(),
        vec![QualityReasonCode::StructuralFrequencyResidualExceeded]
    );
}

#[test]
fn direct_sweep_keeps_the_strict_physical_balance_tolerance() {
    let classified = classify_structural_frequency_quality(
        FrequencyAcceptanceSpace::Direct,
        5.0e-17,
        0.0923,
        1.0e-8,
    );
    assert_eq!(classified.solver_convergence, QualityGate::Pass);
    assert_eq!(classified.result_quality, QualityGate::Fail);
    assert_eq!(
        classified
            .quality_reasons
            .iter()
            .map(|reason| reason.code)
            .collect::<Vec<_>>(),
        vec![QualityReasonCode::StructuralFrequencyBalanceExceeded]
    );
    let accepted = classify_structural_frequency_quality(
        FrequencyAcceptanceSpace::Direct,
        1.0e-12,
        1.0e-9,
        1.0e-8,
    );
    assert_eq!(accepted.result_quality, QualityGate::Pass);
}

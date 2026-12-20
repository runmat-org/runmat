use super::*;
#[test]
fn original_maxwell_precision_and_tolerance_cannot_be_replaced() {
    let mut options = AnalysisMaxwellRunOptions::default();
    assert!(validate_options(&options, options.residual_target).is_ok());
    assert!(validate_options(&options, 1e-9).is_err());
    options.precision_mode = super::super::super::PrecisionMode::Fp32;
    assert!(validate_options(&options, options.residual_target).is_err());
}

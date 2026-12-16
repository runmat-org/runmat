use super::*;
#[test]
fn magnetic_controls_cannot_substitute_residual_or_precision() {
    let mut options = AnalysisMagneticRunOptions {
        residual_target: 1e-8,
        ..Default::default()
    };
    assert!(validate_options(&options, 1e-8).is_ok());
    assert!(validate_options(&options, 1e-9).is_err());
    options.precision_mode = super::super::super::PrecisionMode::Fp32;
    assert!(validate_options(&options, 1e-8).is_err());
}

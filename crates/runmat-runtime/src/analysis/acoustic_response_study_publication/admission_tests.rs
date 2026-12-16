use super::*;
#[test]
fn publication_controls_cannot_substitute_precision_or_residual() {
    let mut options = AnalysisAcousticResponseRunOptions {
        residual_target: 1e-8,
        ..Default::default()
    };
    assert!(validate_options(&options, 1e-8).is_ok());
    assert!(validate_options(&options, 1e-9).is_err());
    options.precision_mode = super::super::super::PrecisionMode::Fp32;
    assert!(validate_options(&options, 1e-8).is_err());
}

use super::*;
#[test]
fn publication_controls_cannot_substitute_schedule_precision_or_residual() {
    let mut options = AnalysisThermalRunOptions {
        snapshot_count: 1,
        residual_warn_threshold: 1e-8,
        ..Default::default()
    };
    assert!(validate_options(&options, ThermalProcedureControl::Steady, 1e-8).is_ok());
    options.snapshot_count = 2;
    assert!(validate_options(&options, ThermalProcedureControl::Steady, 1e-8).is_err());
    assert!(validate_options(
        &options,
        ThermalProcedureControl::BackwardEuler { snapshot_count: 2 },
        1e-8
    )
    .is_ok());
    options.precision_mode = super::super::super::PrecisionMode::Fp32;
    assert!(validate_options(
        &options,
        ThermalProcedureControl::BackwardEuler { snapshot_count: 2 },
        1e-8
    )
    .is_err());
    options.precision_mode = super::super::super::PrecisionMode::Fp64;
    assert!(validate_options(
        &options,
        ThermalProcedureControl::BackwardEuler { snapshot_count: 2 },
        1e-9
    )
    .is_err());
}

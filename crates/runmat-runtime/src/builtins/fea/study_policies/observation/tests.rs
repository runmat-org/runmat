use futures::executor::block_on;

use super::*;

#[test]
fn structural_recovery_quantity_constructors_preserve_every_typed_value() {
    let values = [
        (
            block_on(quantity_von_mises_stress()).unwrap(),
            ObservationQuantity::VonMisesStress,
        ),
        (
            block_on(quantity_beam_axial_force()).unwrap(),
            ObservationQuantity::BeamAxialForce,
        ),
        (
            block_on(quantity_beam_shear_force()).unwrap(),
            ObservationQuantity::BeamShearForce,
        ),
        (
            block_on(quantity_beam_torsion_moment()).unwrap(),
            ObservationQuantity::BeamTorsionMoment,
        ),
        (
            block_on(quantity_beam_bending_moment()).unwrap(),
            ObservationQuantity::BeamBendingMoment,
        ),
        (
            block_on(quantity_beam_bending_stress()).unwrap(),
            ObservationQuantity::BeamBendingStress,
        ),
        (
            block_on(quantity_beam_torsion_stress()).unwrap(),
            ObservationQuantity::BeamTorsionStress,
        ),
        (
            block_on(quantity_beam_normal_stress()).unwrap(),
            ObservationQuantity::BeamNormalStress,
        ),
        (
            block_on(quantity_shell_membrane_force()).unwrap(),
            ObservationQuantity::ShellMembraneForce,
        ),
        (
            block_on(quantity_shell_bending_moment()).unwrap(),
            ObservationQuantity::ShellBendingMoment,
        ),
        (
            block_on(quantity_shell_transverse_shear()).unwrap(),
            ObservationQuantity::ShellTransverseShear,
        ),
        (
            block_on(quantity_shell_von_mises()).unwrap(),
            ObservationQuantity::ShellVonMises,
        ),
    ];
    for (value, expected) in values {
        assert_eq!(quantity("test", &value).unwrap(), expected);
    }
}

#[test]
fn point_field_location_constructor_preserves_the_typed_location() {
    let value = block_on(location_point()).unwrap();
    assert_eq!(
        field_location("test", &value).unwrap(),
        FieldLocation::Point
    );
}

#[test]
fn constraint_field_location_constructor_preserves_the_typed_location() {
    let value = block_on(location_constraint()).unwrap();
    assert_eq!(
        field_location("test", &value).unwrap(),
        FieldLocation::Constraint
    );
}

#[test]
fn series_statistics_preserve_explicit_typed_weighting() {
    let uniform = block_on(series_weighting_uniform()).unwrap();
    let trapezoidal = block_on(series_weighting_trapezoidal()).unwrap();
    assert_eq!(
        series_reduction("test", &block_on(series_mean(uniform)).unwrap()).unwrap(),
        SeriesReduction::Mean {
            weighting: SeriesWeighting::UniformSamples,
        }
    );
    assert_eq!(
        series_reduction("test", &block_on(series_rms(trapezoidal)).unwrap()).unwrap(),
        SeriesReduction::RootMeanSquare {
            weighting: SeriesWeighting::TrapezoidalIndependentDomain,
        }
    );
}

#[test]
fn moment_reduction_preserves_its_typed_reference_point() {
    let about = Position::new([1.0, -2.0, 3.5]);
    let position = block_on(crate::builtins::fea::values::position_meters_builtin(
        Value::Tensor(Tensor::new_2d(about.canonical_value().to_vec(), 1, 3).unwrap()),
    ))
    .unwrap();
    let reduction = block_on(spatial_moment(position)).unwrap();
    assert_eq!(
        spatial_reduction("test", &reduction).unwrap(),
        SpatialReduction::Moment { about }
    );
}

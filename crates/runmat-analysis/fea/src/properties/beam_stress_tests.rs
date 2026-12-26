use super::*;
use runmat_types::physical::{Area, Length, SecondMomentOfArea};

/// Area, both second moments, torsion constant, both outer distances and the torsion radius.
fn numbers([area, iy, iz, torsion, y, z, radius]: [f64; 7]) -> BeamSectionModel {
    BeamSectionModel {
        section_id: "frame.fea::frame::rail".into(),
        area_m2: Area::new(area),
        iy_m4: SecondMomentOfArea::new(iy),
        iz_m4: SecondMomentOfArea::new(iz),
        torsion_j_m4: SecondMomentOfArea::new(torsion),
        outer_fiber_y_m: Length::new(y),
        outer_fiber_z_m: Length::new(z),
        torsion_outer_radius_m: Length::new(radius),
    }
}

fn torsion_reason(section: [f64; 7]) -> Option<String> {
    reason(
        &numbers(section),
        "rail",
        ObservationQuantity::BeamTorsionStress,
        false,
    )
}

#[test]
fn a_torsion_radius_is_questioned_unless_the_numbers_are_those_of_a_round_section() {
    // A round bar of 50 mm radius and a tube of 50 and 40 mm, rounded to four digits.
    assert_eq!(
        torsion_reason([7.854e-3, 4.909e-6, 4.909e-6, 9.817e-6, 0.05, 0.05, 0.05]),
        None
    );
    assert_eq!(
        torsion_reason([2.827e-3, 2.898e-6, 2.898e-6, 5.796e-6, 0.0, 0.0, 0.05]),
        None
    );
    // The tube with its inner radius, and a square tube that claims the polar moment.
    for section in [
        [2.827e-3, 2.898e-6, 2.898e-6, 5.796e-6, 0.05, 0.05, 0.04],
        [3.6e-3, 4.92e-6, 4.92e-6, 9.84e-6, 0.05, 0.05, 0.05],
    ] {
        assert!(torsion_reason(section)
            .unwrap()
            .contains("only for round sections"));
    }
}

#[test]
fn a_rectangle_is_trusted_only_with_the_radius_that_gives_its_largest_torsion_stress() {
    let (y, z) = (0.05, 0.025);
    let area = 4.0 * y * z;
    let torsion = 0.2287 * 0.1 * 0.05_f64.powi(3);
    let section = |radius| {
        [
            area,
            area * z * z / 3.0,
            area * y * y / 3.0,
            torsion,
            y,
            z,
            radius,
        ]
    };
    // Timoshenko and Goodier: torque / (0.2459 * long * short^2) for sides 2:1.
    let right = torsion / (0.2459 * 0.1 * 0.05 * 0.05);
    assert_eq!(torsion_reason(section(right)), None);
    assert!(torsion_reason(section(y.hypot(z))).is_some());
}

#[test]
fn a_distance_of_zero_is_named_for_the_stress_that_needs_it() {
    let bending = |y, z| {
        reason(
            &numbers([1.0e-2, 8.0e-6, 8.0e-6, 1.4e-5, y, z, 0.05]),
            "rail",
            ObservationQuantity::BeamBendingStress,
            false,
        )
    };
    assert_eq!(bending(0.05, 0.05), None);
    assert!(bending(0.0, 0.05).unwrap().contains("`outer_fiber_y` is 0"));
    assert!(bending(0.05, 0.0).unwrap().contains("`outer_fiber_z` is 0"));
}

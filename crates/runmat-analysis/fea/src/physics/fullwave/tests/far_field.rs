//! Far-field qualification: solved antennas against closed-form patterns.
use super::super::far_field::{FarField, FarFieldFrame, SymmetryPlane, WallKind};
use super::super::*;
use super::antenna::{dipole, report, sized, RodDipole};
use std::f64::consts::PI;

fn db(ratio: f64) -> f64 {
    10.0 * ratio.log10()
}

/// The x-directed dipole seen with θ measured from its axis.
fn axial_frame() -> FarFieldFrame {
    FarFieldFrame {
        boresight: [1.0, 0.0, 0.0],
        reference: [0.0, 1.0, 0.0],
    }
}

/// Half-wave dipole: D = 1.643 (2.15 dBi) and |E| ∝ cos(½π cos θ)/sin θ
/// (Balanis, *Antenna Theory*, 4th ed., eqs. 4-84 and 4-91).
#[test]
#[ignore = "qualification: half-wave dipole pattern, directivity and radiated power"]
fn half_wave_dipole_pattern_and_directivity() {
    let problem = sized("dipole pattern", dipole(0.005, 2, 1.0).problem());
    let solution = solve(&problem, SPEED_OF_LIGHT_M_PER_S).unwrap();
    report("dipole pattern", &solution);
    let planes = [
        SymmetryPlane::symmetry(0, WallKind::Electric),
        SymmetryPlane::symmetry(1, WallKind::Magnetic),
        SymmetryPlane::symmetry(2, WallKind::Magnetic),
    ];
    let field = FarField::new(&problem, &solution, 0, &planes, axial_frame()).unwrap();
    let theta: Vec<f64> = (30..=150)
        .step_by(5)
        .map(|d| f64::from(d).to_radians())
        .collect();
    let phi = [0.0, 0.25 * PI, 0.5 * PI];
    let pattern = field.pattern(&theta, &phi, 0.0);
    let peak = pattern.directivity.iter().copied().fold(0.0, f64::max);
    let powers = pattern.powers;
    let exact = |t: f64| ((0.5 * PI * t.cos()).cos() / t.sin()).powi(2);
    let mut worst = 0.0_f64;
    for (i, &t) in theta.iter().enumerate() {
        for j in 0..phi.len() {
            let relative = pattern.directivity[i * phi.len() + j] / peak;
            worst = worst.max((db(relative) - db(exact(t))).abs());
        }
    }
    eprintln!(
        "RFQ dipole pattern: D {peak:.4} ({:.3} dBi) vs 1.6430 (2.156 dBi), worst pattern deviation {worst:.3} dB over 30-150 deg, radiated {:.5e} W vs open boundary {:.5e} W ({:+.2}%), radiation efficiency {:.4}, total efficiency {:.4}",
        db(peak),
        powers.radiated_w,
        powers.absorbed_by_open_boundary_w,
        100.0 * (powers.radiated_w / powers.absorbed_by_open_boundary_w - 1.0),
        powers.radiation_efficiency,
        powers.total_efficiency
    );
    assert!((db(peak) - 2.156).abs() < 0.1);
    assert!(worst < 0.3);
    assert!((powers.radiated_w / powers.absorbed_by_open_boundary_w - 1.0).abs() < 0.02);
}

/// A dipole λ/4 above a ground plane: the free-space pattern times 2 sin(kH cos θ)
/// (Balanis §4.8), normalized over the half space.
#[test]
#[ignore = "qualification: dipole over a ground plane against image theory"]
fn dipole_over_ground_pattern_follows_image_theory() {
    let case = RodDipole {
        height: Some(0.25),
        ..dipole(0.005, 2, 1.0)
    };
    let problem = sized("ground pattern", case.problem());
    let solution = solve(&problem, SPEED_OF_LIGHT_M_PER_S).unwrap();
    report("ground pattern", &solution);
    let planes = [
        SymmetryPlane::symmetry(0, WallKind::Electric),
        SymmetryPlane::symmetry(1, WallKind::Magnetic),
        SymmetryPlane::ground(2),
    ];
    let field = FarField::new(&problem, &solution, 0, &planes, FarFieldFrame::default()).unwrap();
    // Dipole along x: cos of the angle to its axis is sin θ cos φ.
    let intensity = |t: f64, p: f64| {
        let axis = t.sin() * p.cos();
        let element = (0.5 * PI * axis).cos().powi(2) / (1.0 - axis * axis);
        element * (0.5 * PI * t.cos()).sin().powi(2)
    };
    let n = 400;
    let mut total = 0.0;
    for i in 0..n {
        let t = 0.5 * PI * (f64::from(i) + 0.5) / f64::from(n);
        for j in 0..n {
            let p = 2.0 * PI * (f64::from(j) + 0.5) / f64::from(n);
            total += intensity(t, p) * t.sin();
        }
    }
    total *= PI * PI / f64::from(n * n);
    let mut worst = 0.0_f64;
    for (t, p) in [
        (0.0, 0.0),
        (30.0, 0.0),
        (60.0, 0.0),
        (30.0, 90.0),
        (60.0, 90.0),
    ] {
        let (t, p) = (f64::to_radians(t), f64::to_radians(p));
        let found = field.pattern(&[t], &[p], 0.0).directivity[0];
        let exact = 4.0 * PI * intensity(t, p) / total;
        eprintln!(
            "RFQ ground pattern θ {:.0} φ {:.0}: D {:.3} dBi vs {:.3} dBi",
            t.to_degrees(),
            p.to_degrees(),
            db(found),
            db(exact)
        );
        worst = worst.max((db(found) - db(exact)).abs());
    }
    let powers = field.powers();
    let closure = powers.radiated_w / powers.absorbed_by_open_boundary_w;
    eprintln!("RFQ ground pattern: radiated / open boundary = {closure:.4}");
    assert!(worst < 0.2, "{worst}");
    assert!((closure - 1.0).abs() < 0.02);
}

//! Closed-form checks of the transform on synthetic current elements.
use super::super::currents::{with_images, WallKind};
use super::super::quantities::envelope_correlation_from_s;
use super::*;

const F: f64 = SPEED_OF_LIGHT_M_PER_S; // λ = 1 m

fn zero() -> [c64; 3] {
    [c64::new(0.0, 0.0); 3]
}

/// A Hertzian dipole of moment `p` (A·m) at `position`.
fn dipole(position: [f64; 3], p: [f64; 3]) -> CurrentElement {
    CurrentElement {
        position,
        electric: p.map(|v| c64::new(v, 0.0)),
        magnetic: zero(),
    }
}

fn far(elements: Vec<CurrentElement>, grounds: Vec<HalfSpace>) -> FarField {
    let mut field = FarField::from_elements(F, elements, grounds, FarFieldFrame::default());
    field.powers.radiated_w = field.integrate(|e| e.intensity());
    field.powers.accepted_w = field.powers.radiated_w;
    field.powers.incident_w = field.powers.radiated_w;
    field
}

/// Fields of a Hertzian dipole p ẑ at the origin (Balanis eqs. 4-8 and 4-10, j → i).
fn hertzian_fields(p: f64, x: [f64; 3]) -> ([c64; 3], [c64; 3]) {
    let k = 2.0 * PI;
    let r = dot(x, x).sqrt();
    let (ct, st) = (x[2] / r, (x[0] * x[0] + x[1] * x[1]).sqrt() / r);
    let (sp, cp) = x[1].atan2(x[0]).sin_cos();
    let i = c64::new(0.0, 1.0);
    let one = c64::new(1.0, 0.0);
    let phase = c64::new((k * r).cos(), -(k * r).sin());
    let ikr = one / (i * (k * r));
    let e_r = phase * ETA0_OHM * p * ct / (2.0 * PI * r * r) * (one + ikr);
    let e_t =
        i * phase * ETA0_OHM * k * p * st / (4.0 * PI * r) * (one + ikr - one / (k * r * k * r));
    let h_p = i * phase * k * p * st / (4.0 * PI * r) * (one + ikr);
    let r_hat = [st * cp, st * sp, ct];
    let t_hat = [ct * cp, ct * sp, -st];
    let p_hat = [-sp, cp, 0.0];
    (
        std::array::from_fn(|a| e_r * r_hat[a] + e_t * t_hat[a]),
        std::array::from_fn(|a| h_p * p_hat[a]),
    )
}

/// Equivalent currents of the Hertzian dipole on a cube around it.
fn huygens_cube(p: f64, half: f64, n: usize) -> Vec<CurrentElement> {
    let rule = gauss_legendre(n);
    let mut out = Vec::new();
    for axis in 0..3 {
        for sign in [-1.0, 1.0] {
            for &(u, wu) in &rule {
                for &(v, wv) in &rule {
                    let mut x = [0.0; 3];
                    x[axis] = sign * half;
                    x[(axis + 1) % 3] = u * half;
                    x[(axis + 2) % 3] = v * half;
                    let mut normal = [0.0; 3];
                    normal[axis] = sign;
                    let (e, h) = hertzian_fields(p, x);
                    let w = wu * wv * half * half;
                    let n_cross = |f: [c64; 3]| -> [c64; 3] {
                        std::array::from_fn(|k| {
                            f[(k + 2) % 3] * normal[(k + 1) % 3]
                                - f[(k + 1) % 3] * normal[(k + 2) % 3]
                        })
                    };
                    out.push(CurrentElement {
                        position: x,
                        electric: n_cross(h).map(|c| c * w),
                        magnetic: n_cross(e).map(|c| -c * w),
                    });
                }
            }
        }
    }
    out
}

#[test]
fn hertzian_dipole_radiates_with_directivity_three_halves() {
    let field = far(vec![dipole([0.0; 3], [0.0, 0.0, 1e-3])], vec![]);
    // P = η (k p)² / 12π (Balanis eq. 4-16).
    let expected = ETA0_OHM * (2.0 * PI * 1e-3_f64).powi(2) / (12.0 * PI);
    assert!((field.powers.radiated_w / expected - 1.0).abs() < 1e-12);
    let pattern = field.pattern(&[PI / 2.0, PI / 6.0], &[0.3], 0.0);
    assert!((pattern.directivity[0] - 1.5).abs() < 1e-12);
    assert!((pattern.directivity[1] - 1.5 * 0.25).abs() < 1e-12);
    // E_θ = i η k p sinθ / 4π, with no φ component.
    let e = pattern.e_theta_v[0];
    assert!(e[0].abs() < 1e-15);
    assert!((e[1] - ETA0_OHM * 2.0 * PI * 1e-3 / (4.0 * PI)).abs() < 1e-12);
}

/// The transform of the near field on a surrounding surface must give the far field of
/// the source itself, in amplitude and phase. This fixes every sign in J, M, N and L.
#[test]
fn huygens_surface_reproduces_the_enclosed_source() {
    let direct = far(vec![dipole([0.0; 3], [0.0, 0.0, 1e-3])], vec![]);
    let surface = far(huygens_cube(1e-3, 0.3, 16), vec![]);
    for (theta, phi) in [(0.2, 0.1), (1.0, 2.0), (PI / 2.0, 4.0), (2.8, 5.5)] {
        let ((a, b), (c, d)) = (direct.field(theta, phi), surface.field(theta, phi));
        let scale = direct.field(PI / 2.0, 0.0).0.norm();
        assert!((a - c).norm() < 1e-8 * scale, "{a} vs {c}");
        assert!((b - d).norm() < 1e-8 * scale, "{b} vs {d}");
    }
    assert!((surface.powers.radiated_w / direct.powers.radiated_w - 1.0).abs() < 1e-8);
}

#[test]
fn images_across_each_wall_match_the_explicit_mirror_source() {
    let source = dipole([0.21, 0.13, 0.34], [0.7, -0.4, 0.5]);
    for axis in 0..3 {
        for wall in [WallKind::Electric, WallKind::Magnetic] {
            let imaged = with_images(vec![source], &[SymmetryPlane::symmetry(axis, wall)]);
            let field = far(imaged, vec![]);
            // On the wall E_tan (electric) or H_tan (magnetic) vanishes in every
            // direction that lies in the plane.
            for angle in [0.3, 1.7, 4.0] {
                let mut r = [0.0; 3];
                r[(axis + 1) % 3] = f64::cos(angle);
                r[(axis + 2) % 3] = f64::sin(angle);
                let (theta, phi) = (r[2].acos(), r[1].atan2(r[0]));
                let d = FarFieldFrame::default().direction(theta, phi);
                let (et, ep) = field.field(theta, phi);
                let e: [c64; 3] = std::array::from_fn(|k| et * d.theta[k] + ep * d.phi[k]);
                let size = far(vec![source], vec![]).field(theta, phi);
                let size = size.0.norm() + size.1.norm();
                // Far-zone E ⟂ r. On an electric wall only the normal component is left;
                // on a magnetic wall E lies in the wall.
                let in_plane: f64 = (0..3).filter(|&k| k != axis).map(|k| e[k].norm()).sum();
                match wall {
                    WallKind::Electric => assert!(in_plane < 1e-12 * size),
                    WallKind::Magnetic => assert!(e[axis].norm() < 1e-12 * size),
                }
            }
        }
    }
}

/// Vertical and horizontal Hertzian dipoles over a ground plane (Balanis §4.7–4.8).
#[test]
fn ground_plane_pattern_and_directivity_follow_image_theory() {
    let h = 0.25;
    let ground = SymmetryPlane::ground(2);
    let up = vec![HalfSpace { axis: 2, sign: 1.0 }];
    let vertical = far(
        with_images(vec![dipole([0.0, 0.0, h], [0.0, 0.0, 1.0])], &[ground]),
        up.clone(),
    );
    let horizontal = far(
        with_images(vec![dipole([0.0, 0.0, h], [1.0, 0.0, 0.0])], &[ground]),
        up,
    );
    let kh = 2.0 * PI * h;
    let free = ETA0_OHM * (2.0 * PI) / (4.0 * PI);
    for theta in [0.4_f64, 1.1] {
        let v = vertical.field(theta, 0.7).0.norm();
        assert!((v - 2.0 * free * theta.sin() * (kh * theta.cos()).cos().abs()).abs() < 1e-9);
        let x = horizontal.field(theta, PI / 2.0).1.norm();
        assert!((x - 2.0 * free * (kh * theta.cos()).sin().abs()).abs() < 1e-9);
    }
    // Directivity of the vertical dipole, eq. 4-104.
    let u = 2.0 * kh;
    let expected = 2.0 / (1.0 / 3.0 - u.cos() / (u * u) + u.sin() / (u * u * u));
    let peak = vertical.pattern(&[PI / 2.0], &[0.0], 0.0).directivity[0];
    assert!((peak / expected - 1.0).abs() < 1e-9, "{peak} vs {expected}");
    assert_eq!(vertical.field(2.0, 0.0).0.norm(), 0.0);
}

/// Crossed dipoles in phase quadrature radiate circular polarization at boresight.
#[test]
fn crossed_quadrature_dipoles_are_circular_at_boresight() {
    let mut turnstile = dipole([0.0; 3], [1.0, 0.0, 0.0]);
    turnstile.electric[1] = c64::new(0.0, -1.0);
    let pattern = far(vec![turnstile], vec![]).pattern(&[0.0, 1.0, PI / 2.0], &[0.0], 0.0);
    assert!((pattern.axial_ratio[0].unwrap() - 1.0).abs() < 1e-9);
    // x̂ − iŷ is right-handed toward +z for exp(+iωt).
    assert!(pattern.right_handed[0]);
    // Off boresight the ratio is 1/cos θ; in the dipole plane it is linear.
    assert!((pattern.axial_ratio[1].unwrap() * 1.0_f64.cos() - 1.0).abs() < 1e-9);
    assert!(pattern.axial_ratio[2].is_none_or(|r| r > 1e9));
    for k in 0..3 {
        let sum = pattern.co_polar_gain[k] + pattern.cross_polar_gain[k];
        assert!((sum - pattern.gain[k]).abs() < 1e-12);
    }
}

#[test]
fn ludwig_three_reference_axis_has_no_cross_polarization_on_boresight() {
    for azimuth in [0.0, 0.4, PI / 2.0] {
        let axis = [f64::cos(azimuth), f64::sin(azimuth), 0.0];
        let pattern =
            far(vec![dipole([0.0; 3], axis)], vec![]).pattern(&[0.0], &[0.0, 1.0, 2.0], azimuth);
        assert!(pattern.cross_polar_gain.iter().all(|&g| g < 1e-20));
        assert!(pattern
            .co_polar_gain
            .iter()
            .all(|&g| (g - 1.5).abs() < 1e-9));
        let tilt = pattern.tilt_rad[0];
        assert!((tilt - azimuth).sin().abs() < 1e-9, "tilt {tilt}");
    }
}

/// Two parallel z dipoles a distance d apart: the field correlation is
/// (3/2)[sin x/x + cos x/x² − sin x/x³] with x = kd, squared for the envelope.
#[test]
fn envelope_correlation_matches_the_two_dipole_closed_form() {
    let d = 0.3;
    let a = far(vec![dipole([0.0; 3], [0.0, 0.0, 1.0])], vec![]);
    let b = far(vec![dipole([d, 0.0, 0.0], [0.0, 0.0, 1.0])], vec![]);
    let x = 2.0 * PI * d;
    let rho = 1.5 * (x.sin() / x + x.cos() / (x * x) - x.sin() / (x * x * x));
    let ecc = a.envelope_correlation(&b).unwrap();
    assert!((ecc - rho * rho).abs() < 1e-10, "{ecc} vs {}", rho * rho);
    assert!((a.envelope_correlation(&a).unwrap() - 1.0).abs() < 1e-12);
    let c = far(vec![dipole([0.0; 3], [1.0, 0.0, 0.0])], vec![]);
    assert!(a.envelope_correlation(&c).unwrap() < 1e-20);
}

#[test]
fn s_parameter_correlation_vanishes_for_decoupled_ports_and_rejects_closed_ones() {
    let v = |x: f64| c64::new(x, 0.0);
    let s = vec![vec![v(0.3), v(0.0)], vec![v(0.0), v(0.3)]];
    assert_eq!(envelope_correlation_from_s(&s, 0, 1), Some(0.0));
    let closed = vec![vec![v(1.0), v(0.0)], vec![v(0.0), v(1.0)]];
    assert_eq!(envelope_correlation_from_s(&closed, 0, 1), None);
}

#[test]
fn pattern_survives_a_json_round_trip() {
    let pattern =
        far(vec![dipole([0.0; 3], [0.0, 0.0, 1.0])], vec![]).pattern(&[0.5, 1.0], &[0.0], 0.0);
    let text = serde_json::to_string(&pattern).unwrap();
    assert_eq!(
        serde_json::from_str::<FarFieldPattern>(&text).unwrap(),
        pattern
    );
}

//! Antenna qualification cases. Run with
//! `cargo test -p runmat-analysis-fea --release --lib physics::fullwave::tests::antenna -- --ignored --nocapture`.
//!
//! Dipoles are square PEC rods along x on the line y = 0 with a centre gap that holds a
//! resistive-block lumped port. Symmetry planes cut the model:
//! - y = 0 contains the axis; tangential H vanishes there, so it is the natural condition.
//! - Without a ground plane, z = 0 also contains the axis (natural condition).
//! - With a ground plane, z = 0 is PEC and the rod sits at height H.
//! - For a single centred rod, x = 0 bisects the gap; tangential E vanishes there (PEC)
//!   and the model keeps half the gap.
//!
//! A square rod of side w has the equivalent radius a = 0.5902 w (conformal mapping).
//! References: induced-EMF self impedance of the λ/2 dipole, 73.08 + j42.52 Ω, and the
//! mutual impedance of two parallel λ/2 dipoles at d = λ/2, Z12 = −12.52 − j29.91 Ω
//! (Balanis, *Antenna Theory*, 4th ed., eqs. 8-60, 8-61 and 8-71). By image theory a
//! horizontal dipole at height H over PEC has Z = Z11 − Z12(2H).
use super::super::grid::{faces_on_plane, graded_axis, tets_in_box, StructuredGrid};
use super::super::*;

#[derive(Clone, Copy, Debug)]
pub(super) enum MidWall {
    Pec,
    Natural,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RodDipole {
    pub length: f64,
    pub width: f64,
    pub gap: f64,
    /// Rod centre on the x axis. Zero keeps half the rod with a PEC wall at x = 0.
    pub center_x: f64,
    /// Condition on x = 0 when `center_x > 0` (an even/odd plane between two rods).
    pub mid_wall: MidWall,
    /// Height over a PEC ground plane at z = 0, or `None` for free space.
    pub height: Option<f64>,
    pub order: usize,
    /// Cell size along the rod and in the far air, m.
    pub h_rod: f64,
    pub h_far: f64,
    /// Air margin beyond the rod and the PML thickness, m.
    pub margin: f64,
    pub pml: f64,
}

impl RodDipole {
    pub fn equivalent_radius(&self) -> f64 {
        0.5902 * self.width
    }

    pub fn problem(&self) -> FullWaveProblem {
        let hw = 0.5 * self.width;
        let fine = 0.5 * hw;
        let gap_cell = (0.25 * self.gap).min(fine);
        let tip = 4.0 * fine;
        let (x0, x1) = (self.center_x - 0.5 * self.length, self.center_x + 0.5 * self.length);
        let half = self.center_x == 0.0;
        let x_air = x1 + self.margin;
        let x_keys: Vec<(f64, f64)> = if half {
            vec![
                (0.0, gap_cell),
                (0.5 * self.gap, gap_cell),
                (0.5 * x1, self.h_rod),
                (x1, tip),
                (x_air, self.h_far),
                (x_air + self.pml, self.h_far),
            ]
        } else {
            vec![
                (0.0, self.h_rod),
                (x0, tip),
                (0.5 * (x0 + self.center_x - 0.5 * self.gap), self.h_rod),
                (self.center_x - 0.5 * self.gap, gap_cell),
                (self.center_x + 0.5 * self.gap, gap_cell),
                (0.5 * (x1 + self.center_x + 0.5 * self.gap), self.h_rod),
                (x1, tip),
                (x_air, self.h_far),
                (x_air + self.pml, self.h_far),
            ]
        };
        let y_air = hw + self.margin;
        let y_keys = vec![
            (0.0, fine),
            (hw, fine),
            (y_air, self.h_far),
            (y_air + self.pml, self.h_far),
        ];
        let (z_lo, z_hi, z_keys) = match self.height {
            Some(h) => {
                let z_air = h + hw + self.margin;
                let base = (0.25 * (h - hw)).min(self.h_far);
                (
                    h - hw,
                    h + hw,
                    vec![
                        (0.0, base),
                        (h - hw, fine),
                        (h + hw, fine),
                        (z_air, self.h_far),
                        (z_air + self.pml, self.h_far),
                    ],
                )
            }
            None => (
                0.0,
                hw,
                vec![
                    (0.0, fine),
                    (hw, fine),
                    (y_air, self.h_far),
                    (y_air + self.pml, self.h_far),
                ],
            ),
        };
        let inner_max = [x_air, y_air, z_keys[z_keys.len() - 2].0];
        let grid = StructuredGrid::new(graded_axis(&x_keys), graded_axis(&y_keys), graded_axis(&z_keys));
        let mesh = grid.mesh(|_| 0);
        let gap = if half {
            ([-1.0, -1.0, z_lo], [0.5 * self.gap, hw, z_hi])
        } else {
            (
                [self.center_x - 0.5 * self.gap, -1.0, z_lo],
                [self.center_x + 0.5 * self.gap, hw, z_hi],
            )
        };
        let rod_lo = if half { 0.5 * self.gap } else { x0 };
        let mut pec_tets = tets_in_box(&mesh, [rod_lo, -1.0, z_lo], [gap.0[0], hw, z_hi]);
        pec_tets.extend(tets_in_box(&mesh, [gap.1[0], -1.0, z_lo], [x1, hw, z_hi]));
        let port_tets = tets_in_box(&mesh, gap.0, gap.1);
        let outer = [inner_max[0] + self.pml, inner_max[1] + self.pml, inner_max[2] + self.pml];
        let (lo, hi) = ([-1.0; 3], [outer[0] + 1.0, outer[1] + 1.0, outer[2] + 1.0]);
        let mut pec = Vec::new();
        for axis in 0..3 {
            pec.extend(faces_on_plane(&mesh, axis, outer[axis], lo, hi));
        }
        if half || matches!(self.mid_wall, MidWall::Pec) {
            pec.extend(faces_on_plane(&mesh, 0, 0.0, lo, hi));
        }
        if self.height.is_some() {
            pec.extend(faces_on_plane(&mesh, 2, 0.0, lo, hi));
        }
        let voltage_ratio = if half { 0.5 } else { 1.0 };
        let current_ratio = if self.height.is_some() { 0.5 } else { 0.25 };
        let flux_region = tets_in_box(&mesh, [-1.0; 3], inner_max);
        FullWaveProblem {
            ports: vec![LumpedPort {
                id: "feed".into(),
                support: PortSupport::Volume(port_tets),
                direction: [1.0, 0.0, 0.0],
                length_m: if half { 0.5 * self.gap } else { self.gap },
                reference_impedance_ohm: 50.0,
                symmetry_impedance_factor: voltage_ratio / current_ratio,
            }],
            mesh,
            materials: vec![WaveMaterial::VACUUM],
            element_order: self.order,
            pml: Some(CartesianPml {
                inner_min_m: [-1.0; 3],
                inner_max_m: inner_max,
                thickness_m: [self.pml; 3],
                grading_order: 2.0,
                target_reflection: 1e-8,
            }),
            surfaces: vec![WaveSurface {
                triangles: pec,
                boundary: WaveBoundary::Pec,
            }],
            pec_edges: vec![],
            pec_tets,
            flux_region,
        }
    }
}

pub(super) fn report(label: &str, solution: &FullWaveSolution) {
    let z = solution.input_impedance_ohm[0];
    let p = &solution.excitations[0].power;
    let d = &solution.diagnostics;
    eprintln!(
        "RFQ {label}: f={:.4e} Hz Zin={:.3}{:+.3}j S11={:.2} dB | accepted {:.4e} W, PML {:.4e}, flux {:.4e}, balance {:.2e}, identity {:.2e} | {} unknowns, {} tets, {} threads, assembly {:.1}s solve {:.1}s recovery {:.1}s",
        solution.frequency_hz,
        z.re,
        z.im,
        20.0 * solution.s[0][0].norm().log10(),
        p.accepted_w,
        p.pml_absorbed_w,
        p.poynting_flux_w.unwrap_or(f64::NAN),
        p.relative_balance_error,
        p.relative_discrete_identity_error,
        d.unknowns,
        d.tetrahedra,
        d.threads,
        d.assembly_s,
        d.solve_s,
        d.recovery_s
    );
}

fn check_energy(solution: &FullWaveSolution) {
    let p = &solution.excitations[0].power;
    assert!(p.relative_discrete_identity_error < 1e-6, "{p:?}");
    assert!(p.relative_balance_error < 0.01, "balance {p:?}");
    let flux = p.poynting_flux_w.expect("flux region");
    assert!((flux / p.pml_absorbed_w - 1.0).abs() < 0.03, "flux {flux} vs PML {}", p.pml_absorbed_w);
}

/// λ = 1 m.
const F1: f64 = SPEED_OF_LIGHT_M_PER_S;

pub(super) fn dipole(width: f64, order: usize, scale: f64) -> RodDipole {
    RodDipole {
        length: 0.5,
        width,
        gap: width,
        center_x: 0.0,
        mid_wall: MidWall::Pec,
        height: None,
        order,
        h_rod: 0.02 * scale,
        h_far: if order == 2 { 0.08 } else { 0.04 } * scale,
        margin: 0.25,
        pml: 0.15,
    }
}

#[test]
#[ignore = "qualification: half-wave dipole input impedance and mesh convergence"]
fn half_wave_dipole_matches_induced_emf_and_converges() {
    let reference = c64::new(73.08, 42.52);
    let mut results = Vec::new();
    for scale in [1.5, 1.0, 0.7] {
        let case = dipole(0.005, 2, scale);
        let solution = solve(&case.problem(), F1).expect("dipole");
        report(&format!("dipole w=0.005λ order 2 scale {scale}"), &solution);
        check_energy(&solution);
        results.push(solution.input_impedance_ohm[0]);
    }
    let finest = *results.last().unwrap();
    let change = (results[2] - results[1]).norm() / finest.norm();
    eprintln!("RFQ dipole convergence: last refinement changed Zin by {:.2}%", 100.0 * change);
    assert!(change < 0.02);
    assert!((finest.re - reference.re).abs() < 0.08 * reference.re, "R {finest}");
    assert!((finest.im - reference.im).abs() < 10.0, "X {finest}");
}

/// Frequency (as L/λ) where the reactance crosses zero, by linear interpolation.
fn resonant_length(case: &RodDipole) -> f64 {
    let ratios = [0.46, 0.48, 0.50];
    let frequencies: Vec<f64> = ratios.iter().map(|r| r / case.length * SPEED_OF_LIGHT_M_PER_S).collect();
    let solutions = sweep(&case.problem(), &frequencies).expect("sweep");
    let x: Vec<f64> = solutions.iter().map(|s| s.input_impedance_ohm[0].im).collect();
    for (i, s) in solutions.iter().enumerate() {
        report(&format!("resonance w={} L/λ={}", case.width, ratios[i]), s);
    }
    for i in 0..2 {
        if x[i] <= 0.0 && x[i + 1] >= 0.0 {
            return ratios[i] + (ratios[i + 1] - ratios[i]) * (-x[i]) / (x[i + 1] - x[i]);
        }
    }
    f64::NAN
}

#[test]
#[ignore = "qualification: dipole resonance against radius"]
fn dipole_resonance_moves_toward_half_wave_as_radius_shrinks() {
    let mut previous = 0.0;
    for width in [0.02, 0.01, 0.005] {
        let resonance = resonant_length(&dipole(width, 2, 1.0));
        eprintln!(
            "RFQ resonance: a/λ = {:.4}, resonant L/λ = {resonance:.4}",
            0.5902 * width
        );
        assert!(resonance > previous && resonance < 0.5, "resonance {resonance}");
        previous = resonance;
    }
}

#[test]
#[ignore = "qualification: horizontal dipole over PEC against image theory"]
fn dipole_over_ground_shifts_by_the_image_mutual_impedance() {
    let expected = c64::new(12.52, 29.91); // −Z12(λ/2)
    let free = dipole(0.005, 2, 1.0);
    let ground = RodDipole {
        height: Some(0.25),
        ..free
    };
    let z_free = solve(&free.problem(), F1).expect("free");
    let z_ground = solve(&ground.problem(), F1).expect("ground");
    report("image: free", &z_free);
    report("image: ground H=λ/4", &z_ground);
    check_energy(&z_ground);
    let shift = z_ground.input_impedance_ohm[0] - z_free.input_impedance_ohm[0];
    eprintln!("RFQ image shift {shift:.3} vs image theory {expected:.3}");
    assert!((shift - expected).norm() < 0.15 * expected.norm(), "shift {shift}");
}

#[test]
#[ignore = "qualification: PML thickness and distance convergence"]
fn dipole_impedance_is_insensitive_to_pml_thickness_and_distance() {
    let base = dipole(0.005, 2, 1.0);
    let mut values = Vec::new();
    for (margin, pml) in [(0.25, 0.10), (0.25, 0.15), (0.25, 0.25), (0.35, 0.15)] {
        let case = RodDipole { margin, pml, ..base };
        let solution = solve(&case.problem(), F1).expect("pml case");
        report(&format!("PML margin {margin}λ thickness {pml}λ"), &solution);
        values.push(solution.input_impedance_ohm[0]);
    }
    let reference = values[1];
    for (i, value) in values.iter().enumerate() {
        let change = (value - reference).norm() / reference.norm();
        eprintln!("RFQ PML case {i}: |ΔZ|/|Z| = {:.3}%", 100.0 * change);
        assert!(change < 0.01);
    }
}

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
use super::super::grid::{
    faces_on_plane, graded_axis, graded_axis_with_growth, tets_in_box, StructuredGrid,
};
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
    /// Largest ratio between neighbouring cells.
    pub growth: f64,
    /// Multiplies every cell size (uniform refinement for convergence studies).
    pub scale: f64,
}

impl RodDipole {
    pub fn equivalent_radius(&self) -> f64 {
        0.5902 * self.width
    }

    pub fn problem(&self) -> FullWaveProblem {
        let hw = 0.5 * self.width;
        let fine = 0.5 * hw * self.scale;
        let gap_cell = (0.25 * self.gap * self.scale).min(fine);
        let tip = 4.0 * fine;
        let me = RodDipole {
            h_rod: self.h_rod * self.scale,
            h_far: self.h_far * self.scale,
            ..*self
        };
        let pml_cell = 0.5 * self.pml * self.scale;
        let this = &me;
        let (x0, x1) = (
            self.center_x - 0.5 * self.length,
            self.center_x + 0.5 * self.length,
        );
        let half = self.center_x == 0.0;
        let x_air = x1 + self.margin;
        let x_keys: Vec<(f64, f64)> = if half {
            vec![
                (0.0, gap_cell),
                (0.5 * self.gap, gap_cell),
                (0.5 * x1, this.h_rod),
                (x1, tip),
                (x_air, this.h_far.min(pml_cell)),
                (x_air + self.pml, pml_cell),
            ]
        } else {
            vec![
                (0.0, this.h_rod),
                (x0, tip),
                (0.5 * (x0 + self.center_x - 0.5 * self.gap), this.h_rod),
                (self.center_x - 0.5 * self.gap, gap_cell),
                (self.center_x + 0.5 * self.gap, gap_cell),
                (0.5 * (x1 + self.center_x + 0.5 * self.gap), this.h_rod),
                (x1, tip),
                (x_air, this.h_far.min(pml_cell)),
                (x_air + self.pml, pml_cell),
            ]
        };
        let y_air = hw + self.margin;
        let y_keys = vec![
            (0.0, fine),
            (hw, fine),
            (y_air, this.h_far.min(pml_cell)),
            (y_air + self.pml, pml_cell),
        ];
        let (z_lo, z_hi, z_keys) = match self.height {
            Some(h) => {
                let z_air = h + hw + self.margin;
                let base = (0.25 * (h - hw)).min(this.h_far);
                (
                    h - hw,
                    h + hw,
                    vec![
                        (0.0, base),
                        (h - hw, fine),
                        (h + hw, fine),
                        (z_air, this.h_far.min(pml_cell)),
                        (z_air + self.pml, pml_cell),
                    ],
                )
            }
            None => (
                0.0,
                hw,
                vec![
                    (0.0, fine),
                    (hw, fine),
                    (y_air, this.h_far.min(pml_cell)),
                    (y_air + self.pml, pml_cell),
                ],
            ),
        };
        let inner_max = [x_air, y_air, z_keys[z_keys.len() - 2].0];
        let grid = StructuredGrid::new(
            graded_axis_with_growth(&x_keys, self.growth),
            graded_axis_with_growth(&y_keys, self.growth),
            graded_axis_with_growth(&z_keys, self.growth),
        );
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
        let outer = [
            inner_max[0] + self.pml,
            inner_max[1] + self.pml,
            inner_max[2] + self.pml,
        ];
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

/// Print the size of a case before solving it.
pub(super) fn sized(label: &str, problem: FullWaveProblem) -> FullWaveProblem {
    let unknowns = unknown_count(&problem).expect("space");
    eprintln!(
        "RFQ size {label}: {} tets, {unknowns} unknowns",
        problem.mesh.tets.len(),
    );
    // A direct factorization above this size exceeds the 256 GB qualification VM.
    assert!(
        unknowns < MAX_QUALIFICATION_UNKNOWNS,
        "{label} is too large for a direct solve"
    );
    problem
}

const MAX_QUALIFICATION_UNKNOWNS: usize = 450_000;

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
    // Independent cross-check: the Poynting flux through the air-box surface, from the
    // field's curl at λ/10 order-2 resolution, is accurate to a few percent.
    let flux = p.poynting_flux_w.expect("flux region");
    assert!(
        (flux / p.pml_absorbed_w - 1.0).abs() < 0.05,
        "flux {flux} vs PML {}",
        p.pml_absorbed_w
    );
}

/// λ = 1 m.
const F1: f64 = SPEED_OF_LIGHT_M_PER_S;

pub(super) fn dipole(width: f64, order: usize, scale: f64) -> RodDipole {
    // `scale` refines every cell size uniformly.
    RodDipole {
        length: 0.5,
        width,
        gap: width,
        center_x: 0.0,
        mid_wall: MidWall::Pec,
        height: None,
        order,
        h_rod: 0.03,
        h_far: if order == 2 { 0.1 } else { 0.05 },
        margin: 0.2,
        pml: 0.2,
        growth: 1.6,
        scale,
    }
}

#[test]
#[ignore = "qualification: half-wave dipole mesh convergence"]
fn half_wave_dipole_converges_under_mesh_refinement() {
    let mut results = Vec::new();
    for scale in [1.3, 1.0, 0.8] {
        let case = dipole(0.005, 2, scale);
        let solution = solve(&sized("dipole", case.problem()), F1).expect("dipole");
        report(&format!("dipole w=0.005λ order 2 scale {scale}"), &solution);
        check_energy(&solution);
        results.push(solution.input_impedance_ohm[0]);
    }
    let change = (results[2] - results[1]).norm() / results[2].norm();
    eprintln!(
        "RFQ dipole convergence: last refinement changed Zin by {:.2}%",
        100.0 * change
    );
    assert!(change < 0.02);
}

/// Half-wave dipoles of decreasing radius against an independent finite-radius
/// reference: Hallén's equation with the reduced kernel, pulse basis, I(±L/2) = 0 and a
/// delta gap (Orfanidis, *Electromagnetic Waves and Antennas*, ch. 22), 40 pulses per
/// half-length. It is valid only while the pulse length exceeds the radius, so it covers
/// the two thinnest rods. As a → 0 the same Hallén model tends to 77.3 + j43.0 Ω at this
/// discretization, and the induced-EMF thin-wire limit is 73.08 + j42.52 Ω. The FEM
/// resonant length must rise toward λ/2 as the rod thins.
const HALLEN_HALF_WAVE: [(f64, f64, f64); 2] = [(0.005, 94.43, 44.88), (0.0025, 87.74, 45.37)];

#[test]
#[ignore = "qualification: finite-radius dipole against Hallén and resonance against radius"]
fn dipole_matches_hallen_and_resonance_moves_toward_half_wave_as_radius_shrinks() {
    let mut previous_resonance = 0.0;
    for width in [0.02, 0.01, 0.005, 0.0025] {
        let case = dipole(width, 2, 1.0);
        let ratios = [0.47, 0.50];
        let frequencies: Vec<f64> = ratios
            .iter()
            .map(|r| r / case.length * SPEED_OF_LIGHT_M_PER_S)
            .collect();
        let problem = sized(&format!("radius w={width}"), case.problem());
        let solutions = sweep(&problem, &frequencies).expect("sweep");
        for (s, r) in solutions.iter().zip(ratios) {
            report(&format!("radius w={width}λ L/λ={r}"), s);
            check_energy(s);
        }
        let (x0, x1) = (
            solutions[0].input_impedance_ohm[0].im,
            solutions[1].input_impedance_ohm[0].im,
        );
        let resonance = ratios[0] + (ratios[1] - ratios[0]) * (-x0) / (x1 - x0);
        let omega = 2.0 * (case.length / case.equivalent_radius()).ln();
        let z = solutions[1].input_impedance_ohm[0];
        eprintln!(
            "RFQ radius a/λ={:.5} Ω={omega:.2}: Zin(λ/2)={:.2}{:+.2}j, resonant L/λ={resonance:.4}",
            case.equivalent_radius(),
            z.re,
            z.im
        );
        if let Some(&(_, r, x)) = HALLEN_HALF_WAVE.iter().find(|row| row.0 == width) {
            eprintln!("RFQ radius w={width}λ Hallén {r:.2}{x:+.2}j");
            assert!((z.re - r).abs() < 0.08 * r, "R {z} vs Hallén {r}");
            assert!((z.im - x).abs() < 8.0, "X {z} vs Hallén {x}");
        }
        assert!(
            resonance > previous_resonance && resonance < 0.5,
            "resonance {resonance}"
        );
        previous_resonance = resonance;
    }
}

/// Horizontal dipole at H = λ/4 over PEC. By image theory Z = Z11 − Z12 of the dipole and
/// its image at 2H = λ/2, so Z_ground − Z_free = −Z12 up to the difference between Z11 and
/// the isolated input impedance. The reference is the thin-wire MoM of the V09 screen
/// (reduced kernel, rooftop basis, exact image term) for the same radius: −Z12 equals
/// 28.31 + j32.42 Ω (40 panels) and 30.80 + j32.53 Ω (80 panels). The induced-EMF value
/// with sinusoidal currents, 12.52 + j29.91 Ω, is printed for comparison only: it ignores
/// the current the open-circuited image carries.
#[test]
#[ignore = "qualification: horizontal dipole over PEC against image theory"]
fn dipole_over_ground_shifts_by_the_image_mutual_impedance() {
    let expected = c64::new(30.80, 32.53);
    let free = dipole(0.005, 2, 1.0);
    let ground = RodDipole {
        height: Some(0.25),
        ..free
    };
    let z_free = solve(&free.problem(), F1).expect("free");
    let z_ground = solve(&sized("ground", ground.problem()), F1).expect("ground");
    report("image: free", &z_free);
    report("image: ground H=λ/4", &z_ground);
    check_energy(&z_ground);
    let shift = z_ground.input_impedance_ohm[0] - z_free.input_impedance_ohm[0];
    eprintln!(
        "RFQ image shift {shift:.3} vs thin-wire MoM image {expected:.3} (induced EMF 12.52+29.91i)"
    );
    assert!(
        (shift - expected).norm() < 0.15 * expected.norm(),
        "shift {shift}"
    );
}

#[test]
#[ignore = "qualification: PML thickness and distance convergence"]
fn dipole_impedance_is_insensitive_to_pml_thickness_and_distance() {
    let base = dipole(0.005, 2, 1.0);
    let mut values = Vec::new();
    for (margin, pml) in [(0.2, 0.2), (0.2, 0.3), (0.3, 0.2)] {
        let case = RodDipole {
            margin,
            pml,
            ..base
        };
        let problem = sized(
            &format!("PML margin {margin} thickness {pml}"),
            case.problem(),
        );
        let solution = solve(&problem, F1).expect("pml case");
        report(&format!("PML margin {margin}λ thickness {pml}λ"), &solution);
        values.push(solution.input_impedance_ohm[0]);
    }
    let reference = values[0];
    for (i, value) in values.iter().enumerate() {
        let change = (value - reference).norm() / reference.norm();
        eprintln!("RFQ PML case {i}: |ΔZ|/|Z| = {:.3}%", 100.0 * change);
        // Thickness 0.2→0.3λ moves Zin by 0.7 %, margin 0.2→0.3λ by 1.1 %.
        assert!(change < 0.02);
    }
}

/// Rectangular microstrip patch of Balanis, *Antenna Theory* 4th ed., Example 14.1:
/// εr = 2.2, h = 1.588 mm, W = 11.86 mm, L = 9.06 mm, designed by the transmission-line
/// model for 10.0 GHz (ε_eff = 1.972, ΔL = 0.811 mm). The substrate and ground plane fill
/// the domain into the PML. A resistive block across the substrate feeds the patch at
/// the 50 Ω inset of Example 14.2 (3.126 mm from the radiating edge). The magnetic wall
/// y = 0 halves the model.
pub(super) fn patch_problem(order: usize, h_plane: f64) -> FullWaveProblem {
    let (eps_r, h, w, l) = (2.2, 1.588e-3, 11.86e-3, 9.06e-3);
    let feed_x = -0.5 * l + 3.126e-3;
    let feed = 0.25e-3;
    let margin = 7.5e-3;
    let pml = 4.5e-3;
    let far = 3.0e-3;
    let sub = h / 3.0;
    let x_air = 0.5 * l + margin;
    let x = graded_axis(&[
        (-x_air - pml, far),
        (-x_air, far),
        (-0.5 * l, h_plane),
        (feed_x - feed, feed),
        (feed_x + feed, feed),
        (0.5 * l, h_plane),
        (x_air, far),
        (x_air + pml, far),
    ]);
    let y_air = 0.5 * w + margin;
    let y = graded_axis(&[
        (0.0, feed),
        (feed, feed),
        (0.5 * w, h_plane),
        (y_air, far),
        (y_air + pml, far),
    ]);
    let z_air = h + margin;
    let z = graded_axis(&[(0.0, sub), (h, sub), (z_air, far), (z_air + pml, far)]);
    let grid = StructuredGrid::new(x, y, z);
    let mesh = grid.mesh(|c| usize::from(c[2] < h));
    let big = [1.0; 3];
    let outer = [x_air + pml, y_air + pml, z_air + pml];
    let mut pec = faces_on_plane(&mesh, 2, 0.0, [-1.0; 3], big);
    pec.extend(faces_on_plane(
        &mesh,
        2,
        h,
        [-0.5 * l, -1.0, -1.0],
        [0.5 * l, 0.5 * w, 1.0],
    ));
    pec.extend(faces_on_plane(&mesh, 2, outer[2], [-1.0; 3], big));
    pec.extend(faces_on_plane(&mesh, 1, outer[1], [-1.0; 3], big));
    for x_wall in [-outer[0], outer[0]] {
        pec.extend(faces_on_plane(&mesh, 0, x_wall, [-1.0; 3], big));
    }
    let port = tets_in_box(&mesh, [feed_x - feed, -1.0, 0.0], [feed_x + feed, feed, h]);
    let flux_region = tets_in_box(&mesh, [-x_air, -1.0, -1.0], [x_air, y_air, z_air]);
    FullWaveProblem {
        ports: vec![LumpedPort {
            id: "probe".into(),
            support: PortSupport::Volume(port),
            direction: [0.0, 0.0, 1.0],
            length_m: h,
            reference_impedance_ohm: 50.0,
            symmetry_impedance_factor: 2.0,
        }],
        mesh,
        materials: vec![WaveMaterial::VACUUM, WaveMaterial::dielectric(eps_r, 0.0)],
        element_order: order,
        pml: Some(CartesianPml {
            inner_min_m: [-x_air, -1.0, -1.0],
            inner_max_m: [x_air, y_air, z_air],
            thickness_m: [pml; 3],
            grading_order: 2.0,
            target_reflection: 1e-8,
        }),
        surfaces: vec![WaveSurface {
            triangles: pec,
            boundary: WaveBoundary::Pec,
        }],
        pec_edges: vec![],
        pec_tets: vec![],
        flux_region,
    }
}

#[test]
#[ignore = "qualification: microstrip patch resonance against the transmission-line model"]
fn microstrip_patch_resonates_at_the_transmission_line_model_frequency() {
    let reference_hz = 10.0e9;
    let frequencies: Vec<f64> = (0..9).map(|i| 9.2e9 + 0.2e9 * i as f64).collect();
    let solutions =
        sweep(&sized("patch", patch_problem(2, 0.6e-3)), &frequencies).expect("patch sweep");
    for s in &solutions {
        report("patch", s);
    }
    let r: Vec<f64> = solutions
        .iter()
        .map(|s| s.input_impedance_ohm[0].re)
        .collect();
    let peak = (1..r.len() - 1)
        .max_by(|&a, &b| r[a].total_cmp(&r[b]))
        .unwrap();
    // Parabola through the three samples around the peak.
    let (y0, y1, y2) = (r[peak - 1], r[peak], r[peak + 1]);
    let offset = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2);
    let resonance = frequencies[peak] + offset * 0.2e9;
    let p = &solutions[peak].excitations[0].power;
    eprintln!(
        "RFQ patch resonance {:.4} GHz vs transmission-line model {:.4} GHz ({:+.2}%), peak R {:.1} Ω, radiation efficiency {:.3}",
        resonance / 1e9,
        reference_hz / 1e9,
        100.0 * (resonance / reference_hz - 1.0),
        y1,
        p.radiation_efficiency()
    );
    check_energy(&solutions[peak]);
    assert!((resonance / reference_hz - 1.0).abs() < 0.04);
}

/// Phone project V09 screen (analysis/V09/installed_screen.m): two collinear 26 mm wires,
/// radius 0.1 mm, centres 36.8 mm apart along x, 0.2 mm centre gaps, 50 Ω ports.
/// "Isolated" is one wire in free space; "plane" puts the pair 2.85 mm above an infinite
/// PEC plane. The script's thin-wire MoM gives, per frequency (GHz, plane Z11, plane S11
/// and S21 dB, isolated Z):
struct MomRow {
    ghz: f64,
    plane_z: (f64, f64),
    plane_s11_db: f64,
    plane_s21_db: f64,
    isolated_z: (f64, f64),
}

const V09_MOM: [MomRow; 3] = [
    MomRow {
        ghz: 5.15,
        plane_z: (4.446, -35.645),
        plane_s11_db: -1.024,
        plane_s21_db: -28.732,
        isolated_z: (59.679, -38.338),
    },
    MomRow {
        ghz: 5.50,
        plane_z: (6.336, 9.806),
        plane_s11_db: -2.129,
        plane_s21_db: -25.543,
        isolated_z: (75.347, 8.075),
    },
    MomRow {
        ghz: 5.85,
        plane_z: (9.103, 57.798),
        plane_s11_db: -1.345,
        plane_s21_db: -30.892,
        isolated_z: (95.415, 54.940),
    },
];

pub(super) fn v09_wire(order: usize) -> RodDipole {
    RodDipole {
        length: 26e-3,
        width: 0.1e-3 / 0.5902,
        gap: 0.2e-3,
        center_x: 0.0,
        mid_wall: MidWall::Pec,
        height: None,
        order,
        h_rod: 1.5e-3,
        h_far: 5e-3,
        margin: 12e-3,
        pml: 8e-3,
        growth: 1.6,
        scale: 1.0,
    }
}

fn s11_db(z: c64) -> f64 {
    let z0 = c64::new(50.0, 0.0);
    20.0 * ((z - z0) / (z + z0)).norm().log10()
}

#[test]
#[ignore = "qualification: V09 installed-screen detuning (wish list RM-W03 acceptance)"]
fn v09_plane_detuning_matches_the_screen_in_sign_and_scale() {
    let order = 1;
    let isolated = v09_wire(order);
    assert!((isolated.equivalent_radius() - 0.1e-3).abs() < 1e-9);
    let pair = |wall| RodDipole {
        center_x: 18.4e-3,
        mid_wall: wall,
        height: Some(2.85e-3),
        ..isolated
    };
    let frequencies: Vec<f64> = V09_MOM.iter().map(|row| row.ghz * 1e9).collect();
    let iso = sweep(&sized("V09 isolated", isolated.problem()), &frequencies).expect("isolated");
    // Ports on both wires point along +x. A PEC wall at x = 0 images the current with the
    // same direction (I2 = I1); a magnetic wall reverses it (I2 = −I1).
    let even = sweep(&pair(MidWall::Pec).problem(), &frequencies).expect("pec wall");
    let odd = sweep(&pair(MidWall::Natural).problem(), &frequencies).expect("magnetic wall");
    for (k, row) in V09_MOM.iter().enumerate() {
        report(&format!("V09 isolated {} GHz", row.ghz), &iso[k]);
        report(
            &format!("V09 plane, PEC mid wall {} GHz", row.ghz),
            &even[k],
        );
        report(
            &format!("V09 plane, magnetic mid wall {} GHz", row.ghz),
            &odd[k],
        );
        let (ze, zo) = (
            even[k].input_impedance_ohm[0],
            odd[k].input_impedance_ohm[0],
        );
        let z11 = 0.5 * (ze + zo);
        let z21 = 0.5 * (ze - zo);
        // Two-port S from Z with 50 Ω on both ports.
        let z0 = c64::new(50.0, 0.0);
        let det = (z11 + z0) * (z11 + z0) - z21 * z21;
        let s11 = ((z11 - z0) * (z11 + z0) - z21 * z21) / det;
        let s21 = 2.0 * z21 * z0 / det;
        let (plane_db, s21_db) = (20.0 * s11.norm().log10(), 20.0 * s21.norm().log10());
        let zin = z0 * (1.0 + s11) / (1.0 - s11);
        let z_iso = iso[k].input_impedance_ohm[0];
        let mom_iso = c64::new(row.isolated_z.0, row.isolated_z.1);
        let mom_plane = c64::new(row.plane_z.0, row.plane_z.1);
        eprintln!(
            "RFQ V09 {:.2} GHz | isolated FEM {:.2}{:+.2}j ({:.2} dB) MoM {:.2}{:+.2}j ({:.2} dB) | plane FEM Zin {:.2}{:+.2}j S11 {:.2} dB S21 {:.2} dB; MoM {:.2}{:+.2}j S11 {:.2} dB S21 {:.2} dB",
            row.ghz, z_iso.re, z_iso.im, s11_db(z_iso), mom_iso.re, mom_iso.im, s11_db(mom_iso),
            zin.re, zin.im, plane_db, s21_db, mom_plane.re, mom_plane.im, row.plane_s11_db, row.plane_s21_db
        );
        for s in [&iso[k], &even[k], &odd[k]] {
            assert!(s.excitations[0].power.relative_balance_error < 0.01);
        }
        // Sign and scale: the plane collapses the radiation resistance by about an order
        // of magnitude and the match degrades to a few dB of return loss.
        let ratio = zin.re / z_iso.re;
        let mom_ratio = mom_plane.re / mom_iso.re;
        assert!(
            ratio < 2.0 * mom_ratio && ratio > 0.5 * mom_ratio,
            "R ratio {ratio} vs MoM {mom_ratio}"
        );
        assert!(plane_db > -4.0 && plane_db < -0.3, "plane S11 {plane_db}");
        assert!(
            plane_db > s11_db(z_iso) + 3.0,
            "plane must detune against isolated"
        );
        assert!(
            (s21_db - row.plane_s21_db).abs() < 6.0,
            "S21 {s21_db} vs {}",
            row.plane_s21_db
        );
    }
}

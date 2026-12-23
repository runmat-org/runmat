//! Probe-fed rectangular microstrip patch on an electrically thick grounded substrate.
use super::super::far_field::{FarField, FarFieldFrame, SymmetryPlane, WallKind};
use super::super::grid::{faces_on_plane, graded_axis, tets_in_box, StructuredGrid};
use super::super::*;
use super::antenna::{check_energy, report, sized};

pub(super) const LENGTH: f64 = 9.06e-3;
pub(super) const WIDTH: f64 = 11.86e-3;
pub(super) const HEIGHT: f64 = 1.588e-3;
/// Probe axis, 3.126 mm in from the radiating edge at x = −L/2.
pub(super) const FEED_X: f64 = -0.5 * LENGTH + 3.126e-3;
/// Half side of the square probe block.
pub(super) const FEED_HALF: f64 = 0.25e-3;

/// Mesh and open-boundary controls, in metres.
#[derive(Clone, Copy, Debug)]
pub(super) struct PatchMesh {
    pub eps_r: f64,
    pub order: usize,
    /// Cell size at the patch edges, on both sides of each edge and above the patch.
    pub edge: f64,
    /// Cell size at the middle of the patch.
    pub inner: f64,
    pub substrate_layers: usize,
    pub feed_cells: usize,
    /// Cell size in the far air.
    pub far: f64,
    /// Distance from the patch to the PML.
    pub margin: f64,
    pub pml: f64,
    pub pml_cells: usize,
}

impl PatchMesh {
    pub const BASE: Self = Self {
        eps_r: 2.2,
        order: 2,
        edge: 0.6e-3,
        inner: 0.6e-3,
        substrate_layers: 3,
        feed_cells: 2,
        far: 3.0e-3,
        margin: 7.5e-3,
        pml: 4.5e-3,
        pml_cells: 2,
    };

    pub fn problem(&self) -> FullWaveProblem {
        let feed_cell = 2.0 * FEED_HALF / self.feed_cells as f64;
        let sub = HEIGHT / self.substrate_layers as f64;
        let above = sub.min(self.edge);
        let x_air = 0.5 * LENGTH + self.margin;
        let y_air = 0.5 * WIDTH + self.margin;
        let z_air = HEIGHT + self.margin;
        let layer = |axis: &mut Vec<f64>, from: f64, sign: f64| {
            for k in 1..=self.pml_cells {
                axis.push(from + sign * self.pml * k as f64 / self.pml_cells as f64);
            }
        };
        let mut x = Vec::new();
        layer(&mut x, -x_air, -1.0);
        x.reverse();
        x.extend(graded_axis(&[
            (-x_air, self.far),
            (-0.5 * LENGTH, self.edge),
            (0.5 * (-0.5 * LENGTH + FEED_X - FEED_HALF), self.inner),
            (FEED_X - FEED_HALF, feed_cell),
            (FEED_X + FEED_HALF, feed_cell),
            (0.5 * (0.5 * LENGTH + FEED_X + FEED_HALF), self.inner),
            (0.5 * LENGTH, self.edge),
            (x_air, self.far),
        ]));
        layer(&mut x, x_air, 1.0);
        let mut y = graded_axis(&[
            (0.0, feed_cell),
            (FEED_HALF, feed_cell),
            (0.25 * WIDTH, self.inner),
            (0.5 * WIDTH, self.edge),
            (y_air, self.far),
        ]);
        layer(&mut y, y_air, 1.0);
        let mut z = graded_axis(&[(0.0, sub), (HEIGHT, above), (z_air, self.far)]);
        layer(&mut z, z_air, 1.0);
        let outer = [x_air + self.pml, y_air + self.pml, z_air + self.pml];
        let mesh = StructuredGrid::new(x, y, z).mesh(|c| usize::from(c[2] < HEIGHT));
        let (lo, hi) = ([-1.0; 3], [1.0; 3]);
        let wall = |axis: usize, value: f64| {
            let mut faces = faces_on_plane(&mesh, axis, value, lo, hi);
            if faces.is_empty() {
                // The outermost node carries the rounding of the layer sum.
                let node = mesh
                    .nodes
                    .iter()
                    .map(|n| n[axis])
                    .min_by(|a, b| (a - value).abs().total_cmp(&(b - value).abs()))
                    .unwrap();
                faces = faces_on_plane(&mesh, axis, node, lo, hi);
            }
            faces
        };
        let mut pec = wall(2, 0.0);
        pec.extend(faces_on_plane(
            &mesh,
            2,
            HEIGHT,
            [-0.5 * LENGTH, -1.0, -1.0],
            [0.5 * LENGTH, 0.5 * WIDTH, 1.0],
        ));
        pec.extend(wall(2, outer[2]));
        pec.extend(wall(1, outer[1]));
        pec.extend(wall(0, -outer[0]));
        pec.extend(wall(0, outer[0]));
        let port = tets_in_box(
            &mesh,
            [FEED_X - FEED_HALF, -1.0, 0.0],
            [FEED_X + FEED_HALF, FEED_HALF, HEIGHT],
        );
        let flux_region = tets_in_box(&mesh, [-x_air, -1.0, -1.0], [x_air, y_air, z_air]);
        FullWaveProblem {
            ports: vec![LumpedPort {
                id: "probe".into(),
                support: PortSupport::Volume(port),
                direction: [0.0, 0.0, 1.0],
                length_m: HEIGHT,
                reference_impedance_ohm: 50.0,
                symmetry_impedance_factor: 2.0,
            }],
            mesh,
            materials: vec![
                WaveMaterial::VACUUM,
                WaveMaterial::dielectric(self.eps_r, 0.0),
            ],
            element_order: self.order,
            pml: Some(CartesianPml {
                inner_min_m: [-x_air, -1.0, -1.0],
                inner_max_m: [x_air, y_air, z_air],
                thickness_m: [self.pml; 3],
                grading_order: 2.0,
                target_reflection: 1e-8,
            }),
            surfaces: vec![WaveSurface {
                triangles: pec,
                boundary: WaveBoundary::Pec,
            }],
            wave_ports: vec![],
            pec_edges: vec![],
            pec_tets: vec![],
            flux_region,
        }
    }
}

/// Frequency and height of the peak port resistance, from the parabola through the largest
/// sample and its neighbors.
fn resistance_peak(problem: &FullWaveProblem, frequencies: &[f64]) -> (f64, f64) {
    let r: Vec<f64> = frequencies
        .iter()
        .map(|&f| {
            let solution = solve(problem, f).unwrap();
            report("patch", &solution);
            check_energy(&solution);
            solution.input_impedance_ohm[0].re
        })
        .collect();
    let k = (0..r.len()).max_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap();
    assert!(k > 0 && k + 1 < r.len(), "peak outside the sweep: {r:?}");
    let (below, at, above) = (r[k - 1], r[k], r[k + 1]);
    let offset = 0.5 * (below - above) / (below - 2.0 * at + above);
    (
        frequencies[k] + offset * (frequencies[k + 1] - frequencies[k]),
        at - 0.25 * (below - above) * offset,
    )
}

/// Peak port resistance of the patch on an infinite grounded slab, from a spectral-domain
/// Galerkin moment method with entire-domain currents of both parities along the patch.
/// Spectral cutoffs of 120, 240 and 480 free-space wavenumbers give 9.4555, 9.4615 and
/// 9.4645 GHz, so the limit is 9.4675 GHz. Four current orders per direction instead of
/// three move the peak by less than 0.001 GHz and give 33.13 Ω against 33.31 Ω. On an air
/// layer the same program returns a port resistance equal to its integrated radiated power
/// to all printed digits.
const REFERENCE_PEAK_HZ: f64 = 9.4675e9;
const REFERENCE_PEAK_OHM: f64 = 33.13;

/// The patch edges carry a singular current, so the resonance follows the cell size there.
/// The transmission-line model is no reference here: at h/λ₀ = 0.05 it puts the resonance
/// at 10.0 GHz, and it reads 4 to 11 % high against measured patches of this thickness
/// (Chang, Long and Richards, IEEE T-AP 34(8), 1986).
#[test]
#[ignore = "qualification: patch resonance against a spectral-domain moment method"]
fn patch_resonance_converges_to_the_moment_method() {
    let mut last = f64::INFINITY;
    for (edge, far, sweep) in [
        (0.6e-3, 2.0e-3, [9.30e9, 9.35e9, 9.40e9]),
        (0.3e-3, 2.0e-3, [9.35e9, 9.40e9, 9.45e9]),
        (0.15e-3, 2.0e-3, [9.40e9, 9.45e9, 9.50e9]),
        // Coarser far air keeps the direct solve within memory.
        (0.075e-3, 3.0e-3, [9.40e9, 9.45e9, 9.50e9]),
    ] {
        let mesh = PatchMesh {
            edge,
            far,
            inner: 1.2e-3,
            ..PatchMesh::BASE
        };
        let (f, r) = resistance_peak(&sized("patch", mesh.problem()), &sweep);
        let shift = f / REFERENCE_PEAK_HZ - 1.0;
        let level = r / REFERENCE_PEAK_OHM - 1.0;
        eprintln!(
            "RFQ patch edge {:.3} mm: peak R {r:.2} ohm at {:.4} GHz ({:+.2} %, R {:+.2} %)",
            edge * 1e3,
            f / 1e9,
            shift * 100.0,
            level * 100.0
        );
        assert!(shift.abs() < last, "no convergence at {edge}");
        last = shift.abs();
        assert!(level.abs() < 0.03, "{level}");
    }
    assert!(last < 0.0025, "{last}");
}

#[test]
#[ignore = "qualification: patch resonance against PML depth, cells and distance"]
fn patch_resonance_is_insensitive_to_the_open_boundary() {
    let base = PatchMesh::BASE;
    let sweep = [9.28e9, 9.33e9, 9.38e9];
    let (reference, _) = resistance_peak(&sized("patch", base.problem()), &sweep);
    for (label, mesh, limit) in [
        (
            "4 PML cells",
            PatchMesh {
                pml_cells: 4,
                ..base
            },
            5e-4,
        ),
        (
            "9 mm PML",
            PatchMesh {
                pml: 9.0e-3,
                pml_cells: 4,
                ..base
            },
            5e-4,
        ),
        // The added air also changes the mesh around the patch.
        (
            "12 mm margin",
            PatchMesh {
                margin: 12.0e-3,
                ..base
            },
            5e-3,
        ),
    ] {
        let (f, _) = resistance_peak(&sized(label, mesh.problem()), &sweep);
        eprintln!(
            "RFQ patch {label}: {:.4} GHz vs {:.4} GHz",
            f / 1e9,
            reference / 1e9
        );
        assert!((f / reference - 1.0).abs() < limit, "{label}: {f}");
    }
}

/// The same patch on an air layer over an infinite ground plane. Far fields come from the
/// solved near field; the reference is a spectral-domain Galerkin moment method with
/// entire-domain currents. The off-center probe excites currents of both parities along the
/// patch, and the reference includes both: its port resistance, 33.86 Ω at 13 GHz, equals
/// its integrated radiated power.
#[test]
#[ignore = "qualification: air patch pattern against a spectral-domain moment method"]
fn air_patch_pattern_matches_the_moment_method() {
    let mesh = PatchMesh {
        eps_r: 1.0,
        edge: 0.15e-3,
        ..PatchMesh::BASE
    };
    let problem = sized("air patch", mesh.problem());
    let solution = solve(&problem, 13.0e9).unwrap();
    report("air patch", &solution);
    let planes = [
        SymmetryPlane::symmetry(1, WallKind::Magnetic),
        SymmetryPlane::ground(2),
    ];
    let field = FarField::new(&problem, &solution, 0, &planes, FarFieldFrame::default()).unwrap();
    let mut worst = 0.0_f64;
    // θ and φ in degrees, directivity in dBi.
    for (theta, phi, exact) in [
        (0.0, 0.0, 8.395),
        (30.0, 0.0, 3.188),
        (30.0, 180.0, 7.585),
        (60.0, 180.0, 2.518),
        (30.0, 90.0, 6.447),
        (60.0, 90.0, 1.585),
    ] {
        let pattern = field.pattern(&[f64::to_radians(theta)], &[f64::to_radians(phi)], 0.0);
        let found = 10.0 * pattern.directivity[0].log10();
        eprintln!("RFQ air patch θ {theta} φ {phi}: D {found:.3} dBi vs {exact:.3} dBi");
        worst = worst.max((found - exact).abs());
    }
    let powers = field.powers();
    eprintln!("RFQ air patch: {powers:?}");
    assert!(worst < 0.1, "{worst}");
    let resistance = solution.input_impedance_ohm[0].re;
    assert!((resistance / 33.855 - 1.0).abs() < 0.01, "{resistance}");
    assert!((powers.radiated_w / powers.absorbed_by_open_boundary_w - 1.0).abs() < 0.005);
}

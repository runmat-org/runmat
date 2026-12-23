//! An antenna installed in a phone-sized body: a conducting chassis between two glass
//! covers, with an inverted-F antenna in a plastic-filled clearance at one short end.
use super::super::grid::{faces_on_plane, graded_axis, tets_in_box, StructuredGrid};
use super::super::*;

const MM: f64 = 1e-3;
const HALF_WIDTH: f64 = 36.0 * MM;
const BOTTOM: f64 = -73.0 * MM;
const TOP: f64 = 73.0 * MM;
/// The chassis ends here; the antenna sits between it and the short edge.
const CHASSIS_TOP: f64 = 65.0 * MM;
const HALF_THICKNESS: f64 = 2.0 * MM;
const GLASS: f64 = 0.8 * MM;

/// Cell sizes in metres.
#[derive(Clone, Copy, Debug)]
pub(super) struct PhoneMesh {
    /// At the antenna's edges and gap.
    pub antenna: f64,
    /// Along the body.
    pub body: f64,
    /// In the far air.
    pub air: f64,
    /// Layers through each cover and through the chassis.
    pub glass_layers: usize,
}

impl PhoneMesh {
    /// 650,016 tetrahedra, 3.7 million unknowns.
    pub const INSTALLED: Self = Self {
        antenna: 0.5 * MM,
        body: 4.0 * MM,
        air: 6.0 * MM,
        glass_layers: 1,
    };

    pub fn problem(&self) -> FullWaveProblem {
        let (margin, pml) = (18.0 * MM, 12.0 * MM);
        let (a, body, air) = (self.antenna, self.body, self.air);
        let sheet = HALF_THICKNESS;
        let outer = HALF_THICKNESS + GLASS;
        let pml_layers = |axis: &mut Vec<f64>| {
            let last = axis[axis.len() - 1];
            axis.extend([last + 0.5 * pml, last + pml]);
            let first = axis[0];
            axis.splice(0..0, [first - pml, first - 0.5 * pml]);
        };
        let mut x = graded_axis(&[
            (-HALF_WIDTH - margin, air),
            (-HALF_WIDTH, body),
            (-15.0 * MM, body),
            (-3.0 * MM, a),
            (-2.0 * MM, a),
            (1.0 * MM, a),
            (2.0 * MM, a),
            (6.0 * MM, 2.0 * a),
            (10.0 * MM, a),
            (20.0 * MM, body),
            (HALF_WIDTH, body),
            (HALF_WIDTH + margin, air),
        ]);
        let mut y = graded_axis(&[
            (BOTTOM - margin, air),
            (BOTTOM, body),
            (0.7 * CHASSIS_TOP, body),
            (CHASSIS_TOP, a),
            (CHASSIS_TOP + 1.0 * MM, a),
            (69.0 * MM, a),
            (70.0 * MM, a),
            (TOP, 2.0 * a),
            (TOP + margin, air),
        ]);
        let glass = GLASS / self.glass_layers as f64;
        let mut z = graded_axis(&[
            (-outer - margin, air),
            (-outer, glass),
            (-sheet, glass),
            (0.0, 2.0 * glass),
            (sheet, glass),
            (outer, glass),
            (outer + margin, air),
        ]);
        let inner = [&x, &y, &z].map(|axis| (axis[0], axis[axis.len() - 1]));
        for axis in [&mut x, &mut y, &mut z] {
            pml_layers(axis);
        }
        let ends = [&x, &y, &z].map(|axis| [axis[0], axis[axis.len() - 1]]);
        let mesh = StructuredGrid::new(x, y, z).mesh(|c| {
            let on_body = c[0].abs() < HALF_WIDTH && c[1] > BOTTOM && c[1] < TOP;
            match c[2].abs() {
                depth if on_body && depth < sheet => 2,
                depth if on_body && depth < outer => 1,
                _ => 0,
            }
        });
        let everywhere = ([-1.0; 3], [1.0; 3]);
        let mut pec: Vec<[usize; 3]> = (0..3)
            .flat_map(|axis| ends[axis].map(|value| (axis, value)))
            .flat_map(|(axis, value)| {
                faces_on_plane(&mesh, axis, value, everywhere.0, everywhere.1)
            })
            .collect();
        // Shorting leg, arm and feed leg of the antenna, in the plane of the chassis top.
        for ([x0, x1], [y0, y1]) in [
            ([-3.0, -2.0], [65.0, 70.0]),
            ([-3.0, 10.0], [69.0, 70.0]),
            ([1.0, 2.0], [66.0, 70.0]),
        ] {
            pec.extend(faces_on_plane(
                &mesh,
                2,
                sheet,
                [x0 * MM, y0 * MM, -1.0],
                [x1 * MM, y1 * MM, 1.0],
            ));
        }
        let gap = faces_on_plane(
            &mesh,
            2,
            sheet,
            [1.0 * MM, CHASSIS_TOP, -1.0],
            [2.0 * MM, CHASSIS_TOP + 1.0 * MM, 1.0],
        );
        assert!(!gap.is_empty() && pec.len() > 100);
        let chassis = tets_in_box(
            &mesh,
            [-HALF_WIDTH + 0.5 * MM, BOTTOM + 0.5 * MM, -sheet],
            [HALF_WIDTH - 0.5 * MM, CHASSIS_TOP, sheet],
        );
        let flux_region = tets_in_box(&mesh, inner.map(|i| i.0), inner.map(|i| i.1));
        FullWaveProblem {
            ports: vec![LumpedPort {
                id: "feed".into(),
                support: PortSupport::Surface(gap),
                direction: [0.0, 1.0, 0.0],
                length_m: 1.0 * MM,
                reference_impedance_ohm: 50.0,
                symmetry_impedance_factor: 1.0,
            }],
            wave_ports: vec![],
            materials: vec![
                WaveMaterial::VACUUM,
                WaveMaterial::dielectric(6.5, 0.015),
                WaveMaterial::dielectric(3.0, 0.005),
            ],
            element_order: 2,
            pml: Some(CartesianPml {
                inner_min_m: inner.map(|i| i.0),
                inner_max_m: inner.map(|i| i.1),
                thickness_m: [pml; 3],
                grading_order: 2.0,
                target_reflection: 1e-6,
            }),
            surfaces: vec![WaveSurface {
                triangles: pec,
                boundary: WaveBoundary::Pec,
            }],
            pec_edges: vec![],
            pec_tets: chassis,
            flux_region,
            mesh,
        }
    }
}

/// Phone-scale run of the iterative solver. The published references are smaller antennas
/// (`patch`, `antenna`); this case checks that the preconditioner carries over to an
/// installed antenna and that the power balance closes independently of the solver.
#[test]
#[ignore = "qualification: installed antenna, 3.7 million unknowns, 44 GB"]
fn installed_antenna_solves_iteratively_and_closes_its_power_balance() {
    let problem = PhoneMesh::INSTALLED.problem();
    let solution = solve_with(&problem, 5.5e9, LinearMethod::Iterative).unwrap();
    super::antenna::report("phone", &solution);
    let power = &solution.excitations[0].power;
    eprintln!(
        "RFQ phone: Zin {:.4} ohm, efficiency {:.4}, {} iterations, solve {:.0} s",
        solution.input_impedance_ohm[0],
        power.radiation_efficiency(),
        solution.diagnostics.iterations,
        solution.diagnostics.solve_s
    );
    super::antenna::check_energy(&solution);
    assert!(solution.diagnostics.iterations < 250);
    let lost = (power.volume_loss_w + power.pml_absorbed_w) / power.accepted_w;
    assert!((lost - 1.0).abs() < 1e-6);
}

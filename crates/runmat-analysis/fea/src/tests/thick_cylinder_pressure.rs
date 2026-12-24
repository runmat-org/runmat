//! Thick-walled cylinder under internal pressure against the Lamé solution.
//!
//! Reference: Timoshenko & Goodier, *Theory of Elasticity*, 3rd ed., §33. A long cylinder of
//! inner radius `a` and outer radius `b` with internal pressure `p` and a free outer surface has
//!
//! ```text
//! σ_rr = A − B/r²,  σ_θθ = A + B/r²,  A = p a² / (b² − a²),  B = p a² b² / (b² − a²)
//! ```
//!
//! and, in plane strain (`ε_zz = 0`), `σ_zz = 2 ν A` and
//! `u_r = (1 + ν)/E · ((1 − 2ν) A r + B / r)`. A positive internal pressure pushes into the bore
//! wall: the hoop stress is tensile, largest at the bore (`σ_θθ(a) = p (b² + a²)/(b² − a²)`), the
//! radial stress is `−p` at the bore, and the bore moves outward.
//!
//! The model is a quarter of a slice: symmetry on the planes `x = 0` and `y = 0` and on both end
//! faces, which enforces plane strain exactly. Tet4 elements carry constant strain, so element
//! stresses are compared with the exact field at the element centroid.
use runmat_analysis_core::{
    AnalysisConstraint, AnalysisModel, CoordinateFrame, ExcitationAction, ExcitationTarget,
    MaterialElasticityModel, MaterialMechanicalModel, ProcedureStep, PropertyRegionTarget,
    RegionTarget, StructuralConstraint, StructuralConstraintKind,
};
use runmat_meshing_core::{
    fixtures::{extruded_mesh, fixture_boundary_selection, PlanarSection},
    SolverMeshArtifact,
};

use crate::{
    fixtures::{
        fixture_model, replace_fixture_excitations, FixtureExcitation, FixtureExcitationKind,
        FixtureId,
    },
    ComputeBackend, LinearStaticSolveOptions,
};

const INNER_RADIUS_M: f64 = 0.1;
const OUTER_RADIUS_M: f64 = 0.2;
const SLICE_M: f64 = 0.01;
const RADIAL_CELLS: usize = 16;
const ANGULAR_CELLS: usize = 32;
const YOUNGS_MODULUS_PA: f64 = 200.0e9;
const POISSON_RATIO: f64 = 0.3;
const PRESSURE_PA: f64 = 10.0e6;

/// Quarter annulus `a ≤ r ≤ b`, `0 ≤ θ ≤ π/2` on a polar grid.
fn quarter_annulus() -> PlanarSection {
    let mut section = PlanarSection::default();
    let index = |i: usize, j: usize| j * (RADIAL_CELLS + 1) + i;
    for j in 0..=ANGULAR_CELLS {
        let theta = std::f64::consts::FRAC_PI_2 * j as f64 / ANGULAR_CELLS as f64;
        let (sin, cos) = if j == ANGULAR_CELLS {
            (1.0, 0.0)
        } else {
            theta.sin_cos()
        };
        for i in 0..=RADIAL_CELLS {
            let r =
                INNER_RADIUS_M + (OUTER_RADIUS_M - INNER_RADIUS_M) * i as f64 / RADIAL_CELLS as f64;
            section.points.push([r * cos, r * sin]);
        }
    }
    let mut label = |a: usize, b: usize, name: &str| {
        section
            .boundary_edges
            .insert((a.min(b), a.max(b)), name.to_string());
    };
    for j in 0..ANGULAR_CELLS {
        label(index(0, j), index(0, j + 1), "bore");
        label(index(RADIAL_CELLS, j), index(RADIAL_CELLS, j + 1), "outer");
    }
    for i in 0..RADIAL_CELLS {
        label(index(i, 0), index(i + 1, 0), "plane_y0");
        label(
            index(i, ANGULAR_CELLS),
            index(i + 1, ANGULAR_CELLS),
            "plane_x0",
        );
    }
    for j in 0..ANGULAR_CELLS {
        for i in 0..RADIAL_CELLS {
            // Counter-clockwise: increasing r, then increasing θ.
            let quad = [
                index(i, j),
                index(i + 1, j),
                index(i + 1, j + 1),
                index(i, j + 1),
            ];
            section.triangles.push([quad[0], quad[1], quad[2]]);
            section.triangles.push([quad[0], quad[2], quad[3]]);
        }
    }
    section
}

fn bound_target(mesh: &SolverMeshArtifact, name: &str) -> RegionTarget {
    let mut target = RegionTarget::boundary(fixture_boundary_selection(name));
    let entities = mesh
        .topology
        .boundary_faces
        .iter()
        .flat_map(|face| face.provenance.iter())
        .filter(|entity| target.matches_persistent_entity(entity))
        .cloned()
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    target.bind_resolved_entities(entities).unwrap();
    target
}

fn cylinder_model(mesh: &SolverMeshArtifact) -> AnalysisModel {
    let mut model = fixture_model(FixtureId::CantileverLinearStatic);
    model.thermal = None;
    model.thermo_mechanical = None;
    model.electro_thermal = None;
    model.electromagnetic = None;
    model.constraints.clear();
    model.boundaries.clear();
    model.initial_conditions.clear();
    model.connectors.clear();
    model.response_spectra.clear();
    model.random_excitations.clear();
    model.frame = CoordinateFrame::Global;
    model.sequence.steps = vec![ProcedureStep::structural_static("pressurize")];
    let mut steel = model.materials[0].clone();
    steel.material_id = "steel".into();
    steel.name = "steel".into();
    steel.mass_density_kg_per_m3 = Some(runmat_types::physical::Quantity::new(7850.0));
    steel.elasticity = Some(MaterialElasticityModel::IsotropicLinear(
        MaterialMechanicalModel {
            youngs_modulus_pa: runmat_types::physical::Quantity::new(YOUNGS_MODULUS_PA),
            poisson_ratio: runmat_types::physical::Quantity::new(POISSON_RATIO),
        },
    ));
    model.materials = vec![steel];
    let mut assignment = model.material_assignments[0].clone();
    assignment.target =
        PropertyRegionTarget::solid(runmat_meshing_core::fixtures::fixture_solid("extruded"));
    assignment.expected_material_id = "steel".into();
    assignment.assigned_material_id = "steel".into();
    model.material_assignments = vec![assignment];
    for face in ["plane_x0", "plane_y0", "z_min", "z_max"] {
        model
            .constraints
            .push(AnalysisConstraint::Structural(StructuralConstraint {
                constraint_id: format!("symmetry_{face}"),
                frame: CoordinateFrame::Global,
                kind: StructuralConstraintKind::Symmetry {
                    target: bound_target(mesh, face),
                },
            }));
    }
    replace_fixture_excitations(
        &mut model,
        vec![FixtureExcitation {
            id: "internal_pressure".into(),
            region_id: "bore".into(),
            kind: FixtureExcitationKind::Pressure(PRESSURE_PA),
        }],
    );
    let bore = bound_target(mesh, "bore");
    for excitation in &mut model.excitations {
        if let ExcitationAction::Pressure(action) = excitation {
            action.target = ExcitationTarget::Region(bore.clone());
        }
    }
    model
}

struct Lame {
    a: f64,
    b: f64,
}

impl Lame {
    fn exact() -> Self {
        let (inner, outer) = (INNER_RADIUS_M.powi(2), OUTER_RADIUS_M.powi(2));
        Self {
            a: PRESSURE_PA * inner / (outer - inner),
            b: PRESSURE_PA * inner * outer / (outer - inner),
        }
    }
    fn radial_stress(&self, r: f64) -> f64 {
        self.a - self.b / (r * r)
    }
    fn hoop_stress(&self, r: f64) -> f64 {
        self.a + self.b / (r * r)
    }
    fn axial_stress(&self) -> f64 {
        2.0 * POISSON_RATIO * self.a
    }
    fn radial_displacement(&self, r: f64) -> f64 {
        (1.0 + POISSON_RATIO) / YOUNGS_MODULUS_PA
            * ((1.0 - 2.0 * POISSON_RATIO) * self.a * r + self.b / r)
    }
}

#[test]
fn internal_pressure_on_a_thick_cylinder_matches_lame_hoop_tension_and_outward_bore() {
    let mesh = extruded_mesh(
        &quarter_annulus(),
        &[0.0, SLICE_M, 2.0 * SLICE_M],
        "z_min",
        "z_max",
    );
    let model = cylinder_model(&mesh);
    let result = crate::run_linear_static_with_options(
        &model,
        ComputeBackend::Cpu,
        LinearStaticSolveOptions {
            solver_mesh: Some(mesh.clone()),
            require_solver_mesh_for_solid: true,
            ..LinearStaticSolveOptions::default()
        },
    )
    .expect("the pressurized cylinder must solve");
    let exact = Lame::exact();
    let peak_hoop = exact.hoop_stress(INNER_RADIUS_M);
    assert!((peak_hoop / (PRESSURE_PA * 5.0 / 3.0) - 1.0).abs() < 1.0e-12);

    // Radial displacement of every node: the bore and the outer surface move outward. Tet4
    // displacements converge at second order; this mesh is within 1 % of the exact field.
    let displacement = result
        .field(crate::FEA_FIELD_STRUCTURAL_DISPLACEMENT)
        .unwrap()
        .as_host_f64()
        .unwrap();
    let mut worst_displacement = 0.0_f64;
    let mut bore_nodes = 0;
    for (node, u) in mesh.topology.nodes.iter().zip(displacement.chunks_exact(3)) {
        let [x, y, _] = node.coordinates_m.canonical_value();
        let r = x.hypot(y);
        let radial = (u[0] * x + u[1] * y) / r;
        let expected = exact.radial_displacement(r);
        if (r - INNER_RADIUS_M).abs() < 1.0e-12 {
            assert!(radial > 0.0, "bore node moved inward: u_r={radial}");
            bore_nodes += 1;
        }
        worst_displacement = worst_displacement.max((radial / expected - 1.0).abs());
        // The middle layer is free in z; the split of each prism leaves only a residual u_z.
        assert!(
            u[2].abs() <= 1.0e-3 * expected,
            "plane strain: u_z={}",
            u[2]
        );
    }
    assert_eq!(bore_nodes, (ANGULAR_CELLS + 1) * 3);
    assert!(
        worst_displacement <= 0.01,
        "worst relative radial displacement error {worst_displacement}"
    );

    // Element stresses in polar components at the element centroid. Engineering ordering is
    // xx, yy, zz, yz, xz, xy. A constant-strain element spans a radial cell h = (b − a)/16 over
    // which σ_θθ changes by about 10 % of its bore value, and the prism split adds an
    // element-to-element scatter of the same size; that scatter cancels in the mean over each
    // ring of cells. Each element is held to 12 % of the peak hoop stress and each ring mean to
    // 2 %. On this mesh the worst element errors are 10 % (hoop), 7 % (radial) and 5 % (axial).
    let projection = crate::topology::AnalysisProjection::derive(&mesh).unwrap();
    let stress = result
        .field(crate::FEA_FIELD_STRUCTURAL_STRESS)
        .unwrap()
        .as_host_f64()
        .unwrap();
    assert_eq!(stress.len(), projection.elements.len() * 6);
    let cell = (OUTER_RADIUS_M - INNER_RADIUS_M) / RADIAL_CELLS as f64;
    let (mut worst_hoop, mut worst_radial, mut worst_axial) = (0.0_f64, 0.0_f64, 0.0_f64);
    // Per ring: summed hoop error, summed radial error, element count.
    let mut rings = vec![(0.0, 0.0, 0usize); RADIAL_CELLS];
    for (element, sigma) in projection.elements.iter().zip(stress.chunks_exact(6)) {
        let [x, y, _] = element.centroid_m;
        let r = x.hypot(y);
        let (sin, cos) = (y / r, x / r);
        let (sxx, syy, szz, sxy) = (sigma[0], sigma[1], sigma[2], sigma[5]);
        let radial = sxx * cos * cos + syy * sin * sin + 2.0 * sxy * sin * cos;
        let hoop = sxx * sin * sin + syy * cos * cos - 2.0 * sxy * sin * cos;
        let ring = (((r - INNER_RADIUS_M) / cell) as usize).min(RADIAL_CELLS - 1);
        if ring == 0 {
            assert!(
                hoop > 0.0,
                "bore element hoop stress is not tensile: {hoop}"
            );
            assert!(
                radial < 0.0,
                "bore element radial stress is not compressive: {radial}"
            );
        }
        let hoop_error = (hoop - exact.hoop_stress(r)) / peak_hoop;
        let radial_error = (radial - exact.radial_stress(r)) / peak_hoop;
        worst_hoop = worst_hoop.max(hoop_error.abs());
        worst_radial = worst_radial.max(radial_error.abs());
        worst_axial = worst_axial.max(((szz - exact.axial_stress()) / peak_hoop).abs());
        rings[ring].0 += hoop_error;
        rings[ring].1 += radial_error;
        rings[ring].2 += 1;
    }
    let worst_ring = rings
        .iter()
        .map(|&(hoop, radial, count)| {
            (hoop / count as f64)
                .abs()
                .max((radial / count as f64).abs())
        })
        .fold(0.0_f64, f64::max);
    eprintln!(
        "thick cylinder: worst u_r error {worst_displacement:.4}; worst element error / peak hoop: \
         hoop {worst_hoop:.4}, radial {worst_radial:.4}, axial {worst_axial:.4}; worst ring-mean \
         error {worst_ring:.4}"
    );
    assert!(worst_hoop <= 0.12, "worst hoop error {worst_hoop}");
    assert!(worst_radial <= 0.12, "worst radial error {worst_radial}");
    assert!(worst_axial <= 0.12, "worst axial error {worst_axial}");
    assert!(worst_ring <= 0.02, "worst ring-mean error {worst_ring}");
    assert!(result.structural_static_balance.as_ref().unwrap().accepted);
}

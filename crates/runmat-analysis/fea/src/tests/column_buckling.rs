//! Fixed-free solid column under axial compression against Euler's critical load.
//!
//! Reference: Timoshenko & Gere, *Theory of Elastic Stability*, 2nd ed., §2.1: a column fixed at
//! its base and free at its loaded top buckles at `P_cr = π² E I / (4 L²)`. The column here is the
//! /physics/structural preload example: 1 m steel, 100 × 50 mm section, 250 kN, weak axis
//! `I = 100 · 50³ / 12 mm⁴`, so `P_cr = 514.0 kN` and the load factor is `2.056`. Shear
//! flexibility lowers it by `P_cr / (κ G A) = 0.16 %` (Timoshenko & Gere §2.17).
//!
//! The same column loaded by a uniform pressure on its top face is checked too: a positive
//! pressure pushes into the face, so the column shortens by `P L / (E A)` and buckles at the same
//! positive load factor.
use runmat_analysis_core::{
    AnalysisConstraint, AnalysisModel, CoordinateFrame, ExcitationAction, ExcitationTarget,
    MaterialElasticityModel, MaterialMechanicalModel, ProcedureStep, PropertyRegionTarget,
    RegionTarget, StructuralConstraint, StructuralConstraintKind,
};
use runmat_meshing_core::{
    fixtures::{elevate_planar_tet4_fixture, fixture_boundary_selection, layered_box_mesh},
    SolverMeshArtifact,
};

use crate::{
    fixtures::{
        fixture_model, replace_fixture_excitations, FixtureExcitation, FixtureExcitationKind,
        FixtureId,
    },
    ComputeBackend, LinearStaticSolveOptions,
};

pub(super) const LENGTH_M: f64 = 1.0;
pub(super) const WIDTH_M: f64 = 0.1;
pub(super) const THICKNESS_M: f64 = 0.05;
pub(super) const YOUNGS_MODULUS_PA: f64 = 200.0e9;
pub(super) const POISSON_RATIO: f64 = 0.3;
const AXIAL_LOAD_N: f64 = 250.0e3;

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

fn column_model(mesh: &SolverMeshArtifact, axial: FixtureExcitationKind) -> AnalysisModel {
    loaded_column_model(mesh, &[("column_x_max", axial)])
}

/// The steel column fixed at `x = 0` with one load on each named face.
pub(super) fn loaded_column_model(
    mesh: &SolverMeshArtifact,
    loads: &[(&str, FixtureExcitationKind)],
) -> AnalysisModel {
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
    model.sequence.steps = vec![ProcedureStep::structural_static("preload")];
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
        PropertyRegionTarget::solid(runmat_meshing_core::fixtures::fixture_solid("column"));
    assignment.expected_material_id = "steel".into();
    assignment.assigned_material_id = "steel".into();
    model.material_assignments = vec![assignment];
    model
        .constraints
        .push(AnalysisConstraint::Structural(StructuralConstraint {
            constraint_id: "fixed_base".into(),
            frame: CoordinateFrame::Global,
            kind: StructuralConstraintKind::Fixed {
                target: bound_target(mesh, "column_x_min"),
            },
        }));
    replace_fixture_excitations(
        &mut model,
        loads
            .iter()
            .map(|(face, kind)| FixtureExcitation {
                id: format!("load_{face}"),
                region_id: (*face).into(),
                kind: *kind,
            })
            .collect(),
    );
    assert_eq!(model.excitations.len(), loads.len());
    for (excitation, (face, _)) in model.excitations.iter_mut().zip(loads) {
        let (ExcitationAction::Traction(action) | ExcitationAction::Pressure(action)) = excitation
        else {
            panic!("the column takes tractions and pressures only");
        };
        action.target = ExcitationTarget::Region(bound_target(mesh, face));
    }
    model
}

pub(super) fn column_mesh() -> SolverMeshArtifact {
    elevate_planar_tet4_fixture(layered_box_mesh(
        [40, 4, 2],
        [LENGTH_M, WIDTH_M, THICKNESS_M],
        &[(WIDTH_M + 1.0, "column")],
    ))
}

/// Static preload of the column and its first `count` buckling modes.
fn preload_and_buckle(
    mesh: &SolverMeshArtifact,
    model: &AnalysisModel,
    count: usize,
    relative_tolerance: f64,
) -> (
    crate::FeaRunResult,
    crate::solve::buckling::BucklingSolveResult,
) {
    let plan =
        crate::constraints::CanonicalStructuralConstraintPlan::compile_for_model(model, Some(mesh))
            .unwrap();
    let topology_digest = plan.topology.discretization_digest();
    let preload = crate::run_linear_static_with_prepared_constraint_plan_and_linearization(
        model,
        ComputeBackend::Cpu,
        LinearStaticSolveOptions {
            solver_mesh: Some(mesh.clone()),
            require_solver_mesh_for_solid: true,
            ..LinearStaticSolveOptions::default()
        },
        &plan,
        topology_digest,
        None,
    )
    .unwrap();
    let excitations = crate::excitation::realize_step_excitations(
        model,
        &model.sequence.steps[0],
        crate::excitation::ExcitationSamplePoint::Static,
    )
    .unwrap();
    let summary = crate::assembly::assemble_structural_system_with_constraint_plan(
        model,
        &excitations,
        Some(mesh.clone()),
        crate::assembly::StructuralFormulationRequirement::SyntheticOperator,
        &plan,
    )
    .unwrap();
    assert!(
        summary.dof_count > 400,
        "the column must exercise the Lanczos path"
    );
    let solved = crate::solve::buckling::solve_eigenvalue_buckling(
        &summary,
        &preload.linearization,
        count,
        relative_tolerance,
        256,
    )
    .unwrap();
    (preload.run, solved)
}

fn euler_factor() -> f64 {
    let second_moment = WIDTH_M * THICKNESS_M.powi(3) / 12.0;
    let euler_load = std::f64::consts::PI.powi(2) * YOUNGS_MODULUS_PA * second_moment
        / (4.0 * LENGTH_M * LENGTH_M);
    euler_load / AXIAL_LOAD_N
}

// witness: FEA-DYNAMICS-PRESTRESS-001/references @ structural_stability/tet10/numerical_kernel;
//   coverage: partial;
//   check: euler-column; boundary: A fixed-free Tet10 solid column (1 m, 100 x 50 mm, 250 kN) converges its buckling
//   eigenpairs to the authored relative tolerance and matches Euler's fixed-free load within 1 %;
//   frames, plates and mesh-convergence studies are not covered.
#[test]
fn fixed_free_column_buckles_at_the_euler_load_with_converged_eigenpairs() {
    let mesh = column_mesh();
    let model = column_model(
        &mesh,
        FixtureExcitationKind::Traction([-AXIAL_LOAD_N / (WIDTH_M * THICKNESS_M), 0.0, 0.0]),
    );
    // The study planner's defaults: the baseline algebraic target and 256 restarts.
    let relative_tolerance = 1.0e-8;
    let (_, solved) = preload_and_buckle(&mesh, &model, 4, relative_tolerance);
    let residuals = solved
        .modes
        .iter()
        .map(|mode| mode.residual_norm)
        .collect::<Vec<_>>();
    assert!(
        solved.converged,
        "iterations={} residuals={residuals:?}",
        solved.iteration_count
    );
    assert_eq!(solved.modes.len(), 4);
    assert!(residuals.iter().all(|&r| r <= relative_tolerance));

    let euler_factor = euler_factor();
    let first = solved.modes[0].load_factor;
    eprintln!(
        "column buckling: load factors {:?}, Euler fixed-free {euler_factor:.5} (P_cr {:.1} kN), first/Euler {:.5}, residuals {residuals:?}, iterations {}",
        solved.modes.iter().map(|mode| mode.load_factor).collect::<Vec<_>>(),
        euler_factor * AXIAL_LOAD_N / 1.0e3,
        first / euler_factor,
        solved.iteration_count
    );
    assert!(
        (first / euler_factor - 1.0).abs() <= 0.01,
        "first load factor {first} vs Euler {euler_factor}"
    );
}

/// A positive pressure on the free end of the fixed-free column pushes into the face: the column
/// shortens by `P L / (E A)`, carries axial compression and buckles at the positive Euler load
/// factor.
#[test]
fn positive_pressure_on_the_column_top_compresses_it_and_buckles_at_the_euler_load() {
    let mesh = column_mesh();
    let pressure_pa = AXIAL_LOAD_N / (WIDTH_M * THICKNESS_M);
    let model = column_model(&mesh, FixtureExcitationKind::Pressure(pressure_pa));
    let relative_tolerance = 1.0e-8;
    let (preload, solved) = preload_and_buckle(&mesh, &model, 2, relative_tolerance);

    // Shortening: the mean axial displacement of the loaded face is -P L / (E A). The fixed base
    // also restrains the Poisson expansion within about one width of the base, which stiffens
    // the column by much less than the 2 % allowed here.
    let displacement = preload
        .field(crate::FEA_FIELD_STRUCTURAL_DISPLACEMENT)
        .unwrap()
        .as_host_f64()
        .unwrap();
    let (sum, count) = mesh
        .topology
        .nodes
        .iter()
        .zip(displacement.chunks_exact(3))
        .filter(|(node, _)| (node.coordinates_m.canonical_value()[0] - LENGTH_M).abs() < 1.0e-12)
        .fold((0.0, 0usize), |(sum, count), (_, u)| {
            (sum + u[0], count + 1)
        });
    let tip = sum / count as f64;
    let expected_tip = -pressure_pa * LENGTH_M / YOUNGS_MODULUS_PA;
    assert!(
        tip < 0.0 && (tip / expected_tip - 1.0).abs() <= 0.02,
        "tip displacement {tip} vs {expected_tip}"
    );
    // Away from both ends every element carries the axial compression -p.
    let projection = crate::topology::AnalysisProjection::derive(&mesh).unwrap();
    let stress = preload
        .field(crate::FEA_FIELD_STRUCTURAL_STRESS)
        .unwrap()
        .as_host_f64()
        .unwrap();
    for (element, sigma) in projection.elements.iter().zip(stress.chunks_exact(6)) {
        let x = element.centroid_m[0];
        if (0.25 * LENGTH_M..0.75 * LENGTH_M).contains(&x) {
            assert!(
                (sigma[0] / -pressure_pa - 1.0).abs() <= 0.02,
                "sigma_xx {} at x={x} vs {}",
                sigma[0],
                -pressure_pa
            );
        }
    }

    assert!(solved.converged, "iterations={}", solved.iteration_count);
    let euler_factor = euler_factor();
    let first = solved.modes[0].load_factor;
    eprintln!(
        "column pressure buckling: tip {tip:.6e} m (expected {expected_tip:.6e}), load factors {:?}, Euler {euler_factor:.5}",
        solved.modes.iter().map(|mode| mode.load_factor).collect::<Vec<_>>(),
    );
    assert!(
        first > 0.0 && (first / euler_factor - 1.0).abs() <= 0.01,
        "first load factor {first} vs Euler {euler_factor}"
    );
}

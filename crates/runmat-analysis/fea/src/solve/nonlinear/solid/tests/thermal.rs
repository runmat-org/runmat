//! Restrained thermal stress through the J2 solid: σ = −E α ΔT until yield, then the
//! hardening plateau, against the closed-form uniaxial answer.
use super::*;
use runmat_analysis_core::{ExcitationTarget, ProcedureStep, ThermoMechanicalDomain};

const REFERENCE_K: f64 = 293.15;
const ALPHA: f64 = 1.0e-3;
const DELTA_K: f64 = 10.0;
const E: f64 = 1200.0;
const YIELD: f64 = 5.0;
const HARDENING: f64 = 30.0;

/// A unit tetrahedron, heated uniformly, held at `x` on every node, with anchor planes
/// `y = 0` and `z = 0`, so it carries a uniaxial stress `σxx` and expands freely sideways.
fn heated_restrained_tetrahedron(
    order: ElementOrder,
) -> (
    runmat_analysis_core::AnalysisModel,
    runmat_meshing_core::SolverMeshArtifact,
    AssemblySummary,
) {
    let (mut model, mesh, _) = fixture(order, true);
    model.thermo_mechanical = Some(ThermoMechanicalDomain {
        reference_temperature: runmat_analysis_core::Temperature::new(REFERENCE_K),
    });
    for material in &mut model.materials {
        let thermal = material.thermal.as_mut().expect("fixture thermal material");
        thermal.reference_temperature_k = runmat_types::physical::Temperature::new(REFERENCE_K);
        thermal.expansion_coefficient_per_k = runmat_types::physical::ThermalExpansion::new(ALPHA);
    }
    crate::fixtures::append_fixture_temperature_field(
        &mut model,
        "heating",
        REFERENCE_K + DELTA_K,
        ExcitationTarget::WholeModel,
    );
    model.sequence.steps = vec![ProcedureStep::coupled(
        "heating",
        runmat_analysis_core::CoupledPhysicsFamily::Thermomechanical,
        runmat_analysis_core::AnalysisProcedure::Nonlinear,
    )];
    let excitations = crate::excitation::realize_step_excitations(
        &model,
        &model.sequence.steps[0],
        crate::excitation::ExcitationSamplePoint::Static,
    )
    .unwrap();
    let mut summary = crate::assembly::assemble_structural_system_borrowed(
        &model,
        &excitations,
        Some(&mesh),
        crate::assembly::StructuralFormulationRequirement::PhysicalDiscretization,
    )
    .unwrap();
    assert!(summary.thermo_mechanical.is_some());
    assert!(summary.physical_load.iter().any(|f| f.abs() > 0.0));
    crate::assembly::thermoelastic_load::remove_prescribed_temperature_load(
        &model,
        &excitations,
        &mesh,
        &mut summary,
    )
    .unwrap();
    // The thermal action now lives in the solid's internal force alone.
    assert!(summary.physical_load.iter().all(|f| f.abs() < 1e-12));
    let mut rows = Vec::new();
    for (node_index, node) in mesh.topology.nodes.iter().enumerate() {
        let x = node.coordinates_m.canonical_value();
        for (axis, kind) in [
            StructuralDofKind::Ux,
            StructuralDofKind::Uy,
            StructuralDofKind::Uz,
        ]
        .into_iter()
        .enumerate()
        {
            if axis == 0 || x[axis] == 0.0 {
                rows.push(
                    summary
                        .structural_dof_layout
                        .index(node_index, kind)
                        .unwrap(),
                );
            }
        }
    }
    rows.sort_unstable();
    summary.constraint_matrix = Some(ResolvedConstraintMatrix {
        full_dof_count: summary.dof_count,
        row_offsets: (0..=rows.len()).collect(),
        column_indices: rows.clone(),
        coefficients: vec![1.0; rows.len()],
        right_hand_side: vec![0.0; rows.len()],
        row_identities: rows
            .iter()
            .map(|i| Digest::sha256(i.to_le_bytes()))
            .collect(),
        constraint_ids: rows.iter().map(|i| format!("restraint_{i}")).collect(),
    });
    summary.affine_constraint_reduction = None;
    (model, mesh, summary)
}

// witness: FEA-NONLINEAR-OPERATOR-001/point_state_constitutive_laws @
//   small_strain_j2/tet4|tet10/numerical_kernel; coverage: partial;
//   boundary: A restrained bar under a prescribed uniform temperature rise follows
//   σ = −EαΔT to yield and the linear-hardening plateau after it, for both orders.
#[test]
fn restrained_heated_solid_follows_elastic_thermal_stress_then_hardening_plateau() {
    for order in [ElementOrder::Tet4, ElementOrder::Tet10] {
        let (model, mesh, summary) = heated_restrained_tetrahedron(order);
        let basis = CanonicalNonlinearSolidBasis::prepare(&model, &mesh, &summary).unwrap();
        assert!(basis.has_thermal_strain());
        let problem = SolidNewtonProblem::prepare(&basis, &summary, policy()).unwrap();
        let initial = problem.initial_state().unwrap();
        // Elastic: 0.3 of the rise is below first yield at α ΔT = σy / E.
        let elastic_factor = 0.3;
        assert!(elastic_factor * ALPHA * DELTA_K < YIELD / E);
        let elastic = problem.advance(&initial, elastic_factor).unwrap();
        let elastic_increment = elastic.last().unwrap();
        let expected = -E * ALPHA * DELTA_K * elastic_factor;
        for point in &elastic_increment.evaluation.point_evidence {
            assert!(
                (point.stress_pa[0] - expected).abs() < 1e-9,
                "order={order:?}, elastic σxx={}",
                point.stress_pa[0]
            );
            assert!(point.stress_pa[1..].iter().all(|s| s.abs() < 1e-9));
        }
        assert!(elastic_increment
            .state
            .constitutive
            .points
            .iter()
            .all(|p| p.equivalent_plastic_strain == 0.0));
        problem.validate_accepted(&elastic_increment.state).unwrap();
        // Plastic: the full rise. Uniaxial linear hardening gives
        // εp = (E α ΔT − σy) / (E + H) and |σ| = σy + H εp.
        let plastic = problem.advance(&elastic_increment.state, 1.0).unwrap();
        let terminal = plastic.last().unwrap();
        let plastic_strain = (E * ALPHA * DELTA_K - YIELD) / (E + HARDENING);
        let plateau = -(YIELD + HARDENING * plastic_strain);
        for point in &terminal.evaluation.point_evidence {
            assert!(
                (point.stress_pa[0] - plateau).abs() < 1e-9,
                "order={order:?}, plastic σxx={}",
                point.stress_pa[0]
            );
            assert!(point.stress_pa[1..].iter().all(|s| s.abs() < 1e-9));
        }
        for point in &terminal.state.constitutive.points {
            assert!(
                (point.equivalent_plastic_strain - plastic_strain).abs() < 1e-11,
                "order={order:?}, εp={}",
                point.equivalent_plastic_strain
            );
        }
        // The bar is held axially, so the axial displacement stays zero; sideways each point
        // grows by the thermal strain plus the Poisson and plastic flow of the compression.
        problem.validate_accepted(&terminal.state).unwrap();
        // Cold restart from the elastic state reproduces the plateau.
        let bytes = serde_json::to_vec(&elastic_increment.state).unwrap();
        let cold: AcceptedSolidState = serde_json::from_slice(&bytes).unwrap();
        let resumed = problem.advance(&cold, 1.0).unwrap();
        for (actual, expected) in resumed
            .last()
            .unwrap()
            .state
            .displacement
            .iter()
            .zip(&terminal.state.displacement)
        {
            assert!((actual - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn thermal_strain_binds_the_basis_identity() {
    let (model, mesh, summary) = heated_restrained_tetrahedron(ElementOrder::Tet4);
    let heated = CanonicalNonlinearSolidBasis::prepare(&model, &mesh, &summary).unwrap();
    let (cold_model, cold_mesh, cold_summary) = fixture(ElementOrder::Tet4, true);
    let cold =
        CanonicalNonlinearSolidBasis::prepare(&cold_model, &cold_mesh, &cold_summary).unwrap();
    assert!(!cold.has_thermal_strain());
    // The force-only thermal reference equals the negated internal force of a full evaluation
    // at zero displacement and history.
    let reference = heated.thermal_reference_force().unwrap();
    let evaluated = heated
        .evaluate_at(&vec![0.0; heated.dof_count()], &heated.zero_state(), 1.0)
        .unwrap();
    assert!(reference.iter().any(|f| f.abs() > 0.0));
    for (a, b) in reference.iter().zip(&evaluated.internal_force) {
        assert!((a + b).abs() <= 1e-12 * a.abs().max(1.0));
    }
    assert_ne!(heated.identity(), cold.identity());
    // A thermal model without the assembly's thermal profile is refused.
    assert!(CanonicalNonlinearSolidBasis::prepare(&model, &cold_mesh, &cold_summary).is_err());
}

/// A compiled model reaches the solver without the authored study's admission. The solver
/// refuses a modulus that changes with temperature itself, before it assembles anything.
#[test]
fn a_compiled_model_with_a_temperature_dependent_modulus_is_refused() {
    let vary = |model: &mut runmat_analysis_core::AnalysisModel| {
        for material in &mut model.materials {
            let thermal = material.thermal.as_mut().unwrap();
            thermal.modulus_temp_coeff_per_k =
                runmat_types::physical::InverseTemperature::new(-0.005);
        }
    };
    let admit = crate::solve::nonlinear::require_fixed_structural_nonlinear;
    let (mut heated, _, _) = heated_restrained_tetrahedron(ElementOrder::Tet4);
    admit(&heated).unwrap();
    vary(&mut heated);
    let error = admit(&heated)
        .expect_err("the solver holds the elastic modulus constant")
        .to_string();
    assert!(
        error.contains("`modulus_temperature_coefficient` to `0 K^-1`"),
        "{error}"
    );
    // Without a temperature the coefficient has no effect, so a mechanical step keeps it.
    let (mut mechanical, _, _) = fixture(ElementOrder::Tet4, true);
    let refusal = |model: &runmat_analysis_core::AnalysisModel| {
        crate::admission::nonlinear_solid_refusal(model, &model.sequence.steps[0])
            .map(|rule| rule.code)
    };
    let constant = refusal(&mechanical);
    vary(&mut mechanical);
    assert_eq!(refusal(&mechanical), constant);
}

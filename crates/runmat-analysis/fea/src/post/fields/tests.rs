use super::*;
use crate::{
    assembly::{
        assemble_structural_system, dofs::StructuralDofKind, StructuralFormulationRequirement,
    },
    contracts::{
        FEA_FIELD_STRUCTURAL_BEAM_AXIAL_FORCE, FEA_FIELD_STRUCTURAL_BEAM_BENDING_MOMENT,
        FEA_FIELD_STRUCTURAL_BEAM_BENDING_STRESS, FEA_FIELD_STRUCTURAL_BEAM_NORMAL_STRESS,
        FEA_FIELD_STRUCTURAL_BEAM_SHEAR_FORCE, FEA_FIELD_STRUCTURAL_CONSTRAINT_REACTION_FORCE,
        FEA_FIELD_STRUCTURAL_SHELL_BENDING_MOMENT, FEA_FIELD_STRUCTURAL_SHELL_MEMBRANE_FORCE,
    },
    excitation::{realize_step_excitations, ExcitationSamplePoint, RealizedExcitations},
    fixtures::{fixture_model, FixtureId},
};
use runmat_analysis_core::{
    AnalysisConstraint, CoordinateFrame, Displacement, ObservationQuantity,
    PrescribedStructuralDofs, PrescribedValue, RegionTarget, StructuralConstraint,
    StructuralConstraintKind, StructuralTranslationDof, TranslationDofValue,
};
use runmat_analysis_core::{AnalysisFieldLayout, FieldLocation};
use runmat_meshing_core::{ElementOrder, SolverMeshArtifact};

fn explicit_recovery_summary(fixture: FixtureId) -> AssemblySummary {
    let model = fixture_model(fixture);
    assemble_structural_system(
        &model,
        &static_excitations(&model),
        None,
        StructuralFormulationRequirement::PhysicalDiscretization,
    )
    .expect("physical explicit fixture should assemble")
}

#[test]
fn scoped_beam_and_shell_resultants_match_serial_in_canonical_element_order() {
    use crate::planning::resource::LocalThreadCount;

    let plan = LocalExecutionPlan::fixed(LocalThreadCount::new(3).unwrap()).unwrap();
    for fixture in [
        FixtureId::StructuralBeamCantileverEndMomentReference,
        FixtureId::StructuralShellPlateMomentReference,
    ] {
        let mut summary = explicit_recovery_summary(fixture);
        // Multiple physical recovery entries force the admitted plan to use all
        // workers without manufacturing a second stiffness operator or load.
        if let Some(beam) = summary.structural_beam_recovery.first().cloned() {
            summary.structural_beam_recovery = (0..7)
                .map(|index| {
                    let mut element = beam.clone();
                    element.element_id = format!("beam_recovery_{index}");
                    element.material.youngs_modulus_pa = runmat_types::physical::Quantity::new(
                        element.material.youngs_modulus_pa.canonical_value()
                            * (1.0 + index as f64 * 0.1),
                    );
                    element
                })
                .collect();
        }
        if let Some(shell) = summary.structural_shell_recovery.first().cloned() {
            summary.structural_shell_recovery = (0..7)
                .map(|index| {
                    let mut element = shell.clone();
                    element.element_id = format!("shell_recovery_{index}");
                    element.geometry.nodes_m[2][1] += index as f64 * 0.1;
                    element
                })
                .collect();
        }
        let solution = (0..summary.dof_count)
            .map(|index| index as f64 * 1.0e-4)
            .collect::<Vec<_>>();
        let serial = recover_deformation_result_fields_with_plan(
            &summary,
            &solution,
            LocalExecutionPlan::serial(),
            DeformationRecoveryDetail::Complete,
        )
        .unwrap();
        for _ in 0..3 {
            let scoped = recover_deformation_result_fields_with_plan(
                &summary,
                &solution,
                plan,
                DeformationRecoveryDetail::Complete,
            )
            .unwrap();
            assert_eq!(scoped, serial);
        }
    }
}

/// The end with the largest real part can differ from the end with the largest imaginary part.
/// A phasor combined from both ends would describe no section of the beam.
#[test]
fn a_beam_phasor_describes_one_element_end() {
    use crate::{assembly::dofs::StructuralDofKind, post::ComplexStructuralFieldState};

    let summary = explicit_recovery_summary(FixtureId::StructuralBeamCantileverEndMomentReference);
    let rotated = |node, angle| {
        let mut state = vec![0.0; summary.dof_count];
        let row = summary
            .structural_dof_layout
            .index(node, StructuralDofKind::Rz)
            .unwrap();
        state[row] = angle;
        state
    };
    let beam = &summary.structural_beam_recovery[0];
    let real = rotated(beam.node_i_index, 1.0e-3);
    let imaginary = rotated(beam.node_j_index, 0.9e-3);
    let reaction = vec![0.0; summary.dof_count];
    let fields = crate::post::recover_complex_structural_result_fields(
        &summary,
        10.0,
        ComplexStructuralFieldState {
            displacement_real: &real,
            displacement_imaginary: &imaginary,
            reaction_real: &reaction,
            reaction_imaginary: &reaction,
        },
    )
    .unwrap();
    let moment = fields
        .iter()
        .find(|field| field.definition().quantity() == ObservationQuantity::BeamBendingMoment)
        .and_then(|field| field.as_host_f64())
        .unwrap();
    let about_z = &moment[2..4];
    // End i carries 4EI/L of its own rotation and 2EI/L of the rotation at the other end.
    assert!(about_z[0].abs() > 0.0);
    assert!(
        (about_z[1] / about_z[0] - 0.45).abs() < 1.0e-9,
        "{about_z:?}"
    );
}

#[test]
fn explicit_formulation_recovery_conserves_selected_work_and_preserves_refusals() {
    use crate::{
        algebra::coercivity::NumericalCapacityError,
        planning::resource::LocalThreadCount,
        post::fields::formulation::{
            recover_beam_result_fields, recover_beam_result_fields_with_capacity,
            recover_shell_result_fields_with_capacity,
        },
    };
    use runmat_simulation_usage::{
        AsyncCapacityOwner, LedgerError, OperationCount, UsageContext, UsageLedger,
    };
    use std::{cell::RefCell, future::Future, pin::Pin, sync::Arc};

    struct ProbeOwner {
        quotes: RefCell<Vec<OperationCount>>,
        deny: bool,
    }
    impl AsyncCapacityOwner<LedgerError> for ProbeOwner {
        fn ensure_capacity(
            &self,
            additional: OperationCount,
        ) -> Pin<Box<dyn Future<Output = Result<(), LedgerError>> + '_>> {
            self.quotes.borrow_mut().push(additional);
            Box::pin(async move {
                if self.deny {
                    Err(LedgerError::GrantUnavailable)
                } else {
                    Ok(())
                }
            })
        }
    }

    let mut beam = explicit_recovery_summary(FixtureId::StructuralBeamCantileverEndMomentReference);
    let original_beam = beam.structural_beam_recovery[0].clone();
    beam.structural_beam_recovery = vec![original_beam.clone(), original_beam.clone()];
    let section = original_beam.section;
    let active_stresses = (section.outer_fiber_z_m.canonical_value() > 0.0
        && section.iy_m4.canonical_value() > 0.0) as u64
        + (section.outer_fiber_y_m.canonical_value() > 0.0 && section.iz_m4.canonical_value() > 0.0)
            as u64
        + (section.torsion_outer_radius_m.canonical_value() > 0.0
            && section.torsion_j_m4.canonical_value() > 0.0) as u64;
    let beam_outer = 552 + 2 * active_stresses;
    let beam_quote = OperationCount::from_operations(2 * (64 + beam_outer));
    let beam_ledger = Arc::new(UsageLedger::new(beam_quote, beam_quote).unwrap());
    let beam_context = UsageContext::new(Arc::clone(&beam_ledger));
    let beam_owner = ProbeOwner {
        quotes: RefCell::new(Vec::new()),
        deny: false,
    };
    let beam_solution = vec![1.0e-4; beam.dof_count];
    let parallel = LocalExecutionPlan::fixed(LocalThreadCount::new(2).unwrap()).unwrap();
    let beam_result = beam_context.run_sync(|| {
        futures::executor::block_on(recover_beam_result_fields_with_capacity(
            &beam,
            &beam_solution,
            parallel,
            Some(&beam_owner),
        ))
    });
    assert!(matches!(beam_result, Ok(Some(_))));
    assert_eq!(*beam_owner.quotes.borrow(), vec![beam_quote]);
    let beam_usage = beam_ledger.snapshot().unwrap();
    assert_eq!(
        beam_usage.completed.assembly,
        OperationCount::from_operations(128)
    );
    assert_eq!(
        beam_usage.completed.solve,
        OperationCount::from_operations(2 * beam_outer)
    );
    assert_eq!(beam_usage.reserved, OperationCount::ZERO);

    let shell = explicit_recovery_summary(FixtureId::StructuralShellPlateMomentReference);
    assert_eq!(shell.structural_shell_recovery.len(), 1);
    let layers = shell.structural_shell_recovery[0]
        .constitutive
        .recovery_layers
        .len() as u64;
    let shell_outer = 442 + 60 * layers;
    let shell_quote = OperationCount::from_operations(62 + 68 + 597 + shell_outer);
    let shell_ledger = Arc::new(UsageLedger::new(shell_quote, shell_quote).unwrap());
    let shell_context = UsageContext::new(Arc::clone(&shell_ledger));
    let shell_owner = ProbeOwner {
        quotes: RefCell::new(Vec::new()),
        deny: false,
    };
    let shell_solution = vec![1.0e-4; shell.dof_count];
    let shell_result = shell_context.run_sync(|| {
        futures::executor::block_on(recover_shell_result_fields_with_capacity(
            &shell,
            &shell_solution,
            LocalExecutionPlan::serial(),
            Some(&shell_owner),
        ))
    });
    assert!(matches!(shell_result, Ok(Some(_))));
    assert_eq!(*shell_owner.quotes.borrow(), vec![shell_quote]);
    let shell_usage = shell_ledger.snapshot().unwrap();
    assert_eq!(
        shell_usage.completed.assembly,
        OperationCount::from_operations(56 + 68 + 597)
    );
    assert_eq!(
        shell_usage.completed.solve,
        OperationCount::from_operations(shell_outer)
    );
    assert_eq!(shell_usage.reserved, OperationCount::ZERO);

    let refused_ledger = Arc::new(UsageLedger::new(beam_quote, beam_quote).unwrap());
    let refused_context = UsageContext::new(Arc::clone(&refused_ledger));
    let refusing_owner = ProbeOwner {
        quotes: RefCell::new(Vec::new()),
        deny: true,
    };
    let refused = refused_context.run_sync(|| {
        futures::executor::block_on(recover_beam_result_fields_with_capacity(
            &beam,
            &beam_solution,
            parallel,
            Some(&refusing_owner),
        ))
    });
    assert!(matches!(
        refused,
        Err(NumericalCapacityError::Admission(
            LedgerError::GrantUnavailable
        ))
    ));
    assert_eq!(
        refused_ledger
            .snapshot()
            .unwrap()
            .completed
            .total()
            .unwrap(),
        OperationCount::ZERO
    );
    assert_eq!(
        refused_ledger.snapshot().unwrap().reserved,
        OperationCount::ZERO
    );

    let mut one_beam = beam;
    one_beam.structural_beam_recovery.truncate(1);
    let prefix_limit = OperationCount::from_operations(beam_outer);
    let prefix_ledger = Arc::new(UsageLedger::new(prefix_limit, prefix_limit).unwrap());
    let prefix_context = UsageContext::new(Arc::clone(&prefix_ledger));
    let nested_refusal = prefix_context.run_sync(|| {
        recover_beam_result_fields(&one_beam, &beam_solution, LocalExecutionPlan::serial())
    });
    assert!(matches!(
        nested_refusal,
        Err(StructuralFieldRecoveryError::Beam {
            source: crate::assembly::elements::beam::BeamElementError::Accounting(
                LedgerError::BudgetExceeded { .. }
            ),
            ..
        })
    ));
    let prefix_usage = prefix_ledger.snapshot().unwrap();
    assert_eq!(
        prefix_usage.completed.solve,
        OperationCount::from_operations(276)
    );
    assert_eq!(prefix_usage.completed.assembly, OperationCount::ZERO);
    assert_eq!(prefix_usage.reserved, OperationCount::ZERO);
}

// witness: FEA-STRUCTURAL-BEAM-001/physical_beam_mixed_dofs @
//   linear_structural/beam/numerical_kernel; coverage: partial;
//   boundary: Two-element beam recovery preserves the physical assembly fields.
#[test]
fn scoped_two_element_beam_recovery_preserves_physical_assembly_fields() {
    use crate::planning::resource::LocalThreadCount;
    use runmat_analysis_core::{StructuralElementKind, StructuralNode};

    let mut model = fixture_model(FixtureId::StructuralBeamCantileverEndMomentReference);
    let structural = model.structural.as_mut().expect("beam fixture topology");
    structural.nodes.push(StructuralNode {
        node_id: 3,
        coordinates_m:
            runmat_types::physical::Quantity::<runmat_types::physical::kind::Position, _>::new([
                2.0, 0.0, 0.0,
            ]),
        solid_attachment: None,
    });
    let mut second = structural.elements[0].clone();
    second.element_id = "beam_2".into();
    let StructuralElementKind::Beam(beam) = &mut second.kind else {
        panic!("fixture must contain a physical beam");
    };
    beam.node_ids = [2, 3];
    structural.elements.push(second);
    let summary = assemble_structural_system(
        &model,
        &static_excitations(&model),
        None,
        StructuralFormulationRequirement::PhysicalDiscretization,
    )
    .unwrap();
    assert_eq!(summary.structural_beam_recovery.len(), 2);
    let solution = (0..summary.dof_count)
        .map(|index| index as f64 * 1.0e-4)
        .collect::<Vec<_>>();
    let serial = recover_deformation_result_fields_with_plan(
        &summary,
        &solution,
        LocalExecutionPlan::serial(),
        DeformationRecoveryDetail::Complete,
    )
    .unwrap();
    let scoped = recover_deformation_result_fields_with_plan(
        &summary,
        &solution,
        LocalExecutionPlan::fixed(LocalThreadCount::new(2).unwrap()).unwrap(),
        DeformationRecoveryDetail::Complete,
    )
    .unwrap();
    assert_eq!(scoped, serial);
}

#[test]
fn scoped_explicit_recovery_rejects_nested_and_cancelled_execution() {
    use crate::planning::resource::{execute_scoped_chunks, LocalThreadCount};
    use crate::progress::{replace_fea_progress_context, FeaProgressContext};

    let plan = LocalExecutionPlan::fixed(LocalThreadCount::new(2).unwrap()).unwrap();
    for fixture in [
        FixtureId::StructuralBeamCantileverEndMomentReference,
        FixtureId::StructuralShellPlateMomentReference,
    ] {
        let mut summary = explicit_recovery_summary(fixture);
        if let Some(beam) = summary.structural_beam_recovery.first().cloned() {
            summary.structural_beam_recovery = vec![beam; 4];
        }
        if let Some(shell) = summary.structural_shell_recovery.first().cloned() {
            summary.structural_shell_recovery = vec![shell; 4];
        }
        let solution = vec![1.0e-4; summary.dof_count];
        let nested = execute_scoped_chunks(LocalExecutionPlan::serial(), 1, |_| {
            Ok::<_, ()>(recover_deformation_result_fields_with_plan(
                &summary,
                &solution,
                plan,
                DeformationRecoveryDetail::Complete,
            ))
        })
        .unwrap();
        assert!(matches!(
            nested[0],
            Err(StructuralFieldRecoveryError::ScopedExecution { .. })
        ));

        let context = FeaProgressContext::default();
        context.cancellation.cancel();
        let _guard = replace_fea_progress_context(context);
        assert_eq!(
            recover_deformation_result_fields_with_plan(
                &summary,
                &solution,
                plan,
                DeformationRecoveryDetail::Complete
            ),
            Err(StructuralFieldRecoveryError::Cancelled),
        );
    }
}

#[test]
fn scoped_shell_recovery_preserves_element_attribution_on_invalid_geometry() {
    use crate::planning::resource::LocalThreadCount;

    let mut summary = explicit_recovery_summary(FixtureId::StructuralShellPlateMomentReference);
    let original = summary.structural_shell_recovery[0].clone();
    summary.structural_shell_recovery = vec![original.clone(); 4];
    summary.structural_shell_recovery[2].element_id = "degenerate_shell".into();
    summary.structural_shell_recovery[2].geometry.nodes_m[2] =
        summary.structural_shell_recovery[2].geometry.nodes_m[0];
    let plan = LocalExecutionPlan::fixed(LocalThreadCount::new(2).unwrap()).unwrap();
    assert!(matches!(
        recover_deformation_result_fields_with_plan(
            &summary,
            &vec![1.0e-4; summary.dof_count],
            plan,
            DeformationRecoveryDetail::Complete,
        ),
        Err(StructuralFieldRecoveryError::Shell { element_id, .. })
            if element_id == "degenerate_shell"
    ));
}

fn static_excitations(model: &runmat_analysis_core::AnalysisModel) -> RealizedExcitations {
    realize_step_excitations(
        model,
        &model.sequence.steps[0],
        ExcitationSamplePoint::Static,
    )
    .expect("field-recovery fixture excitations should realize")
}

#[test]
fn synthetic_operator_recovery_does_not_publish_continuum_fields() {
    let model = fixture_model(FixtureId::CantileverLinearStatic);
    let summary = assemble_structural_system(
        &model,
        &static_excitations(&model),
        None,
        StructuralFormulationRequirement::SyntheticOperator,
    )
    .expect("the synthetic fixture operator should assemble");

    let fields = recover_deformation_result_fields(&summary, &vec![0.0; summary.dof_count])
        .expect("kinematic recovery should remain available");

    assert!(fields
        .iter()
        .any(|field| field.field_id == FEA_FIELD_STRUCTURAL_DISPLACEMENT));
    for field_id in [
        FEA_FIELD_STRUCTURAL_STRAIN,
        FEA_FIELD_STRUCTURAL_STRESS,
        FEA_FIELD_STRUCTURAL_VON_MISES,
        FEA_FIELD_STRUCTURAL_NODAL_VON_MISES,
        FEA_FIELD_STRUCTURAL_STRAIN_ENERGY_DENSITY,
    ] {
        assert!(
            fields.iter().all(|field| field.field_id != field_id),
            "synthetic topology cannot support physical field `{field_id}`"
        );
    }
}

#[test]
fn generic_field_take_does_not_claim_constraint_group_reaction_ownership() {
    let mut fields = vec![
        AnalysisField::host_f64(
            FEA_FIELD_STRUCTURAL_DISPLACEMENT,
            AnalysisFieldLayout::vector3(ObservationQuantity::Displacement, FieldLocation::Node),
            vec![1, VECTOR_COMPONENT_COUNT],
            vec![1.0, 2.0, 3.0],
        ),
        AnalysisField::host_f64(
            FEA_FIELD_STRUCTURAL_CONSTRAINT_REACTION_FORCE,
            AnalysisFieldLayout::vector3(
                ObservationQuantity::ReactionForce,
                FieldLocation::Constraint,
            ),
            vec![1, VECTOR_COMPONENT_COUNT],
            vec![4.0, 5.0, 6.0],
        ),
    ];

    let recovered = take_structural_observable_fields(&mut fields).unwrap();

    assert_eq!(recovered.len(), 1);
    assert_eq!(
        recovered[0].definition().field_id(),
        FEA_FIELD_STRUCTURAL_DISPLACEMENT
    );
    assert_eq!(fields.len(), 1);
    assert_eq!(
        fields[0].field_id,
        FEA_FIELD_STRUCTURAL_CONSTRAINT_REACTION_FORCE
    );
}

#[test]
fn solid_tetrahedron4_recovery_uses_solver_mesh_field_shapes() {
    use runmat_simulation_usage::{UsageContext, UsageLedger};
    use std::{future::Future, pin::Pin, sync::Arc};
    struct RenewingOwner(Arc<UsageLedger>);
    impl AsyncCapacityOwner<LedgerError> for RenewingOwner {
        fn ensure_capacity(
            &self,
            additional: OperationCount,
        ) -> Pin<Box<dyn Future<Output = Result<(), LedgerError>> + '_>> {
            Box::pin(async move {
                let snapshot = self.0.snapshot()?;
                assert_eq!(
                    snapshot.reserved,
                    OperationCount::ZERO,
                    "host wait cannot hold a numerical reservation"
                );
                let required = snapshot.completed.total()?.checked_add(additional)?;
                self.0.update_grant(required.max(snapshot.granted))
            })
        }
    }
    let mut model = fixture_model(FixtureId::CantileverLinearStatic);
    model.excitations.clear();
    model.constraints.clear();
    let summary = assemble_structural_system(
        &model,
        &static_excitations(&model),
        Some(tetrahedron4_mesh()),
        StructuralFormulationRequirement::PhysicalDiscretization,
    )
    .expect("valid Tet4 system should assemble");
    let solve = LinearSolveResult {
        spectral_estimate: None,
        direct_fallback: None,
        iterations: 1,
        residual_norm: 0.0,
        relative_residual: None,
        converged: true,
        host_sync_count: 0,
        solver_backend: crate::solve::backend::kind::LinearAlgebraBackendKind::CpuReference,
        device_apply_k_count: 0,
        device_apply_k_attempt_count: 0,
        accelerator_evidence: None,
        solution: vec![
            0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.03,
        ],
        solver_method: crate::contracts::SolverMethod::MatrixFreePcg,
        preconditioner: crate::contracts::SolverPreconditioner::None,
        diagnostics: Vec::new(),
    };

    let fields = recover_result_fields(&summary, &solve, LocalExecutionPlan::serial()).unwrap();
    let budget = OperationCount::from_operations(1_000_000);
    let ledger = Arc::new(UsageLedger::new(budget, OperationCount::ZERO).unwrap());
    let context = UsageContext::new(Arc::clone(&ledger));
    let owner = RenewingOwner(Arc::clone(&ledger));
    let owned = futures::executor::block_on(context.scope(recover_result_fields_with_capacity(
        &summary,
        &solve,
        LocalExecutionPlan::serial(),
        Some(&owner),
    )))
    .unwrap_or_else(|error| match error {
        NumericalCapacityError::Numerical(error) => panic!("numerical recovery: {error}"),
        NumericalCapacityError::Admission(error) => panic!("capacity recovery: {error}"),
    });
    assert_eq!(owned, fields);
    let completed = ledger.snapshot().unwrap().completed;
    assert!(completed.total().unwrap() > OperationCount::ZERO);
    let metrics_from_fields =
        structural_field_recovery_metrics_from_fields(&summary, &solve.solution, &owned).unwrap();
    assert_eq!(
        ledger.snapshot().unwrap().completed,
        completed,
        "diagnostics reuse fields without recovering them again"
    );
    assert_eq!(
        field_shape(&fields, FEA_FIELD_STRUCTURAL_DISPLACEMENT),
        &[4, 3]
    );
    assert_eq!(field_shape(&fields, FEA_FIELD_STRUCTURAL_STRAIN), &[1, 6]);
    assert_eq!(field_shape(&fields, FEA_FIELD_STRUCTURAL_STRESS), &[1, 6]);
    assert_eq!(field_shape(&fields, FEA_FIELD_STRUCTURAL_VON_MISES), &[1]);
    assert_eq!(
        field_shape(&fields, FEA_FIELD_STRUCTURAL_STRAIN_ENERGY_DENSITY),
        &[1]
    );
    assert_eq!(
        field_shape(&fields, FEA_FIELD_STRUCTURAL_NODAL_VON_MISES),
        &[4]
    );
    assert!(host_field(&fields, FEA_FIELD_STRUCTURAL_STRAIN_ENERGY_DENSITY)[0] >= 0.0);
    let element_von_mises = host_field(&fields, FEA_FIELD_STRUCTURAL_VON_MISES)[0];
    assert!(host_field(&fields, FEA_FIELD_STRUCTURAL_NODAL_VON_MISES)
        .iter()
        .all(|value| (*value - element_von_mises).abs() <= 1.0e-12));
    let metrics = structural_field_recovery_metrics(&summary, &solve.solution).unwrap();
    assert_eq!(metrics_from_fields, metrics);
    assert_eq!(metrics.basis, "solid_tetrahedron4_constant_strain");
    assert_eq!(metrics.solver_mesh_node_count, 4);
    assert_eq!(metrics.solver_mesh_element_count, 1);
}

#[test]
fn solid_tetrahedron10_recovery_uses_midside_displacements() {
    let mut model = fixture_model(FixtureId::CantileverLinearStatic);
    model.excitations.clear();
    model.constraints.clear();
    let mesh = crate::assembly::solver_solid::tests::artifact(ElementOrder::Tet10);
    let displacement = mesh
        .topology
        .nodes
        .iter()
        .flat_map(|node| [node.coordinates_m.canonical_value()[0].powi(2), 0.0, 0.0])
        .collect::<Vec<_>>();
    let summary = assemble_structural_system(
        &model,
        &static_excitations(&model),
        Some(mesh),
        StructuralFormulationRequirement::PhysicalDiscretization,
    )
    .expect("valid Tet10 system should assemble");
    let solve = LinearSolveResult {
        spectral_estimate: None,
        direct_fallback: None,
        iterations: 1,
        residual_norm: 0.0,
        relative_residual: None,
        converged: true,
        host_sync_count: 0,
        solver_backend: crate::solve::backend::kind::LinearAlgebraBackendKind::CpuReference,
        device_apply_k_count: 0,
        device_apply_k_attempt_count: 0,
        accelerator_evidence: None,
        solution: displacement,
        solver_method: crate::contracts::SolverMethod::MatrixFreePcg,
        preconditioner: crate::contracts::SolverPreconditioner::None,
        diagnostics: Vec::new(),
    };

    let fields = recover_result_fields(&summary, &solve, LocalExecutionPlan::serial()).unwrap();
    let strain = host_field(&fields, FEA_FIELD_STRUCTURAL_STRAIN);
    let integration_point_strain =
        host_field(&fields, FEA_FIELD_STRUCTURAL_INTEGRATION_POINT_STRAIN);
    assert_eq!(field_shape(&fields, FEA_FIELD_STRUCTURAL_STRAIN), &[1, 6]);
    assert_eq!(
        field_shape(&fields, FEA_FIELD_STRUCTURAL_INTEGRATION_POINT_STRAIN),
        &[4, 6]
    );
    assert!((strain[0] - 0.5).abs() < 1.0e-13);
    assert!(strain[1..].iter().all(|value| value.abs() < 1.0e-13));
    let recovered_xx = integration_point_strain
        .chunks_exact(6)
        .map(|point| point[0])
        .collect::<Vec<_>>();
    assert!(recovered_xx.windows(2).any(|pair| pair[0] != pair[1]));
    assert!(integration_point_strain
        .chunks_exact(6)
        .all(|point| point[1..].iter().all(|value| value.abs() < 1.0e-13)));
    assert_eq!(
        summary.structural_formulations[0].recovery,
        Some(
            runmat_analysis_core::StructuralRecoveryImplementation::Tet10IntegrationPointProjection
        )
    );
    let metrics = structural_field_recovery_metrics(&summary, &solve.solution).unwrap();
    assert_eq!(
        metrics.basis,
        "solid_tetrahedron10_integration_point_projection"
    );
    assert_eq!(metrics.solver_mesh_node_count, 10);

    let history = recover_transient_history_deformation_fields(&summary, &solve.solution).unwrap();
    for field_id in [
        FEA_FIELD_STRUCTURAL_DISPLACEMENT,
        FEA_FIELD_STRUCTURAL_STRAIN,
        FEA_FIELD_STRUCTURAL_STRESS,
        FEA_FIELD_STRUCTURAL_VON_MISES,
        FEA_FIELD_STRUCTURAL_STRAIN_ENERGY_DENSITY,
    ] {
        assert_eq!(
            host_field(&history, field_id),
            host_field(&fields, field_id)
        );
    }
    for field_id in [
        FEA_FIELD_STRUCTURAL_INTEGRATION_POINT_STRAIN,
        FEA_FIELD_STRUCTURAL_INTEGRATION_POINT_STRESS,
        FEA_FIELD_STRUCTURAL_NODAL_VON_MISES,
    ] {
        assert!(history.iter().all(|field| field.field_id != field_id));
        assert!(fields.iter().any(|field| field.field_id == field_id));
    }
}

#[test]
fn reaction_force_retains_the_constrained_node_and_component() {
    let mut model = fixture_model(FixtureId::CantileverLinearStatic);
    model.excitations.clear();
    model.constraints = vec![AnalysisConstraint::Structural(StructuralConstraint {
        constraint_id: "node_y".into(),
        frame: CoordinateFrame::Global,
        kind: StructuralConstraintKind::Prescribed(PrescribedStructuralDofs {
            target: RegionTarget::point("node:2"),
            translations: vec![TranslationDofValue {
                dof: StructuralTranslationDof::Uy,
                value: PrescribedValue::Constant(Displacement::new(0.0)),
            }],
            rotations: Vec::new(),
        }),
    })];
    let mesh = tetrahedron4_mesh();
    let node_index = mesh
        .topology
        .nodes
        .iter()
        .position(|node| node.node_id == 2)
        .expect("fixture contains node 2");
    let summary = assemble_structural_system(
        &model,
        &static_excitations(&model),
        Some(mesh),
        StructuralFormulationRequirement::PhysicalDiscretization,
    )
    .expect("component constraint should assemble");
    let constrained_dof = summary
        .structural_dof_layout
        .index(node_index, StructuralDofKind::Uy)
        .expect("node y DOF should exist");
    let mut internal_force = vec![0.0; summary.dof_count];
    internal_force[constrained_dof] = 42.0;

    let reactions = recover_reaction_force(
        &summary,
        &internal_force,
        summary.structural_dof_layout.node_count(),
    );

    assert_eq!(reactions.len(), 4 * VECTOR_COMPONENT_COUNT);
    assert_eq!(reactions[node_index * VECTOR_COMPONENT_COUNT + 1], 42.0);
    assert_eq!(
        reactions
            .iter()
            .enumerate()
            .filter(|(_, value)| **value != 0.0)
            .map(|(index, _)| index)
            .collect::<Vec<_>>(),
        vec![node_index * VECTOR_COMPONENT_COUNT + 1]
    );
}

#[test]
fn finite_nonconverged_solve_still_recovers_solver_mesh_fields() {
    let mut model = fixture_model(FixtureId::CantileverLinearStatic);
    model.excitations.clear();
    model.constraints.clear();
    let summary = assemble_structural_system(
        &model,
        &static_excitations(&model),
        Some(tetrahedron4_mesh()),
        StructuralFormulationRequirement::PhysicalDiscretization,
    )
    .expect("valid Tet4 system should assemble");
    let solve = LinearSolveResult {
        spectral_estimate: None,
        direct_fallback: None,
        iterations: 10,
        residual_norm: 1.0e-4,
        relative_residual: None,
        converged: false,
        host_sync_count: 0,
        solver_backend: crate::solve::backend::kind::LinearAlgebraBackendKind::CpuReference,
        device_apply_k_count: 0,
        device_apply_k_attempt_count: 0,
        accelerator_evidence: None,
        solution: vec![
            0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.03,
        ],
        solver_method: crate::contracts::SolverMethod::MatrixFreePcg,
        preconditioner: crate::contracts::SolverPreconditioner::None,
        diagnostics: Vec::new(),
    };

    let fields = recover_result_fields(&summary, &solve, LocalExecutionPlan::serial()).unwrap();

    assert_eq!(field_shape(&fields, FEA_FIELD_STRUCTURAL_VON_MISES), &[1]);
    assert_eq!(field_shape(&fields, FEA_FIELD_STRUCTURAL_STRAIN), &[1, 6]);
    assert_eq!(
        field_shape(&fields, FEA_FIELD_STRUCTURAL_DISPLACEMENT),
        &[4, 3]
    );
}

#[test]
fn observable_catalog_types_every_structural_deformation_family() {
    let definitions = structural_observable_field_definitions().unwrap();
    let expected = [
        (FEA_FIELD_STRUCTURAL_ROTATION, ObservationQuantity::Rotation),
        (
            FEA_FIELD_STRUCTURAL_BEAM_AXIAL_FORCE,
            ObservationQuantity::BeamAxialForce,
        ),
        (
            FEA_FIELD_STRUCTURAL_BEAM_SHEAR_FORCE,
            ObservationQuantity::BeamShearForce,
        ),
        (
            FEA_FIELD_STRUCTURAL_SHELL_MEMBRANE_FORCE,
            ObservationQuantity::ShellMembraneForce,
        ),
        (
            FEA_FIELD_STRUCTURAL_SHELL_BENDING_MOMENT,
            ObservationQuantity::ShellBendingMoment,
        ),
    ];
    for (field_id, quantity) in expected {
        assert!(definitions.iter().any(|definition| {
            definition.field_id() == field_id && definition.quantity() == quantity
        }));
    }
    let mut identities = definitions
        .iter()
        .map(|definition| definition.identity())
        .collect::<Vec<_>>();
    identities.sort();
    identities.dedup();
    assert_eq!(identities.len(), definitions.len());
}

#[test]
fn statistical_linear_quantities_reuse_the_observable_catalog_semantics() {
    let definitions = structural_observable_field_definitions().unwrap();
    for quantity in StructuralLinearFieldQuantity::ALL {
        let definition = definitions
            .iter()
            .find(|definition| definition.field_id() == quantity.source_field_id())
            .expect("every statistical linear quantity must have one observable definition");
        assert_eq!(definition.quantity(), quantity.observation_quantity());
        assert_eq!(definition.location(), quantity.location());
    }
}

fn field_shape<'a>(fields: &'a [AnalysisField], field_id: &str) -> &'a [usize] {
    fields
        .iter()
        .find(|field| field.field_id == field_id)
        .map(|field| field.shape.as_slice())
        .expect("field should be present")
}

fn host_field<'a>(fields: &'a [AnalysisField], field_id: &str) -> &'a [f64] {
    fields
        .iter()
        .find(|field| field.field_id == field_id)
        .and_then(AnalysisField::as_host_f64)
        .expect("field should be present")
}

fn tetrahedron4_mesh() -> SolverMeshArtifact {
    crate::assembly::solver_solid::tests::artifact(ElementOrder::Tet4)
}

/// The recovered fields of one element of a straight member from `from` to `to`.
fn beam_element_values(
    summary: &AssemblySummary,
    [from, to]: [[f64; 3]; 2],
    displacement: impl Fn([f64; 3]) -> [f64; 6],
) -> std::collections::BTreeMap<String, Vec<f64>> {
    use crate::assembly::elements::beam::{transformation_matrix, BeamElementGeometry};
    use crate::post::fields::formulation::recover_beam_result_fields;
    use runmat_types::physical::Position;

    let mut summary = summary.clone();
    let beam = &mut summary.structural_beam_recovery[0];
    // A Cartesian orientation gives a beam the global y axis.
    let frame = BeamElementGeometry {
        node_i_m: Position::new(from),
        node_j_m: Position::new(to),
        reference_axis: [0.0, 1.0, 0.1],
    }
    .local_frame()
    .unwrap();
    beam.length_m = frame.length_m;
    beam.transform_global_to_local = transformation_matrix(frame);
    let mut solution = vec![0.0; summary.dof_count];
    for (node, point) in [(beam.node_i_index, from), (beam.node_j_index, to)] {
        for (kind, value) in StructuralDofKind::ORDER.iter().zip(displacement(point)) {
            let row = summary.structural_dof_layout.index(node, *kind).unwrap();
            solution[row] = value;
        }
    }
    recover_beam_result_fields(&summary, &solution, LocalExecutionPlan::serial())
        .unwrap()
        .unwrap()
        .into_iter()
        .map(|field| {
            let values = field.as_host_f64().unwrap().to_vec();
            (field.field_id, values)
        })
        .collect()
}

/// A cantilever pushed across its free end, along each kind of direction, in one element and in
/// five, with every element drawn from either end. The reference is F (L - s) at the section `s`
/// from the root. Positive moments pull the +y and +z sides of the axes that belong to `along`.
#[test]
fn beam_signs_belong_to_the_member_and_not_to_its_elements() {
    let summary = explicit_recovery_summary(FixtureId::StructuralBeamCantileverEndMomentReference);
    let beam = &summary.structural_beam_recovery[0];
    let section = beam.section;
    let modulus = beam.material.youngs_modulus_pa.canonical_value();
    let (iy, iz) = (
        section.iy_m4.canonical_value(),
        section.iz_m4.canonical_value(),
    );
    let (length, push_y, push_z) = (2.0, 10.0, 4.0);
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let unit = |a: [f64; 3]| {
        let norm = a.iter().map(|value| value * value).sum::<f64>().sqrt();
        a.map(|value| value / norm)
    };
    let (sin, cos) = 89.9999_f64.to_radians().sin_cos();
    // The direction a member runs, by the rule: toward +x, else +y, else +z.
    for along in [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [3.0, 4.0, -2.0],
        [cos, 0.0, sin],
        [cos, 0.0, -sin],
        [cos, -sin, 0.0],
        // Normal to x up to rounding, with either sign of the rounding.
        [6.0e-17, 0.0, 1.0],
        [-6.0e-17, 0.0, 1.0],
        [-6.0e-17, 1.0, 0.0],
    ] {
        let x = unit(along);
        let reference = [0.0, 1.0, 0.1];
        let normal = cross(cross(x, reference), x);
        let y = unit(normal);
        let z = cross(x, y);
        let displacement = |point: [f64; 3]| {
            let s = (0..3).map(|axis| point[axis] * x[axis]).sum::<f64>();
            let deflection = s * s * (3.0 * length - s) / (6.0 * modulus);
            let slope = s * (2.0 * length - s) / (2.0 * modulus);
            std::array::from_fn(|row| {
                let axis = row % 3;
                if row < 3 {
                    deflection * (push_y / iz * y[axis] + push_z / iy * z[axis])
                } else {
                    slope * (push_y / iz * z[axis] - push_z / iy * y[axis])
                }
            })
        };
        for count in [1, 5] {
            for element in 0..count {
                let at = |index: usize| {
                    let s = length * index as f64 / count as f64;
                    x.map(|component| component * s)
                };
                // The moment is largest at the end toward the root, and pulls the side away from
                // the push.
                let arm = length * (1.0 - element as f64 / count as f64);
                let moment = [-push_z * arm, -push_y * arm];
                let stress = [
                    moment[0] * section.outer_fiber_z_m.canonical_value() / iy,
                    moment[1] * section.outer_fiber_y_m.canonical_value() / iz,
                ];
                let ends = [at(element), at(element + 1)];
                for drawn in [ends, [ends[1], ends[0]]] {
                    let values = beam_element_values(&summary, drawn, displacement);
                    for (field, expected) in [
                        (FEA_FIELD_STRUCTURAL_BEAM_SHEAR_FORCE, [push_y, push_z]),
                        (FEA_FIELD_STRUCTURAL_BEAM_BENDING_MOMENT, moment),
                        (FEA_FIELD_STRUCTURAL_BEAM_BENDING_STRESS, stress),
                    ] {
                        for (value, expected) in values[field].iter().zip(expected) {
                            assert!(
                                (value - expected).abs() <= 1.0e-6 * expected.abs(),
                                "{field} along {along:?}, element {element} of {count}, drawn \
                                 {drawn:?}: {value} against {expected}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Torsion is positive where the part further along the member turns the part before it about +x.
#[test]
fn beam_torsion_sign_belongs_to_the_member() {
    let summary = explicit_recovery_summary(FixtureId::StructuralBeamCantileverEndMomentReference);
    let beam = &summary.structural_beam_recovery[0];
    let stiffness = beam.material.shear_modulus_pa.canonical_value()
        * beam.section.torsion_j_m4.canonical_value();
    for x in [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] {
        let turn = |point: [f64; 3]| {
            let s = (0..3).map(|axis| point[axis] * x[axis]).sum::<f64>();
            std::array::from_fn(|row| {
                if row < 3 {
                    0.0
                } else {
                    7.0 * s / stiffness * x[row - 3]
                }
            })
        };
        for drawn in [[[0.0; 3], x], [x, [0.0; 3]]] {
            let values = beam_element_values(&summary, drawn, turn);
            let value = values[crate::contracts::FEA_FIELD_STRUCTURAL_BEAM_TORSION_MOMENT][0];
            for shear in &values[FEA_FIELD_STRUCTURAL_BEAM_SHEAR_FORCE] {
                assert_eq!(shear.to_bits(), 0.0_f64.to_bits(), "{drawn:?}");
            }
            assert!((value - 7.0).abs() <= 1.0e-6, "{drawn:?}: {value}");
        }
    }
}

/// 100 kN along the member and 1 and 2 kN m about y and z. The rectangle has 20 + 24 + 24 MPa at
/// one corner. On the tube both moments act together: sqrt(5) kN m gives 38.58 MPa beside 35.37 MPa
/// from the force, where adding both bending stresses would give 87.13 MPa in all.
#[test]
fn the_largest_normal_stress_is_at_a_corner_or_where_both_moments_act_together() {
    use crate::assembly::elements::beam::BeamSection;
    use crate::post::fields::formulation::largest_normal_stress;
    use runmat_types::physical::{Area, Length, SecondMomentOfArea};

    let section = |[area, iy, iz, torsion, y, z]: [f64; 6]| BeamSection {
        area_m2: Area::new(area),
        iy_m4: SecondMomentOfArea::new(iy),
        iz_m4: SecondMomentOfArea::new(iz),
        torsion_j_m4: SecondMomentOfArea::new(torsion),
        outer_fiber_y_m: Length::new(y),
        outer_fiber_z_m: Length::new(z),
        torsion_outer_radius_m: Length::new(y),
    };
    let (width, height) = (0.1_f64, 0.05_f64);
    let rectangle = section([
        width * height,
        width * height.powi(3) / 12.0,
        height * width.powi(3) / 12.0,
        2.861e-6,
        width / 2.0,
        height / 2.0,
    ]);
    let area = std::f64::consts::PI * (0.05_f64.powi(2) - 0.04_f64.powi(2));
    let inertia = std::f64::consts::PI * (0.05_f64.powi(4) - 0.04_f64.powi(4)) / 4.0;
    let tube = section([area, inertia, inertia, 2.0 * inertia, 0.05, 0.05]);
    let ends = |axial: f64, about_y: f64, about_z: f64| {
        let mut forces = [0.0; 12];
        (forces[0], forces[4], forces[5]) = (axial, about_y, about_z);
        let mut turned = [0.0; 12];
        (turned[6], turned[10], turned[11]) = (-axial, -about_y, about_z);
        [forces, turned]
    };
    for (section, forces, hand) in [
        (rectangle, ends(1.0e5, 0.0, 0.0), 20.0e6),
        (rectangle, ends(1.0e5, 1.0e3, 2.0e3), 68.0e6),
        (tube, ends(1.0e5, 0.0, 0.0), 35.367_765e6),
        (tube, ends(1.0e5, 1.0e3, 2.0e3), 73.945_681e6),
    ] {
        for forces in forces {
            let value = largest_normal_stress(&section, &forces);
            assert!((value - hand).abs() < 1.0, "{value} against {hand}");
        }
    }
    let unknown = BeamSection {
        outer_fiber_z_m: Length::new(0.0),
        ..rectangle
    };
    assert_eq!(largest_normal_stress(&unknown, &[1.0; 12]), 0.0);
}

#[test]
fn a_result_holds_the_largest_normal_stress_only_for_a_step_that_reads_it() {
    use runmat_analysis_core::*;
    let summary = explicit_recovery_summary(FixtureId::StructuralBeamCantileverEndMomentReference);
    let kept = |quantity: ObservationQuantity| {
        let mut step = ProcedureStep::structural_static("static");
        step.observations = vec![ObservationRequest::Field(ObservationSpec {
            observation_id: ObservationId("s".into()),
            quantity,
            value_shape: quantity.canonical_value_shape(),
            target: ObservationTarget::WholeModel,
            source_location: FieldLocation::Element,
            output_location: FieldLocation::Element,
            recovery: RecoveryPolicy::Native,
            component: ObservationComponent::All,
            frame: CoordinateFrame::Global,
            sign_convention: SignConvention::Native,
            complex_representation: ComplexRepresentation::Real,
            sampling: SamplingPolicy::Final,
            reduction: None,
            storage: ObservationStoragePolicy {
                precision: SignalPrecision::Real64,
                compression: CompressionPolicy::Lossless,
                retention: RetentionPolicy::Canonical,
                partial_access: PartialAccessPolicy::ManifestAndChunks,
            },
            purpose: ObservationPurpose::Publication,
            cost: ObservationCostPolicy::Automatic,
        })];
        let mut fields =
            recover_deformation_result_fields(&summary, &vec![0.0; summary.dof_count]).unwrap();
        let all = fields.len();
        drop_unread_normal_stress(&mut fields, &step);
        (
            all - fields.len(),
            fields
                .iter()
                .any(|field| field.field_id == FEA_FIELD_STRUCTURAL_BEAM_NORMAL_STRESS),
        )
    };
    assert_eq!(kept(ObservationQuantity::BeamNormalStress), (0, true));
    assert_eq!(kept(ObservationQuantity::BeamBendingStress), (1, false));
}

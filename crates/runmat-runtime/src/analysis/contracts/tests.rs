use super::*;
use runmat_analysis_language::output_operation_extension;

#[test]
fn agent_authoring_facts_come_from_closed_runtime_catalogs() {
    let workflow = analysis_authoring_workflow();
    assert_eq!(workflow.len(), 4);
    assert!(workflow[1].starts_with("runmat check "));
    assert!(workflow[2].starts_with("runmat plan "));
    assert!(workflow[3].starts_with("runmat run "));

    let procedures = analysis_procedure_ids();
    assert_eq!(procedures.len(), AnalysisProcedure::ALL.len());
    assert!(procedures.contains(&"modal_response_spectrum".to_string()));
    assert!(procedures.contains(&"line_parameters".to_string()));
    assert!(procedures.contains(&"random_response".to_string()));

    let operations = analysis_output_operation_ids();
    assert_eq!(
        operations.len(),
        output_operation_extension().operations.len()
    );
    assert!(operations.contains(&"max".to_string()));
    assert!(operations.contains(&"von_mises".to_string()));
    assert_eq!(operations.len(), {
        let mut unique = operations.clone();
        unique.sort();
        unique.dedup();
        unique.len()
    });
}

#[test]
fn solver_defaults_admit_only_implemented_exact_procedures() {
    let mut prestressed_modal = ProcedureStep::structural_modal("prestressed_modal");
    prestressed_modal.procedure = AnalysisProcedure::PrestressedModalExtraction;
    assert!(matches!(
        AnalysisSolverOptions::defaults_for(&prestressed_modal),
        Ok(AnalysisSolverOptions::StructuralModes(_))
    ));

    let prestressed_frequency = ProcedureStep::structural_prestressed_harmonic(
        "prestressed_frequency",
        "preload",
        "prestress",
    );
    assert!(matches!(
        AnalysisSolverOptions::defaults_for(&prestressed_frequency),
        Ok(AnalysisSolverOptions::StructuralFrequency(_))
    ));

    // A modal -> harmonic consumer runs in the modal-reduced space with the frequency
    // options its publication operation is dispatched with.
    let modal_frequency =
        ProcedureStep::structural_modal_harmonic("modal_frequency", "modes", "basis");
    assert_eq!(modal_frequency.solution_space, SolutionSpace::ModalReduced);
    let options = AnalysisSolverOptions::defaults_for(&modal_frequency)
        .expect("modal-reduced harmonic defaults");
    assert!(matches!(
        options,
        AnalysisSolverOptions::StructuralFrequency(_)
    ));
    assert!(options.supports(&modal_frequency));

    let thermal_static = ProcedureStep::thermal_steady("thermal_static");
    assert!(matches!(
        AnalysisSolverOptions::defaults_for(&thermal_static),
        Ok(AnalysisSolverOptions::ThermalDiffusion(_))
    ));

    let mut electromagnetic_static =
        ProcedureStep::electromagnetic_harmonic("electromagnetic_static");
    electromagnetic_static.procedure = AnalysisProcedure::Static;
    assert!(AnalysisSolverOptions::defaults_for(&electromagnetic_static).is_err());

    let electrothermal = ProcedureStep::coupled(
        "electrothermal",
        CoupledPhysicsFamily::Electrothermal,
        AnalysisProcedure::TransientResponse,
    );
    assert!(AnalysisSolverOptions::defaults_for(&electrothermal).is_err());
}

#[test]
fn coupled_flow_steps_resolve_the_one_canonical_flow_solver_options() {
    for family in [
        CoupledPhysicsFamily::ConjugateHeatTransfer,
        CoupledPhysicsFamily::FluidStructureInteraction,
    ] {
        let step = ProcedureStep::coupled("coupled_flow", family, AnalysisProcedure::Static);
        let options = AnalysisSolverOptions::defaults_for(&step).expect("coupled flow defaults");
        assert!(matches!(
            options,
            AnalysisSolverOptions::IncompressibleFlow(_)
        ));
        assert!(options.supports(&step));
    }
    for retired in ["conjugate_heat_transfer", "fluid_structure_interaction"] {
        assert!(
            serde_json::from_value::<AnalysisSolverOptions>(serde_json::json!({
                "solver": retired,
                "options": {},
            }))
            .is_err()
        );
    }
}

#[test]
fn modal_solver_defaults_preserve_the_authored_requested_count() {
    let mut modal = ProcedureStep::structural_modal("modes");
    modal.independent_domain = runmat_analysis_core::IndependentDomain::Eigenvalue {
        requested_count: 11,
    };
    let AnalysisSolverOptions::StructuralModes(options) =
        AnalysisSolverOptions::defaults_for(&modal).expect("modal defaults")
    else {
        panic!("modal step must resolve modal solver options");
    };
    assert_eq!(options.truncation.requested_mode_count(), 11);
}

#[test]
fn execution_plan_owns_one_to_one_sequence_resolution() {
    let sequence = runmat_analysis_core::AnalysisSequence::from_steps(
        "two_step_sequence",
        vec![
            ProcedureStep::structural_static("static"),
            ProcedureStep::structural_modal("modes"),
        ],
    );
    let plan = AnalysisExecutionPlan::for_sequence(&sequence, ComputeBackend::Cpu)
        .expect("supported sequence should produce a typed execution plan");
    assert_eq!(plan.steps.len(), 2);
    assert!(plan.validate_against(&sequence).is_ok());

    let mut duplicate = plan.clone();
    duplicate.steps[1] = duplicate.steps[0].clone();
    assert!(duplicate
        .validate_against(&sequence)
        .expect_err("duplicate execution entries must fail")
        .contains("more than once"));

    let mut missing = plan.clone();
    missing.steps.pop();
    assert!(missing
        .validate_against(&sequence)
        .expect_err("missing execution entries must fail")
        .contains("exactly one entry"));

    let mut orphan = plan;
    orphan.steps[0].step_id = ProcedureStepId("absent".to_string());
    assert!(orphan
        .validate_against(&sequence)
        .expect_err("orphan execution entries must fail")
        .contains("absent from sequence"));
}

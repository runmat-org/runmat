use super::*;

/// The cantilever fixture on one tetrahedron with every node fixed, so the solve is trivially
/// exact, with its solved run.
fn fixed_tetrahedron_run() -> (AnalysisModel, SolverMeshArtifact, FeaRunResult) {
    let mut model = runmat_analysis_fea::fixtures::fixture_model(
        runmat_analysis_fea::fixtures::FixtureId::CantileverLinearStatic,
    );
    // Every node is fixed, so the solve is trivially exact. The fixture's tip load stays on a
    // face of the tetrahedron: a static step with no load at all fails before admission.
    let mut mesh = runmat_meshing_core::fixtures::canonical_tetrahedron_solver_mesh(
        runmat_meshing_core::ElementOrder::Tet4,
    );
    mesh.topology.boundary_faces[1]
        .provenance
        .push(runmat_meshing_core::PersistentEntityId::new(
            runmat_meshing_core::PersistentEntityKind::Face,
            "tip".to_owned(),
            vec!["root".to_owned()],
        ));
    mesh.topology.boundary_faces[1].provenance.sort();
    mesh.canonical_digest = runmat_meshing_core::StableDigest::ZERO;
    mesh.seal_canonical_digest()
        .expect("seal the tetrahedron with its tip face");
    model.constraints = mesh
        .topology
        .nodes
        .iter()
        .map(|node| {
            runmat_analysis_core::AnalysisConstraint::Structural(
                runmat_analysis_core::StructuralConstraint {
                    constraint_id: format!("fixed_{}", node.node_id),
                    frame: runmat_analysis_core::CoordinateFrame::Global,
                    kind: runmat_analysis_core::StructuralConstraintKind::Fixed {
                        target: runmat_analysis_core::RegionTarget::point(format!(
                            "node:{}",
                            node.node_id
                        )),
                    },
                },
            )
        })
        .collect();
    let run = runmat_analysis_fea::run_linear_static_with_options(
        &model,
        ComputeBackend::Cpu,
        runmat_analysis_fea::LinearStaticSolveOptions {
            solver_mesh: Some(mesh.clone()),
            require_solver_mesh_for_solid: true,
            ..Default::default()
        },
    )
    .unwrap();
    (model, mesh, run)
}

#[test]
fn static_admission_uses_original_typed_convergence_without_diagnostic_text() {
    let (model, mesh, mut run) = fixed_tetrahedron_run();
    let options = AnalysisRunOptions {
        quality_policy: QualityPolicy::Exploratory,
        ..Default::default()
    };
    let input = || LinearStaticResultInput {
        model: &model,
        solver_mesh: Some(&mesh),
        requested_backend: ComputeBackend::Cpu,
        options: &options,
        assigned_run_id: Some("typed-convergence"),
        placement: Default::default(),
    };
    run.diagnostics.clear();
    assert_eq!(
        admit_linear_static_result(input(), run.clone())
            .unwrap()
            .solver_convergence,
        QualityGate::Pass
    );
    run.structural_static_convergence
        .as_mut()
        .unwrap()
        .converged = false;
    run.diagnostics
        .push(runmat_analysis_fea::diagnostics::FeaDiagnostic {
            code: "FEA_CONVERGENCE".into(),
            severity: runmat_analysis_fea::diagnostics::FeaDiagnosticSeverity::Info,
            message: "converged=true".into(),
        });
    assert_eq!(
        admit_linear_static_result(input(), run.clone())
            .unwrap()
            .solver_convergence,
        QualityGate::Warn
    );
    assert!(
        !admit_linear_static_result(input(), run.clone())
            .unwrap()
            .numerically_acceptable
    );
    run.structural_static_convergence = None;
    assert!(admit_linear_static_result(input(), run).is_err());
}

#[test]
fn a_stalled_static_solve_records_a_direct_fallback_event() {
    use super::super::contracts::{FallbackReason, FallbackStage};
    let (model, mesh, mut run) = fixed_tetrahedron_run();
    let options = AnalysisRunOptions {
        quality_policy: QualityPolicy::Exploratory,
        preconditioner_mode: PreconditionerMode::Amg,
        ..Default::default()
    };
    let input = || LinearStaticResultInput {
        model: &model,
        solver_mesh: Some(&mesh),
        requested_backend: ComputeBackend::Cpu,
        options: &options,
        assigned_run_id: Some("direct-fallback"),
        placement: Default::default(),
    };
    let stalled = |events: &[FallbackEvent]| {
        events
            .iter()
            .any(|event| event.reason == FallbackReason::IterativeSolveStalled)
    };
    let converged = admit_linear_static_result(input(), run.clone()).unwrap();
    assert!(!stalled(&converged.provenance.fallback_events));

    let fallback = runmat_analysis_fea::DirectSolveFallback {
        abandoned_method: runmat_analysis_fea::SolverMethod::AssembledPcg,
        abandoned_preconditioner: SolverPreconditioner::Amg,
        stall: runmat_analysis_fea::IterativeSolveStall::Stagnated,
    };
    run.solver_method = runmat_analysis_fea::SolverMethod::SparseDirectCholesky;
    run.preconditioner = SolverPreconditioner::None;
    run.direct_fallbacks = vec![fallback];
    let admitted = admit_linear_static_result(input(), run).unwrap();
    assert_eq!(
        admitted.provenance.solver_method,
        runmat_analysis_fea::SolverMethod::SparseDirectCholesky
    );
    // The requested multigrid ran before the fallback, so no preconditioner fallback is added.
    assert_eq!(
        admitted.provenance.fallback_events,
        vec![FallbackEvent::iterative_solve_stalled(fallback)]
    );
    let event = &admitted.provenance.fallback_events[0];
    assert_eq!(event.stage, FallbackStage::Solver);
    let wire = serde_json::to_value(event).unwrap();
    assert_eq!(wire["reason"], "iterative_solve_stalled");
    assert_eq!(wire["direct_fallback"]["stall"], "FEA_SOLVER_STAGNATED");
    assert_eq!(wire["direct_fallback"]["abandoned_preconditioner"], "amg");
    let decoded: FallbackEvent = serde_json::from_value(wire).unwrap();
    assert_eq!(&decoded, event);
}

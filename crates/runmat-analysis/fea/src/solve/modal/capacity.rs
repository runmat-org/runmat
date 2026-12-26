//! A capacity failure cannot produce a qualified modal result.
use super::*;

pub(super) fn failure(
    error: crate::contracts::FeaRunError,
    available_modes: usize,
) -> ModalSolveResult {
    ModalSolveResult {
        converged: false,
        frequencies_hz: Vec::new(),
        mode_shapes: Vec::new(),
        residual_norms: Vec::new(),
        backward_errors: Vec::new(),
        diagnostics: vec![FeaDiagnostic {
            code: "FEA_MODAL_SUBSPACE_CAPACITY".into(),
            severity: FeaDiagnosticSeverity::Error,
            message: error.to_string(),
        }],
        solver_method: SolverMethod::ShiftInvertBlockLanczos,
        solver_backend: LinearAlgebraBackendKind::CpuReference,
        preconditioner: SolverPreconditioner::None,
        solver_host_sync_count: 0,
        device_apply_k_count: 0,
        device_apply_k_attempt_count: 0,
        accelerator_evidence: Vec::new(),
        available_mode_count: available_modes,
        boundary_probe_count: 0,
        boundary_probe_frequency_hz: None,
        boundary_unresolved_at_capacity: None,
        missing_modes: None,
        inaccurate_modes: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::{
        CanonicalRealOperators, MatrixProperties, OperatorRole, RealSparseAssembler,
    };
    use crate::pipeline::modal_governance::ModalConvergencePolicy;

    /// A pencil with unit masses whose eigenvalues are the given stiffnesses.
    fn diagonal_operator(stiffness: &[f64]) -> AssemblySummary {
        let count = stiffness.len();
        let model =
            crate::fixtures::fixture_model(crate::fixtures::FixtureId::CantileverLinearStatic);
        let excitation = crate::excitation::realize_step_excitations(
            &model,
            &model.sequence.steps[0],
            crate::excitation::ExcitationSamplePoint::Static,
        )
        .unwrap();
        let mut summary = crate::assembly::assemble_structural_system(
            &model,
            &excitation,
            None,
            crate::assembly::StructuralFormulationRequirement::SyntheticOperator,
        )
        .unwrap();
        let diagonal = |role, values: &[f64]| {
            let mut matrix = RealSparseAssembler::new(
                count,
                count,
                role,
                MatrixProperties::SYMMETRIC_INDEFINITE,
            );
            for (row, value) in values.iter().copied().enumerate() {
                matrix.add(row, row, value);
            }
            matrix.finish().unwrap()
        };
        let operators = CanonicalRealOperators::try_new(
            diagonal(OperatorRole::Stiffness, stiffness),
            diagonal(OperatorRole::Mass, &vec![1.; count]),
            diagonal(OperatorRole::Damping, &vec![0.; count]),
        )
        .unwrap();
        summary.operator = crate::algebra::AssembledRealSystem::try_new(
            operators,
            vec![false; count],
            vec![0.; count],
        )
        .unwrap();
        summary.dof_count = count;
        summary.constraint_matrix = None;
        summary.affine_constraint_reduction = None;
        summary
    }

    #[test]
    fn modal_capacity_never_certifies_a_truncated_repeated_eigenspace() {
        let summary = diagonal_operator(&[1., 1., 1., 1., 1., 4.]);
        let policy = ModalConvergencePolicy::production().with_maximum_subspace_dimension(4);
        let partial =
            super::super::solve_modal_system(&summary, 2, 1e-6, policy, ComputeBackend::Cpu);
        assert!(!partial.converged);
        assert!(partial.mode_shapes.len() <= 4);
        assert!(partial.boundary_probe_frequency_hz.is_none());
        // The five-fold cluster at the boundary needs more than the four admitted vectors: the
        // solver stops at the admitted size and names it for the typed capacity error.
        assert_eq!(partial.boundary_unresolved_at_capacity, Some(4));
        let complete = super::super::solve_modal_system(
            &summary,
            2,
            1e-6,
            policy.with_maximum_subspace_dimension(6),
            ComputeBackend::Cpu,
        );
        assert!(complete.converged, "{:?}", complete.diagnostics);
        assert_eq!(complete.mode_shapes.len(), 5);
        assert!(complete.boundary_probe_frequency_hz.is_some());
        assert_eq!(complete.boundary_unresolved_at_capacity, None);
    }

    /// Two requested modes search six vectors. The sixth and seventh eigenvalue are equal, so
    /// the six vectors end inside the pair and the count finds the seventh.
    #[test]
    fn a_pair_cut_by_the_search_size_is_searched_again_and_completed() {
        let summary = diagonal_operator(&[1., 2., 3., 4., 5., 6., 6., 8., 9., 10.]);
        let solved = super::super::solve_modal_system(
            &summary,
            2,
            1e-6,
            ModalConvergencePolicy::production(),
            ComputeBackend::Cpu,
        );
        assert!(solved.converged, "{:?}", solved.diagnostics);
        let squared = solved
            .frequencies_hz
            .iter()
            .map(|hz| (hz * std::f64::consts::TAU).powi(2))
            .collect::<Vec<_>>();
        assert_eq!(squared.len(), 2);
        assert!((squared[0] - 1.).abs() < 1e-12 && (squared[1] - 2.).abs() < 1e-12);
        assert!(solved.diagnostics.iter().any(|diagnostic| {
            diagnostic.code == "FEA_MODAL_STURM_CHECK"
                && diagnostic
                    .message
                    .starts_with("eigenvalues_below_shift=7 returned_below_shift=7 ")
        }));
    }

    /// Eight equal eigenvalues at the end of the search need 13 vectors and 11 are admitted.
    #[test]
    fn a_group_past_the_admitted_subspace_stops_with_the_number_missing() {
        let mut stiffness = vec![1., 2., 3., 4., 5.];
        stiffness.extend([6.; 8]);
        stiffness.extend([9., 10., 11.]);
        let solved = super::super::solve_modal_system(
            &diagonal_operator(&stiffness),
            2,
            1e-6,
            ModalConvergencePolicy::production(),
            ComputeBackend::Cpu,
        );
        assert!(!solved.converged);
        let missing = solved.missing_modes.unwrap();
        assert_eq!((missing.counted, missing.returned), (13, 11));
        assert!(
            missing.to_string().contains("so 2 are missing"),
            "{missing}"
        );
    }
}

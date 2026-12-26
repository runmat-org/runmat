//! Beams and shells through one frequency entry and its complete recovery.
use super::*;
use crate::{
    execution::{
        FieldRecoveryPlan, FieldRecoveryRequest, FieldRecoverySource, FieldTopologyIdentity,
        StructuralFrequencySolverPlan, StructuralFrequencyWorkloadInput,
    },
    fixtures::{fixture_model, realized_on_surface_mesh, FixtureId},
    frequency::FrequencyResponsePlan,
    post::recover_constraint_group_observable_fields,
    results::field::StructuralRecoveredFieldTopology,
    solve::dynamics::DirectHarmonicPolicy,
    ComputeBackend,
};
use runmat_analysis_core::{FieldLocation, IndependentDomain, ProcedureStep, ProcedureStepId};

/// Far below the first natural frequency the inertia vanishes, so the supports carry what they
/// carry in the static study. Their moments exist only with the rotations in the state.
#[test]
fn beam_and_shell_supports_carry_the_static_reaction_at_a_low_frequency() {
    const FREQUENCY_HZ: f64 = 1.0e-5;
    for fixture in [
        FixtureId::StructuralBeamCantileverEndMomentReference,
        FixtureId::StructuralShellPlateMomentReference,
    ] {
        let (mut model, mesh) = realized_on_surface_mesh(fixture_model(fixture));
        let rest = crate::run_linear_static_with_options(
            &model,
            ComputeBackend::Cpu,
            crate::LinearStaticSolveOptions {
                solver_mesh: Some(mesh.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let rest =
            recover_constraint_group_observable_fields(&rest.structural_constraint_result.unwrap())
                .unwrap();

        let mut step = ProcedureStep::structural_harmonic("frequency_response");
        step.independent_domain = IndependentDomain::FrequencyHertz(vec![FREQUENCY_HZ]);
        step.excitation_case_selection = model.sequence.steps[0].excitation_case_selection.clone();
        model.sequence.steps = vec![step];
        let workload = StructuralFrequencyWorkload::new(StructuralFrequencyWorkloadInput {
            model,
            step_id: ProcedureStepId("frequency_response".into()),
            backend: ComputeBackend::Cpu,
            observation_execution:
                crate::results::observation::ObservationExecutionPolicy::scalable(),
            plan: FrequencyResponsePlan::new(FREQUENCY_HZ, &[], &[]).unwrap(),
            solver: StructuralFrequencySolverPlan::Direct {
                policy: DirectHarmonicPolicy::default(),
            },
            prestress_transition: None,
        })
        .unwrap();
        let prepared = prepare_structural_frequency(&workload, &mesh).unwrap();
        let request = StructuralFrequencyEntryRequest::new(
            &workload,
            prepared.study,
            prepared.step,
            prepared.execution_plan,
            prepared.scope.clone(),
            workload
                .plan()
                .entries()
                .unwrap()
                .into_iter()
                .next()
                .unwrap(),
        )
        .unwrap();
        let entry = execute_structural_frequency_entry(&workload, &mesh, &request, None).unwrap();
        let topology =
            StructuralRecoveredFieldTopology::derive(workload.model(), Some(&mesh)).unwrap();
        let recovery = FieldRecoveryRequest::new(
            prepared.step,
            FieldRecoverySource::StructuralFrequencyEntry(entry.identity()),
            FieldTopologyIdentity::Structural {
                topology: topology.identity,
            },
            FieldRecoveryPlan::resolve_structural(workload.procedure_step().unwrap(), topology, 1)
                .unwrap(),
        )
        .unwrap();
        let artifact =
            recover_structural_frequency_entry_fields(&workload, &mesh, &recovery, &entry).unwrap();

        let supports = artifact
            .fields()
            .iter()
            .filter(|field| field.definition().location() == FieldLocation::Constraint)
            .collect::<Vec<_>>();
        assert_eq!(supports.len(), rest.len());
        for (response, rest) in supports.iter().zip(&rest) {
            assert_eq!(
                response.definition().field_id(),
                rest.definition().field_id()
            );
            let response = response.as_host_f64().unwrap();
            let rest = rest.as_host_f64().unwrap();
            let size = rest
                .iter()
                .fold(1.0_f64, |size, value| size.max(value.abs()));
            for (response, rest) in response.chunks_exact(2).zip(rest) {
                assert!(
                    (response[0] - rest).abs() <= 1.0e-6 * size
                        && response[1].abs() <= 1.0e-6 * size,
                    "{fixture:?}: {response:?} against {rest}"
                );
            }
        }
        assert!(rest
            .iter()
            .flat_map(|field| field.as_host_f64().unwrap())
            .any(|value| value.abs() > 1.0));
    }
}

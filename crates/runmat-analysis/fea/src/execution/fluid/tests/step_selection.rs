//! The loads and the start a flow step selects.
use super::mass_flow::signed_histories;
use super::*;
use crate::execution::{FluidTransientCheckpoint, FluidTransientWorkload};
use crate::physics::cfd::canonical::CanonicalFluidResult;

/// Every retained state after the whole history ran through a stored checkpoint, without the
/// identity of the model it came from.
fn solved(
    workload: &FluidTransientWorkload,
    mesh: &SolverMeshArtifact,
) -> Vec<(usize, CanonicalFluidResult)> {
    let block = crate::execution::FluidTransientBlockWorkload {
        predecessor: workload.initial_checkpoint(mesh).unwrap(),
        workload: workload.clone(),
        end_interval: 3,
    };
    let stored = block.execute(mesh).unwrap().canonical_bytes().unwrap();
    let cold = FluidTransientCheckpoint::from_canonical_bytes(&stored).unwrap();
    cold.recover(workload, mesh).unwrap();
    cold.retained_results()
        .cloned()
        .map(|(interval, mut result)| {
            result.numerical_input_identity = Digest::from_bytes([0; 32]);
            (interval, result)
        })
        .collect()
}

#[test]
fn a_flow_step_applies_the_load_cases_it_lists() {
    let (all, mesh) = signed_histories();
    let expected = solved(&all, &mesh);
    let listed = all.model.excitation_cases[0].case_id.clone();

    // Naming every load of the model changes nothing.
    let mut named = all.clone();
    named.model.sequence.steps[0].excitation_case_selection =
        ExcitationCaseSelection::Only(vec![listed.clone()]);
    assert_eq!(solved(&named, &mesh), expected);

    // A second case drives the same openings, so the two can't act together. Leaving it out gives
    // the model without it.
    let mut two = all;
    let mut other = two.model.excitation_cases[0].clone();
    other.case_id = ExcitationCaseId("other".into());
    other.action_ids.clear();
    for mut action in two.model.excitations.clone() {
        let excitation = action.excitation_mut();
        excitation.excitation_id = ExcitationId(format!("other-{}", excitation.excitation_id.0));
        other.action_ids.push(excitation.excitation_id.clone());
        two.model.excitations.push(action);
    }
    two.model.excitation_cases.push(other);
    assert!(two.prepare(&mesh).is_err());
    two.model.sequence.steps[0].excitation_case_selection =
        ExcitationCaseSelection::Only(vec![listed]);
    assert_eq!(solved(&two, &mesh), expected);
}

#[test]
fn a_flow_step_starts_from_the_velocity_it_selects() {
    let (declared, mesh) = signed_histories();
    let mut selected = declared.clone();
    let step = &mut selected.model.sequence.steps[0];
    step.state_inputs.push(StateInput {
        input_id: "initial_fluid".into(),
        required_kind: StateKind::Fluid,
        source: StateSource::InitialConditions,
        use_as: StateUse::PhysicalInitialState,
        conflict: InitialStateConflictPolicy::Reject,
    });
    step.activations.push(StepObjectActivation {
        object: StepObjectRef::InitialCondition("original-u".into()),
        lifecycle: ActivationLifecycle::Activate,
    });
    assert_eq!(solved(&selected, &mesh), solved(&declared, &mesh));
}

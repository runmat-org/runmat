//! Workload identities follow the size of the model they carry and keep their stored values.

use runmat_analysis_core::{AnalysisModel, IndependentDomain, ProcedureStep, ProcedureStepId};

use super::*;
use crate::fixtures::{fixture_model, FixtureId};
use crate::frequency::FrequencyResponsePlan;
use crate::results::observation::ObservationExecutionPolicy;
use crate::solve::dynamics::DirectHarmonicPolicy;
use crate::{ComputeBackend, ModalConvergencePolicy, ModalTruncationPolicy};

/// The bound of a compact task identity. A model above it is ordinary for shells and beams,
/// which hold one record per element.
const COMPACT_IDENTITY_BYTES: usize = 1024 * 1024;

fn shell_model(elements: usize) -> AnalysisModel {
    let mut model = fixture_model(FixtureId::StructuralShellPlateMomentReference);
    let structural = model.structural.as_mut().unwrap();
    let element = structural.elements[0].clone();
    structural.elements = (0..elements)
        .map(|index| {
            let mut element = element.clone();
            element.element_id = format!("shell_{index}");
            element
        })
        .collect();
    model
}

fn modal(mut model: AnalysisModel) -> StructuralModalWorkload {
    let truncation = ModalTruncationPolicy::requested(3);
    let mut step = ProcedureStep::structural_modal("modes");
    step.independent_domain = IndependentDomain::Eigenvalue {
        requested_count: truncation.requested_mode_count(),
    };
    model.sequence.steps = vec![step];
    StructuralModalWorkload::new(StructuralModalWorkloadInput {
        model,
        step_id: ProcedureStepId("modes".into()),
        backend: ComputeBackend::Cpu,
        observation_execution: ObservationExecutionPolicy::scalable(),
        truncation,
        convergence: ModalConvergencePolicy::exploratory(),
        residual_vector_directions: Vec::new(),
        prestress_transition: None,
    })
    .unwrap()
}

fn frequency(mut model: AnalysisModel) -> StructuralFrequencyWorkload {
    let mut step = ProcedureStep::structural_harmonic("frequency");
    step.independent_domain = IndependentDomain::FrequencyHertz(vec![20.0, 40.0]);
    model.sequence.steps = vec![step];
    StructuralFrequencyWorkload::new(StructuralFrequencyWorkloadInput {
        model,
        step_id: ProcedureStepId("frequency".into()),
        backend: ComputeBackend::Cpu,
        observation_execution: ObservationExecutionPolicy::scalable(),
        plan: FrequencyResponsePlan::new(20.0, &[40.0], &[]).unwrap(),
        solver: StructuralFrequencySolverPlan::Direct {
            policy: DirectHarmonicPolicy::default(),
        },
        prestress_transition: None,
    })
    .unwrap()
}

#[test]
fn workload_identities_keep_their_stored_values() {
    let stored = [
        modal(shell_model(1)).identity().digest().to_string(),
        frequency(shell_model(1)).identity().digest().to_string(),
    ];
    assert_eq!(
        stored,
        [
            "sha256:0660688df147f7f68cd1f6a30bb66674da007e017bdd9c5c02dd4e6049889b06",
            "sha256:764dd6258fba167227d108016eb5ee44e5f554656f9f26decef603ed54645e39",
        ]
    );
}

#[test]
fn every_workload_that_carries_a_model_keeps_the_compact_identity_encoding() {
    let model = shell_model(4);
    macro_rules! same {
        ($($identity:ident => $domain:literal),* $(,)?) => {$(
            assert_eq!(
                $identity::derive_content($domain, &(1_u16, &model)).unwrap(),
                $identity::derive($domain, &(1_u16, &model)).unwrap(),
            );
        )*};
    }
    same!(
        StructuralModalWorkloadIdentity => "structural-modal-workload",
        StructuralFrequencyWorkloadIdentity => "structural-frequency-workload",
        StructuralBucklingWorkloadIdentity => "structural-buckling-workload",
        StructuralRandomResponseWorkloadIdentity => "structural-random-response-workload",
        StructuralModalResponseSpectrumWorkloadIdentity => "structural-response-spectrum-workload",
    );
}

#[test]
fn a_shell_model_above_the_compact_bound_has_workloads_that_round_trip() {
    let modal = modal(shell_model(6_000));
    let bytes = modal.canonical_bytes().unwrap();
    assert!(bytes.len() > COMPACT_IDENTITY_BYTES, "{}", bytes.len());
    assert_eq!(
        StructuralModalWorkload::from_canonical_bytes(&bytes).unwrap(),
        modal
    );

    let frequency = frequency(shell_model(6_000));
    let bytes = frequency.canonical_bytes().unwrap();
    assert!(bytes.len() > COMPACT_IDENTITY_BYTES, "{}", bytes.len());
    assert_eq!(
        StructuralFrequencyWorkload::from_canonical_bytes(&bytes).unwrap(),
        frequency
    );
}

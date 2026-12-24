//! Every admitted output ceiling must cover the canonical encoding it was admitted for.
//!
//! A fixed allowance can hide an undercharged value on a small fixture and fail on a large
//! model. These tests therefore encode real results at several sizes and compare growth as well
//! as totals: from one size to the next the ceiling must keep up with the encoding.
//! Families with private fixtures call [`assert_covers`] from their own test modules.
use super::*;
use crate::{
    constraints::CanonicalStructuralConstraintPlan,
    execution::{
        CanonicalSemanticState, CanonicalSemanticStateInput, CanonicalSemanticStatePayload,
        CanonicalStateTransition, FieldRecoveryRequest, FieldRecoverySource,
        NonlinearSolidBlockRequest, NonlinearSolidWorkload, SequenceIdentity, SolverResultIdentity,
        StepIdentity, StructuralBucklingMode, StructuralFrequencyEntryRequest,
        StructuralFrequencySolverPlan, StructuralFrequencyWorkload,
        StructuralFrequencyWorkloadInput, StructuralModalResponseSpectrumAssemblyRequest,
        StructuralModalResponseSpectrumDirectionRequest,
        StructuralModalResponseSpectrumSolverResult, StructuralModalResponseSpectrumWorkload,
        StructuralModalResponseSpectrumWorkloadInput, StructuralModalWorkload,
        StructuralModalWorkloadInput, StructuralRandomResponseAssemblyRequest,
        StructuralRandomResponseIntervalRequest, StructuralRandomResponseSolverResult,
        StructuralRandomResponseWorkload, StructuralRandomResponseWorkloadInput,
    },
    frequency::FrequencyResponsePlan,
    pipeline::{
        modal::rod_qualification::{modal_model, rod_mesh, rod_model, WAVE_SPEED},
        modal_governance::{ModalConvergencePolicy, ModalTruncationPolicy},
        structural_frequency::{
            execute_structural_frequency_entry, prepare_structural_frequency,
            recover_structural_frequency_entry_fields,
        },
        structural_random_response::{
            execute_structural_random_response_intervals, prepare_structural_random_response,
        },
        structural_response_spectrum::{
            execute_structural_modal_response_spectrum_direction,
            prepare_structural_modal_response_spectrum,
            recover_structural_modal_response_spectrum_fields,
        },
    },
    results::{
        field::{canonical_field_partitions, StructuralRecoveredFieldTopology},
        observation::ObservationExecutionPolicy,
    },
    solve::{
        dynamics::{DirectHarmonicPolicy, RandomResponseIntegrationPolicy},
        nonlinear::{solid::continuum_qualification::fixture, NonlinearSolveOptions},
    },
    tests::{random_response_portable, response_spectrum_portable},
    ComputeBackend,
};
use runmat_analysis_core::{
    AccuracyTolerance, AnalysisModel, AnalysisSequence, IndependentDomain, ProcedureStep,
    ProcedureStepId, ReferenceStatePolicy, SequenceDependencyReason, StateId, StateTransition,
    StateTransitionMethod, StateUse, TopologyTransitionPolicy, TransitionId,
};
use runmat_execution::Digest;
use runmat_meshing_core::SolverMeshArtifact;

/// One result size: its admitted payload ceiling and its real canonical encoding.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OutputSize {
    pub ceiling: u64,
    pub encoded: u64,
}

impl OutputSize {
    pub(crate) fn new(ceiling: u64, encoded: usize) -> Self {
        Self {
            ceiling,
            encoded: encoded as u64,
        }
    }
}

/// `sizes` lists one output for increasing result sizes and an otherwise equal study.
///
/// Growth may fall short by one percent, because longer arrays also widen their length prefixes
/// and counts by a few bytes, which the fixed allowance pays for. A value charged at eight bytes
/// instead of nine falls short by eleven percent, and an omitted copy by more.
pub(crate) fn assert_covers(output: &str, sizes: &[OutputSize]) {
    assert!(sizes.len() > 1, "{output}: one size cannot show growth");
    for size in sizes {
        assert!(
            size.encoded <= size.ceiling,
            "{output}: encoding exceeds its ceiling: {size:?}"
        );
    }
    for pair in sizes.windows(2) {
        let encoded = pair[1].encoded.checked_sub(pair[0].encoded).unwrap();
        let ceiling = pair[1].ceiling.checked_sub(pair[0].ceiling).unwrap();
        assert!(encoded > 0, "{output}: sizes do not grow: {pair:?}");
        assert!(
            encoded - encoded / 100 <= ceiling,
            "{output}: encoding grows by {encoded} bytes, its ceiling by {ceiling}: {pair:?}"
        );
    }
}

const CELLS: [usize; 3] = [2, 3, 5];
const MODES: [usize; 2] = [2, 6];

pub(super) struct ModalBasisCase {
    pub model: AnalysisModel,
    pub mesh: SolverMeshArtifact,
    pub constraints: CanonicalStructuralConstraintPlan,
    pub state: CanonicalSemanticState,
    pub transition: CanonicalStateTransition,
    pub modal_result: OutputSize,
}

/// Solves a real modal basis on a refined continuum rod and binds it to `response`.
pub(super) fn modal_basis_case(
    cells: usize,
    modes: usize,
    response: &ProcedureStep,
    author: impl Fn(&mut AnalysisModel),
) -> ModalBasisCase {
    let mesh = rod_mesh(cells, false);
    let mut model = modal_model(&rod_model(&mesh, &[1.0]));
    let mut modal = ProcedureStep::structural_modal("modes");
    modal.independent_domain = IndependentDomain::Eigenvalue {
        requested_count: modes,
    };
    let mut sequence =
        AnalysisSequence::from_steps("modal-response", vec![modal.clone(), response.clone()]);
    sequence.dependencies[0].reason = SequenceDependencyReason::StateTransfer;
    sequence.transitions.push(StateTransition {
        transition_id: TransitionId("modes-to-response".into()),
        producer_step: modal.step_id.clone(),
        consumer_step: response.step_id.clone(),
        state_id: StateId("modal_basis".into()),
        method: StateTransitionMethod::Reuse,
        topology: TopologyTransitionPolicy::RequireIdentical,
        reference: ReferenceStatePolicy::Preserve,
    });
    model.sequence = sequence;
    author(&mut model);
    let topology_digest = Digest::from_bytes(*mesh.canonical_digest.bytes());
    let constraints =
        CanonicalStructuralConstraintPlan::compile_for_model(&model, Some(&mesh)).unwrap();
    let workload = StructuralModalWorkload::new(StructuralModalWorkloadInput {
        model: model.clone(),
        step_id: modal.step_id.clone(),
        backend: ComputeBackend::Cpu,
        observation_execution: ObservationExecutionPolicy::scalable(),
        truncation: ModalTruncationPolicy::requested(modes),
        convergence: ModalConvergencePolicy::exploratory(),
        residual_vector_directions: Vec::new(),
        prestress_transition: None,
    })
    .unwrap();
    let result = crate::execute_structural_modal_workload(&workload, &mesh).unwrap();
    let modal_result = OutputSize::new(
        structural_modal_result_payload_bytes_upper_bound(Some(&mesh), &constraints, &workload)
            .unwrap(),
        result.canonical_bytes().unwrap().len(),
    );
    let sequence = SequenceIdentity::from_solver_contract(&model.sequence).unwrap();
    let producer = StepIdentity::from_solver_contract(sequence, &modal).unwrap();
    let state = CanonicalSemanticState::new(CanonicalSemanticStateInput {
        producer,
        declaration: modal.state_outputs[0].clone(),
        topology_digest,
        source_result: SolverResultIdentity::from_step_result(
            producer,
            result.basis_identity().digest(),
        )
        .unwrap(),
        payload: CanonicalSemanticStatePayload::ModalBasis {
            basis: Box::new(result.basis().clone()),
        },
    })
    .unwrap();
    let transition = CanonicalStateTransition::bind_upstream(
        &model,
        &response.step_id,
        &state,
        StateUse::ModalBasis,
        topology_digest,
    )
    .unwrap();
    ModalBasisCase {
        model,
        mesh,
        constraints,
        state,
        transition,
        modal_result,
    }
}

#[test]
fn modal_and_response_spectrum_ceilings_cover_real_encodings() {
    for directions in [1, 2] {
        for modes in MODES {
            let [mut modal, mut direction, mut result, mut fields] = [const { Vec::new() }; 4];
            for cells in CELLS {
                let spectra = [[1.0, 1.0, 0.0], [1.0, -1.0, 0.0]][..directions]
                    .iter()
                    .enumerate()
                    .map(|(index, vector)| {
                        response_spectrum_portable::spectrum(&format!("shock-{index}"), *vector)
                    })
                    .map(|mut spectrum| {
                        spectrum.truncation.minimum_cumulative_mass_ratio = 0.1;
                        spectrum
                    })
                    .collect::<Vec<_>>();
                let mut step = ProcedureStep::structural_modal_response_spectrum(
                    "spectrum",
                    spectra
                        .iter()
                        .map(|spectrum| spectrum.spectrum_id.clone())
                        .collect(),
                    "modes",
                    "modal_basis",
                );
                step.accuracy.criteria[0].tolerance = AccuracyTolerance::Relative(0.9);
                let case = modal_basis_case(cells, modes, &step, |model| {
                    model.response_spectra = spectra.clone();
                });
                modal.push(case.modal_result);
                let workload = StructuralModalResponseSpectrumWorkload::new(
                    StructuralModalResponseSpectrumWorkloadInput {
                        model: case.model,
                        step_id: step.step_id,
                        backend: ComputeBackend::Cpu,
                        observation_execution: ObservationExecutionPolicy::scalable(),
                        modal_basis_transition: case.transition,
                    },
                )
                .unwrap();
                let prepared = prepare_structural_modal_response_spectrum(
                    &workload,
                    &case.mesh,
                    &case.state,
                    &case.constraints,
                    &[],
                )
                .unwrap();
                let entries = (0..directions)
                    .map(|ordinal| {
                        let request = StructuralModalResponseSpectrumDirectionRequest::new(
                            &workload,
                            prepared.scope().clone(),
                            ordinal,
                        )
                        .unwrap();
                        execute_structural_modal_response_spectrum_direction(
                            &workload, &prepared, &request,
                        )
                        .unwrap()
                    })
                    .collect::<Vec<_>>();
                direction.push(OutputSize::new(
                    prepared
                        .resources()
                        .direction_payload_bytes_upper_bound(entries[0].request())
                        .unwrap(),
                    entries[0].canonical_bytes().unwrap().len(),
                ));
                let assembly = StructuralModalResponseSpectrumAssemblyRequest::new(
                    prepared.scope().clone(),
                    entries,
                )
                .unwrap();
                let ceiling =
                    structural_modal_response_spectrum_assembly_payload_bytes_upper_bound(
                        &assembly,
                    )
                    .unwrap();
                let solved =
                    StructuralModalResponseSpectrumSolverResult::new(&workload, assembly).unwrap();
                result.push(OutputSize::new(
                    ceiling,
                    solved.canonical_bytes().unwrap().len(),
                ));
                let recovered = recover_structural_modal_response_spectrum_fields(
                    &workload,
                    &prepared,
                    solved.numerical(),
                )
                .unwrap();
                assert!(recovered.deformation().fields().is_some());
                fields.push(OutputSize::new(
                    prepared
                        .resources()
                        .field_recovery_payload_bytes_upper_bound()
                        .unwrap(),
                    recovered.canonical_bytes().unwrap().len(),
                ));
            }
            let label = |output| format!("{output}, {directions} directions, {modes} modes");
            assert_covers(&label("modal result"), &modal);
            assert_covers(&label("spectrum direction"), &direction);
            assert_covers(&label("spectrum result"), &result);
            assert_covers(&label("spectrum field recovery"), &fields);
        }
    }
}

#[test]
fn random_response_ceilings_cover_real_encodings() {
    for modes in MODES {
        for maximum_intervals_per_task in [1, 3] {
            let [mut interval, mut result] = [const { Vec::new() }; 2];
            for cells in CELLS {
                let mut excitation = random_response_portable::random_excitation();
                // The band ends below the first mode, so every mesh has the same three
                // intervals and only the response values grow.
                excitation.frequencies_hz =
                    runmat_types::physical::Quantity::new(vec![1.0e-3, 0.01, 0.1, 1.0]);
                let step = ProcedureStep::structural_random_response(
                    "random",
                    excitation.excitation_id.clone(),
                    runmat_analysis_core::StructuralRandomResponseSettings {
                        modal_damping_ratio: 0.05,
                        minimum_cumulative_mass_ratio: 0.1,
                    },
                    "modes",
                    "modal_basis",
                );
                let case = modal_basis_case(cells, modes, &step, |model| {
                    model.random_excitations = vec![excitation.clone()];
                });
                let workload =
                    StructuralRandomResponseWorkload::new(StructuralRandomResponseWorkloadInput {
                        model: case.model,
                        step_id: step.step_id,
                        backend: ComputeBackend::Cpu,
                        observation_execution: ObservationExecutionPolicy::scalable(),
                        modal_basis_transition: case.transition,
                        integration_policy: RandomResponseIntegrationPolicy {
                            minimum_cumulative_mass_ratio: 0.1,
                            ..random_response_portable::integration_policy()
                        },
                        maximum_intervals_per_task,
                    })
                    .unwrap();
                let prepared = prepare_structural_random_response(
                    &workload,
                    &case.mesh,
                    &case.state,
                    &case.constraints,
                )
                .unwrap();
                assert_eq!(prepared.scope().plan().interval_count(), 3);
                let tasks = (0..prepared.scope().task_ranges().len())
                    .map(|ordinal| {
                        let request = StructuralRandomResponseIntervalRequest::new(
                            &workload,
                            prepared.scope().clone(),
                            ordinal,
                        )
                        .unwrap();
                        let ceiling =
                            structural_random_response_interval_payload_bytes_upper_bound(&request)
                                .unwrap();
                        let task = execute_structural_random_response_intervals(
                            &workload, &prepared, &request,
                        )
                        .unwrap();
                        if ordinal == 0 {
                            interval.push(OutputSize::new(
                                ceiling,
                                task.canonical_bytes().unwrap().len(),
                            ));
                        }
                        task
                    })
                    .collect();
                let assembly =
                    StructuralRandomResponseAssemblyRequest::new(prepared.scope().clone(), tasks)
                        .unwrap();
                let ceiling =
                    structural_random_response_assembly_payload_bytes_upper_bound(&assembly)
                        .unwrap();
                let solved =
                    StructuralRandomResponseSolverResult::new(&workload, assembly).unwrap();
                result.push(OutputSize::new(
                    ceiling,
                    solved.canonical_bytes().unwrap().len(),
                ));
            }
            let label = |output| {
                format!("{output}, {maximum_intervals_per_task} intervals per task, {modes} modes")
            };
            assert_covers(&label("random interval"), &interval);
            assert_covers(&label("random result"), &result);
        }
    }
}

#[test]
fn harmonic_entry_and_recovery_ceilings_cover_real_encodings() {
    let [mut entries, mut fields] = [const { Vec::new() }; 2];
    for cells in CELLS {
        let mesh = rod_mesh(cells, false);
        let model = rod_model(&mesh, &[1.0]);
        let constraints =
            CanonicalStructuralConstraintPlan::compile_for_model(&model, Some(&mesh)).unwrap();
        let workload = StructuralFrequencyWorkload::new(StructuralFrequencyWorkloadInput {
            model,
            step_id: ProcedureStepId("rod_response".into()),
            backend: ComputeBackend::Cpu,
            observation_execution: ObservationExecutionPolicy::scalable(),
            plan: FrequencyResponsePlan::new(WAVE_SPEED / std::f64::consts::TAU, &[], &[]).unwrap(),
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
            prepared.scope,
            workload.plan().entries().unwrap()[0],
        )
        .unwrap();
        let entry = execute_structural_frequency_entry(&workload, &mesh, &request, None).unwrap();
        entries.push(OutputSize::new(
            structural_frequency_entry_payload_bytes_upper_bound(&request).unwrap(),
            entry.canonical_bytes().unwrap().len(),
        ));
        let topology =
            StructuralRecoveredFieldTopology::derive(workload.model(), Some(&mesh)).unwrap();
        let recovery = FieldRecoveryRequest::new(
            request.step(),
            FieldRecoverySource::StructuralFrequencyEntry(entry.identity()),
            crate::execution::FieldTopologyIdentity::Structural {
                topology: topology.identity,
            },
            crate::execution::FieldRecoveryPlan::resolve_structural(
                workload.procedure_step().unwrap(),
                topology,
                constraints.groups.len(),
            )
            .unwrap(),
        )
        .unwrap();
        let recovered =
            recover_structural_frequency_entry_fields(&workload, &mesh, &recovery, &entry).unwrap();
        let encoded = recovered
            .manifest()
            .unwrap()
            .canonical_bytes()
            .unwrap()
            .len()
            + recovered
                .fields()
                .iter()
                .flat_map(|field| canonical_field_partitions(field).unwrap())
                .map(|partition| partition.canonical_bytes().unwrap().len())
                .sum::<usize>();
        fields.push(OutputSize::new(
            structural_frequency_recovery_payload_bytes_upper_bound(&mesh, &constraints, &workload)
                .unwrap(),
            encoded,
        ));
    }
    assert_covers("harmonic entry", &entries);
    assert_covers("harmonic field recovery", &fields);
}

/// The buckling result's variable content is its mode list; the closed identity and solver
/// fields around it do not grow with the study.
#[test]
fn buckling_ceiling_grows_with_the_encoded_mode_list() {
    for modes in [1, 20] {
        let sizes = [30, 3_000, 30_000].map(|dofs| {
            let list = vec![
                StructuralBucklingMode {
                    load_factor: 1.5,
                    residual_norm: 1.0e-12,
                    backward_error: 1.0e-14,
                    rounding_bound: 1.0e-14,
                    dof_shape: vec![1.0 / 3.0; dofs],
                };
                modes
            ];
            let encoded = runmat_canonical_codec::encode_contract(
                b"output-size\0",
                "output-size",
                &list,
                runmat_canonical_codec::CanonicalLimits::platform_content(65_536, 32),
            )
            .unwrap();
            OutputSize::new(
                structural_buckling_result_payload_bytes_upper_bound(dofs, modes).unwrap(),
                encoded.len(),
            )
        });
        assert_covers(&format!("buckling result, {modes} modes"), &sizes);
    }
}

#[test]
fn nonlinear_block_ceiling_covers_real_encodings() {
    for accepted_block_limit in [1, 2] {
        let sizes = [1, 2, 3].map(|cells| {
            let (model, mesh, _) = fixture::prepare(cells, false);
            let workload = NonlinearSolidWorkload {
                model,
                controls: NonlinearSolveOptions {
                    increment_count: 2,
                    max_accepted_increments: 8,
                    tolerance: 1e-9,
                    linear_tolerance: 1e-12,
                    ..NonlinearSolveOptions::default()
                },
            };
            let request = NonlinearSolidBlockRequest {
                workload: workload.identity().unwrap(),
                topology: Digest::from_bytes(*mesh.canonical_digest.bytes()),
                block_ordinal: 0,
                first_output_ordinal: 1,
                accepted_block_limit,
                predecessor: None,
            };
            let ceiling =
                nonlinear_solid_block_payload_bytes_upper_bound(&workload, &mesh, &request)
                    .unwrap();
            let block = workload.execute_block(mesh, &request, None).unwrap();
            OutputSize::new(ceiling, block.canonical_bytes().unwrap().len())
        });
        assert_covers(
            &format!("nonlinear block, {accepted_block_limit} accepted increments"),
            &sizes,
        );
    }
}

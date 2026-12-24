//! Planned memory against the bytes the tasks really allocate.
use super::super::{output_bound_tests::modal_basis_case, *};
use super::*;
use crate::{
    execution::{
        CanonicalSemanticState, StructuralModalResponseSpectrumAssemblyRequest,
        StructuralModalResponseSpectrumDirectionRequest,
        StructuralModalResponseSpectrumSolverResult, StructuralModalResponseSpectrumWorkload,
        StructuralModalResponseSpectrumWorkloadInput, StructuralRandomResponseAssemblyRequest,
        StructuralRandomResponseIntervalRequest, StructuralRandomResponseSolverResult,
        StructuralRandomResponseWorkload, StructuralRandomResponseWorkloadInput,
    },
    pipeline::{
        structural_random_response::{
            execute_structural_random_response_intervals, prepare_structural_random_response,
        },
        structural_response_spectrum::{
            execute_structural_modal_response_spectrum_direction,
            prepare_structural_modal_response_spectrum,
            recover_structural_modal_response_spectrum_fields,
        },
    },
    results::observation::ObservationExecutionPolicy,
    solve::dynamics::RandomResponseIntegrationPolicy,
    tests::{random_response_portable, response_spectrum_portable},
    topology::measure_test_allocations as measured,
    ComputeBackend,
};
use runmat_analysis_core::{AccuracyTolerance, ProcedureStep};

const CELLS: [usize; 2] = [6, 10];
const MODES: [usize; 2] = [2, 12];

fn output(payload: u64) -> PreparedOutputResourceFacts {
    projected_canonical_output_resource_facts(payload).unwrap()
}

fn inputs() -> PreparedInputResourceFacts {
    PreparedInputResourceFacts {
        encoded_payload_bytes: ByteCount(1024),
        transport_closure_bytes: ByteCount(2048),
        decoded_resident_bytes_admission_budget: ByteCount(4096),
    }
}

fn output_set() -> PreparedOutputSetResourceFacts {
    PreparedOutputSetResourceFacts {
        encoded_bytes_upper_bound: ByteCount(4096),
    }
}

/// Planned bytes of a task apart from the worker itself and its inputs.
fn task_bytes(plan: &FeaResourcePlan) -> u64 {
    let breakdown = &plan.breakdown;
    plan.request.memory_bytes
        - breakdown.worker_overhead_bytes.0
        - breakdown.input_decoded_resident_bytes.0
        - breakdown.resource_plan_decoded_resident_bytes.0
        - breakdown.output_set_bytes.0
}

fn assert_covered(label: &str, planned: u64, allocated: usize) {
    let allocated = allocated as u64;
    assert!(
        allocated <= planned,
        "{label}: {allocated} bytes allocated, {planned} planned"
    );
}

/// The element batch is booked as memory, so disk scratch keeps only its fixed reservations.
fn assert_batch_is_not_scratch(plan: &FeaResourcePlan) {
    let batch_free = plan.breakdown.assembly_scratch_bytes.0;
    assert_eq!(
        batch_free,
        assembly_sizing::FIXED_ASSEMBLY_SCRATCH_BYTES_PER_WORKER
    );
}

/// An assembly task holds the prepared system while it builds its outputs, so its workspace alone
/// covers the system, and workspace and outputs together cover the preparation.
fn check_assembly(label: &str, plan: &FeaResourcePlan, live: usize, peak: usize, task: usize) {
    assert_covered(
        &format!("{label}, system beside the outputs"),
        plan.breakdown.workspace_bytes.0,
        live,
    );
    assert_covered(
        &format!("{label}, assembly preparation"),
        plan.breakdown.workspace_bytes.0 + plan.breakdown.phase_resident_bytes.0,
        peak,
    );
    assert_covered(&format!("{label}, assembly"), task_bytes(plan), task);
}

fn check_prepared_system(
    label: &str,
    facts: PreparedSystemResourceFacts,
    live: usize,
    peak: usize,
) {
    assert_covered(&format!("{label} retained"), facts.retained_bytes.0, live);
    assert_covered(
        &format!("{label} preparation"),
        facts.retained_bytes.0 + facts.preparation_bytes.0,
        peak,
    );
}

fn check_spectrum(cells: usize, modes: usize) {
    let mut spectrum = response_spectrum_portable::spectrum("shock", [1.0, 0.0, 0.0]);
    spectrum.truncation.minimum_cumulative_mass_ratio = 0.1;
    let mut step = ProcedureStep::structural_modal_response_spectrum(
        "spectrum",
        vec![spectrum.spectrum_id.clone()],
        "modes",
        "modal_basis",
    );
    step.accuracy.criteria[0].tolerance = AccuracyTolerance::Relative(0.9);
    let case = modal_basis_case(cells, modes, &step, |model| {
        model.response_spectra = vec![spectrum.clone()];
    });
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
    let prepare = |state: &CanonicalSemanticState| {
        prepare_structural_modal_response_spectrum(
            &workload,
            &case.mesh,
            state,
            &case.constraints,
            &[],
        )
        .unwrap()
    };
    let (prepared, live, peak) = measured(|| prepare(&case.state));
    let resources = prepared.resources();
    let label = format!("spectrum, {cells} cells, {modes} modes");
    check_prepared_system(&label, resources.prepared_system().unwrap(), live, peak);

    let request = StructuralModalResponseSpectrumDirectionRequest::new(
        &workload,
        prepared.scope().clone(),
        0,
    )
    .unwrap();
    let plan = resources
        .plan_for_direction(
            &request,
            inputs(),
            output(
                resources
                    .direction_payload_bytes_upper_bound(&request)
                    .unwrap(),
            ),
            output_set(),
            LocalExecutionPlan::serial(),
        )
        .unwrap();
    let (direction, _, task_peak) = measured(|| {
        let prepared = prepare(&case.state);
        let direction =
            execute_structural_modal_response_spectrum_direction(&workload, &prepared, &request)
                .unwrap();
        direction.canonical_bytes().unwrap();
        direction
    });
    assert_covered(&format!("{label}, direction"), task_bytes(&plan), task_peak);
    assert_batch_is_not_scratch(&plan);

    let assembly = StructuralModalResponseSpectrumAssemblyRequest::new(
        prepared.scope().clone(),
        vec![direction],
    )
    .unwrap();
    let profiles = crate::execution::structural_state_publication_profiles_encoding_profile(
        workload.model(),
        workload.procedure_step().unwrap(),
        &[crate::execution::SemanticStatePublicationSource::StructuralResponseEnvelope],
        prepared.scope().topology_digest(),
    )
    .unwrap()
    .encoded_bytes_upper_bound;
    let plan = resources
        .plan_for_assembly(
            &assembly,
            inputs(),
            PreparedStructuralResponseSpectrumAssemblyOutputs {
                result: output(
                    structural_modal_response_spectrum_assembly_payload_bytes_upper_bound(
                        &assembly,
                    )
                    .unwrap(),
                ),
                receipt: output(
                    structural_modal_response_spectrum_receipt_payload_bytes_upper_bound(),
                ),
                field_recovery: output(
                    resources
                        .field_recovery_payload_bytes_upper_bound()
                        .unwrap(),
                ),
                state_profiles: output(profiles),
            },
            output_set(),
            LocalExecutionPlan::serial(),
        )
        .unwrap();
    let (_, _, task_peak) = measured(|| {
        let prepared = prepare(&case.state);
        let result = StructuralModalResponseSpectrumSolverResult::new(&workload, assembly).unwrap();
        let payload = result.canonical_bytes().unwrap();
        let fields = recover_structural_modal_response_spectrum_fields(
            &workload,
            &prepared,
            result.numerical(),
        )
        .unwrap();
        (payload, fields.canonical_bytes().unwrap())
    });
    check_assembly(&label, &plan, live, peak, task_peak);
}

fn check_random_response(cells: usize, modes: usize) {
    let mut excitation = random_response_portable::random_excitation();
    // The band ends below the first mode, so the interval count is the same on every mesh.
    excitation.frequencies_hz = runmat_types::physical::Quantity::new(vec![1.0e-3, 0.01, 0.1, 1.0]);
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
    let workload = StructuralRandomResponseWorkload::new(StructuralRandomResponseWorkloadInput {
        model: case.model,
        step_id: step.step_id,
        backend: ComputeBackend::Cpu,
        observation_execution: ObservationExecutionPolicy::scalable(),
        modal_basis_transition: case.transition,
        integration_policy: RandomResponseIntegrationPolicy {
            minimum_cumulative_mass_ratio: 0.1,
            ..random_response_portable::integration_policy()
        },
        maximum_intervals_per_task: 3,
    })
    .unwrap();
    let prepare = || {
        prepare_structural_random_response(&workload, &case.mesh, &case.state, &case.constraints)
            .unwrap()
    };
    let (prepared, live, peak) = measured(prepare);
    let resources = prepared.resources();
    let label = format!("random response, {cells} cells, {modes} modes");
    check_prepared_system(&label, resources.prepared_system().unwrap(), live, peak);

    let request =
        StructuralRandomResponseIntervalRequest::new(&workload, prepared.scope().clone(), 0)
            .unwrap();
    let plan = resources
        .plan_for_intervals(
            &request,
            inputs(),
            output(
                structural_random_response_interval_payload_bytes_upper_bound(&request).unwrap(),
            ),
            output_set(),
            LocalExecutionPlan::serial(),
        )
        .unwrap();
    let (task, _, task_peak) = measured(|| {
        let prepared = prepare();
        let task =
            execute_structural_random_response_intervals(&workload, &prepared, &request).unwrap();
        task.canonical_bytes().unwrap();
        task
    });
    assert_covered(&format!("{label}, intervals"), task_bytes(&plan), task_peak);
    assert_batch_is_not_scratch(&plan);

    let assembly =
        StructuralRandomResponseAssemblyRequest::new(prepared.scope().clone(), vec![task]).unwrap();
    let profiles = crate::execution::structural_state_publication_profiles_encoding_profile(
        workload.model(),
        workload.procedure_step().unwrap(),
        &[crate::execution::SemanticStatePublicationSource::StructuralRandomStatistics],
        prepared.scope().topology_digest(),
    )
    .unwrap()
    .encoded_bytes_upper_bound;
    let plan = resources
        .plan_for_assembly(
            &assembly,
            inputs(),
            output(
                structural_random_response_assembly_payload_bytes_upper_bound(&assembly).unwrap(),
            ),
            output(structural_random_response_receipt_payload_bytes_upper_bound()),
            output(profiles),
            output_set(),
            LocalExecutionPlan::serial(),
        )
        .unwrap();
    let (_, _, task_peak) = measured(|| {
        let prepared = prepare();
        let result = StructuralRandomResponseSolverResult::new(&workload, assembly).unwrap();
        (prepared, result.canonical_bytes().unwrap())
    });
    check_assembly(&label, &plan, live, peak, task_peak);
}

#[test]
fn planned_memory_covers_response_spectrum_tasks() {
    for cells in CELLS {
        for modes in MODES {
            check_spectrum(cells, modes);
        }
    }
}

#[test]
fn planned_memory_covers_random_response_tasks() {
    for cells in CELLS {
        for modes in MODES {
            check_random_response(cells, modes);
        }
    }
}

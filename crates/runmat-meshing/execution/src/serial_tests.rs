use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::future::Future;
use std::task::{Context, Poll, Waker};

use crate::{
    build_task_submission, import_exact_geometry_input, prepare_exact_geometry_input,
    prepare_exact_geometry_objects, prepare_faceted_geometry_input,
    prepare_faceted_geometry_objects, prepare_result_publication, prepare_stage_objects,
    ArtifactAccess, MeshingExecutionContext, MeshingHostResponse, MeshingHostWorkload,
    MeshingTaskEffectPolicy,
};
use runmat_execution::identity::{AttemptId, WorkerId};
use runmat_execution::value::{ValuePayload, ValueRef};
use runmat_execution::{Digest, ExecutionScopeId, PoolId, ProgramEnvironment, ProgramRevision};
use runmat_execution_artifact::cache::{CacheExport, CacheImport};
use runmat_execution_artifact::object::ObjectInventoryLimits;
use runmat_execution_artifact::{ArtifactError, ArtifactResult, LogicalObject};
use runmat_execution_runner::backend::SerialBackend;
use runmat_execution_runner::port::BackendPort;
use runmat_execution_runner::{AttemptReport, AttemptRequest};
use runmat_geometry_core::{GeometryEvaluationControl, GeometryEvaluationErrorKind};
use runmat_meshing_core::{
    build_chunked_stage_payload, build_closed_stage_manifest, AlgorithmVersionSet,
    CancellationPolicy, CanonicalMeshingContract, CurveQualityTargets, ElementOrder,
    GeometryRevisionRef, GeometryTolerancePolicy, MeshingCancellationSignal,
    MeshingCapabilityRequirement, MeshingChunkMediaType, MeshingChunkPolicy, MeshingChunkStream,
    MeshingFailure, MeshingFailureCategory, MeshingInputKind, MeshingInputRef,
    MeshingManifestDisposition, MeshingPartitionDescriptor, MeshingPartitionKind,
    MeshingQualityTargets, MeshingRequest, MeshingSizeLimits, MeshingStageIdentity,
    MeshingStageKind, MeshingStageResultKind, MeshingWorkloadRequest, MeshingWorkloadResult,
    MetricCombinationRule, MetricFieldRequest, MetricTensor3, NeverCancelled, StableDigest,
    SurfaceQualityTargets, VolumeQualityTargets, MESHING_IDENTITY_SCHEMA_VERSION,
    MESHING_REQUEST_SCHEMA_VERSION, MESHING_WORKLOAD_SCHEMA_VERSION,
};

use super::{
    execute_serial_stage, CompletedMeshingStage, ExactCurveJoinKernel, ExactCurveStageKernel,
    ExactSurfacePartitionKernel, MeshingProgressSink, MeshingSerialExecutionError,
    MeshingStageCheckpoint, MeshingStageControl, MeshingStageInvocation, MeshingStageKernel,
    PreparedMeshingInput, ValidatedMeshingStageOutput,
};

mod chunk_admission;
mod partition_share;
mod reuse;
mod surface_restart;
mod volume;

#[derive(Default)]
struct MemoryStore {
    objects: HashMap<Digest, Vec<u8>>,
}

impl CacheImport for MemoryStore {
    fn read_verified_bounded_with_admission(
        &self,
        digest: Digest,
        maximum_bytes: u64,
        admit: &mut dyn FnMut(u64) -> ArtifactResult<()>,
    ) -> ArtifactResult<Option<Vec<u8>>> {
        if let Some(bytes) = self.objects.get(&digest) {
            if maximum_bytes == 0 || bytes.len() as u64 > maximum_bytes {
                return Err(runmat_execution_artifact::ArtifactError::Limit(
                    "test read exceeds admitted bound".into(),
                ));
            }
            admit(bytes.len() as u64)?;
            return Ok(Some(bytes.clone()));
        }
        Ok(None)
    }
    fn read_verified_bounded(
        &self,
        digest: Digest,
        maximum_bytes: u64,
    ) -> ArtifactResult<Option<Vec<u8>>> {
        if maximum_bytes == 0
            || self
                .objects
                .get(&digest)
                .is_some_and(|bytes| bytes.len() as u64 > maximum_bytes)
        {
            return Err(runmat_execution_artifact::ArtifactError::Limit(
                "test read exceeds admitted bound".into(),
            ));
        }
        Ok(self.objects.get(&digest).cloned())
    }
    fn read_verified(&self, digest: Digest) -> ArtifactResult<Option<Vec<u8>>> {
        Ok(self.objects.get(&digest).cloned())
    }
}

impl CacheExport for MemoryStore {
    fn write_verified(&mut self, object: &LogicalObject) -> ArtifactResult<()> {
        object.validate()?;
        if let Some(existing) = self.objects.get(&object.descriptor.digest) {
            if existing != &object.bytes {
                return Err(ArtifactError::Identity(
                    "test store content identity collision".into(),
                ));
            }
        } else {
            self.objects
                .insert(object.descriptor.digest, object.bytes.clone());
        }
        Ok(())
    }
}

#[derive(Default)]
struct Progress(Vec<runmat_meshing_core::MeshingProgress>);

impl MeshingProgressSink for Progress {
    fn record(&mut self, progress: &runmat_meshing_core::MeshingProgress) {
        self.0.push(progress.clone());
    }
}

struct SurfaceKernel;

impl MeshingStageKernel for SurfaceKernel {
    fn execute(
        &self,
        invocation: MeshingStageInvocation<'_, '_>,
    ) -> Result<ValidatedMeshingStageOutput, Box<MeshingFailure>> {
        assert_eq!(invocation.inputs.len(), 1);
        let mut counts = BTreeMap::new();
        counts.insert("faces_completed".into(), 1);
        invocation.control.checkpoint(MeshingStageCheckpoint {
            completed_work: 1,
            estimated_work: 3,
            peak_memory_bytes: 1024,
            search_work: 2,
            entity_counts: counts.clone(),
            ..MeshingStageCheckpoint::default()
        })?;
        invocation
            .control
            .geometry_evaluation_control()
            .consume_allocation_bytes(3 * 700)
            .map_err(|error| {
                crate::budget::failure(
                    invocation.host.workload.stage,
                    crate::geometry_failure::category(error.kind),
                    &error.reason,
                    None,
                )
            })?;
        Ok(ValidatedMeshingStageOutput {
            invariant_summary_digest: stable(90),
            streams: vec![MeshingChunkStream {
                media_type: MeshingChunkMediaType::SurfacePartitions,
                schema_version: 2,
                records: vec![vec![1; 700], vec![2; 700], vec![3; 700]],
            }],
            final_checkpoint: MeshingStageCheckpoint {
                completed_work: 3,
                estimated_work: 3,
                peak_memory_bytes: 2048,
                search_work: 3,
                entity_counts: counts,
                ..MeshingStageCheckpoint::default()
            },
        })
    }
}

struct ExactSurfaceKernel;

impl MeshingStageKernel for ExactSurfaceKernel {
    fn execute(
        &self,
        invocation: MeshingStageInvocation<'_, '_>,
    ) -> Result<ValidatedMeshingStageOutput, Box<MeshingFailure>> {
        assert!(invocation.inputs[0].exact_geometry().is_some());
        assert!(invocation.inputs[0].stage_artifact().is_none());
        SurfaceKernel.execute(invocation)
    }
}

struct FacetedSurfaceKernel;

impl MeshingStageKernel for FacetedSurfaceKernel {
    fn execute(
        &self,
        invocation: MeshingStageInvocation<'_, '_>,
    ) -> Result<ValidatedMeshingStageOutput, Box<MeshingFailure>> {
        assert!(invocation.inputs[0].faceted_geometry().is_some());
        assert!(invocation.inputs[0].exact_geometry().is_none());
        assert!(invocation.inputs[0].stage_artifact().is_none());
        SurfaceKernel.execute(invocation)
    }
}

struct SearchBudgetKernel;

impl MeshingStageKernel for SearchBudgetKernel {
    fn execute(
        &self,
        invocation: MeshingStageInvocation<'_, '_>,
    ) -> Result<ValidatedMeshingStageOutput, Box<MeshingFailure>> {
        invocation.control.checkpoint(MeshingStageCheckpoint {
            completed_work: 1,
            estimated_work: 1,
            search_work: 101,
            ..MeshingStageCheckpoint::default()
        })?;
        unreachable!("the hard search-work budget must fail before stage output")
    }
}

#[derive(Default)]
struct Cancelled;

impl MeshingCancellationSignal for Cancelled {
    fn is_cancelled(&self) -> bool {
        true
    }
}

#[test]
fn serial_stage_imports_executes_and_externalizes_a_validated_closure() {
    let mut fixture = Fixture::new();
    let mut progress = Progress::default();
    let completed = execute_serial_stage(
        &fixture.program,
        &mut fixture.store,
        &SurfaceKernel,
        &NeverCancelled,
        &mut progress,
        chunk_policy(1024),
        ObjectInventoryLimits::default(),
    )
    .unwrap();

    let success = completed.attempt_success();
    assert_eq!(
        success.result_objects().len(),
        completed.publication().result_objects().len() + 1
    );
    assert_eq!(
        crate::import_stage_evidence_observation(
            &fixture.store,
            &fixture.host,
            success.result_objects(),
            ObjectInventoryLimits::default(),
        )
        .unwrap(),
        *completed.stage_evidence()
    );

    completed
        .workload_result()
        .validate_against(&fixture.host.workload)
        .unwrap();
    let response = MeshingHostResponse::completed(&fixture.host, &completed).unwrap();
    let encoded = response.canonical_encode().unwrap();
    let decoded = MeshingHostResponse::canonical_decode(&encoded).unwrap();
    decoded.validate_against(&fixture.host).unwrap();
    assert_eq!(decoded.attempt_success(), Some(completed.attempt_success()));
    decoded
        .program_response()
        .validate_against(&fixture.program)
        .unwrap();
    assert_eq!(
        completed
            .publication()
            .stage_objects()
            .manifest
            .chunks
            .len(),
        3
    );
    assert!(completed
        .publication()
        .stage_objects()
        .objects
        .iter()
        .all(|object| fixture
            .store
            .objects
            .contains_key(&object.descriptor.digest)));
    assert_eq!(progress.0.len(), 3);
    assert!(progress
        .0
        .windows(2)
        .all(|pair| pair[1].validate_after(&pair[0]).is_ok()));
}

#[test]
fn externalized_stage_evidence_rejects_missing_and_poisoned_objects() {
    let mut fixture = Fixture::new();
    let completed = execute_serial_stage(
        &fixture.program,
        &mut fixture.store,
        &SurfaceKernel,
        &NeverCancelled,
        &mut Progress::default(),
        chunk_policy(1024),
        ObjectInventoryLimits::default(),
    )
    .unwrap();
    let without_evidence = completed
        .attempt_success()
        .result_objects()
        .iter()
        .filter(|reference| reference.media_type != crate::STAGE_EVIDENCE_MEDIA_TYPE)
        .cloned()
        .collect::<Vec<_>>();
    assert!(crate::import_stage_evidence_observation(
        &fixture.store,
        &fixture.host,
        &without_evidence,
        ObjectInventoryLimits::default(),
    )
    .unwrap_err()
    .to_string()
    .contains("exactly one"));

    let success = completed.attempt_success();
    let evidence = success
        .result_objects()
        .iter()
        .find(|reference| reference.media_type == crate::STAGE_EVIDENCE_MEDIA_TYPE)
        .unwrap();
    fixture
        .store
        .objects
        .insert(evidence.logical_digest, b"poisoned".to_vec());
    assert!(crate::import_stage_evidence_observation(
        &fixture.store,
        &fixture.host,
        success.result_objects(),
        ObjectInventoryLimits::default(),
    )
    .unwrap_err()
    .to_string()
    .contains("wrong digest"));

    let stage_object_count = completed.publication().result_objects().len();
    let mut bounded = Fixture::new();
    let limits = ObjectInventoryLimits {
        max_objects: stage_object_count,
        ..ObjectInventoryLimits::default()
    };
    assert!(execute_serial_stage(
        &bounded.program,
        &mut bounded.store,
        &SurfaceKernel,
        &NeverCancelled,
        &mut Progress::default(),
        chunk_policy(1024),
        limits,
    )
    .unwrap_err()
    .to_string()
    .contains("count or uniqueness"));
}

#[test]
fn serial_stage_imports_and_revalidates_authoritative_exact_geometry() {
    let mut fixture = Fixture::with_exact_geometry();
    execute_serial_stage(
        &fixture.program,
        &mut fixture.store,
        &ExactSurfaceKernel,
        &NeverCancelled,
        &mut Progress::default(),
        chunk_policy(1024),
        ObjectInventoryLimits::default(),
    )
    .unwrap();
}

#[test]
fn serial_curve_partition_executes_and_publishes_the_authoritative_batch() {
    let mut fixture = Fixture::with_exact_curve_partition();
    let completed = execute_serial_stage(
        &fixture.program,
        &mut fixture.store,
        &ExactCurveStageKernel::default(),
        &NeverCancelled,
        &mut Progress::default(),
        chunk_policy(65_536),
        ObjectInventoryLimits::default(),
    )
    .unwrap();
    let manifest = &completed.publication().stage_objects().manifest;
    assert_eq!(
        completed.workload_result(),
        &MeshingWorkloadResult::Validated {
            stage_manifest_digest: StableDigest::from_bytes(
                *completed
                    .publication()
                    .root_output()
                    .logical_digest()
                    .unwrap()
                    .bytes()
            ),
        }
    );
    assert_eq!(manifest.result_kind, MeshingStageResultKind::Partition);
    assert_eq!(manifest.chunks.len(), 1);
    assert_eq!(
        manifest.chunks[0].media_type,
        MeshingChunkMediaType::CurvePartitions
    );
    assert_eq!(
        manifest.chunks[0].schema_version,
        runmat_meshing_curve::SHARED_CURVE_BATCH_SCHEMA_VERSION
    );
    completed
        .publication()
        .stage_objects()
        .revalidate(ObjectInventoryLimits::default())
        .unwrap();
}

#[test]
fn serial_curve_join_reloads_partitions_and_publishes_the_global_curve_mesh() {
    let (fixture, host, exact_root, joined) = execute_curve_pipeline();
    let stage_objects = joined.publication().stage_objects();
    assert_eq!(
        stage_objects.result_identity.result_kind,
        MeshingStageResultKind::DeterministicJoin
    );
    let streams = stage_objects.decoded_streams().unwrap();
    assert_eq!(streams.len(), 1);
    assert_eq!(streams[0].media_type, MeshingChunkMediaType::CurveMesh);
    assert_eq!(streams[0].records.len(), 1);

    let exact = import_exact_geometry_input(
        &fixture.store,
        host.geometry_document.clone().unwrap(),
        &exact_root,
        host.artifact_access.clone(),
        ObjectInventoryLimits::default(),
    )
    .unwrap();
    let mesh = runmat_meshing_curve::decode_shared_curve_mesh(
        &streams[0].records[0],
        &exact.geometry_objects().topology,
    )
    .unwrap();
    assert_eq!(mesh.edges.len(), 1);
}

#[test]
fn serial_surface_partition_consumes_the_global_curve_artifact() {
    let (fixture, host, exact_root, joined, completed, partition) = execute_surface_pipeline();
    let exact = import_exact_geometry_input(
        &fixture.store,
        host.geometry_document.clone().unwrap(),
        &exact_root,
        host.artifact_access.clone(),
        ObjectInventoryLimits::default(),
    )
    .unwrap();
    let streams = completed
        .publication()
        .stage_objects()
        .decoded_streams()
        .unwrap();
    assert_eq!(streams.len(), 1);
    assert_eq!(
        streams[0].media_type,
        MeshingChunkMediaType::SurfacePartitions
    );
    assert_eq!(
        streams[0].records.len(),
        2,
        "one explicit header and one original face"
    );
    assert_eq!(
        streams[0].schema_version,
        runmat_meshing_surface::EXACT_FACE_PARTITION_RECORD_SET_SCHEMA_VERSION
    );
    let curve_streams = joined
        .publication()
        .stage_objects()
        .decoded_streams()
        .unwrap();
    let curves = runmat_meshing_curve::decode_shared_curve_mesh(
        &curve_streams[0].records[0],
        &exact.geometry_objects().topology,
    )
    .unwrap();
    let result = runmat_meshing_surface::decode_exact_face_partition_records(
        &streams[0].records,
        &exact.geometry_objects().topology,
        &curves,
    )
    .unwrap();
    assert!(
        runmat_meshing_surface::decode_exact_face_partition_records(
            &streams[0].records[..1],
            &exact.geometry_objects().topology,
            &curves
        )
        .is_err(),
        "missing original face must reject before any complete-partition claim"
    );
    let mut duplicated = streams[0].records.clone();
    duplicated.push(streams[0].records[1].clone());
    assert!(
        runmat_meshing_surface::decode_exact_face_partition_records(
            &duplicated,
            &exact.geometry_objects().topology,
            &curves
        )
        .is_err(),
        "extra face record cannot enter the declared partition"
    );
    let admitted = crate::geometry_control::tests::bounded_control(512 * 1024 * 1024);
    {
        let scope = runmat_geometry_core::GeometryAllocationScope::new(&admitted);
        let decoded = runmat_meshing_surface::decode_exact_face_partition_records_admitted(
            &streams[0].records,
            &exact.geometry_objects().topology,
            &curves,
            &runmat_meshing_core::NeverCancelled,
            &scope,
        )
        .unwrap();
        assert_eq!(decoded, result);
        let retained = decoded.retained_storage_bytes(&scope).unwrap();
        let owned = scope.transfer_reservation(retained).unwrap();
        drop(scope);
        assert_eq!(
            admitted.usage().live_allocation_bytes,
            retained,
            "cold original faces stay charged after wire and DTO scope release"
        );
        drop(decoded);
        drop(owned);
    }
    assert_eq!(admitted.usage().live_allocation_bytes, 0);
    let denied = crate::geometry_control::tests::bounded_control(1);
    {
        let scope = runmat_geometry_core::GeometryAllocationScope::new(&denied);
        assert!(
            runmat_meshing_surface::decode_exact_face_partition_records_admitted(
                &streams[0].records,
                &exact.geometry_objects().topology,
                &curves,
                &runmat_meshing_core::NeverCancelled,
                &scope
            )
            .is_err()
        );
    }
    assert_eq!(denied.usage().live_allocation_bytes, 0);
    assert_eq!(result.partition, partition);
}

fn execute_surface_pipeline() -> (
    Fixture,
    MeshingHostWorkload,
    ValueRef,
    CompletedMeshingStage,
    CompletedMeshingStage,
    MeshingPartitionDescriptor,
) {
    execute_surface_pipeline_with(&ExactSurfacePartitionKernel::default())
}

fn execute_surface_pipeline_with(
    kernel: &dyn MeshingStageKernel,
) -> (
    Fixture,
    MeshingHostWorkload,
    ValueRef,
    CompletedMeshingStage,
    CompletedMeshingStage,
    MeshingPartitionDescriptor,
) {
    execute_surface_pipeline_with_fixture(kernel, Fixture::with_exact_curve_partition())
}

fn execute_surface_pipeline_with_fixture(
    kernel: &dyn MeshingStageKernel,
    fixture: Fixture,
) -> (
    Fixture,
    MeshingHostWorkload,
    ValueRef,
    CompletedMeshingStage,
    CompletedMeshingStage,
    MeshingPartitionDescriptor,
) {
    let (mut fixture, curve_host, exact_root, joined) = execute_curve_pipeline_from(fixture);
    let curve_root = root(joined.publication().root_output());
    let exact = import_exact_geometry_input(
        &fixture.store,
        curve_host.geometry_document.clone().unwrap(),
        &exact_root,
        curve_host.artifact_access.clone(),
        ObjectInventoryLimits::default(),
    )
    .unwrap();
    let planner =
        crate::ExactMeshingDagPlanner::from_exact_host(&curve_host, exact_root.clone()).unwrap();
    let pass = planner
        .begin_surface_pass(&exact.geometry_objects().topology, curve_root, 32)
        .unwrap();
    let stage = &pass.partitions()[0];
    let partition = stage.host().workload.partition.clone();
    let host = stage.host().clone();
    let program = stage_program(stage, &mut fixture.store);
    let completed = execute_serial_stage(
        &program,
        &mut fixture.store,
        kernel,
        &NeverCancelled,
        &mut Progress::default(),
        chunk_policy(1_000_000),
        ObjectInventoryLimits::default(),
    )
    .unwrap();
    (fixture, host, exact_root, joined, completed, partition)
}

fn execute_curve_pipeline() -> (
    Fixture,
    MeshingHostWorkload,
    ValueRef,
    CompletedMeshingStage,
) {
    execute_curve_pipeline_from(Fixture::with_exact_curve_partition())
}

fn execute_curve_pipeline_from(
    mut fixture: Fixture,
) -> (
    Fixture,
    MeshingHostWorkload,
    ValueRef,
    CompletedMeshingStage,
) {
    let exact_root = root(&fixture.program.arguments[1]);
    let exact = import_exact_geometry_input(
        &fixture.store,
        fixture.host.geometry_document.clone().unwrap(),
        &exact_root,
        fixture.host.artifact_access.clone(),
        ObjectInventoryLimits::default(),
    )
    .unwrap();
    let planner =
        crate::ExactMeshingDagPlanner::from_exact_host(&fixture.host, exact_root.clone()).unwrap();
    let pass = planner
        .initial_curve_pass(&exact.geometry_objects().topology, 32)
        .unwrap();
    let mut partition_roots = Vec::with_capacity(pass.partitions().len());
    for stage in pass.partitions() {
        let program = stage_program(stage, &mut fixture.store);
        let partition = execute_serial_stage(
            &program,
            &mut fixture.store,
            &ExactCurveStageKernel::default(),
            &NeverCancelled,
            &mut Progress::default(),
            chunk_policy(65_536),
            ObjectInventoryLimits::default(),
        )
        .unwrap();
        partition_roots.push(root(partition.publication().root_output()));
    }
    let join = planner.curve_join(&pass, partition_roots).unwrap();
    let host = join.host().clone();
    let program = stage_program(&join, &mut fixture.store);
    let joined = execute_serial_stage(
        &program,
        &mut fixture.store,
        &ExactCurveJoinKernel::default(),
        &NeverCancelled,
        &mut Progress::default(),
        chunk_policy(65_536),
        ObjectInventoryLimits::default(),
    )
    .unwrap();
    (fixture, host, exact_root, joined)
}

#[test]
fn serial_stage_imports_and_revalidates_authoritative_faceted_geometry() {
    let mut fixture = Fixture::with_faceted_geometry();
    execute_serial_stage(
        &fixture.program,
        &mut fixture.store,
        &FacetedSurfaceKernel,
        &NeverCancelled,
        &mut Progress::default(),
        chunk_policy(1024),
        ObjectInventoryLimits::default(),
    )
    .unwrap();
}

#[test]
fn serial_stage_content_identity_is_independent_of_legal_chunk_size() {
    let mut fine = Fixture::new();
    let mut coarse = Fixture::new();
    let fine = execute_serial_stage(
        &fine.program,
        &mut fine.store,
        &SurfaceKernel,
        &NeverCancelled,
        &mut Progress::default(),
        chunk_policy(1024),
        ObjectInventoryLimits::default(),
    )
    .unwrap();
    let coarse = execute_serial_stage(
        &coarse.program,
        &mut coarse.store,
        &SurfaceKernel,
        &NeverCancelled,
        &mut Progress::default(),
        chunk_policy(4096),
        ObjectInventoryLimits::default(),
    )
    .unwrap();

    assert_eq!(
        fine.publication()
            .stage_objects()
            .result_identity
            .logical_content_digest,
        coarse
            .publication()
            .stage_objects()
            .result_identity
            .logical_content_digest
    );
    assert_ne!(
        fine.publication().stage_objects().root.digest,
        coarse.publication().stage_objects().root.digest
    );
}

#[test]
fn ordinary_serial_backend_carries_the_complete_fenced_stage_publication() {
    let mut fixture = Fixture::new();
    let completed = execute_serial_stage(
        &fixture.program,
        &mut fixture.store,
        &SurfaceKernel,
        &NeverCancelled,
        &mut Progress::default(),
        chunk_policy(1024),
        ObjectInventoryLimits::default(),
    )
    .unwrap();
    let expected = completed.attempt_success();
    let scope_id = ExecutionScopeId::derive(&[b"serial-stage-scope"]);
    let pool_id = PoolId::derive(&[b"serial-stage-pool"]);
    let submission = build_task_submission(
        &fixture.host,
        &fixture.program,
        BTreeSet::new(),
        &MeshingExecutionContext {
            scope_id,
            pool_id,
            permitted_trust_tiers: BTreeSet::from([
                runmat_execution::security::ExecutionTrustTier::CustomerTrusted,
            ]),
            artifact_access: fixture.host.artifact_access.clone(),
            cpu_millicores: 1000,
            maximum_egress_bytes: 0,
            maximum_relay_bytes: 0,
            deadline_unix_millis: None,
            priority: 0,
        },
        MeshingTaskEffectPolicy::UnknownEffect,
    )
    .unwrap();
    let attempt = AttemptRequest {
        id: AttemptId::derive(&[b"serial-stage-attempt"]),
        task_id: submission.request.id,
        scope_id,
        worker_id: WorkerId::derive(&[b"serial-stage-worker"]),
        ordinal: 1,
        driver_fence: 7,
        resource_assignment: Default::default(),
        task: submission.request,
    };
    let mut backend = SerialBackend::new(move |_: &AttemptRequest| {
        Ok(AttemptReport::Succeeded {
            result: expected.clone(),
        })
    });
    let mut future = backend.launch(attempt);
    let waker = Waker::noop();
    let mut context = Context::from_waker(waker);
    let Poll::Ready(report) = Future::poll(future.as_mut(), &mut context) else {
        panic!("serial backend unexpectedly suspended")
    };
    let report = report.unwrap();
    assert!(matches!(
        report.report,
        AttemptReport::Succeeded { result } if result == completed.attempt_success()
    ));
}

// witness: FEA-MESH-EXECUTION-001/budgets_and_cancellation @
//   shared_infrastructure/canonical_mixed_topology/numerical_kernel; coverage: partial;
//   boundary: A serial stage reports typed cancellation and search-budget failures.
#[test]
fn serial_stage_reports_typed_cancellation_and_search_budget_failures() {
    let mut cancelled = Fixture::new();
    let error = execute_serial_stage(
        &cancelled.program,
        &mut cancelled.store,
        &SurfaceKernel,
        &Cancelled,
        &mut Progress::default(),
        chunk_policy(1024),
        ObjectInventoryLimits::default(),
    )
    .unwrap_err();
    error
        .workload_result()
        .unwrap()
        .validate_against(&cancelled.host.workload)
        .unwrap();
    let response = MeshingHostResponse::failed(&cancelled.host, &error)
        .unwrap()
        .unwrap();
    response.validate_against(&cancelled.host).unwrap();
    let runmat_execution_artifact::ProgramExecutionResponse::Failure { message } =
        response.program_response()
    else {
        panic!("failed meshing response must use the program failure channel")
    };
    let transported = MeshingHostResponse::failure_from_program_message(&message)
        .expect("program failure must retain its canonical meshing failure");
    assert_eq!(transported, *stage_failure(&error));
    assert_eq!(
        stage_failure(&error).category,
        MeshingFailureCategory::Cancelled
    );

    let mut bounded = Fixture::new();
    let error = execute_serial_stage(
        &bounded.program,
        &mut bounded.store,
        &SearchBudgetKernel,
        &NeverCancelled,
        &mut Progress::default(),
        chunk_policy(1024),
        ObjectInventoryLimits::default(),
    )
    .unwrap_err();
    assert_eq!(
        stage_failure(&error).category,
        MeshingFailureCategory::SearchWorkBudgetExceeded
    );
}

#[test]
fn host_response_rejects_missing_roots_and_wrong_authority() {
    let mut fixture = Fixture::new();
    let completed = execute_serial_stage(
        &fixture.program,
        &mut fixture.store,
        &SurfaceKernel,
        &NeverCancelled,
        &mut Progress::default(),
        chunk_policy(1024),
        ObjectInventoryLimits::default(),
    )
    .unwrap();
    let response = MeshingHostResponse::completed(&fixture.host, &completed).unwrap();
    let MeshingHostResponse::Validated {
        schema_version,
        stage_manifest_digest,
        stage_evidence,
        mut root,
        mut result_objects,
    } = response
    else {
        panic!("successful stage returned a failure response")
    };
    result_objects.retain(|object| object != root.as_ref());
    let missing = MeshingHostResponse::Validated {
        schema_version,
        stage_manifest_digest,
        stage_evidence: stage_evidence.clone(),
        root: root.clone(),
        result_objects,
    };
    assert!(missing.validate_against(&fixture.host).is_err());

    let mut mismatched_evidence = (*stage_evidence).clone();
    mismatched_evidence.stage_result_digest = StableDigest::from_bytes([77; 32]);
    let mismatched = MeshingHostResponse::Validated {
        schema_version,
        stage_manifest_digest,
        stage_evidence: Box::new(mismatched_evidence),
        root: root.clone(),
        result_objects: completed.publication().result_objects().to_vec(),
    };
    assert!(mismatched.validate_against(&fixture.host).is_err());

    root.authorization_scope = "another-run".into();
    let wrong_authority = MeshingHostResponse::Validated {
        schema_version,
        stage_manifest_digest,
        stage_evidence,
        root,
        result_objects: completed.publication().result_objects().to_vec(),
    };
    assert!(wrong_authority.validate_against(&fixture.host).is_err());
}

#[test]
fn stage_control_enforces_every_algorithm_local_resource_counter() {
    let cases = [
        (
            MeshingFailureCategory::NodeBudgetExceeded,
            MeshingStageCheckpoint {
                node_count: 101,
                ..checkpoint()
            },
        ),
        (
            MeshingFailureCategory::ElementBudgetExceeded,
            MeshingStageCheckpoint {
                element_count: 101,
                ..checkpoint()
            },
        ),
        (
            MeshingFailureCategory::MemoryBudgetExceeded,
            MeshingStageCheckpoint {
                peak_memory_bytes: 4_000_001,
                ..checkpoint()
            },
        ),
        (
            MeshingFailureCategory::ScratchBudgetExceeded,
            MeshingStageCheckpoint {
                peak_scratch_bytes: 4_000_001,
                ..checkpoint()
            },
        ),
        (
            MeshingFailureCategory::SearchWorkBudgetExceeded,
            MeshingStageCheckpoint {
                search_work: 101,
                ..checkpoint()
            },
        ),
        (
            MeshingFailureCategory::RecursionBudgetExceeded,
            MeshingStageCheckpoint {
                recursion_depth: 33,
                ..checkpoint()
            },
        ),
        (
            MeshingFailureCategory::IterationBudgetExceeded,
            MeshingStageCheckpoint {
                iterations: 101,
                ..checkpoint()
            },
        ),
    ];
    for (expected, checkpoint) in cases {
        let failure = checkpoint_failure(checkpoint);
        assert_eq!(failure.category, expected);
        let encoded = failure.canonical_encode().unwrap();
        assert_eq!(
            MeshingFailure::canonical_decode(&encoded).unwrap(),
            *failure
        );
    }
}

#[test]
fn exact_geometry_control_projects_cancellation_and_hard_counters() {
    let mut ceilings = ceilings();
    let bounded = request();
    ceilings.maximum_iterations = 2;
    ceilings.maximum_search_work = 3;
    ceilings.maximum_memory_bytes = 4;
    let mut progress = Progress::default();
    let stage = MeshingStageControl::new(
        MeshingStageKind::CurveMesh,
        0,
        &bounded,
        ceilings,
        &NeverCancelled,
        &mut progress,
    )
    .unwrap();
    let geometry = stage.geometry_evaluation_control();
    geometry.checkpoint().unwrap();
    geometry.consume_iterations(2).unwrap();
    geometry.consume_search_work(3).unwrap();
    geometry.consume_allocation_bytes(4).unwrap();
    assert_eq!(geometry.usage().iterations, 2);
    assert_eq!(geometry.usage().search_work, 3);
    assert_eq!(geometry.usage().allocation_bytes, 4);
    assert_eq!(
        geometry.consume_iterations(1).unwrap_err().kind,
        GeometryEvaluationErrorKind::IterationBudgetExceeded
    );
    assert_eq!(
        geometry.consume_search_work(1).unwrap_err().kind,
        GeometryEvaluationErrorKind::SearchWorkBudgetExceeded
    );
    assert_eq!(
        geometry.consume_allocation_bytes(1).unwrap_err().kind,
        GeometryEvaluationErrorKind::AllocationBudgetExceeded
    );

    let mut cancelled_progress = Progress::default();
    let cancelled_stage = MeshingStageControl::new(
        MeshingStageKind::CurveMesh,
        0,
        &bounded,
        ceilings,
        &Cancelled,
        &mut cancelled_progress,
    )
    .unwrap();
    assert_eq!(
        cancelled_stage
            .geometry_evaluation_control()
            .checkpoint()
            .unwrap_err()
            .kind,
        GeometryEvaluationErrorKind::Cancelled
    );
}

#[test]
fn exact_geometry_checkpoints_renew_the_enclosing_stage_deadline() {
    let ceilings = ceilings();
    let mut bounded = request();
    bounded.cancellation.maximum_checkpoint_latency_ms = 1_000;
    let mut progress = Progress::default();
    let mut stage = MeshingStageControl::new(
        MeshingStageKind::SurfaceMesh,
        0,
        &bounded,
        ceilings,
        &NeverCancelled,
        &mut progress,
    )
    .unwrap();
    stage.checkpoint(MeshingStageCheckpoint::default()).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(600));
    stage.geometry_evaluation_control().checkpoint().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(600));
    assert!(!stage.geometry_evaluation_control().is_cancelled());
    std::thread::sleep(std::time::Duration::from_millis(600));
    stage.guard().unwrap();
}

#[test]
fn exact_geometry_checkpoints_publish_search_work_to_the_enclosing_stage() {
    let ceilings = ceilings();
    let mut bounded = request();
    bounded.cancellation.maximum_work_units_between_checks = 2;
    let mut progress = Progress::default();
    let mut stage = MeshingStageControl::new(
        MeshingStageKind::SurfaceMesh,
        0,
        &bounded,
        ceilings,
        &NeverCancelled,
        &mut progress,
    )
    .unwrap();
    stage.checkpoint(MeshingStageCheckpoint::default()).unwrap();
    {
        let geometry = stage.geometry_evaluation_control();
        geometry.consume_search_work(2).unwrap();
        geometry.checkpoint().unwrap();
        geometry.consume_search_work(2).unwrap();
        assert!(!geometry.is_cancelled());
    }
    stage
        .checkpoint(MeshingStageCheckpoint {
            search_work: 4,
            ..MeshingStageCheckpoint::default()
        })
        .unwrap();
}

#[test]
fn stage_control_enforces_wall_time_and_serialization_enforces_artifact_bytes() {
    let mut ceilings = ceilings();
    let timed = request();
    ceilings.maximum_wall_time_ms = 1;
    let mut progress = Progress::default();
    let mut control = MeshingStageControl::new(
        MeshingStageKind::SurfaceMesh,
        0,
        &timed,
        ceilings,
        &NeverCancelled,
        &mut progress,
    )
    .unwrap();
    control
        .checkpoint(MeshingStageCheckpoint::default())
        .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(2));
    assert_eq!(
        control.guard().unwrap_err().category,
        MeshingFailureCategory::TimeBudgetExceeded
    );

    let bounded = request();
    ceilings.maximum_artifact_bytes = 3000;
    let mut fixture = Fixture::with_request_and_ceilings(bounded, ceilings);
    let error = execute_serial_stage(
        &fixture.program,
        &mut fixture.store,
        &SurfaceKernel,
        &NeverCancelled,
        &mut Progress::default(),
        chunk_policy(1024),
        ObjectInventoryLimits::default(),
    )
    .unwrap_err();
    assert_eq!(
        stage_failure(&error).category,
        MeshingFailureCategory::ArtifactBudgetExceeded
    );
}

#[test]
fn serial_stage_rehashes_every_input_before_invoking_the_kernel() {
    let mut fixture = Fixture::new();
    let ValuePayload::Object(root) = &fixture.program.arguments[1] else {
        panic!("fixture input is not externalized")
    };
    fixture
        .store
        .objects
        .insert(root.logical_digest, b"poisoned".to_vec());
    let error = execute_serial_stage(
        &fixture.program,
        &mut fixture.store,
        &SurfaceKernel,
        &NeverCancelled,
        &mut Progress::default(),
        chunk_policy(1024),
        ObjectInventoryLimits::default(),
    )
    .unwrap_err();
    assert!(matches!(error, MeshingSerialExecutionError::Bridge(_)));
    assert!(error.to_string().contains("wrong digest"));
}

struct Fixture {
    host: MeshingHostWorkload,
    program: runmat_execution_artifact::ProgramExecutionRequest,
    store: MemoryStore,
}

impl Fixture {
    fn new() -> Self {
        Self::with_request(request())
    }

    fn with_request(request: MeshingRequest) -> Self {
        Self::with_request_and_ceilings(request, ceilings())
    }

    fn with_request_and_ceilings(
        request: MeshingRequest,
        ceilings: runmat_meshing_core::MeshingExecutionCeilings,
    ) -> Self {
        let access = ArtifactAccess {
            authorization_scope: "serial-meshing-run".into(),
            encryption_context: Digest::sha256(b"serial-meshing-encryption-context"),
        };
        let input = input_publication(access.clone());
        let root = root(input.root_output());
        let mut store = MemoryStore::default();
        for object in &input.stage_objects().objects {
            store.write_verified(object).unwrap();
        }
        let root_digest = StableDigest::from_bytes(*root.logical_digest.bytes());
        let identity = MeshingStageIdentity {
            schema_version: MESHING_IDENTITY_SCHEMA_VERSION,
            stage: MeshingStageKind::SurfaceMesh,
            geometry: GeometryRevisionRef {
                source_unit_evidence:
                    runmat_geometry_core::physical::LengthUnitEvidence::explicit_fallback(
                        runmat_geometry_core::LengthUnit::Meter,
                        "canonical solver fixture",
                    ),
                source_digest: stable(1),
                geometry_revision: 2,
                persistent_mapping_version: 1,
            },
            resolved_request_digest: request.canonical_digest().unwrap(),
            tolerance_policy_digest: request.tolerance.canonical_digest().unwrap(),
            metric_policy_digest: request.metric.canonical_digest().unwrap(),
            algorithm_set_digest: request.algorithms.canonical_digest().unwrap(),
            deterministic_seed: request.deterministic_seed,
            prerequisites: vec![stage_input(root_digest)],
            capability_cohort: Some("native-cohort-v1".into()),
        };
        let workload = MeshingWorkloadRequest {
            schema_version: MESHING_WORKLOAD_SCHEMA_VERSION,
            stage: MeshingStageKind::SurfaceMesh,
            stage_identity_digest: identity.canonical_digest().unwrap(),
            partition: MeshingPartitionDescriptor {
                kind: MeshingPartitionKind::WholeStage,
                partition_index: 0,
                partition_count: 1,
                entity_range: None,
            },
            inputs: vec![stage_input(root_digest)],
            required_capabilities: vec![
                MeshingCapabilityRequirement::HostWorkload {
                    abi: "host-v2".into(),
                },
                MeshingCapabilityRequirement::MeshingAlgorithm {
                    version: "surface/v2".into(),
                },
                MeshingCapabilityRequirement::ElementOrder {
                    order: ElementOrder::Tet4,
                },
                MeshingCapabilityRequirement::DeterministicPlatformCohort {
                    cohort: "native-cohort-v1".into(),
                },
            ],
        };
        let host =
            MeshingHostWorkload::new(workload, identity, request, ceilings, access, None).unwrap();
        let program = host_program(&host, std::slice::from_ref(&root), &mut store);
        Self {
            host,
            program,
            store,
        }
    }

    fn with_exact_geometry() -> Self {
        Self::with_exact_geometry_stage(MeshingStageKind::SurfaceMesh)
    }

    fn with_exact_curve_partition() -> Self {
        Self::with_exact_geometry_stage(MeshingStageKind::CurveMesh)
    }

    fn with_exact_tetrahedron_curve_partition() -> Self {
        Self::with_exact_tetrahedron_curve_partition_order(ElementOrder::Tet4)
    }

    fn with_exact_tetrahedron_curve_partition_order(element_order: ElementOrder) -> Self {
        Self::with_exact_geometry_fixture_order(
            MeshingStageKind::CurveMesh,
            runmat_geometry_fixtures::exact_tetrahedron(),
            false,
            true,
            element_order,
        )
    }

    fn with_exact_geometry_stage(stage: MeshingStageKind) -> Self {
        Self::with_exact_geometry_fixture(
            stage,
            runmat_geometry_fixtures::exact_circle(),
            stage == MeshingStageKind::CurveMesh,
            false,
        )
    }

    fn with_exact_geometry_fixture(
        stage: MeshingStageKind,
        fixture: (
            runmat_geometry_core::GeometryDocument,
            runmat_geometry_core::ExactBRepTopology,
            runmat_geometry_core::ExactEvaluatorRegistry,
        ),
        curve_as_sheet: bool,
        relaxed_volume: bool,
    ) -> Self {
        Self::with_exact_geometry_fixture_order(
            stage,
            fixture,
            curve_as_sheet,
            relaxed_volume,
            ElementOrder::Tet4,
        )
    }

    fn with_exact_geometry_fixture_order(
        stage: MeshingStageKind,
        (mut document, mut topology, mut evaluators): (
            runmat_geometry_core::GeometryDocument,
            runmat_geometry_core::ExactBRepTopology,
            runmat_geometry_core::ExactEvaluatorRegistry,
        ),
        curve_as_sheet: bool,
        relaxed_volume: bool,
        element_order: ElementOrder,
    ) -> Self {
        let mut ceilings = ceilings();
        let access = ArtifactAccess {
            authorization_scope: "serial-exact-geometry-run".into(),
            encryption_context: Digest::sha256(b"serial-exact-geometry-context"),
        };
        if curve_as_sheet {
            topology.bodies[0].is_sheet_body = true;
            topology.bodies[0].sheet_shell_ids = vec![topology.shells[0].id.clone()];
            topology.bodies[0].lump_ids.clear();
            topology.lumps.clear();
            topology.solids.clear();
            topology.regions.clear();
            let runmat_geometry_core::GeometryModel::ExactBRep { model } = &mut document.model
            else {
                unreachable!()
            };
            model.lump_count = 0;
            model.solid_count = 0;
            model.region_count = 0;
            let runmat_geometry_core::ExactMassPropertiesImplementation::KernelValidated {
                properties,
                ..
            } = &mut evaluators.mass_properties[0].implementation
            else {
                unreachable!()
            };
            properties.volume_m3 = runmat_geometry_core::physical::Volume::new(0.0);
        }
        let partition = if stage == MeshingStageKind::CurveMesh {
            runmat_meshing_curve::curve_partition_descriptors(&topology, 32)
                .unwrap()
                .remove(0)
        } else {
            MeshingPartitionDescriptor {
                kind: MeshingPartitionKind::WholeStage,
                partition_index: 0,
                partition_count: 1,
                entity_range: None,
            }
        };
        let objects = prepare_exact_geometry_objects(
            document,
            topology,
            evaluators,
            None,
            None,
            ObjectInventoryLimits::default(),
        )
        .unwrap();
        let document = objects.document.clone();
        let input =
            prepare_exact_geometry_input(objects, access.clone(), ObjectInventoryLimits::default())
                .unwrap();
        let mut store = MemoryStore::default();
        for object in &input.geometry_objects().objects {
            store.write_verified(object).unwrap();
        }
        let mut request = request();
        request.element_order = element_order;
        request.tolerance = document.tolerance;
        if relaxed_volume {
            request.metric.global_metric = MetricTensor3::isotropic_length_m(10.0).unwrap();
            request.quality.curve.maximum_chordal_deviation_m =
                runmat_types::physical::Length::new(0.1);
            request.quality.curve.maximum_tangent_change_degrees = 180.0;
            request.quality.curve.minimum_metric_edge_length = 0.01;
            request.quality.curve.maximum_metric_edge_length = 10.0;
            request.quality.surface.minimum_metric_angle_degrees = 0.1;
            request.quality.surface.maximum_physical_aspect_ratio = 1_000.0;
            request.quality.surface.maximum_chordal_deviation_m =
                runmat_types::physical::Length::new(0.1);
            request.quality.surface.maximum_normal_deviation_degrees = 180.0;
            request.quality.volume.maximum_metric_edge_length = 2.0;
            request.quality.volume.maximum_radius_edge_ratio = 10.0;
            request.quality.volume.minimum_scaled_jacobian = 0.01;
        }
        if stage == MeshingStageKind::CurveMesh {
            request.quality.curve.maximum_chordal_deviation_m =
                runmat_types::physical::Length::new(0.05);
            request.quality.curve.maximum_tangent_change_degrees = 20.0;
            request.limits.maximum_nodes = 10_000;
            request.limits.maximum_elements = 10_000;
            ceilings.maximum_memory_bytes = 64_000_000;
            ceilings.maximum_artifact_bytes = 16_000_000;
            ceilings.maximum_search_work = 1_000_000;
            ceilings.maximum_iterations = if relaxed_volume { 2_000_000 } else { 100_000 };
        }
        let root_digest = StableDigest::from_bytes(*input.root_input().logical_digest.bytes());
        let exact_input = MeshingInputRef {
            kind: MeshingInputKind::ExactGeometry,
            digest: root_digest,
        };
        let runmat_geometry_core::GeometryModel::ExactBRep { model } = &document.model else {
            unreachable!()
        };
        let identity = MeshingStageIdentity {
            schema_version: MESHING_IDENTITY_SCHEMA_VERSION,
            stage,
            geometry: GeometryRevisionRef {
                source_unit_evidence: document.source.unit_evidence.clone(),
                source_digest: StableDigest::from_bytes(*document.source.content_digest.bytes()),
                geometry_revision: document.revision.revision,
                persistent_mapping_version: document.revision.persistent_mapping_version,
            },
            resolved_request_digest: request.canonical_digest().unwrap(),
            tolerance_policy_digest: request.tolerance.canonical_digest().unwrap(),
            metric_policy_digest: request.metric.canonical_digest().unwrap(),
            algorithm_set_digest: request.algorithms.canonical_digest().unwrap(),
            deterministic_seed: request.deterministic_seed,
            prerequisites: vec![exact_input.clone()],
            capability_cohort: Some("native-cohort-v1".into()),
        };
        let workload = MeshingWorkloadRequest {
            schema_version: MESHING_WORKLOAD_SCHEMA_VERSION,
            stage,
            stage_identity_digest: identity.canonical_digest().unwrap(),
            partition,
            inputs: vec![exact_input],
            required_capabilities: vec![
                MeshingCapabilityRequirement::HostWorkload {
                    abi: "host-v2".into(),
                },
                MeshingCapabilityRequirement::ExactCadKernel {
                    abi: model.kernel_abi.clone(),
                },
                MeshingCapabilityRequirement::MeshingAlgorithm {
                    version: if stage == MeshingStageKind::CurveMesh {
                        request.algorithms.curve.clone()
                    } else {
                        request.algorithms.surface.clone()
                    },
                },
                MeshingCapabilityRequirement::ElementOrder {
                    order: element_order,
                },
                MeshingCapabilityRequirement::DeterministicPlatformCohort {
                    cohort: "native-cohort-v1".into(),
                },
            ],
        };
        let host = MeshingHostWorkload::new(
            workload,
            identity,
            request,
            ceilings,
            access,
            Some(document),
        )
        .unwrap();
        let program = host_program(&host, std::slice::from_ref(input.root_input()), &mut store);
        Self {
            host,
            program,
            store,
        }
    }

    fn with_faceted_geometry() -> Self {
        let access = ArtifactAccess {
            authorization_scope: "serial-faceted-geometry-run".into(),
            encryption_context: Digest::sha256(b"serial-faceted-geometry-context"),
        };
        let (document, solid) = runmat_geometry_fixtures::faceted_tetrahedron();
        let objects =
            prepare_faceted_geometry_objects(document, solid, ObjectInventoryLimits::default())
                .unwrap();
        let document = objects.document.clone();
        let input = prepare_faceted_geometry_input(
            objects,
            access.clone(),
            ObjectInventoryLimits::default(),
        )
        .unwrap();
        let mut store = MemoryStore::default();
        for object in &input.geometry_objects().objects {
            store.write_verified(object).unwrap();
        }
        let mut request = request();
        request.tolerance = document.tolerance;
        let faceted_input = MeshingInputRef {
            kind: MeshingInputKind::FacetedGeometry,
            digest: StableDigest::from_bytes(*input.root_input().logical_digest.bytes()),
        };
        let identity = MeshingStageIdentity {
            schema_version: MESHING_IDENTITY_SCHEMA_VERSION,
            stage: MeshingStageKind::SurfaceMesh,
            geometry: GeometryRevisionRef {
                source_unit_evidence: document.source.unit_evidence.clone(),
                source_digest: StableDigest::from_bytes(*document.source.content_digest.bytes()),
                geometry_revision: document.revision.revision,
                persistent_mapping_version: document.revision.persistent_mapping_version,
            },
            resolved_request_digest: request.canonical_digest().unwrap(),
            tolerance_policy_digest: request.tolerance.canonical_digest().unwrap(),
            metric_policy_digest: request.metric.canonical_digest().unwrap(),
            algorithm_set_digest: request.algorithms.canonical_digest().unwrap(),
            deterministic_seed: request.deterministic_seed,
            prerequisites: vec![faceted_input.clone()],
            capability_cohort: Some("native-cohort-v1".into()),
        };
        let workload = MeshingWorkloadRequest {
            schema_version: MESHING_WORKLOAD_SCHEMA_VERSION,
            stage: MeshingStageKind::SurfaceMesh,
            stage_identity_digest: identity.canonical_digest().unwrap(),
            partition: MeshingPartitionDescriptor {
                kind: MeshingPartitionKind::WholeStage,
                partition_index: 0,
                partition_count: 1,
                entity_range: None,
            },
            inputs: vec![faceted_input],
            required_capabilities: vec![
                MeshingCapabilityRequirement::HostWorkload {
                    abi: "host-v2".into(),
                },
                MeshingCapabilityRequirement::MeshingAlgorithm {
                    version: "surface/v2".into(),
                },
                MeshingCapabilityRequirement::ElementOrder {
                    order: ElementOrder::Tet4,
                },
                MeshingCapabilityRequirement::DeterministicPlatformCohort {
                    cohort: "native-cohort-v1".into(),
                },
            ],
        };
        let host = MeshingHostWorkload::new(
            workload,
            identity,
            request,
            ceilings(),
            access,
            Some(document),
        )
        .unwrap();
        let program = host_program(&host, std::slice::from_ref(input.root_input()), &mut store);
        Self {
            host,
            program,
            store,
        }
    }
}

fn checkpoint() -> MeshingStageCheckpoint {
    MeshingStageCheckpoint {
        completed_work: 1,
        estimated_work: 1,
        ..MeshingStageCheckpoint::default()
    }
}

fn checkpoint_failure(checkpoint: MeshingStageCheckpoint) -> Box<MeshingFailure> {
    let ceilings = ceilings();
    let request = request();
    let mut progress = Progress::default();
    let mut control = MeshingStageControl::new(
        MeshingStageKind::SurfaceMesh,
        0,
        &request,
        ceilings,
        &NeverCancelled,
        &mut progress,
    )
    .unwrap();
    control
        .checkpoint(MeshingStageCheckpoint::default())
        .unwrap();
    control.checkpoint(checkpoint).unwrap_err()
}

fn stage_failure(error: &MeshingSerialExecutionError) -> &MeshingFailure {
    let MeshingSerialExecutionError::Stage(failure) = error else {
        panic!("expected a typed meshing stage failure: {error}")
    };
    failure
}

fn input_publication(access: ArtifactAccess) -> crate::PreparedMeshingResultPublication {
    let payload = build_chunked_stage_payload(
        &[MeshingChunkStream {
            media_type: MeshingChunkMediaType::ExactGeometry,
            schema_version: 2,
            records: vec![b"validated-exact-geometry".to_vec()],
        }],
        chunk_policy(1024),
    )
    .unwrap();
    let (identity, manifest) = build_closed_stage_manifest(
        MeshingStageKind::Healing,
        MeshingStageResultKind::WholeStage,
        stable(70),
        stable(71),
        Vec::new(),
        MeshingManifestDisposition::ValidatedDependency,
        &payload,
    )
    .unwrap();
    let objects = prepare_stage_objects(
        identity,
        manifest,
        payload.chunks,
        ObjectInventoryLimits::default(),
    )
    .unwrap();
    prepare_result_publication(objects, access, ObjectInventoryLimits::default()).unwrap()
}

fn root(payload: &ValuePayload) -> ValueRef {
    let ValuePayload::Object(root) = payload else {
        panic!("publication root is not externalized")
    };
    (**root).clone()
}

fn chunk_policy(maximum_chunk_bytes: u64) -> MeshingChunkPolicy {
    MeshingChunkPolicy {
        maximum_chunk_bytes,
        maximum_records_per_chunk: 10,
        maximum_total_encoded_bytes: 1_000_000,
    }
}

pub(crate) fn request() -> MeshingRequest {
    MeshingRequest {
        boundary_layers: Vec::new(),
        schema_version: MESHING_REQUEST_SCHEMA_VERSION,
        element_order: ElementOrder::Tet4,
        dimension: runmat_meshing_core::MeshDimension::Solid,
        deterministic_seed: 7,
        algorithms: AlgorithmVersionSet {
            geometry: "geometry/v2".into(),
            curve: "curve/v2".into(),
            surface: "surface/v2".into(),
            plc: "plc/v2".into(),
            tetrahedron: "tetrahedron/v2".into(),
            optimization: "optimization/v2".into(),
            validation: "validation/v2".into(),
        },
        tolerance: GeometryTolerancePolicy {
            source_tolerance_m: runmat_types::physical::Length::new(1.0e-8),
            absolute_floor_m: runmat_types::physical::Length::new(1.0e-10),
            model_relative_term: 1.0e-9,
            requested_deviation_m: runmat_types::physical::Length::new(1.0e-5),
            maximum_healing_displacement_m: runmat_types::physical::Length::new(1.0e-6),
        },
        metric: MetricFieldRequest {
            wall_layers: Vec::new(),
            entity_supports: Vec::new(),
            located_sources: Vec::new(),
            combination: MetricCombinationRule::MostRestrictiveIntersection,
            global_metric: MetricTensor3::isotropic_length_m(0.5).unwrap(),
            maximum_grading_ratio: 1.3,
            contributions: Vec::new(),
            cells_across_gap: None,
        },
        quality: MeshingQualityTargets {
            curve: CurveQualityTargets {
                maximum_chordal_deviation_m: runmat_types::physical::Length::new(1.0e-5),
                maximum_tangent_change_degrees: 5.0,
                minimum_metric_edge_length: 0.1,
                maximum_metric_edge_length: 1.5,
            },
            surface: SurfaceQualityTargets {
                minimum_metric_edge_length: 0.1,
                minimum_metric_angle_degrees: 20.0,
                maximum_physical_aspect_ratio: 10.0,
                maximum_chordal_deviation_m: runmat_types::physical::Length::new(1.0e-5),
                maximum_normal_deviation_degrees: 5.0,
            },
            volume: VolumeQualityTargets {
                maximum_radius_edge_ratio: 2.0,
                minimum_scaled_jacobian: 0.05,
                maximum_metric_edge_length: 1.5,
                maximum_non_orthogonality_degrees: None,
            },
        },
        limits: MeshingSizeLimits {
            maximum_nodes: 100,
            maximum_elements: 100,
            maximum_recursion_depth: 32,
        },
        cancellation: CancellationPolicy {
            maximum_checkpoint_latency_ms: 1000,
            maximum_work_units_between_checks: 1000,
        },
        size_controls: Vec::new(),
    }
}

pub(crate) fn revision() -> ProgramRevision {
    ProgramRevision::new(
        Digest::sha256(b"serial-meshing-graph"),
        Digest::sha256(b"serial-meshing-source"),
        ProgramEnvironment::new(
            1,
            1,
            Digest::sha256(b"serial-meshing-runtime"),
            Digest::sha256(b"serial-meshing-catalog"),
            "matlab",
        )
        .unwrap(),
    )
    .unwrap()
}

fn host_program(
    host: &MeshingHostWorkload,
    roots: &[ValueRef],
    store: &mut impl CacheExport,
) -> runmat_execution_artifact::ProgramExecutionRequest {
    let invocation = host.prepare_program_request(revision(), roots).unwrap();
    invocation.write_to(store).unwrap();
    invocation.into_request()
}

fn stage_program(
    stage: &crate::PlannedMeshingStage,
    store: &mut impl CacheExport,
) -> runmat_execution_artifact::ProgramExecutionRequest {
    let invocation = stage.prepare_invocation(revision()).unwrap();
    invocation.write_to(store).unwrap();
    invocation.into_request()
}

fn stable(seed: u8) -> StableDigest {
    StableDigest::from_bytes([seed; 32])
}

fn stage_input(digest: StableDigest) -> MeshingInputRef {
    MeshingInputRef {
        kind: MeshingInputKind::StageArtifact,
        digest,
    }
}

/// Execution ceilings of the serial test fixture.
pub(crate) fn ceilings() -> runmat_meshing_core::MeshingExecutionCeilings {
    runmat_meshing_core::MeshingExecutionCeilings {
        maximum_memory_bytes: 4_000_000,
        maximum_scratch_bytes: 4_000_000,
        maximum_wall_time_ms: 10_000,
        maximum_artifact_bytes: 1_000_000,
        maximum_search_work: 100,
        maximum_iterations: 100,
    }
}

use super::*;
use crate::observation_evaluation::{admit_history_observation, ThermalHistoryAdmission};
use crate::observation_partition::prepare_admitted_observation_fanout;
use runmat_analysis_core::*;
use runmat_analysis_fea::execution::{ThermalSolverResultManifest, ThermalWorkload};
use runmat_analysis_fea::results::field::RecoveredFieldSample;
use runmat_analysis_fea::results::observation::{ObservationFieldCatalog, ObservationLimits};
use runmat_analysis_fea::{ComputeBackend, ThermalProcedureControl};
use runmat_execution_artifact::{cache::CacheImport, ArtifactResult};
use runmat_meshing_core::{
    fixtures::canonical_tetrahedron_solver_mesh, ElementOrder, SolverMeshArtifact,
};

struct RecordingStore {
    objects: BTreeMap<Digest, Vec<u8>>,
    reads: RefCell<Vec<Digest>>,
}
impl CacheImport for RecordingStore {
    fn read_verified(&self, digest: Digest) -> ArtifactResult<Option<Vec<u8>>> {
        self.reads.borrow_mut().push(digest);
        Ok(self.objects.get(&digest).cloned())
    }
}

fn spec(quantity: ObservationQuantity, location: FieldLocation) -> ObservationRequest {
    ObservationRequest::History(ObservationSpec {
        observation_id: ObservationId(format!("{quantity:?}")),
        quantity,
        value_shape: quantity.canonical_value_shape(),
        target: ObservationTarget::WholeModel,
        source_location: location,
        output_location: location,
        recovery: RecoveryPolicy::Native,
        component: ObservationComponent::All,
        frame: CoordinateFrame::Global,
        sign_convention: SignConvention::Native,
        complex_representation: ComplexRepresentation::Real,
        sampling: SamplingPolicy::EveryAcceptedIncrement,
        reduction: None,
        storage: ObservationStoragePolicy {
            precision: SignalPrecision::Real64,
            compression: CompressionPolicy::Lossless,
            retention: RetentionPolicy::Canonical,
            partial_access: PartialAccessPolicy::ManifestAndChunks,
        },
        purpose: ObservationPurpose::Publication,
        // This test checks partition access, not caller-authored cost ceilings.
        // Derive the admitted cost from the actual resolved history plan.
        cost: ObservationCostPolicy::Automatic,
    })
}

/// A solved heat step of three samples with `outputs` over time.
struct PublishedSolve {
    task: PreparedThermalTask,
    workload: ThermalWorkload,
    step: ProcedureStep,
    mesh: SolverMeshArtifact,
    access: ArtifactAccess,
    manifest: ThermalSolverResultManifest,
    objects: PreparedAnalysisObjects,
    output: AnalysisOutputRoot,
    store: RecordingStore,
}

fn publish(
    order: ElementOrder,
    outputs: &[(ObservationQuantity, FieldLocation)],
) -> PublishedSolve {
    let mut model = runmat_analysis_fea::fixtures::fixture_model(
        runmat_analysis_fea::fixtures::FixtureId::CantileverLinearStatic,
    );
    model.thermal = Some(ThermalDomain {
        reference_temperature: Temperature::new(293.15),
    });
    let mut step = ProcedureStep::thermal_transient("heat");
    // The fixture has exactly three accepted samples; bound its retained history.
    step.accuracy.resources.maximum_samples = 3;
    step.observations = outputs
        .iter()
        .map(|(quantity, location)| spec(*quantity, *location))
        .collect();
    model.sequence = AnalysisSequence::from_steps("thermal_observation", vec![step.clone()]);
    let workload = ThermalWorkload {
        initial_fields: Vec::new(),
        model,
        step_id: step.step_id.clone(),
        backend: ComputeBackend::Cpu,
        procedure: ThermalProcedureControl::BackwardEuler { snapshot_count: 3 },
        residual_target: 1e-4,
    };
    let mesh = canonical_tetrahedron_solver_mesh(order);
    let access = ArtifactAccess {
        authorization_scope: "thermal-observation".into(),
        encryption_context: digest("key"),
    };
    let limits = ObjectInventoryLimits::default();
    let task = prepare_thermal_task(ThermalTaskPreparation {
        maximum_resident_bytes: None,
        local_execution: runmat_analysis_fea::planning::resource::LocalExecutionPlan::serial(),
        field_source: None,
        authored_study_digest: digest("thermal-observation"),
        frozen_project_digest: None,
        program_revision: revision(),
        artifact_access: access.clone(),
        workload: workload.clone(),
        mesh: mesh.clone(),
        output_policy: AnalysisOutputPolicy::new(1024, limits).unwrap(),
        required_capabilities: BTreeSet::new(),
    })
    .unwrap();
    let result = workload.execute(&mesh).unwrap();
    let manifest = ThermalSolverResultManifest::from_result(&result).unwrap();
    let objects =
        prepare_thermal_solver_result_objects(&result, 1024, ObjectNamespace::ResultValue, limits)
            .unwrap();
    let output = AnalysisOutputRoot {
        kind: AnalysisNumericalObjectKind::SolverResult,
        logical_identity: objects.manifest.logical_identity,
        payload_digest: objects.manifest.payload_digest,
        root: objects
            .root_reference(&access, ValueRefKind::ResultObject)
            .unwrap(),
    };
    let store = RecordingStore {
        objects: objects
            .objects
            .iter()
            .map(|object| (object.descriptor.digest, object.bytes.clone()))
            .collect(),
        reads: RefCell::new(Vec::new()),
    };
    PublishedSolve {
        task,
        workload,
        step,
        mesh,
        access,
        manifest,
        objects,
        output,
        store,
    }
}

impl PublishedSolve {
    fn prepare(&self, sample_ordinal: usize) -> ObservationPreparation {
        ObservationPreparation {
            source_host: self.task.host.clone(),
            source: ObservationPublishedSource::Thermal {
                manifest: self.manifest.clone(),
                output: self.output.clone(),
                access: self.access.clone(),
                sample_ordinal,
            },
            source_workload: ObservationWorkloadSource::Thermal(
                self.task
                    .inputs
                    .iter()
                    .find(|input| {
                        input.manifest.kind == AnalysisNumericalObjectKind::ThermalWorkload
                    })
                    .unwrap()
                    .clone(),
            ),
            mesh: Some(
                self.task
                    .inputs
                    .iter()
                    .find(|input| input.manifest.kind == AnalysisNumericalObjectKind::Mesh)
                    .unwrap()
                    .clone(),
            ),
            accelerator_requests: Vec::new(),
            sequence: SequenceIdentity::from_solver_contract(&self.workload.model.sequence)
                .unwrap(),
            step: self.step.clone(),
            limits: ObservationLimits::default(),
            program_revision: revision(),
            chunk_bytes: 1024,
            inventory_limits: ObjectInventoryLimits::default(),
            local_execution: runmat_analysis_fea::planning::resource::LocalExecutionPlan::serial(),
        }
    }

    fn sample(&self, ordinal: usize) -> RecoveredFieldSample {
        RecoveredFieldSample::TimeSeconds(self.manifest.time_points_s[ordinal])
    }
}

#[test]
fn thermal_observation_fanout_uses_published_sample_and_reads_only_selected_fields() {
    for order in [ElementOrder::Tet4, ElementOrder::Tet10] {
        // Separate single-quantity requests make unrelated-quantity non-reads observable.
        for (quantity, location) in [
            (ObservationQuantity::Temperature, FieldLocation::Node),
            (
                ObservationQuantity::TemperatureGradient,
                FieldLocation::Element,
            ),
            (ObservationQuantity::HeatFlux, FieldLocation::Element),
            (
                ObservationQuantity::ThermalEnergyStorageRateDensity,
                FieldLocation::Element,
            ),
        ] {
            let solve = publish(order, &[(quantity, location)]);
            let (store, objects) = (&solve.store, &solve.objects);
            let (workload, mesh) = (&solve.workload, &solve.mesh);
            let sample = solve.sample(1);
            let fanout = prepare_observation_fanout(store, solve.prepare(1), sample, None).unwrap();
            assert_eq!(fanout.partitions.len(), 1);
            let partition = &fanout.partitions[0];
            assert_eq!(partition.source_fields.sample, sample);
            assert_eq!(partition.source_fields.definition.quantity(), quantity);
            let catalog_input = partition
                .inputs
                .iter()
                .find(|input| {
                    input.manifest.kind == AnalysisNumericalObjectKind::ObservationFieldCatalog
                })
                .unwrap();
            let catalog =
                ObservationFieldCatalog::from_canonical_bytes(&catalog_input.payload()).unwrap();
            catalog
                .validate_thermal_selection(&fanout.source_request.selection, workload, mesh)
                .unwrap();
            assert!(partition
                .inputs
                .iter()
                .all(|input| input.manifest.kind != AnalysisNumericalObjectKind::SolverResult));
            let selected = &fanout.source_request.selection.fields()[0];
            let allowed = selected
                .partitions
                .iter()
                .map(|descriptor| descriptor.partition.digest())
                .collect::<BTreeSet<_>>();
            let reads = store.reads.borrow();
            for descriptor in &objects.manifest.partitions {
                if allowed.contains(&descriptor.logical_identity) {
                    continue;
                }
                let first = descriptor.first_chunk_ordinal as usize;
                for chunk in
                    &objects.manifest.chunks[first..first + descriptor.chunk_count as usize]
                {
                    assert!(
                        !reads.contains(&chunk.digest),
                        "unselected field, sample, or metadata payload read"
                    );
                }
            }
            drop(reads);
            assert!(prepare_observation_fanout(store, solve.prepare(0), sample, None).is_err());
        }
    }
}

fn retained_fanout(
    solve: &PublishedSolve,
    preparation: ObservationPreparation,
    ordinal: usize,
    retained: &mut Option<ThermalHistoryAdmission>,
) -> AnalysisBridgeResult<PreparedObservationFanout> {
    let admitted = admit_history_observation(&preparation, retained)?;
    prepare_admitted_observation_fanout(
        &solve.store,
        preparation,
        admitted,
        solve.sample(ordinal),
        None,
    )
}

#[test]
fn a_history_admitted_once_prepares_the_same_tasks_for_every_sample() {
    let solve = publish(
        ElementOrder::Tet10,
        &[(ObservationQuantity::Temperature, FieldLocation::Node)],
    );
    let other = publish(
        ElementOrder::Tet4,
        &[(ObservationQuantity::HeatFlux, FieldLocation::Element)],
    );
    let mut retained = None;
    // The other solve in between is admitted for itself, never by the checks of the first one.
    for (solve, ordinal) in [
        (&solve, 0),
        (&solve, 1),
        (&other, 1),
        (&other, 2),
        (&solve, 2),
    ] {
        let expected = prepare_observation_fanout(
            &solve.store,
            solve.prepare(ordinal),
            solve.sample(ordinal),
            None,
        )
        .unwrap();
        let fanout =
            retained_fanout(solve, solve.prepare(ordinal), ordinal, &mut retained).unwrap();
        assert_eq!(fanout.source_request, expected.source_request);
        assert_eq!(fanout.source_catalog, expected.source_catalog);
        assert_eq!(fanout.partitions.len(), expected.partitions.len());
        assert!(!fanout.partitions.is_empty());
        for (task, expected) in fanout.partitions.iter().zip(&expected.partitions) {
            assert_eq!(task.host, expected.host);
            assert_eq!(task.inputs, expected.inputs);
            assert_eq!(task.program.request, expected.program.request);
            assert_eq!(task.resource_plan, expected.resource_plan);
        }
    }
}

#[test]
fn a_history_whose_source_changes_is_checked_again() {
    let solve = publish(
        ElementOrder::Tet4,
        &[
            (ObservationQuantity::Temperature, FieldLocation::Node),
            (ObservationQuantity::HeatFlux, FieldLocation::Element),
        ],
    );
    type Change = fn(&mut ObservationPreparation);
    fn source(
        preparation: &mut ObservationPreparation,
    ) -> (
        &mut ThermalSolverResultManifest,
        &mut AnalysisOutputRoot,
        &mut ArtifactAccess,
    ) {
        let ObservationPublishedSource::Thermal {
            manifest,
            output,
            access,
            ..
        } = &mut preparation.source
        else {
            unreachable!()
        };
        (manifest, output, access)
    }
    fn corrupt(objects: &mut PreparedAnalysisObjects) {
        let bytes = &mut objects.objects.last_mut().unwrap().bytes;
        *bytes.last_mut().unwrap() ^= 1;
    }
    fn second_output(p: &mut ObservationPreparation) -> &mut ObservationSpec {
        let ObservationRequest::History(spec) = &mut p.step.observations[1] else {
            unreachable!()
        };
        spec
    }
    // Both outputs are read: temperature is the first field of a sample, heat flux the third.
    let changes: [(&str, Change); 11] = [
        ("only the second output's field", |p| {
            source(p).0.fields[2][2].field = source(p).0.fields[1][2].field
        }),
        ("only the second output", |p| {
            second_output(p).component = ObservationComponent::Magnitude
        }),
        ("a time of the history", |p| {
            source(p).0.time_points_s[2] += 1.0e-3
        }),
        ("a field of another sample", |p| {
            source(p).0.fields[0].swap(0, 1)
        }),
        ("the residual target", |p| {
            source(p).0.residual_target *= 2.0
        }),
        ("the solved output", |p| {
            source(p).1.logical_identity = digest("another result")
        }),
        ("the access", |p| {
            source(p).2.authorization_scope = "another scope".into()
        }),
        ("the workload", |p| {
            let ObservationWorkloadSource::Thermal(objects) = &mut p.source_workload else {
                unreachable!()
            };
            corrupt(objects)
        }),
        ("the mesh", |p| corrupt(p.mesh.as_mut().unwrap())),
        ("the step", |p| {
            p.step.accuracy.resources.maximum_samples += 1
        }),
        ("the solve task", |p| p.source_host.workload.outputs.clear()),
    ];
    for (name, change) in changes {
        let mut retained = None;
        retained_fanout(&solve, solve.prepare(1), 1, &mut retained).unwrap();
        let history = retained.as_ref().unwrap();
        assert!(history.serves(&solve.prepare(2)).unwrap());
        let changed = || {
            let mut preparation = solve.prepare(2);
            change(&mut preparation);
            preparation
        };
        assert!(!history.serves(&changed()).unwrap(), "{name}");
        let expected = prepare_observation_fanout(&solve.store, changed(), solve.sample(2), None)
            .err()
            .unwrap_or_else(|| panic!("{name} is refused without a retained history"));
        let refused = retained_fanout(&solve, changed(), 2, &mut retained)
            .err()
            .unwrap_or_else(|| panic!("{name} is refused beside a retained history"));
        assert_eq!(refused.to_string(), expected.to_string(), "{name}");
        // The refusal keeps no checks, and the unchanged source is admitted again.
        assert!(retained.is_none(), "{name}");
        retained_fanout(&solve, solve.prepare(2), 2, &mut retained).unwrap();
    }
}

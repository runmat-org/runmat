//! Real compiler product admission for the V15 protocol prerequisite. This
//! fixture does not enable a language producer or advertise worker execution.
use super::*;
use runmat_execution::value::{
    GraphField, GraphInvocationRoots, GraphNode, GraphNodeRef, InlineValue, PayloadGraph,
    ValuePayload,
};
use runmat_execution_artifact::{
    ExecutableForm, GraphExecutionRequest, ProgramArtifact, ProgramExecutionResponse, ProgramTarget,
};

fn workspace(value: f64) -> PayloadGraph {
    PayloadGraph {
        roots: vec![GraphNodeRef(0)],
        nodes: vec![
            GraphNode::Struct {
                fields: vec![
                    GraphField {
                        name: "alias".into(),
                        value: GraphNodeRef(1),
                    },
                    GraphField {
                        name: "snapshot".into(),
                        value: GraphNodeRef(1),
                    },
                ],
            },
            GraphNode::Leaf {
                value: ValuePayload::Inline(Box::new(InlineValue::F64Bits(value.to_bits()))),
            },
        ],
    }
}

async fn request() -> GraphExecutionRequest {
    request_with_source("created = snapshot + 1;").await
}

async fn request_with_source(source: &str) -> GraphExecutionRequest {
    let mut session = RunMatSession::with_options(false, false).unwrap();
    // The frozen script reads caller inputs. Give the real compiler the
    // same names and values that the portable request carries below.
    let mut caller = runmat_runtime::workspace::WorkspaceDelta::new();
    for name in ["alias", "snapshot"] {
        caller.assign(name, Value::Num(7.)).unwrap();
    }
    session.base_workspace.apply(caller).unwrap();
    let caller_revision = session.base_workspace.revision().unwrap();
    let unit = session
        .compile_executable_unit(
            crate::ExecutableSource::frozen(
                "script-workspace-contract",
                "script_workspace.m",
                "script_workspace.m",
                source,
            ),
            None,
        )
        .await
        .unwrap();
    assert_eq!(session.base_workspace.revision().unwrap(), caller_revision);
    let caller = session.get_variables().unwrap();
    assert_eq!(caller.get("alias"), Some(&Value::Num(7.)));
    assert_eq!(caller.get("snapshot"), Some(&Value::Num(7.)));
    assert!(!caller.contains_key("created"));
    let envelope = unit.portable_envelope().unwrap();
    assert_eq!(
        envelope.manifest.identity.entrypoint_kind,
        runmat_execution::ExecutableEntrypointKind::Script
    );
    let (recipe, artifact) = ProgramArtifact::materialize_executable_unit(
        &envelope,
        runmat_execution::OutputContract {
            requested_outputs: 0,
            owned_work: None,
        },
        ProgramTarget::portable("script-workspace-contract"),
    )
    .unwrap();
    GraphExecutionRequest {
        schema_version: runmat_execution::value::GRAPH_REQUEST_SCHEMA_V15,
        invocation_controls: None,
        project_runtime_policy: None,
        recipe,
        artifact,
        retained_units: vec![],
        class_dependencies: vec![],
        class_method_dependencies: vec![],
        static_dependencies: vec![],
        selected_bundle_archives: vec![None],
        selected_foreign_policies: vec![],
        graph: workspace(7.),
        roots: GraphInvocationRoots::ScriptWorkspace {
            workspace: GraphNodeRef(0),
        },
        context: runmat_execution::ProgramInvocationContext::Direct,
        assignment: None,
        job_id: None,
        requested_outputs: 0,
    }
}

#[tokio::test]
async fn script_workspace_artifact_roundtrip_binds_real_script_names_values_and_result_role() {
    let request = request().await;
    assert_eq!(request.artifact.form, ExecutableForm::ExecutableUnitV4);
    request.validate().unwrap();
    assert!(
        request.scheduler_callable().is_err(),
        "protocol admission is not scheduler readiness"
    );
    let (admitted, _) = request
        .clone()
        .into_validated()
        .unwrap()
        .into_admitted_with_bundles();
    let target = admitted.v15_script_target().unwrap();
    target.validate_for(&admitted).unwrap();
    let label = target.scheduler_label();
    assert!(matches!(
        label,
        runmat_execution::ProgramCallable::GraphTarget { .. }
    ));
    assert_eq!(label.semantic_function(), None);
    let direct = runmat_execution_artifact::ProgramExecutionDescriptor {
        session: runmat_execution::InvocationSession::Full,
        schema_version: runmat_execution_artifact::PROGRAM_EXECUTION_REQUEST_SCHEMA_VERSION,
        recipe: request.recipe.clone(),
        artifact: request.artifact.clone(),
        callable: label,
        requested_outputs: 0,
        environment: Default::default(),
        console: None,
    };
    assert!(
        direct.validate().is_err(),
        "an opaque label cannot authorize direct execution"
    );
    let (other, _) = request_with_source("created = snapshot + 2;")
        .await
        .into_validated()
        .unwrap()
        .into_admitted_with_bundles();
    assert!(target.validate_for(&other).is_err());
    assert_ne!(
        target.scheduler_label(),
        other.v15_script_target().unwrap().scheduler_label()
    );
    let mut legacy = request.clone();
    legacy.schema_version = runmat_execution::value::GRAPH_REQUEST_SCHEMA_V12;
    legacy.roots = GraphInvocationRoots::Builtin {
        name: runmat_types::BuiltinId("disp".into()),
        arguments: vec![GraphNodeRef(0)],
    };
    let (legacy, _) = legacy
        .into_validated()
        .unwrap()
        .into_admitted_with_bundles();
    assert!(legacy.v15_script_target().is_err());
    assert!(target.validate_for(&legacy).is_err());
    assert_eq!(
        legacy.request().scheduler_callable().unwrap(),
        runmat_execution::ProgramCallable::builtin("disp").unwrap()
    );
    let bytes = serde_json::to_vec(&request).unwrap();
    runmat_execution_artifact::admit_remote_program_object_bytes(&bytes).unwrap();
    let cold: GraphExecutionRequest = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(serde_json::to_vec(&cold).unwrap(), bytes);
    let authority = cold.into_validated().unwrap().response_authority().unwrap();
    authority
        .validate_response(&ProgramExecutionResponse::GraphSuccess {
            graph: workspace(8.),
        })
        .unwrap();
    authority
        .validate_response(&ProgramExecutionResponse::GraphSuccess {
            graph: PayloadGraph {
                roots: vec![GraphNodeRef(0)],
                nodes: vec![GraphNode::Struct { fields: vec![] }],
            },
        })
        .unwrap();
    for graph in [
        PayloadGraph {
            roots: vec![],
            nodes: vec![],
        },
        PayloadGraph {
            roots: vec![GraphNodeRef(0)],
            nodes: vec![GraphNode::Leaf {
                value: ValuePayload::Inline(Box::new(InlineValue::Logical(true))),
            }],
        },
    ] {
        assert!(authority
            .validate_response(&ProgramExecutionResponse::GraphSuccess { graph })
            .is_err());
    }
    let mut malformed = workspace(8.);
    let GraphNode::Struct { fields } = &mut malformed.nodes[0] else {
        unreachable!()
    };
    fields[0].name = "bad\0result".into();
    assert!(authority
        .validate_response(&ProgramExecutionResponse::GraphSuccess { graph: malformed })
        .is_err());

    let mut changed = request.clone();
    changed.graph = workspace(9.);
    let (same_target, _) = changed
        .clone()
        .into_validated()
        .unwrap()
        .into_admitted_with_bundles();
    assert_eq!(
        target,
        same_target.v15_script_target().unwrap(),
        "input content is bound by the original full request digest, not a scheduler label"
    );
    assert_ne!(
        runmat_execution::Digest::sha256(&bytes),
        runmat_execution::Digest::sha256(serde_json::to_vec(&changed).unwrap())
    );
    let mut changed = request.clone();
    let GraphNode::Struct { fields } = &mut changed.graph.nodes[0] else {
        unreachable!()
    };
    fields[0].name = "another".into();
    assert_ne!(bytes, serde_json::to_vec(&changed).unwrap());
    changed.roots = GraphInvocationRoots::Builtin {
        name: runmat_types::BuiltinId("disp".into()),
        arguments: vec![GraphNodeRef(0)],
    };
    assert!(
        changed.validate().is_err(),
        "V15 cannot relabel a callable mode"
    );
}

#[tokio::test]
async fn script_workspace_role_refuses_old_schemas_function_products_and_worker_advertisement() {
    let request = request().await;
    for version in 10..=14 {
        let mut old = request.clone();
        old.schema_version = version;
        if version == 14 {
            old.invocation_controls = Some(runmat_execution_artifact::GraphInvocationControls {
                environment: runmat_execution::EnvironmentSnapshot::new(vec![(
                    "FIXTURE".into(),
                    "frozen".into(),
                )])
                .unwrap(),
                console: None,
                current_folder: None,
                pool: None,
                num_threads: None,
                task_hooks: Vec::new(),
            });
        }
        assert!(old
            .validate()
            .unwrap_err()
            .to_string()
            .contains("script workspace roots"));
    }
    let mut function = request.clone();
    let mut envelope = runmat_execution::ExecutableUnitEnvelope::from_canonical_bytes(
        &function.artifact.executable_bytes,
    )
    .unwrap();
    envelope.manifest.identity.entrypoint_kind =
        runmat_execution::ExecutableEntrypointKind::Function;
    let (recipe, artifact) = ProgramArtifact::materialize_executable_unit(
        &envelope,
        function.recipe.outputs.clone(),
        function.recipe.target.clone(),
    )
    .unwrap();
    function.recipe = recipe;
    function.artifact = artifact;
    assert!(
        function.validate().is_err(),
        "a function manifest cannot acquire a workspace result"
    );
    assert!(!runmat_vm::compiled_graph_execution_capabilities()
        .contains(&runmat_execution::resource::Capability::GraphScriptWorkspaceV15));
    assert!(runmat_vm::selected_graph_execution_required_schema(
        &request.roots,
        &request.graph,
        |_| panic!("no callable selected"),
        || panic!("no script execution admission")
    )
    .is_err());
    let runtime =
        runmat_runtime::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let response = runmat_vm::execute_graph_request_with_context(request, runtime).await;
    assert!(
        matches!(response, ProgramExecutionResponse::Failure { message }
        if message == "script workspace execution requires explicit selected worker capability admission")
    );
}

#[tokio::test]
async fn script_worker_admission_requires_selected_capability_runtime_and_exact_program() {
    use runmat_execution::resource::Capability;
    use runmat_vm::{GraphFailureSourceRecorder, SelectedScriptWorkerAdmission};
    let request = request().await;
    let (admitted, _) = request
        .clone()
        .into_validated()
        .unwrap()
        .into_admitted_with_bundles();
    let runtime =
        runmat_runtime::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let foreign =
        runmat_runtime::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    assert!(SelectedScriptWorkerAdmission::for_selected_host(
        &runtime,
        &admitted,
        &Default::default()
    )
    .is_err());
    let capabilities = [Capability::GraphScriptWorkspaceV15].into_iter().collect();
    let admission =
        SelectedScriptWorkerAdmission::for_selected_host(&runtime, &admitted, &capabilities)
            .unwrap();
    let (admitted, bundles) = request
        .clone()
        .into_validated()
        .unwrap()
        .into_admitted_with_bundles();
    let rejected = runmat_vm::prepare_graph_request_with_worker_admission_recording(
        admitted,
        bundles,
        foreign,
        None,
        admission,
        &GraphFailureSourceRecorder::new(),
    );
    assert!(
        matches!(rejected, Err(ProgramExecutionResponse::Failure { message })
        if message.contains("selected Runtime or primary program"))
    );
    let mut job_request = request.clone();
    job_request.job_id = Some(runmat_execution::JobId::from_bytes([17; 16]));
    let (job, bundles) = job_request
        .into_validated()
        .unwrap()
        .into_admitted_with_bundles();
    let admission =
        SelectedScriptWorkerAdmission::for_selected_host(&runtime, &job, &capabilities).unwrap();
    let rejected = runmat_vm::prepare_graph_request_with_worker_admission_recording(
        job,
        bundles,
        runtime.clone(),
        None,
        admission,
        &GraphFailureSourceRecorder::new(),
    );
    assert!(
        matches!(rejected, Err(ProgramExecutionResponse::Failure { message })
        if message.contains("owned durable worker host"))
    );

    struct FiniteResources;
    impl runmat_runtime::context::RuntimeParallelService for FiniteResources {
        fn supports(&self, _: runmat_runtime::context::ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> runmat_runtime::context::RuntimeParallelResources {
            runmat_runtime::context::RuntimeParallelResources {
                cpu_millicores_available: 1000,
                memory_available_bytes: Some(4096),
                epoch: 0,
            }
        }
    }
    let finite = runtime.clone().with_service_ports(
        runtime
            .service_ports()
            .clone()
            .with_parallel(Rc::new(FiniteResources)),
    );
    let (checked, _) = request
        .clone()
        .into_validated()
        .unwrap()
        .into_admitted_with_bundles();
    assert!(
        SelectedScriptWorkerAdmission::for_selected_host(&finite, &checked, &capabilities).is_err()
    );
    let source = runmat_execution::CancellationSource::new();
    let stopped = runtime.clone().with_cancellation_token(source.token());
    source.cancel(runmat_execution::CancellationReason::User);
    let error = SelectedScriptWorkerAdmission::for_selected_host(&stopped, &checked, &capabilities)
        .err()
        .expect("cancelled host admission must refuse");
    assert!(runmat_runtime::runtime_error::error_has_control_cancellation_origin(&error));
    let (admitted, _) = request
        .into_validated()
        .unwrap()
        .into_admitted_with_bundles();
    let admission =
        SelectedScriptWorkerAdmission::for_selected_host(&runtime, &admitted, &capabilities)
            .unwrap();
    let (changed, bundles) = request_with_source("created = snapshot + 2;")
        .await
        .into_validated()
        .unwrap()
        .into_admitted_with_bundles();
    let rejected = runmat_vm::prepare_graph_request_with_worker_admission_recording(
        changed,
        bundles,
        runtime,
        None,
        admission,
        &GraphFailureSourceRecorder::new(),
    );
    assert!(
        matches!(rejected, Err(ProgramExecutionResponse::Failure { message })
        if message.contains("selected Runtime or primary program"))
    );
}

#[tokio::test]
async fn script_worker_console_subgrant_requires_original_live_owner_and_limits() {
    use runmat_execution::console::ConsoleLimits;
    use runmat_execution::resource::Capability;
    use runmat_runtime::context::{PortableConsoleHost, RuntimeContext};
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let foreign = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let mut request = request().await;
    let limits = ConsoleLimits {
        max_records: 4,
        max_text_bytes: 1024,
    };
    let (without_controls, _) = request
        .clone()
        .into_validated()
        .unwrap()
        .into_admitted_with_bundles();
    let capabilities = [Capability::GraphScriptWorkspaceV15].into_iter().collect();
    assert!(runmat_vm::SelectedScriptWorkerAdmission::for_selected_host(
        &runtime,
        &without_controls,
        &capabilities
    )
    .unwrap()
    .with_console(
        &runtime,
        &without_controls,
        Rc::new(PortableConsoleHost::new(limits).unwrap())
    )
    .is_err());
    request.invocation_controls = Some(runmat_execution_artifact::GraphInvocationControls {
        environment: Default::default(),
        console: Some(limits),
        current_folder: None,
        pool: None,
        num_threads: None,
        task_hooks: Vec::new(),
    });
    let (admitted, bundles) = request
        .into_validated()
        .unwrap()
        .into_admitted_with_bundles();
    let admission = || {
        runmat_vm::SelectedScriptWorkerAdmission::for_selected_host(
            &runtime,
            &admitted,
            &capabilities,
        )
        .unwrap()
    };
    let original = Rc::new(PortableConsoleHost::new(limits).unwrap());
    assert!(admission()
        .with_console(&foreign, &admitted, Rc::clone(&original))
        .is_err());
    let wrong = Rc::new(
        PortableConsoleHost::new(ConsoleLimits {
            max_records: 3,
            ..limits
        })
        .unwrap(),
    );
    assert!(admission()
        .with_console(&runtime, &admitted, wrong)
        .is_err());
    let grant = admission()
        .with_console(&runtime, &admitted, Rc::clone(&original))
        .unwrap();
    let replacement = Rc::new(PortableConsoleHost::new(limits).unwrap());
    assert!(grant
        .with_console(&runtime, &admitted, replacement)
        .is_err());
    let grant = admission()
        .with_console(&runtime, &admitted, Rc::clone(&original))
        .unwrap()
        .with_console(&runtime, &admitted, Rc::clone(&original))
        .unwrap();
    original.finish(true).unwrap();
    assert!(admission()
        .with_console(&runtime, &admitted, Rc::clone(&original))
        .is_err());
    let result = runmat_vm::prepare_graph_request_with_worker_admission_recording(
        admitted,
        bundles,
        runtime,
        None,
        grant,
        &runmat_vm::GraphFailureSourceRecorder::new(),
    );
    assert!(
        matches!(result, Err(ProgramExecutionResponse::Failure { message })
        if message.contains("captured Graph console"))
    );
}

use super::*;
use runmat_runtime::source_context::lease_source_context_in_context;
use runmat_runtime::workspace::BaseWorkspaceOwner;

const SOURCE: &str =
    "created = 42;\nfunction value = prepared_helper(input)\nvalue = input + 1;\nend\n";

/// Existing selected hosts need not implement the new producer. None of their
/// executable admission hooks may be used as a fallback for Script freezing.
#[cfg(not(target_arch = "wasm32"))]
struct ExistingHostWithoutScript;

#[cfg(not(target_arch = "wasm32"))]
impl DynamicEvalProductAdmission for ExistingHostWithoutScript {
    fn selected_semantic_source_binding(
        &self,
        _: &RuntimeContext,
        _: runmat_hir::FunctionId,
        _: &Arc<runmat_value::FunctionDefinitionOwner>,
    ) -> Result<runmat_value::BoundFunctionBinding, RuntimeError> {
        panic!("Script freeze invoked an unrelated semantic admission hook")
    }
    fn selected_source_output_arity(
        &self,
        _: &runmat_value::BoundFunctionBinding,
    ) -> Result<(usize, bool), RuntimeError> {
        panic!("Script freeze invoked output arity lookup")
    }
    fn requires_selected_product(
        &self,
        _: &runmat_vm::Bytecode,
        _: &FunctionRegistry,
    ) -> Result<bool, RuntimeError> {
        panic!("Script freeze invoked executable product selection")
    }
    fn admit(
        &self,
        _: &RuntimeContext,
        _: &RuntimeSourceLease,
        _: &str,
        _: Option<runmat_types::SourceId>,
        _: DynamicEvalCompileProduct,
        _: &FunctionRegistry,
    ) -> Result<AdmittedDynamicEval, RuntimeError> {
        panic!("Script freeze invoked publication or execution")
    }
    fn admit_pending_closure(
        &self,
        _: PendingClosureAdmissionRequest<'_>,
    ) -> Result<AdmittedPendingClosure, RuntimeError> {
        panic!("Script freeze invoked a closure admission hook")
    }
}

fn compile(lease: &RuntimeSourceLease, registry: &FunctionRegistry) -> DynamicEvalCompileProduct {
    runmat_vm::compile_dynamic_workspace_eval_product(
        "eval",
        SOURCE,
        &std::collections::HashMap::new(),
        registry,
        Some(lease.source_ref()),
        0,
    )
    .expect("compile the single issued script source")
    .expect("nonempty selected product")
}

#[test]
fn immutable_dynamic_preparation_preserves_exact_caller_generation() {
    runmat_gc::gc_test_context(|| {
        let runtime = RuntimeContext::new(Rc::new(
            runmat_runtime::execution::RuntimeExecutionService::new(),
        ));
        let workspace = BaseWorkspaceOwner::new();
        let evaluator = SessionSourceEvaluator::new(workspace.clone(), runtime.local_identity());
        let generation = evaluator.current_generation();
        let registry = generation.registry().unwrap();
        let workspace_revision = workspace.revision().unwrap();
        let lease = lease_source_context_in_context(&runtime, "prepared.m", None, SOURCE).unwrap();
        let admission = CoreDynamicEvalAdmission::new(Rc::downgrade(&evaluator), None, None, None);
        let prepared = admission
            .prepare_product(
                &runtime,
                &lease,
                SOURCE,
                None,
                compile(&lease, &registry),
                &registry,
            )
            .unwrap();
        let selected = runmat_vm::admit_executable_unit(&prepared.canonical_v3).unwrap();
        assert_eq!(
            selected.envelope().manifest.identity.entrypoint_kind,
            runmat_execution::ExecutableEntrypointKind::Script
        );
        assert!(prepared
            .primary
            .source_owner()
            .same_issuance(&prepared.source_owner));
        assert!(Rc::ptr_eq(&generation, &evaluator.current_generation()));
        assert!(Rc::ptr_eq(&registry, &generation.registry().unwrap()));
        assert!(registry.resolve_name("prepared_helper").is_none());
        assert_eq!(workspace.revision().unwrap(), workspace_revision);
        assert!(workspace.snapshot().unwrap().get("created").is_none());
        assert!(runtime.selected_graph_program().is_none());
        drop(prepared);
        assert!(Rc::ptr_eq(&generation, &evaluator.current_generation()));
        assert!(Rc::ptr_eq(&registry, &generation.registry().unwrap()));
        assert_eq!(workspace.revision().unwrap(), workspace_revision);
    });
}

#[test]
fn prepared_dynamic_publication_keeps_existing_provisional_rollback() {
    runmat_gc::gc_test_context(|| {
        let runtime = RuntimeContext::new(Rc::new(
            runmat_runtime::execution::RuntimeExecutionService::new(),
        ));
        let workspace = BaseWorkspaceOwner::new();
        let evaluator = SessionSourceEvaluator::new(workspace.clone(), runtime.local_identity());
        let generation = evaluator.current_generation();
        let registry = generation.registry().unwrap();
        let workspace_revision = workspace.revision().unwrap();
        let lease = lease_source_context_in_context(&runtime, "prepared.m", None, SOURCE).unwrap();
        let admission = CoreDynamicEvalAdmission::new(Rc::downgrade(&evaluator), None, None, None);
        let admitted = admission
            .admit(
                &runtime,
                &lease,
                SOURCE,
                None,
                compile(&lease, &registry),
                &registry,
            )
            .unwrap();
        let provisional = evaluator.current_generation();
        assert!(!Rc::ptr_eq(&generation, &provisional));
        assert!(admitted.runtime.selected_graph_program().is_some());
        // Publication admits code; it must not execute script assignments.
        assert!(workspace.snapshot().unwrap().get("created").is_none());
        drop(admitted);
        assert!(Rc::ptr_eq(&generation, &evaluator.current_generation()));
        // Rollback can replace the registry backing while retaining exact code
        // for escaped handles. It restores the original named generation and
        // invalidates deferred work that captured the failed generation.
        assert!(generation
            .registry()
            .unwrap()
            .resolve_name("prepared_helper")
            .is_none());
        let error = provisional
            .registry()
            .err()
            .expect("the provisional generation must be invalid");
        assert_eq!(
            error.identifier(),
            Some("RunMat:SourceEvaluation:GenerationInvalidated")
        );
        assert_eq!(workspace.revision().unwrap(), workspace_revision);
        assert!(workspace.snapshot().unwrap().get("created").is_none());
    });
}

struct UncalledForeign;

impl runmat_runtime::context::RuntimeForeignService for UncalledForeign {
    fn invoke(
        &self,
        _: RuntimeContext,
        _: runmat_runtime::context::ForeignCall,
    ) -> runmat_runtime::context::RuntimeServiceFuture<runmat_runtime::context::ForeignCallCompletion>
    {
        panic!("script freezing must not invoke the foreign service")
    }
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn selected_file_freeze_keeps_original_source_workspace_and_caller_authority() {
    runmat_gc::gc_test_context(|| {
        use runmat_execution::value::{GraphNode, InlineValue, ValueLimits, ValuePayload};
        use runmat_runtime::builtins::io::repl_fs::run::resolve_selected_run_source_in_context;
        use runmat_runtime::context::{RuntimeServicePorts, RuntimeWorkspaceService};
        use runmat_runtime::workspace::{BaseWorkspaceService, WorkspaceDelta};

        let _files = runmat_filesystem::provider_override_lock();
        let directory = tempfile::TempDir::new().unwrap();
        let path = directory.path().join("snapshot.m");
        let original = "created = input + 1; disp(created);\n";
        std::fs::write(&path, original).unwrap();
        let foreign: Rc<dyn runmat_runtime::context::RuntimeForeignService> =
            Rc::new(UncalledForeign);
        let workspace = BaseWorkspaceOwner::new();
        let base = Rc::new(BaseWorkspaceService::new(workspace.clone()));
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let console_limits = runmat_execution::console::ConsoleLimits {
            max_records: 4,
            max_text_bytes: 1024,
        };
        let console =
            Rc::new(runmat_runtime::context::PortableConsoleHost::new(console_limits).unwrap());
        let runtime = RuntimeContext::with_cancellation(
            Rc::new(runmat_runtime::execution::RuntimeExecutionService::new()),
            cancellation.token(),
        )
        .with_service_ports(
            RuntimeServicePorts::default()
                .with_workspace(base.clone())
                .with_base_workspace(base.clone())
                .with_foreign(foreign.clone())
                .with_host(console.clone()),
        );
        // Pin the issuer explicitly: the fixture verifies an exact policy
        // match, independently of the test process's default language mode.
        runtime.set_language_mode(runmat_runtime::context::RuntimeLanguageMode::RunMat);
        runtime
            .install_environment_snapshot(vec![("SCRIPT_FREEZE_ENV".into(), "at-freeze".into())])
            .unwrap();
        let evaluator = SessionSourceEvaluator::new(workspace.clone(), runtime.local_identity());
        let admission = CoreDynamicEvalAdmission::new(Rc::downgrade(&evaluator), None, None, None);
        let generation = evaluator.current_generation();
        let registry = generation.registry().unwrap();
        let selected = futures::executor::block_on(resolve_selected_run_source_in_context(
            &runtime,
            &runmat_value::Value::from(path.to_string_lossy().as_ref()),
        ))
        .unwrap();
        assert_eq!(selected.source().text, original);
        assert_eq!(
            selected.lease().source_ref().resolve_in(&runtime),
            Some(selected.lease().source_id())
        );
        let mut seed = WorkspaceDelta::new();
        seed.assign("input", runmat_value::Value::Num(7.)).unwrap();
        workspace.apply(seed).unwrap();
        let view = base
            .clone()
            .capture_dynamic_workspace_target_with_context(&runtime)
            .unwrap()
            .unwrap()
            .into_read_view();
        let mut later = WorkspaceDelta::new();
        later
            .assign("input", runmat_value::Value::Num(99.))
            .unwrap();
        workspace.apply(later).unwrap();
        // Selection already read the file. Freezing must use its issued text,
        // even if the file is subsequently replaced.
        std::fs::write(&path, "created = 999;\n").unwrap();
        let revision = workspace.revision().unwrap();
        let foreign_references = Rc::strong_count(&foreign);
        let default_port =
            runmat_vm::DynamicEvalAdmissionPort::new(Rc::new(ExistingHostWithoutScript));
        let refusal = default_port
            .freeze_selected_script_workspace(
                &runtime,
                &selected,
                selected.revision(),
                &view,
                &registry,
                ValueLimits::default(),
            )
            .err()
            .unwrap();
        assert_eq!(
            refusal.identifier.as_deref(),
            Some("RunMat:batch:ScriptCaptureUnavailable")
        );
        let port = runmat_vm::DynamicEvalAdmissionPort::new(Rc::new(admission.clone()));
        let frozen = port
            .freeze_selected_script_workspace(
                &runtime,
                &selected,
                selected.revision(),
                &view,
                &registry,
                ValueLimits::default(),
            )
            .unwrap();
        let wrong_caller = RuntimeContext::new(Rc::new(
            runmat_runtime::execution::RuntimeExecutionService::new(),
        ));
        assert!(frozen.check_issuing_context(&wrong_caller).is_err());
        frozen.check_issuing_context(&runtime).unwrap();
        let wrong_transfer = port
            .freeze_selected_script_workspace(
                &runtime,
                &selected,
                selected.revision(),
                &view,
                &registry,
                ValueLimits::default(),
            )
            .unwrap();
        use runmat_vm::materialize_selected_script_submission;
        assert!(materialize_selected_script_submission(
            Box::new(wrong_transfer),
            &wrong_caller,
            runmat_execution_artifact::ProgramTarget::portable("selected-script-worker-fixture")
        )
        .is_err());
        assert!(port
            .freeze_selected_script_workspace(
                &wrong_caller,
                &selected,
                selected.revision(),
                &view,
                &registry,
                ValueLimits::default()
            )
            .is_err());
        let other_base = Rc::new(BaseWorkspaceService::new(BaseWorkspaceOwner::new()));
        let other_runtime = wrong_caller.clone().with_service_ports(
            RuntimeServicePorts::default()
                .with_workspace(other_base.clone())
                .with_base_workspace(other_base.clone()),
        );
        let other_view = other_base
            .capture_dynamic_workspace_target_with_context(&other_runtime)
            .unwrap()
            .unwrap()
            .into_read_view();
        assert!(port
            .freeze_selected_script_workspace(
                &runtime,
                &selected,
                selected.revision(),
                &other_view,
                &registry,
                ValueLimits::default()
            )
            .is_err());
        let cancelled_materialization = port
            .freeze_selected_script_workspace(
                &runtime,
                &selected,
                selected.revision(),
                &view,
                &registry,
                ValueLimits::default(),
            )
            .unwrap();
        runtime
            .install_environment_snapshot(vec![("SCRIPT_FREEZE_ENV".into(), "later-caller".into())])
            .unwrap();
        let (request, receipt) = materialize_selected_script_submission(
            Box::new(frozen),
            &runtime,
            runmat_execution_artifact::ProgramTarget::portable("selected-script-worker-fixture"),
        )
        .unwrap();
        let captured_graph = request.graph.clone();
        let fields = captured_graph
            .named_workspace_fields(ValueLimits::default())
            .unwrap();
        assert_eq!(fields.len(), 1);
        assert_eq!(fields[0].name, "input");
        assert!(matches!(&captured_graph.nodes[fields[0].value.0 as usize],
            GraphNode::Leaf { value: ValuePayload::Inline(value) }
                if matches!(value.as_ref(), InlineValue::F64Bits(bits) if *bits == 7f64.to_bits())));
        let unit = runmat_vm::admit_executable_unit(&request.artifact.executable_bytes).unwrap();
        assert_eq!(unit.admitted_source_map().entries[0].text, original);
        assert_eq!(
            unit.admitted_source_map().entries[0].content_revision,
            *selected.revision()
        );
        assert_eq!(
            unit.envelope().manifest.identity.entrypoint_kind,
            runmat_execution::ExecutableEntrypointKind::Script
        );
        assert!(runmat_vm::selected_graph_execution_required_schema(
            &request.roots,
            &captured_graph,
            |_| panic!("script execution remains gated"),
            || panic!("script execution remains gated"),
        )
        .is_err());
        assert!(Rc::ptr_eq(&generation, &evaluator.current_generation()));
        assert!(Rc::ptr_eq(&registry, &generation.registry().unwrap()));
        assert!(Rc::ptr_eq(
            runtime.service_ports().foreign().unwrap(),
            &foreign
        ));
        // The production host entry uses this same real file chooser and Core
        // owner without publishing the Script's declarations or changing its
        // session's generation and foreign-service authority.
        let mut session = crate::RunMatSession::with_options(false, false).unwrap();
        let host_path = directory.path().join("host-snapshot.m");
        std::fs::write(&host_path, original).unwrap();
        let mut seed = WorkspaceDelta::new();
        seed.assign("input", runmat_value::Value::Num(7.)).unwrap();
        session.base_workspace.apply(seed).unwrap();
        let host_generation = session.source_evaluator.current_generation();
        let host_epoch = host_generation.epoch();
        let host_foreign = session.runtime_context.service_ports().foreign().cloned();
        let capture = futures::executor::block_on(session.capture_script_for_selected_host(
            &runmat_value::Value::from(host_path.to_string_lossy().as_ref()),
        ))
        .unwrap();
        assert!(Rc::ptr_eq(
            &host_generation,
            &session.source_evaluator.current_generation()
        ));
        assert!(host_generation.matches_epoch(&host_epoch));
        assert!(match (
            host_foreign.as_ref(),
            session.runtime_context.service_ports().foreign()
        ) {
            (Some(original), Some(current)) => Rc::ptr_eq(original, current),
            (None, None) => true,
            _ => false,
        });
        assert_eq!(
            session.get_variables().unwrap().get("input"),
            Some(&runmat_value::Value::Num(7.))
        );
        assert!(!session.get_variables().unwrap().contains_key("created"));
        capture
            .check_issuing_context(&session.selected_script_host_context().unwrap())
            .unwrap();
        drop(capture);
        session.dynamic_eval_enabled = false;
        let absent = directory.path().join("host-policy-must-not-select.m");
        let refused = futures::executor::block_on(session.capture_script_for_selected_host(
            &runmat_value::Value::from(absent.to_string_lossy().as_ref()),
        ))
        .err()
        .expect("disabled dynamic source cannot select a batch file");
        assert_eq!(refused.identifier(), Some("RunMat:DynamicEvalDisabled"));
        assert!(refused
            .message
            .contains("dynamic eval is disabled by host execution policy"));
        assert!(!session.get_variables().unwrap().contains_key("created"));
        session.dynamic_eval_enabled = true;
        futures::executor::block_on(session.close_gracefully()).unwrap();
        assert_eq!(Rc::strong_count(&foreign), foreign_references);
        assert!(runtime.selected_graph_program().is_none());
        assert_eq!(workspace.revision().unwrap(), revision);
        assert!(workspace.snapshot().unwrap().get("created").is_none());
        let wrong_revision = runmat_execution::Digest::sha256(b"created = 999;\n");
        assert!(port
            .freeze_selected_script_workspace(
                &runtime,
                &selected,
                &wrong_revision,
                &view,
                &registry,
                ValueLimits::default(),
            )
            .is_err());
        assert!(Rc::ptr_eq(&generation, &evaluator.current_generation()));
        assert!(Rc::ptr_eq(
            runtime.service_ports().foreign().unwrap(),
            &foreign
        ));
        // The authentic opaque producer now uses the canonical request builder.
        assert_eq!(
            request.schema_version,
            runmat_execution::value::GRAPH_REQUEST_SCHEMA_V15
        );
        assert_eq!(request.requested_outputs, 0);
        assert!(request.assignment.is_none() && request.job_id.is_none());
        assert_eq!(
            request.invocation_controls.as_ref().unwrap().console,
            Some(console_limits)
        );
        assert_eq!(
            request
                .invocation_controls
                .as_ref()
                .unwrap()
                .environment
                .entries(),
            &[("SCRIPT_FREEZE_ENV".into(), "at-freeze".into())]
        );
        assert!(request.scheduler_callable().is_err());
        assert!(
            request.project_runtime_policy.is_none(),
            "materialization cannot invent project policy from caller or worker settings"
        );
        assert_eq!(
            request
                .recipe
                .program_revision
                .environment()
                .compatibility_mode,
            runmat_execution::LanguageCompatibilityMode::RunMat
        );
        let policy = runmat_config::runtime::ClusterRuntimePolicy::from_project_document(
            "[runtime.language]\ncompat = \"runmat\"\n",
            runmat_config::document::RunmatConfigFormat::Toml,
        )
        .unwrap();
        assert_eq!(
            policy.language.compat,
            runmat_config::runtime::LanguageCompatMode::RunMat
        );
        let incompatible = runmat_config::runtime::ClusterRuntimePolicy::from_project_document(
            "[runtime.language]\ncompat = \"strict\"\n",
            runmat_config::document::RunmatConfigFormat::Toml,
        )
        .unwrap();
        assert_eq!(
            incompatible.language.compat,
            runmat_config::runtime::LanguageCompatMode::Strict
        );
        assert_eq!(
            crate::cluster_settings::prepare_graph_for_cluster(request.clone(), &incompatible)
                .unwrap_err(),
            "compiled program language differs from project-only cluster policy; recompile for the cluster target before submitting"
        );
        let request = crate::cluster_settings::prepare_graph_for_cluster(request, &policy).unwrap();
        crate::cluster_settings::validate_graph_policy(&request).unwrap();
        assert_eq!(
            request.schema_version,
            runmat_execution::value::GRAPH_REQUEST_SCHEMA_V15
        );
        let validated = request.into_validated().unwrap();
        let response_authority = validated.response_authority().unwrap();
        let (admitted, bundles) = validated.into_admitted_with_bundles();
        let host = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let response = host.block_on(async {
            let driver = Rc::new(runmat_runtime::context::RuntimeLocalTaskSupervisor::new());
            let worker_parent = runtime.clone().with_service_ports(
                runtime
                    .service_ports()
                    .clone()
                    .with_local_tasks(driver.submission_port(runtime.local_identity())),
            );
            driver
                .participate_foreground(async {
                    let capabilities =
                        [runmat_execution::resource::Capability::GraphScriptWorkspaceV15]
                            .into_iter()
                            .collect();
                    let admission = runmat_vm::SelectedScriptWorkerAdmission::for_selected_host(
                        &worker_parent,
                        &admitted,
                        &capabilities,
                    )
                    .unwrap()
                    .with_console(&worker_parent, &admitted, Rc::clone(&console))
                    .unwrap();
                    let (prepared, cleanup) =
                        runmat_vm::prepare_graph_request_with_worker_admission_recording(
                            admitted,
                            bundles,
                            worker_parent,
                            None,
                            admission,
                            &runmat_vm::GraphFailureSourceRecorder::new(),
                        )
                        .unwrap_or_else(|response| {
                            panic!("worker preparation refused: {response:?}")
                        });
                    assert_eq!(cleanup.len(), 1);
                    let identity = cleanup
                        .with_unit_context(0, |context| async move { context.local_identity() })
                        .await
                        .unwrap();
                    assert_ne!(identity, runtime.local_identity());
                    runmat_vm::execute_prepared_graph_request(prepared).await
                })
                .await
                .unwrap()
        });
        response_authority.validate_response(&response).unwrap();
        let transcript = console.finish(true).unwrap();
        assert!(transcript
            .records()
            .iter()
            .any(|record| record.text.contains('8')));
        assert!(
            console.finish(true).is_err(),
            "the existing owner is sealed exactly once by its host"
        );
        let runmat_execution_artifact::ProgramExecutionResponse::GraphSuccess {
            graph: worker_graph,
        } = response
        else {
            panic!("real Script worker did not return a named success: {response:?}")
        };
        assert_eq!(workspace.revision().unwrap(), revision);
        assert!(workspace.snapshot().unwrap().get("created").is_none());
        assert_eq!(
            workspace.snapshot().unwrap().get("input"),
            Some(&runmat_value::Value::Num(99.))
        );
        assert!(matches!(
            receipt.decode_in_context(&runtime, &captured_graph),
            Err(runmat_runtime::execution::ExecutionServiceError::InvalidOutputContract)
        ));
        assert!(matches!(
            receipt.decode_in_context(&wrong_caller, &captured_graph),
            Err(runmat_runtime::execution::ExecutionServiceError::ForeignScope)
        ));
        assert!(matches!(
            receipt.decode_workspace_in_context(&wrong_caller, &captured_graph),
            Err(runmat_runtime::execution::ExecutionServiceError::ForeignScope)
        ));
        let decoded = receipt
            .decode_workspace_in_context(&runtime, &worker_graph)
            .unwrap();
        assert_eq!(decoded.get("input"), Some(&runmat_value::Value::Num(7.)));
        assert_eq!(decoded.get("created"), Some(&runmat_value::Value::Num(8.)));
        let empty_graph = runmat_execution::value::PayloadGraph {
            roots: vec![runmat_execution::value::GraphNodeRef(0)],
            nodes: vec![GraphNode::Struct { fields: Vec::new() }],
        };
        let empty = receipt
            .decode_workspace_in_context(&runtime, &empty_graph)
            .unwrap();
        assert!(runmat_runtime::workspace::WorkspaceCompletionSource::is_empty(&empty));
        let positional_graph = runmat_execution::value::PayloadGraph {
            roots: vec![runmat_execution::value::GraphNodeRef(0)],
            nodes: vec![GraphNode::Leaf {
                value: ValuePayload::Inline(Box::new(InlineValue::F64Bits(1f64.to_bits()))),
            }],
        };
        assert!(receipt
            .decode_workspace_in_context(&runtime, &positional_graph)
            .is_err());
        let target = base
            .clone()
            .capture_dynamic_workspace_target_with_context(&runtime)
            .unwrap()
            .unwrap();
        assert!(decoded
            .apply_to_target_in_context(&wrong_caller, &target)
            .is_err());
        decoded
            .apply_to_target_in_context(&runtime, &target)
            .unwrap();
        assert_eq!(
            workspace.snapshot().unwrap().get("input"),
            Some(&runmat_value::Value::Num(7.))
        );
        assert_eq!(
            workspace.snapshot().unwrap().get("created"),
            Some(&runmat_value::Value::Num(8.))
        );
        // The same issued completion cannot be replayed after publication.
        assert!(decoded
            .apply_to_target_in_context(&runtime, &target)
            .is_err());
        let mut invalid_names = captured_graph.clone();
        let GraphNode::Struct { fields } =
            &mut invalid_names.nodes[invalid_names.roots[0].0 as usize]
        else {
            panic!("named root")
        };
        fields[0].name = "end".into();
        assert!(receipt
            .decode_workspace_in_context(&runtime, &invalid_names)
            .is_err());
        // Scope rejection precedes inspection of malformed names.
        assert!(matches!(
            receipt.decode_workspace_in_context(&wrong_caller, &invalid_names),
            Err(runmat_runtime::execution::ExecutionServiceError::ForeignScope)
        ));
        drop(decoded);
        drop(receipt);
        assert_eq!(Rc::strong_count(&foreign), foreign_references);
        cancellation.cancel(runmat_execution::CancellationReason::User);
        let cancelled_transfer = materialize_selected_script_submission(
            Box::new(cancelled_materialization),
            &runtime,
            runmat_execution_artifact::ProgramTarget::portable("selected-script-worker-fixture"),
        )
        .err()
        .unwrap();
        assert!(
            runmat_runtime::runtime_error::error_has_control_cancellation_origin(
                &cancelled_transfer
            )
        );
        let cancelled = port
            .freeze_selected_script_workspace(
                &runtime,
                &selected,
                selected.revision(),
                &view,
                &registry,
                ValueLimits::default(),
            )
            .err()
            .expect("cancelled freeze must refuse");
        assert!(runmat_runtime::runtime_error::error_has_control_cancellation_origin(&cancelled));
        assert!(Rc::ptr_eq(&generation, &evaluator.current_generation()));
        assert!(Rc::ptr_eq(
            runtime.service_ports().foreign().unwrap(),
            &foreign
        ));
    });
}

use super::*;

#[test]
fn cloned_ports_share_composition_without_sharing_workspace_projection() {
    let original = RuntimeServicePorts::default();
    let workspace: Rc<dyn RuntimeWorkspaceService> = Rc::new(ValueOnlyWorkspace::default());
    let caller = original.clone().with_workspace(Rc::clone(&workspace));
    assert!(Rc::ptr_eq(&original.shared, &caller.shared));
    assert!(original.workspace().is_none());
    assert!(Rc::ptr_eq(caller.workspace().unwrap(), &workspace));

    let cleared = caller.clone().without_workspace();
    assert!(Rc::ptr_eq(&caller.shared, &cleared.shared));
    assert!(cleared.workspace().is_none());
    assert!(caller.workspace().is_some());

    let foreign: Rc<dyn RuntimeForeignService> = Rc::new(crate::foreign::ForeignRuntime::new(
        crate::foreign::ForeignPlatform::Native,
    ));
    let foreign_ports = caller.clone().with_foreign(Rc::clone(&foreign));
    let callback_ports = foreign_ports.clone().without_foreign();
    assert!(Rc::ptr_eq(&caller.shared, &foreign_ports.shared));
    assert!(Rc::ptr_eq(&foreign_ports.shared, &callback_ports.shared));
    assert!(Rc::ptr_eq(foreign_ports.foreign().unwrap(), &foreign));
    assert!(callback_ports.foreign().is_none());
    assert!(!foreign_ports.same_device_route_owners(&callback_ports));

    let successor = caller.clone().without_timing();
    assert!(!Rc::ptr_eq(&caller.shared, &successor.shared));
    assert!(successor.timing().is_err());
    assert!(caller.timing().is_ok());
    assert!(Rc::ptr_eq(successor.workspace().unwrap(), &workspace));
    assert_eq!(
        std::mem::size_of::<RuntimeServicePorts>(),
        std::mem::size_of::<Rc<ServicePortSnapshot>>()
            + std::mem::size_of::<Option<Rc<dyn RuntimeWorkspaceService>>>()
            + std::mem::size_of::<Option<Rc<dyn RuntimeForeignService>>>(),
    );
}

#[test]
fn optional_whole_work_defaults_are_typed_and_do_not_hide_spoofed_errors() {
    use runmat_execution::*;
    struct DefaultSelector;
    struct SpoofSelector;
    macro_rules! graph_only {
        () => {
            fn plan(&self, _: PlacementPlanRequest) -> Result<PlacementDecision, RuntimeError> {
                panic!("not part of optional whole-work selection")
            }
            fn observe(&self, _: PlacementFeedback) -> Result<(), RuntimeError> {
                Ok(())
            }
            fn invalidate(&self, _: PlacementInvalidation) {}
        };
    }
    impl RuntimePlacementService for DefaultSelector {
        graph_only!();
    }
    impl RuntimePlacementService for SpoofSelector {
        graph_only!();
        fn select_whole_work(
            &self,
            _: WholeWorkPlacementRequest,
        ) -> Result<RuntimeWholeWorkSelection, RuntimeError> {
            Err(crate::build_runtime_error("custom ordinary failure")
                .with_identifier("RunMat:Placement:Unavailable")
                .build())
        }
        fn select_whole_work_borrowed_managed(
            &self,
            _: WholeWorkPlacementRequestRef<'_>,
        ) -> Result<RuntimeManagedWholeWorkSelection, RuntimeError> {
            Err(crate::build_runtime_error("custom managed failure")
                .with_identifier("RunMat:Placement:InsufficientResourceEvidence")
                .build())
        }
    }
    let digest = Digest::sha256(b"optional-whole-work-default-fixture");
    let request = WholeWorkPlacementRequest {
        signature: PlacementSignature {
            region: None,
            operation: "optional.default.fixture".into(),
            runtime_facts: digest,
            provider_provenance: None,
            graph_output_authority: None,
            revision: PlacementRevision {
                program: None,
                catalog: digest,
                compiler: digest,
                authority: PlacementExecutionAuthorityRevision::HostService(digest),
                policy: digest,
            },
        },
        constraint: WholeWorkConstraint::AnyLegal,
        candidates: Vec::new(),
        resources: PlacementResourceSnapshot::default(),
        deterministic: true,
        require_transactional_results: true,
    };
    assert!(DefaultSelector
        .try_select_whole_work(request.clone())
        .unwrap()
        .is_none());
    assert!(DefaultSelector
        .try_select_whole_work_borrowed_managed(request.as_ref())
        .unwrap()
        .is_none());
    assert!(
        matches!(SpoofSelector.try_select_whole_work(request.clone()), Err(error) if error.message == "custom ordinary failure")
    );
    assert!(
        matches!(SpoofSelector.try_select_whole_work_borrowed_managed(request.as_ref()), Err(error) if error.message == "custom managed failure")
    );
}

#[derive(Default)]
struct ValueOnlyWorkspace {
    assignments: std::cell::Cell<usize>,
}

impl RuntimeWorkspaceService for ValueOnlyWorkspace {
    fn lookup(&self, _name: &str) -> Option<Value> {
        None
    }

    fn snapshot(&self) -> Vec<(String, Value)> {
        Vec::new()
    }

    fn global_names(&self) -> Vec<String> {
        Vec::new()
    }

    fn assign(&self, _name: &str, _value: Value) -> Result<(), RuntimeError> {
        self.assignments.set(self.assignments.get() + 1);
        Ok(())
    }

    fn clear(&self) -> Result<(), RuntimeError> {
        Ok(())
    }

    fn remove(&self, _name: &str) -> Result<(), RuntimeError> {
        Ok(())
    }
}

#[test]
fn value_only_workspace_cannot_claim_global_namespace_authority() {
    let workspace = ValueOnlyWorkspace::default();
    let context = RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let failures = [
        workspace.base_global_binding_names().unwrap_err(),
        workspace.is_base_global_binding("g").unwrap_err(),
        workspace.bind_base_global("g").unwrap_err(),
        workspace.unbind_base_global("g").unwrap_err(),
        workspace
            .assign_base_local("g", Value::Num(1.0))
            .unwrap_err(),
        workspace.declare_global_binding(0, "g").unwrap_err(),
        workspace
            .bind_base_global_with_context(&context, "g")
            .unwrap_err(),
        workspace
            .unbind_base_global_with_context(&context, "g")
            .unwrap_err(),
        workspace
            .assign_base_local_with_context(&context, "g", Value::Num(1.0))
            .unwrap_err(),
        workspace
            .declare_global_binding_with_context(&context, 0, "g")
            .unwrap_err(),
        workspace
            .declare_legacy_global_binding_with_context(&context, 0, "g")
            .unwrap_err(),
    ];

    assert!(failures.iter().all(|error| {
        error.identifier() == Some(RuntimeCapabilityError::IDENTIFIER)
            && error
                .message()
                .contains(RuntimeCapability::BaseWorkspace.as_str())
    }));
    assert_eq!(workspace.assignments.get(), 0);
}

#[test]
fn third_party_placement_service_has_no_invented_observation() {
    struct ExternalPlacement;
    impl RuntimePlacementService for ExternalPlacement {
        fn plan(
            &self,
            _: runmat_execution::PlacementPlanRequest,
        ) -> Result<runmat_execution::PlacementDecision, RuntimeError> {
            unreachable!("observation lookup does not plan")
        }
        fn observe(&self, _: runmat_execution::PlacementFeedback) -> Result<(), RuntimeError> {
            unreachable!("observation lookup does not submit feedback")
        }
        fn invalidate(&self, _: runmat_execution::PlacementInvalidation) {}
    }
    let digest = runmat_execution::Digest::sha256(b"revision");
    let signature = runmat_execution::PlacementSignature {
        region: None,
        operation: "route".into(),
        runtime_facts: digest,
        provider_provenance: None,
        graph_output_authority: None,
        revision: runmat_execution::PlacementRevision {
            program: None,
            catalog: digest,
            compiler: digest,
            authority: runmat_execution::PlacementExecutionAuthorityRevision::Provider(digest),
            policy: digest,
        },
    };
    assert_eq!(
        ExternalPlacement.observed_candidate_duration(
            &signature,
            "provider.route",
            runmat_execution::ExecutionCandidateKind::ProviderGraph,
        ),
        runmat_execution::CandidateObservationEvidence::Unavailable(
            runmat_execution::CandidateCostUnavailable::NoObservations,
        )
    );
}

#[test]
fn absent_ports_report_stable_typed_capabilities() {
    fn missing<T>(result: Result<T, RuntimeCapabilityError>) -> RuntimeCapabilityError {
        match result {
            Ok(_) => panic!("expected absent runtime port"),
            Err(error) => error,
        }
    }
    let ports = RuntimeServicePorts::default();
    let failures = [
        missing(ports.require_builtin("resolve builtin")),
        missing(ports.require_call("invoke")),
        missing(ports.require_workspace("lookup")),
        missing(ports.require_base_workspace("base workspace projection")),
        missing(ports.require_object("class lookup")),
        missing(ports.require_host("console write")),
        missing(ports.require_http("HTTP request")),
        missing(ports.require_preferences("read preference")),
        missing(ports.require_user_path("hydrate user path")),
        missing(ports.require_error("report error")),
        missing(ports.require_acceleration("resident operation")),
        missing(ports.require_placement("placement plan")),
        missing(ports.require_native("load library")),
        missing(ports.require_foreign("foreign call")),
        missing(ports.require_parallel("parfor")),
        missing(ports.require_distributed("distributed array")),
        missing(ports.require_collective("SPMD barrier")),
        missing(ports.require_local_tasks("schedule callback")),
        missing(ports.require_source_evaluation("evaluate session source")),
        missing(ports.require_graphics_presentation("flush graphics")),
        missing(ports.require_program("freeze callable")),
        missing(ports.require_analysis("materialize signal")),
    ];
    assert_eq!(
        failures
            .iter()
            .map(|failure| failure.capability)
            .collect::<Vec<_>>(),
        vec![
            RuntimeCapability::Builtin,
            RuntimeCapability::Call,
            RuntimeCapability::Workspace,
            RuntimeCapability::BaseWorkspace,
            RuntimeCapability::Object,
            RuntimeCapability::Host,
            RuntimeCapability::Http,
            RuntimeCapability::Preferences,
            RuntimeCapability::UserPath,
            RuntimeCapability::Error,
            RuntimeCapability::Acceleration,
            RuntimeCapability::Placement,
            RuntimeCapability::Native,
            RuntimeCapability::Foreign,
            RuntimeCapability::Parallel,
            RuntimeCapability::Distributed,
            RuntimeCapability::Collective,
            RuntimeCapability::LocalTasks,
            RuntimeCapability::SourceEvaluation,
            RuntimeCapability::GraphicsPresentation,
            RuntimeCapability::Program,
            RuntimeCapability::Analysis,
        ]
    );
    assert!(failures.iter().all(|failure| {
        failure.clone().into_runtime_error().identifier()
            == Some(RuntimeCapabilityError::IDENTIFIER)
    }));
}

#[test]
fn parallel_lab_does_not_inherit_cloned_parent_graphics_authority() {
    struct ParentGraphics;
    impl RuntimeGraphicsPresentationService for ParentGraphics {
        fn flush(
            &self,
            _: super::super::GraphicsFlushRequest,
        ) -> std::pin::Pin<Box<dyn super::super::RuntimeGraphicsFlushOperation>> {
            panic!("a cloned lab must never submit the parent's graphics request")
        }
    }

    let parent = super::super::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_service_ports(
        RuntimeServicePorts::default().with_graphics_presentation(std::rc::Rc::new(ParentGraphics)),
    );
    assert!(parent.service_ports().graphics_presentation().is_some());
    let lab = parent
        .fork_parallel_lab(parent.service_ports().clone())
        .expect("idle session fork");
    assert!(lab.service_ports().graphics_presentation().is_none());
    assert_eq!(
        lab.service_ports()
            .require_graphics_presentation("drawnow")
            .err()
            .map(|error| error.capability),
        Some(RuntimeCapability::GraphicsPresentation)
    );
    assert!(parent.service_ports().graphics_presentation().is_some());
}

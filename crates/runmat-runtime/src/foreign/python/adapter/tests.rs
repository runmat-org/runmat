use runmat_value::{HandleRef, ObjectInstance};

fn rooted(arguments: Vec<Value>) -> crate::call::RootedFunctionArguments {
    crate::call::RootedFunctionArguments::ordinary(
        crate::execution::RootedValues::new(arguments).unwrap(),
    )
}

impl super::PythonAdapter {
    fn retained_values(&self) -> Option<Vec<runmat_value::Value>> {
        let mut values = Vec::new();
        crate::foreign::ForeignAdapter::visit_retained_values(self, &mut |value| {
            values.push(value.clone());
            Some(())
        })?;
        Some(values)
    }
}
#[test]
fn retained_queue_values_disappear_on_queue_cancellation_and_callbacks_fail_closed() {
    let adapter = super::PythonAdapter::new(super::ForeignHandleRegistry::default()).unwrap();
    let (reply, _receiver) = tokio::sync::oneshot::channel();
    adapter
        .nested_isolated_calls
        .borrow_mut()
        .push_back(super::NestedPythonCall {
            call: crate::context::ForeignCall {
                adapter: "python".into(),
                symbol: "pending".into(),
                arguments: rooted(vec![runmat_value::Value::String(
                    "retained-argument".into(),
                )]),
                requested_outputs: 1,
            },
            reply,
            ownership: Rc::new(()),
        });
    assert_eq!(
        adapter.retained_values(),
        Some(vec![runmat_value::Value::String(
            "retained-argument".into()
        )])
    );
    adapter.nested_isolated_calls.borrow_mut().clear();
    assert_eq!(adapter.retained_values(), Some(vec![]));
    let foreign: std::rc::Rc<dyn crate::context::RuntimeForeignService> = std::rc::Rc::new(
        crate::foreign::ForeignRuntime::new(crate::foreign::ForeignPlatform::Native),
    );
    adapter.callbacks.borrow_mut().insert(
        1,
        super::PythonCallbackRegistration {
            callback: crate::call::RetainedCallableTarget::Direct(
                crate::execution::RetainedValueReadLease::prepare_owned(
                    runmat_value::Value::String("nested-capture".into()),
                    &crate::context::RuntimeContext::new(std::rc::Rc::new(
                        crate::execution::RuntimeExecutionService::new(),
                    )),
                )
                .expect("root callback test value"),
            ),
            context: crate::context::RuntimeContext::new(std::rc::Rc::new(
                crate::execution::RuntimeExecutionService::new(),
            )),
            foreign: std::rc::Rc::downgrade(&foreign),
        },
    );
    assert!(
        adapter.retained_values().is_none(),
        "callback context services must not be mistaken for an empty root set"
    );
    adapter.callbacks.borrow_mut().clear();
    assert_eq!(adapter.retained_values(), Some(vec![]));
}

#[test]
fn in_process_callback_registration_roots_captures_until_last_owner_retires() {
    runmat_gc::gc_test_context(|| {
        let initial = runmat_gc::gc_allocate_rooted(Value::String("captured".into()))
            .expect("allocate rooted capture");
        let handle = initial.handle();
        let callback = Value::Closure(runmat_value::Closure::from_data(
            runmat_value::ClosureData {
                lexical_environment: None,
                function_name: "callback_target".into(),
                binding: None,
                source_role: runmat_types::FunctionSourceRole::Unknown,
                source_file: None,
                captures: vec![Value::HandleObject(HandleRef {
                    class_name: "CallbackCapture".into(),
                    target: handle,
                    valid: true,
                })]
                .into(),
            },
        ));
        let foreign = Rc::new(ForeignRuntime::new(ForeignPlatform::Native));
        let adapter = PythonAdapter::new(foreign.handles().clone()).expect("create adapter");
        let context = context(foreign);
        let PythonValue::Callback(id) = adapter
            .argument_to_python(&context, callback.into())
            .expect("register callback")
        else {
            panic!("callable argument must publish a callback token");
        };
        initial.unroot().expect("transfer capture root to callback");

        runmat_gc::gc_collect_major().expect("collect with registered callback");
        assert!(runmat_gc::gc_clone_value(&handle).is_ok());
        let registration = adapter
            .callbacks
            .borrow()
            .get(&id)
            .cloned()
            .expect("registration");
        let request = foreign_callback_request(&context, &registration.callback, vec![], 1)
            .expect("use rooted callable");
        let crate::call::descriptor::CallableTarget::CapturedResolved { closure, .. } =
            &request.descriptor().target
        else {
            panic!("registered callback lost its closure");
        };
        assert!(matches!(
            closure.as_closure().captures.as_slice(),
            [Value::HandleObject(_)]
        ));
        drop(request);
        drop(adapter);

        runmat_gc::gc_collect_major().expect("collect with callback invocation owner");
        assert!(runmat_gc::gc_clone_value(&handle).is_ok());
        drop(registration);
        runmat_gc::gc_collect_major().expect("collect after callback owner retires");
        assert!(runmat_gc::gc_clone_value(&handle).is_err());
    });
}

#[test]
fn rejected_later_argument_retires_only_unpublished_callback_captures() {
    runmat_gc::gc_test_context(|| {
        let published = runmat_gc::gc_allocate_rooted(Value::String("published".into()))
            .expect("allocate published capture");
        let unpublished = runmat_gc::gc_allocate_rooted(Value::String("unpublished".into()))
            .expect("allocate unpublished capture");
        let published_handle = published.handle();
        let unpublished_handle = unpublished.handle();
        let callback = |handle| {
            Value::Closure(runmat_value::Closure::from_data(
                runmat_value::ClosureData {
                    lexical_environment: None,
                    function_name: "callback_target".into(),
                    binding: None,
                    source_role: runmat_types::FunctionSourceRole::Unknown,
                    source_file: None,
                    captures: vec![Value::HandleObject(HandleRef {
                        class_name: "CallbackCapture".into(),
                        target: handle,
                        valid: true,
                    })]
                    .into(),
                },
            ))
        };
        let foreign = Rc::new(ForeignRuntime::new(ForeignPlatform::Native));
        let adapter = PythonAdapter::new(foreign.handles().clone()).expect("create adapter");
        let context = context(foreign);
        let mut admitted = CallbackAdmission::new(&adapter.callbacks);
        let published_arguments = admitted
            .convert_arguments(&adapter, &context, vec![callback(published_handle)])
            .expect("admit published callback");
        let [PythonValue::Callback(published_id)] = published_arguments.as_slice() else {
            panic!("expected callback token");
        };
        let published_id = *published_id;
        admitted.publish();
        published.unroot().expect("transfer published root");

        let mut rejected = CallbackAdmission::new(&adapter.callbacks);
        rejected
            .convert_arguments(
                &adapter,
                &context,
                vec![callback(unpublished_handle), Value::output_list(Vec::new())],
            )
            .expect_err("later transient argument must reject the call");
        unpublished.unroot().expect("transfer unpublished root");
        runmat_gc::gc_collect_major().expect("collect while admission still owns callback");
        assert!(runmat_gc::gc_clone_value(&unpublished_handle).is_ok());
        drop(rejected);

        assert_eq!(adapter.callbacks.borrow().len(), 1);
        assert!(adapter.callbacks.borrow().contains_key(&published_id));
        runmat_gc::gc_collect_major().expect("collect after rejected admission");
        assert!(runmat_gc::gc_clone_value(&unpublished_handle).is_err());
        assert!(runmat_gc::gc_clone_value(&published_handle).is_ok());
        drop(adapter);
        runmat_gc::gc_collect_major().expect("collect after published adapter teardown");
        assert!(runmat_gc::gc_clone_value(&published_handle).is_err());
    });
}
use super::*;
use crate::execution::RuntimeExecutionService;
use crate::foreign::{ForeignPlatform, ForeignRuntime};

fn only_output(sequence: crate::execution::RootedValueSequence) -> Value {
    sequence.with_owned_sequence(|sequence| {
        sequence
            .into_output_storage()
            .try_into_first()
            .expect("one unique output")
            .expect("one output")
    })
}

#[test]
fn flattened_item_arguments_preserve_selector_and_value_boundaries() {
    assert!(matches!(
        python_indices(vec![Value::Num(2.0)]).expect("one index"),
        PythonValue::Unsigned(1)
    ));
    let PythonValue::Tuple(indices) =
        python_indices(vec![Value::Num(2.0), Value::Num(4.0)]).expect("two indices")
    else {
        panic!("multiple indices must remain a tuple");
    };
    assert!(matches!(
        indices.as_slice(),
        [PythonValue::Unsigned(1), PythonValue::Unsigned(3)]
    ));
    assert!(python_indices(Vec::new()).is_err());

    let (indices, assigned) = split_item_assignment_arguments(vec![
        Value::Num(2.0),
        Value::Num(4.0),
        Value::String("assigned".into()),
    ])
    .expect("assignment arguments");
    assert_eq!(indices, vec![Value::Num(2.0), Value::Num(4.0)]);
    assert_eq!(assigned, Value::String("assigned".into()));
    assert!(split_item_assignment_arguments(Vec::new()).is_err());
    assert!(split_item_assignment_arguments(vec![Value::Num(1.0)]).is_err());
}

fn context(foreign: Rc<ForeignRuntime>) -> RuntimeContext {
    RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_service_ports(crate::context::RuntimeServicePorts::default().with_foreign(foreign))
}

fn adapter() -> Option<(Rc<ForeignRuntime>, Rc<PythonAdapter>)> {
    if discover_python(&PythonDiscoveryRequest::default()).is_err() {
        return None;
    }
    let foreign = Rc::new(ForeignRuntime::new(ForeignPlatform::Native));
    let adapter = PythonAdapter::new(foreign.handles().clone()).expect("create adapter");
    foreign
        .register_adapter(adapter.clone())
        .expect("register adapter");
    Some((foreign, adapter))
}

#[test]
fn qualified_calls_and_object_members_use_one_identity_registry() {
    let Some((foreign, adapter)) = adapter() else {
        return;
    };
    let context = context(foreign);
    let object = only_output(
        futures::executor::block_on(adapter.invoke(
            context.clone(),
            ForeignCall {
                adapter: PYTHON_ADAPTER_ID.into(),
                symbol: "invoke_qualified".into(),
                arguments: rooted(vec![Value::String("py.types.SimpleNamespace".into())]),
                requested_outputs: 1,
            },
        ))
        .into_invoked_result()
        .expect("construct Python object"),
    );
    let Value::Foreign(reference) = object else {
        panic!("expected Python foreign reference");
    };
    futures::executor::block_on(adapter.invoke(
        context.clone(),
        ForeignCall {
            adapter: PYTHON_ADAPTER_ID.into(),
            symbol: "set_member".into(),
            arguments: rooted(vec![
                Value::Foreign(reference.clone()),
                Value::String("answer".into()),
                Value::Int(runmat_value::IntValue::I32(42)),
            ]),
            requested_outputs: 0,
        },
    ))
    .into_invoked_result()
    .expect("set Python attribute");
    let answer = only_output(
        futures::executor::block_on(adapter.invoke(
            context,
            ForeignCall {
                adapter: PYTHON_ADAPTER_ID.into(),
                symbol: "get_member".into(),
                arguments: rooted(vec![
                    Value::Foreign(reference),
                    Value::String("answer".into()),
                ]),
                requested_outputs: 1,
            },
        ))
        .into_invoked_result()
        .expect("get Python attribute"),
    );
    assert_eq!(answer, Value::Int(runmat_value::IntValue::I64(42)));
}

#[test]
fn environment_status_does_not_start_python() {
    let Some((_foreign, adapter)) = adapter() else {
        return;
    };
    let Value::Object(environment) = adapter.status_value(None).expect("read status") else {
        panic!("expected PythonEnvironment");
    };
    assert_eq!(
        environment.class_name().display_name(),
        "py.PythonEnvironment"
    );
    assert_eq!(
        environment.property("Status"),
        Some(&Value::String("NotLoaded".into()))
    );
    let context = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let later = adapter
        .status_value(Some(&context))
        .expect("read status in supplied context");
    validate_environment(
        &adapter.handles,
        &adapter.host_identity,
        &[Value::Object(environment)],
    )
    .unwrap();
    validate_environment(&adapter.handles, &adapter.host_identity, &[later]).unwrap();
    assert!(!adapter.is_running());
}

#[test]
fn environment_control_rejects_synthetic_cross_registry_and_stale_values() {
    let adapter = PythonAdapter::new(ForeignHandleRegistry::default()).unwrap();
    let original = adapter.status_value(None).unwrap();
    let Value::Object(original_object) = &original else {
        panic!("expected PythonEnvironment");
    };
    assert!(original_object.foreign_host_control().is_some());
    let mut synthetic =
        runmat_value::UnboundedObjectBuilder::new(runmat_builtins::PYTHON_ENVIRONMENT_CLASS);
    for entry in original_object.properties().entries() {
        synthetic.insert_text(entry.key().clone(), entry.value().clone());
    }
    let synthetic = synthetic.finish();
    assert_eq!(
        validate_environment(
            &adapter.handles,
            &adapter.host_identity,
            &[Value::Object(synthetic)]
        )
        .unwrap_err()
        .identifier(),
        Some("RunMat:Foreign:InvalidCall")
    );
    let other = PythonAdapter::new(ForeignHandleRegistry::default()).unwrap();
    let other_status = other.status_value(None).unwrap();
    assert_eq!(
        validate_environment(
            &other.handles,
            &other.host_identity,
            std::slice::from_ref(&original)
        )
        .unwrap_err()
        .identifier(),
        Some("RunMat:Foreign:HandleMetadataMismatch")
    );
    validate_environment(&other.handles, &other.host_identity, &[other_status]).unwrap();

    let mut out_of_process = adapter.configuration.borrow().clone();
    out_of_process.execution_mode = PythonExecutionMode::OutOfProcess;
    adapter.configure(out_of_process).unwrap();
    assert_eq!(
        validate_environment(&adapter.handles, &adapter.host_identity, &[original])
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:StaleHandle")
    );
    let fresh = adapter.status_value(None).unwrap();
    validate_environment(
        &adapter.handles,
        &adapter.host_identity,
        std::slice::from_ref(&fresh),
    )
    .unwrap();
    adapter.terminate_value(None, rooted(vec![fresh])).unwrap();
    assert!(adapter.terminated.get());
}

#[test]
fn rejected_terminate_never_fences_a_valid_environment() {
    let adapter = PythonAdapter::new(ForeignHandleRegistry::default()).unwrap();
    let mut configuration = adapter.configuration.borrow().clone();
    configuration.execution_mode = PythonExecutionMode::OutOfProcess;
    adapter.configure(configuration).unwrap();
    let valid = adapter.status_value(None).unwrap();
    let synthetic = Value::Object(ObjectInstance::new(
        runmat_builtins::PYTHON_ENVIRONMENT_CLASS.owned(),
    ));
    assert_eq!(
        adapter
            .terminate_value(None, rooted(vec![synthetic]))
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:InvalidCall")
    );
    assert!(!adapter.terminated.get());
    validate_environment(
        &adapter.handles,
        &adapter.host_identity,
        std::slice::from_ref(&valid),
    )
    .unwrap();
    let terminated = adapter
        .terminate_value(None, rooted(vec![valid.clone()]))
        .unwrap();
    assert_eq!(
        validate_environment(&adapter.handles, &adapter.host_identity, &[valid])
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:StaleHandle")
    );
    validate_environment(&adapter.handles, &adapter.host_identity, &[terminated]).unwrap();
}

#[test]
fn failed_reconfiguration_preserves_ticket_and_real_python_resources_block_policy_change() {
    let adapter = PythonAdapter::new(ForeignHandleRegistry::default()).unwrap();
    let prior_snapshot = adapter.configuration().clone();
    let environment = adapter.status_value(None).unwrap();
    let object = adapter
        .handles
        .register_resource(&adapter.host_identity, environment_metadata())
        .unwrap();
    let mut configuration = adapter.configuration.borrow().clone();
    configuration.execution_mode = PythonExecutionMode::OutOfProcess;
    assert_eq!(
        adapter
            .configure(configuration.clone())
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:InvalidCall")
    );
    assert_eq!(*adapter.configuration(), prior_snapshot);
    assert_eq!(
        adapter.clear_artifact_bundle().unwrap_err().identifier(),
        Some("RunMat:Foreign:InvalidCall")
    );
    validate_environment(
        &adapter.handles,
        &adapter.host_identity,
        std::slice::from_ref(&environment),
    )
    .unwrap();
    drop(object);
    adapter.configure(configuration).unwrap();
    assert_eq!(
        validate_environment(&adapter.handles, &adapter.host_identity, &[environment])
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:StaleHandle")
    );
}

#[test]
fn failed_portable_artifact_install_keeps_previous_configuration_and_ticket() {
    let adapter = PythonAdapter::new(ForeignHandleRegistry::default()).unwrap();
    let original = adapter.status_value(None).unwrap();
    let previous = adapter.configuration.borrow().clone();
    let mut bundle = PythonArtifactBundle::empty();
    bundle.schema_version = 0;
    bundle.environment = Some(runmat_python::PythonEnvironmentIdentity {
        implementation: "cpython".into(),
        version: runmat_python::PythonVersion {
            major: 3,
            minor: 11,
            patch: 0,
        },
        abi_tag: "invalid-test-abi".into(),
        platform_tag: "invalid-test-platform".into(),
        execution_mode: PythonExecutionMode::OutOfProcess,
    });
    assert!(adapter.install_portable_artifact_bundle(&bundle).is_err());
    assert!(adapter.prepare_project_replacement(Some(&bundle)).is_err());
    assert_eq!(*adapter.configuration.borrow(), previous);
    assert_eq!(*adapter.configuration(), previous);
    assert!(adapter.installed_path_provenance().is_none());
    validate_environment(&adapter.handles, &adapter.host_identity, &[original]).unwrap();
}

#[test]
fn isolated_terminate_validates_again_before_shutdown_state_changes() {
    let adapter = PythonAdapter::new(ForeignHandleRegistry::default()).unwrap();
    let mut configuration = adapter.configuration.borrow().clone();
    configuration.execution_mode = PythonExecutionMode::OutOfProcess;
    adapter.configure(configuration).unwrap();
    let valid = adapter.status_value(None).unwrap();
    let state = adapter.isolated_state();
    let invalid = Value::Object(ObjectInstance::new(
        runmat_builtins::PYTHON_ENVIRONMENT_CLASS.owned(),
    ));
    assert_eq!(
        pollster::block_on(terminate_isolated(
            state.clone(),
            None,
            rooted(vec![invalid])
        ))
        .unwrap_err()
        .identifier(),
        Some("RunMat:Foreign:InvalidCall")
    );
    assert!(!state.call_active.get());
    assert!(!state.terminated.get());
    validate_environment(
        &state.handles,
        &state.host_identity,
        std::slice::from_ref(&valid),
    )
    .unwrap();
    let context = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let result = pollster::block_on(terminate_isolated(
        state,
        Some(context),
        rooted(vec![valid.clone()]),
    ))
    .unwrap();
    assert!(matches!(result, Value::Object(_)));
    assert_eq!(
        validate_environment(&adapter.handles, &adapter.host_identity, &[valid])
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:StaleHandle")
    );
}

#[test]
fn abandoned_isolated_call_releases_slot_and_fences_old_authority() {
    let adapter = PythonAdapter::new(ForeignHandleRegistry::default()).unwrap();
    let mut configuration = adapter.configuration.borrow().clone();
    configuration.execution_mode = PythonExecutionMode::OutOfProcess;
    adapter.configure(configuration).unwrap();
    let environment = adapter.status_value(None).unwrap();
    let object = adapter
        .handles
        .register_resource(&adapter.host_identity, environment_metadata())
        .unwrap();
    let state = adapter.isolated_state();
    state.call_active.set(true);
    let guard = IsolatedCallGuard::begin(state.clone());
    let (reply, _response) = tokio::sync::oneshot::channel();
    state.nested_calls.borrow_mut().push_back(NestedPythonCall {
        call: ForeignCall {
            adapter: PYTHON_ADAPTER_ID.into(),
            symbol: "pending".into(),
            arguments: rooted(vec![Value::String("retained".into())]),
            requested_outputs: 1,
        },
        reply,
        ownership: Rc::new(()),
    });
    drop(guard);
    assert!(!state.call_active.get());
    assert!(state.terminated.get());
    assert!(state.nested_calls.borrow().is_empty());
    assert_eq!(
        validate_environment(&state.handles, &state.host_identity, &[environment])
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:StaleHandle")
    );
    assert_eq!(
        state
            .handles
            .resolve(&object, ForeignCapability::Invoke)
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:StaleHandle")
    );
    assert!(state.released.0.lock().unwrap().is_empty());
    let fresh = adapter.status_value(None).unwrap();
    validate_environment(&state.handles, &state.host_identity, &[fresh]).unwrap();
    drop(object);
    assert!(state.released.0.lock().unwrap().is_empty());
}

#[test]
fn unpolled_isolated_shutdown_does_not_revoke_or_take_the_client_slot() {
    let adapter = PythonAdapter::new(ForeignHandleRegistry::default()).unwrap();
    let mut configuration = adapter.configuration.borrow().clone();
    configuration.execution_mode = PythonExecutionMode::OutOfProcess;
    adapter.configure(configuration).unwrap();
    let status = adapter.status_value(None).unwrap();
    let future = terminate_isolated(adapter.isolated_state(), None, rooted(vec![status.clone()]));
    drop(future);
    assert!(!adapter.isolated_call_active.get());
    assert!(!adapter.terminated.get());
    validate_environment(&adapter.handles, &adapter.host_identity, &[status]).unwrap();
}

#[tokio::test]
async fn abandoned_project_retirement_restores_old_configuration_admission() {
    let adapter = PythonAdapter::new(ForeignHandleRegistry::default()).unwrap();
    let old = adapter.configuration.borrow().clone();
    let status = adapter.status_value(None).unwrap();
    let identity = adapter.project_retirement.snapshot();
    let ticket = adapter
        .retire_project_session(&identity, None)
        .await
        .unwrap();
    assert!(adapter
        .retire_project_session(&identity, None)
        .await
        .is_err());
    let mut updated = old.clone();
    updated.execution_mode = PythonExecutionMode::OutOfProcess;
    assert!(adapter.configure(updated.clone()).is_err());
    assert_eq!(*adapter.configuration.borrow(), old);
    validate_environment(&adapter.handles, &adapter.host_identity, &[status]).unwrap();
    drop(ticket);
    assert!(adapter
        .retire_project_session(&identity, None)
        .await
        .is_err());
    adapter.configure(updated).unwrap();
    let first = adapter
        .prepare_project_replacement_with_configuration(None, None)
        .unwrap();
    let stale = adapter
        .prepare_project_replacement_with_configuration(None, None)
        .unwrap();
    first.admit_commit().unwrap().commit();
    assert!(stale.admit_commit().is_err());
}

#[tokio::test]
async fn dropped_queued_nested_request_cannot_dispatch_or_retain_arguments() {
    let adapter = PythonAdapter::new(ForeignHandleRegistry::default()).unwrap();
    let status = adapter.status_value(None).unwrap();
    // A callback's outer client owns the active slot; the nested future
    // only owns its queued request, not the session or its controls.
    adapter.isolated_call_active.set(true);
    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let mut pending = Box::pin(invoke_isolated(
        adapter.isolated_state(),
        context,
        ForeignCall {
            adapter: PYTHON_ADAPTER_ID.into(),
            symbol: "status".into(),
            arguments: rooted(vec![Value::String("must-not-dispatch".into())]),
            requested_outputs: 1,
        },
    ));
    tokio::select! {
        result = &mut pending => panic!("queued nested call unexpectedly completed: {result:?}"),
        () = tokio::time::sleep(std::time::Duration::from_millis(1)) => {}
    }
    assert_eq!(adapter.nested_isolated_calls.borrow().len(), 1);
    drop(pending);
    assert!(adapter.nested_isolated_calls.borrow().is_empty());
    assert_eq!(adapter.retained_values(), Some(vec![]));
    validate_environment(&adapter.handles, &adapter.host_identity, &[status]).unwrap();
    assert!(adapter.isolated_call_active.get());
}

#[cfg(unix)]
async fn pending_isolated_adapter() -> (Rc<PythonAdapter>, Value, ForeignRef, u32) {
    let adapter = PythonAdapter::new(ForeignHandleRegistry::default()).unwrap();
    let mut configuration = adapter.configuration.borrow().clone();
    configuration.execution_mode = PythonExecutionMode::OutOfProcess;
    adapter.configure(configuration).unwrap();
    let status = adapter.status_value(None).unwrap();
    let object = adapter
        .handles
        .register_resource(&adapter.host_identity, environment_metadata())
        .unwrap();
    let client = IsolatedPythonClient::pending_test_client().await;
    let pid = client.process_id().expect("owned test child pid");
    *adapter.isolated_client.borrow_mut() = Some(client);
    (adapter, status, object, pid)
}

#[cfg(unix)]
async fn assert_abandoned_child_and_authority(
    adapter: &PythonAdapter,
    old_status: Value,
    old_object: ForeignRef,
    pid: u32,
) {
    assert!(!adapter.isolated_call_active.get());
    assert!(!adapter.is_running());
    assert!(adapter.terminated.get());
    assert_eq!(
        validate_environment(&adapter.handles, &adapter.host_identity, &[old_status])
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:StaleHandle")
    );
    assert_eq!(
        adapter
            .handles
            .resolve(&old_object, ForeignCapability::Invoke)
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:StaleHandle")
    );
    let fresh = adapter.status_value(None).unwrap();
    validate_environment(&adapter.handles, &adapter.host_identity, &[fresh]).unwrap();
    drop(old_object);
    assert!(adapter.released.0.lock().unwrap().is_empty());
    let mut stopped = false;
    for _ in 0..100 {
        // kill_on_drop is synchronous; Tokio may reap the child on a
        // later runtime tick, so allow a bounded reap interval.
        if unsafe { libc::kill(pid as libc::pid_t, 0) } == -1 {
            stopped = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(
        stopped,
        "abandoned owned Python child {pid} is still present"
    );
}

#[tokio::test]
#[cfg(unix)]
async fn dropped_pending_isolated_request_kills_child_and_fences_both_leases() {
    let (adapter, status, object, pid) = pending_isolated_adapter().await;
    let context = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let call = ForeignCall {
        adapter: PYTHON_ADAPTER_ID.into(),
        symbol: "status".into(),
        arguments: rooted(Vec::new()),
        requested_outputs: 1,
    };
    let mut pending = Box::pin(invoke_isolated(adapter.isolated_state(), context, call));
    tokio::select! {
        result = &mut pending => panic!("sleeping child unexpectedly replied: {result:?}"),
        () = tokio::time::sleep(std::time::Duration::from_millis(20)) => {}
    }
    assert!(adapter.isolated_call_active.get());
    drop(pending);
    assert_abandoned_child_and_authority(&adapter, status, object, pid).await;
}

#[tokio::test]
#[cfg(unix)]
async fn dropped_pending_isolated_shutdown_kills_child_and_fences_both_leases() {
    let (adapter, status, object, pid) = pending_isolated_adapter().await;
    let mut pending = Box::pin(terminate_isolated(
        adapter.isolated_state(),
        None,
        rooted(vec![status.clone()]),
    ));
    tokio::select! {
        result = &mut pending => panic!("sleeping child unexpectedly replied: {result:?}"),
        () = tokio::time::sleep(std::time::Duration::from_millis(20)) => {}
    }
    assert!(adapter.isolated_call_active.get());
    drop(pending);
    assert_abandoned_child_and_authority(&adapter, status, object, pid).await;
}

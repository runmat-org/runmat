use super::*;
use crate::context::UserPathSetting;
use crate::execution::value_codec::{decode_durable_value, encode_durable_value};
use crate::execution::RuntimeExecutionService;
use futures::executor::block_on;
use runmat_execution::profiling::{CommandProfilingRoot, DeferredWorkCounts};
use runmat_value::{HandleRef, IntValue};
use std::future::Future;
use std::io::BufRead;
use std::rc::Rc;
use std::task::{Context, Poll};

struct WakeSignal(std::sync::mpsc::Sender<()>);

impl futures::task::ArcWake for WakeSignal {
    fn wake_by_ref(arc_self: &std::sync::Arc<Self>) {
        let _ = arc_self.0.send(());
    }
}

fn runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
}

fn driver() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("isolated test driver")
}

#[test]
fn native_settings_document_reset_revokes_old_receiver_incarnations() {
    use crate::context::{CustomSettingsMutation::*, SettingsReceiverIdentity as Identity};
    let directory = tempfile::tempdir().unwrap();
    let driver = driver();
    let path = directory.path().join("application.json");
    let service = NativePreferenceService::new(path.clone(), driver.handle().clone()).unwrap();
    let add = || AddGroup {
        parent: vec![],
        name: "tool".into(),
        hidden: false,
        validation_function: None,
    };
    block_on(service.mutate_custom_settings_checked(runtime(), Identity::Root, add())).unwrap();
    let snapshot = block_on(service.custom_settings(runtime())).unwrap();
    let original = Identity::Group {
        incarnation: snapshot.incarnation.unwrap(),
        path: vec!["tool".into()],
        identity: snapshot.root.groups["tool"].identity,
    };
    std::fs::write(&path, br#"{"version":2,"groups":{}}"#).unwrap();
    block_on(service.mutate_custom_settings_checked(runtime(), Identity::Root, add())).unwrap();
    let before = std::fs::read(&path).unwrap();
    assert!(block_on(service.mutate_custom_settings_checked(
        runtime(),
        original,
        AddSetting {
            parent: vec!["tool".into()],
            name: "mustNotExist".into(),
            hidden: false,
            read_only: false,
            validation_function: None,
            personal_value: None
        }
    ))
    .is_err());
    assert_eq!(std::fs::read(&path).unwrap(), before);
    assert!(block_on(service.custom_settings(runtime()))
        .unwrap()
        .root
        .groups["tool"]
        .settings
        .is_empty());
}

#[test]
fn native_custom_settings_reopen_from_the_application_document() {
    use crate::context::CustomSettingsMutation::*;
    let directory = tempfile::tempdir().unwrap();
    let driver = driver();
    let path = directory.path().join("application.json");
    let service = NativePreferenceService::new(path.clone(), driver.handle().clone()).unwrap();
    block_on(service.set_many(
        runtime(),
        "separate".into(),
        vec![("x".into(), Value::Num(2.))],
    ))
    .unwrap();
    block_on(service.mutate_custom_settings(
        runtime(),
        AddGroup {
            parent: vec![],
            name: "tool".into(),
            hidden: false,
            validation_function: None,
        },
    ))
    .unwrap();
    block_on(service.mutate_custom_settings(
        runtime(),
        AddSetting {
            parent: vec!["tool".into()],
            name: "wide".into(),
            hidden: false,
            read_only: false,
            validation_function: None,
            personal_value: Some(Value::Int(IntValue::U64(u64::MAX))),
        },
    ))
    .unwrap();
    let invocation = runtime().with_service_ports(
        crate::context::RuntimeServicePorts::default().with_preferences(Rc::new(service.clone())),
    );
    let root = block_on(crate::context::SettingsReceiver::root(&invocation)).unwrap();
    let validator = crate::context::settings::validation::SettingsValidator::prepare(
        &invocation,
        Value::function_handle("assert".into()),
    )
    .unwrap();
    block_on(root.mutate_with_selected_validator(
        &invocation,
        AddSetting {
            parent: vec![],
            name: "checked".into(),
            hidden: false,
            read_only: false,
            personal_value: Some(Value::Bool(true)),
            validation_function: Some(validator.name().into()),
        },
        Some(validator),
    ))
    .unwrap();
    block_on(service.mutate_custom_settings(
        runtime(),
        AddGroup {
            parent: vec![],
            name: "defaults".into(),
            hidden: false,
            validation_function: Some("assert".into()),
        },
    ))
    .unwrap();
    block_on(service.mutate_custom_settings(
        runtime(),
        AddSetting {
            parent: vec!["defaults".into()],
            name: "checked".into(),
            hidden: false,
            read_only: false,
            personal_value: None,
            validation_function: None,
        },
    ))
    .unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert!(block_on(service.mutate_custom_settings(
        runtime(),
        AddGroup {
            parent: vec![],
            name: "tool".into(),
            hidden: false,
            validation_function: None,
        }
    ))
    .is_err());
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    drop(service);
    let reopened = NativePreferenceService::new(path, driver.handle().clone()).unwrap();
    assert_eq!(
        block_on(reopened.custom_settings(runtime()))
            .unwrap()
            .root
            .settings["checked"]
            .validation_function
            .as_deref(),
        Some("assert")
    );
    assert_eq!(
        block_on(reopened.custom_settings(runtime()))
            .unwrap()
            .root
            .groups["tool"]
            .settings["wide"]
            .personal_value,
        Some(Value::Int(IntValue::U64(u64::MAX)))
    );
    assert_eq!(
        block_on(reopened.group_values(runtime(), "separate".into()))
            .unwrap()
            .unwrap()["x"],
        Value::Num(2.)
    );
    let fresh = runtime().with_service_ports(
        crate::context::RuntimeServicePorts::default().with_preferences(Rc::new(reopened.clone())),
    );
    for inherited in [false, true] {
        let parent = if inherited {
            vec!["defaults".into()]
        } else {
            vec![]
        };
        let checked = block_on(async {
            let root = crate::context::SettingsReceiver::root(&fresh).await?;
            let group = if inherited {
                root.child(&fresh, "defaults").await?
            } else {
                root
            };
            group.child(&fresh, "checked").await
        })
        .unwrap();
        block_on(checked.mutate(
            &fresh,
            SetPersonalValue {
                parent: parent.clone(),
                name: "checked".into(),
                value: Value::Bool(true),
            },
        ))
        .unwrap();
        let after = block_on(reopened.custom_settings(runtime())).unwrap();
        assert!(block_on(checked.mutate(
            &fresh,
            SetPersonalValue {
                parent,
                name: "checked".into(),
                value: Value::Bool(false)
            }
        ))
        .is_err());
        assert_eq!(
            block_on(reopened.custom_settings(runtime())).unwrap(),
            after,
            "reacquired validation rejects before persistence"
        );
    }
}

#[test]
fn native_settings_source_reacquisition_fences_recipe_path_and_cancelled_selection() {
    use crate::context::{CustomSettingsMutation::*, RuntimeServicePorts, SettingsReceiver};
    use crate::user_functions::{DynamicFunctionLoadPhase, SourceFunctionInfo};
    use std::{cell::Cell, ops::ControlFlow, sync::Arc};

    // Exercise the real observed-path/no-invoke loader boundary. The installed
    // execution port supplies an actual counted primary-definition fixture;
    // no serialized ID or filename creates executable authority in Runtime.
    for mode in ["success", "recipe", "path", "unavailable", "cancelled"] {
        let directory = tempfile::tempdir().unwrap();
        let source_path = directory.path().join("reacquireValidatorFixture.m");
        std::fs::write(
            &source_path,
            "function reacquireValidatorFixture(value)\nassert(value);\nend\n",
        )
        .unwrap();
        let path = directory.path().join("settings.json");
        let driver = driver();
        let host =
            Rc::new(NativePreferenceService::new(path.clone(), driver.handle().clone()).unwrap());
        block_on(host.mutate_custom_settings(
            runtime(),
            AddSetting {
                parent: vec![],
                name: "checked".into(),
                hidden: false,
                read_only: false,
                personal_value: None,
                validation_function: Some("reacquireValidatorFixture".into()),
            },
        ))
        .unwrap();
        let search = Arc::new(crate::builtins::common::path_state::SearchPath::new(
            directory.path().to_string_lossy().into_owned(),
        ));
        let cancellation = Rc::new(runmat_execution::cancellation::CancellationSource::new());
        let fresh = runtime()
            .with_service_ports(RuntimeServicePorts::default().with_preferences(host.clone()))
            .with_search_path(search.clone())
            .with_cancellation_token(cancellation.token());
        let _scope = fresh.enter();
        let receiver = block_on(async {
            SettingsReceiver::root(&fresh)
                .await?
                .child(&fresh, "checked")
                .await
        })
        .unwrap();
        let definition = Arc::new(runmat_value::FunctionDefinitionOwner::default());
        let callbacks = Rc::new(Cell::new(0));
        let observed = callbacks.clone();
        let expected = definition.clone();
        let _invoker = crate::user_functions::install_local_bound_function_invoker(Rc::new(
            move |runtime, binding, arguments, outputs, lexical| {
                assert_eq!(binding.function, 4201);
                assert!(binding
                    .authority
                    .local_lease(4201)
                    .is_some_and(|lease| lease.matches(&expected)));
                assert!(lexical.is_none());
                assert_eq!(outputs, 0);
                observed.set(observed.get() + 1);
                crate::execution::admit_executable_sequence_with(&runtime, move || async move {
                    let _arguments = arguments;
                    crate::execution::RootedValueSequence::new(runmat_value::ValueSequence::empty())
                        .map_err(|error| error.into_runtime_error())
                })
            },
        ))
        .unwrap();
        let selections = Rc::new(Cell::new(0));
        if mode != "unavailable" {
            let selected = selections.clone();
            let source_path = source_path.clone();
            let path = path.clone();
            let definition = definition.clone();
            let search = search.clone();
            let cancellation = cancellation.clone();
            fresh.set_dynamic_function_loader(Some(Rc::new(
                move |runtime, name, arguments, outputs, phase, _| {
                    assert_eq!(name, "reacquireValidatorFixture");
                    assert!(arguments.is_empty());
                    assert_eq!(outputs, 1);
                    let DynamicFunctionLoadPhase::Handle {
                        class: None,
                        selected_source: Some(source),
                    } = phase
                    else {
                        panic!("observe then select exact source handle")
                    };
                    assert_eq!(source.path(), source_path.as_path());
                    assert!(matches!(
                        source.origin(),
                        crate::builtins::common::path_search::FileCandidateOrigin::SearchRoot { .. }
                    ));
                    selected.set(selected.get() + 1);
                    let target = crate::user_functions::bound_function_handle_from_source_info(
                        SourceFunctionInfo {
                            source_text: None,
                            source_id: runmat_types::SourceId(4201),
                            name,
                            function: 4201,
                            role: runmat_types::FunctionSourceRole::Primary,
                            binding_origin: None,
                            source_file: Some(source_path.to_string_lossy().into_owned()),
                            definition_owners: Some(Arc::new(vec![(4201, definition.clone())])),
                        },
                    );
                    let path = path.clone();
                    let search = search.clone();
                    let cancellation = cancellation.clone();
                    crate::execution::admit_dynamic_function_load_with(
                        &runtime,
                        move || async move {
                            let _arguments = arguments;
                            match mode {
                                "recipe" => {
                                    let mut document: serde_json::Value =
                                        serde_json::from_slice(&std::fs::read(&path).unwrap())
                                            .unwrap();
                                    document["custom_settings"]["root"]["settings"]["checked"]
                                        ["validation_function"] =
                                        serde_json::Value::String("changedValidator".into());
                                    std::fs::write(&path, serde_json::to_vec(&document).unwrap())
                                        .unwrap();
                                }
                                "path" => {
                                    search.refresh_generation().unwrap();
                                }
                                "cancelled" => {
                                    cancellation.cancel(runmat_execution::CancellationReason::User);
                                }
                                _ => {}
                            }
                            let sequence =
                                crate::user_functions::test_support::rooted_single_value_sequence(
                                    target,
                                );
                            ControlFlow::Break(sequence)
                        },
                    )
                },
            )));
        }
        let result = block_on(receiver.mutate(
            &fresh,
            SetPersonalValue {
                parent: vec![],
                name: "checked".into(),
                value: Value::Int(IntValue::U64(7)),
            },
        ));
        if mode == "success" {
            result.unwrap();
            assert_eq!(selections.get(), 1);
            assert_eq!(callbacks.get(), 1);
            fresh.set_dynamic_function_loader(None);
            std::fs::remove_file(&source_path).unwrap();
            block_on(receiver.mutate(
                &fresh,
                SetPersonalValue {
                    parent: vec![],
                    name: "checked".into(),
                    value: Value::Int(IntValue::U64(9)),
                },
            ))
            .unwrap();
            assert_eq!(
                selections.get(),
                1,
                "already selected code never re-enters discovery"
            );
            assert_eq!(callbacks.get(), 2);
            assert_eq!(
                block_on(host.custom_settings(runtime()))
                    .unwrap()
                    .root
                    .settings["checked"]
                    .personal_value,
                Some(Value::Int(IntValue::U64(9)))
            );
        } else {
            let failure = result.unwrap_err().to_string();
            match mode {
                "recipe" => assert!(failure.contains("recipe changed"), "{failure}"),
                "path" => assert!(failure.contains("source selection changed"), "{failure}"),
                "unavailable" => assert!(failure.contains("source-handle loader"), "{failure}"),
                _ => {}
            }
            assert_eq!(
                callbacks.get(),
                0,
                "no callback executes after a failed selection fence"
            );
            assert_eq!(
                block_on(host.custom_settings(runtime()))
                    .unwrap()
                    .root
                    .settings["checked"]
                    .personal_value,
                None
            );
            assert!(
                !definition.has_handles(),
                "failed reacquisition leaves no retained callable lease"
            );
        }
    }
}

#[test]
fn native_service_admits_actual_blocking_attempts_from_call_origin() {
    let directory = tempfile::tempdir().unwrap();
    let driver = driver();
    let service = NativePreferenceService::new(
        directory.path().join("application.json"),
        driver.handle().clone(),
    )
    .unwrap();
    let command = CommandProfilingRoot::new();
    let call = service.set_many(
        runtime().with_command_profiling(command.receipt()),
        "app".into(),
        vec![("name".into(), Value::Num(3.0))],
    );
    block_on(call).unwrap();
    assert_eq!(
        command.seal().deferred_work,
        Some(DeferredWorkCounts {
            admitted: 2, // one lock attempt and one owning transaction worker
            completed: 2,
            ..DeferredWorkCounts::default()
        })
    );
}

#[test]
fn user_path_and_preferences_share_one_atomic_document_without_key_collision() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("application.json");
    let driver = driver();
    let first = NativePreferenceService::new(path.clone(), driver.handle().clone()).unwrap();
    let second = NativePreferenceService::new(path, driver.handle().clone()).unwrap();
    assert_eq!(
        block_on(RuntimeUserPathService::read(&first, runtime()))
            .unwrap()
            .revision,
        0
    );
    block_on(first.set_many(
        runtime(),
        "app".into(),
        vec![("wide".into(), Value::Int(IntValue::U64(u64::MAX)))],
    ))
    .unwrap();
    let set = block_on(RuntimeUserPathService::commit(
        &first,
        runtime(),
        UserPathMutation::Set("Relative/MiXeD".into()),
    ))
    .unwrap();
    assert_eq!(set.revision, 1);
    assert_eq!(
        block_on(RuntimeUserPathService::read(&second, runtime())).unwrap(),
        set
    );
    assert_eq!(
        block_on(second.group_values(runtime(), "app".into()))
            .unwrap()
            .unwrap()["wide"],
        Value::Int(IntValue::U64(u64::MAX))
    );
    let cleared = block_on(RuntimeUserPathService::commit(
        &second,
        runtime(),
        UserPathMutation::Clear,
    ))
    .unwrap();
    assert_eq!(cleared.revision, 2);
    assert_eq!(cleared.setting, UserPathSetting::Cleared);
}

#[test]
fn new_sessions_observe_atomic_multi_name_commits_without_project_filesystem() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("preferences.json");
    let driver = driver();
    let first = NativePreferenceService::new(path.clone(), driver.handle().clone()).unwrap();
    let second = NativePreferenceService::new(path.clone(), driver.handle().clone()).unwrap();
    assert!(!path.exists(), "constructor performs no file effect");
    block_on(first.set_many(
        runtime(),
        "app".into(),
        vec![
            ("one".into(), Value::Int(IntValue::U64(u64::MAX))),
            ("two".into(), Value::Num(2.0)),
        ],
    ))
    .unwrap();
    let values = block_on(second.group_values(runtime(), "app".into()))
        .unwrap()
        .unwrap();
    assert_eq!(values["one"], Value::Int(IntValue::U64(u64::MAX)));
    assert_eq!(values["two"], Value::Num(2.0));
    let (left, right) = block_on(async {
        futures::join!(
            first.set_many(
                runtime(),
                "app".into(),
                vec![("left".into(), Value::Bool(true))]
            ),
            second.set_many(
                runtime(),
                "app".into(),
                vec![("right".into(), Value::Bool(false))]
            ),
        )
    });
    left.unwrap();
    right.unwrap();
    let values = block_on(first.group_values(runtime(), "app".into()))
        .unwrap()
        .unwrap();
    assert_eq!(values.len(), 4);
    assert_eq!(values["left"], Value::Bool(true));
    assert_eq!(values["right"], Value::Bool(false));
}

#[test]
fn missing_without_default_does_not_create_a_settings_file() {
    let directory = tempfile::tempdir().unwrap();
    let folder = directory.path().join("settings");
    let path = folder.join("preferences.json");
    let driver = driver();
    let service = NativePreferenceService::new(path.clone(), driver.handle().clone()).unwrap();
    let error = block_on(service.read_or_create_many(
        runtime(),
        "app".into(),
        vec!["missing".into()],
        None,
    ))
    .unwrap_err();
    assert!(matches!(error, PreferenceServiceError::Missing { .. }));
    assert_eq!(
        block_on(service.directory(runtime(), false))
            .unwrap()
            .as_ref(),
        Some(&folder)
    );
    assert!(!folder.exists());
    for _ in 0..2 {
        assert_eq!(
            block_on(service.directory(runtime(), true))
                .unwrap()
                .as_ref(),
            Some(&folder)
        );
        assert!(folder.is_dir());
    }
    assert!(!path.exists());
}

#[test]
fn pending_native_default_reader_roots_input_until_abandoned() {
    runmat_gc::gc_test_context(|| {
        let directory = tempfile::tempdir().unwrap();
        let driver = driver();
        let service = NativePreferenceService::new(
            directory.path().join("preferences.json"),
            driver.handle().clone(),
        )
        .unwrap();
        let gate = block_on(service.gate.clone().acquire_owned()).unwrap();
        let initial =
            runmat_gc::gc_allocate_rooted(Value::String("native pending".into())).unwrap();
        let handle = initial.handle();
        let default = Value::HandleObject(HandleRef {
            class_name: "PendingPreference".into(),
            target: handle,
            valid: true,
        });
        let mut call = service.read_or_create_many(
            runtime(),
            "app".into(),
            vec!["name".into()],
            Some(vec![default]),
        );
        initial.unroot().unwrap();
        let mut context = Context::from_waker(futures::task::noop_waker_ref());
        assert!(Future::poll(call.as_mut(), &mut context).is_pending());
        runmat_gc::gc_collect_major().unwrap();
        assert!(runmat_gc::gc_clone_value(&handle).is_ok());
        drop(call);
        runmat_gc::gc_collect_major().unwrap();
        assert!(runmat_gc::gc_clone_value(&handle).is_err());
        drop(gate);
        block_on(service.set_many(
            runtime(),
            "app".into(),
            vec![("fresh".into(), Value::Num(1.0))],
        ))
        .unwrap();
    });
}

#[test]
fn locked_native_transaction_encodes_only_missing_first_defaults() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("preferences.json");
    let driver = driver();
    let service = NativePreferenceService::new(path, driver.handle().clone()).unwrap();
    block_on(service.set_many(
        runtime(),
        "app".into(),
        vec![("existing".into(), Value::Num(7.0))],
    ))
    .unwrap();
    let ignored = Value::FunctionHandle("session_function".into());
    let values = block_on(service.read_or_create_many(
        runtime(),
        "app".into(),
        vec!["existing".into(), "new".into(), "new".into()],
        Some(vec![ignored.clone(), Value::Num(9.0), ignored.clone()]),
    ))
    .expect("only missing first default crosses durable codec");
    assert_eq!(
        values,
        vec![Value::Num(7.0), Value::Num(9.0), Value::Num(9.0)]
    );
    let error = block_on(service.read_or_create_many(
        runtime(),
        "app".into(),
        vec!["would-insert".into(), "invalid".into()],
        Some(vec![Value::Num(2.0), ignored]),
    ))
    .expect_err("late invalid default aborts locked document");
    assert!(matches!(error, PreferenceServiceError::ValueEncoding(_)));
    let stored = block_on(service.group_values(runtime(), "app".into()))
        .unwrap()
        .unwrap();
    assert_eq!(stored.len(), 2);
    assert!(!stored.contains_key("would-insert"));
}

#[test]
fn abandoned_private_stage_and_corrupt_existing_document_never_replace() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("preferences.json");
    let store = NativeStore::new(path.clone()).unwrap();
    let mut write = store.try_begin_write().unwrap().unwrap();
    write
        .document
        .groups
        .entry("app".into())
        .or_default()
        .insert(
            "value".into(),
            encode_durable_value(&Value::Num(1.0)).unwrap(),
        );
    drop(write.stage().unwrap());
    assert!(!path.exists(), "private staged bytes are not publication");
    std::fs::write(&path, b"{broken").unwrap();
    let driver = driver();
    let service = NativePreferenceService::new(path.clone(), driver.handle().clone()).unwrap();
    let error = block_on(service.set_many(
        runtime(),
        "app".into(),
        vec![("new".into(), Value::Num(2.0))],
    ))
    .unwrap_err();
    assert!(matches!(error, PreferenceServiceError::Document(_)));
    assert_eq!(std::fs::read(&path).unwrap(), b"{broken");
}

#[test]
fn actual_pending_mutation_drop_cannot_publish_after_lock_release() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("preferences.json");
    let store = NativeStore::new(path.clone()).unwrap();
    let held = store.try_begin_write().unwrap().unwrap();
    let driver = driver();
    let service = NativePreferenceService::new(path.clone(), driver.handle().clone()).unwrap();
    let mut call = service.set_many(
        runtime(),
        "app".into(),
        vec![("discarded".into(), Value::Num(1.0))],
    );
    let mut context = Context::from_waker(futures::task::noop_waker_ref());
    assert!(matches!(
        Future::poll(call.as_mut(), &mut context),
        Poll::Pending
    ));
    drop(call); // Drops authorization sender even if worker is still waiting on the OS lock.
    drop(held);
    driver.shutdown_timeout(std::time::Duration::from_secs(2));
    assert!(
        !path.exists(),
        "abandoned authorization cannot publish staged bytes"
    );
}

#[test]
fn dropped_outer_future_after_authorization_does_not_claim_rollback() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("preferences.json");
    let driver = driver();
    let (reached_tx, reached_rx) = std::sync::mpsc::channel();
    let (resume_tx, resume_rx) = std::sync::mpsc::channel();
    let (wake_tx, wake_rx) = std::sync::mpsc::channel();
    let gate = std::sync::Arc::new(store::CommitGate {
        reached: reached_tx,
        wake_test: wake_tx.clone(),
        resume: std::sync::Mutex::new(resume_rx),
    });
    let mut service = NativePreferenceService::new(path.clone(), driver.handle().clone()).unwrap();
    service.store = service.store.with_commit_gate(gate);
    let mut call = service.set_many(
        runtime(),
        "app".into(),
        vec![("authorized".into(), Value::Num(9.0))],
    );
    let waker = futures::task::waker(std::sync::Arc::new(WakeSignal(wake_tx)));
    let mut context = Context::from_waker(&waker);
    loop {
        assert!(matches!(
            Future::poll(call.as_mut(), &mut context),
            Poll::Pending
        ));
        if reached_rx.try_recv().is_ok() {
            break;
        }
        wake_rx
            .recv_timeout(std::time::Duration::from_secs(3))
            .expect("transaction must make progress to authorization");
    }
    assert!(!path.exists(), "private stage is not a published document");
    drop(call);
    resume_tx.send(()).unwrap();
    driver.shutdown_timeout(std::time::Duration::from_secs(3));
    let stored = NativeStore::new(path).unwrap().read().unwrap();
    assert_eq!(
        decode_durable_value(&stored.groups["app"]["authorized"]).unwrap(),
        Value::Num(9.0)
    );
}

#[test]
fn cross_process_child_entry() {
    let Some(path) = std::env::var_os("RUNMAT_PREF_TEST_CHILD_DOCUMENT") else {
        return;
    };
    let path = std::path::PathBuf::from(path);
    let driver = driver();
    let service = NativePreferenceService::new(path.clone(), driver.handle().clone()).unwrap();
    assert!(
        NativeStore::new(path)
            .unwrap()
            .try_begin_write()
            .unwrap()
            .is_none(),
        "parent still holds the cross-process document lock"
    );
    println!("RUNMAT_PREF_CHILD_READY");
    block_on(service.set_many(
        runtime(),
        "app".into(),
        vec![("child".into(), Value::Num(2.0))],
    ))
    .unwrap();
    println!("RUNMAT_PREF_CHILD_DONE");
}

struct ChildWitness {
    child: std::process::Child,
    reader: Option<std::thread::JoinHandle<()>>,
    reaped: bool,
}

impl Drop for ChildWitness {
    fn drop(&mut self) {
        if !self.reaped {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

#[test]
fn cross_process_lock_preserves_disjoint_updates() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("preferences.json");
    let store = NativeStore::new(path.clone()).unwrap();
    let mut held = store.try_begin_write().unwrap().unwrap();
    let executable = std::env::current_exe().unwrap();
    let mut child = std::process::Command::new(executable)
        .arg("cross_process_child_entry")
        .arg("--nocapture")
        .env("RUNMAT_PREF_TEST_CHILD_DOCUMENT", &path)
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let output = child.stdout.take().unwrap();
    let (marker_tx, marker_rx) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        for line in std::io::BufReader::new(output).lines() {
            let line = line.unwrap();
            if line.contains("RUNMAT_PREF_CHILD_READY") {
                let _ = marker_tx.send("ready");
            }
            if line.contains("RUNMAT_PREF_CHILD_DONE") {
                let _ = marker_tx.send("done");
            }
        }
    });
    let mut witness = ChildWitness {
        child,
        reader: Some(reader),
        reaped: false,
    };
    assert_eq!(
        marker_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("child entered before parent publication"),
        "ready"
    );
    held.document
        .groups
        .entry("app".into())
        .or_default()
        .insert(
            "parent".into(),
            encode_durable_value(&Value::Num(1.0)).unwrap(),
        );
    held.stage().unwrap().commit().unwrap();
    assert_eq!(
        marker_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("child completed after parent publication"),
        "done"
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let status = loop {
        if let Some(status) = witness.child.try_wait().unwrap() {
            break status;
        }
        assert!(std::time::Instant::now() < deadline, "child did not exit");
        std::thread::park_timeout(std::time::Duration::from_millis(10));
    };
    witness.reaped = true;
    assert!(status.success());
    let document = store.read().unwrap();
    assert_eq!(
        decode_durable_value(&document.groups["app"]["parent"]).unwrap(),
        Value::Num(1.0)
    );
    assert_eq!(
        decode_durable_value(&document.groups["app"]["child"]).unwrap(),
        Value::Num(2.0)
    );
}

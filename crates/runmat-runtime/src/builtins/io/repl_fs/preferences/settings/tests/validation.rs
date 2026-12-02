use super::*;
use crate::context::RuntimePreferenceService;
use std::{cell::Cell, sync::Arc};

// Publish a genuine counted source-definition fixture through the existing
// source-facts issuer. The validator has a primary-file role, not inferred text.
fn primary_validator(
    runtime: &RuntimeContext,
) -> (Value, Arc<runmat_value::FunctionDefinitionOwner>) {
    let owner = Arc::new(runmat_value::FunctionDefinitionOwner::default());
    let _scope = runtime.enter();
    let callback = crate::user_functions::bound_function_handle_from_source_info(
        crate::user_functions::SourceFunctionInfo {
            source_text: None,
            source_id: runmat_types::SourceId(811),
            name: "settingsValidatorFixture".into(),
            function: 811,
            role: runmat_types::FunctionSourceRole::Primary,
            binding_origin: None,
            source_file: Some("settingsValidatorFixture.m".into()),
            definition_owners: Some(Arc::new(vec![(811, owner.clone())])),
        },
    );
    (callback, owner)
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn compiled_validator_arity_rejects_invalid_definitions_and_reopen_before_publication() {
    block_on(async {
        let (runtime, host) = runtime();
        let _scope = runtime.enter();
        let root = settings_builtin(Some(runtime.clone()), args(&runtime, &[]))
            .await
            .unwrap();
        for (name, diagnostic) in [
            ("sqrt", "no declared outputs"),
            ("mustBeGreaterThan", "accept one proposed value"),
        ] {
            let before = host.document_bytes().await.unwrap();
            for setting in [false, true] {
                let inputs = [
                    root.value().clone(),
                    Value::string("invalidValidator"),
                    Value::string("ValidationFcn"),
                    Value::function_handle(name.into()),
                ];
                let rejected = if setting {
                    add_setting_builtin(Some(runtime.clone()), args(&runtime, &inputs)).await
                } else {
                    add_group_builtin(Some(runtime.clone()), args(&runtime, &inputs)).await
                }
                .unwrap_err();
                assert_eq!(rejected.identifier(), Some("RunMat:settings:ValidationFcn"));
                assert!(rejected.to_string().contains(diagnostic), "{rejected}");
                assert_eq!(host.document_bytes().await.unwrap(), before);
            }
            // Trusted host administration may store an inert recipe without
            // a value. A new language session must check the selected actual
            // builtin contract again, rather than invoking an invalid recipe.
            host.mutate_custom_settings(
                runtime.clone(),
                CustomSettingsMutation::AddSetting {
                    parent: vec![],
                    name: name.into(),
                    hidden: false,
                    read_only: false,
                    personal_value: None,
                    validation_function: Some(name.into()),
                },
            )
            .await
            .unwrap();
            let fresh = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
                .with_service_ports(runtime.service_ports().clone());
            let receiver = SettingsReceiver::root(&fresh)
                .await
                .unwrap()
                .child(&fresh, name)
                .await
                .unwrap();
            let before = host.document_bytes().await.unwrap();
            let rejected = receiver
                .mutate(
                    &fresh,
                    CustomSettingsMutation::SetPersonalValue {
                        parent: vec![],
                        name: name.into(),
                        value: Value::Bool(true),
                    },
                )
                .await
                .unwrap_err();
            assert!(rejected.to_string().contains(diagnostic), "{rejected}");
            assert_eq!(host.document_bytes().await.unwrap(), before);
        }
    });
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn group_validation_uses_defining_authority_and_explicit_setting_precedence() {
    block_on(async {
        let (runtime, host) = runtime();
        let _scope = runtime.enter();
        let (callback, owner) = primary_validator(&runtime);
        let calls = Rc::new(Cell::new(0));
        let observed = calls.clone();
        let _invoker = crate::user_functions::install_local_bound_function_invoker(Rc::new(
            move |runtime, binding, arguments, outputs, _| {
                assert_eq!(binding.function, 811);
                assert!(binding
                    .authority
                    .local_lease(811)
                    .is_some_and(|lease| lease.matches(&owner)));
                assert_eq!(outputs, 0);
                observed.set(observed.get() + 1);
                let valid = matches!(arguments.first(), Some(Value::Int(IntValue::U64(_))));
                crate::execution::admit_executable_sequence_with(&runtime, move || async move {
                    let _arguments = arguments;
                    if !valid {
                        return Err(crate::build_runtime_error("group requires exact U64 input")
                            .with_identifier("MATLAB:settingsFixture:GroupRejected")
                            .build());
                    }
                    crate::execution::RootedValueSequence::new(runmat_value::ValueSequence::empty())
                        .map_err(|error| error.into_runtime_error())
                })
            },
        ))
        .unwrap();
        let root = settings_builtin(Some(runtime.clone()), args(&runtime, &[]))
            .await
            .unwrap();
        let group = add_group_builtin(
            Some(runtime.clone()),
            args(
                &runtime,
                &[
                    root.value().clone(),
                    Value::string("checkedGroup"),
                    Value::string("ValidationFcn"),
                    callback,
                ],
            ),
        )
        .await
        .unwrap();
        assert_eq!(calls.get(), 0, "group creation supplies no candidate");
        let inherited = add_setting_builtin(
            Some(runtime.clone()),
            args(
                &runtime,
                &[
                    group.value().clone(),
                    Value::string("inherited"),
                    Value::string("PersonalValue"),
                    Value::Int(IntValue::U64(u64::MAX)),
                ],
            ),
        )
        .await
        .unwrap();
        assert_eq!(calls.get(), 1);
        store(
            &runtime,
            &inherited,
            "TemporaryValue",
            Value::Int(IntValue::U64(8)),
        )
        .await;
        assert_eq!(calls.get(), 2);
        let before = host.document_bytes().await.unwrap();
        let rejected = crate::object::resolve::store_member_in_context(
            &runtime,
            inherited.value().clone(),
            "PersonalValue".into(),
            Value::Bool(false),
            None,
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert_eq!(
            rejected.identifier(),
            Some("MATLAB:settingsFixture:GroupRejected")
        );
        assert_eq!(calls.get(), 3);
        assert_eq!(host.document_bytes().await.unwrap(), before);
        assert_eq!(
            read(&runtime, &inherited, "ActiveValue").await.value(),
            &Value::Int(IntValue::U64(8))
        );
        assert!(
            host.mutate_custom_settings(
                runtime.clone(),
                CustomSettingsMutation::SetPersonalValue {
                    parent: vec!["checkedGroup".into()],
                    name: "inherited".into(),
                    value: Value::Int(IntValue::U64(9)),
                }
            )
            .await
            .is_err(),
            "an ancestor validator cannot be bypassed by raw host writes"
        );
        let explicit = add_setting_builtin(
            Some(runtime.clone()),
            args(
                &runtime,
                &[
                    group.value().clone(),
                    Value::string("explicit"),
                    Value::string("ValidationFcn"),
                    Value::function_handle("assert".into()),
                    Value::string("PersonalValue"),
                    Value::Bool(true),
                ],
            ),
        )
        .await
        .unwrap();
        assert_eq!(calls.get(), 3, "the setting validator overrides the group");
        assert_eq!(
            read(&runtime, &explicit, "PersonalValue").await.value(),
            &Value::Bool(true)
        );
        let child = add_group_builtin(
            Some(runtime.clone()),
            args(&runtime, &[group.value().clone(), Value::string("child")]),
        )
        .await
        .unwrap();
        // The nearest ancestor default validates descendants of a subgroup
        // that defines no validator of its own.
        let descendant = add_setting_builtin(
            Some(runtime.clone()),
            args(
                &runtime,
                &[child.value().clone(), Value::string("descendant")],
            ),
        )
        .await
        .unwrap();
        assert_eq!(
            calls.get(),
            3,
            "creation without a value invokes no callback"
        );
        let before = host.document_bytes().await.unwrap();
        let rejected = crate::object::resolve::store_member_in_context(
            &runtime,
            descendant.value().clone(),
            "PersonalValue".into(),
            Value::Bool(false),
            None,
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert_eq!(
            rejected.identifier(),
            Some("MATLAB:settingsFixture:GroupRejected")
        );
        assert_eq!(calls.get(), 4, "the ancestor validator ran once");
        assert_eq!(host.document_bytes().await.unwrap(), before);
        store(
            &runtime,
            &descendant,
            "PersonalValue",
            Value::Int(IntValue::U64(3)),
        )
        .await;
        assert_eq!(calls.get(), 5);
        add_setting_builtin(
            Some(runtime.clone()),
            args(
                &runtime,
                &[
                    child.value().clone(),
                    Value::string("explicit"),
                    Value::string("ValidationFcn"),
                    Value::function_handle("assert".into()),
                    Value::string("PersonalValue"),
                    Value::Bool(true),
                ],
            ),
        )
        .await
        .unwrap();
        let overridden = add_group_builtin(
            Some(runtime.clone()),
            args(
                &runtime,
                &[
                    group.value().clone(),
                    Value::string("overridden"),
                    Value::string("ValidationFcn"),
                    Value::function_handle("assert".into()),
                ],
            ),
        )
        .await
        .unwrap();
        add_setting_builtin(
            Some(runtime.clone()),
            args(
                &runtime,
                &[
                    overridden.value().clone(),
                    Value::string("bool"),
                    Value::string("PersonalValue"),
                    Value::Bool(true),
                ],
            ),
        )
        .await
        .unwrap();
        assert_eq!(
            calls.get(),
            5,
            "an immediate group default overrides its ancestor"
        );
        let snapshot = host.custom_settings(runtime.clone()).await.unwrap();
        let group = &snapshot.root.groups["checkedGroup"];
        assert_eq!(
            group.validation_function.as_deref(),
            Some("settingsValidatorFixture")
        );
        assert_eq!(group.settings["inherited"].validation_function, None);
        assert_eq!(
            group.groups["overridden"].settings["bool"].validation_function,
            None
        );
        // Clearing a validated layer proposes no value and runs no callback.
        // The active value falls back to the personal value stored earlier.
        let receiver =
            language::required(&runtime, inherited.value(), SettingsReceiverKind::Setting).unwrap();
        receiver.clear_temporary(&runtime).await.unwrap();
        assert_eq!(
            read(&runtime, &inherited, "ActiveValue").await.value(),
            &Value::Int(IntValue::U64(u64::MAX))
        );
        clear_personal_builtin(
            Some(runtime.clone()),
            args(&runtime, &[inherited.value().clone()]),
        )
        .await
        .unwrap();
        assert!(!receiver.has_active_value(&runtime).await.unwrap());
        assert_eq!(calls.get(), 5, "clearing invokes no validator");
    });
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn setting_validator_uses_exact_source_once_and_preserves_candidate_and_diagnostic() {
    block_on(async {
        let (runtime, host) = runtime();
        let _scope = runtime.enter();
        let (callback, owner) = primary_validator(&runtime);
        let calls = Rc::new(Cell::new(0));
        let reject = Rc::new(Cell::new(false));
        let cancel = Rc::new(std::cell::RefCell::new(
            None::<runmat_execution::cancellation::CancellationSource>,
        ));
        let callback_cancel = cancel.clone();
        let observed = calls.clone();
        let rejecting = reject.clone();
        let expected = owner.clone();
        let _invoker = crate::user_functions::install_local_bound_function_invoker(Rc::new(
            move |runtime, binding, arguments, outputs, lexical| {
                assert_eq!(binding.function, 811);
                assert!(binding
                    .authority
                    .local_lease(811)
                    .is_some_and(|lease| lease.matches(&expected)));
                assert_eq!(outputs, 0);
                assert!(lexical.is_none());
                assert_eq!(arguments.len(), 1);
                assert!(matches!(
                    arguments.first(),
                    Some(Value::Int(IntValue::U64(_)))
                ));
                observed.set(observed.get() + 1);
                let reject = rejecting.get();
                let cancel = callback_cancel.borrow_mut().take();
                crate::execution::admit_executable_sequence_with(&runtime, move || async move {
                    let _arguments = arguments;
                    if let Some(cancel) = cancel {
                        cancel.cancel(runmat_execution::CancellationReason::User);
                    }
                    if reject {
                        return Err(crate::build_runtime_error(
                            "fixture validation rejected candidate",
                        )
                        .with_identifier("MATLAB:settingsFixture:Rejected")
                        .build());
                    }
                    crate::execution::RootedValueSequence::new(runmat_value::ValueSequence::empty())
                        .map_err(|error| error.into_runtime_error())
                })
            },
        ))
        .unwrap();
        let root = settings_builtin(Some(runtime.clone()), args(&runtime, &[]))
            .await
            .unwrap();
        // Settings cannot be added directly to the root group.
        let root = add_group_builtin(
            Some(runtime.clone()),
            args(&runtime, &[root.value().clone(), Value::string("holder")]),
        )
        .await
        .unwrap();
        let setting = add_setting_builtin(
            Some(runtime.clone()),
            args(
                &runtime,
                &[
                    root.value().clone(),
                    Value::string("checked"),
                    Value::string("ValidationFcn"),
                    callback,
                    Value::string("PersonalValue"),
                    Value::Int(IntValue::U64(u64::MAX)),
                ],
            ),
        )
        .await
        .unwrap();
        assert_eq!(calls.get(), 1);
        assert_eq!(
            read(&runtime, &setting, "PersonalValue").await.value(),
            &Value::Int(IntValue::U64(u64::MAX))
        );
        let before = host.document_bytes().await.unwrap();
        reject.set(true);
        let error = crate::object::resolve::store_member_in_context(
            &runtime,
            setting.value().clone(),
            "PersonalValue".into(),
            Value::Int(IntValue::U64(0)),
            None,
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert_eq!(error.identifier(), Some("MATLAB:settingsFixture:Rejected"));
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        assert_eq!(calls.get(), 2);
        assert_eq!(host.document_bytes().await.unwrap(), before);
        reject.set(false);
        store(
            &runtime,
            &setting,
            "TemporaryValue",
            Value::Int(IntValue::U64(u64::MAX - 1)),
        )
        .await;
        assert_eq!(calls.get(), 3);
        assert_eq!(host.document_bytes().await.unwrap(), before);
        assert_eq!(
            read(&runtime, &setting, "ActiveValue").await.value(),
            &Value::Int(IntValue::U64(u64::MAX - 1))
        );
        // An ordinary checked call cannot bypass the validation receipt.
        let snapshot = host.custom_settings(runtime.clone()).await.unwrap();
        let identity = crate::context::SettingsReceiverIdentity::Setting {
            incarnation: snapshot.incarnation.unwrap(),
            parent: vec!["holder".into()],
            name: "checked".into(),
            identity: snapshot.root.groups["holder"].settings["checked"].identity,
        };
        assert!(host
            .mutate_custom_settings_checked(
                runtime.clone(),
                identity,
                CustomSettingsMutation::SetPersonalValue {
                    parent: vec!["holder".into()],
                    name: "checked".into(),
                    value: Value::Int(IntValue::U64(1)),
                }
            )
            .await
            .is_err());
        assert_eq!(host.document_bytes().await.unwrap(), before);
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let invocation = runtime
            .clone()
            .with_cancellation_token(cancellation.token());
        *cancel.borrow_mut() = Some(cancellation);
        assert!(crate::object::resolve::store_member_in_context(
            &invocation,
            setting.value().clone(),
            "PersonalValue".into(),
            Value::Int(IntValue::U64(5)),
            None,
            |_, _| {}
        )
        .await
        .is_err());
        assert_eq!(
            calls.get(),
            4,
            "cancellation during validation does not replay it"
        );
        assert_eq!(host.document_bytes().await.unwrap(), before);
        let fresh = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
            .with_service_ports(runtime.service_ports().clone());
        let reopened_root = settings_builtin(Some(fresh.clone()), args(&fresh, &[]))
            .await
            .unwrap();
        let reopened_holder = read(&fresh, &reopened_root, "holder").await;
        let reopened = read(&fresh, &reopened_holder, "checked").await;
        assert!(crate::object::resolve::store_member_in_context(
            &fresh,
            reopened.value().clone(),
            "PersonalValue".into(),
            Value::Int(IntValue::U64(4)),
            None,
            |_, _| {}
        )
        .await
        .is_err());
        assert_eq!(
            calls.get(),
            4,
            "a persisted recipe is not an executable binding"
        );
        assert_eq!(host.document_bytes().await.unwrap(), before);
        // The new session must reacquire a real current definition, whose
        // local ID and owner deliberately differ from the creating session.
        let _fresh_scope = fresh.enter();
        let fresh_owner = Arc::new(runmat_value::FunctionDefinitionOwner::default());
        let fresh_catalog = crate::user_functions::SourceFunctionInfo {
            source_text: None,
            source_id: runmat_types::SourceId(1201),
            name: "settingsValidatorFixture".into(),
            function: 1201,
            role: runmat_types::FunctionSourceRole::Primary,
            binding_origin: None,
            source_file: Some("settingsValidatorFixture.m".into()),
            definition_owners: Some(Arc::new(vec![(1201, fresh_owner.clone())])),
        };
        let _facts = crate::user_functions::install_source_function_catalog(Some(Arc::new(vec![
            fresh_catalog,
        ])))
        .unwrap();
        let _names =
            crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
                (name == "settingsValidatorFixture").then_some(1201)
            })))
            .unwrap();
        let _name_invoker =
            crate::user_functions::install_semantic_function_invoker(Some(Arc::new(|_, _, _| {
                panic!("reacquisition must invoke a counted definition, never its numeric hint")
            })))
            .unwrap();
        let fresh_calls = Rc::new(Cell::new(0));
        let observed = fresh_calls.clone();
        let _bound = crate::user_functions::install_local_bound_function_invoker(Rc::new(
            move |runtime, binding, arguments, outputs, _| {
                assert_eq!(binding.function, 1201);
                assert!(binding
                    .authority
                    .local_lease(1201)
                    .is_some_and(|lease| lease.matches(&fresh_owner)));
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
        store(
            &fresh,
            &reopened,
            "PersonalValue",
            Value::Int(IntValue::U64(4)),
        )
        .await;
        assert_eq!(fresh_calls.get(), 1);
        assert_eq!(
            read(&fresh, &reopened, "PersonalValue").await.value(),
            &Value::Int(IntValue::U64(4))
        );
        let _replacement =
            crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
                (name == "settingsValidatorFixture").then_some(2201)
            })))
            .unwrap();
        let _unavailable = crate::user_functions::install_source_function_catalog(None).unwrap();
        fresh.set_dynamic_function_loader(None);
        store(
            &fresh,
            &reopened,
            "TemporaryValue",
            Value::Int(IntValue::U64(6)),
        )
        .await;
        assert_eq!(
            fresh_calls.get(),
            2,
            "a selected in-session definition stays frozen after namespace replacement"
        );
        assert_eq!(
            calls.get(),
            4,
            "no old-session definition was recovered by numeric ID"
        );
    });
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn setting_validator_reentrant_replacement_refuses_commit_without_replaying_effects() {
    for inherited in [false, true] {
        block_on(async {
            let (runtime, host) = runtime();
            let _scope = runtime.enter();
            let (callback, _) = primary_validator(&runtime);
            let calls = Rc::new(Cell::new(0));
            let observed = calls.clone();
            let callback_host = host.clone();
            let _invoker = crate::user_functions::install_local_bound_function_invoker(Rc::new(
                move |runtime, binding, arguments, outputs, _| {
                    assert_eq!(binding.function, 811);
                    assert_eq!(outputs, 0);
                    observed.set(observed.get() + 1);
                    let host = callback_host.clone();
                    let selected = runtime.clone();
                    crate::execution::admit_executable_sequence_with(&runtime, move || async move {
                        let _arguments = arguments;
                        // This is a genuine reentrant transaction. No preference file
                        // lock or IndexedDB transaction may surround the callback.
                        let parent = if inherited {
                            vec!["parent".into()]
                        } else {
                            vec!["holder".into()]
                        };
                        let removal = if inherited {
                            CustomSettingsMutation::RemoveGroup {
                                parent: vec![],
                                name: "parent".into(),
                            }
                        } else {
                            CustomSettingsMutation::RemoveSetting {
                                parent: vec!["holder".into()],
                                name: "replace".into(),
                            }
                        };
                        host.mutate_custom_settings(selected.clone(), removal)
                            .await
                            .map_err(language::service_error)?;
                        if inherited {
                            host.mutate_custom_settings(
                                selected.clone(),
                                CustomSettingsMutation::AddGroup {
                                    parent: vec![],
                                    name: "parent".into(),
                                    hidden: false,
                                    validation_function: None,
                                },
                            )
                            .await
                            .map_err(language::service_error)?;
                        }
                        host.mutate_custom_settings(
                            selected,
                            CustomSettingsMutation::AddSetting {
                                parent,
                                name: "replace".into(),
                                hidden: false,
                                read_only: false,
                                personal_value: Some(Value::Int(IntValue::U64(73))),
                                validation_function: None,
                            },
                        )
                        .await
                        .map_err(language::service_error)?;
                        crate::execution::RootedValueSequence::new(
                            runmat_value::ValueSequence::empty(),
                        )
                        .map_err(|error| error.into_runtime_error())
                    })
                },
            ))
            .unwrap();
            let root = settings_builtin(Some(runtime.clone()), args(&runtime, &[]))
                .await
                .unwrap();
            let group = if inherited {
                Some(
                    add_group_builtin(
                        Some(runtime.clone()),
                        args(
                            &runtime,
                            &[
                                root.value().clone(),
                                Value::string("parent"),
                                Value::string("ValidationFcn"),
                                callback.clone(),
                            ],
                        ),
                    )
                    .await
                    .unwrap(),
                )
            } else {
                // Settings cannot be added directly to the root group.
                Some(
                    add_group_builtin(
                        Some(runtime.clone()),
                        args(&runtime, &[root.value().clone(), Value::string("holder")]),
                    )
                    .await
                    .unwrap(),
                )
            };
            let mut inputs = vec![
                group.as_ref().unwrap_or(&root).value().clone(),
                Value::string("replace"),
            ];
            if !inherited {
                inputs.extend([Value::string("ValidationFcn"), callback]);
            } else {
                drop(callback);
            }
            let setting = add_setting_builtin(Some(runtime.clone()), args(&runtime, &inputs))
                .await
                .unwrap();
            drop(inputs);
            assert_eq!(
                calls.get(),
                0,
                "creation without a candidate does not invoke validation"
            );
            let failure = crate::object::resolve::store_member_in_context(
                &runtime,
                setting.value().clone(),
                "PersonalValue".into(),
                Value::Int(IntValue::U64(99)),
                None,
                |_, _| {},
            )
            .await
            .unwrap_err();
            assert_eq!(failure.gpu_gather_retry, crate::GpuGatherRetry::Never);
            assert_eq!(calls.get(), 1);
            let parent = if inherited {
                read(&runtime, &root, "parent").await
            } else {
                read(&runtime, &root, "holder").await
            };
            let replacement = read(&runtime, &parent, "replace").await;
            assert_eq!(
                read(&runtime, &replacement, "PersonalValue").await.value(),
                &Value::Int(IntValue::U64(73))
            );
        });
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn setting_validator_freezes_before_poll_and_releases_pending_authority_on_drop() {
    for inherited in [false, true] {
        block_on(async {
            let (runtime, host) = runtime();
            let _scope = runtime.enter();
            let (callback, owner) = primary_validator(&runtime);
            let Value::BoundFunctionHandle(handle) = &callback else {
                panic!("exact source fixture")
            };
            for name in [
                "sqrt",
                "settingsValidatorFixture",
                "pkg.validateValue",
                "_pkg._validate_2",
            ] {
                let mut source_alias = handle.clone().into_data();
                source_alias.name = name.into();
                let source_alias =
                    crate::context::settings::validation::SettingsValidator::prepare(
                        &runtime,
                        Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
                            source_alias,
                        )),
                    )
                    .unwrap();
                assert_eq!(source_alias.name(), name);
                drop(source_alias); // spelling does not select builtin metadata or retain an extra definition lease
            }
            for name in [
                "",
                "@assert",
                " assert",
                "assert ",
                ".assert",
                "pkg.",
                "pkg..check",
                "a/b",
                "a\\b",
                "check(x)",
                "a + b",
                "1check",
                "pkg.check\n",
                "éclair",
            ] {
                let mut source_alias = handle.clone().into_data();
                source_alias.name = name.into();
                assert!(
                    crate::context::settings::validation::SettingsValidator::prepare(
                        &runtime,
                        Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
                            source_alias
                        )),
                    )
                    .is_err(),
                    "{name:?}"
                );
            }
            for role in [
                runmat_types::FunctionSourceRole::Nested,
                runmat_types::FunctionSourceRole::Anonymous,
                runmat_types::FunctionSourceRole::Local,
                runmat_types::FunctionSourceRole::Unknown,
            ] {
                let mut data = handle.clone().into_data();
                data.source_role = role;
                assert!(
                    crate::context::settings::validation::SettingsValidator::prepare(
                        &runtime,
                        Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
                            data
                        ))
                    )
                    .is_err()
                );
            }
            assert!(
                crate::context::settings::validation::SettingsValidator::prepare(
                    &runtime,
                    Value::function_handle("unresolvedSettingsValidator".into())
                )
                .is_err()
            );
            let calls = Rc::new(Cell::new(0));
            let observed = calls.clone();
            let _invoker = crate::user_functions::install_local_bound_function_invoker(Rc::new(
                move |runtime, binding, arguments, outputs, _| {
                    assert_eq!(
                        binding.function, 811,
                        "later name publication cannot retarget the frozen validator"
                    );
                    assert_eq!(outputs, 0);
                    observed.set(observed.get() + 1);
                    crate::execution::admit_executable_sequence_with(&runtime, move || async move {
                        let _arguments = arguments;
                        futures::future::pending::<()>().await;
                        unreachable!()
                    })
                },
            ))
            .unwrap();
            let root = settings_builtin(Some(runtime.clone()), args(&runtime, &[]))
                .await
                .unwrap();
            let group = if inherited {
                Some(
                    add_group_builtin(
                        Some(runtime.clone()),
                        args(
                            &runtime,
                            &[
                                root.value().clone(),
                                Value::string("parent"),
                                Value::string("ValidationFcn"),
                                callback.clone(),
                            ],
                        ),
                    )
                    .await
                    .unwrap(),
                )
            } else {
                // Settings cannot be added directly to the root group.
                Some(
                    add_group_builtin(
                        Some(runtime.clone()),
                        args(&runtime, &[root.value().clone(), Value::string("holder")]),
                    )
                    .await
                    .unwrap(),
                )
            };
            let mut inputs = vec![
                group.as_ref().unwrap_or(&root).value().clone(),
                Value::string("pending"),
            ];
            if !inherited {
                inputs.extend([Value::string("ValidationFcn"), callback]);
            } else {
                drop(callback);
            }
            let setting = add_setting_builtin(Some(runtime.clone()), args(&runtime, &inputs))
                .await
                .unwrap();
            drop(inputs);
            let receiver =
                language::required(&runtime, setting.value(), SettingsReceiverKind::Setting)
                    .unwrap();
            let before = host.document_bytes().await.unwrap();
            let mut pending = receiver.set_temporary(
                &runtime,
                RootedValue::in_context(Value::Int(IntValue::U64(7)), &runtime).unwrap(),
            );
            let _shadow =
                crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
                    (name == "settingsValidatorFixture").then_some(812)
                })))
                .unwrap();
            assert!(
                owner.has_handles(),
                "future and registry retain the actual selected definition"
            );
            assert!(futures::poll!(&mut pending).is_pending());
            assert_eq!(calls.get(), 1);
            let cleanup = std::mem::take(&mut *runtime.state().resource_cleanup.0.borrow_mut());
            for release in cleanup {
                release();
            }
            assert!(
                owner.has_handles(),
                "the pending callback still owns its definition after session-resource retirement"
            );
            drop(pending);
            assert!(
                !owner.has_handles(),
                "dropping callback work releases its counted definition lease"
            );
            assert_eq!(host.document_bytes().await.unwrap(), before);
        });
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn documented_settings_validators_guard_values_through_group_and_setting() {
    block_on(async {
        let (runtime, host) = runtime();
        let _scope = runtime.enter();
        let root = settings_builtin(Some(runtime.clone()), args(&runtime, &[]))
            .await
            .unwrap();
        let group = add_group_builtin(
            Some(runtime.clone()),
            args(
                &runtime,
                &[
                    root.value().clone(),
                    Value::string("documentedValidators"),
                    Value::string("ValidationFcn"),
                    Value::function_handle("matlab.settings.mustBeLogicalScalar".into()),
                ],
            ),
        )
        .await
        .unwrap();
        let nested = add_group_builtin(
            Some(runtime.clone()),
            args(&runtime, &[group.value().clone(), Value::string("nested")]),
        )
        .await
        .unwrap();
        // The nested setting inherits the group's logical validator.
        let flag = add_setting_builtin(
            Some(runtime.clone()),
            args(
                &runtime,
                &[
                    nested.value().clone(),
                    Value::string("Enabled"),
                    Value::string("PersonalValue"),
                    Value::Bool(true),
                ],
            ),
        )
        .await
        .unwrap();
        let before = host.document_bytes().await.unwrap();
        let rejected = crate::object::resolve::store_member_in_context(
            &runtime,
            flag.value().clone(),
            "PersonalValue".into(),
            Value::Num(1.0),
            None,
            |_, _| {},
        )
        .await
        .unwrap_err();
        assert_eq!(
            rejected.identifier(),
            Some("RunMat:matlab.settings.mustBeLogicalScalar:ValidationFailed"),
            "{rejected}"
        );
        assert_eq!(host.document_bytes().await.unwrap(), before);
        // A setting's own validator overrides the inherited one.
        let width = add_setting_builtin(
            Some(runtime.clone()),
            args(
                &runtime,
                &[
                    nested.value().clone(),
                    Value::string("MaxWidth"),
                    Value::string("ValidationFcn"),
                    Value::function_handle("matlab.settings.mustBeIntegerScalar".into()),
                    Value::string("PersonalValue"),
                    Value::Num(75.0),
                ],
            ),
        )
        .await
        .unwrap();
        store(&runtime, &width, "TemporaryValue", Value::Num(80.0)).await;
        assert_eq!(
            read(&runtime, &width, "ActiveValue").await.value(),
            &Value::Num(80.0)
        );
        assert!(crate::object::resolve::store_member_in_context(
            &runtime,
            width.value().clone(),
            "TemporaryValue".into(),
            Value::Num(80.5),
            None,
            |_, _| {},
        )
        .await
        .is_err());
        assert_eq!(
            read(&runtime, &width, "ActiveValue").await.value(),
            &Value::Num(80.0)
        );
        clear_temporary_builtin(
            Some(runtime.clone()),
            args(&runtime, &[width.value().clone()]),
        )
        .await
        .unwrap();
        assert_eq!(
            read(&runtime, &width, "ActiveValue").await.value(),
            &Value::Num(75.0)
        );
        for (name, value) in [
            (
                "matlab.settings.mustBeStringScalar",
                Value::string("Apple Hill"),
            ),
            ("matlab.settings.mustBeNumericScalar", Value::Num(3.0)),
        ] {
            add_setting_builtin(
                Some(runtime.clone()),
                args(
                    &runtime,
                    &[
                        nested.value().clone(),
                        Value::string(name.rsplit('.').next().unwrap()),
                        Value::string("ValidationFcn"),
                        Value::function_handle(name.into()),
                        Value::string("PersonalValue"),
                        value,
                    ],
                ),
            )
            .await
            .unwrap();
        }
        let rejected = add_setting_builtin(
            Some(runtime.clone()),
            args(
                &runtime,
                &[
                    nested.value().clone(),
                    Value::string("Address"),
                    Value::string("ValidationFcn"),
                    Value::function_handle("matlab.settings.mustBeStringScalar".into()),
                    Value::string("PersonalValue"),
                    Value::CharArray(runmat_value::CharArray::new_row("Apple Hill")),
                ],
            ),
        )
        .await
        .unwrap_err();
        assert_eq!(
            rejected.identifier(),
            Some("RunMat:matlab.settings.mustBeStringScalar:ValidationFailed"),
            "{rejected}"
        );
        let present = has_setting_builtin(
            Some(runtime.clone()),
            args(
                &runtime,
                &[nested.value().clone(), Value::string("Address")],
            ),
        )
        .await
        .unwrap();
        assert_eq!(present.value(), &Value::Bool(false));
    });
}

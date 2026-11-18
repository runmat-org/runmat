use super::*;
use crate::execution::value_codec::encode_durable_value;
use crate::execution::RuntimeExecutionService;
use futures::executor::block_on;
use runmat_execution::cancellation::CancellationSource;
use runmat_execution::CancellationReason;
use runmat_value::{CellArray, CharArray, DynamicPropertyDef, IntValue};

#[path = "tests/lifecycle.rs"]
mod lifecycle;

fn runtime() -> RuntimeContext {
    RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn settings_validator_recipe_admission_is_shared_by_mutation_and_document_reopen() {
    use crate::context::CustomSettingsMutation::{AddGroup, AddSetting};
    for function in [
        "assert",
        "settingsValidatorFixture",
        "pkg.validateValue",
        "_pkg._validate_2",
    ] {
        let service = IsolatedMemoryPreferenceService::new();
        for mutation in [
            AddGroup {
                parent: vec![],
                name: "group".into(),
                hidden: false,
                validation_function: Some(function.into()),
            },
            AddSetting {
                parent: vec![],
                name: "setting".into(),
                hidden: false,
                read_only: false,
                personal_value: None,
                validation_function: Some(function.into()),
            },
        ] {
            block_on(service.mutate_custom_settings(runtime(), mutation)).unwrap();
        }
        let bytes = block_on(service.document_bytes()).unwrap();
        let reopened = IsolatedMemoryPreferenceService::from_document_bytes(&bytes).unwrap();
        let snapshot = block_on(reopened.custom_settings(runtime())).unwrap();
        assert_eq!(
            snapshot.root.groups["group"].validation_function.as_deref(),
            Some(function)
        );
        assert_eq!(
            snapshot.root.settings["setting"]
                .validation_function
                .as_deref(),
            Some(function)
        );
        assert_eq!(block_on(reopened.document_bytes()).unwrap(), bytes);
        // An inert recipe alone grants no executable identity. Malformed
        // spellings reject instead of trimming or resetting the stored tree.
        for invalid in [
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
            for group in [false, true] {
                let mutation = if group {
                    AddGroup {
                        parent: vec![],
                        name: "invalid".into(),
                        hidden: false,
                        validation_function: Some(invalid.into()),
                    }
                } else {
                    AddSetting {
                        parent: vec![],
                        name: "invalid".into(),
                        hidden: false,
                        read_only: false,
                        personal_value: None,
                        validation_function: Some(invalid.into()),
                    }
                };
                assert!(
                    block_on(service.mutate_custom_settings(runtime(), mutation)).is_err(),
                    "{invalid:?}"
                );
                assert_eq!(block_on(service.document_bytes()).unwrap(), bytes);
                let mut document: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                let container = if group { "groups" } else { "settings" };
                let name = if group { "group" } else { "setting" };
                document["custom_settings"]["root"][container][name]["validation_function"] =
                    serde_json::Value::String(invalid.into());
                assert!(
                    IsolatedMemoryPreferenceService::from_document_bytes(
                        &serde_json::to_vec(&document).unwrap()
                    )
                    .is_err(),
                    "{invalid:?}"
                );
            }
        }
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn settings_validation_receipt_must_match_exact_encoded_candidate_at_commit() {
    use crate::context::preferences::settings::SettingsValidationProof;
    use crate::context::{CustomSettingsMutation::*, SettingsReceiverIdentity as Identity};
    let service = IsolatedMemoryPreferenceService::new();
    let created = block_on(service.mutate_custom_settings_checked(
        runtime(),
        Identity::Root,
        AddSetting {
            parent: vec![],
            name: "validated".into(),
            hidden: false,
            read_only: false,
            personal_value: None,
            validation_function: Some("settingsValidatorFixture".into()),
        },
    ))
    .unwrap()
    .created
    .unwrap();
    let before = block_on(service.document_bytes()).unwrap();
    let one = encode_durable_value(&Value::Int(IntValue::U64(1))).unwrap();
    let two = encode_durable_value(&Value::Int(IntValue::U64(2))).unwrap();
    for (function, value) in [
        ("settingsValidatorFixture", two),
        ("differentValidator", one.clone()),
    ] {
        let prepared = crate::context::PreparedSettingsMutation {
            mutation: SetPersonalValue {
                parent: vec![],
                name: "validated".into(),
                value: one.clone(),
            },
            proof: Some(SettingsValidationProof {
                function: function.into(),
                owner: Some(created.clone()),
                value,
            }),
        };
        assert!(block_on(service.commit_prepared_custom_settings(
            runtime(),
            created.clone(),
            prepared
        ))
        .is_err());
        assert_eq!(block_on(service.document_bytes()).unwrap(), before);
    }
    let group = block_on(service.mutate_custom_settings_checked(
        runtime(),
        Identity::Root,
        AddGroup {
            parent: vec![],
            name: "group".into(),
            hidden: false,
            validation_function: Some("settingsValidatorFixture".into()),
        },
    ))
    .unwrap()
    .created
    .unwrap();
    let inherited = block_on(service.mutate_custom_settings_checked(
        runtime(),
        group.clone(),
        AddSetting {
            parent: vec!["group".into()],
            name: "inherited".into(),
            hidden: false,
            read_only: false,
            personal_value: None,
            validation_function: None,
        },
    ))
    .unwrap()
    .created
    .unwrap();
    let before = block_on(service.document_bytes()).unwrap();
    for owner in [
        None,
        Some(created),
        Some(inherited.clone()),
        Some(group.clone()),
    ] {
        let accepted = owner.as_ref() == Some(&group);
        let prepared = crate::context::PreparedSettingsMutation {
            mutation: SetPersonalValue {
                parent: vec!["group".into()],
                name: "inherited".into(),
                value: one.clone(),
            },
            proof: Some(SettingsValidationProof {
                function: "settingsValidatorFixture".into(),
                owner,
                value: one.clone(),
            }),
        };
        let result = block_on(service.commit_prepared_custom_settings(
            runtime(),
            inherited.clone(),
            prepared,
        ));
        assert_eq!(
            result.is_ok(),
            accepted,
            "a valid receipt must name the exact defining group"
        );
        if !accepted {
            assert_eq!(block_on(service.document_bytes()).unwrap(), before);
        }
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn checked_settings_receivers_reject_recreated_nodes_at_commit() {
    use crate::context::{CustomSettingsMutation::*, SettingsReceiverIdentity as Identity};
    let service = IsolatedMemoryPreferenceService::new();
    block_on(service.mutate_custom_settings_checked(
        runtime(),
        Identity::Root,
        AddGroup {
            parent: vec![],
            name: "tool".into(),
            hidden: false,
            validation_function: None,
        },
    ))
    .unwrap();
    let snapshot = block_on(service.custom_settings(runtime())).unwrap();
    let group = Identity::Group {
        incarnation: snapshot.incarnation.unwrap(),
        path: vec!["tool".into()],
        identity: snapshot.root.groups["tool"].identity,
    };
    let add = || AddSetting {
        parent: vec!["tool".into()],
        name: "value".into(),
        hidden: false,
        read_only: false,
        validation_function: None,
        personal_value: Some(Value::Num(1.)),
    };
    let added =
        block_on(service.mutate_custom_settings_checked(runtime(), group.clone(), add())).unwrap();
    let snapshot = block_on(service.custom_settings(runtime())).unwrap();
    let setting = Identity::Setting {
        incarnation: snapshot.incarnation.unwrap(),
        parent: vec!["tool".into()],
        name: "value".into(),
        identity: snapshot.root.groups["tool"].settings["value"].identity,
    };
    assert_eq!(added.created, Some(setting.clone()));
    assert!(added.removed.is_empty());
    // Construct the original receiver's future before another transaction
    // removes and recreates its target. Authorization must occur at commit.
    let stale_write = service.mutate_custom_settings_checked(
        runtime(),
        setting.clone(),
        SetPersonalValue {
            parent: vec!["tool".into()],
            name: "value".into(),
            value: Value::Num(99.),
        },
    );
    let removed = block_on(service.mutate_custom_settings_checked(
        runtime(),
        group.clone(),
        RemoveSetting {
            parent: vec!["tool".into()],
            name: "value".into(),
        },
    ))
    .unwrap();
    assert_eq!(removed.removed, vec![setting.clone()]);
    assert!(removed.created.is_none());
    block_on(service.mutate_custom_settings_checked(runtime(), group.clone(), add())).unwrap();
    let before = block_on(service.document_bytes()).unwrap();
    assert!(block_on(stale_write).is_err());
    assert!(block_on(service.mutate_custom_settings_checked(
        runtime(),
        setting,
        AddGroup {
            parent: vec![],
            name: "wrongReceiver".into(),
            hidden: false,
            validation_function: None,
        }
    ))
    .is_err());
    assert_eq!(block_on(service.document_bytes()).unwrap(), before);
    block_on(service.mutate_custom_settings_checked(
        runtime(),
        Identity::Root,
        RemoveGroup {
            parent: vec![],
            name: "tool".into(),
        },
    ))
    .unwrap();
    block_on(service.mutate_custom_settings_checked(
        runtime(),
        Identity::Root,
        AddGroup {
            parent: vec![],
            name: "tool".into(),
            hidden: false,
            validation_function: None,
        },
    ))
    .unwrap();
    assert!(
        block_on(service.mutate_custom_settings_checked(runtime(), group.clone(), add())).is_err()
    );
    let reset = IsolatedMemoryPreferenceService::new();
    block_on(reset.mutate_custom_settings_checked(
        runtime(),
        Identity::Root,
        AddGroup {
            parent: vec![],
            name: "tool".into(),
            hidden: false,
            validation_function: None,
        },
    ))
    .unwrap();
    // The sequence is one again, but a different document cannot authorize
    // this original receiver even when its path and sequence coincide.
    assert_eq!(
        block_on(reset.custom_settings(runtime()))
            .unwrap()
            .root
            .groups["tool"]
            .identity,
        1
    );
    assert!(block_on(reset.mutate_custom_settings_checked(runtime(), group, add())).is_err());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn custom_settings_share_the_real_document_without_aliasing_flat_preferences() {
    use crate::context::CustomSettingsMutation::*;
    let service = IsolatedMemoryPreferenceService::new();
    block_on(service.set_many(
        runtime(),
        "custom".into(),
        vec![("wide".into(), Value::Num(7.))],
    ))
    .unwrap();
    for mutation in [
        AddGroup {
            parent: vec![],
            name: "custom".into(),
            hidden: false,
            validation_function: None,
        },
        AddGroup {
            parent: vec!["custom".into()],
            name: "literal.child".into(),
            hidden: true,
            validation_function: None,
        },
        AddSetting {
            parent: vec!["custom".into(), "literal.child".into()],
            name: "wide".into(),
            hidden: true,
            read_only: false,
            validation_function: None,
            personal_value: Some(Value::Int(IntValue::U64(u64::MAX))),
        },
        AddSetting {
            parent: vec!["custom".into()],
            name: "fixed".into(),
            hidden: false,
            read_only: true,
            validation_function: None,
            personal_value: Some(Value::Num(3.)),
        },
    ] {
        block_on(service.mutate_custom_settings(runtime(), mutation)).unwrap();
    }
    let before = block_on(service.document_bytes()).unwrap();
    for mutation in [
        AddGroup {
            parent: vec![],
            name: "custom".into(),
            hidden: false,
            validation_function: None,
        },
        AddGroup {
            parent: vec!["custom".into()],
            name: "fixed".into(),
            hidden: false,
            validation_function: None,
        },
        AddGroup {
            parent: vec![],
            name: "hasGroup".into(),
            hidden: false,
            validation_function: None,
        },
        SetPersonalValue {
            parent: vec!["custom".into()],
            name: "fixed".into(),
            value: Value::Num(9.),
        },
        ClearPersonalValue {
            parent: vec!["custom".into()],
            name: "fixed".into(),
        },
        AddSetting {
            parent: vec![],
            name: "bad".into(),
            hidden: false,
            read_only: true,
            validation_function: None,
            personal_value: None,
        },
    ] {
        assert!(block_on(service.mutate_custom_settings(runtime(), mutation)).is_err());
        assert_eq!(block_on(service.document_bytes()).unwrap(), before);
    }
    let reopened = IsolatedMemoryPreferenceService::from_document_bytes(&before).unwrap();
    let tree = block_on(reopened.custom_settings(runtime())).unwrap();
    let child = &tree.root.groups["custom"].groups["literal.child"];
    assert!(child.hidden);
    assert!(child.settings["wide"].hidden);
    assert_eq!(
        child.settings["wide"].personal_value,
        Some(Value::Int(IntValue::U64(u64::MAX)))
    );
    assert_eq!(
        block_on(reopened.group_values(runtime(), "custom".into()))
            .unwrap()
            .unwrap()["wide"],
        Value::Num(7.)
    );
    block_on(reopened.mutate_custom_settings(
        runtime(),
        ClearPersonalValue {
            parent: vec!["custom".into(), "literal.child".into()],
            name: "wide".into(),
        },
    ))
    .unwrap();
    assert!(block_on(reopened.custom_settings(runtime()))
        .unwrap()
        .root
        .groups["custom"]
        .groups["literal.child"]
        .settings["wide"]
        .personal_value
        .is_none());
    let cleared = block_on(reopened.document_bytes()).unwrap();
    assert!(block_on(reopened.mutate_custom_settings(
        runtime(),
        ClearPersonalValue {
            parent: vec!["custom".into(), "literal.child".into()],
            name: "wide".into()
        }
    ))
    .is_err());
    let cancellation = CancellationSource::new();
    cancellation.cancel(CancellationReason::User);
    assert!(block_on(reopened.mutate_custom_settings(
        runtime().with_cancellation_token(cancellation.token()),
        RemoveGroup {
            parent: vec![],
            name: "custom".into()
        }
    ))
    .is_err());
    assert!(block_on(reopened.mutate_custom_settings(
        runtime(),
        AddSetting {
            parent: vec![],
            name: "callable".into(),
            hidden: false,
            read_only: false,
            validation_function: None,
            personal_value: Some(Value::FunctionHandle("session_function".into()))
        }
    ))
    .is_err());
    assert_eq!(block_on(reopened.document_bytes()).unwrap(), cleared);
    let removed = block_on(reopened.mutate_custom_settings_checked(
        runtime(),
        crate::context::SettingsReceiverIdentity::Root,
        RemoveGroup {
            parent: vec![],
            name: "custom".into(),
        },
    ))
    .unwrap();
    assert!(removed.created.is_none());
    assert_eq!(
        removed.removed.len(),
        4,
        "both groups and both settings are retired"
    );
    assert!(removed
        .removed
        .contains(&crate::context::SettingsReceiverIdentity::Setting {
            incarnation: tree.incarnation.unwrap(),
            parent: vec!["custom".into(), "literal.child".into()],
            name: "wide".into(),
            identity: child.settings["wide"].identity,
        }));
    assert!(block_on(reopened.custom_settings(runtime()))
        .unwrap()
        .root
        .groups
        .is_empty());
    block_on(reopened.mutate_custom_settings(
        runtime(),
        AddGroup {
            parent: vec![],
            name: "custom".into(),
            hidden: false,
            validation_function: None,
        },
    ))
    .unwrap();
    assert!(
        block_on(reopened.custom_settings(runtime()))
            .unwrap()
            .root
            .groups["custom"]
            .identity
            > tree.root.groups["custom"].identity
    );
    assert!(block_on(reopened.group_values(runtime(), "custom".into()))
        .unwrap()
        .is_some());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn isolated_user_path_is_distinct_and_reopens_with_exact_text_and_revision() {
    let service = IsolatedMemoryPreferenceService::new();
    let initial = block_on(RuntimeUserPathService::read(&service, runtime())).unwrap();
    assert_eq!(initial.setting, crate::context::UserPathSetting::Default);
    assert_eq!(initial.revision, 0);
    let set = block_on(RuntimeUserPathService::commit(
        &service,
        runtime(),
        UserPathMutation::Set("relative/MiXeD".into()),
    ))
    .unwrap();
    assert_eq!(set.revision, 1);
    assert_eq!(
        set.setting,
        crate::context::UserPathSetting::Custom("relative/MiXeD".into())
    );
    let reopened = IsolatedMemoryPreferenceService::from_document_bytes(
        &block_on(service.document_bytes()).unwrap(),
    )
    .unwrap();
    assert_eq!(
        block_on(RuntimeUserPathService::read(&reopened, runtime())).unwrap(),
        set
    );
    assert!(block_on(reopened.all_groups(runtime())).unwrap().is_empty());
    let clear = block_on(RuntimeUserPathService::commit(
        &reopened,
        runtime(),
        UserPathMutation::Clear,
    ))
    .unwrap();
    assert_eq!(clear.revision, 2);
    assert_eq!(clear.setting, crate::context::UserPathSetting::Cleared);
    let reset = block_on(RuntimeUserPathService::commit(
        &reopened,
        runtime(),
        UserPathMutation::Reset,
    ))
    .unwrap();
    assert_eq!(reset.revision, 3);
    assert_eq!(reset.setting, crate::context::UserPathSetting::Default);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn cloned_authority_shares_commits_but_separate_authority_is_isolated() {
    let service = IsolatedMemoryPreferenceService::new();
    let clone = service.clone();
    let isolated = IsolatedMemoryPreferenceService::new();
    block_on(service.set_many(
        runtime(),
        "app".into(),
        vec![("wide".into(), Value::Int(IntValue::U64(u64::MAX)))],
    ))
    .expect("commit");
    assert_eq!(
        block_on(clone.group_values(runtime(), "app".into()))
            .expect("shared read")
            .unwrap()["wide"],
        Value::Int(IntValue::U64(u64::MAX))
    );
    assert!(block_on(isolated.group_values(runtime(), "app".into()))
        .expect("isolated read")
        .is_none());
    let reopened = IsolatedMemoryPreferenceService::from_document_bytes(
        &block_on(service.document_bytes()).unwrap(),
    )
    .expect("versioned document");
    assert_eq!(
        block_on(reopened.group_values(runtime(), "app".into()))
            .unwrap()
            .unwrap()["wide"],
        Value::Int(IntValue::U64(u64::MAX))
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn ignored_defaults_are_not_encoded_and_missing_defaults_publish_atomically() {
    let service = IsolatedMemoryPreferenceService::new();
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
    .expect("only first missing default is encoded");
    assert_eq!(
        values,
        vec![Value::Num(7.0), Value::Num(9.0), Value::Num(9.0)]
    );
    let existing = block_on(service.read_or_create_many(
        runtime(),
        "app".into(),
        vec!["existing".into()],
        Some(vec![ignored.clone()]),
    ))
    .expect("ignored callable default does not narrow existing-value form");
    assert_eq!(existing, vec![Value::Num(7.0)]);
    let error = block_on(service.read_or_create_many(
        runtime(),
        "app".into(),
        vec!["would-insert".into(), "invalid".into()],
        Some(vec![Value::Num(2.0), ignored]),
    ))
    .expect_err("later invalid missing default blocks entire batch");
    assert!(matches!(error, PreferenceServiceError::ValueEncoding(_)));
    let stored = block_on(service.group_values(runtime(), "app".into()))
        .unwrap()
        .unwrap();
    assert_eq!(stored.len(), 2);
    assert!(!stored.contains_key("would-insert"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn late_unsupported_value_and_missing_name_leave_transaction_unchanged() {
    let service = IsolatedMemoryPreferenceService::new();
    let error = block_on(service.set_many(
        runtime(),
        "app".into(),
        vec![
            ("first".into(), Value::Num(2.0)),
            (
                "later".into(),
                Value::FunctionHandle("session_function".into()),
            ),
        ],
    ))
    .expect_err("session-bound callable cannot persist");
    assert!(matches!(error, PreferenceServiceError::ValueEncoding(_)));
    assert!(block_on(service.group_values(runtime(), "app".into()))
        .unwrap()
        .is_none());

    let error = block_on(service.read_or_create_many(
        runtime(),
        "app".into(),
        vec!["first".into(), "missing".into()],
        None,
    ))
    .expect_err("missing later name");
    assert!(matches!(error, PreferenceServiceError::Missing { .. }));
    assert!(block_on(service.group_values(runtime(), "app".into()))
        .unwrap()
        .is_none());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn defaults_are_one_ordered_transaction_and_nested_bits_round_trip() {
    let service = IsolatedMemoryPreferenceService::new();
    let mut structure = runmat_value::UnboundedStructValueBuilder::new();
    structure.insert("wide", Value::Int(IntValue::I64(i64::MIN)));
    structure.insert("nan", Value::Num(f64::from_bits(0x7ff8_0000_0000_0042)));
    let nested =
        Value::Cell(CellArray::new(vec![Value::Struct(structure.finish())], 1, 1).unwrap());
    let values = block_on(service.read_or_create_many(
        runtime(),
        "app".into(),
        vec!["same".into(), "same".into()],
        Some(vec![nested.clone(), Value::Num(0.0)]),
    ))
    .expect("commit first default once");
    assert_eq!(values.len(), 2);
    let expected = encode_durable_value(&nested).unwrap();
    for value in &values {
        assert_eq!(encode_durable_value(value).unwrap(), expected);
    }
    let stored = block_on(service.group_values(runtime(), "app".into()))
        .unwrap()
        .unwrap();
    let Value::Cell(cell) = &stored["same"] else {
        panic!("nested cell");
    };
    let Value::Struct(structure) = &cell.data()[0] else {
        panic!("nested structure");
    };
    assert_eq!(
        structure.fields["wide"],
        Value::Int(IntValue::I64(i64::MIN))
    );
    let Value::Num(number) = &structure.fields["nan"] else {
        panic!("nested number");
    };
    assert_eq!(number.to_bits(), 0x7ff8_0000_0000_0042);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn unpolled_and_dropped_mutations_have_no_publication() {
    let service = IsolatedMemoryPreferenceService::new();
    let future = service.set_many(
        runtime(),
        "app".into(),
        vec![("name".into(), Value::Num(1.0))],
    );
    drop(future);
    assert!(block_on(service.group_values(runtime(), "app".into()))
        .unwrap()
        .is_none());
    assert_eq!(
        service.visit_retained_values(&mut |_| panic!("no runtime value retained")),
        Some(())
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn cancelled_generation_cannot_publish_or_reuse_another_authority() {
    let service = IsolatedMemoryPreferenceService::new();
    let cancellation = CancellationSource::new();
    cancellation.cancel(CancellationReason::User);
    let cancelled = runtime().with_cancellation_token(cancellation.token());
    let error = block_on(service.set_many(
        cancelled,
        "app".into(),
        vec![("name".into(), Value::Num(1.0))],
    ))
    .unwrap_err();
    assert!(matches!(
        error,
        PreferenceServiceError::Execution(crate::execution::ExecutionServiceError::Cancelled)
    ));
    assert!(block_on(service.group_values(runtime(), "app".into()))
        .unwrap()
        .is_none());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn admitted_character_ranks_and_dynamic_definition_names_survive_reopen() {
    let service = IsolatedMemoryPreferenceService::new();
    let mut object = runmat_value::UnboundedObjectBuilder::new("PreferencePayload");
    let definition = DynamicPropertyDef::new(
        "definition_name".into(),
        runmat_types::ClassIdentity::new("PreferencePayload").unwrap(),
    );
    object.insert_dynamic("map_key".into(), definition);
    let entries = vec![
        (
            "rank_one".into(),
            Value::CharArray(
                CharArray::from_unicode_scalars_with_shape(vec!['a', 'b'], vec![2]).unwrap(),
            ),
        ),
        (
            "empty_rank".into(),
            Value::CharArray(
                CharArray::from_code_units_with_shape(Vec::new(), Vec::new()).unwrap(),
            ),
        ),
        (
            "paged".into(),
            Value::CharArray(
                CharArray::from_unicode_scalars_with_shape(vec!['x', 'y'], vec![1, 1, 2]).unwrap(),
            ),
        ),
        ("object".into(), Value::Object(object.finish())),
    ];
    block_on(service.set_many(runtime(), "app".into(), entries.clone())).unwrap();
    let current = block_on(service.group_values(runtime(), "app".into()))
        .unwrap()
        .unwrap();
    let reopened = IsolatedMemoryPreferenceService::from_document_bytes(
        &block_on(service.document_bytes()).unwrap(),
    )
    .unwrap();
    let durable = block_on(reopened.group_values(runtime(), "app".into()))
        .unwrap()
        .unwrap();
    for (name, value) in entries {
        assert_eq!(current[&name], value);
        assert_eq!(durable[&name], value);
    }
}

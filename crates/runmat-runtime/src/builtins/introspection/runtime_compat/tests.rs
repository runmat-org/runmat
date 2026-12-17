use super::*;
use crate::builtins::common::test_support::builtin_arguments;
use futures::executor::block_on;

struct Finite(crate::context::host_effect::ManagedHostEffectLedger);
impl crate::context::RuntimeParallelService for Finite {
    fn supports(&self, _: crate::context::ParallelCapability) -> bool {
        false
    }
    fn placement_resources(&self) -> crate::context::RuntimeParallelResources {
        let snapshot = self.0.snapshot();
        crate::context::RuntimeParallelResources {
            memory_available_bytes: Some(snapshot.free_bytes()),
            epoch: snapshot.epoch,
            ..Default::default()
        }
    }
    fn managed_host_effect_ledger(
        &self,
    ) -> Option<crate::context::host_effect::ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

#[test]
fn release_object_charges_its_finite_result_and_preserves_cancel_origin() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
    };
    use std::rc::Rc;
    let managed = |ledger: &ManagedHostEffectLedger| {
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
            .with_service_ports(
                RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
            )
    };
    let construct = |runtime| {
        block_on(matlab_release_builtin(
            Some(runtime),
            builtin_arguments(vec![]),
        ))
    };
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = managed(&ledger);
    let output = construct(runtime.clone()).unwrap();
    let Value::Object(snapshot) = output.value() else {
        panic!("finite release value object");
    };
    assert!(!snapshot.has_native_payload());
    let retained = ledger.snapshot().live_reserved_bytes;
    assert!(retained > 0);
    let read = |base, field: &str| {
        block_on(
            crate::object::resolve::read_member_sequence_text_with_context(
                Some(&runtime),
                base,
                field.into(),
                true,
                None,
            ),
        )
        .and_then(crate::execution::RootedValueSequence::try_into_single)
    };
    let date = read(output.value().clone(), "Date").unwrap();
    assert_release_date(date.value(), (2026, 3, 21));
    let release = read(output.value().clone(), "Release").unwrap();
    assert_eq!(
        release.value(),
        &Value::from(crate::compatibility::MATLAB_COMPATIBILITY_RELEASE)
    );
    drop(release);
    let format = read(date.value().clone(), "Format").unwrap();
    assert_eq!(format.value(), &Value::from("dd-MMM-yyyy"));
    drop(format);
    assert_eq!(ledger.snapshot().live_reserved_bytes, retained);

    let alias = output.value().clone();
    drop(output);
    assert!(ledger.snapshot().live_reserved_bytes > 0);

    let replace_class = |identity: runmat_types::StaticClassIdentity| {
        let _scope = runtime.enter();
        let nominal = crate::class_registry::get_class(&identity.owned()).unwrap();
        crate::class_registry::register_class(nominal);
    };
    replace_class(RELEASE_CLASS);
    let error = read(alias.clone(), "Release").unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:parallel:InfrastructureFailure")
    );
    let error = block_on(
        crate::object::dispatch::call_method_or_member_index_with_fallback_in_context(
            &runtime,
            alias.clone(),
            "Release".to_owned(),
            vec![],
            1,
            None,
            None,
        ),
    )
    .unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:parallel:InfrastructureFailure")
    );
    let error = block_on(crate::object::resolve::store_member_in_context(
        &runtime,
        alias.clone(),
        "Update".to_owned(),
        Value::Num(1.0),
        None,
        |_, _| panic!("a stale release object cannot publish a replacement"),
    ))
    .unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:parallel:InfrastructureFailure")
    );
    replace_class(runmat_types::standard::DATETIME);
    let error = read(date.value().clone(), "Format").unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:parallel:InfrastructureFailure")
    );
    drop(date);
    drop(alias);
    let original_peak = ledger.snapshot().peak_reserved_bytes;
    let error = construct(runtime.clone()).unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:parallel:InfrastructureFailure")
    );
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert_eq!(ledger.snapshot().peak_reserved_bytes, original_peak);

    let tiny = ManagedHostEffectLedger::new(64);
    let error = construct(managed(&tiny)).unwrap_err();
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    assert_eq!(tiny.snapshot().live_reserved_bytes, 0);

    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let runtime = managed(&ledger).with_cancellation_token(cancellation.token());
    runtime.set_error_namespace("ReleaseScope");
    cancellation.cancel(runmat_execution::CancellationReason::User);
    let error = block_on(matlab_release_builtin(
        Some(runtime),
        builtin_arguments(vec![]),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), Some("ReleaseScope:Cancelled"));
    assert!(crate::runtime_error::error_has_control_cancellation_origin(
        &error
    ));
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn release_object_has_read_only_typed_properties_and_pinned_build_date() {
    let new_context = || {
        crate::context::RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ))
    };
    let ambient = new_context();
    let runtime = new_context();
    let _ambient = ambient.enter();
    let class_name = RELEASE_CLASS.into();
    let ambient_class =
        crate::class_registry::issue_builtin_class_in_context(&ambient, &class_name).unwrap();
    let selected_class =
        crate::class_registry::issue_builtin_class_in_context(&runtime, &class_name).unwrap();
    assert!(!ambient_class.is_current_in_context(&runtime));
    {
        let _selected = runtime.enter();
        let _outputs = crate::output_count::push_output_count(Some(2)).unwrap();
        let error = block_on(matlab_release_builtin(
            Some(runtime.clone()),
            builtin_arguments(vec![]),
        ))
        .unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:matlabRelease:TooManyOutputs")
        );
        assert!(selected_class.is_current_in_context(&runtime));
    }
    let output = block_on(matlab_release_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![]),
    ))
    .unwrap();
    let Value::Object(object) = &*output else {
        panic!("release value object")
    };
    assert!(object.is_class(RELEASE_CLASS));
    assert_eq!(
        object.property("Release"),
        Some(&Value::from(
            crate::compatibility::MATLAB_COMPATIBILITY_RELEASE
        ))
    );
    assert_eq!(object.property("Stage"), Some(&Value::from("release")));
    assert_eq!(object.property("Update"), Some(&Value::Num(0.0)));
    assert_release_date(object.property("Date").unwrap(), (2026, 3, 21));
    assert!(ambient_class.is_current_in_context(&ambient));
    assert!(selected_class.is_current_in_context(&runtime));
    let _selected = runtime.enter();
    let class = crate::class_registry::get_class(&class_name).unwrap();
    for name in ["Release", "Stage", "Update", "Date"] {
        assert_eq!(
            class.properties[name].get_access,
            runmat_types::MemberAccess::Public
        );
        assert_eq!(
            class.properties[name].set_access,
            runmat_types::MemberAccess::Private
        );
    }
    assert!(block_on(matlab_release_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![Value::Num(1.0)])
    ))
    .is_err());
}

fn assert_release_date(value: &Value, (year, month, day): (i32, u32, u32)) {
    assert!(crate::builtins::datetime::is_datetime_object(value));
    let serials = crate::builtins::datetime::serials_from_datetime_value(value).unwrap();
    assert_eq!(serials.shape(), &[1, 1]);
    let date = crate::builtins::datetime::naive_from_datenum(serials.materialize_f64()[0]).unwrap();
    assert_eq!(
        date.date(),
        chrono::NaiveDate::from_ymd_opt(year, month, day).unwrap()
    );
}

#[test]
fn release_object_mat_round_trip_preserves_saved_types_in_a_fresh_session() {
    use crate::builtins::io::mat::matfile::{matfile_builtin, matfile_subsasgn, matfile_subsref};
    use crate::context::RuntimeContext;
    use crate::object::indexing::standard_substruct_fixture_from_parts;
    use std::rc::Rc;

    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    let path = Value::from(
        directory
            .path()
            .join("release.mat")
            .to_string_lossy()
            .into_owned(),
    );
    let member = |name| {
        standard_substruct_fixture_from_parts(crate::OBJECT_INDEX_MEMBER, Value::from(name))
            .unwrap()
    };
    let context = || RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    {
        let writer = context();
        block_on(writer.scope(async {
            let live = matlab_release_builtin(Some(writer.clone()), builtin_arguments(vec![]))
                .await
                .unwrap();
            let Value::Object(live_object) = live.value() else {
                panic!("release value");
            };
            assert_release_date(live_object.property("Date").unwrap(), (2026, 3, 21));
            // This fixture uses a different value to detect substitution of the active pin.
            let original_date = release_date(Some(&writer), 2024, 9, 6).unwrap();
            let saved = publish_release(
                Some(&writer),
                Value::from("R2024b"),
                Value::from("release"),
                3.0,
                original_date,
            )
            .unwrap();
            let mut handle = matfile_builtin(
                Some(writer.clone()),
                path.clone(),
                builtin_arguments(vec![Value::from("Writable"), Value::Bool(true)]),
            )
            .await
            .unwrap();
            for (name, report) in [("saved", saved), ("current", live)] {
                handle = handle
                    .with_owned_async(|value| {
                        matfile_subsasgn(
                            Some(writer.clone()),
                            value,
                            member(name),
                            report.value().clone(),
                        )
                    })
                    .await
                    .unwrap();
            }
        }));
    }
    let reader = context();
    block_on(reader.scope(async {
        let class = RELEASE_CLASS.owned();
        let issuance =
            crate::class_registry::issue_builtin_class_in_context(&reader, &class).unwrap();
        let handle = matfile_builtin(
            Some(reader.clone()),
            path.clone(),
            builtin_arguments(vec![]),
        )
        .await
        .unwrap();
        let loaded = handle
            .with_owned_async(|value| matfile_subsref(Some(reader.clone()), value, member("saved")))
            .await
            .unwrap();
        let Value::Object(value) = loaded.value() else {
            panic!("saved release value");
        };
        assert!(value.is_class(RELEASE_CLASS));
        assert_eq!(value.property("Release"), Some(&Value::from("R2024b")));
        assert_eq!(value.property("Stage"), Some(&Value::from("release")));
        assert_eq!(value.property("Update"), Some(&Value::Num(3.0)));
        assert_release_date(value.property("Date").unwrap(), (2024, 9, 6));
        let handle = matfile_builtin(Some(reader.clone()), path, builtin_arguments(vec![]))
            .await
            .unwrap();
        let current = handle
            .with_owned_async(|value| {
                matfile_subsref(Some(reader.clone()), value, member("current"))
            })
            .await
            .unwrap();
        let Value::Object(value) = current.value() else {
            panic!("current release value");
        };
        assert_eq!(
            value.bootstrapped_value_class(),
            Some(runmat_value::BootstrappedValueClass::MatlabRelease)
        );
        assert_release_date(value.property("Date").unwrap(), (2026, 3, 21));
        assert!(issuance.is_current_in_context(&reader));
        let registered = crate::class_registry::get_class(&class).unwrap();
        let declared = runmat_builtins::standard_class_declaration(&class).unwrap();
        for property in declared.properties {
            assert_eq!(
                registered.properties[&property.name].set_access,
                property.attributes.set_access
            );
            assert_eq!(
                property.attributes.set_access,
                runmat_types::MemberAccess::Private
            );
        }
    }));
}

#[test]
fn release_comparison_orders_release_stage_and_update() {
    for (args, expected) in [
        (vec![Value::from("R2025b")], false),
        (vec![Value::from("R2026a")], false),
        (vec![Value::from("R2026b")], true),
        (
            vec![Value::from("R2026a"), Value::from("prerelease")],
            false,
        ),
        (vec![Value::from("R2026a"), Value::from("release")], false),
        (
            vec![
                Value::from("R2026a"),
                Value::from("release"),
                Value::Int(runmat_value::IntValue::U64(0)),
            ],
            false,
        ),
        (
            vec![
                Value::from("R2026a"),
                Value::from("release"),
                Value::Num(1.0),
            ],
            true,
        ),
        (
            vec![
                Value::from("R2026a"),
                Value::from("release"),
                Value::SparseTensor(
                    runmat_value::SparseTensor::new(1, 1, vec![0, 1], vec![0], vec![1.0]).unwrap(),
                ),
            ],
            true,
        ),
        (
            vec![
                Value::from("R2026a"),
                Value::from("release"),
                Value::Int(runmat_value::IntValue::U64(u64::MAX)),
            ],
            true,
        ),
        (vec![Value::from("R2026b"), Value::from("prerelease")], true),
    ] {
        assert_eq!(
            is_matlab_release_older_than_builtin(builtin_arguments(args)).unwrap(),
            Value::Bool(expected)
        );
    }
    let _outputs = crate::output_count::push_output_count(Some(2)).unwrap();
    let error =
        is_matlab_release_older_than_builtin(builtin_arguments(vec![Value::from("R2026a")]))
            .unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:isMATLABReleaseOlderThan:TooManyOutputs")
    );
}

#[test]
fn managed_release_comparison_borrows_text_and_scalar_numeric_controls() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
    };
    use runmat_value::{CharArray, IntegerStorage, Tensor};
    use std::rc::Rc;
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    for characters in [false, true] {
        for update in [
            Value::Tensor(Tensor::from_f32(vec![1.0], vec![1, 1]).unwrap()),
            Value::Tensor(
                Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1]).unwrap(),
            ),
        ] {
            let release = if characters {
                Value::CharArray(CharArray::new_row("R2026a"))
            } else {
                Value::from("R2026a")
            };
            let stage = if characters {
                Value::CharArray(CharArray::new_row("release"))
            } else {
                Value::from("release")
            };
            let arguments = builtin_arguments(vec![release, stage, update]);
            let _active = runtime.enter();
            let result = is_matlab_release_older_than_builtin(arguments).unwrap();
            assert_eq!(result, Value::Bool(true));
            assert_eq!(ledger.snapshot().peak_reserved_bytes, 0);
        }
    }
}

#[test]
fn release_comparison_rejects_malformed_controls_with_its_own_error() {
    for args in [
        vec![],
        vec![Value::from("2026a")],
        vec![Value::from("R26a")],
        vec![Value::from("r2026a")],
        vec![Value::from("R2026c")],
        vec![Value::CharArray(
            runmat_value::CharArray::from_unicode_scalars_with_shape(
                "R2026a".chars().collect(),
                vec![1, 2, 3],
            )
            .unwrap(),
        )],
        vec![Value::from("R2026a"), Value::from("beta")],
        vec![
            Value::from("R2026a"),
            Value::from("release"),
            Value::Bool(true),
        ],
        vec![
            Value::from("R2026a"),
            Value::from("release"),
            Value::Num(-1.0),
        ],
        vec![
            Value::from("R2026a"),
            Value::from("release"),
            Value::Num(0.5),
        ],
        vec![
            Value::from("R2026a"),
            Value::from("release"),
            Value::Num(f64::INFINITY),
        ],
    ] {
        let error = is_matlab_release_older_than_builtin(builtin_arguments(args)).unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:isMATLABReleaseOlderThan:InvalidArgument")
        );
    }
}

#[test]
fn version_options_return_text() {
    assert!(feature_builtin(builtin_arguments(vec![Value::from("UnknownQuery")])).is_err());
    assert!(toolboxdir_builtin(builtin_arguments(vec![Value::from("../outside")])).is_err());
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(
        feature_builtin(builtin_arguments(vec![Value::from("getpid")])).unwrap(),
        Value::Num(f64::from(std::process::id()))
    );
    let empty = ver_builtin(builtin_arguments(vec![Value::from("optim")])).unwrap();
    assert!(matches!(empty,Value::StructArray(array) if array.is_empty()));
    assert!(matches!(
        ver_builtin(builtin_arguments(vec![])).unwrap(),
        Value::Struct(_)
    ));
    assert_eq!(
        license_builtin(builtin_arguments(vec![
            Value::from("test"),
            Value::from("Optimization_Toolbox")
        ]))
        .unwrap(),
        Value::Bool(false)
    );
    assert!(license_builtin(builtin_arguments(vec![
        Value::from("checkout"),
        Value::from("feature")
    ]))
    .is_err());

    assert_eq!(
        version_builtin(builtin_arguments(vec![Value::from("-description")])).unwrap(),
        Value::from(format!(
            "RunMat {RUNMAT_VERSION} (MATLAB compatibility target R2026a)"
        ))
    );
    assert!(matches!(
        version_builtin(crate::builtins::common::test_support::builtin_arguments(
            Vec::new()
        ))
        .unwrap(),
        Value::String(_)
    ));
    assert_eq!(
        version_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::from("-release")]
        ))
        .unwrap(),
        Value::from(crate::compatibility::MATLAB_COMPATIBILITY_RELEASE)
    );
}

#[test]
fn deployed_and_version_comparison_are_stable() {
    assert_eq!(
        ispc_builtin(builtin_arguments(vec![])).unwrap(),
        Value::Bool(cfg!(windows))
    );
    assert_eq!(
        ismac_builtin(builtin_arguments(vec![])).unwrap(),
        Value::Bool(cfg!(target_os = "macos"))
    );
    assert_eq!(
        isunix_builtin(builtin_arguments(vec![])).unwrap(),
        Value::Bool(cfg!(unix))
    );
    let arch = computer_builtin(builtin_arguments(vec![Value::from("arch")])).unwrap();
    assert!(matches!(arch, Value::CharArray(_)));
    assert!(computer_builtin(builtin_arguments(vec![Value::from("other")])).is_err());
    assert_eq!(
        isdeployed_builtin(crate::builtins::common::test_support::builtin_arguments(
            Vec::new()
        ))
        .unwrap(),
        Value::Bool(false)
    );
    assert_eq!(
        ver_less_than_builtin(Value::from("matlab"), Value::from("99.0")).unwrap(),
        Value::Bool(true)
    );
    assert_eq!(
        ver_less_than_builtin(
            Value::from("matlab"),
            Value::from(crate::compatibility::MATLAB_COMPATIBILITY_VERSION),
        )
        .unwrap(),
        Value::Bool(false)
    );
    assert_eq!(
        ver_less_than_builtin(Value::from("simulink"), Value::from("99.0")).unwrap(),
        Value::Bool(false)
    );
}

#[test]
fn runtime_version_controls_reject_integer_aliases() {
    assert!(
        version_builtin(crate::builtins::common::test_support::builtin_arguments(
            vec![Value::Int(runmat_value::IntValue::I32(1))]
        ))
        .is_err()
    );
    assert!(ver_less_than_builtin(
        Value::Int(runmat_value::IntValue::I32(1)),
        Value::from(crate::compatibility::MATLAB_COMPATIBILITY_VERSION),
    )
    .is_err());
    assert!(ver_less_than_builtin(
        Value::from("matlab"),
        Value::Int(runmat_value::IntValue::I32(1)),
    )
    .is_err());
}

#[test]
fn public_compatibility_forms_preserve_error_owner() {
    let version = version_builtin(crate::builtins::common::test_support::builtin_arguments(
        vec![Value::Num(1.0)],
    ))
    .unwrap_err();
    let comparison = ver_less_than_builtin(Value::Bool(true), Value::from("1.0")).unwrap_err();
    let deployed = isdeployed_builtin(crate::builtins::common::test_support::builtin_arguments(
        vec![Value::Bool(true)],
    ))
    .unwrap_err();
    for error in [version, comparison, deployed] {
        assert_eq!(
            error.identifier(),
            Some("RunMat:runtimeCompat:InvalidInput")
        );
    }
}

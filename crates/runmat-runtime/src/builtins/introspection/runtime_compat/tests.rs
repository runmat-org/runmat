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
fn release_object_refuses_unowned_finite_properties_and_preserves_cancel_origin() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeServicePorts,
    };
    use std::rc::Rc;
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime =
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
            .with_service_ports(
                RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
            );
    let error = block_on(matlab_release_builtin(
        Some(runtime),
        builtin_arguments(vec![]),
    ))
    .unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence")
    );
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    assert_eq!(ledger.snapshot().peak_reserved_bytes, 0);
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let runtime =
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
            .with_cancellation_token(cancellation.token());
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
}

#[test]
fn release_object_has_read_only_typed_properties_and_unknown_date() {
    let new_context = || {
        crate::context::RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ))
    };
    let ambient = new_context();
    let runtime = new_context();
    let _ambient = ambient.enter();
    let class_name = RELEASE_CLASS.into();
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
        assert!(crate::class_registry::get_class(&class_name).is_none());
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
    let date = object.property("Date").unwrap();
    assert!(crate::builtins::datetime::is_datetime_object(date));
    let serials = crate::builtins::datetime::serials_from_datetime_value(date).unwrap();
    assert_eq!(serials.len(), 1);
    assert!(serials.materialize_f64()[0].is_nan());
    assert!(crate::class_registry::get_class(&class_name).is_none());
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
                    runmat_value::SparseTensor::new(1, 1, vec![0, 1], vec![0], vec![1.0])
                        .unwrap(),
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
    let runtime =
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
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
    let deployed = isdeployed_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Bool(true)]),
    )
    .unwrap_err();
    for error in [version, comparison, deployed] {
        assert_eq!(
            error.identifier(),
            Some("RunMat:runtimeCompat:InvalidInput")
        );
    }
}

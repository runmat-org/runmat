use super::*;
use crate::context::{IsolatedMemoryPreferenceService, RuntimeServicePorts};
use crate::execution::{value_codec::encode_durable_value, RuntimeExecutionService};
use runmat_value::{IntValue, UnboundedObjectBuilder};
use std::rc::Rc;
mod display;
mod validation;

/// Settings handles live on the process-wide GC heap. Other runtime tests
/// (the preference store tests among them) reset that heap under the GC test
/// lock, so every settings test holds the same lock and starts from a clean
/// heap.
fn block_on<F: std::future::Future>(future: F) -> F::Output {
    let _gc = runmat_gc::gc_test_guard();
    futures::executor::block_on(future)
}

fn runtime() -> (RuntimeContext, Rc<IsolatedMemoryPreferenceService>) {
    crate::builtins::wasm_registry::register_all();
    let host = Rc::new(IsolatedMemoryPreferenceService::new());
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_preferences(host.clone()));
    (runtime, host)
}
fn args(runtime: &RuntimeContext, values: &[Value]) -> BuiltinArguments {
    BuiltinArguments::from_borrowed(values, Some(runtime)).unwrap()
}
async fn read(runtime: &RuntimeContext, value: &RootedValue, field: &str) -> RootedValue {
    crate::object::resolve::load_member_with_context(
        Some(runtime),
        value.value().clone(),
        field.into(),
        false,
        None,
    )
    .await
    .unwrap()
}
async fn store(runtime: &RuntimeContext, value: &RootedValue, field: &str, rhs: Value) {
    crate::object::resolve::store_member_in_context(
        runtime,
        value.value().clone(),
        field.into(),
        rhs,
        None,
        |_, _| {},
    )
    .await
    .unwrap();
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn language_settings_issue_live_handles_and_use_canonical_property_dispatch() {
    block_on(async {
        let (runtime, host) = runtime();
        let root = settings_builtin(Some(runtime.clone()), args(&runtime, &[]))
            .await
            .unwrap();
        let same_root = settings_builtin(Some(runtime.clone()), args(&runtime, &[]))
            .await
            .unwrap();
        let (Value::HandleObject(first), Value::HandleObject(second)) =
            (root.value(), same_root.value())
        else {
            panic!("issued handle objects")
        };
        assert_eq!(first.target, second.target);
        assert!(encode_durable_value(root.value()).is_err());
        let target = runmat_gc::gc_clone_value(&first.target).unwrap();
        let Value::Object(target) = target else {
            panic!("object target")
        };
        assert_eq!(target.properties().len(), 1); // only canonical validity; no identity/path slots
        let group = add_group_builtin(
            Some(runtime.clone()),
            args(
                &runtime,
                &[
                    root.value().clone(),
                    Value::string("tool"),
                    Value::string("Hidden"),
                    Value::Bool(true),
                ],
            ),
        )
        .await
        .unwrap();
        let group_alias = read(&runtime, &root, "tool").await;
        let (Value::HandleObject(first), Value::HandleObject(second)) =
            (group.value(), group_alias.value())
        else {
            panic!("group alias")
        };
        assert_eq!(first.target, second.target);
        let setting = add_setting_builtin(
            Some(runtime.clone()),
            args(
                &runtime,
                &[
                    group.value().clone(),
                    Value::string("limit"),
                    Value::string("PersonalValue"),
                    Value::Int(IntValue::U64(u64::MAX)),
                ],
            ),
        )
        .await
        .unwrap();
        assert_eq!(
            read(&runtime, &setting, "ActiveValue").await.value(),
            &Value::Int(IntValue::U64(u64::MAX))
        );
        assert_eq!(
            has_active_builtin(
                Some(runtime.clone()),
                args(&runtime, &[setting.value().clone()])
            )
            .await
            .unwrap()
            .value(),
            &Value::Bool(true)
        );
        let before = host.document_bytes().await.unwrap();
        store(
            &runtime,
            &setting,
            "TemporaryValue",
            Value::Int(IntValue::U64(u64::MAX - 1)),
        )
        .await;
        assert_eq!(host.document_bytes().await.unwrap(), before);
        store(
            &runtime,
            &setting,
            "PersonalValue",
            Value::Int(IntValue::U64(3)),
        )
        .await;
        assert_eq!(
            read(&runtime, &setting, "ActiveValue").await.value(),
            &Value::Int(IntValue::U64(u64::MAX - 1))
        );
        assert_eq!(
            has_temporary_builtin(
                Some(runtime.clone()),
                args(&runtime, &[setting.value().clone()])
            )
            .await
            .unwrap()
            .value(),
            &Value::Bool(true)
        );
        assert_eq!(
            has_factory_builtin(
                Some(runtime.clone()),
                args(&runtime, &[setting.value().clone()])
            )
            .await
            .unwrap()
            .value(),
            &Value::Bool(false)
        );
        assert_eq!(
            has_installation_builtin(
                Some(runtime.clone()),
                args(&runtime, &[setting.value().clone()])
            )
            .await
            .unwrap()
            .value(),
            &Value::Bool(false)
        );
        clear_temporary_builtin(
            Some(runtime.clone()),
            args(&runtime, &[setting.value().clone()]),
        )
        .await
        .unwrap();
        assert_eq!(
            read(&runtime, &setting, "ActiveValue").await.value(),
            &Value::Int(IntValue::U64(3))
        );
        // Declared method metadata goes through the normal bound-method owner.
        for (receiver, method, inputs) in [
            (&group, "hasSetting", vec![Value::string("limit")]),
            (&setting, "hasActiveValue", vec![]),
        ] {
            let result =
                crate::object::dispatch::call_method_or_member_index_with_outputs_in_context(
                    &runtime,
                    receiver.value().clone(),
                    runmat_types::CallableIdentity::Method(runmat_types::MethodId(method.into())),
                    inputs,
                    1,
                    None,
                    runmat_types::CallableFallbackPolicy::None,
                )
                .await
                .unwrap()
                .try_into_single()
                .unwrap();
            assert_eq!(result.value(), &Value::Bool(true));
        }
        remove_setting_builtin(
            Some(runtime.clone()),
            args(&runtime, &[group.value().clone(), Value::string("limit")]),
        )
        .await
        .unwrap();
        let replacement = add_setting_builtin(
            Some(runtime.clone()),
            args(&runtime, &[group.value().clone(), Value::string("limit")]),
        )
        .await
        .unwrap();
        assert!(crate::object::resolve::load_member_with_context(
            Some(&runtime),
            setting.value().clone(),
            "ActiveValue".into(),
            false,
            None
        )
        .await
        .is_err());
        assert_eq!(
            has_personal_builtin(
                Some(runtime.clone()),
                args(&runtime, &[replacement.value().clone()])
            )
            .await
            .unwrap()
            .value(),
            &Value::Bool(false)
        );
        assert!(clear_personal_builtin(
            Some(runtime.clone()),
            args(&runtime, &[replacement.value().clone()])
        )
        .await
        .is_err());
        assert!(
            has_active_builtin(
                Some(runtime.clone()),
                args(&runtime, &[setting.value().clone()])
            )
            .await
            .is_err(),
            "removed receiver identity remains revoked for presence queries"
        );
        assert_eq!(
            has_active_builtin(
                Some(runtime.clone()),
                args(&runtime, &[replacement.value().clone()])
            )
            .await
            .unwrap()
            .value(),
            &Value::Bool(false)
        );
        store(
            &runtime,
            &replacement,
            "TemporaryValue",
            Value::Int(IntValue::U64(9)),
        )
        .await;
        assert_eq!(
            has_active_builtin(
                Some(runtime.clone()),
                args(&runtime, &[replacement.value().clone()])
            )
            .await
            .unwrap()
            .value(),
            &Value::Bool(true)
        );
        clear_temporary_builtin(
            Some(runtime.clone()),
            args(&runtime, &[replacement.value().clone()]),
        )
        .await
        .unwrap();
        assert_eq!(
            has_active_builtin(
                Some(runtime.clone()),
                args(&runtime, &[replacement.value().clone()])
            )
            .await
            .unwrap()
            .value(),
            &Value::Bool(false)
        );
    });
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn language_settings_authority_cannot_be_forged_serialized_or_rebound() {
    block_on(async {
        let (runtime, _) = runtime();
        let root = settings_builtin(Some(runtime.clone()), args(&runtime, &[]))
            .await
            .unwrap();
        let Value::HandleObject(handle) = root.value() else {
            panic!("issued handle")
        };
        let forged =
            Value::Object(UnboundedObjectBuilder::new("matlab.settings.SettingsGroup").finish());
        assert!(has_group_builtin(
            Some(runtime.clone()),
            args(&runtime, &[forged, Value::string("tool")])
        )
        .await
        .is_err());
        let target = runmat_gc::gc_allocate_rooted(Value::Object(
            UnboundedObjectBuilder::new("matlab.settings.SettingsGroup").finish(),
        ))
        .unwrap();
        let fake = Value::HandleObject(runmat_value::HandleRef {
            class_name: handle.class_name.clone(),
            target: target.handle(),
            valid: true,
        });
        assert!(has_group_builtin(
            Some(runtime.clone()),
            args(&runtime, &[fake, Value::string("tool")])
        )
        .await
        .is_err());
        let other_host = runtime.clone().with_service_ports(
            RuntimeServicePorts::default()
                .with_preferences(Rc::new(IsolatedMemoryPreferenceService::new())),
        );
        assert!(has_group_builtin(
            Some(other_host.clone()),
            args(&other_host, &[root.value().clone(), Value::string("tool")])
        )
        .await
        .is_err());
        let group = add_group_builtin(
            Some(runtime.clone()),
            args(&runtime, &[root.value().clone(), Value::string("tool")]),
        )
        .await
        .unwrap();
        // A source declaration with the same spelling revokes the builtin's
        // issuance rather than inheriting the host receiver's authority.
        {
            let _scope = crate::context::RuntimeContextGuard::enter(runtime.clone());
            let class =
                crate::class_registry::get_class(&handle.class_name.as_identity().clone()).unwrap();
            crate::class_registry::register_class(class);
        }
        assert!(has_group_builtin(
            Some(runtime.clone()),
            args(&runtime, &[root.value().clone(), Value::string("tool")])
        )
        .await
        .is_err());
        assert!(crate::object::resolve::load_member_with_context(
            Some(&runtime),
            group.value().clone(),
            "missing".into(),
            false,
            None
        )
        .await
        .is_err());
    });
}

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

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn language_settings_finite_and_cancelled_calls_publish_no_host_edit_or_receiver() {
    block_on(async {
        let (runtime, host) = runtime();
        let before = host.document_bytes().await.unwrap();
        let ledger = crate::context::host_effect::ManagedHostEffectLedger::new(1024 * 1024);
        let finite = runtime.clone().with_service_ports(
            runtime
                .service_ports()
                .clone()
                .with_parallel(Rc::new(Finite(ledger.clone()))),
        );
        assert!(settings_builtin(Some(finite.clone()), args(&finite, &[]))
            .await
            .is_err());
        assert_eq!(host.document_bytes().await.unwrap(), before);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        let root = settings_builtin(Some(runtime.clone()), args(&runtime, &[]))
            .await
            .unwrap();
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        cancellation.cancel(runmat_execution::CancellationReason::User);
        let cancelled = runtime
            .clone()
            .with_cancellation_token(cancellation.token());
        // Prepare the argument roots before selecting cancellation, as the
        // actual call owner may otherwise reject before entering the builtin.
        let arguments = args(
            &runtime,
            &[root.value().clone(), Value::string("notCreated")],
        );
        assert!(add_group_builtin(Some(cancelled), arguments).await.is_err());
        assert_eq!(host.document_bytes().await.unwrap(), before);
        let Value::HandleObject(handle) = root.value() else {
            panic!("issued handle")
        };
        let cleanup = std::mem::take(&mut *runtime.state().resource_cleanup.0.borrow_mut());
        for release in cleanup {
            release();
        }
        assert!(language::recognize(&runtime, root.value())
            .unwrap()
            .is_err());
        assert!(
            runmat_gc::gc_clone_value(&handle.target).is_ok(),
            "the language root, not the retired authority table, owns target lifetime"
        );
    });
}

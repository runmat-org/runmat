use super::*;
use crate::context::{IsolatedMemoryPreferenceService, RuntimeServicePorts};
use crate::execution::RuntimeExecutionService;
use futures::executor::block_on;
use runmat_value::{IntValue, Value};

// Delay one real encoded-memory read after its snapshot is captured. Other
// operations retain the existing host's transaction and persistence behavior.
struct PausedSettingsRead {
    inner: IsolatedMemoryPreferenceService,
    pause: std::cell::RefCell<Option<futures::channel::oneshot::Receiver<()>>>,
    captured: Rc<std::cell::Cell<bool>>,
}
impl RuntimePreferenceService for PausedSettingsRead {
    fn visit_retained_values(&self, visitor: &mut dyn FnMut(&Value) -> Option<()>) -> Option<()> {
        self.inner.visit_retained_values(visitor)
    }
    fn custom_settings(
        &self,
        runtime: RuntimeContext,
    ) -> crate::context::RuntimeServiceFuture<Result<CustomSettingsSnapshot, PreferenceServiceError>>
    {
        let read = self.inner.custom_settings(runtime);
        let pause = self.pause.borrow_mut().take();
        let captured = self.captured.clone();
        Box::pin(async move {
            let snapshot = read.await?;
            if let Some(pause) = pause {
                captured.set(true);
                pause
                    .await
                    .map_err(|_| invalid("test read was abandoned"))?;
            }
            Ok(snapshot)
        })
    }
    fn mutate_custom_settings_checked(
        &self,
        runtime: RuntimeContext,
        expected: SettingsReceiverIdentity,
        mutation: CustomSettingsMutation,
    ) -> crate::context::RuntimeServiceFuture<
        Result<super::super::SettingsMutationReceipt, PreferenceServiceError>,
    > {
        self.inner
            .mutate_custom_settings_checked(runtime, expected, mutation)
    }
    fn all_groups(
        &self,
        runtime: RuntimeContext,
    ) -> crate::context::RuntimeServiceFuture<
        Result<crate::context::PreferenceGroups, PreferenceServiceError>,
    > {
        self.inner.all_groups(runtime)
    }
    fn group_values(
        &self,
        runtime: RuntimeContext,
        group: String,
    ) -> crate::context::RuntimeServiceFuture<
        Result<Option<crate::context::PreferenceValues>, PreferenceServiceError>,
    > {
        self.inner.group_values(runtime, group)
    }
    fn contains_names(
        &self,
        runtime: RuntimeContext,
        group: String,
        names: Vec<String>,
    ) -> crate::context::RuntimeServiceFuture<Result<Vec<bool>, PreferenceServiceError>> {
        self.inner.contains_names(runtime, group, names)
    }
    fn read_or_create_many(
        &self,
        runtime: RuntimeContext,
        group: String,
        names: Vec<String>,
        defaults: Option<Vec<Value>>,
    ) -> crate::context::RuntimeServiceFuture<Result<Vec<Value>, PreferenceServiceError>> {
        self.inner
            .read_or_create_many(runtime, group, names, defaults)
    }
    fn set_many(
        &self,
        runtime: RuntimeContext,
        group: String,
        entries: Vec<(String, Value)>,
    ) -> crate::context::RuntimeServiceFuture<Result<(), PreferenceServiceError>> {
        self.inner.set_many(runtime, group, entries)
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn settings_active_value_retries_when_temporary_changes_during_host_read() {
    block_on(async {
        let host = Rc::new(PausedSettingsRead {
            inner: IsolatedMemoryPreferenceService::new(),
            pause: Default::default(),
            captured: Rc::new(std::cell::Cell::new(false)),
        });
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
            .with_service_ports(RuntimeServicePorts::default().with_preferences(host.clone()));
        let root = SettingsReceiver::root(&runtime).await.unwrap();
        root.mutate(
            &runtime,
            CustomSettingsMutation::AddSetting {
                parent: vec![],
                name: "value".into(),
                hidden: false,
                read_only: false,
                validation_function: None,
                personal_value: Some(Value::Num(1.)),
            },
        )
        .await
        .unwrap();
        let setting = root.child(&runtime, "value").await.unwrap();
        setting
            .set_temporary(&runtime, rooted(&runtime, Value::Num(5.)))
            .await
            .unwrap();
        let (release, pause) = futures::channel::oneshot::channel();
        *host.pause.borrow_mut() = Some(pause);
        let read = setting.active(&runtime);
        futures::pin_mut!(read);
        assert!(futures::poll!(read.as_mut()).is_pending());
        assert!(
            host.captured.get(),
            "the paused read must already own personal value one"
        );
        setting
            .mutate(
                &runtime,
                CustomSettingsMutation::SetPersonalValue {
                    parent: vec![],
                    name: "value".into(),
                    value: Value::Num(2.),
                },
            )
            .await
            .unwrap();
        setting.clear_temporary(&runtime).await.unwrap();
        release.send(()).unwrap();
        // Active values were five and then two, never one during this read.
        assert_eq!(read.await.unwrap().unwrap().value(), &Value::Num(2.));
        setting
            .set_temporary(&runtime, rooted(&runtime, Value::Num(5.)))
            .await
            .unwrap();
        let (release, pause) = futures::channel::oneshot::channel();
        *host.pause.borrow_mut() = Some(pause);
        let present = setting.has_active_value(&runtime);
        futures::pin_mut!(present);
        assert!(futures::poll!(present.as_mut()).is_pending());
        setting
            .mutate(
                &runtime,
                CustomSettingsMutation::ClearPersonalValue {
                    parent: vec![],
                    name: "value".into(),
                },
            )
            .await
            .unwrap();
        setting.clear_temporary(&runtime).await.unwrap();
        release.send(()).unwrap();
        assert!(
            !present.await.unwrap(),
            "presence uses the same overlay-revision fence as active reads"
        );
    });
}

async fn fixture() -> (
    RuntimeContext,
    Rc<IsolatedMemoryPreferenceService>,
    SettingsReceiver,
    SettingsReceiver,
) {
    let host = Rc::new(IsolatedMemoryPreferenceService::new());
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_preferences(host.clone()));
    let root = SettingsReceiver::root(&runtime).await.unwrap();
    root.mutate(
        &runtime,
        CustomSettingsMutation::AddGroup {
            parent: vec![],
            name: "tool".into(),
            hidden: false,
            validation_function: None,
        },
    )
    .await
    .unwrap();
    let group = root.child(&runtime, "tool").await.unwrap();
    group
        .mutate(
            &runtime,
            CustomSettingsMutation::AddSetting {
                parent: vec!["tool".into()],
                name: "value".into(),
                hidden: false,
                read_only: false,
                validation_function: None,
                personal_value: Some(Value::Num(3.)),
            },
        )
        .await
        .unwrap();
    let setting = group.child(&runtime, "value").await.unwrap();
    assert_eq!(root.kind(), SettingsReceiverKind::Group);
    assert_eq!(setting.kind(), SettingsReceiverKind::Setting);
    assert!(root.has_group(&runtime, "tool").await.unwrap());
    assert!(!root.has_setting(&runtime, "tool").await.unwrap());
    assert!(group.has_setting(&runtime, "value").await.unwrap());
    assert!(setting.has_group(&runtime, "wrongKind").await.is_err());
    (runtime, host, root, setting)
}
fn rooted(runtime: &RuntimeContext, value: Value) -> RootedValue {
    RootedValue::in_optional_context(value, Some(runtime)).unwrap()
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn temporary_settings_are_session_owned_and_never_persisted() {
    block_on(async {
        let (runtime, host, _, setting) = fixture().await;
        let before = host.document_bytes().await.unwrap();
        setting
            .set_temporary(
                &runtime,
                rooted(&runtime, Value::Int(IntValue::U64(u64::MAX))),
            )
            .await
            .unwrap();
        assert_eq!(
            setting
                .active(&runtime.clone())
                .await
                .unwrap()
                .unwrap()
                .value(),
            &Value::Int(IntValue::U64(u64::MAX))
        );
        assert_eq!(
            setting.personal(&runtime).await.unwrap().unwrap().value(),
            &Value::Num(3.)
        );
        assert_eq!(host.document_bytes().await.unwrap(), before);
        let ports = runtime.service_ports().clone();
        let fresh = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
            .with_service_ports(ports.clone());
        let lab = runtime.fork_parallel_lab(ports).unwrap();
        for other_runtime in [&fresh, &lab] {
            assert!(setting.active(other_runtime).await.is_err());
            let other = SettingsReceiver::root(other_runtime)
                .await
                .unwrap()
                .child(other_runtime, "tool")
                .await
                .unwrap()
                .child(other_runtime, "value")
                .await
                .unwrap();
            assert!(other.temporary(other_runtime).await.unwrap().is_none());
            assert_eq!(
                other.active(other_runtime).await.unwrap().unwrap().value(),
                &Value::Num(3.)
            );
        }
        setting
            .mutate(
                &runtime,
                CustomSettingsMutation::SetPersonalValue {
                    parent: vec!["tool".into()],
                    name: "value".into(),
                    value: Value::Num(5.),
                },
            )
            .await
            .unwrap();
        assert_eq!(
            setting.active(&runtime).await.unwrap().unwrap().value(),
            &Value::Int(IntValue::U64(u64::MAX))
        );
        setting.clear_temporary(&runtime).await.unwrap();
        assert_eq!(
            setting.active(&runtime).await.unwrap().unwrap().value(),
            &Value::Num(5.)
        );
        assert!(setting.clear_temporary(&runtime).await.is_err());
    });
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn settings_temporary_validation_respects_readonly_and_cancelled_invocations() {
    block_on(async {
        let (runtime, host, root, setting) = fixture().await;
        let group = root.child(&runtime, "tool").await.unwrap();
        group
            .mutate(
                &runtime,
                CustomSettingsMutation::AddSetting {
                    parent: vec!["tool".into()],
                    name: "fixed".into(),
                    hidden: false,
                    read_only: true,
                    validation_function: None,
                    personal_value: Some(Value::Num(8.)),
                },
            )
            .await
            .unwrap();
        let fixed = group.child(&runtime, "fixed").await.unwrap();
        let before = host.document_bytes().await.unwrap();
        assert!(fixed
            .set_temporary(&runtime, rooted(&runtime, Value::Num(99.)))
            .await
            .is_err());
        assert!(fixed.temporary(&runtime).await.unwrap().is_none());
        assert!(setting
            .set_temporary(
                &runtime,
                rooted(&runtime, Value::FunctionHandle("session_bound".into()))
            )
            .await
            .is_err());
        setting
            .set_temporary(&runtime, rooted(&runtime, Value::Num(11.)))
            .await
            .unwrap();
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        cancellation.cancel(runmat_execution::CancellationReason::User);
        let cancelled = runtime
            .clone()
            .with_cancellation_token(cancellation.token());
        assert!(setting
            .set_temporary(&cancelled, rooted(&runtime, Value::Num(99.)))
            .await
            .is_err());
        assert_eq!(
            setting.active(&runtime).await.unwrap().unwrap().value(),
            &Value::Num(11.)
        );
        assert_eq!(host.document_bytes().await.unwrap(), before);
    });
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn settings_mutation_roots_raw_inputs_before_the_first_poll() {
    #[cfg(not(target_arch = "wasm32"))]
    if runmat_gc::test_support::run_isolated_gc_test(concat!(
        module_path!(),
        "::settings_mutation_roots_raw_inputs_before_the_first_poll"
    )) {
        return;
    }
    runmat_gc::gc_test_context(|| {
        block_on(async {
            let (runtime, host, _, setting) = fixture().await;
            let before = host.document_bytes().await.unwrap();
            let original = runmat_gc::gc_allocate_rooted(Value::Num(1.)).unwrap();
            let handle = original.handle();
            let value = Value::Cell(
                runmat_value::CellArray::new(
                    vec![Value::HandleObject(runmat_value::HandleRef {
                        class_name: "ForbiddenSettingHandle".into(),
                        target: handle,
                        valid: true,
                    })],
                    1,
                    1,
                )
                .unwrap(),
            );
            let pending = setting.mutate(
                &runtime,
                CustomSettingsMutation::SetPersonalValue {
                    parent: vec!["tool".into()],
                    name: "value".into(),
                    value,
                },
            );
            original.unroot().unwrap();
            runmat_gc::gc_collect_major().unwrap();
            assert!(runmat_gc::gc_clone_value(&handle).is_ok());
            assert!(pending.await.is_err());
            runmat_gc::gc_collect_major().unwrap();
            assert!(runmat_gc::gc_clone_value(&handle).is_err());
            assert_eq!(host.document_bytes().await.unwrap(), before);
        })
    });
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn settings_receivers_are_live_and_cannot_rebind_after_removal_or_host_switch() {
    block_on(async {
        let (runtime, _, root, setting) = fixture().await;
        setting
            .set_temporary(&runtime, rooted(&runtime, Value::Num(11.)))
            .await
            .unwrap();
        let other_host = Rc::new(IsolatedMemoryPreferenceService::new());
        let switched = runtime
            .clone()
            .with_service_ports(RuntimeServicePorts::default().with_preferences(other_host));
        assert!(setting.active(&switched).await.is_err());
        root.mutate(
            &runtime,
            CustomSettingsMutation::RemoveGroup {
                parent: vec![],
                name: "tool".into(),
            },
        )
        .await
        .unwrap();
        assert!(runtime.state().settings.borrow().temporary.is_empty());
        assert!(setting.active(&runtime).await.is_err());
        root.mutate(
            &runtime,
            CustomSettingsMutation::AddGroup {
                parent: vec![],
                name: "tool".into(),
                hidden: false,
                validation_function: None,
            },
        )
        .await
        .unwrap();
        let group = root.child(&runtime, "tool").await.unwrap();
        group
            .mutate(
                &runtime,
                CustomSettingsMutation::AddSetting {
                    parent: vec!["tool".into()],
                    name: "value".into(),
                    hidden: false,
                    read_only: false,
                    validation_function: None,
                    personal_value: Some(Value::Num(7.)),
                },
            )
            .await
            .unwrap();
        let new_setting = group.child(&runtime, "value").await.unwrap();
        assert_eq!(
            new_setting.active(&runtime).await.unwrap().unwrap().value(),
            &Value::Num(7.)
        );
        assert!(new_setting.temporary(&runtime).await.unwrap().is_none());
        assert!(setting
            .mutate(
                &runtime,
                CustomSettingsMutation::SetPersonalValue {
                    parent: vec!["tool".into()],
                    name: "value".into(),
                    value: Value::Num(99.)
                }
            )
            .await
            .is_err());
        assert!(setting
            .set_temporary(&runtime, rooted(&runtime, Value::Num(99.)))
            .await
            .is_err());
    });
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn settings_temporary_values_drop_with_session_and_explicit_resource_retirement() {
    block_on(async {
        let (runtime, _, root, setting) = fixture().await;
        setting
            .set_temporary(&runtime, rooted(&runtime, Value::Num(11.)))
            .await
            .unwrap();
        let cleanup = std::mem::take(&mut *runtime.state().resource_cleanup.0.borrow_mut());
        for cleanup in cleanup {
            cleanup();
        }
        assert!(runtime.state().settings.borrow().temporary.is_empty());
        assert!(root.child(&runtime, "tool").await.is_err());
        assert!(SettingsReceiver::root(&runtime).await.is_err());
        let weak = Rc::downgrade(runtime.state());
        drop(runtime);
        assert!(
            weak.upgrade().is_none(),
            "opaque receivers must not retain their session"
        );
    });
}

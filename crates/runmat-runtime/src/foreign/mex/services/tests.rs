use super::*;
use crate::context::{RuntimeServicePorts, RuntimeWorkspaceService};
use crate::execution::RuntimeExecutionService;
use runmat_value::{HandleRef, ObjectInstance};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

fn published_root(output: Box<dyn MexCallOutput>) -> Result<RootedValue, MexDiagnostic> {
    let mut rooted = None;
    output.publish(&mut |value| {
        rooted = Some(RootedValue::new(value).map_err(|error| MexDiagnostic {
            identifier: Some("RunMat:MEX:ValueRoot".into()),
            message: error.to_string(),
        })?);
        Ok(())
    })?;
    rooted.ok_or_else(|| MexDiagnostic {
        identifier: Some("RunMat:MEX:CallbackProtocol".into()),
        message: "expected one published value".into(),
    })
}

impl RuntimeMexHostServices {
    fn get_variable_rooted(
        &self,
        workspace: &str,
        name: &str,
    ) -> Result<Option<RootedValue>, MexDiagnostic> {
        self.get_variable(workspace, name)?
            .map(published_root)
            .transpose()
    }
}

#[test]
fn mex_output_publication_precedes_collecting_root_retirement() {
    runmat_gc::gc_test_context(|| {
        let initial = runmat_gc::gc_allocate_rooted(Value::String("mex output".into()))
            .expect("allocate managed output");
        let handle = initial.handle();
        let sequence = RootedValueSequence::new(
            runmat_value::ValueSequence::single(Value::HandleObject(HandleRef {
                class_name: "MexOutput".into(),
                target: handle,
                valid: true,
            }))
            .expect("single output"),
        )
        .expect("root callback output");
        initial.unroot().expect("transfer original root");

        let collected_during_transfer = Arc::new(AtomicBool::new(false));
        let observed = Arc::clone(&collected_during_transfer);
        let identity = (handle.addr(), handle.epoch());
        let _observer = runmat_gc::RootRetirementObserver::register(Arc::new(move |event| {
            let runmat_gc::RootRetirement::Explicit(retired) = event else {
                return;
            };
            if (retired.addr(), retired.epoch()) == identity
                && !observed.swap(true, Ordering::SeqCst)
            {
                runmat_gc::gc_collect_major().expect("collect during output retirement");
                assert!(runmat_gc::gc_clone_value(&retired).is_ok());
            }
        }))
        .expect("register collecting observer");

        let output = Box::new(RuntimeMexCallOutput {
            sequence,
            requested_outputs: 1,
        });
        let mut sink_root = None;
        let mut sink_value = None;
        output
            .publish(&mut |value| {
                sink_root = Some(
                    RootedValueLease::for_values(std::iter::once(&value))
                        .expect("register sink before source retirement"),
                );
                sink_value = Some(value);
                Ok(())
            })
            .expect("publish managed output");
        assert!(collected_during_transfer.load(Ordering::SeqCst));
        assert!(matches!(sink_value, Some(Value::HandleObject(_))));
        drop(sink_root);
        runmat_gc::gc_collect_major().expect("collect after sink retirement");
        assert!(runmat_gc::gc_clone_value(&handle).is_err());
    });
}

#[test]
fn mex_property_output_registers_sink_root_before_source_retirement() {
    runmat_gc::gc_test_context(|| {
        let initial = runmat_gc::gc_allocate_rooted(Value::String("property".into()))
            .expect("allocate managed property");
        let handle = initial.handle();
        let value = Value::HandleObject(HandleRef {
            class_name: "MexProperty".into(),
            target: handle,
            valid: true,
        });
        let output = Box::new(RuntimeMexValueOutput(
            RootedValue::new(value).expect("root producer property"),
        ));
        initial.unroot().expect("transfer original root");

        let observed = Arc::new(AtomicBool::new(false));
        let collected = Arc::clone(&observed);
        let identity = (handle.addr(), handle.epoch());
        let _observer = runmat_gc::RootRetirementObserver::register(Arc::new(move |event| {
            let runmat_gc::RootRetirement::Explicit(retired) = event else {
                return;
            };
            if (retired.addr(), retired.epoch()) == identity
                && !collected.swap(true, Ordering::SeqCst)
            {
                runmat_gc::gc_collect_major().expect("collect at property source retirement");
                assert!(runmat_gc::gc_clone_value(&retired).is_ok());
            }
        }))
        .expect("register collecting observer");

        let sink = published_root(output).expect("publish rooted property");
        assert!(observed.load(Ordering::SeqCst));
        assert!(matches!(sink.value(), Value::HandleObject(_)));
        drop(sink);
        runmat_gc::gc_collect_major().expect("collect after sink retirement");
        assert!(runmat_gc::gc_clone_value(&handle).is_err());
    });
}

#[derive(Default)]
struct ScopedWorkspace {
    values: RefCell<BTreeMap<String, Value>>,
}

impl RuntimeWorkspaceService for ScopedWorkspace {
    fn visit_retained_values(&self, visitor: &mut dyn FnMut(&Value) -> Option<()>) -> Option<()> {
        for value in self.values.try_borrow().ok()?.values() {
            visitor(value)?;
        }
        Some(())
    }
    fn lookup(&self, name: &str) -> Option<Value> {
        self.values.borrow().get(name).cloned()
    }

    fn snapshot(&self) -> Vec<(String, Value)> {
        self.values
            .borrow()
            .iter()
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect()
    }

    fn global_names(&self) -> Vec<String> {
        Vec::new()
    }

    fn assign(&self, name: &str, value: Value) -> Result<(), crate::RuntimeError> {
        self.values.borrow_mut().insert(name.to_string(), value);
        Ok(())
    }

    fn clear(&self) -> Result<(), crate::RuntimeError> {
        self.values.borrow_mut().clear();
        Ok(())
    }

    fn remove(&self, name: &str) -> Result<(), crate::RuntimeError> {
        self.values.borrow_mut().remove(name);
        Ok(())
    }
}

#[test]
fn workspace_callbacks_keep_base_caller_and_global_namespaces_distinct() {
    let caller = Rc::new(ScopedWorkspace::default());
    let base_owner = crate::workspace::BaseWorkspaceOwner::new();
    let base = Rc::new(crate::workspace::BaseWorkspaceService::new(
        base_owner.clone(),
    ));
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new())).with_service_ports(
        RuntimeServicePorts::default()
            .with_workspace(caller.clone())
            .with_base_workspace(base),
    );
    let services = RuntimeMexHostServices::new(runtime);

    services
        .put_variable("caller", "answer", Value::Num(42.0))
        .expect("write scoped caller workspace");
    services
        .put_variable("base", "answer", Value::Num(7.0))
        .expect("write session base workspace");
    services
        .put_variable("global", "answer", Value::Num(3.0))
        .expect("write session global workspace");
    assert_eq!(
        services
            .get_variable_rooted("base", "answer")
            .expect("read scoped base workspace")
            .as_ref()
            .map(|rooted| rooted.value()),
        Some(&Value::Num(7.0))
    );
    assert_eq!(
        services
            .get_variable_rooted("caller", "answer")
            .expect("read scoped caller workspace")
            .as_ref()
            .map(|rooted| rooted.value()),
        Some(&Value::Num(42.0))
    );
    assert_eq!(
        services
            .get_variable_rooted("global", "answer")
            .expect("read scoped global workspace")
            .as_ref()
            .map(|rooted| rooted.value()),
        Some(&Value::Num(3.0))
    );
    assert_eq!(caller.lookup("answer"), Some(Value::Num(42.0)));
    assert_eq!(base_owner.lookup("answer").unwrap(), Some(Value::Num(7.0)));
}

#[test]
fn base_callbacks_resolve_bound_globals_through_the_session_value_owner() {
    let base_owner = crate::workspace::BaseWorkspaceOwner::new();
    let mut binding = crate::workspace::WorkspaceDelta::new();
    binding.bind_global("answer");
    base_owner.apply(binding).unwrap();
    let base = Rc::new(crate::workspace::BaseWorkspaceService::new(
        base_owner.clone(),
    ));
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_base_workspace(base));
    let services = RuntimeMexHostServices::new(runtime);

    services
        .put_variable("global", "answer", Value::Num(3.0))
        .expect("initialize session-global value");
    assert_eq!(
        services
            .get_variable_rooted("base", "answer")
            .expect("base binding resolves through session-global storage")
            .as_ref()
            .map(|rooted| rooted.value()),
        Some(&Value::Num(3.0))
    );

    services
        .put_variable("base", "answer", Value::Num(11.0))
        .expect("base write updates its bound global");
    assert_eq!(
        services
            .get_variable_rooted("global", "answer")
            .expect("read updated session-global value")
            .as_ref()
            .map(|rooted| rooted.value()),
        Some(&Value::Num(11.0))
    );
    assert!(base_owner.is_global("answer").unwrap());
    assert_eq!(base_owner.lookup("answer").unwrap(), None);
}

#[test]
fn base_workspace_callbacks_never_fall_back_to_the_caller() {
    let caller = Rc::new(ScopedWorkspace::default());
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_workspace(caller.clone()));
    let services = RuntimeMexHostServices::new(runtime);

    services
        .put_variable("caller", "answer", Value::Num(42.0))
        .expect("caller workspace remains available");
    let error = services
        .get_variable_rooted("base", "answer")
        .expect_err("missing base authority must not read the caller");
    assert_eq!(
        error.identifier.as_deref(),
        Some(crate::context::RuntimeCapabilityError::IDENTIFIER)
    );
    assert_eq!(caller.lookup("answer"), Some(Value::Num(42.0)));
}

#[test]
fn base_revocation_does_not_revoke_the_retained_caller_service() {
    let caller = Rc::new(ScopedWorkspace::default());
    let base_owner = crate::workspace::BaseWorkspaceOwner::new();
    let base = Rc::new(crate::workspace::BaseWorkspaceService::new(
        base_owner.clone(),
    ));
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new())).with_service_ports(
        RuntimeServicePorts::default()
            .with_workspace(caller.clone())
            .with_base_workspace(base),
    );
    let services = RuntimeMexHostServices::new(runtime);
    base_owner.close().unwrap();

    services
        .put_variable("caller", "answer", Value::Num(42.0))
        .expect("caller remains independently live");
    let error = services
        .put_variable("base", "answer", Value::Num(7.0))
        .expect_err("closed base authority must reject mutation");
    assert_eq!(error.identifier.as_deref(), Some("RunMat:Workspace:Closed"));
    assert_eq!(caller.lookup("answer"), Some(Value::Num(42.0)));
}

#[test]
fn missing_caller_authority_does_not_hide_the_explicit_base_port() {
    let base_owner = crate::workspace::BaseWorkspaceOwner::new();
    let base = Rc::new(crate::workspace::BaseWorkspaceService::new(
        base_owner.clone(),
    ));
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_base_workspace(base));
    let services = RuntimeMexHostServices::new(runtime);

    services
        .put_variable("base", "answer", Value::Num(7.0))
        .expect("explicit base authority remains available");
    let error = services
        .get_variable_rooted("caller", "answer")
        .expect_err("missing caller authority must not fall back to base");
    assert_eq!(
        error.identifier.as_deref(),
        Some(crate::context::RuntimeCapabilityError::IDENTIFIER)
    );
    assert_eq!(base_owner.lookup("answer").unwrap(), Some(Value::Num(7.0)));
}

#[test]
fn global_workspace_callbacks_are_session_scoped() {
    let first =
        RuntimeMexHostServices::new(RuntimeContext::new(Rc::new(RuntimeExecutionService::new())));
    let second =
        RuntimeMexHostServices::new(RuntimeContext::new(Rc::new(RuntimeExecutionService::new())));

    first
        .put_variable("global", "answer", Value::Num(3.0))
        .unwrap();
    assert_eq!(
        first
            .get_variable_rooted("global", "answer")
            .unwrap()
            .as_ref()
            .map(|rooted| rooted.value()),
        Some(&Value::Num(3.0))
    );
    assert_eq!(
        second
            .get_variable_rooted("global", "answer")
            .unwrap()
            .as_ref()
            .map(|rooted| rooted.value()),
        None
    );
}

#[test]
fn workspace_callbacks_reject_unknown_workspace_names() {
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let services = RuntimeMexHostServices::new(runtime);
    let error = services
        .get_variable_rooted("workspace-typo", "answer")
        .expect_err("unknown workspace must fail");

    assert_eq!(error.identifier.as_deref(), Some("RunMat:MEX:Workspace"));
}

#[test]
fn asynchronous_callback_cancellation_is_scoped_and_restored() {
    let original = runmat_execution::cancellation::CancellationSource::new();
    let runtime = RuntimeContext::with_cancellation(
        Rc::new(RuntimeExecutionService::new()),
        original.token(),
    );
    let services = RuntimeMexHostServices::new(runtime.clone());
    let request = runmat_execution::cancellation::CancellationSource::new();

    {
        let _scope = services.cancellation_scope(request.token());
        assert!(!runtime.is_cancelled());
        request.cancel(runmat_execution::CancellationReason::User);
        assert!(runtime.is_cancelled());
    }

    assert!(!runtime.is_cancelled());
    original.cancel(runmat_execution::CancellationReason::Shutdown);
    assert!(runtime.is_cancelled());
}

#[test]
fn asynchronous_callback_keeps_parent_and_nested_cancellation_authorities() {
    let parent = runmat_execution::cancellation::CancellationSource::new();
    let runtime =
        RuntimeContext::with_cancellation(Rc::new(RuntimeExecutionService::new()), parent.token());
    let services = RuntimeMexHostServices::new(runtime.clone());
    let request = runmat_execution::cancellation::CancellationSource::new();
    let nested = runmat_execution::cancellation::CancellationSource::new();
    {
        let _request = services.cancellation_scope(request.token());
        {
            let _nested = services.cancellation_scope(nested.token());
            nested.cancel(runmat_execution::CancellationReason::Deadline);
            assert!(runtime.is_cancelled());
        }
        assert!(!runtime.is_cancelled(), "nested cancellation stays scoped");
        parent.cancel(runmat_execution::CancellationReason::Shutdown);
        assert!(
            runtime.is_cancelled(),
            "parent remains visible during request"
        );
    }
    assert_eq!(
        runtime.cancellation().reason(),
        Some(runmat_execution::CancellationReason::Shutdown)
    );
    assert!(
        !request.token().is_cancelled(),
        "composition does not cancel siblings"
    );
}

fn register_fixture_handle_class(runtime: &RuntimeContext) {
    pollster::block_on(runtime.scope(async {
        crate::compatibility::set_runmat_extensions_enabled(false);
        let mut class = crate::class_registry::RuntimeClass {
            display: None,
            events: Default::default(),
            name: "FixtureHandle".into(),
            parent: None,
            properties: Default::default(),
            methods: Default::default(),
        };
        class.properties.insert(
            "Value".into(),
            crate::class_registry::RuntimeProperty {
                display: None,
                name: "Value".into(),
                is_static: false,
                is_constant: false,
                is_dependent: false,
                get_access: runmat_types::MemberAccess::Public,
                set_access: runmat_types::MemberAccess::Public,
                default_value: None,
            },
        );
        crate::class_registry::register_class(class);
    }));
}

#[test]
fn object_callbacks_preserve_handle_identity_and_mutate_its_target() {
    runmat_gc::gc_test_context(|| {
        let mut target = ObjectInstance::new("FixtureHandle");
        target.replace_property_unbounded("Value".into(), Value::Num(4.0));
        let target_root =
            runmat_gc::gc_allocate_rooted(Value::Object(target)).expect("root handle target");
        let handle = HandleRef {
            class_name: "FixtureHandle".into(),
            target: target_root.handle(),
            valid: true,
        };
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        register_fixture_handle_class(&runtime);
        let services = RuntimeMexHostServices::new(runtime);

        assert_eq!(
            pollster::block_on(services.get_object_property_rooted(
                Value::HandleObject(handle.clone()),
                0,
                "Value".into(),
            ))
            .expect("read handle property")
            .value(),
            &Value::Num(4.0)
        );
        let updated = pollster::block_on(services.set_object_property_rooted(
            Value::HandleObject(handle.clone()),
            0,
            "Value".into(),
            Value::Num(9.0),
        ))
        .expect("write handle property");
        let Value::HandleObject(updated) = updated.value() else {
            panic!("handle property assignment must return the same handle kind");
        };
        assert_eq!(updated, &handle);
        assert_eq!(
            pollster::block_on(services.get_object_property_rooted(
                Value::HandleObject(handle),
                0,
                "Value".into(),
            ))
            .expect("read updated handle property")
            .value(),
            &Value::Num(9.0)
        );
        drop(target_root);
    });
}

#[test]
fn indexed_object_callbacks_select_exact_zero_based_element() {
    runmat_gc::gc_test_context(|| {
        let make_handle = |value| {
            let mut target = ObjectInstance::new("FixtureHandle");
            target.replace_property_unbounded("Value".into(), Value::Num(value));
            let target_root = runmat_gc::gc_allocate_rooted(Value::Object(target))
                .expect("root indexed handle target");
            (
                HandleRef {
                    class_name: "FixtureHandle".into(),
                    target: target_root.handle(),
                    valid: true,
                },
                target_root,
            )
        };
        let (first, first_root) = make_handle(2.0);
        let (second, second_root) = make_handle(4.0);
        let array = runmat_value::ObjectArray::from_handles(
            "FixtureHandle",
            vec![first.clone(), second.clone()],
            vec![1, 2],
        )
        .expect("valid handle array");
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        register_fixture_handle_class(&runtime);
        let services = RuntimeMexHostServices::new(runtime);

        assert_eq!(
            pollster::block_on(services.get_object_property_rooted(
                Value::ObjectArray(array.clone()),
                1,
                "Value".into(),
            ))
            .expect("read indexed property")
            .value(),
            &Value::Num(4.0)
        );
        let updated = pollster::block_on(services.set_object_property_rooted(
            Value::ObjectArray(array),
            1,
            "Value".into(),
            Value::Num(9.0),
        ))
        .expect("write indexed property");
        let Value::ObjectArray(updated) = updated.value() else {
            panic!("indexed property write must preserve the object array");
        };
        assert_eq!(updated.shape(), &[1, 2]);
        runmat_gc::gc_with_value(&first.target, |value| {
            let Value::Object(value) = value else {
                panic!("first indexed target must remain an object");
            };
            assert_eq!(value.properties().get("Value"), Some(&Value::Num(2.0)));
        })
        .expect("inspect first indexed target");
        runmat_gc::gc_with_value(&second.target, |value| {
            let Value::Object(value) = value else {
                panic!("second indexed target must remain an object");
            };
            assert_eq!(value.properties().get("Value"), Some(&Value::Num(9.0)));
        })
        .expect("inspect second indexed target");
        drop((first_root, second_root));
    });
}

#[test]
fn compiled_cpp_engine_properties_preserve_runtime_handle_identity() {
    runmat_gc::gc_test_context(|| {
        let directory = tempfile::tempdir().expect("temporary C++ MEX directory");
        let source = directory.path().join("handle_properties.cpp");
        fs::write(
            &source,
            r#"
#include "mex.hpp"
#include "mexAdapter.hpp"

class MexFunction : public matlab::mex::Function {
public:
    void operator()(matlab::mex::ArgumentList outputs,
                    matlab::mex::ArgumentList inputs) override {
        matlab::data::Array object = inputs[0];
        if (object.getType() != matlab::data::ArrayType::HANDLE_OBJECT_REF) {
            throw matlab::Exception("input is not a handle object");
        }
        auto engine = getEngine();
        matlab::data::TypedArray<double> before =
            engine->getProperty(object, u"Value");
        if (static_cast<double>(before[0]) != 4.0) {
            throw matlab::Exception("handle property was not retained");
        }
        matlab::data::ArrayFactory factory;
        engine->setProperty(object, u"Value", factory.createScalar<double>(9.0));
        outputs[0] = object;
    }
};
"#,
        )
        .expect("write C++ MEX fixture");

        let mut target = ObjectInstance::new("FixtureHandle");
        target.replace_property_unbounded("Value".into(), Value::Num(4.0));
        let target_root =
            runmat_gc::gc_allocate_rooted(Value::Object(target)).expect("root handle target");
        let target = target_root.handle();
        let handle = HandleRef {
            class_name: "FixtureHandle".into(),
            target,
            valid: true,
        };
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
        register_fixture_handle_class(&runtime);
        let services = Rc::new(RuntimeMexHostServices::new(runtime));
        let artifact = runmat_mex::MexBuild::new(&source, directory.path())
            .compile()
            .expect("compile C++ MEX fixture");
        let module = runmat_mex::MexModule::load(&artifact.module).expect("load C++ MEX fixture");
        let invocation = module
            .invoke_with_services(
                &[Value::HandleObject(handle.clone())],
                1,
                module.api_mode(),
                services,
            )
            .expect("invoke C++ MEX fixture");
        let [Value::HandleObject(output)] = invocation.outputs.as_slice() else {
            panic!("C++ MEX output must retain handle-object identity");
        };
        assert_eq!(output, &handle);
        runmat_gc::gc_with_value(&handle.target, |value| {
            let Value::Object(value) = value else {
                panic!("handle target must remain an object");
            };
            assert_eq!(value.properties().get("Value"), Some(&Value::Num(9.0)));
        })
        .expect("inspect updated handle target");
        drop(target_root);
    });
}

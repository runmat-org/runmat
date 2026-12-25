use super::{
    call_builtin, gather_if_needed_async, should_retry_with_gpu_gather, value_contains_gpu,
};
use futures::executor::block_on;
use runmat_accelerate_api::{GpuTensorHandle, ThreadProviderGuard};
use runmat_types::MemberAccess;
use runmat_value::{Closure, Value};
use runmat_value::{IntegerStorage, Tensor};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

fn gpu_fixture(shape: Vec<usize>) -> GpuTensorHandle {
    runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            shape,
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap()
        .handle
}

static TEST_CLASS_COUNTER: AtomicU64 = AtomicU64::new(0);

#[test]
fn event_data_constructor_admits_only_zero_inputs() {
    let rejected = block_on(super::call_registered_class_constructor(
        "event.EventData",
        &[Value::Num(1.0)],
        Some(1),
        None,
    ))
    .unwrap_err();
    assert_eq!(
        rejected.identifier(),
        Some("RunMat:ConstructorArgumentsInvalid")
    );
    let instance = block_on(super::call_registered_class_constructor(
        "event.EventData",
        &[],
        Some(1),
        None,
    ))
    .expect("zero-input EventData");
    assert!(crate::class_registry::is_event_data_value(&instance));
}

#[test]
fn instance_method_sequence_preserves_output_kind_and_cardinality() {
    use runmat_value::ValueSequence;
    let method = runmat_types::MethodName::from("display");
    let receiver = Value::Num(0.0);
    for values in [
        vec![],
        vec![Value::Num(1.0)],
        vec![Value::Num(1.0), Value::Num(2.0)],
    ] {
        let output = super::finalize_instance_method_result(
            None,
            &method,
            &receiver,
            crate::execution::RootedValueSequence::new(
                ValueSequence::comma_separated(values.clone()).unwrap(),
            )
            .map_err(|error| error.into_runtime_error()),
        )
        .unwrap();
        assert_eq!(
            output.kind(),
            runmat_value::ValueSequenceKind::CommaSeparated
        );
        assert_eq!(output.as_slice(), values);
    }
    assert_eq!(
        super::finalize_instance_method_result(
            None,
            &method,
            &receiver,
            crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(3.0)),
        )
        .unwrap(),
        ValueSequence::single(Value::Num(3.0)).unwrap(),
    );
}

struct EmptyBuiltinService {
    lookups: std::rc::Rc<std::cell::Cell<usize>>,
}

impl crate::context::RuntimeBuiltinService for EmptyBuiltinService {
    fn bindings_by_name(&self, _name: &str) -> Vec<crate::builtin::RuntimeBuiltinBinding> {
        self.lookups.set(self.lookups.get() + 1);
        Vec::new()
    }
}

#[test]
fn catalog_backed_builtin_dispatches_without_legacy_authority() {
    assert!(runmat_builtins::builtin_function_by_name("full").is_none());
    let input = Value::Num(7.0);
    assert_eq!(
        call_builtin("full", std::slice::from_ref(&input)).unwrap(),
        input
    );
}

#[test]
fn scoped_builtin_authority_does_not_fall_back_to_global_discovery() {
    let lookups = std::rc::Rc::new(std::cell::Cell::new(0));
    let ports = crate::context::RuntimeServicePorts::default().with_builtin(std::rc::Rc::new(
        EmptyBuiltinService {
            lookups: std::rc::Rc::clone(&lookups),
        },
    ));
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_service_ports(ports);
    let _scope = runtime.enter();
    let initial_output = crate::output_count::current_output_scope();
    let unpolled = super::try_call_retained_builtin_sequence_with_policy(
        "full",
        crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
        Some(2),
        Some(runtime.clone()),
        None,
        super::RetainedDispatchPolicy::RegisteredOnly,
    );
    assert_eq!(lookups.get(), 0);
    drop(unpolled);
    assert_eq!(lookups.get(), 0);
    assert_eq!(crate::output_count::current_output_scope(), initial_output);
    let error = block_on(super::call_builtin_async_in_context(
        &runtime,
        "full",
        &[Value::Num(7.0)],
    ))
    .expect_err("exact registry miss");
    assert!(lookups.get() > 0);
    assert_eq!(error.identifier(), Some("RunMat:UndefinedFunction"));
    // The embedding entrypoint deliberately has no session authority.
    assert_eq!(
        call_builtin("full", &[Value::Num(7.0)]).unwrap(),
        Value::Num(7.0)
    );
}

#[test]
fn operation_floating_projection_uses_native_download_and_rejects_integers() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let single = Tensor::from_f32(vec![1.25, -2.5], vec![1, 2]).unwrap();
        let single_handle =
            crate::builtins::common::gpu_helpers::upload_tensor(provider, &single).unwrap();
        let projected = block_on(
            crate::builtins::common::gpu_helpers::download_floating_projection_async(
                provider,
                &single_handle,
            ),
        )
        .unwrap();
        assert_eq!(projected.data, vec![1.25, -2.5]);
        assert_eq!(projected.shape, vec![1, 2]);

        let integer =
            Tensor::new_integer(IntegerStorage::U64(vec![1_u64 << 63, u64::MAX]), vec![1, 2])
                .unwrap();
        let integer_handle =
            crate::builtins::common::gpu_helpers::upload_tensor(provider, &integer).unwrap();
        let error = block_on(
            crate::builtins::common::gpu_helpers::download_floating_projection_async(
                provider,
                &integer_handle,
            ),
        )
        .expect_err("floating projection must reject native integer storage");
        assert_eq!(
            error.identifier(),
            Some("RunMat:gpu:IntegerFloatingProjection")
        );

        drop((single_handle, integer_handle));
    });
}

#[test]
fn compatibility_errors_never_trigger_automatic_gpu_gather_retry() {
    let gpu = Value::GpuTensor(gpu_fixture(vec![1, 1]));
    let compatibility_error =
        crate::build_runtime_error("example gpuArray call form is a RunMat extension")
            .with_identifier("RunMat:compatibility:ExampleExtension")
            .build();
    assert!(!should_retry_with_gpu_gather(
        &compatibility_error,
        std::slice::from_ref(&gpu)
    ));

    let wrapped_compatibility_error =
        crate::build_runtime_error("GPU implementation failed while checking the call")
            .with_identifier("RunMat:example:GpuFailure")
            .with_source(compatibility_error)
            .build();
    assert!(!should_retry_with_gpu_gather(
        &wrapped_compatibility_error,
        std::slice::from_ref(&gpu)
    ));
    let requested_compatibility_error = crate::build_runtime_error("host implementation requested")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Requested)
        .with_source(
            crate::build_runtime_error("RunMat-only GPU form")
                .with_identifier("RunMat:compatibility:ExampleExtension")
                .build(),
        )
        .build();
    assert!(!should_retry_with_gpu_gather(
        &requested_compatibility_error,
        std::slice::from_ref(&gpu)
    ));

    let automatic_gpu = gpu_fixture(vec![1, 1]);
    let automatic_gpu = automatic_gpu
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Automatic)
        .unwrap();
    let ordinary_gpu_error = crate::build_runtime_error("GPU input requires host fallback")
        .with_identifier("RunMat:example:UnsupportedGpuPath")
        .build();
    assert!(!should_retry_with_gpu_gather(
        &ordinary_gpu_error,
        &[Value::GpuTensor(automatic_gpu.clone())]
    ));
    let automatic_gpu = automatic_gpu
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
        .unwrap();
    assert!(!should_retry_with_gpu_gather(
        &ordinary_gpu_error,
        &[Value::GpuTensor(automatic_gpu.clone())]
    ));

    let terminal_gpu_error = crate::build_runtime_error("GPU input is semantically invalid")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build();
    assert!(!should_retry_with_gpu_gather(
        &terminal_gpu_error,
        &[Value::GpuTensor(gpu_fixture(vec![1, 1]))]
    ));

    let nested_terminal = crate::build_runtime_error("terminal provider decision")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build();
    let wrapped_terminal = crate::build_runtime_error("GPU implementation failed")
        .with_source(nested_terminal)
        .build();
    assert!(!should_retry_with_gpu_gather(
        &wrapped_terminal,
        &[Value::GpuTensor(gpu_fixture(vec![1, 1]))]
    ));

    let nested_request = crate::build_runtime_error("host implementation is required")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Requested)
        .build();
    let wrapped_request = crate::build_runtime_error("provider path unavailable")
        .with_source(nested_request)
        .build();
    let requested_handle = gpu_fixture(vec![1, 1]);
    assert!(should_retry_with_gpu_gather(
        &wrapped_request,
        &[Value::GpuTensor(requested_handle.clone())]
    ));
    // The same wrapped provider cause remains classified as requested,
    // but invocation policy separately decides whether fallback is legal.
    for fallback in [false, true] {
        let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ))
        .with_acceleration_policy(crate::context::RuntimeAccelerationPolicy {
            enabled: true,
            provider: crate::context::RuntimeProviderPreference::Auto,
            automatic_offload: false,
            allow_host_fallback: fallback,
            calibrate: false,
        });
        let _scope = runtime.enter();
        assert_eq!(
            should_retry_with_gpu_gather(
                &wrapped_request,
                &[Value::GpuTensor(requested_handle.clone())]
            ),
            fallback
        );
        let unsupported = runmat_accelerate_api::unsupported_provider_operation("matrix");
        assert!(crate::builtins::common::gpu_helpers::provider_hook_is_unsupported(&unsupported));
        assert_eq!(
            crate::builtins::common::gpu_helpers::provider_hook_allows_host_fallback(&unsupported),
            fallback
        );
    }
    let requested_handle = requested_handle
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
        .unwrap();
    assert!(!should_retry_with_gpu_gather(
        &wrapped_request,
        &[Value::GpuTensor(requested_handle.clone())]
    ));
}

#[test]
fn builtin_result_provenance_follows_gpu_input_intent() {
    let explicit = gpu_fixture(vec![1, 1]);
    let automatic = gpu_fixture(vec![1, 1]);
    let explicit_result = gpu_fixture(vec![1, 1]);
    let automatic_result = gpu_fixture(vec![1, 1]);
    let explicit = explicit
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
        .unwrap();
    let automatic = automatic
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Automatic)
        .unwrap();

    let mut explicit_value = Value::GpuTensor(explicit_result.clone());
    super::propagate_gpu_provenance(&[Value::GpuTensor(explicit.clone())], &mut explicit_value)
        .unwrap();
    let mut automatic_value = Value::GpuTensor(automatic_result.clone());
    super::propagate_gpu_provenance(&[Value::GpuTensor(automatic.clone())], &mut automatic_value)
        .unwrap();

    assert_eq!(
        runmat_accelerate_api::handle_provenance(&explicit_result),
        None
    );
    let Value::GpuTensor(explicit_value) = explicit_value else {
        unreachable!()
    };
    assert_eq!(
        explicit_value.view().provenance(),
        Some(runmat_accelerate_api::GpuHandleProvenance::Explicit)
    );
    assert_eq!(
        runmat_accelerate_api::handle_provenance(&automatic_result),
        None
    );
    let Value::GpuTensor(automatic_value) = automatic_value else {
        unreachable!()
    };
    assert_eq!(
        automatic_value.view().provenance(),
        Some(runmat_accelerate_api::GpuHandleProvenance::Automatic)
    );
}

#[test]
fn builtin_result_provenance_preserves_producer_intent_without_gpu_inputs() {
    let closure = Value::Closure(Closure::new(
        "callback".into(),
        None,
        runmat_types::FunctionSourceRole::Anonymous,
        None,
        vec![Value::Num(7.)],
        None,
    ));
    let instance = closure.callable_instance_key();
    let mut cloned = closure.clone();
    super::propagate_gpu_provenance(&[], &mut cloned).unwrap();
    assert_eq!(cloned.callable_instance_key(), instance);
    let gathered = futures::executor::block_on(super::gather_if_needed_async(&cloned))
        .expect("host-only callback gather is a no-op");
    assert_eq!(gathered.callable_instance_key(), instance);

    let explicitly_created = gpu_fixture(vec![1, 1])
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
        .unwrap();
    let automatically_created = gpu_fixture(vec![1, 1]);

    let mut explicit_value = Value::GpuTensor(explicitly_created.clone());
    super::propagate_gpu_provenance(&[], &mut explicit_value).unwrap();
    let mut automatic_value = Value::GpuTensor(automatically_created.clone());
    super::propagate_gpu_provenance(&[], &mut automatic_value).unwrap();

    let Value::GpuTensor(explicit_value) = explicit_value else {
        unreachable!()
    };
    assert_eq!(
        explicit_value.view().provenance(),
        Some(runmat_accelerate_api::GpuHandleProvenance::Explicit)
    );
    let Value::GpuTensor(automatic_value) = automatic_value else {
        unreachable!()
    };
    assert_eq!(
        automatic_value.view().provenance(),
        Some(runmat_accelerate_api::GpuHandleProvenance::Automatic)
    );
}

#[test]
fn builtin_result_provenance_does_not_downgrade_explicit_producer_intent() {
    let automatic_input = gpu_fixture(vec![1, 1])
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Automatic)
        .unwrap();
    let explicit_result = gpu_fixture(vec![1, 1])
        .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
        .unwrap();

    let mut result = Value::GpuTensor(explicit_result.clone());
    super::propagate_gpu_provenance(&[Value::GpuTensor(automatic_input.clone())], &mut result)
        .unwrap();

    let Value::GpuTensor(result) = &result else {
        unreachable!()
    };
    assert_eq!(
        result.view().provenance(),
        Some(runmat_accelerate_api::GpuHandleProvenance::Explicit)
    );
}

#[test]
fn array_constructor_forms_preserve_explicit_gpu_intent_without_dispatcher_name_policy() {
    let _random_guard = crate::builtins::common::random::test_guard();
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let prototype_tensor = Tensor::new(vec![0.0; 4], vec![2, 2]).expect("prototype");
        let mut prototype =
            crate::builtins::common::gpu_helpers::upload_tensor(provider, &prototype_tensor)
                .expect("upload prototype");
        prototype = prototype
            .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
            .unwrap();

        let dimension_args = || vec![Value::Num(2.0), Value::Num(2.0)];
        let class_selected = |name: &'static str| {
            let mut arguments = dimension_args();
            arguments.push(Value::from("gpuArray"));
            (name, arguments)
        };
        let like_selected = |name: &'static str, mut arguments: Vec<Value>| {
            arguments.push(Value::from("like"));
            arguments.push(Value::GpuTensor(prototype.clone()));
            (name, arguments)
        };
        let cases = [
            class_selected("zeros"),
            class_selected("ones"),
            class_selected("inf"),
            class_selected("nan"),
            class_selected("rand"),
            class_selected("randn"),
            like_selected("randi", vec![Value::Num(9.0), Value::Num(2.0)]),
            like_selected("eye", vec![Value::Num(2.0)]),
            like_selected("true", dimension_args()),
            like_selected("false", dimension_args()),
        ];

        for (name, arguments) in cases {
            let output = call_builtin(name, &arguments)
                .unwrap_or_else(|error| panic!("{name} explicit constructor failed: {error}"));
            let Value::GpuTensor(handle) = output.value() else {
                panic!("{name} explicit constructor returned a host value")
            };
            assert!(
                runmat_accelerate_api::handle_is_explicit(handle),
                "{name} lost explicit gpuArray intent"
            );
            drop(output);
        }

        drop(prototype);
    });
}

fn unique_class_name(prefix: &str) -> String {
    let id = TEST_CLASS_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{}_{}", prefix, id)
}

#[test]
fn value_contains_gpu_detects_nested_closure_captures() {
    let value = Value::Closure(Closure::from_data(runmat_value::ClosureData {
        lexical_environment: None,
        function_name: "worker".into(),
        binding: None,
        source_role: runmat_types::FunctionSourceRole::Unknown,
        source_file: None,
        captures: vec![Value::GpuTensor(gpu_fixture(vec![1]))].into(),
    }));
    assert!(value_contains_gpu(&value));
}

#[test]
fn value_contains_gpu_detects_output_list_entries() {
    let value = Value::output_list(vec![
        Value::Num(1.0),
        Value::GpuTensor(gpu_fixture(vec![1])),
    ]);
    assert!(value_contains_gpu(&value));
}

#[test]
fn gather_if_needed_rejects_nested_output_list_before_provider_access() {
    runmat_accelerate_api::clear_provider();
    let _provider_guard = ThreadProviderGuard::set(None);
    let value = Value::output_list(vec![Value::GpuTensor(gpu_fixture(vec![1]))]);
    let err = futures::executor::block_on(gather_if_needed_async(&value))
        .expect_err("transient sequence must fail before provider access");
    assert_eq!(
        err.identifier(),
        Some("RunMat:TransientSequenceBelowDispatch")
    );
}

#[test]
fn gather_if_needed_reports_provider_unavailable_for_closure_capture_gpu() {
    runmat_accelerate_api::clear_provider();
    let _provider_guard = ThreadProviderGuard::set(None);
    let value = Value::Closure(Closure::from_data(runmat_value::ClosureData {
        lexical_environment: None,
        function_name: "worker".into(),
        binding: None,
        source_role: runmat_types::FunctionSourceRole::Unknown,
        source_file: None,
        captures: vec![Value::GpuTensor(gpu_fixture(vec![1]))].into(),
    }));
    let err = futures::executor::block_on(gather_if_needed_async(&value))
        .expect_err("missing provider should fail closure-captured gather");
    assert_eq!(err.identifier(), Some("RunMat:gather:ProviderUnavailable"));
}

#[test]
fn malformed_download_carries_provider_payload_provenance() {
    let handle = gpu_fixture(vec![1, 1]);
    let error = crate::builtins::common::gpu_helpers::provider_payload_mismatch(
        &handle,
        &[2, 1],
        "download shape differs from handle".into(),
    );
    assert_eq!(
        error.identifier(),
        Some("RunMat:gpu:ProviderPayloadMismatch")
    );
    assert!(error
        .source
        .as_deref()
        .is_some_and(|source| source.is::<super::ProviderDownloadPayloadMismatch>()));
    let unavailable = crate::build_runtime_error("provider not registered")
        .with_identifier("RunMat:gather:ProviderUnavailable")
        .build();
    assert!(unavailable.source.is_none());
}

#[test]
fn constructor_fallback_uses_inherited_constructor_metadata_with_semantic_invoker() {
    let parent_name = unique_class_name("runtime_ctor_parent");
    let child_name = unique_class_name("runtime_ctor_child");
    let ctor_fn_name = unique_class_name("runtime_ctor_fn");
    let ctor_fn_name_for_resolver = ctor_fn_name.clone();
    let ctor_fn_name_for_invoker = ctor_fn_name.clone();
    let _resolver_guard = crate::user_functions::install_semantic_function_resolver(Some(
        std::sync::Arc::new(move |name| (name == ctor_fn_name_for_resolver).then_some(10101)),
    ))
    .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(
        std::sync::Arc::new(move |function, _args, requested_outputs| {
            assert_eq!(function, 10101);
            assert_eq!(requested_outputs, 1);
            let mut sv = runmat_value::UnboundedStructValueBuilder::new();
            sv.fields.insert("x".to_string(), Value::Num(12.0));
            Box::pin(async move {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Struct(
                    sv.finish(),
                ))
            })
        }),
    ))
    .expect("call-port scope");

    let mut parent_methods = HashMap::new();
    parent_methods.insert(
        child_name.clone().into(),
        crate::class_registry::RuntimeMethod {
            display: None,
            name: child_name.clone().into(),
            is_static: true,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Public,
            function_name: ctor_fn_name_for_invoker,
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Constructor,
        },
    );
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: parent_name.clone().into(),
        parent: None,
        properties: HashMap::new(),
        methods: parent_methods,
    });
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: child_name.clone().into(),
        parent: Some(parent_name.into()),
        properties: HashMap::new(),
        methods: HashMap::new(),
    });

    let out = call_builtin(&child_name, &[]).expect("inherited static constructor should dispatch");
    let Value::Object(obj) = out.value() else {
        panic!("expected object from constructor dispatch");
    };
    assert_eq!(obj.class_name().display_name(), child_name);
    assert_eq!(obj.properties().get("x"), Some(&Value::Num(12.0)));
}

#[test]
fn constructor_fallback_defaults_when_constructor_is_private_or_unavailable() {
    let private_class_name = unique_class_name("runtime_ctor_private");
    let mut private_methods = HashMap::new();
    private_methods.insert(
        private_class_name.clone().into(),
        crate::class_registry::RuntimeMethod {
            display: None,
            name: private_class_name.clone().into(),
            is_static: true,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Private,
            function_name: "Point.origin".into(),
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Ordinary,
        },
    );
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: private_class_name.clone().into(),
        parent: None,
        properties: HashMap::new(),
        methods: private_methods,
    });
    let err = call_builtin(&private_class_name, &[])
        .expect_err("private constructor should enforce access before default fallback");
    assert_eq!(err.identifier(), Some("RunMat:MethodPrivate"));

    let public_class_name = unique_class_name("runtime_ctor_public_no_semantic");
    let mut public_methods = HashMap::new();
    public_methods.insert(
        public_class_name.clone().into(),
        crate::class_registry::RuntimeMethod {
            display: None,
            name: public_class_name.clone().into(),
            is_static: true,
            is_abstract: false,
            is_sealed: false,
            access: MemberAccess::Public,
            function_name: unique_class_name("runtime_ctor_missing_body"),
            implicit_class_argument: None,
            role: runmat_types::ClassMethodRole::Constructor,
        },
    );
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: public_class_name.clone().into(),
        parent: None,
        properties: HashMap::new(),
        methods: public_methods,
    });

    let out = call_builtin(&public_class_name, &[])
        .expect("public ctor metadata without semantic body should default-construct");
    let Value::Object(obj) = out.value() else {
        panic!("expected object result");
    };
    assert_eq!(obj.class_name().display_name(), public_class_name);
}

#[test]
fn dotted_static_method_name_dispatches_to_registered_class_method() {
    let class_name = unique_class_name("runtime_static_dispatch");
    let fn_name = unique_class_name("runtime_static_fn");
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: class_name.clone().into(),
        parent: None,
        properties: HashMap::new(),
        methods: {
            let mut methods = HashMap::new();
            methods.insert(
                "zero".into(),
                crate::class_registry::RuntimeMethod {
                    display: None,
                    name: "zero".into(),
                    is_static: true,
                    is_abstract: false,
                    is_sealed: false,
                    access: MemberAccess::Public,
                    function_name: fn_name.clone(),
                    implicit_class_argument: None,
                    role: runmat_types::ClassMethodRole::Ordinary,
                },
            );
            let mut private = methods[&runmat_types::MethodName::from("zero")].clone();
            private.name = "privateZero".into();
            private.access = MemberAccess::Private;
            methods.insert(private.name.clone(), private);
            let mut instance = methods[&runmat_types::MethodName::from("zero")].clone();
            instance.name = "instanceZero".into();
            instance.is_static = false;
            methods.insert(instance.name.clone(), instance);
            let mut unavailable = methods[&runmat_types::MethodName::from("zero")].clone();
            unavailable.name = "unavailableZero".into();
            unavailable.function_name = unique_class_name("unavailable_static_body");
            methods.insert(unavailable.name.clone(), unavailable);
            methods
        },
    });

    let fn_name_for_resolver = fn_name.clone();
    let _resolver_guard = crate::user_functions::install_semantic_function_resolver(Some(
        std::sync::Arc::new(move |name| (name == fn_name_for_resolver).then_some(20202)),
    ))
    .expect("call-port scope");
    let calls = std::sync::Arc::new(AtomicU64::new(0));
    let invoker_calls = calls.clone();
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(
        std::sync::Arc::new(move |function, _args, requested_outputs| {
            assert_eq!(function, 20202);
            invoker_calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                if requested_outputs == 3 {
                    Err(crate::build_runtime_error("selected static body failed")
                        .with_identifier("RunMat:StaticFixture:Failure")
                        .with_source(std::io::Error::other("original static body source"))
                        .with_gpu_gather_retry(crate::GpuGatherRetry::Requested)
                        .build())
                } else if requested_outputs == 1 {
                    crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(
                        77.0,
                    ))
                } else {
                    runmat_value::ValueSequence::comma_separated(
                        (0..requested_outputs)
                            .map(|index| Value::Num(index as f64))
                            .collect(),
                    )
                    .map_err(crate::sequence::sequence_error_to_runtime)
                    .and_then(|sequence| {
                        crate::execution::RootedValueSequence::new(sequence)
                            .map_err(|error| error.into_runtime_error())
                    })
                }
            })
        }),
    ))
    .expect("call-port scope");

    let out = call_builtin(&format!("{class_name}.zero"), &[])
        .expect("dotted static class method call should dispatch");
    assert_eq!(out, Value::Num(77.0));
    let child = unique_class_name("runtime_static_child");
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: child.clone().into(),
        parent: Some(class_name.clone().into()),
        properties: HashMap::new(),
        methods: HashMap::new(),
    });
    for owner in [&class_name, &child] {
        for requested in [0, 1, 2] {
            let before = calls.load(Ordering::SeqCst);
            let result = block_on(crate::call_feval_sequence_async_with_outputs(
                Value::from(format!("{owner}.zero")),
                &[],
                requested,
            ))
            .expect("qualified feval selects the registered inherited static body");
            let expected = if requested == 1 {
                vec![Value::Num(77.0)]
            } else {
                (0..requested).map(|i| Value::Num(i as f64)).collect()
            };
            assert_eq!(
                result.as_slice(),
                expected.as_slice(),
                "qualified static call must preserve requested cardinality and values"
            );
            assert_eq!(calls.load(Ordering::SeqCst), before + 1);
        }
    }
    for member in ["privateZero", "instanceZero", "unavailableZero", "abs"] {
        let before = calls.load(Ordering::SeqCst);
        let error = block_on(crate::call_feval_sequence_async_with_outputs(
            Value::from(format!("{class_name}.{member}")),
            &[],
            1,
        ))
        .expect_err("qualified spelling is not executable public static authority");
        assert_eq!(error.identifier(), Some("RunMat:UndefinedFunction"));
        assert_eq!(calls.load(Ordering::SeqCst), before);
    }
    let before = calls.load(Ordering::SeqCst);
    let error = block_on(crate::call_feval_sequence_async_with_outputs(
        Value::from(format!("{class_name}.zero")),
        &[],
        3,
    ))
    .expect_err("a selected static error cannot become fallback or gather retry");
    assert_eq!(calls.load(Ordering::SeqCst), before + 1);
    assert_eq!(error.identifier(), Some("RunMat:StaticFixture:Failure"));
    assert_eq!(error.message(), "selected static body failed");
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    assert!(error.source.as_deref().is_some_and(|source| source
        .downcast_ref::<std::io::Error>()
        .is_some_and(|source| source.to_string() == "original static body source")));
    for requested_outputs in [0, 2] {
        let out = block_on(super::try_call_registered_static_method(
            &format!("{class_name}.zero"),
            &crate::builtins::common::test_support::builtin_arguments(Vec::new()),
            Some(requested_outputs),
            None,
        ))
        .unwrap()
        .unwrap();
        assert_eq!(
            out,
            runmat_value::ValueSequence::comma_separated(
                (0..requested_outputs)
                    .map(|index| Value::Num(index as f64))
                    .collect(),
            )
            .unwrap()
        );
    }
}

#[test]
fn registered_static_observation_and_handles_keep_exact_method_binding() {
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    let _scope = runtime.enter();
    let class = runmat_types::ClassIdentity::from(unique_class_name("bound_static"));
    let method = runmat_types::MethodName::from("build");
    let origin = runmat_execution::FunctionBindingOrigin {
        program: runmat_execution::Digest::sha256("bound static method fixture"),
        function: runmat_types::ProgramFunctionId(42),
    };
    let binding = runmat_value::BoundFunctionBinding {
        function: 142,
        authority: runmat_value::BoundFunctionAuthority::Portable { origin },
    };
    let instance_method = runmat_types::MethodName::from("advance");
    let instance_binding = runmat_value::BoundFunctionBinding {
        function: 143,
        authority: runmat_value::BoundFunctionAuthority::Portable {
            origin: runmat_execution::FunctionBindingOrigin {
                program: origin.program,
                function: runmat_types::ProgramFunctionId(43),
            },
        },
    };
    let declaration = crate::class_registry::RuntimeMethod {
        display: None,
        name: method.clone(),
        is_static: true,
        is_abstract: false,
        is_sealed: false,
        access: MemberAccess::Public,
        function_name: "unpublished_method_body".into(),
        implicit_class_argument: None,
        role: runmat_types::ClassMethodRole::Ordinary,
    };
    let catalog =
        crate::user_functions::install_source_function_catalog(Some(std::sync::Arc::new(vec![
            crate::user_functions::SourceFunctionInfo {
                source_text: None,
                source_id: runmat_types::SourceId(1),
                name: "unpublished_method_body".into(),
                function: binding.function,
                role: runmat_types::FunctionSourceRole::Method,
                binding_origin: Some(origin),
                source_file: None,
                definition_owners: None,
            },
            crate::user_functions::SourceFunctionInfo {
                source_text: None,
                source_id: runmat_types::SourceId(1),
                name: "unpublished_instance_body".into(),
                function: instance_binding.function,
                role: runmat_types::FunctionSourceRole::Method,
                binding_origin: instance_binding.authority.portable_origin(),
                source_file: None,
                definition_owners: None,
            },
        ])))
        .expect("install exact method source catalog");
    crate::class_registry::register_checked_classes(vec![
        crate::class_registry::CheckedClassRegistration {
            class: crate::class_registry::RuntimeClass {
                display: None,
                name: class.clone(),
                parent: None,
                properties: HashMap::new(),
                methods: HashMap::from([
                    (method.clone(), declaration),
                    (
                        instance_method.clone(),
                        crate::class_registry::RuntimeMethod {
                            display: None,
                            name: instance_method.clone(),
                            is_static: false,
                            is_abstract: false,
                            is_sealed: false,
                            access: MemberAccess::Public,
                            function_name: "unpublished_instance_body".into(),
                            implicit_class_argument: None,
                            role: runmat_types::ClassMethodRole::Ordinary,
                        },
                    ),
                ]),
                events: HashMap::new(),
            },
            method_bindings: HashMap::from([
                (method.clone(), binding.clone()),
                (instance_method, instance_binding.clone()),
            ]),
            is_sealed: false,
            is_abstract: false,
            enumerations: Vec::new(),
        },
    ])
    .expect("register exact static body");
    let qualified = format!("{class}.build");
    let resolved = super::observe_registered_static_method(&qualified)
        .expect("registered static method is executable by exact binding");
    assert!(matches!(
        resolved.target,
        super::RegisteredStaticMethodTarget::Bound(ref selected) if selected == &binding
    ));
    let Value::Closure(loaded) = crate::object::resolve::load_static_member(&class, "build", None)
        .expect("static member closure")
    else {
        panic!("static method must load a closure");
    };
    assert_eq!(loaded.binding.as_ref(), Some(&binding));
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let Value::Closure(handle) = crate::builtins::introspection::getmethod::dispatch_getmethod(
        Value::ClassRef(class.clone().into()),
        "build".into(),
    )
    .expect("getmethod closure") else {
        panic!("getmethod must return a closure");
    };
    assert_eq!(handle.binding.as_ref(), Some(&binding));
    let selected = super::selection::select_instance_method(
        "advance",
        crate::call::FunctionArgumentView::from_slice(&[Value::Object(
            runmat_value::ObjectInstance::new(class.clone()),
        )]),
    )
    .expect("registered instance selection")
    .expect("instance method declaration");
    assert!(matches!(
        selected.routes.as_slice(),
        [super::selection::InstanceMethodRoute::Bound(selected)]
            if selected == &instance_binding
    ));
    let declaration = crate::class_registry::get_class(&class).expect("registered declaration");
    let registration = |binding| crate::class_registry::CheckedClassRegistration {
        class: declaration.clone(),
        method_bindings: HashMap::from([(method.clone(), binding)]),
        is_sealed: false,
        is_abstract: false,
        enumerations: Vec::new(),
    };
    let generation = crate::class_registry::class_registry_generation();
    for forged in [
        runmat_value::BoundFunctionBinding::portable(42, origin),
        runmat_value::BoundFunctionBinding::portable(
            binding.function,
            runmat_execution::FunctionBindingOrigin {
                program: runmat_execution::Digest::sha256("foreign method program"),
                function: origin.function,
            },
        ),
    ] {
        let error = crate::class_registry::register_checked_classes(vec![registration(forged)])
            .expect_err("matching name or portable ordinal is not method authority");
        assert_eq!(error.identifier(), Some("RunMat:ClassMethodBinding"));
        assert_eq!(
            crate::class_registry::class_registry_generation(),
            generation
        );
    }
    drop(catalog);
    let error = crate::class_registry::register_checked_classes(vec![registration(binding)])
        .expect_err("a portable method binding requires its original source issuance");
    assert_eq!(error.identifier(), Some("RunMat:ClassMethodBinding"));
    assert_eq!(
        crate::class_registry::class_registry_generation(),
        generation
    );
}

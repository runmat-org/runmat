use super::*;

async fn feval_builtin(
    f: Value,
    rest: Vec<Value>,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    let rest = crate::execution::RootedValues::new(rest)
        .map_err(|error| error.into_runtime_error())?
        .into();
    crate::builtins::introspection::feval::feval_builtin_registered(None, None, f, rest)
        .await
        .and_then(|result| {
            result.try_map_owned(
                |sequence| {
                    Ok(crate::call::arguments::project_legacy_builtin_value_abi(
                        sequence,
                    ))
                },
                |error| error.into_runtime_error(),
            )
        })
}
use crate::builtins::introspection::test_methods::*;
use futures::executor::block_on;
use runmat_value::{HandleRef, IntegerStorage, Tensor};
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicU64, AtomicUsize, Ordering},
    Arc, Mutex,
};

static TEST_CLASS_COUNTER: AtomicU64 = AtomicU64::new(0);
static LISTENER_TEST_LOCK: Mutex<()> = Mutex::new(());

fn unique_class_name(prefix: &str) -> String {
    let id = TEST_CLASS_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{}_{}", prefix, id)
}

fn standard_subscript(kind: &str, payload: Value) -> Value {
    crate::object::indexing::standard_substruct_fixture_from_parts(kind, payload)
        .expect("valid standard substruct fixture")
}

fn listener_gc_test(test: impl FnOnce()) {
    let _guard = LISTENER_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    reset_event_registry_for_test();
    register_event_target_test_class();
    test();
    reset_event_registry_for_test();
}

fn register_event_target_test_class() {
    let events = ["Changed", "ChangedSoundness"]
        .into_iter()
        .map(|name| {
            let event = runmat_types::EventDeclaration {
                name: name.into(),
                attributes: Default::default(),
                declared_attributes: Vec::new(),
                span: Default::default(),
            };
            (event.name.clone(), event)
        })
        .collect();
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        name: "EventTarget".into(),
        parent: Some(runmat_types::standard::HANDLE.owned()),
        properties: Default::default(),
        methods: Default::default(),
        events,
    });
}

#[test]
fn descriptor_migration_covers_lib_runtime_builtins() {
    let cases = [
        ("deal", "[varargout] = deal(varargin)"),
        ("rethrow", "rethrow(err)"),
        ("call_method", "[out] = call_method(base, method, varargin)"),
        (
            "new_handle_object",
            "handle = new_handle_object(class_name)",
        ),
        (
            "addlistener",
            "listener = addlistener(target, event_name, callback)",
        ),
        ("notify", "status = notify(target, event_name, varargin)"),
        ("get.p", "value = get.p(obj)"),
        ("set.p", "obj = set.p(obj, value)"),
        ("make_anon", "handle_text = make_anon(params, body)"),
        ("classref", "ref = classref(class_name)"),
        (
            "__register_test_classes",
            "status = __register_test_classes()",
        ),
        ("Point.move", "obj = Point.move(obj, dx, dy)"),
        ("Circle.area", "area = Circle.area(obj)"),
        ("Ctor.Ctor", "obj = Ctor.Ctor(x)"),
        ("PkgF.foo", "value = PkgF.foo()"),
        ("OverIdx.plus", "out = OverIdx.plus(obj, rhs)"),
        ("OverIdx.subsref", "out = OverIdx.subsref(obj, S)"),
        ("feval", "[varargout] = feval(f, varargin)"),
        ("str2func", "fh = str2func(name)"),
        ("func2str", "name = func2str(fh)"),
        ("functions", "info = functions(fh)"),
        ("inputname", "name = inputname(argNumber)"),
        ("localfunctions", "handles = localfunctions()"),
        ("narginchk", "narginchk(minArgs, maxArgs)"),
        ("nargoutchk", "nargoutchk(minArgs, maxArgs)"),
        ("mfilename", "name = mfilename()"),
        ("getmethod", "fh = getmethod(obj_or_class, name)"),
    ];

    for (name, label) in cases {
        let descriptor = runmat_builtins::builtin_catalog_entry_by_name(name)
            .map(|entry| entry.descriptor)
            .or_else(|| {
                runmat_builtins::builtin_function_by_name(name)
                    .and_then(|builtin| builtin.descriptor)
            })
            .unwrap_or_else(|| panic!("descriptor missing for {name}"));
        assert!(
            descriptor.signatures.iter().any(|sig| sig.label == label),
            "missing signature {label} for {name}"
        );
    }
}

#[test]
fn non_object_handle_targets_are_invalid() {
    let target = runmat_gc::gc_allocate(Value::Num(1.0)).expect("gc allocate target");
    let handle = HandleRef {
        class_name: "MalformedHandle".into(),
        target,
        valid: true,
    };

    assert!(!is_handle_valid(&handle));
}

#[test]
fn handle_validity_requires_exact_target_class_and_retains_derived_receivers() {
    let child: runmat_types::ClassIdentity = "HandleValidityDerivedSourceTest".into();
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        name: child.clone(),
        parent: Some(runmat_types::standard::HANDLE.owned()),
        properties: Default::default(),
        methods: Default::default(),
        events: Default::default(),
    });
    let target = runmat_gc::gc_allocate(Value::Object(runmat_value::ObjectInstance::new(
        child.clone(),
    )))
    .expect("derived target");
    let derived = HandleRef {
        class_name: child.into(),
        target,
        valid: true,
    };
    assert!(is_handle_valid(&derived));
    let mismatched_alias = HandleRef {
        class_name: runmat_types::standard::HANDLE.owned().into(),
        target,
        valid: true,
    };
    assert!(!is_handle_valid(&mismatched_alias));
    assert!(set_handle_valid(&derived, false));
    assert!(!is_handle_valid(&derived));
}

#[test]
fn feval_closure_uses_semantic_function_identity() {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let _entry = runtime.enter();
    let binding = crate::user_functions::test_support::exact_local_binding(&runtime, 42);
    let _bound = crate::user_functions::test_support::install_bound_forwarder(binding.clone());
    let _guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 42);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(2.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(7.0))
            })
        },
    )))
    .expect("call-port scope");
    let closure = Value::Closure(runmat_value::Closure::from_data(
        runmat_value::ClosureData {
            lexical_environment: None,
            function_name: "function_target".into(),
            binding: Some(binding),
            source_role: runmat_types::FunctionSourceRole::Unknown,
            source_file: None,
            captures: Vec::new().into(),
        },
    ));

    let result = block_on(feval_builtin(closure, vec![Value::Num(2.0)]))
        .expect("semantic closure feval succeeds");
    assert_eq!(result, Value::Num(7.0));
}

#[test]
fn feval_semantic_function_handle_uses_semantic_identity() {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let _entry = runtime.enter();
    let binding = crate::user_functions::test_support::exact_local_binding(&runtime, 43);
    let _bound = crate::user_functions::test_support::install_bound_forwarder(binding.clone());
    let _guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 43);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(3.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(9.0))
            })
        },
    )))
    .expect("call-port scope");
    let handle = crate::user_functions::test_support::exact_local_value("function_target", binding);

    let result = block_on(feval_builtin(handle, vec![Value::Num(3.0)]))
        .expect("semantic function handle feval succeeds");
    assert_eq!(result, Value::Num(9.0));
}

#[test]
fn feval_semantic_function_handle_errors_when_semantic_invoker_unavailable() {
    let _guard = crate::user_functions::clear_semantic_function_invoker().expect("call-port scope");
    let handle = Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
        runmat_value::BoundFunctionHandleData {
            name: "function_target".into(),
            function: 9043,
            authority: runmat_value::BoundFunctionAuthority::unavailable(9043),
            source_role: runmat_types::FunctionSourceRole::Unknown,
            source_file: None,
        },
    ));

    let err = block_on(feval_builtin(handle, vec![Value::Num(3.0)])).expect_err(
        "semantic function handle should not fall back to name-based dispatch when unavailable",
    );
    assert_eq!(err.identifier(), Some("RunMat:UndefinedSemanticFunction"));
    assert!(
        err.message()
            .contains("'function_target' could not invoke semantic function 9043"),
        "unexpected error: {err:?}"
    );
}

#[test]
fn feval_name_only_handle_uses_semantic_resolver() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "resolved_target").then_some(45)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 45);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(4.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(11.0))
            })
        },
    )))
    .expect("call-port scope");

    let result = block_on(feval_builtin(
        Value::FunctionHandle("resolved_target".into()),
        vec![Value::Num(4.0)],
    ))
    .expect("resolved name-only handle feval succeeds");
    assert_eq!(result, Value::Num(11.0));
}

#[test]
fn feval_method_function_handle_uses_semantic_resolver() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "resolved_method").then_some(5045)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 5045);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(4.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(15.0))
            })
        },
    )))
    .expect("call-port scope");

    let result = block_on(feval_builtin(
        Value::MethodFunctionHandle("resolved_method".into()),
        vec![Value::Num(4.0)],
    ))
    .expect("resolved method handle feval succeeds");
    assert_eq!(result, Value::Num(15.0));
}

#[test]
fn feval_method_function_handle_does_not_fallback_to_builtin_name() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(None).expect("call-port scope");
    let err = block_on(feval_builtin(
        Value::MethodFunctionHandle("sqrt".into()),
        vec![Value::Num(9.0)],
    ))
    .expect_err("method function handle should not fallback to builtin name dispatch");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn feval_name_only_closure_uses_semantic_resolver() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "resolved_target").then_some(145)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 145);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(9.0), Value::Num(4.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(13.0))
            })
        },
    )))
    .expect("call-port scope");

    let closure = Value::Closure(runmat_value::Closure::from_data(
        runmat_value::ClosureData {
            lexical_environment: None,
            function_name: "resolved_target".into(),
            binding: None,
            source_role: runmat_types::FunctionSourceRole::Unknown,
            source_file: None,
            captures: vec![Value::Num(9.0)].into(),
        },
    ));

    let result = block_on(feval_builtin(closure, vec![Value::Num(4.0)]))
        .expect("resolved name-only closure feval succeeds");
    assert_eq!(result, Value::Num(13.0));
}

#[test]
fn feval_name_only_closure_falls_back_when_semantic_invoker_unavailable() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "sin").then_some(245)
        })))
        .expect("call-port scope");
    let _invoker_guard =
        crate::user_functions::clear_semantic_function_invoker().expect("call-port scope");

    let closure = Value::Closure(runmat_value::Closure::from_data(
        runmat_value::ClosureData {
            lexical_environment: None,
            function_name: "sin".into(),
            binding: None,
            source_role: runmat_types::FunctionSourceRole::Unknown,
            source_file: None,
            captures: Vec::new().into(),
        },
    ));

    let result =
        block_on(feval_builtin(closure, vec![Value::Num(0.0)])).expect("sin fallback works");
    assert_eq!(result, Value::Num(0.0));
}

#[test]
fn feval_external_function_handle_errors_when_unresolved() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(None).expect("call-port scope");
    let err = block_on(feval_builtin(
        Value::ExternalFunctionHandle("missing.external".into()),
        vec![Value::Num(1.0)],
    ))
    .expect_err("external function handle should error when unresolved");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
    assert!(
        err.message().contains("missing.external"),
        "unexpected error: {err:?}"
    );
}

#[test]
fn feval_single_segment_external_function_handle_uses_runtime_name_resolution() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "resolved_target").then_some(4501)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 4501);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(4.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(12.0))
            })
        },
    )))
    .expect("call-port scope");

    let result = block_on(feval_builtin(
        Value::ExternalFunctionHandle("resolved_target".into()),
        vec![Value::Num(4.0)],
    ))
    .expect("single-segment external function handle should use runtime-name resolution");
    assert_eq!(result, Value::Num(12.0));
}

#[test]
fn feval_accepts_documented_plain_string_function_name() {
    let value = block_on(feval_builtin(
        Value::CharArray(runmat_value::CharArray::new_row("sin")),
        vec![Value::Num(0.0)],
    ))
    .expect("plain string function name should resolve");
    assert_eq!(value, Value::Num(0.0));
}

#[test]
fn feval_accepts_documented_plain_char_function_name() {
    let value = block_on(feval_builtin(
        Value::CharArray(runmat_value::CharArray::new_row("sin")),
        vec![Value::Num(0.0)],
    ))
    .expect("plain character-vector function name should resolve");
    assert_eq!(value, Value::Num(0.0));
}

#[test]
fn feval_forwards_all_integer_classes_without_conversion() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "integer_identity").then_some(654_321)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 654_321);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args.len(), 1);
            let output = args[0].clone();
            Box::pin(async move {
                crate::user_functions::test_support::rooted_single_value_sequence(output)
            })
        },
    )))
    .expect("call-port scope");

    let storages = [
        IntegerStorage::I8(vec![i8::MIN, i8::MAX]),
        IntegerStorage::I16(vec![i16::MIN, i16::MAX]),
        IntegerStorage::I32(vec![i32::MIN, i32::MAX]),
        IntegerStorage::I64(vec![i64::MIN, i64::MAX]),
        IntegerStorage::U8(vec![0, u8::MAX]),
        IntegerStorage::U16(vec![0, u16::MAX]),
        IntegerStorage::U32(vec![0, u32::MAX]),
        IntegerStorage::U64(vec![0, u64::MAX]),
    ];

    for storage in storages {
        let input = Value::Tensor(
            Tensor::new_integer(storage, vec![1, 2]).expect("integer forwarding input"),
        );
        let output = block_on(feval_builtin(
            Value::CharArray(runmat_value::CharArray::new_row("integer_identity")),
            vec![input.clone()],
        ))
        .expect("integer argument should be forwarded unchanged");
        assert_eq!(output, input);
    }
}

#[test]
fn feval_rejects_non_row_char_handle_with_identifier() {
    let chars = runmat_value::CharArray::from_unicode_scalars(vec!['@', 's'], 2, 1)
        .expect("char array construction should succeed");
    let err = block_on(feval_builtin(
        Value::CharArray(chars),
        vec![Value::Num(0.0)],
    ))
    .expect_err("feval non-row char handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:FevalHandleShapeInvalid"));
}

#[test]
fn feval_rejects_empty_at_string_handle_with_identifier() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let err = block_on(feval_builtin(
        Value::String("@".to_string().into()),
        vec![Value::Num(0.0)],
    ))
    .expect_err("feval empty @string handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:FevalHandleNameInvalid"));
}

#[test]
fn feval_strict_mode_rejects_at_prefixed_text_before_dispatch() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let err = block_on(feval_builtin(
        Value::String("@sin".to_string().into()),
        vec![Value::Num(0.0)],
    ))
    .expect_err("@-prefixed text target should require RunMat mode");
    assert_eq!(
        err.identifier(),
        Some("RunMat:compatibility:FevalAtPrefixedTextTargetExtension")
    );
}

#[test]
fn feval_rejects_empty_function_handle_value_with_identifier() {
    let err = block_on(feval_builtin(
        Value::FunctionHandle(String::new().into()),
        vec![Value::Num(0.0)],
    ))
    .expect_err("feval empty function-handle value should fail");
    assert_eq!(err.identifier(), Some("RunMat:FevalHandleNameInvalid"));
}

#[test]
fn feval_trims_text_handle_name_for_resolution() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "resolved_target").then_some(9876)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 9876);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(4.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(12.0))
            })
        },
    )))
    .expect("call-port scope");

    let value = block_on(feval_builtin(
        Value::String("@ resolved_target ".to_string().into()),
        vec![Value::Num(4.0)],
    ))
    .expect("trimmed text handle should resolve");
    assert_eq!(value, Value::Num(12.0));
}

#[test]
fn str2func_returns_semantic_handle_when_resolver_can_resolve() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "resolved_target").then_some(145)
        })))
        .expect("call-port scope");
    let value = crate::builtins::introspection::function_handle_text::dispatch_str2func(
        Value::String("resolved_target".to_string().into()),
    )
    .expect("str2func should succeed");
    assert_eq!(
        value,
        Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
            runmat_value::BoundFunctionHandleData {
                name: "resolved_target".into(),
                function: 145,
                authority: runmat_value::BoundFunctionAuthority::unavailable(145),
                source_role: runmat_types::FunctionSourceRole::Unknown,
                source_file: None,
            }
        ))
    );
}

#[test]
fn str2func_returns_dynamic_handle_when_resolver_cannot_resolve() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(None).expect("call-port scope");
    let value = crate::builtins::introspection::function_handle_text::dispatch_str2func(
        Value::String("@missing_target".to_string().into()),
    )
    .expect("str2func should succeed");
    assert_eq!(value, Value::FunctionHandle("missing_target".into()));
}

#[test]
fn str2func_returns_external_handle_for_qualified_name() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(None).expect("call-port scope");
    let value = crate::builtins::introspection::function_handle_text::dispatch_str2func(
        Value::CharArray(runmat_value::CharArray::new_row("Point.origin")),
    )
    .expect("str2func should succeed");
    assert_eq!(value, Value::ExternalFunctionHandle("Point.origin".into()));
}

#[test]
fn str2func_malformed_qualified_name_returns_dynamic_handle() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(None).expect("call-port scope");
    let value = crate::builtins::introspection::function_handle_text::dispatch_str2func(
        Value::String("Point..origin".to_string().into()),
    )
    .expect("str2func should succeed");
    assert_eq!(value, Value::FunctionHandle("Point..origin".into()));
}

#[test]
fn func2str_rejects_non_handle_with_identifier() {
    let err =
        crate::builtins::introspection::function_handle_text::dispatch_func2str(Value::Num(1.0))
            .expect_err("func2str non-handle input should fail");
    assert_eq!(err.identifier(), Some("RunMat:Func2StrHandleTypeInvalid"));
}

#[test]
fn str2func_rejects_empty_name_with_identifier() {
    let err = crate::builtins::introspection::function_handle_text::dispatch_str2func(
        Value::String("   ".to_string().into()),
    )
    .expect_err("empty function name should fail");
    assert_eq!(err.identifier(), Some("RunMat:Str2FuncNameInvalid"));
}

#[test]
fn str2func_rejects_empty_char_vector_as_an_empty_name() {
    let chars = runmat_value::CharArray::from_unicode_scalars(Vec::new(), 0, 0)
        .expect("empty char array construction should succeed");
    let err = crate::builtins::introspection::function_handle_text::dispatch_str2func(
        Value::CharArray(chars),
    )
    .expect_err("'' function name should fail");
    assert_eq!(err.identifier(), Some("RunMat:Str2FuncNameInvalid"));
}

#[test]
fn str2func_rejects_non_row_char_name_with_identifier() {
    let chars = runmat_value::CharArray::from_unicode_scalars(vec!['a', 'b'], 2, 1)
        .expect("char array construction should succeed");
    let err = crate::builtins::introspection::function_handle_text::dispatch_str2func(
        Value::CharArray(chars),
    )
    .expect_err("non-row char-array function name should fail");
    assert_eq!(err.identifier(), Some("RunMat:Str2FuncNameShapeInvalid"));
}

#[test]
fn str2func_rejects_non_text_name_with_identifier() {
    let err =
        crate::builtins::introspection::function_handle_text::dispatch_str2func(Value::Num(1.0))
            .expect_err("non-text function name should fail");
    assert_eq!(err.identifier(), Some("RunMat:Str2FuncNameTypeInvalid"));
}

#[test]
fn str2func_accepts_scalar_string_array_name() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(None).expect("call-port scope");
    let value = crate::builtins::introspection::function_handle_text::dispatch_str2func(
        Value::StringArray(
            runmat_value::StringArray::new(vec!["@missing_target".to_string()], vec![1, 1])
                .expect("string array construction should succeed"),
        ),
    )
    .expect("scalar string-array function name should succeed");
    assert_eq!(value, Value::FunctionHandle("missing_target".into()));
}

#[test]
fn str2func_rejects_nonscalar_string_array_name_with_identifier() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(None).expect("call-port scope");
    let value = Value::StringArray(
        runmat_value::StringArray::new(vec!["@a".to_string(), "@b".to_string()], vec![1, 2])
            .expect("string array construction should succeed"),
    );
    let err = crate::builtins::introspection::function_handle_text::dispatch_str2func(value)
        .expect_err("nonscalar string-array function name must fail");
    assert_eq!(err.identifier(), Some("RunMat:Str2FuncNameShapeInvalid"));
}

#[test]
fn str2func_scalar_string_array_prefers_semantic_handle_when_resolved() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "resolved_target").then_some(445)
        })))
        .expect("call-port scope");
    let value = crate::builtins::introspection::function_handle_text::dispatch_str2func(
        Value::StringArray(
            runmat_value::StringArray::new(vec!["@resolved_target".to_string()], vec![1, 1])
                .expect("string array construction should succeed"),
        ),
    )
    .expect("scalar string-array function name should resolve semantically");
    assert_eq!(
        value,
        Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
            runmat_value::BoundFunctionHandleData {
                name: "resolved_target".into(),
                function: 445,
                authority: runmat_value::BoundFunctionAuthority::unavailable(445),
                source_role: runmat_types::FunctionSourceRole::Unknown,
                source_file: None,
            }
        ))
    );
}

#[test]
fn str2func_scalar_string_array_returns_external_handle_for_qualified_name() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(None).expect("call-port scope");
    let value = crate::builtins::introspection::function_handle_text::dispatch_str2func(
        Value::StringArray(
            runmat_value::StringArray::new(vec!["Point.origin".to_string()], vec![1, 1])
                .expect("string array construction should succeed"),
        ),
    )
    .expect("scalar string-array qualified name should succeed");
    assert_eq!(value, Value::ExternalFunctionHandle("Point.origin".into()));
}

#[test]
fn str2func_scalar_string_array_malformed_qualified_name_returns_dynamic_handle() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(None).expect("call-port scope");
    let value = crate::builtins::introspection::function_handle_text::dispatch_str2func(
        Value::StringArray(
            runmat_value::StringArray::new(vec!["Point..origin".to_string()], vec![1, 1])
                .expect("string array construction should succeed"),
        ),
    )
    .expect("scalar string-array malformed qualified name should succeed");
    assert_eq!(value, Value::FunctionHandle("Point..origin".into()));
}

#[test]
fn str2func_scalar_string_array_rejects_empty_name_with_identifier() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(None).expect("call-port scope");
    let err = crate::builtins::introspection::function_handle_text::dispatch_str2func(
        Value::StringArray(
            runmat_value::StringArray::new(vec!["   ".to_string()], vec![1, 1])
                .expect("string array construction should succeed"),
        ),
    )
    .expect_err("scalar string-array empty function name should fail");
    assert_eq!(err.identifier(), Some("RunMat:Str2FuncNameInvalid"));
}

#[test]
fn str2func_scalar_string_array_qualified_name_prefers_semantic_handle_when_resolved() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "pkg.resolved_target").then_some(446)
        })))
        .expect("call-port scope");
    let value = crate::builtins::introspection::function_handle_text::dispatch_str2func(
        Value::StringArray(
            runmat_value::StringArray::new(vec!["@pkg.resolved_target".to_string()], vec![1, 1])
                .expect("string array construction should succeed"),
        ),
    )
    .expect("scalar string-array qualified function name should resolve semantically");
    assert_eq!(
        value,
        Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
            runmat_value::BoundFunctionHandleData {
                name: "pkg.resolved_target".into(),
                function: 446,
                authority: runmat_value::BoundFunctionAuthority::unavailable(446),
                source_role: runmat_types::FunctionSourceRole::Unknown,
                source_file: None,
            }
        ))
    );
}

#[test]
fn getmethod_classref_returns_typed_external_function_handle() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(None).expect("call-port scope");
    let value = crate::builtins::introspection::getmethod::dispatch_getmethod(
        Value::ClassRef("Point".into()),
        "origin".to_string(),
    )
    .expect("getmethod should resolve classref method handle");
    assert_eq!(value, Value::ExternalFunctionHandle("Point.origin".into()));
}

#[test]
fn getmethod_rejects_empty_method_name() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let err = crate::builtins::introspection::getmethod::dispatch_getmethod(
        Value::ClassRef("Point".into()),
        "   ".to_string(),
    )
    .expect_err("empty method name should be rejected");
    assert_eq!(err.identifier(), Some("RunMat:GetMethodNameInvalid"));
}

#[test]
fn getmethod_rejects_unsupported_receiver_with_identifier() {
    let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
    let err = crate::builtins::introspection::getmethod::dispatch_getmethod(
        Value::Num(1.0),
        "origin".to_string(),
    )
    .expect_err("unsupported receiver should be rejected");
    assert_eq!(
        err.identifier(),
        Some("RunMat:GetMethodReceiverUnsupported")
    );
}

#[test]
fn create_class_object_rejects_class_parent_cycles() {
    let class_a = unique_class_name("runtime_ctor_cycle_a");
    let class_b = unique_class_name("runtime_ctor_cycle_b");

    let mut props_a = HashMap::new();
    props_a.insert(
        "fromA".into(),
        crate::class_registry::RuntimeProperty {
            display: None,
            name: "fromA".into(),
            is_static: false,
            is_constant: false,
            is_dependent: false,
            get_access: MemberAccess::Public,
            set_access: MemberAccess::Public,
            default_value: Some(Value::Num(1.0)),
        },
    );
    let mut props_b = HashMap::new();
    props_b.insert(
        "fromB".into(),
        crate::class_registry::RuntimeProperty {
            display: None,
            name: "fromB".into(),
            is_static: false,
            is_constant: false,
            is_dependent: false,
            get_access: MemberAccess::Public,
            set_access: MemberAccess::Public,
            default_value: Some(Value::Num(2.0)),
        },
    );

    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: class_a.clone().into(),
        parent: Some(class_b.clone().into()),
        properties: props_a,
        methods: HashMap::new(),
    });
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: class_b.clone().into(),
        parent: Some(class_a.clone().into()),
        properties: props_b,
        methods: HashMap::new(),
    });

    for class in [class_a, class_b] {
        let error = block_on(create_class_object(class))
            .expect_err("cyclic ancestry cannot produce a partially initialized object");
        assert_eq!(error.identifier(), Some("RunMat:ObjectConstruction"));
        assert!(error.message().contains("cyclic"));
    }
}

#[test]
fn create_class_object_abstract_class_reports_stable_identifier() {
    let class_name = unique_class_name("runtime_ctor_abstract");
    crate::class_registry::register_class_with_modifiers(
        crate::class_registry::RuntimeClass {
            display: None,
            events: Default::default(),
            name: class_name.clone().into(),
            parent: None,
            properties: HashMap::new(),
            methods: HashMap::new(),
        },
        false,
        true,
    );

    let err = block_on(create_class_object(class_name))
        .expect_err("abstract class instantiation should fail");
    assert_eq!(err.identifier(), Some("RunMat:AbstractMethodMissing"));
    assert!(err.message().contains("Cannot instantiate abstract class"));
}

#[test]
fn callable_identity_for_malformed_handle_name_stays_dynamic() {
    let (identity, fallback_policy) = callable_identity_for_handle_name("pkg..remote_inc");
    assert!(matches!(
        identity,
        runmat_types::CallableIdentity::DynamicName(runmat_types::SymbolName(name))
            if name == "pkg..remote_inc"
    ));
    assert_eq!(
        fallback_policy,
        runmat_types::CallableFallbackPolicy::RuntimeNameResolution
    );
}

#[test]
fn unresolved_callable_without_display_name_reports_typed_identity() {
    let err = block_on(dispatch_callable_with_policy(
        runmat_types::CallableIdentity::AnonymousFunction(runmat_types::FunctionId(77)),
        runmat_types::CallableFallbackPolicy::RuntimeNameResolution,
        vec![],
        1,
    ))
    .expect_err("anonymous callable identity should fail unresolved");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
    assert!(
        err.message().contains("AnonymousFunction(FunctionId(77))"),
        "unexpected error: {err:?}"
    );
}

#[test]
fn unresolved_malformed_external_callable_reports_typed_identity() {
    let err = block_on(dispatch_callable_with_policy(
        runmat_types::CallableIdentity::ExternalName(runmat_types::QualifiedName(vec![
            runmat_types::SymbolName("pkg".to_string()),
            runmat_types::SymbolName("".to_string()),
            runmat_types::SymbolName("remote".to_string()),
        ])),
        runmat_types::CallableFallbackPolicy::ExternalBoundary,
        vec![],
        1,
    ))
    .expect_err("malformed external callable identity should fail unresolved");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
    assert!(
            err.message()
                .contains("ExternalName(QualifiedName([SymbolName(\"pkg\"), SymbolName(\"\"), SymbolName(\"remote\")]))"),
            "unexpected error: {err:?}"
        );
}

#[test]
fn unresolved_method_callable_reports_typed_identity() {
    let err = block_on(dispatch_callable_with_policy(
        runmat_types::CallableIdentity::Method(runmat_types::MethodId(
            "missing_method".to_string(),
        )),
        runmat_types::CallableFallbackPolicy::RuntimeNameResolution,
        vec![],
        1,
    ))
    .expect_err("method callable identity should fail unresolved");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
    assert!(
        err.message()
            .contains("Method(MethodId(\"missing_method\"))"),
        "unexpected error: {err:?}"
    );
    assert!(
        err.message()
            .contains("Undefined function 'missing_method'"),
        "method diagnostic should retain its readable name alongside its typed identity: {err:?}"
    );
}

#[test]
fn feval_qualified_at_handle_errors_as_unresolved_external() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(None).expect("call-port scope");
    let err = block_on(feval_builtin(
        Value::String("@missing.external".to_string().into()),
        vec![Value::Num(1.0)],
    ))
    .expect_err("qualified @handle should error when unresolved");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
    assert!(
        err.message().contains("missing.external"),
        "unexpected error: {err:?}"
    );
}

#[test]
fn func2str_extracts_name_from_function_handles() {
    assert_eq!(
        crate::builtins::introspection::function_handle_text::dispatch_func2str(
            Value::FunctionHandle("sin".into())
        )
        .expect("func2str"),
        Value::CharArray(runmat_value::CharArray::new_row("sin"))
    );
    assert_eq!(
        crate::builtins::introspection::function_handle_text::dispatch_func2str(
            Value::ExternalFunctionHandle("Point.origin".into())
        )
        .expect("func2str"),
        Value::CharArray(runmat_value::CharArray::new_row("Point.origin"))
    );
    assert_eq!(
        crate::builtins::introspection::function_handle_text::dispatch_func2str(
            Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
                runmat_value::BoundFunctionHandleData {
                    name: "local_fn".into(),
                    function: 44,
                    authority: runmat_value::BoundFunctionAuthority::unavailable(44),
                    source_role: runmat_types::FunctionSourceRole::Unknown,
                    source_file: None,
                }
            ))
        )
        .expect("func2str"),
        Value::CharArray(runmat_value::CharArray::new_row("local_fn"))
    );
    assert_eq!(
        crate::builtins::introspection::function_handle_text::dispatch_func2str(Value::Closure(
            runmat_value::Closure::from_data(runmat_value::ClosureData {
                lexical_environment: None,
                function_name: "captured_fn".into(),
                binding: None,
                source_role: runmat_types::FunctionSourceRole::Unknown,
                source_file: None,
                captures: Vec::new().into(),
            })
        ))
        .expect("func2str"),
        Value::CharArray(runmat_value::CharArray::new_row("captured_fn"))
    );
}

#[test]
fn none_policy_does_not_use_semantic_resolver() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "resolved_target").then_some(45)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 45);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(4.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(11.0))
            })
        },
    )))
    .expect("call-port scope");

    let request = crate::user_functions::CallableRequest::resolved(
        runmat_types::CallableIdentity::DynamicName(runmat_types::SymbolName(
            "resolved_target".to_string(),
        )),
        runmat_types::CallableFallbackPolicy::None,
        vec![Value::Num(4.0)],
        1,
    );

    let result = block_on(crate::user_functions::try_call_semantic_descriptor(request));
    assert!(result.is_none());
}

#[test]
fn runtime_name_resolution_policy_uses_semantic_resolver() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "resolved_target").then_some(45)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 45);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(4.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(11.0))
            })
        },
    )))
    .expect("call-port scope");

    let request = crate::user_functions::CallableRequest::resolved(
        runmat_types::CallableIdentity::DynamicName(runmat_types::SymbolName(
            "resolved_target".to_string(),
        )),
        runmat_types::CallableFallbackPolicy::RuntimeNameResolution,
        vec![Value::Num(4.0)],
        1,
    );

    let result = block_on(crate::user_functions::try_call_semantic_descriptor(request))
        .expect("runtime resolution should attempt semantic resolver")
        .expect("semantic invoker should succeed");
    assert_eq!(result.as_slice(), &[Value::Num(11.0)]);
}

#[test]
fn object_dispatch_policy_does_not_use_semantic_resolver() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "resolved_target").then_some(45)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 45);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(4.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(11.0))
            })
        },
    )))
    .expect("call-port scope");

    let request = crate::user_functions::CallableRequest::resolved(
        runmat_types::CallableIdentity::DynamicName(runmat_types::SymbolName(
            "resolved_target".to_string(),
        )),
        runmat_types::CallableFallbackPolicy::ObjectDispatch,
        vec![Value::Num(4.0)],
        1,
    );

    let result = block_on(crate::user_functions::try_call_semantic_descriptor(request));
    assert!(result.is_none());
}

#[test]
fn external_name_runtime_name_resolution_policy_does_not_use_semantic_resolver() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "resolved_target").then_some(45)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 45);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(4.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(11.0))
            })
        },
    )))
    .expect("call-port scope");

    let request = crate::user_functions::CallableRequest::resolved(
        runmat_types::CallableIdentity::ExternalName(runmat_types::QualifiedName(vec![
            runmat_types::SymbolName("resolved_target".to_string()),
        ])),
        runmat_types::CallableFallbackPolicy::RuntimeNameResolution,
        vec![Value::Num(4.0)],
        1,
    );

    let result = block_on(crate::user_functions::try_call_semantic_descriptor(request));
    assert!(result.is_none());
}

#[test]
fn external_boundary_policy_uses_semantic_resolver() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "pkg.resolved_target").then_some(45)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 45);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(4.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(11.0))
            })
        },
    )))
    .expect("call-port scope");

    let request = crate::user_functions::CallableRequest::resolved(
        runmat_types::CallableIdentity::ExternalName(runmat_types::QualifiedName(vec![
            runmat_types::SymbolName("pkg".to_string()),
            runmat_types::SymbolName("resolved_target".to_string()),
        ])),
        runmat_types::CallableFallbackPolicy::ExternalBoundary,
        vec![Value::Num(4.0)],
        1,
    );

    let result = block_on(crate::user_functions::try_call_semantic_descriptor(request))
        .expect("external boundary policy should attempt semantic resolver")
        .expect("semantic invoker should succeed");
    assert_eq!(result.as_slice(), &[Value::Num(11.0)]);
}

#[test]
fn external_boundary_policy_malformed_external_identity_does_not_use_semantic_resolver() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "pkg..resolved_target").then_some(45)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 45);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(4.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(11.0))
            })
        },
    )))
    .expect("call-port scope");

    let request = crate::user_functions::CallableRequest::resolved(
        runmat_types::CallableIdentity::ExternalName(runmat_types::QualifiedName(vec![
            runmat_types::SymbolName("pkg..resolved_target".to_string()),
        ])),
        runmat_types::CallableFallbackPolicy::ExternalBoundary,
        vec![Value::Num(4.0)],
        1,
    );

    let result = block_on(crate::user_functions::try_call_semantic_descriptor(request));
    assert!(result.is_none());
}

#[test]
fn runtime_name_resolution_policy_uses_semantic_resolver_after_object_probe() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "resolved_target").then_some(45)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 45);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(4.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(11.0))
            })
        },
    )))
    .expect("call-port scope");

    let request = crate::user_functions::CallableRequest::resolved(
        runmat_types::CallableIdentity::DynamicName(runmat_types::SymbolName(
            "resolved_target".to_string(),
        )),
        runmat_types::CallableFallbackPolicy::RuntimeNameResolution,
        vec![Value::Num(4.0)],
        1,
    );

    let result = block_on(crate::user_functions::try_call_semantic_descriptor(request))
        .expect("post-object-probe runtime-name policy should attempt semantic resolver")
        .expect("semantic invoker should succeed");
    assert_eq!(result.as_slice(), &[Value::Num(11.0)]);
}

#[test]
fn method_identity_runtime_name_resolution_policy_uses_semantic_resolver() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "resolved_target").then_some(45)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 45);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(4.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(11.0))
            })
        },
    )))
    .expect("call-port scope");

    let request = crate::user_functions::CallableRequest::resolved(
        runmat_types::CallableIdentity::Method(runmat_types::MethodId(
            "resolved_target".to_string(),
        )),
        runmat_types::CallableFallbackPolicy::RuntimeNameResolution,
        vec![Value::Num(4.0)],
        1,
    );

    let result = block_on(crate::user_functions::try_call_semantic_descriptor(request))
        .expect("method runtime-name policy should attempt semantic resolver")
        .expect("semantic invoker should succeed");
    assert_eq!(result.as_slice(), &[Value::Num(11.0)]);
}

#[test]
fn imported_identity_runtime_name_resolution_policy_uses_semantic_resolver() {
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "Point.origin").then_some(45)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 45);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(4.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(11.0))
            })
        },
    )))
    .expect("call-port scope");

    let request = crate::user_functions::CallableRequest::resolved(
        runmat_types::CallableIdentity::Imported(runmat_types::DefPath {
            package: runmat_types::PackageName("Point".to_string()),
            module: runmat_types::QualifiedName(vec![
                runmat_types::SymbolName("Point".to_string()),
                runmat_types::SymbolName("origin".to_string()),
            ]),
            item: vec![runmat_types::DefPathSegment::Function(
                runmat_types::SymbolName("origin".to_string()),
            )],
        }),
        runmat_types::CallableFallbackPolicy::RuntimeNameResolution,
        vec![Value::Num(4.0)],
        1,
    );

    let result = block_on(crate::user_functions::try_call_semantic_descriptor(request))
        .expect("imported runtime-name policy should attempt semantic resolver")
        .expect("semantic invoker should succeed");
    assert_eq!(result.as_slice(), &[Value::Num(11.0)]);
}

#[test]
fn imported_identity_runtime_name_resolution_policy_rejects_malformed_path_without_semantic_probe()
{
    let resolver_calls = Arc::new(AtomicUsize::new(0));
    let resolver_calls_for_closure = Arc::clone(&resolver_calls);
    let _resolver_guard =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(move |_| {
            resolver_calls_for_closure.fetch_add(1, Ordering::Relaxed);
            Some(45)
        })))
        .expect("call-port scope");
    let _invoker_guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 45);
            assert_eq!(requested_outputs, 1);
            assert_eq!(args, &[Value::Num(4.0)]);
            Box::pin(async {
                crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(11.0))
            })
        },
    )))
    .expect("call-port scope");

    let request = crate::user_functions::CallableRequest::resolved(
        runmat_types::CallableIdentity::Imported(runmat_types::DefPath {
            package: runmat_types::PackageName("Point".to_string()),
            module: runmat_types::QualifiedName(vec![
                runmat_types::SymbolName("Point".to_string()),
                runmat_types::SymbolName("origin".to_string()),
            ]),
            item: vec![runmat_types::DefPathSegment::Function(
                runmat_types::SymbolName("other".to_string()),
            )],
        }),
        runmat_types::CallableFallbackPolicy::RuntimeNameResolution,
        vec![Value::Num(4.0)],
        1,
    );

    let result = block_on(crate::user_functions::try_call_semantic_descriptor(request));
    assert!(
        result.is_none(),
        "mismatched imported identity should not attempt semantic resolver"
    );
    assert_eq!(
        resolver_calls.load(Ordering::Relaxed),
        0,
        "malformed imported identity should be rejected before resolver probe"
    );
}

#[test]
fn call_method_fallback_preserves_requested_outputs() {
    let _output_guard =
        crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let base = Value::Object(runmat_value::ObjectInstance::new(
        "NoSuchMethodClass".to_string(),
    ));
    let result = block_on(
        crate::builtins::introspection::call_method::dispatch_call_method(
            None,
            base.clone(),
            "deal".to_string(),
            crate::execution::RootedValues::new(vec![Value::Num(9.0), Value::Num(10.0)])
                .expect("ordinary argument owner")
                .into(),
        ),
    )
    .expect("call_method fallback should succeed");
    match result.value() {
        Value::OutputList(values) => {
            assert_eq!(values.len(), 3);
            assert_eq!(values[0], base);
            assert_eq!(values[1], Value::Num(9.0));
            assert_eq!(values[2], Value::Num(10.0));
        }
        other => {
            panic!("expected output list from multi-output call_method fallback, got {other:?}")
        }
    }
}

#[test]
fn call_method_trims_method_name_for_resolution() {
    let _output_guard =
        crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let base = Value::Object(runmat_value::ObjectInstance::new(
        "NoSuchMethodClass".to_string(),
    ));
    let result = block_on(
        crate::builtins::introspection::call_method::dispatch_call_method(
            None,
            base.clone(),
            "  deal  ".to_string(),
            crate::execution::RootedValues::new(vec![Value::Num(9.0), Value::Num(10.0)])
                .expect("ordinary argument owner")
                .into(),
        ),
    )
    .expect("call_method fallback should succeed after method-name trimming");
    match result.value() {
        Value::OutputList(values) => {
            assert_eq!(values.len(), 3);
            assert_eq!(values[0], base);
            assert_eq!(values[1], Value::Num(9.0));
            assert_eq!(values[2], Value::Num(10.0));
        }
        other => {
            panic!("expected output list from trimmed-name call_method fallback, got {other:?}")
        }
    }
}

#[test]
fn feval_call_method_closure_fast_path_preserves_requested_outputs() {
    let _output_guard =
        crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let base = Value::Object(runmat_value::ObjectInstance::new(
        "NoSuchMethodClass".to_string(),
    ));
    let closure = Value::Closure(runmat_value::Closure::from_data(
        runmat_value::ClosureData {
            lexical_environment: None,
            function_name: CALL_METHOD_BUILTIN_NAME.into(),
            binding: None,
            source_role: runmat_types::FunctionSourceRole::Unknown,
            source_file: None,
            captures: vec![
                base.clone(),
                Value::String("deal".to_string().into()),
                Value::Num(9.0),
            ]
            .into(),
        },
    ));
    let result = block_on(feval_builtin(closure, vec![Value::Num(10.0)]))
        .expect("feval call_method closure should succeed");
    match result.value() {
        Value::OutputList(values) => {
            assert_eq!(values.len(), 3);
            assert_eq!(values[0], base);
            assert_eq!(values[1], Value::Num(9.0));
            assert_eq!(values[2], Value::Num(10.0));
        }
        other => {
            panic!("expected output list from feval call_method closure fast path, got {other:?}")
        }
    }
}

#[test]
fn feval_call_method_closure_fast_path_trims_method_name_for_resolution() {
    let _output_guard =
        crate::output_count::push_output_count(Some(3)).expect("output-count scope");
    let base = Value::Object(runmat_value::ObjectInstance::new(
        "NoSuchMethodClass".to_string(),
    ));
    for method in [
        Value::String("  deal  ".into()),
        Value::StringArray(
            runmat_value::StringArray::new(vec!["  deal  ".into()], vec![1, 1]).unwrap(),
        ),
        Value::CharArray(runmat_value::CharArray::new_row("  deal  ")),
        Value::CharArray(
            runmat_value::CharArray::from_unicode_scalars_with_shape(
                "  deal  ".chars().collect(),
                vec![1, 8, 1],
            )
            .unwrap(),
        ),
    ] {
        let closure = Value::Closure(runmat_value::Closure::from_data(
            runmat_value::ClosureData {
                lexical_environment: None,
                function_name: CALL_METHOD_BUILTIN_NAME.into(),
                binding: None,
                source_role: runmat_types::FunctionSourceRole::Unknown,
                source_file: None,
                captures: vec![base.clone(), method, Value::Num(9.0)].into(),
            },
        ));
        let result = block_on(feval_builtin(closure, vec![Value::Num(10.0)]))
            .expect("feval call_method closure should succeed after method-name trimming");
        match result.value() {
            Value::OutputList(values) => {
                assert_eq!(values.len(), 3);
                assert_eq!(values[0], base);
                assert_eq!(values[1], Value::Num(9.0));
                assert_eq!(values[2], Value::Num(10.0));
            }
            other => {
                panic!(
                    "expected output list from trimmed call_method closure fast path, got {other:?}"
                )
            }
        }
    }
}

#[test]
fn feval_call_method_closure_rejects_nontext_method_capture_with_identifier() {
    for method in [
        Value::Num(1.0),
        Value::Int(runmat_value::IntValue::U8(1)),
        Value::Bool(true),
        Value::StringArray(
            runmat_value::StringArray::new(vec!["a".into(), "b".into()], vec![1, 2]).unwrap(),
        ),
        Value::CharArray(
            runmat_value::CharArray::from_unicode_scalars("ab".chars().collect(), 2, 1).unwrap(),
        ),
    ] {
        let closure = Value::Closure(runmat_value::Closure::from_data(
            runmat_value::ClosureData {
                lexical_environment: None,
                function_name: CALL_METHOD_BUILTIN_NAME.into(),
                binding: None,
                source_role: runmat_types::FunctionSourceRole::Unknown,
                source_file: None,
                captures: vec![
                    Value::Object(runmat_value::ObjectInstance::new("Point".to_string())),
                    method,
                ]
                .into(),
            },
        ));
        let err = block_on(feval_builtin(closure, Vec::new()))
            .expect_err("feval call_method closure should reject nontext method capture");
        assert_eq!(err.identifier(), Some("RunMat:CallMethodNameInvalid"));
    }
}

#[test]
fn call_method_rejects_non_object_receiver_with_identifier() {
    let err = block_on(
        crate::builtins::introspection::call_method::dispatch_call_method(
            None,
            Value::Num(1.0),
            "origin".to_string(),
            crate::execution::RootedValues::new(Vec::new())
                .expect("ordinary argument owner")
                .into(),
        ),
    )
    .expect_err("non-object receiver should fail");
    assert_eq!(err.identifier(), Some("RunMat:InvalidObjectDispatch"));
}

#[test]
fn call_method_rejects_empty_method_name_with_identifier() {
    let err = block_on(
        crate::builtins::introspection::call_method::dispatch_call_method(
            None,
            Value::Object(runmat_value::ObjectInstance::new("Point".to_string())),
            "  ".to_string(),
            crate::execution::RootedValues::new(Vec::new())
                .expect("ordinary argument owner")
                .into(),
        ),
    )
    .expect_err("empty method name should fail");
    assert_eq!(err.identifier(), Some("RunMat:CallMethodNameInvalid"));
}

#[test]
fn subsref_uses_default_indexing_for_non_object_receiver() {
    let err = block_on(
        crate::builtins::introspection::object_indexing::subsref_builtin(
            Value::Num(1.0),
            standard_subscript(
                OBJECT_INDEX_PAREN,
                Value::Cell(runmat_value::CellArray::new(vec![Value::Num(2.0)], 1, 1).unwrap()),
            ),
        ),
    )
    .expect_err("scalar numeric index two should be out of bounds");
    assert_eq!(err.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn subsasgn_uses_default_numeric_growth_for_non_object_receiver() {
    let result = block_on(
        crate::builtins::introspection::object_indexing::dispatch_subsasgn(
            Value::Num(1.0),
            standard_subscript(
                OBJECT_INDEX_PAREN,
                Value::Cell(runmat_value::CellArray::new(vec![Value::Num(2.0)], 1, 1).unwrap()),
            ),
            Value::Num(3.0),
        ),
    )
    .expect("numeric subsasgn should use canonical default growth");
    let Value::Tensor(result) = result.value() else {
        panic!("numeric scalar growth must materialize a tensor")
    };
    assert_eq!(result.shape(), &[1, 2]);
    assert_eq!(result.materialize_f64(), vec![1.0, 3.0]);
}

#[test]
fn subsref_missing_protocol_uses_default_object_indexing() {
    let result = block_on(
        crate::builtins::introspection::object_indexing::subsref_builtin(
            Value::Object(runmat_value::ObjectInstance::new(
                "NoSubsrefProtocolClass".to_string(),
            )),
            standard_subscript(
                OBJECT_INDEX_PAREN,
                Value::Cell(runmat_value::CellArray::new(vec![Value::Num(1.0)], 1, 1).unwrap()),
            ),
        ),
    )
    .expect("missing subsref protocol should use default object indexing");
    assert!(matches!(
        result.value(),
        Value::Object(object)
            if object.class_name().display_name() == "NoSubsrefProtocolClass"
    ));
}

#[test]
fn subsasgn_missing_protocol_uses_default_object_array_validation() {
    let err = block_on(
        crate::builtins::introspection::object_indexing::dispatch_subsasgn(
            Value::Object(runmat_value::ObjectInstance::new(
                "NoSubsasgnProtocolClass".to_string(),
            )),
            standard_subscript(
                OBJECT_INDEX_PAREN,
                Value::Cell(runmat_value::CellArray::new(vec![Value::Num(1.0)], 1, 1).unwrap()),
            ),
            Value::Num(3.0),
        ),
    )
    .expect_err("default object assignment must preserve the receiver class");
    assert_eq!(err.identifier(), Some("RunMat:ObjectArrayClassMismatch"));
}

#[test]
fn get_p_rejects_non_object_receiver_with_identifier() {
    let err = block_on(builtins::introspection::dependent_property::get_p_builtin(
        Value::Num(1.0),
    ))
    .expect_err("get.p should reject non-object receiver");
    assert_eq!(err.identifier(), Some("RunMat:GetPReceiverInvalid"));
}

#[test]
fn set_p_rejects_non_object_receiver_with_identifier() {
    let err = block_on(builtins::introspection::dependent_property::set_p_builtin(
        Value::Num(1.0),
        Value::Num(2.0),
    ))
    .expect_err("set.p should reject non-object receiver");
    assert_eq!(err.identifier(), Some("RunMat:SetPReceiverInvalid"));
}

#[test]
fn point_move_rejects_non_object_receiver_with_identifier() {
    let err = block_on(point_move_method(Value::Num(1.0), 2.0, 3.0))
        .expect_err("Point.move should reject non-object receiver");
    assert_eq!(err.identifier(), Some("RunMat:PointMoveReceiverInvalid"));
}

#[test]
fn circle_area_rejects_non_object_receiver_with_identifier() {
    let err = block_on(circle_area_method(Value::Num(1.0)))
        .expect_err("Circle.area should reject non-object receiver");
    assert_eq!(err.identifier(), Some("RunMat:CircleAreaReceiverInvalid"));
}

#[test]
fn overidx_plus_rejects_non_object_receiver_with_identifier() {
    let err = block_on(overidx_plus(Value::Num(1.0), Value::Num(2.0)))
        .expect_err("OverIdx.plus should reject non-object receiver");
    assert_eq!(err.identifier(), Some("RunMat:OverIdxReceiverInvalid"));
}

#[test]
fn overidx_subsref_accepts_standard_substruct_payload() {
    let result = block_on(overidx_subsref(
        Value::Object(runmat_value::ObjectInstance::new("OverIdx".to_string())),
        standard_subscript(
            OBJECT_INDEX_PAREN,
            Value::Cell(runmat_value::CellArray::new(vec![Value::Num(1.0)], 1, 1).unwrap()),
        ),
    ))
    .expect("OverIdx.subsref should accept a standard substruct payload");
    assert_eq!(result, Value::Num(99.0));
}

#[test]
fn overidx_subsasgn_accepts_standard_substruct_payload() {
    let result = block_on(overidx_subsasgn(
        Value::Object(runmat_value::ObjectInstance::new("OverIdx".to_string())),
        standard_subscript(
            OBJECT_INDEX_PAREN,
            Value::Cell(runmat_value::CellArray::new(vec![Value::Num(1.0)], 1, 1).unwrap()),
        ),
        Value::Num(2.0),
    ))
    .expect("OverIdx.subsasgn should accept a standard substruct payload");
    let Value::Object(object) = result.value() else {
        panic!("expected updated OverIdx object")
    };
    assert_eq!(object.property("last"), Some(&Value::Num(2.0)));
}

#[test]
fn feval_object_receiver_uses_default_indexing_when_subsref_is_absent() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let result = block_on(feval_builtin(
        Value::Object(runmat_value::ObjectInstance::new(
            "NoSubsrefProtocolClass".to_string(),
        )),
        vec![Value::Num(1.0)],
    ))
    .expect("an object without subsref should use default scalar indexing");
    assert!(matches!(
        result.value(),
        Value::Object(object)
            if object.class_name().display_name() == "NoSubsrefProtocolClass"
    ));
}

#[test]
fn feval_default_object_indexing_preserves_standard_colon_selector() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let receiver = Value::Object(runmat_value::ObjectInstance::new(
        "NoSubsrefProtocolClass".to_string(),
    ));
    let result = block_on(crate::call_feval_async_with_outputs(
        receiver.clone(),
        &[Value::String(":".into())],
        1,
    ))
    .expect("standard colon retains default scalar-object indexing");
    assert_eq!(result, receiver);
}

#[test]
fn feval_strict_mode_rejects_object_receiver_before_subsref_dispatch() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let err = block_on(feval_builtin(
        Value::Object(runmat_value::ObjectInstance::new(
            "NoSubsrefProtocolClass".to_string(),
        )),
        vec![Value::Num(1.0)],
    ))
    .expect_err("object receiver should require RunMat mode");
    assert_eq!(
        err.identifier(),
        Some("RunMat:compatibility:FevalObjectReceiverExtension")
    );
}

#[test]
fn feval_unsupported_callable_value_errors_with_identifier() {
    let err = block_on(feval_builtin(Value::Num(1.0), vec![Value::Num(2.0)]))
        .expect_err("numeric callable value should fail");
    assert_eq!(
        err.identifier(),
        Some("RunMat:FevalFunctionValueUnsupported")
    );
}

#[test]
fn shape_checked_cell_builder_maps_shape_identifier() {
    let err = super::build_shape_checked_cell(vec![Value::Num(1.0)], 2, 2, "test")
        .expect_err("expected shape mismatch");
    assert_eq!(err.identifier(), Some("RunMat:ShapeMismatch"));
}

#[test]
fn feval_accepts_scalar_string_array_function_name() {
    let handle = runmat_value::StringArray::new(vec!["sin".to_string()], vec![1, 1]).expect("sa");
    let result = block_on(feval_builtin(
        Value::StringArray(handle),
        vec![Value::Num(0.0)],
    ))
    .expect("scalar string-array function name should succeed");
    assert_eq!(result, Value::Num(0.0));
}

#[test]
fn feval_rejects_nonscalar_string_array_handle_with_identifier() {
    let handle =
        runmat_value::StringArray::new(vec!["@sin".to_string(), "@cos".to_string()], vec![1, 2])
            .expect("sa");
    let err = block_on(feval_builtin(
        Value::StringArray(handle),
        vec![Value::Num(0.0)],
    ))
    .expect_err("nonscalar string-array handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:FevalHandleShapeInvalid"));
}

#[test]
fn call_feval_async_with_outputs_preserves_unresolved_identifier() {
    let err = block_on(super::call_feval_async_with_outputs(
        Value::ExternalFunctionHandle("missing.external".into()),
        &[Value::Num(3.0)],
        1,
    ))
    .expect_err("unresolved external handle should fail");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
}

#[test]
fn addlistener_rejects_non_object_target_with_identifier() {
    for target in [Value::Num(1.0), Value::Int(runmat_value::IntValue::U64(1))] {
        let err = block_on(addlistener_builtin(
            target,
            "Changed".to_string(),
            Value::FunctionHandle("sin".into()),
        ))
        .expect_err("addlistener should reject non-object target");
        assert_eq!(err.identifier(), Some("RunMat:AddListenerTargetInvalid"));
    }
}

#[test]
fn addlistener_rejects_invalid_handle_target_with_identifier() {
    listener_gc_test(|| {
        let target = runmat_value::HandleRef {
            class_name: "EventTarget".into(),
            target: runmat_gc::gc_allocate(Value::Object(runmat_value::ObjectInstance::new(
                "EventTarget".to_string(),
            )))
            .expect("allocate target"),
            valid: true,
        };
        assert!(set_handle_valid(&target, false));

        let err = block_on(addlistener_builtin(
            Value::HandleObject(target),
            "Changed".to_string(),
            Value::FunctionHandle("sin".into()),
        ))
        .expect_err("addlistener should reject invalid handle target");
        assert_eq!(err.identifier(), Some("RunMat:AddListenerTargetInvalid"));
    });
}

#[test]
fn addlistener_rejects_invalid_callback_before_registration() {
    listener_gc_test(|| {
        let target =
            block_on(new_handle_object_builtin("EventTarget".into())).expect("event target");
        let error = block_on(addlistener_builtin(
            target.clone(),
            "Changed".into(),
            Value::Num(7.0),
        ))
        .unwrap_err();
        assert_eq!(
            error.identifier(),
            runmat_builtins::ADDLISTENER_ERROR_CALLBACK.identifier
        );
        let listener = block_on(addlistener_builtin(
            target,
            "Changed".into(),
            Value::FunctionHandle("disp".into()),
        ))
        .expect("valid listener");
        assert!(matches!(listener, Value::Listener(value) if value.id == 1));
    });
}

#[test]
fn addlistener_preserves_handle_target_when_callback_allocation_collects() {
    listener_gc_test(|| {
        reset_event_registry_for_test();
        struct ConfigGuard(runmat_gc::GcConfig);

        impl Drop for ConfigGuard {
            fn drop(&mut self) {
                runmat_gc::gc_configure(self.0.clone())
                    .expect("restore GC configuration after listener test");
            }
        }

        let _config_guard = ConfigGuard(runmat_gc::gc_get_config());
        let config = runmat_gc::GcConfig {
            young_generation_size: 64 * 1024 * 1024,
            minor_gc_threshold: 0.35,
            major_gc_threshold: 0.9,
            ..runmat_gc::GcConfig::default()
        };
        runmat_gc::gc_configure(config).expect("configure aggressive periodic minor GC");

        for i in 0..30 {
            let _ = runmat_gc::gc_allocate(Value::Num(i as f64)).expect("seed allocation");
        }

        let target =
            block_on(new_handle_object_builtin("EventTarget".to_string())).expect("target");
        let listener = block_on(addlistener_builtin(
            target,
            "ChangedSoundness".to_string(),
            Value::FunctionHandle("sin".into()),
        ))
        .expect("listener registered");

        let Value::Listener(listener) = listener else {
            panic!("expected listener value");
        };
        let target = runmat_gc::gc_clone_value(&listener.target)
            .expect("listener target should survive construction");
        assert!(matches!(
            target,
            Value::Object(ref object) if object.class_name().is(runmat_types::StaticClassIdentity::new("EventTarget"))
        ));
        assert_eq!(
            runmat_gc::gc_clone_value(&listener.callback)
                .expect("listener callback should survive construction"),
            Value::FunctionHandle("sin".into())
        );
    });
}

#[test]
fn notify_rejects_non_object_target_with_identifier() {
    let err = block_on(notify_builtin(
        None,
        Value::Num(1.0),
        "Changed".to_string(),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect_err("notify should reject non-object target");
    assert_eq!(err.identifier(), Some("RunMat:NotifyTargetInvalid"));
}

#[test]
fn addlistener_function_handle_prefers_semantic_identity_when_resolved() {
    listener_gc_test(|| {
        let _resolver_guard =
            crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
                (name == "event_callback").then_some(61)
            })))
            .expect("call-port scope");
        let target =
            block_on(new_handle_object_builtin("EventTarget".to_string())).expect("handle target");
        let listener = block_on(addlistener_builtin(
            target,
            "Changed".to_string(),
            Value::FunctionHandle("event_callback".into()),
        ))
        .expect("listener registered");
        let Value::Listener(listener) = listener else {
            panic!("expected listener value");
        };
        let callback = runmat_gc::gc_clone_value(&listener.callback).expect("callback value");
        assert!(matches!(
            &callback,
            Value::BoundFunctionHandle(handle)
                if handle.name == "event_callback" && handle.function == 61
        ));
    });
}

#[test]
fn addlistener_external_function_handle_prefers_semantic_identity_when_resolved() {
    listener_gc_test(|| {
        let _resolver_guard =
            crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
                (name == "pkg.event_callback").then_some(62)
            })))
            .expect("call-port scope");
        let target =
            block_on(new_handle_object_builtin("EventTarget".to_string())).expect("handle target");
        let listener = block_on(addlistener_builtin(
            target,
            "Changed".to_string(),
            Value::ExternalFunctionHandle("pkg.event_callback".into()),
        ))
        .expect("listener registered");
        let Value::Listener(listener) = listener else {
            panic!("expected listener value");
        };
        let callback = runmat_gc::gc_clone_value(&listener.callback).expect("callback value");
        assert!(matches!(
            &callback,
            Value::BoundFunctionHandle(handle)
                if handle.name == "pkg.event_callback" && handle.function == 62
        ));
    });
}

#[test]
fn addlistener_string_handle_prefers_semantic_identity_when_resolved() {
    listener_gc_test(|| {
        let _resolver_guard =
            crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
                (name == "event_callback").then_some(63)
            })))
            .expect("call-port scope");
        let target =
            block_on(new_handle_object_builtin("EventTarget".to_string())).expect("handle target");
        let listener = block_on(addlistener_builtin(
            target,
            "Changed".to_string(),
            Value::String("@event_callback".to_string().into()),
        ))
        .expect("listener registered");
        let Value::Listener(listener) = listener else {
            panic!("expected listener value");
        };
        let callback = runmat_gc::gc_clone_value(&listener.callback).expect("callback value");
        assert!(matches!(
            &callback,
            Value::BoundFunctionHandle(handle)
                if handle.name == "event_callback" && handle.function == 63
        ));
    });
}

#[test]
fn addlistener_char_handle_prefers_semantic_identity_when_resolved() {
    listener_gc_test(|| {
        let _resolver_guard =
            crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
                (name == "event_callback").then_some(64)
            })))
            .expect("call-port scope");
        let target =
            block_on(new_handle_object_builtin("EventTarget".to_string())).expect("handle target");
        let listener = block_on(addlistener_builtin(
            target,
            "Changed".to_string(),
            Value::CharArray(runmat_value::CharArray::new_row("@event_callback")),
        ))
        .expect("listener registered");
        let Value::Listener(listener) = listener else {
            panic!("expected listener value");
        };
        let callback = runmat_gc::gc_clone_value(&listener.callback).expect("callback value");
        assert!(matches!(
            &callback,
            Value::BoundFunctionHandle(handle)
                if handle.name == "event_callback" && handle.function == 64
        ));
    });
}

#[test]
fn addlistener_string_array_handle_prefers_semantic_identity_when_resolved() {
    listener_gc_test(|| {
        let _resolver_guard =
            crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
                (name == "event_callback").then_some(66)
            })))
            .expect("call-port scope");
        let target =
            block_on(new_handle_object_builtin("EventTarget".to_string())).expect("handle target");
        let callback =
            runmat_value::StringArray::new(vec!["@event_callback".to_string()], vec![1, 1])
                .expect("string array");
        let listener = block_on(addlistener_builtin(
            target,
            "Changed".to_string(),
            Value::StringArray(callback),
        ))
        .expect("listener registered");
        let Value::Listener(listener) = listener else {
            panic!("expected listener value");
        };
        let callback = runmat_gc::gc_clone_value(&listener.callback).expect("callback value");
        assert!(matches!(
            &callback,
            Value::BoundFunctionHandle(handle)
                if handle.name == "event_callback" && handle.function == 66
        ));
    });
}

#[test]
fn addlistener_closure_prefers_embedded_semantic_identity_when_resolved() {
    listener_gc_test(|| {
        let _resolver_guard =
            crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
                (name == "event_callback").then_some(65)
            })))
            .expect("call-port scope");
        let target =
            block_on(new_handle_object_builtin("EventTarget".to_string())).expect("handle target");
        let callback = Value::Closure(runmat_value::Closure::from_data(
            runmat_value::ClosureData {
                lexical_environment: None,
                function_name: "event_callback".into(),
                binding: None,
                source_role: runmat_types::FunctionSourceRole::Unknown,
                source_file: None,
                captures: vec![Value::Num(9.0)].into(),
            },
        ));
        let listener = block_on(addlistener_builtin(target, "Changed".to_string(), callback))
            .expect("listener registered");
        let Value::Listener(listener) = listener else {
            panic!("expected listener value");
        };
        let callback = runmat_gc::gc_clone_value(&listener.callback).expect("callback value");
        assert!(matches!(
            &callback,
            Value::Closure(closure)
                if closure.lexical_environment.is_none()
                    && closure.function_name == "event_callback"
                    && closure.binding.as_ref()
                        == Some(&runmat_value::BoundFunctionBinding::unavailable(65))
                    && closure.captures.as_slice() == [Value::Num(9.0)]
        ));
    });
}

#[test]
fn notify_semantic_function_handle_uses_semantic_identity() {
    listener_gc_test(|| {
        let runtime = crate::user_functions::test_support::exact_fixture_runtime();
        let _entry = runtime.enter();
        register_event_target_test_class();
        let binding = crate::user_functions::test_support::exact_local_binding(&runtime, 44);
        let _bound = crate::user_functions::test_support::install_bound_forwarder(binding.clone());
        let calls = Arc::new(AtomicUsize::new(0));
        let seen_calls = Arc::clone(&calls);
        let _guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
            move |function, args, requested_outputs| {
                assert_eq!(function, 44);
                assert_eq!(requested_outputs, 0);
                assert_eq!(args.len(), 2);
                assert!(matches!(args[0], Value::HandleObject(_)));
                assert!(crate::class_registry::is_event_data_value(&args[1]));
                seen_calls.fetch_add(1, Ordering::SeqCst);
                Box::pin(async {
                    crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(
                        0.0,
                    ))
                })
            },
        )))
        .expect("call-port scope");
        let target =
            block_on(new_handle_object_builtin("EventTarget".to_string())).expect("handle target");
        let callback =
            crate::user_functions::test_support::exact_local_value("event_callback", binding);

        block_on(addlistener_builtin(
            target.clone(),
            "Changed".to_string(),
            callback,
        ))
        .expect("listener registered");
        block_on(notify_builtin(
            None,
            target,
            "Changed".to_string(),
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .expect("notify succeeds");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    });
}

#[test]
fn notify_after_one_callback_failure_keeps_original_error_without_replay() {
    listener_gc_test(|| {
        let runtime = crate::user_functions::test_support::exact_fixture_runtime();
        let _entry = runtime.enter();
        register_event_target_test_class();
        let binding = crate::user_functions::test_support::exact_local_binding(&runtime, 45);
        let _bound = crate::user_functions::test_support::install_bound_forwarder(binding.clone());
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&calls);
        let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
            move |function, _args, requested_outputs| {
                assert_eq!(function, 45);
                assert_eq!(requested_outputs, 0);
                let ordinal = observed.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move {
                    if ordinal == 0 {
                        crate::user_functions::test_support::rooted_single_value_sequence(
                            Value::Num(0.0),
                        )
                    } else {
                        Err(
                            crate::build_runtime_error("callback failed after first delivery")
                                .with_identifier("RunMat:EventCallbackFailure")
                                .with_gpu_gather_retry(crate::GpuGatherRetry::Requested)
                                .build(),
                        )
                    }
                })
            },
        )))
        .expect("call-port scope");
        let target = block_on(new_handle_object_builtin("EventTarget".into())).expect("target");
        for _ in 0..2 {
            block_on(addlistener_builtin(
                target.clone(),
                "Changed".into(),
                crate::user_functions::test_support::exact_local_value("callback", binding.clone()),
            ))
            .expect("listener");
        }
        let error = block_on(notify_builtin(
            Some(&runtime),
            target,
            "Changed".into(),
            crate::call::BuiltinArguments::from_borrowed(&[], Some(&runtime)).unwrap(),
        ))
        .unwrap_err();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(error.identifier(), Some("RunMat:EventCallbackFailure"));
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    });
}

#[test]
fn dropping_pending_notify_does_not_replay_or_invalidate_listener() {
    listener_gc_test(|| {
        use std::future::Future;
        use std::task::{Context, Poll};

        let runtime = crate::user_functions::test_support::exact_fixture_runtime();
        let _entry = runtime.enter();
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        register_event_target_test_class();
        let binding = crate::user_functions::test_support::exact_local_binding(&runtime, 47);
        let _bound = crate::user_functions::test_support::install_bound_forwarder(binding.clone());
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&calls);
        let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
            move |function, args, requested_outputs| {
                assert_eq!(function, 47);
                assert_eq!(requested_outputs, 0);
                assert_eq!(args.len(), 3);
                assert!(matches!(args[1], Value::Cell(_)));
                assert_eq!(args[2], Value::Num(7.0));
                observed.fetch_add(1, Ordering::SeqCst);
                Box::pin(async {
                    std::future::pending::<()>().await;
                    crate::user_functions::test_support::rooted_single_value_sequence(Value::Num(
                        0.0,
                    ))
                })
            },
        )))
        .expect("call-port scope");
        let target = block_on(new_handle_object_builtin("EventTarget".into())).expect("target");
        let listener = block_on(addlistener_builtin(
            target.clone(),
            "Changed".into(),
            crate::user_functions::test_support::exact_local_value("callback", binding.clone()),
        ))
        .expect("listener");
        block_on(addlistener_builtin(
            target.clone(),
            "Changed".into(),
            crate::user_functions::test_support::exact_local_value("callback", binding),
        ))
        .expect("later listener");
        let data_root = runmat_gc::gc_allocate_rooted(Value::Object(
            runmat_value::ObjectInstance::new("EventPayload".to_string()),
        ))
        .expect("payload root");
        let payload_handle = data_root.handle();
        let payload = Value::Cell(
            runmat_value::CellArray::new(
                vec![Value::HandleObject(runmat_value::HandleRef {
                    class_name: "EventPayload".into(),
                    target: payload_handle,
                    valid: true,
                })],
                1,
                1,
            )
            .expect("nested payload"),
        );
        let mut notification = Box::pin(notify_builtin(
            Some(&runtime),
            target,
            "Changed".into(),
            crate::call::BuiltinArguments::from_borrowed(
                &[payload, Value::Num(7.0)],
                Some(&runtime),
            )
            .unwrap(),
        ));
        let waker = futures::task::noop_waker();
        let mut context = Context::from_waker(&waker);
        assert!(matches!(
            Future::poll(notification.as_mut(), &mut context),
            Poll::Pending
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        drop(data_root);
        runmat_gc::gc_collect_major().expect("collect while callback is pending");
        assert!(runmat_gc::gc_clone_value(&payload_handle).is_ok());
        drop(notification);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let Value::Listener(listener) = listener else {
            panic!("registered listener")
        };
        assert!(listener.valid);
        assert!(runmat_gc::gc_clone_value(&listener.callback).is_ok());
        assert!(runmat_gc::gc_clone_value(&listener.target).is_ok());
    });
}

#[test]
fn deleting_a_listener_invalidates_every_copy_of_its_value() {
    listener_gc_test(|| {
        let target =
            block_on(new_handle_object_builtin("EventTarget".to_string())).expect("handle target");
        let listener = block_on(addlistener_builtin(
            target,
            "Changed".to_string(),
            Value::CharArray(runmat_value::CharArray::new_row("disp")),
        ))
        .expect("listener registered");
        let Value::Listener(copy) = listener.clone() else {
            panic!("registered listener")
        };
        assert_eq!(
            block_on(isvalid_builtin(listener.clone())).unwrap(),
            Value::Bool(true)
        );
        // `delete(l)` invalidates the registration; the workspace copy keeps its flag.
        invalidate_listener_registration(copy.id);
        assert!(copy.valid);
        assert!(!listener_is_valid(&copy));
        assert_eq!(
            block_on(isvalid_builtin(listener)).unwrap(),
            Value::Bool(false)
        );
    });
}

#[test]
fn notify_char_handle_callback_surfaces_unresolved_identifier() {
    listener_gc_test(|| {
        let _resolver_guard = crate::user_functions::install_semantic_function_resolver(None)
            .expect("call-port scope");
        let target =
            block_on(new_handle_object_builtin("EventTarget".to_string())).expect("handle target");
        block_on(addlistener_builtin(
            target.clone(),
            "Changed".to_string(),
            Value::CharArray(runmat_value::CharArray::new_row(
                "@definitely_missing_callback",
            )),
        ))
        .expect("listener registered");
        let err = block_on(notify_builtin(
            None,
            target,
            "Changed".to_string(),
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .expect_err("unresolved char callback should fail");
        assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
    });
}

#[test]
fn notify_string_array_handle_callback_surfaces_unresolved_identifier() {
    listener_gc_test(|| {
        let _resolver_guard = crate::user_functions::install_semantic_function_resolver(None)
            .expect("call-port scope");
        let target =
            block_on(new_handle_object_builtin("EventTarget".to_string())).expect("handle target");
        let callback = runmat_value::StringArray::new(
            vec!["@definitely_missing_callback".to_string()],
            vec![1, 1],
        )
        .expect("string array");
        block_on(addlistener_builtin(
            target.clone(),
            "Changed".to_string(),
            Value::StringArray(callback),
        ))
        .expect("listener registered");
        let err = block_on(notify_builtin(
            None,
            target,
            "Changed".to_string(),
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .expect_err("unresolved string-array callback should fail");
        assert_eq!(err.identifier(), Some("RunMat:UndefinedFunction"));
    });
}

#[test]
fn feval_semantic_handle_honors_zero_requested_outputs() {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let _entry = runtime.enter();
    let binding = crate::user_functions::test_support::exact_local_binding(&runtime, 46);
    let _bound = crate::user_functions::test_support::install_bound_forwarder(binding.clone());
    let _guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 46);
            assert_eq!(requested_outputs, 0);
            assert_eq!(args, &[Value::Num(5.0)]);
            Box::pin(async {
                crate::execution::RootedValueSequence::new(crate::sequence::ValueSequence::empty())
                    .map_err(|error| error.into_runtime_error())
            })
        },
    )))
    .expect("call-port scope");
    let _output_guard =
        crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    let handle = crate::user_functions::test_support::exact_local_value("function_target", binding);

    let result = block_on(feval_builtin(handle, vec![Value::Num(5.0)]))
        .expect("semantic function handle feval succeeds");
    assert_eq!(result, Value::output_list(Vec::new()));
}

#[test]
fn feval_semantic_handle_honors_multi_requested_outputs() {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let _entry = runtime.enter();
    let binding = crate::user_functions::test_support::exact_local_binding(&runtime, 47);
    let _bound = crate::user_functions::test_support::install_bound_forwarder(binding.clone());
    let _guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        |function, args, requested_outputs| {
            assert_eq!(function, 47);
            assert_eq!(requested_outputs, 2);
            assert_eq!(args, &[Value::Num(6.0)]);
            Box::pin(async {
                crate::sequence::ValueSequence::comma_separated(vec![
                    Value::Num(1.0),
                    Value::Num(2.0),
                ])
                .map_err(crate::sequence::sequence_error_to_runtime)
                .and_then(|sequence| {
                    crate::execution::RootedValueSequence::new(sequence)
                        .map_err(|error| error.into_runtime_error())
                })
            })
        },
    )))
    .expect("call-port scope");
    let _output_guard =
        crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let handle = crate::user_functions::test_support::exact_local_value("function_target", binding);

    let result = block_on(feval_builtin(handle, vec![Value::Num(6.0)]))
        .expect("semantic function handle feval succeeds");
    assert_eq!(
        result,
        Value::output_list(vec![Value::Num(1.0), Value::Num(2.0)])
    );
}

#[test]
fn feval_semantic_closure_errors_when_semantic_invoker_unavailable() {
    let _guard = crate::user_functions::clear_semantic_function_invoker().expect("call-port scope");
    let closure = Value::Closure(runmat_value::Closure::from_data(
        runmat_value::ClosureData {
            lexical_environment: None,
            function_name: "function_target".into(),
            binding: Some(runmat_value::BoundFunctionBinding::unavailable(9044)),
            source_role: runmat_types::FunctionSourceRole::Unknown,
            source_file: None,
            captures: vec![Value::Num(1.0)].into(),
        },
    ));

    let err = block_on(feval_builtin(closure, vec![Value::Num(2.0)]))
        .expect_err("semantic closure should not fall back to name-based dispatch");
    assert_eq!(err.identifier(), Some("RunMat:UndefinedSemanticFunction"));
    assert!(
        err.message()
            .contains("'function_target' could not invoke semantic function 9044"),
        "unexpected error: {err:?}"
    );
}

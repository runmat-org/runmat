use super::*;

#[test]
fn finite_public_cache_entries_refuse_before_mutation_and_keep_control_category() {
    use crate::context::host_effect::ManagedHostEffectLedger;
    use crate::context::{
        ParallelCapability, RuntimeContext, RuntimeParallelResources, RuntimeParallelService,
        RuntimeServicePorts,
    };
    use crate::execution::ExecutionServiceError;
    use std::{error::Error, rc::Rc};
    struct Managed(ManagedHostEffectLedger);
    impl RuntimeParallelService for Managed {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..Default::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }
    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (receiver, _binding) = memoized();
    let context = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Managed(ledger.clone()))),
        );
    for error in [
        futures::executor::block_on(memoize_builtin(
            Some(context.clone()),
            Value::function_handle("not_resolved_before_admission".into()),
        ))
        .unwrap_err(),
        futures::executor::block_on(clear_cache_builtin(Some(context.clone()), receiver.clone()))
            .unwrap_err(),
        futures::executor::block_on(stats_builtin(Some(context.clone()), receiver)).unwrap_err(),
        futures::executor::block_on(clear_all_memoized_caches_builtin(Some(context.clone())))
            .unwrap_err(),
    ] {
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        assert!(matches!(
            error
                .source()
                .and_then(|source| source.downcast_ref::<ExecutionServiceError>()),
            Some(ExecutionServiceError::Infrastructure(_))
        ));
    }
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let error =
        futures::executor::block_on(memoize_builtin(Some(context), Value::Num(0.0))).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:memoize:InvalidFunction"));
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let cancelled = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_cancellation_token(cancellation.token());
    cancelled.set_error_namespace("CacheScope");
    cancellation.cancel(runmat_execution::CancellationReason::User);
    let error = futures::executor::block_on(memoize_builtin(
        Some(cancelled),
        Value::function_handle("not_resolved_before_admission".into()),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), Some("CacheScope:Cancelled"));
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    assert!(matches!(
        error
            .source()
            .and_then(|source| source.downcast_ref::<ExecutionServiceError>()),
        Some(ExecutionServiceError::Cancelled)
    ));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn cache_keys_distinguish_scalar_vector_and_matrix_shapes() {
    let values = [vec![], vec![1], vec![1, 1]]
        .into_iter()
        .map(|shape| Value::Tensor(Tensor::new(vec![7.0], shape).unwrap()))
        .collect::<Vec<_>>();
    for (index, left) in values.iter().enumerate() {
        assert!(value_equal_for_cache(left, &left.clone()));
        for right in &values[index + 1..] {
            assert!(!value_equal_for_cache(left, right));
            assert_ne!(value_fingerprint(left), value_fingerprint(right));
        }
    }
}

async fn memoized_subsref_builtin(
    receiver: Value,
    kind: String,
    payload: Value,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    let subscript = crate::object::indexing::standard_substruct_fixture_from_parts(&kind, payload)?;
    let runtime = exact_memoized_runtime();
    super::memoized_subsref_builtin(Some(runtime), receiver, subscript).await
}
use futures::executor::block_on;
use runmat_value::{IntValue, IntegerComplexStorage, IntegerStorage};
use std::sync::{Arc, Mutex};

use crate::OBJECT_INDEX_MEMBER;

#[test]
fn memoize_constructor_is_integer_inapplicable() {
    assert_eq!(
        MEMOIZE_INTEGER_AUDIT.kind,
        BuiltinIntegerAuditKind::NotApplicable
    );
    assert!(MEMOIZE_INTEGER_AUDIT.canonical_builtin.is_none());
}

fn counting_invoker(
    counter: Arc<Mutex<usize>>,
) -> Arc<crate::user_functions::UnscopedFunctionInvoker> {
    Arc::new(move |_function, args, requested_outputs| {
        let counter = Arc::clone(&counter);
        let args = args.to_vec();
        Box::pin(async move {
            *counter.lock().unwrap() += 1;
            let base = match args.first() {
                Some(Value::Num(value)) => *value,
                Some(Value::Tensor(tensor)) if !tensor.is_empty() => {
                    tensor::tensor_value_f64(tensor, 0)
                }
                _ => 0.0,
            };
            let sequence = if requested_outputs == 2 {
                crate::sequence::ValueSequence::comma_separated(vec![
                    Value::Num(base + 1.0),
                    Value::Num(base + 2.0),
                ])
                .map_err(crate::sequence::sequence_error_to_runtime)
            } else {
                crate::sequence::single_value_sequence(Value::Num(base + 1.0))
            }?;
            crate::execution::RootedValueSequence::new(sequence)
                .map_err(|error| error.into_runtime_error())
        })
    })
}

#[test]
fn clear_cache_is_integer_inapplicable_and_has_no_public_output() {
    assert!(CLEAR_CACHE_DESCRIPTOR.signatures[0].outputs.is_empty());
    for value in [
        IntValue::I8(-1),
        IntValue::I16(-1),
        IntValue::I32(-1),
        IntValue::I64(-1),
        IntValue::U8(1),
        IntValue::U16(1),
        IntValue::U32(1),
        IntValue::U64(u64::MAX),
    ] {
        assert!(block_on(clear_cache_builtin(None, Value::Int(value))).is_err());
    }
}

fn echo_first_invoker() -> Arc<crate::user_functions::UnscopedFunctionInvoker> {
    Arc::new(move |_function, args, _requested_outputs| {
        let first = args.first().cloned().unwrap_or(Value::Num(0.0));
        let result = crate::user_functions::test_support::rooted_single_value_sequence(first);
        Box::pin(async move { result })
    })
}

fn memoized() -> (Value, crate::user_functions::BoundFunctionInvokerGuard) {
    let origin = runmat_execution::FunctionBindingOrigin {
        program: runmat_execution::Digest::sha256("memoize exact unit fixture"),
        function: runmat_types::ProgramFunctionId(42),
    };
    let binding = runmat_value::BoundFunctionBinding::portable(42, origin);
    let expected = binding.clone();
    let guard = crate::user_functions::install_local_bound_function_invoker(std::rc::Rc::new(
        move |runtime, actual, arguments, outputs, _lexical_environment| {
            assert_eq!(actual, expected, "wrong memoized callback binding");
            assert_eq!(arguments.capture_count(), 0);
            let invoker = crate::user_functions::current_semantic_function_invoker()
                .expect("numeric unit callback fixture");
            invoker(Some(runtime), actual.function, arguments, outputs)
        },
    ))
    .expect("call-port scope");
    let value = block_on(memoize_builtin(
        None,
        Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
            runmat_value::BoundFunctionHandleData {
                name: "step".into(),
                function: 42,
                authority: binding.authority,
                source_role: runmat_types::FunctionSourceRole::Unknown,
                source_file: None,
            },
        )),
    ))
    .expect("memoized function");
    (value, guard)
}

fn call_feval_fixture(
    runtime: &crate::context::RuntimeContext,
    function: Value,
    args: &[Value],
    requested_outputs: usize,
) -> Result<crate::execution::RootedValue, crate::RuntimeError> {
    block_on(crate::call_feval_async_with_outputs_in_context(
        runtime,
        function,
        args,
        requested_outputs,
    ))
}

fn exact_memoized_runtime() -> crate::context::RuntimeContext {
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    // This receiver is a RunMat extension; select the fixture's policy
    // on its explicit runtime rather than the ambient test context.
    runtime.set_runmat_extensions_enabled(true);
    {
        let _scope = runtime.enter();
        super::ensure_memoized_function_class_registered();
    }
    runtime
}

#[test]
fn typed_cache_counters_preserve_platform_representable_uint64() {
    assert_eq!(
        numeric_counter(Some(&Value::Int(IntValue::U64(3)))),
        Some(3)
    );
    assert_eq!(
        numeric_counter(Some(&Value::Int(IntValue::U64(u64::MAX)))),
        usize::try_from(u64::MAX).ok()
    );
    assert_eq!(numeric_counter(Some(&Value::Int(IntValue::I64(-1)))), None);
    assert_eq!(numeric_counter(Some(&Value::Num(1.5))), None);
    assert_eq!(
        numeric_counter(Some(&Value::Num(usize::MAX as f64 + 1.0))),
        None
    );
}

#[test]
fn parse_cache_size_reads_typed_integer_tensor_storage_exactly() {
    let tensor = Tensor::new_integer(IntegerStorage::U64(vec![3]), vec![1, 1]).expect("cache size");

    assert_eq!(
        parse_cache_size(Some(&Value::Tensor(tensor))).expect("cache size"),
        3
    );
}

#[test]
fn memoized_state_reads_enabled_from_typed_integer_tensor_storage() {
    let function = Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(
        runmat_value::BoundFunctionHandleData {
            name: "step".into(),
            function: 42,
            authority: runmat_value::BoundFunctionAuthority::unavailable(42),
            source_role: runmat_types::FunctionSourceRole::Unknown,
            source_file: None,
        },
    ));
    let enabled = Tensor::new_integer(IntegerStorage::U64(vec![1]), vec![1, 1]).expect("enabled");

    let mut object = runmat_value::UnboundedObjectBuilder::new(MEMOIZED_FUNCTION_CLASS);
    object.insert(FUNCTION_PROPERTY.to_string(), function);
    object.insert(ENABLED_PROPERTY.to_string(), Value::Tensor(enabled));
    let target = runmat_gc::gc_allocate(Value::Object(object.finish())).expect("target");
    let handle = HandleRef {
        class_name: MEMOIZED_FUNCTION_CLASS.into(),
        target,
        valid: true,
    };

    let (_function, enabled, _cache_size) = memoized_state(&handle).expect("state");
    assert!(enabled);
}

#[test]
fn cache_value_equality_preserves_exact_integer_tensor_storage() {
    let left = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![(1_u64 << 53) + 1, u64::MAX]),
            vec![1, 2],
        )
        .expect("left integer tensor"),
    );
    let same = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![(1_u64 << 53) + 1, u64::MAX]),
            vec![1, 2],
        )
        .expect("same integer tensor"),
    );
    let rounded_collision = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![1_u64 << 53, u64::MAX]), vec![1, 2])
            .expect("different integer tensor"),
    );

    assert!(value_equal_for_cache(&left, &same));
    assert!(!value_equal_for_cache(&left, &rounded_collision));
    assert_ne!(
        value_fingerprint(&left),
        value_fingerprint(&rounded_collision)
    );
}

#[test]
fn cache_value_equality_distinguishes_native_single_from_double() {
    let single =
        Value::Tensor(Tensor::from_f32(vec![1.25, f32::NAN], vec![1, 2]).expect("single tensor"));
    let same_single = Value::Tensor(
        Tensor::from_f32(vec![1.25, f32::NAN], vec![1, 2]).expect("same single tensor"),
    );
    let double =
        Value::Tensor(Tensor::new(vec![1.25, f64::NAN], vec![1, 2]).expect("double tensor"));

    assert!(value_equal_for_cache(&single, &same_single));
    assert!(!value_equal_for_cache(&single, &double));
    assert_ne!(value_fingerprint(&single), value_fingerprint(&double));
}

#[test]
fn cache_value_equality_preserves_exact_sparse_integer_storage() {
    let left = Value::SparseTensor(
        SparseTensor::new_integer(
            2,
            2,
            vec![0, 1, 2],
            vec![0, 1],
            IntegerStorage::U64(vec![(1_u64 << 53) + 1, u64::MAX]),
        )
        .expect("left sparse integer tensor"),
    );
    let rounded_collision = Value::SparseTensor(
        SparseTensor::new_integer(
            2,
            2,
            vec![0, 1, 2],
            vec![0, 1],
            IntegerStorage::U64(vec![1_u64 << 53, u64::MAX]),
        )
        .expect("different sparse integer tensor"),
    );

    assert!(!value_equal_for_cache(&left, &rounded_collision));
    assert_ne!(
        value_fingerprint(&left),
        value_fingerprint(&rounded_collision)
    );
}

#[test]
fn cache_value_equality_and_fingerprint_preserve_complex_sparse_components() {
    let sparse = |imaginary| {
        Value::SparseTensor(
            SparseTensor::new_complex(
                2,
                2,
                vec![0, 1, 2],
                vec![0, 1],
                vec![(1.0, imaginary), (f64::NAN, 4.0)],
            )
            .expect("complex sparse"),
        )
    };
    let left = sparse(-2.0);
    let same = sparse(-2.0);
    let different = sparse(2.0);
    assert!(value_equal_for_cache(&left, &same));
    assert!(!value_equal_for_cache(&left, &different));
    assert_eq!(value_fingerprint(&left), value_fingerprint(&same));
    assert_ne!(value_fingerprint(&left), value_fingerprint(&different));
}

#[test]
fn cache_value_equality_preserves_exact_complex_integer_storage() {
    let complex = |real, imag| {
        Value::ComplexTensor(
            ComplexTensor::new_integer(
                IntegerComplexStorage::new(IntegerStorage::U64(real), IntegerStorage::U64(imag))
                    .expect("matching complex integer storage"),
                vec![1, 2],
            )
            .expect("complex integer tensor"),
        )
    };
    let left = complex(vec![(1_u64 << 53) + 1, u64::MAX], vec![0, 1_u64 << 63]);
    let rounded_collision = complex(vec![1_u64 << 53, u64::MAX], vec![0, 1_u64 << 63]);

    assert!(!value_equal_for_cache(&left, &rounded_collision));
    assert_ne!(
        value_fingerprint(&left),
        value_fingerprint(&rounded_collision)
    );
}

fn set_handle_property(handle: &HandleRef, name: &str, value: Value) {
    runmat_gc::gc_with_value_mut(&handle.target, |target| {
        edit_memoized_object(target, |object| {
            object.insert(name.to_string(), value);
            Ok(())
        })
        .expect("edit memoized target");
    })
    .expect("mutate handle target");
}

fn cache_entries(stats: &Value) -> &StructValue {
    let Value::Struct(stats) = stats else {
        panic!("expected stats struct")
    };
    let Some(Value::Struct(cache)) = stats.fields.get("Cache") else {
        panic!("expected Cache struct")
    };
    cache
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn memoize_returns_shared_handle_for_same_function() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_memoize_registry_for_test();

    let (first, _first_bound) = memoized();
    let (second, _second_bound) = memoized();

    let (Value::HandleObject(first), Value::HandleObject(second)) = (first, second) else {
        panic!("expected handle objects");
    };
    assert_eq!(first.target, second.target);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn repeated_call_hits_cache_for_same_inputs_and_nargout() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    reset_memoize_registry_for_test();
    let counter = Arc::new(Mutex::new(0usize));
    let _guard = crate::user_functions::install_semantic_function_invoker(Some(counting_invoker(
        Arc::clone(&counter),
    )))
    .expect("call-port scope");
    let (f, _bound) = memoized();
    let runtime = exact_memoized_runtime();

    let first = call_feval_fixture(&runtime, f.clone(), &[Value::Num(4.0)], 1).expect("first call");
    let second = call_feval_fixture(&runtime, f, &[Value::Num(4.0)], 1).expect("second call");

    assert_eq!(first, Value::Num(5.0));
    assert_eq!(second, Value::Num(5.0));
    assert_eq!(*counter.lock().unwrap(), 1);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn nan_inputs_match_existing_cache_entry() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    reset_memoize_registry_for_test();
    let counter = Arc::new(Mutex::new(0usize));
    let _guard = crate::user_functions::install_semantic_function_invoker(Some(counting_invoker(
        Arc::clone(&counter),
    )))
    .expect("call-port scope");
    let (f, _bound) = memoized();
    let runtime = exact_memoized_runtime();

    let _ =
        call_feval_fixture(&runtime, f.clone(), &[Value::Num(f64::NAN)], 1).expect("first call");
    let _ = call_feval_fixture(&runtime, f, &[Value::Num(f64::NAN)], 1).expect("second call");

    assert_eq!(*counter.lock().unwrap(), 1);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn requested_output_count_is_part_of_cache_key() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_memoize_registry_for_test();
    let counter = Arc::new(Mutex::new(0usize));
    let _guard = crate::user_functions::install_semantic_function_invoker(Some(counting_invoker(
        Arc::clone(&counter),
    )))
    .expect("call-port scope");
    let (f, _bound) = memoized();
    let runtime = exact_memoized_runtime();
    let _caller = crate::output_count::push_output_count(Some(7)).expect("output-count scope");
    for _ in 0..2 {
        for (count, expected) in [
            (1, Value::Num(3.0)),
            (
                2,
                Value::output_list(vec![Value::Num(3.0), Value::Num(4.0)]),
            ),
            (0, Value::output_list(Vec::new())),
        ] {
            let output = call_feval_fixture(&runtime, f.clone(), &[Value::Num(2.0)], count)
                .expect("requested outputs");
            assert_eq!(output, expected, "requested {count} outputs");
            assert_eq!(crate::output_count::current_output_count(), Some(7));
        }
        assert_eq!(*counter.lock().unwrap(), 3);
    }
}

#[test]
fn feval_invalid_count_has_no_effect_and_shortage_is_not_cached_or_replayed() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_memoize_registry_for_test();
    let counter = Arc::new(Mutex::new(0usize));
    let _guard = crate::user_functions::install_semantic_function_invoker(Some(counting_invoker(
        Arc::clone(&counter),
    )))
    .expect("call-port scope");
    let (f, _bound) = memoized();
    let _caller = crate::output_count::push_output_count(Some(7)).expect("output-count scope");
    let runtime = exact_memoized_runtime();
    let invalid = call_feval_fixture(
        &runtime,
        f.clone(),
        &[Value::Num(2.0)],
        runmat_value::MAX_VALUE_SEQUENCE_OUTPUTS + 1,
    )
    .unwrap_err();
    assert_eq!(
        invalid.identifier(),
        Some("RunMat:OutputSequenceLimitExceeded")
    );
    assert_eq!(*counter.lock().unwrap(), 0);
    assert_eq!(crate::output_count::current_output_count(), Some(7));
    for expected_calls in 1..=2 {
        // Owner-local cache test: the unit binary can contain another
        // runtime's inventory wrappers with independent invoker TLS.
        // Public dispatch is covered by memoize_feval_contract instead.
        let error = {
            let _requested =
                crate::output_count::push_output_count(Some(3)).expect("output-count scope");
            let Value::HandleObject(handle) = &f else {
                panic!("memoized handle")
            };
            block_on(call_memoized(
                Some(&runtime),
                handle,
                Value::Cell(CellArray::new(vec![Value::Num(2.0)], 1, 1).unwrap()),
            ))
            .unwrap_err()
        };
        assert_eq!(
            error.identifier(),
            Some("RunMat:CommaSeparatedListOutputShortage")
        );
        assert_eq!(*counter.lock().unwrap(), expected_calls);
        assert_eq!(crate::output_count::current_output_count(), Some(7));
        let Value::HandleObject(handle) = &f else {
            panic!("memoized handle")
        };
        let cached = runmat_gc::gc_with_value(&handle.target, |target| {
            let Value::Object(object) = target else {
                panic!("memoized target")
            };
            object_cache(object).unwrap().len()
        })
        .unwrap();
        assert_eq!(
            cached, 0,
            "failed output selection must not publish a cache entry"
        );
    }
}

#[test]
fn cancelled_memoized_feval_restores_output_scope_without_publishing() {
    use std::future::Future;
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_memoize_registry_for_test();
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    let _entry = runtime.enter();
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let binding = crate::user_functions::test_support::exact_local_binding(&runtime, 42);
    let _bound = crate::user_functions::test_support::install_bound_forwarder(binding.clone());
    let counter = Arc::new(Mutex::new(0usize));
    let observed = Arc::clone(&counter);
    let _guard = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
        move |_function, _args, requested| {
            let counter = Arc::clone(&observed);
            Box::pin(async move {
                assert_eq!(requested, 2);
                *counter.lock().unwrap() += 1;
                futures::future::pending().await
            })
        },
    )))
    .expect("call-port scope");
    let f = block_on(memoize_builtin(
        None,
        crate::user_functions::test_support::exact_local_value("step", binding),
    ))
    .expect("memoized function");
    let _caller = crate::output_count::push_output_count(Some(7)).expect("output-count scope");
    let args = [Value::Num(2.0)];
    let mut future = Box::pin(
        runtime.scope(async { crate::call_feval_async_with_outputs(f.clone(), &args, 2).await }),
    );
    let waker = futures::task::noop_waker();
    let first_poll = future
        .as_mut()
        .poll(&mut std::task::Context::from_waker(&waker));
    assert!(
        first_poll.is_pending(),
        "public feval returned {first_poll:?}"
    );
    assert_eq!(*counter.lock().unwrap(), 1);
    drop(future);
    assert_eq!(crate::output_count::current_output_count(), Some(7));
    let Value::HandleObject(handle) = f else {
        panic!("memoized handle")
    };
    let cached = runmat_gc::gc_with_value(&handle.target, |target| {
        let Value::Object(object) = target else {
            panic!("memoized target")
        };
        object_cache(object).unwrap().len()
    })
    .unwrap();
    assert_eq!(cached, 0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn disabled_memoized_function_bypasses_cache_and_stats() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    reset_memoize_registry_for_test();
    let counter = Arc::new(Mutex::new(0usize));
    let _guard = crate::user_functions::install_semantic_function_invoker(Some(counting_invoker(
        Arc::clone(&counter),
    )))
    .expect("call-port scope");
    let (f, _bound) = memoized();
    let runtime = exact_memoized_runtime();
    let Value::HandleObject(handle) = &f else {
        panic!("expected handle")
    };
    set_handle_property(handle, ENABLED_PROPERTY, Value::Bool(false));

    let _ = call_feval_fixture(&runtime, f.clone(), &[Value::Num(4.0)], 1).expect("first call");
    let _ = call_feval_fixture(&runtime, f.clone(), &[Value::Num(4.0)], 1).expect("second call");
    let stats = block_on(stats_builtin(None, f)).expect("stats");
    let cache = cache_entries(&stats);

    assert_eq!(*counter.lock().unwrap(), 2);
    assert_eq!(cache.fields.get("TotalMisses"), Some(&Value::Num(0.0)));
    assert_eq!(cache.fields.get("TotalHits"), Some(&Value::Num(0.0)));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn cache_size_evicts_oldest_entries() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    reset_memoize_registry_for_test();
    let counter = Arc::new(Mutex::new(0usize));
    let _guard = crate::user_functions::install_semantic_function_invoker(Some(counting_invoker(
        Arc::clone(&counter),
    )))
    .expect("call-port scope");
    let (f, _bound) = memoized();
    let runtime = exact_memoized_runtime();
    let Value::HandleObject(handle) = &f else {
        panic!("expected handle")
    };
    set_handle_property(handle, CACHE_SIZE_PROPERTY, Value::Num(2.0));

    for value in [1.0, 2.0, 3.0] {
        let _ = call_feval_fixture(&runtime, f.clone(), &[Value::Num(value)], 1).expect("call");
    }
    let _ = call_feval_fixture(&runtime, f.clone(), &[Value::Num(1.0)], 1).expect("evicted call");
    let stats = block_on(stats_builtin(None, f)).expect("stats");
    let cache = cache_entries(&stats);

    let Some(Value::Cell(inputs)) = cache.fields.get("Inputs") else {
        panic!("expected Inputs cell")
    };
    assert_eq!(inputs.data().len(), 2);
    assert_eq!(*counter.lock().unwrap(), 4);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn clear_cache_and_clear_all_reset_counters() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    reset_memoize_registry_for_test();
    let counter = Arc::new(Mutex::new(0usize));
    let _guard = crate::user_functions::install_semantic_function_invoker(Some(counting_invoker(
        Arc::clone(&counter),
    )))
    .expect("call-port scope");
    let (f, _bound) = memoized();
    let runtime = exact_memoized_runtime();

    {
        let _outputs = crate::output_count::push_output_count(Some(1)).expect("output-count scope");
        let err = block_on(clear_cache_builtin(None, f.clone())).unwrap_err();
        assert_eq!(err.identifier(), Some("RunMat:clearCache:TooManyOutputs"));
    }

    let _ = call_feval_fixture(&runtime, f.clone(), &[Value::Num(8.0)], 1).expect("first call");
    let _ = call_feval_fixture(&runtime, f.clone(), &[Value::Num(8.0)], 1).expect("second call");
    block_on(clear_cache_builtin(None, f.clone())).expect("clear cache");
    let stats = block_on(stats_builtin(None, f.clone())).expect("stats");
    let cache = cache_entries(&stats);
    assert_eq!(cache.fields.get("TotalHits"), Some(&Value::Num(0.0)));
    assert_eq!(cache.fields.get("TotalMisses"), Some(&Value::Num(0.0)));

    let _ = call_feval_fixture(&runtime, f.clone(), &[Value::Num(8.0)], 1).expect("after clear");
    block_on(clear_all_memoized_caches_builtin(None)).expect("clear all");
    let stats = block_on(stats_builtin(None, f)).expect("stats after all");
    let cache = cache_entries(&stats);
    assert_eq!(cache.fields.get("TotalMisses"), Some(&Value::Num(0.0)));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn rejects_non_function_handle() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_memoize_registry_for_test();
    let err = block_on(memoize_builtin(None, Value::Num(1.0))).expect_err("expected error");
    assert_eq!(err.identifier(), Some("RunMat:memoize:InvalidFunction"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn invalid_cache_size_errors_before_dispatch() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    reset_memoize_registry_for_test();
    let (f, _bound) = memoized();
    let runtime = exact_memoized_runtime();
    let Value::HandleObject(handle) = &f else {
        panic!("expected handle")
    };
    set_handle_property(handle, CACHE_SIZE_PROPERTY, Value::Num(0.0));

    let err = call_feval_fixture(&runtime, f, &[Value::Num(4.0)], 1)
        .expect_err("expected cache size error");

    assert_eq!(err.identifier(), Some("RunMat:memoize:InvalidCacheSize"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn cache_size_rejects_unrepresentable_double_boundary_before_cast() {
    let boundary = if usize::BITS == 64 {
        usize::MAX as f64
    } else {
        (usize::MAX as f64) + 1.0
    };

    let err = parse_cache_size(Some(&Value::Num(boundary))).expect_err("boundary rejected");
    assert_eq!(err.identifier(), Some("RunMat:memoize:InvalidCacheSize"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn member_access_returns_properties_and_stats() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_memoize_registry_for_test();
    let (f, _bound) = memoized();

    let enabled = block_on(memoized_subsref_builtin(
        f.clone(),
        OBJECT_INDEX_MEMBER.to_string(),
        Value::String(ENABLED_PROPERTY.to_string().into()),
    ))
    .expect("enabled");
    let stats = block_on(memoized_subsref_builtin(
        f,
        OBJECT_INDEX_MEMBER.to_string(),
        Value::String("stats".to_string().into()),
    ))
    .expect("stats");

    assert_eq!(enabled.value(), &Value::Bool(true));
    assert!(matches!(stats.value(), Value::Struct(_)));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn internal_cache_property_is_not_exposed_as_public_member() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_memoize_registry_for_test();
    let (f, _bound) = memoized();

    let err = block_on(memoized_subsref_builtin(
        f,
        OBJECT_INDEX_MEMBER.to_string(),
        Value::String(CACHE_PROPERTY.to_string().into()),
    ))
    .expect_err("internal cache property should not be public");

    assert_eq!(err.identifier(), Some("RunMat:memoize:InvalidIndex"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn invalidated_memoized_handle_is_rejected() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_memoize_registry_for_test();
    let (f, _bound) = memoized();
    let Value::HandleObject(handle) = &f else {
        panic!("expected handle")
    };
    assert!(crate::set_handle_valid(handle, false));

    let err = block_on(stats_builtin(None, f)).expect_err("invalid handle should fail");

    assert_eq!(err.identifier(), Some("RunMat:memoize:InvalidObject"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn handle_valued_outputs_are_reported_from_object_backed_cache() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let _lock = MEMOIZE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    reset_memoize_registry_for_test();
    let _guard =
        crate::user_functions::install_semantic_function_invoker(Some(echo_first_invoker()))
            .expect("call-port scope");
    let (f, _bound) = memoized();
    let runtime = exact_memoized_runtime();
    let payload_target = runmat_gc::gc_allocate(Value::Object(ObjectInstance::new(
        "PayloadHandle".to_string(),
    )))
    .expect("payload allocation");
    let payload = Value::HandleObject(HandleRef {
        class_name: "PayloadHandle".into(),
        target: payload_target,
        valid: true,
    });

    let result = call_feval_fixture(&runtime, f.clone(), std::slice::from_ref(&payload), 1)
        .expect("memoized handle output");
    let stats = block_on(stats_builtin(None, f)).expect("stats");
    let cache = cache_entries(&stats);
    let Some(Value::Cell(outputs)) = cache.fields.get("Outputs") else {
        panic!("expected Outputs cell")
    };
    let Some(Value::Cell(first_entry_outputs)) = outputs.data().first() else {
        panic!("expected first cached output cell")
    };

    assert_eq!(result, payload);
    assert_eq!(first_entry_outputs.data().first(), Some(&payload));
}

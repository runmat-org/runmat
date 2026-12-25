//! MATLAB-compatible `memoize` and `MemoizedFunction` support.
pub use runmat_builtins::{
    CLEAR_ALL_MEMOIZED_CACHES_DESCRIPTOR, CLEAR_ALL_MEMOIZED_CACHES_ERROR_TOO_MANY_OUTPUTS,
    CLEAR_CACHE_DESCRIPTOR, CLEAR_CACHE_ERROR_TOO_MANY_OUTPUTS, MEMOIZE_DESCRIPTOR,
    MEMOIZE_ERROR_GC, MEMOIZE_ERROR_INVALID_CACHE_SIZE, MEMOIZE_ERROR_INVALID_FUNCTION,
    MEMOIZE_ERROR_INVALID_INDEX, MEMOIZE_ERROR_INVALID_OBJECT, MEMOIZE_ERROR_TOO_MANY_OUTPUTS,
    MEMOIZE_INTEGER_AUDIT, STATS_DESCRIPTOR, STATS_ERROR_TOO_MANY_OUTPUTS,
};
use runmat_types::MemberAccess;

use std::cell::RefCell;
use std::collections::HashMap;

#[cfg(test)]
use once_cell::sync::Lazy;
#[cfg(test)]
use std::sync::Mutex;

use runmat_builtins::BuiltinErrorDescriptor;
#[cfg(test)]
use runmat_builtins::BuiltinIntegerAuditKind;
use runmat_macros::runtime_builtin;
use runmat_value::{
    CellArray, ComplexTensor, HandleRef, IntValue, LogicalArray, NumericScalar, ObjectInstance,
    OutputListStorage, SharedShape, SparseTensor, StringArray, StructValue, Tensor, Value,
};

use crate::{
    build_runtime_error, builtins::common::tensor, BuiltinResult, RuntimeError,
    OBJECT_SUBSREF_METHOD,
};

pub(crate) use runmat_builtins::MEMOIZED_FUNCTION_CLASS;

const FUNCTION_PROPERTY: &str = "Function";
const ENABLED_PROPERTY: &str = "Enabled";
const CACHE_SIZE_PROPERTY: &str = "CacheSize";
const CACHE_PROPERTY: &str = "__runmat_memoize_cache";
const TOTAL_HITS_PROPERTY: &str = "__runmat_memoize_total_hits";
const TOTAL_MISSES_PROPERTY: &str = "__runmat_memoize_total_misses";
const DEFAULT_CACHE_SIZE: usize = 10;

#[cfg(test)]
mod scoped_cache_tests {
    use super::*;
    use crate::execution::{scoped_callable, RootedValueSequence};
    use std::ops::ControlFlow;

    #[test]
    fn cache_hit_cannot_revive_an_expired_scoped_evaluator() {
        let _lock = MEMOIZE_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let payload = || Value::Cell(CellArray::new(vec![Value::Num(3.0)], 1, 1).unwrap());
        let mut calls = 0;
        let result = futures::executor::block_on(scoped_callable::drive(
            None,
            None,
            |handle, _| {
                Ok(async move {
                    let wrapper =
                        memoize_builtin(None, Value::ScopedFunctionHandle(handle)).await?;
                    let rooted = crate::execution::RootedValue::new(wrapper)
                        .map_err(|error| error.into_runtime_error())?;
                    let handle = memoized_handle(rooted.value())?;
                    for _ in 0..2 {
                        let result = call_memoized(None, handle, payload()).await?;
                        assert_eq!(result.value(), &Value::Num(9.0));
                    }
                    RootedValueSequence::new(
                        runmat_value::ValueSequence::single(rooted.value().clone())
                            .map_err(crate::sequence::sequence_error_to_runtime)?,
                    )
                    .map_err(|error| error.into_runtime_error())
                })
            },
            async |_| {
                calls += 1;
                Ok(ControlFlow::<(), _>::Continue(
                    RootedValueSequence::new(
                        runmat_value::ValueSequence::single(Value::Num(9.0))
                            .map_err(crate::sequence::sequence_error_to_runtime)?,
                    )
                    .map_err(|error| error.into_runtime_error())?,
                ))
            },
        ))
        .unwrap();
        let ControlFlow::Continue(result) = result else {
            panic!("completed child")
        };
        assert_eq!(calls, 1, "the second live call used the existing cache");
        let handle = memoized_handle(&result.as_slice()[0]).unwrap();
        let error =
            futures::executor::block_on(call_memoized(None, handle, payload())).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:ScopedCallable:Expired"));
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        assert_eq!(calls, 1);
    }
}

#[cfg(test)]
pub(crate) static MEMOIZE_TEST_LOCK: Lazy<Mutex<()>> = Lazy::new(|| Mutex::new(()));

#[derive(Debug, Clone)]
struct MemoizedCacheEntry {
    inputs: OutputListStorage,
    nargout: usize,
    output: Value,
    hit_count: usize,
}

thread_local! {
    static MEMOIZE_REGISTRY: RefCell<HashMap<String, runmat_gc::GcHandle>> = RefCell::new(HashMap::new());
}

pub use runmat_builtins::MEMOIZED_SUBSREF_DESCRIPTOR;

/// The memoized functions this thread knows, by name.
pub(crate) type KnownFunctions = HashMap<String, runmat_gc::GcHandle>;

pub(crate) fn replace_known(known: KnownFunctions) -> KnownFunctions {
    MEMOIZE_REGISTRY.with(|registry| registry.replace(known))
}

#[runtime_builtin(
    name = "memoize",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::memoize"
)]
pub(crate) async fn memoize_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    function: Value,
) -> BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs(
        &MEMOIZE_DESCRIPTOR,
        &MEMOIZE_ERROR_TOO_MANY_OUTPUTS,
        "memoize",
    )?;
    let function = canonicalize_memoized_function(function, runtime.as_ref())?;
    ensure_memoized_function_class_registered();
    let key = function_key(&function);

    MEMOIZE_REGISTRY.with(|registry| {
        let mut registry = registry.borrow_mut();
        if let Some(target) = registry.get(&key).copied() {
            let existing = runmat_gc::gc_with_value(&target, |target_value| {
                matches!(
                    target_value,
                    Value::Object(object)
                        if object.class_name().is(MEMOIZED_FUNCTION_CLASS)
                            && object.property(FUNCTION_PROPERTY) == Some(&function)
                            && matches!(
                                object.property(crate::HANDLE_VALID_FLAG_PROPERTY),
                                Some(Value::Bool(true))
                            )
                )
            })
            .unwrap_or(false);
            if existing {
                return Ok(handle_from_target(target));
            }
            registry.remove(&key);
        }

        let mut object = runmat_value::UnboundedObjectBuilder::new(MEMOIZED_FUNCTION_CLASS);
        object.insert(FUNCTION_PROPERTY.to_string(), function.clone());
        object.insert(ENABLED_PROPERTY.to_string(), Value::Bool(true));
        object.insert(
            CACHE_SIZE_PROPERTY.to_string(),
            Value::Num(DEFAULT_CACHE_SIZE as f64),
        );
        object.insert(
            crate::HANDLE_VALID_FLAG_PROPERTY.to_string(),
            Value::Bool(true),
        );
        object.insert(CACHE_PROPERTY.to_string(), empty_cache_value()?);
        object.insert(TOTAL_HITS_PROPERTY.to_string(), Value::Num(0.0));
        object.insert(TOTAL_MISSES_PROPERTY.to_string(), Value::Num(0.0));

        let target = runmat_gc::gc_allocate(Value::Object(object.finish()))
            .map_err(|err| memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}")))?;
        let handle = handle_from_target(target);
        registry.insert(key, target);
        Ok(handle)
    })
}

#[runtime_builtin(
    name = "MemoizedFunction.subsref",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::memoize"
)]
pub(crate) async fn memoized_subsref_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    receiver: Value,
    subscript: Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    let path = crate::object::indexing::parse_standard_substruct(&subscript)?;
    let read_runtime = runtime.clone();
    let read_first = move |receiver, step| memoized_read_step(read_runtime, receiver, step);
    match runtime.as_ref() {
        Some(runtime) => {
            crate::object::protocol::execute_owned_subsref_in_context(
                runtime, receiver, path, read_first, None,
            )
            .await
        }
        None => {
            crate::object::protocol::execute_owned_subsref(receiver, path, read_first, None).await
        }
    }
}

async fn memoized_read_step(
    runtime: Option<crate::context::RuntimeContext>,
    receiver: Value,
    step: crate::object::indexing::ObjectSubscript,
) -> BuiltinResult<crate::execution::RootedValue> {
    let payload = step.selector_value()?;
    let handle = memoized_handle(&receiver)?;
    match step.kind() {
        crate::object::indexing::ObjectIndexKind::Paren => {
            call_memoized(runtime.as_ref(), handle, payload).await
        }
        crate::object::indexing::ObjectIndexKind::Member => {
            crate::execution::RootedValue::new(memoized_member(handle, payload)?)
                .map_err(|error| error.into_runtime_error())
        }
        crate::object::indexing::ObjectIndexKind::Brace => Err(memoize_error(
            &MEMOIZE_ERROR_INVALID_INDEX,
            "memoize: brace indexing is not supported",
        )),
    }
}

#[runtime_builtin(
    name = "clearCache",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::memoize"
)]
pub(crate) async fn clear_cache_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    receiver: Value,
) -> BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs(
        &CLEAR_CACHE_DESCRIPTOR,
        &CLEAR_CACHE_ERROR_TOO_MANY_OUTPUTS,
        "clearCache",
    )?;
    let handle = memoized_handle(&receiver)?;
    preflight_cache_owner(runtime.as_ref(), "clearCache")?;
    clear_cache_for_handle(handle)?;
    Ok(Value::Num(0.0))
}

#[runtime_builtin(
    name = "stats",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::memoize"
)]
pub(crate) async fn stats_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    receiver: Value,
) -> BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs(
        &STATS_DESCRIPTOR,
        &STATS_ERROR_TOO_MANY_OUTPUTS,
        "stats",
    )?;
    let handle = memoized_handle(&receiver)?;
    preflight_cache_owner(runtime.as_ref(), "stats")?;
    stats_for_handle(handle)
}

#[runtime_builtin(
    name = "clearAllMemoizedCaches",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::introspection::memoize"
)]
pub(crate) async fn clear_all_memoized_caches_builtin(
    runtime: Option<crate::context::RuntimeContext>,
) -> BuiltinResult<Value> {
    crate::output_count::validate_bounded_outputs(
        &CLEAR_ALL_MEMOIZED_CACHES_DESCRIPTOR,
        &CLEAR_ALL_MEMOIZED_CACHES_ERROR_TOO_MANY_OUTPUTS,
        "clearAllMemoizedCaches",
    )?;
    preflight_cache_owner(runtime.as_ref(), "clearAllMemoizedCaches")?;
    MEMOIZE_REGISTRY.with(|registry| -> BuiltinResult<()> {
        let mut registry = registry.borrow_mut();
        let mut failure = None;
        registry.retain(|_, target| {
            if failure.is_some() {
                return true;
            }
            match runmat_gc::gc_with_value_mut(target, |target_value| -> BuiltinResult<bool> {
                let Value::Object(object) = target_value else {
                    return Ok(false);
                };
                if !object.class_name().is(MEMOIZED_FUNCTION_CLASS) {
                    return Ok(false);
                }
                edit_memoized_object(target_value, reset_object_cache)?;
                Ok(true)
            }) {
                Ok(Ok(retain)) => retain,
                Ok(Err(error)) => {
                    failure = Some(error);
                    true
                }
                Err(runmat_gc::GcError::InvalidPointer(_)) => false,
                Err(source) => {
                    failure = Some(
                        crate::build_runtime_error(format!(
                            "{}: {source}",
                            MEMOIZE_ERROR_GC.message
                        ))
                        .with_builtin("clearAllMemoizedCaches")
                        .with_identifier(
                            MEMOIZE_ERROR_GC
                                .identifier
                                .expect("canonical GC identifier"),
                        )
                        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                        .with_source(source)
                        .build(),
                    );
                    true
                }
            }
        });
        match failure {
            Some(mut error) => {
                error.gpu_gather_retry = crate::GpuGatherRetry::Never;
                Err(error)
            }
            None => Ok(()),
        }
    })?;
    Ok(Value::Num(0.0))
}

/// No finite cache/snapshot owner exists yet. Refuse before callable
/// canonicalization, registry lookup or mutation rather than borrow ambient
/// allocation authority or publish an uncharged cache object.
fn preflight_cache_owner(
    runtime: Option<&crate::context::RuntimeContext>,
    builtin: &'static str,
) -> BuiltinResult<()> {
    use crate::context::host_allocation::{
        host_allocation_runtime_error, HostAllocationError, HostAllocationPolicy,
        HostAllocationReceipt,
    };
    let error = |source| {
        let mut error = host_allocation_runtime_error(
            runtime,
            "RunMat:memoize:HostAllocation",
            "memoized cache requires complete finite ownership",
            source,
        );
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        crate::builtins::common::map_control_flow_with_builtin(error, builtin)
    };
    if HostAllocationReceipt::policy(runtime).map_err(error)? == HostAllocationPolicy::Managed {
        return Err(error(HostAllocationError::MissingManagedOwner));
    }
    if runtime.is_some_and(crate::context::RuntimeContext::is_cancelled) {
        return Err(error(HostAllocationError::Cancelled));
    }
    Ok(())
}

fn ensure_memoized_function_class_registered() {
    if crate::class_registry::get_class(&MEMOIZED_FUNCTION_CLASS.owned()).is_some() {
        return;
    }

    let mut properties = HashMap::new();
    for (name, set_access, default_value) in [
        (FUNCTION_PROPERTY, MemberAccess::Private, None),
        (
            ENABLED_PROPERTY,
            MemberAccess::Public,
            Some(Value::Bool(true)),
        ),
        (
            CACHE_SIZE_PROPERTY,
            MemberAccess::Public,
            Some(Value::Num(DEFAULT_CACHE_SIZE as f64)),
        ),
    ] {
        properties.insert(
            name.into(),
            crate::class_registry::RuntimeProperty {
                display: None,
                name: name.into(),
                is_static: false,
                is_constant: false,
                is_dependent: false,
                get_access: MemberAccess::Public,
                set_access,
                default_value,
            },
        );
    }

    let mut methods = HashMap::new();
    for (method_name, function_name) in [
        (OBJECT_SUBSREF_METHOD, "MemoizedFunction.subsref"),
        (
            runmat_types::StaticMethodName::new("clearCache"),
            "clearCache",
        ),
        (runmat_types::StaticMethodName::new("stats"), "stats"),
    ] {
        methods.insert(
            method_name.into(),
            crate::class_registry::RuntimeMethod {
                display: None,
                name: method_name.into(),
                is_static: false,
                is_abstract: false,
                is_sealed: false,
                access: MemberAccess::Public,
                function_name: function_name.into(),
                implicit_class_argument: None,
                role: runmat_types::ClassMethodRole::Ordinary,
            },
        );
    }

    crate::class_registry::register_builtin_class(
        MEMOIZED_FUNCTION_CLASS,
        crate::class_registry::RuntimeClass {
            display: None,
            events: Default::default(),
            name: MEMOIZED_FUNCTION_CLASS.into(),
            parent: Some(runmat_types::standard::HANDLE.into()),
            properties,
            methods,
        },
    );
}

fn canonicalize_memoized_function(
    function: Value,
    runtime: Option<&crate::context::RuntimeContext>,
) -> BuiltinResult<Value> {
    match function {
        Value::ScopedFunctionHandle(_)
        | Value::FunctionHandle(_)
        | Value::ExternalFunctionHandle(_)
        | Value::MethodFunctionHandle(_)
        | Value::BoundFunctionHandle(_)
        | Value::Closure(_) => {
            preflight_cache_owner(runtime, "memoize")?;
            crate::canonicalize_callback_handle_for_semantic_resolution(function)
        }
        _ => Err(memoize_error(
            &MEMOIZE_ERROR_INVALID_FUNCTION,
            MEMOIZE_ERROR_INVALID_FUNCTION.message,
        )),
    }
}

fn handle_from_target(target: runmat_gc::GcHandle) -> Value {
    Value::HandleObject(HandleRef {
        class_name: MEMOIZED_FUNCTION_CLASS.into(),
        target,
        valid: true,
    })
}

fn memoized_handle(value: &Value) -> BuiltinResult<&HandleRef> {
    match value {
        Value::HandleObject(handle)
            if handle.class_name == MEMOIZED_FUNCTION_CLASS && crate::is_handle_valid(handle) =>
        {
            Ok(handle)
        }
        Value::HandleObject(handle) if handle.class_name == MEMOIZED_FUNCTION_CLASS => {
            Err(memoize_error(
                &MEMOIZE_ERROR_INVALID_OBJECT,
                "memoize: MemoizedFunction handle is invalid",
            ))
        }
        other => Err(memoize_error(
            &MEMOIZE_ERROR_INVALID_OBJECT,
            format!(
                "memoize: expected MemoizedFunction object, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn memoized_state(handle: &HandleRef) -> BuiltinResult<(Value, bool, usize)> {
    runmat_gc::gc_with_value(&handle.target, |target| match target {
        Value::Object(object) if object.class_name().is(MEMOIZED_FUNCTION_CLASS) => {
            let function = object.property(FUNCTION_PROPERTY).cloned().ok_or_else(|| {
                memoize_error(
                    &MEMOIZE_ERROR_INVALID_OBJECT,
                    "memoize: missing Function property",
                )
            })?;
            let enabled = match object.property(ENABLED_PROPERTY) {
                Some(Value::Bool(value)) => *value,
                Some(Value::Num(value)) => *value != 0.0,
                Some(Value::Int(value)) => !value.is_zero(),
                Some(Value::LogicalArray(array)) if array.data.len() == 1 => array.data[0] != 0,
                Some(Value::Tensor(tensor)) if tensor::is_scalar_tensor(tensor) => {
                    if let Some(storage) = tensor.integer_storage() {
                        !storage.value_at(0).is_some_and(|value| value.is_zero())
                    } else {
                        tensor::tensor_value_f64(tensor, 0) != 0.0
                    }
                }
                _ => true,
            };
            let cache_size = parse_cache_size(object.property(CACHE_SIZE_PROPERTY))?;
            Ok((function, enabled, cache_size))
        }
        _ => Err(memoize_error(
            &MEMOIZE_ERROR_INVALID_OBJECT,
            "memoize: invalid object target",
        )),
    })
    .map_err(|err| memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}")))?
}

fn parse_cache_size(value: Option<&Value>) -> BuiltinResult<usize> {
    if let Some(Value::Int(v)) = value {
        return v.try_to_usize().filter(|value| *value >= 1).ok_or_else(|| {
            memoize_error(
                &MEMOIZE_ERROR_INVALID_CACHE_SIZE,
                MEMOIZE_ERROR_INVALID_CACHE_SIZE.message,
            )
        });
    }
    if let Some(Value::Tensor(t)) = value {
        if tensor::is_scalar_tensor(t) {
            if let Some(storage) = t.integer_storage() {
                return storage
                    .value_at(0)
                    .and_then(|value| value.try_to_usize())
                    .filter(|value| *value >= 1)
                    .ok_or_else(|| {
                        memoize_error(
                            &MEMOIZE_ERROR_INVALID_CACHE_SIZE,
                            MEMOIZE_ERROR_INVALID_CACHE_SIZE.message,
                        )
                    });
            }
        }
    }
    let numeric = match value {
        Some(Value::Num(v)) => *v,
        Some(Value::Tensor(t)) if tensor::is_scalar_tensor(t) => tensor::tensor_value_f64(t, 0),
        Some(Value::LogicalArray(a)) if a.data.len() == 1 => a.data[0] as f64,
        Some(Value::Bool(v)) => {
            if *v {
                1.0
            } else {
                0.0
            }
        }
        None => DEFAULT_CACHE_SIZE as f64,
        _ => {
            return Err(memoize_error(
                &MEMOIZE_ERROR_INVALID_CACHE_SIZE,
                MEMOIZE_ERROR_INVALID_CACHE_SIZE.message,
            ))
        }
    };
    if !numeric.is_finite() || numeric < 1.0 || numeric.fract() != 0.0 {
        return Err(memoize_error(
            &MEMOIZE_ERROR_INVALID_CACHE_SIZE,
            MEMOIZE_ERROR_INVALID_CACHE_SIZE.message,
        ));
    }
    if numeric > usize::MAX as f64 || (usize::BITS == 64 && numeric == usize::MAX as f64) {
        return Err(memoize_error(
            &MEMOIZE_ERROR_INVALID_CACHE_SIZE,
            MEMOIZE_ERROR_INVALID_CACHE_SIZE.message,
        ));
    }
    Ok(numeric as usize)
}

async fn call_memoized(
    runtime: Option<&crate::context::RuntimeContext>,
    handle: &HandleRef,
    payload: Value,
) -> BuiltinResult<crate::execution::RootedValue> {
    let Value::Cell(cell) = payload else {
        return Err(memoize_error(
            &MEMOIZE_ERROR_INVALID_INDEX,
            "memoize: function invocation payload must be a cell array",
        ));
    };
    let args = cell.data_owner().clone();
    let requested_outputs = crate::current_requested_outputs();
    let (function, enabled, cache_size) = memoized_state(handle)?;

    // A cache hit must not revive an escaped invocation-scoped capability or
    // bypass its original-owner/cancellation/finite-policy admission.
    if let Value::ScopedFunctionHandle(handle) = &function {
        crate::execution::scoped_callable::validate_target(runtime, handle)?;
    }

    if enabled {
        if let Some(output) = take_cache_hit(handle, &args, requested_outputs, cache_size)? {
            return crate::execution::RootedValue::new(output)
                .map_err(|error| error.into_runtime_error());
        }
    }

    let output = match runtime {
        Some(runtime) => {
            crate::call_feval_async_with_outputs_in_context(
                runtime,
                function,
                &args,
                requested_outputs,
            )
            .await?
        }
        None => crate::call_feval_async_with_outputs(function, &args, requested_outputs).await?,
    };
    // Validate the requested prefix before publishing a cache entry. The
    // callable has already run exactly once; an output shortage is not cached.
    use crate::sequence::ResolveValueSequence;
    output.try_map_owned(
        |output| {
            let outputs = crate::call::arguments::adapt_legacy_builtin_result(output)?.resolve(
                runmat_types::SequenceUse::SelectPrefix {
                    count: requested_outputs,
                },
                crate::sequence::SequenceResolutionContext::default(),
            )?;
            let output = if requested_outputs == 1 {
                crate::sequence::into_first_output(outputs)?.expect("one memoized output")
            } else {
                Value::OutputList(outputs)
            };
            if enabled {
                store_cache_miss(handle, args, requested_outputs, output.clone(), cache_size)?;
            }
            Ok(output)
        },
        |error| error.into_runtime_error(),
    )
}

fn take_cache_hit(
    handle: &HandleRef,
    args: &[Value],
    requested_outputs: usize,
    cache_size: usize,
) -> BuiltinResult<Option<Value>> {
    runmat_gc::gc_with_value_mut(&handle.target, |target| -> BuiltinResult<Option<Value>> {
        edit_memoized_object(target, |object| {
            let mut cache = object_cache_value(object.property(CACHE_PROPERTY))?;
            trim_cache(&mut cache, cache_size);
            let mut hit = None;
            for entry in &mut cache {
                if entry.nargout == requested_outputs && values_equal_for_cache(&entry.inputs, args)
                {
                    entry.hit_count = entry.hit_count.saturating_add(1);
                    hit = Some(entry.output.clone());
                    break;
                }
            }
            if hit.is_some() {
                increment_counter(object, TOTAL_HITS_PROPERTY)?;
            }
            set_object_cache(object, cache)?;
            Ok(hit)
        })
    })
    .map_err(|err| memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}")))?
}

fn store_cache_miss(
    handle: &HandleRef,
    args: OutputListStorage,
    requested_outputs: usize,
    output: Value,
    cache_size: usize,
) -> BuiltinResult<()> {
    runmat_gc::gc_with_value_mut(&handle.target, |target| -> BuiltinResult<()> {
        edit_memoized_object(target, |object| {
            let mut cache = object_cache_value(object.property(CACHE_PROPERTY))?;
            increment_counter(object, TOTAL_MISSES_PROPERTY)?;
            cache.push(MemoizedCacheEntry {
                inputs: args,
                nargout: requested_outputs,
                output,
                hit_count: 0,
            });
            trim_cache(&mut cache, cache_size);
            set_object_cache(object, cache)?;
            Ok(())
        })
    })
    .map_err(|err| memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}")))?
}

fn trim_cache(cache: &mut Vec<MemoizedCacheEntry>, cache_size: usize) {
    if cache.len() > cache_size {
        let remove = cache.len() - cache_size;
        cache.drain(0..remove);
    }
}

fn memoized_member(handle: &HandleRef, payload: Value) -> BuiltinResult<Value> {
    let member = member_name(payload)?;
    match member.as_str() {
        "stats" => stats_for_handle(handle),
        "clearCache" => {
            clear_cache_for_handle(handle)?;
            Ok(Value::Num(0.0))
        }
        FUNCTION_PROPERTY | ENABLED_PROPERTY | CACHE_SIZE_PROPERTY => {
            runmat_gc::gc_with_value(&handle.target, |target| match target {
                Value::Object(object) => object.property(member.as_str()).cloned(),
                _ => None,
            })
            .map_err(|err| memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}")))?
            .ok_or_else(|| {
                memoize_error(
                    &MEMOIZE_ERROR_INVALID_INDEX,
                    format!("memoize: unknown MemoizedFunction member '{member}'"),
                )
            })
        }
        _ => Err(memoize_error(
            &MEMOIZE_ERROR_INVALID_INDEX,
            format!("memoize: unknown MemoizedFunction member '{member}'"),
        )),
    }
}

fn member_name(value: Value) -> BuiltinResult<String> {
    match value {
        Value::String(runmat_value::StringElement::Text(name)) => Ok(name.as_str().to_owned()),
        Value::CharArray(chars) => super::text::decode_utf16_with_error(chars.data(), || {
            memoize_error(
                &MEMOIZE_ERROR_INVALID_INDEX,
                "memoize: member selector is not valid UTF-16 text",
            )
        }),
        other => Err(memoize_error(
            &MEMOIZE_ERROR_INVALID_INDEX,
            format!(
                "memoize: invalid member selector {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn clear_cache_for_handle(handle: &HandleRef) -> BuiltinResult<()> {
    runmat_gc::gc_with_value_mut(&handle.target, |target| -> BuiltinResult<()> {
        edit_memoized_object(target, reset_object_cache)
    })
    .map_err(|err| memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}")))?
}

fn stats_for_handle(handle: &HandleRef) -> BuiltinResult<Value> {
    runmat_gc::gc_with_value_mut(&handle.target, |target| -> BuiltinResult<Value> {
        edit_memoized_object(target, |object| {
            let cache_size = parse_cache_size(object.property(CACHE_SIZE_PROPERTY))?;
            let mut entries = object_cache_value(object.property(CACHE_PROPERTY))?;
            trim_cache(&mut entries, cache_size);
            set_object_cache(object, entries.clone())?;
            let total_hits = object_counter(object, TOTAL_HITS_PROPERTY);
            let total_misses = object_counter(object, TOTAL_MISSES_PROPERTY);

            let mut input_cells = Vec::with_capacity(entries.len());
            let mut nargout = Vec::with_capacity(entries.len());
            let mut output_cells = Vec::with_capacity(entries.len());
            let mut hit_count = Vec::with_capacity(entries.len());
            for entry in &entries {
                input_cells.push(Value::Cell(
                    CellArray::from_shared_storage(
                        entry.inputs.clone(),
                        SharedShape::new_unmanaged(vec![1, entry.inputs.len()]),
                    )
                    .map_err(|err| memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}")))?,
                ));
                nargout.push(entry.nargout as f64);
                output_cells.push(Value::Cell(output_value_to_cell(
                    &entry.output,
                    entry.nargout,
                )?));
                hit_count.push(entry.hit_count as f64);
            }

            let cache_len = entries.len();
            let mut cache = runmat_value::UnboundedStructValueBuilder::new();
            cache.insert(
                "Inputs",
                Value::Cell(
                    CellArray::new(input_cells, 1, cache_len).map_err(|err| {
                        memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}"))
                    })?,
                ),
            );
            cache.insert(
                "Nargout",
                Value::Tensor(
                    Tensor::new(nargout, vec![1, cache_len]).map_err(|err| {
                        memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}"))
                    })?,
                ),
            );
            cache.insert(
                "Outputs",
                Value::Cell(
                    CellArray::new(output_cells, 1, cache_len).map_err(|err| {
                        memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}"))
                    })?,
                ),
            );
            cache.insert(
                "HitCount",
                Value::Tensor(
                    Tensor::new(hit_count, vec![1, cache_len]).map_err(|err| {
                        memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}"))
                    })?,
                ),
            );
            cache.insert("TotalHits", Value::Num(total_hits as f64));
            cache.insert("TotalMisses", Value::Num(total_misses as f64));

            let mut stats = runmat_value::UnboundedStructValueBuilder::new();
            stats.insert("Cache", Value::Struct(cache.finish()));
            Ok(Value::Struct(stats.finish()))
        })
    })
    .map_err(|err| memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}")))?
}

fn edit_memoized_object<R>(
    target: &mut Value,
    edit: impl FnOnce(&mut runmat_value::UnboundedObjectBuilder) -> BuiltinResult<R>,
) -> BuiltinResult<R> {
    let Value::Object(object) = target else {
        return Err(memoize_error(
            &MEMOIZE_ERROR_INVALID_OBJECT,
            "memoize: invalid object target",
        ));
    };
    if !object.class_name().is(MEMOIZED_FUNCTION_CLASS) {
        return Err(memoize_error(
            &MEMOIZE_ERROR_INVALID_OBJECT,
            "memoize: invalid object target",
        ));
    }
    let previous = std::mem::replace(target, Value::Num(0.0));
    let Value::Object(object) = previous else {
        unreachable!("memoized target was checked as an object")
    };
    let mut object = object.into_unbounded_builder().map_err(|object| {
        *target = Value::Object(object);
        memoize_error(
            &MEMOIZE_ERROR_INVALID_OBJECT,
            "memoize: admitted object requires an admitted edit generation",
        )
    })?;
    let result = edit(&mut object);
    *target = Value::Object(object.finish());
    result
}

fn empty_cache_value() -> BuiltinResult<Value> {
    Ok(Value::Cell(CellArray::new(Vec::new(), 1, 0).map_err(
        |err| memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}")),
    )?))
}

fn reset_object_cache(object: &mut runmat_value::UnboundedObjectBuilder) -> BuiltinResult<()> {
    object.insert(CACHE_PROPERTY.to_string(), empty_cache_value()?);
    object.insert(TOTAL_HITS_PROPERTY.to_string(), Value::Num(0.0));
    object.insert(TOTAL_MISSES_PROPERTY.to_string(), Value::Num(0.0));
    Ok(())
}

#[cfg(test)]
fn object_cache(object: &ObjectInstance) -> BuiltinResult<Vec<MemoizedCacheEntry>> {
    object_cache_value(object.property(CACHE_PROPERTY))
}

fn object_cache_value(value: Option<&Value>) -> BuiltinResult<Vec<MemoizedCacheEntry>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let Value::Cell(cell) = value else {
        return Err(memoize_error(
            &MEMOIZE_ERROR_INVALID_OBJECT,
            "memoize: internal cache property is invalid",
        ));
    };
    cell.data().iter().map(decode_cache_entry).collect()
}

fn set_object_cache(
    object: &mut runmat_value::UnboundedObjectBuilder,
    entries: Vec<MemoizedCacheEntry>,
) -> BuiltinResult<()> {
    let values = entries
        .into_iter()
        .map(encode_cache_entry)
        .collect::<BuiltinResult<Vec<_>>>()?;
    let value_count = values.len();
    object.insert(
        CACHE_PROPERTY.to_string(),
        Value::Cell(
            CellArray::new(values, 1, value_count)
                .map_err(|err| memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}")))?,
        ),
    );
    Ok(())
}

fn encode_cache_entry(entry: MemoizedCacheEntry) -> BuiltinResult<Value> {
    let mut fields = runmat_value::UnboundedStructValueBuilder::new();
    let input_len = entry.inputs.len();
    fields.insert(
        "Inputs",
        Value::Cell(
            CellArray::from_shared_storage(
                entry.inputs,
                SharedShape::new_unmanaged(vec![1, input_len]),
            )
            .map_err(|err| memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}")))?,
        ),
    );
    fields.insert("Nargout", Value::Num(entry.nargout as f64));
    fields.insert("Output", entry.output);
    fields.insert("HitCount", Value::Num(entry.hit_count as f64));
    Ok(Value::Struct(fields.finish()))
}

fn decode_cache_entry(value: &Value) -> BuiltinResult<MemoizedCacheEntry> {
    let Value::Struct(fields) = value else {
        return Err(memoize_error(
            &MEMOIZE_ERROR_INVALID_OBJECT,
            "memoize: internal cache entry is invalid",
        ));
    };
    let inputs = match fields.fields.get("Inputs") {
        Some(Value::Cell(cell)) => cell.data_owner().clone(),
        _ => {
            return Err(memoize_error(
                &MEMOIZE_ERROR_INVALID_OBJECT,
                "memoize: internal cache entry inputs are invalid",
            ))
        }
    };
    let nargout = numeric_counter(fields.fields.get("Nargout")).ok_or_else(|| {
        memoize_error(
            &MEMOIZE_ERROR_INVALID_OBJECT,
            "memoize: internal cache entry output count is invalid",
        )
    })?;
    let output = fields.fields.get("Output").cloned().ok_or_else(|| {
        memoize_error(
            &MEMOIZE_ERROR_INVALID_OBJECT,
            "memoize: internal cache entry output is missing",
        )
    })?;
    let hit_count = numeric_counter(fields.fields.get("HitCount")).unwrap_or(0);
    Ok(MemoizedCacheEntry {
        inputs,
        nargout,
        output,
        hit_count,
    })
}

fn increment_counter(
    object: &mut runmat_value::UnboundedObjectBuilder,
    name: &str,
) -> BuiltinResult<()> {
    let next = numeric_counter(object.property(name))
        .unwrap_or(0)
        .saturating_add(1);
    object.insert(name.to_string(), Value::Num(next as f64));
    Ok(())
}

fn object_counter(object: &runmat_value::UnboundedObjectBuilder, name: &str) -> usize {
    numeric_counter(object.property(name)).unwrap_or(0)
}

fn numeric_counter(value: Option<&Value>) -> Option<usize> {
    match value {
        Some(Value::Num(value)) => nonnegative_platform_usize(*value),
        Some(Value::Int(value)) => value.try_to_usize(),
        _ => None,
    }
}

fn nonnegative_platform_usize(value: f64) -> Option<usize> {
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 {
        return None;
    }
    if value > usize::MAX as f64 || (usize::BITS == 64 && value == usize::MAX as f64) {
        return None;
    }
    Some(value as usize)
}

fn output_value_to_cell(value: &Value, requested_outputs: usize) -> BuiltinResult<CellArray> {
    let values = match value {
        Value::OutputList(values) if values.has_retained_claim() => {
            return Err(crate::sequence::sequence_error_to_runtime(
                runmat_value::ValueSequenceError::SharedOutputStorage,
            ));
        }
        Value::OutputList(values) => values.as_slice().to_vec(),
        _ if requested_outputs == 0 => Vec::new(),
        value => vec![value.clone()],
    };
    let cols = values.len();
    CellArray::new(values, 1, cols)
        .map_err(|err| memoize_error(&MEMOIZE_ERROR_GC, format!("memoize: {err}")))
}

fn values_equal_for_cache(lhs: &[Value], rhs: &[Value]) -> bool {
    lhs.len() == rhs.len()
        && lhs
            .iter()
            .zip(rhs.iter())
            .all(|(left, right)| value_equal_for_cache(left, right))
}

fn value_equal_for_cache(lhs: &Value, rhs: &Value) -> bool {
    match (lhs, rhs) {
        (Value::Num(a), Value::Num(b)) => floats_equal_nan(*a, *b),
        (Value::Int(a), Value::Int(b)) => ints_equal(a, b),
        (Value::Complex(ar, ai), Value::Complex(br, bi)) => {
            floats_equal_nan(*ar, *br) && floats_equal_nan(*ai, *bi)
        }
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::String(a), Value::String(b)) => a == b,
        (Value::CharArray(a), Value::CharArray(b)) => {
            a.rows == b.rows && a.cols == b.cols && a.data() == b.data()
        }
        (Value::StringArray(a), Value::StringArray(b)) => string_arrays_equal(a, b),
        (Value::Tensor(a), Value::Tensor(b)) => tensors_equal(a, b),
        (Value::SparseTensor(a), Value::SparseTensor(b)) => sparse_tensors_equal(a, b),
        (Value::ComplexTensor(a), Value::ComplexTensor(b)) => complex_tensors_equal(a, b),
        (Value::LogicalArray(a), Value::LogicalArray(b)) => logical_arrays_equal(a, b),
        (Value::Cell(a), Value::Cell(b)) => cells_equal(a, b),
        (Value::Struct(a), Value::Struct(b)) => structs_equal(a, b),
        (Value::StructArray(a), Value::StructArray(b)) => {
            a.shape() == b.shape()
                && a.field_names().eq(b.field_names())
                && a.field_names().all(|name| {
                    a.field_values(name)
                        .zip(b.field_values(name))
                        .is_some_and(|(left, right)| {
                            left.len() == right.len()
                                && left
                                    .iter()
                                    .zip(right)
                                    .all(|(left, right)| value_equal_for_cache(left, right))
                        })
                })
        }
        (Value::Object(a), Value::Object(b)) => objects_equal(a, b),
        (Value::HandleObject(a), Value::HandleObject(b)) => a == b,
        (Value::Listener(a), Value::Listener(b)) => a == b,
        (Value::OutputList(a), Value::OutputList(b)) => values_equal_for_cache(a, b),
        (Value::FunctionHandle(a), Value::FunctionHandle(b))
        | (Value::ExternalFunctionHandle(a), Value::ExternalFunctionHandle(b))
        | (Value::MethodFunctionHandle(a), Value::MethodFunctionHandle(b)) => a == b,
        (Value::ClassRef(a), Value::ClassRef(b)) => a == b,
        (Value::Symbolic(a), Value::Symbolic(b)) => a == b,
        (Value::BoundFunctionHandle(a), Value::BoundFunctionHandle(b)) => a == b,
        (Value::Closure(a), Value::Closure(b)) => {
            a.function_name == b.function_name
                && a.binding == b.binding
                && a.source_role == b.source_role
                && a.source_file == b.source_file
                && values_equal_for_cache(&a.captures, &b.captures)
        }
        (Value::MException(a), Value::MException(b)) => a == b,
        (Value::GpuTensor(a), Value::GpuTensor(b)) => a == b,
        _ => false,
    }
}

fn floats_equal_nan(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

fn ints_equal(a: &IntValue, b: &IntValue) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b) && a == b
}

fn tensors_equal(a: &Tensor, b: &Tensor) -> bool {
    if a.shape() != b.shape() || a.numeric_dtype() != b.numeric_dtype() || a.len() != b.len() {
        return false;
    }
    (0..a.len()).all(|index| {
        numeric_scalars_equal_nan(
            a.numeric_value_at(index)
                .expect("validated tensor storage length"),
            b.numeric_value_at(index)
                .expect("validated tensor storage length"),
        )
    })
}

fn sparse_tensors_equal(a: &SparseTensor, b: &SparseTensor) -> bool {
    if a.rows != b.rows
        || a.cols != b.cols
        || a.col_ptrs != b.col_ptrs
        || a.row_indices != b.row_indices
        || a.nnz() != b.nnz()
    {
        return false;
    }
    match (a.integer_storage(), b.integer_storage()) {
        (Some(a), Some(b)) => return a == b,
        (Some(_), None) | (None, Some(_)) => return false,
        (None, None) => {}
    }
    if a.is_complex() || b.is_complex() {
        if !a.is_complex() || !b.is_complex() || a.numeric_dtype() != b.numeric_dtype() {
            return false;
        }
        return (0..a.nnz()).all(|index| {
            let a = a
                .complex_value_at(index)
                .expect("complex sparse storage is consistent");
            let b = b
                .complex_value_at(index)
                .expect("complex sparse storage is consistent");
            floats_equal_nan(a.0, b.0) && floats_equal_nan(a.1, b.1)
        });
    }
    if a.numeric_dtype() != b.numeric_dtype() {
        return false;
    }
    a.materialize_f64()
        .iter()
        .zip(b.materialize_f64())
        .all(|(x, y)| floats_equal_nan(*x, y))
}

fn complex_tensors_equal(a: &ComplexTensor, b: &ComplexTensor) -> bool {
    let len = tensor::complex_tensor_element_len(a);
    if a.shape() != b.shape() || len != tensor::complex_tensor_element_len(b) {
        return false;
    }
    (0..len).all(|index| {
        let (a_real, a_imag) = a
            .numeric_value_at(index)
            .expect("validated complex tensor storage length");
        let (b_real, b_imag) = b
            .numeric_value_at(index)
            .expect("validated complex tensor storage length");
        numeric_scalars_equal_nan(a_real, b_real) && numeric_scalars_equal_nan(a_imag, b_imag)
    })
}

fn numeric_scalars_equal_nan(a: NumericScalar, b: NumericScalar) -> bool {
    match (a, b) {
        (NumericScalar::F64(a), NumericScalar::F64(b)) => floats_equal_nan(a, b),
        (NumericScalar::F32(a), NumericScalar::F32(b)) => a == b || (a.is_nan() && b.is_nan()),
        _ => a == b,
    }
}

fn string_arrays_equal(a: &StringArray, b: &StringArray) -> bool {
    a.shape == b.shape && a.data() == b.data()
}

fn logical_arrays_equal(a: &LogicalArray, b: &LogicalArray) -> bool {
    a.shape == b.shape && a.data == b.data
}

fn cells_equal(a: &CellArray, b: &CellArray) -> bool {
    a.shape == b.shape && values_equal_for_cache(a.data(), b.data())
}

fn structs_equal(a: &StructValue, b: &StructValue) -> bool {
    a.fields.len() == b.fields.len()
        && a.fields
            .iter()
            .zip(&b.fields)
            .all(|((left_name, left), (right_name, right))| {
                left_name == right_name && value_equal_for_cache(left, right)
            })
}

fn objects_equal(a: &ObjectInstance, b: &ObjectInstance) -> bool {
    a.class_name() == b.class_name() && structs_equal(&object_properties(a), &object_properties(b))
}

fn object_properties(object: &ObjectInstance) -> StructValue {
    let mut fields = runmat_value::UnboundedStructValueBuilder::new();
    for (name, value) in object.properties().iter() {
        fields.insert(name.to_owned(), value.clone());
    }
    fields.finish()
}

fn function_key(function: &Value) -> String {
    match function {
        Value::ScopedFunctionHandle(handle) => format!("scoped:{:?}", handle.instance_id()),
        Value::FunctionHandle(name) => format!("fh:{name}"),
        Value::ExternalFunctionHandle(name) => format!("external:{name}"),
        Value::MethodFunctionHandle(name) => format!("method:{name}"),
        Value::BoundFunctionHandle(handle) => {
            format!("bound:{}:{}", handle.function, handle.name)
        }
        Value::Closure(closure) => format!(
            "closure:{}:{:?}:{}",
            closure.function_name,
            closure.bound_function(),
            values_fingerprint(&closure.captures)
        ),
        other => format!("other:{__vt_other}", __vt_other = crate::value_text!(other)),
    }
}

fn values_fingerprint(values: &[Value]) -> String {
    values
        .iter()
        .map(value_fingerprint)
        .collect::<Vec<_>>()
        .join("|")
}

fn value_fingerprint(value: &Value) -> String {
    match value {
        Value::Num(value) if value.is_nan() => "num:NaN".to_string(),
        Value::Tensor(tensor) => {
            let values = (0..tensor.len())
                .map(|index| {
                    tensor
                        .numeric_value_at(index)
                        .expect("validated tensor storage length")
                })
                .collect::<Vec<_>>();
            format!(
                "tensor:{:?}:{:?}:{values:?}",
                tensor.numeric_dtype(),
                tensor.shape()
            )
        }
        Value::SparseTensor(tensor) => match tensor.integer_storage() {
            Some(storage) => format!(
                "sparse:{}x{}:{:?}:{:?}:{storage:?}",
                tensor.rows, tensor.cols, tensor.col_ptrs, tensor.row_indices
            ),
            None if tensor.is_complex() => format!(
                "sparse-complex:{}x{}:{:?}:{:?}:{:?}:{:?}",
                tensor.rows,
                tensor.cols,
                tensor.col_ptrs,
                tensor.row_indices,
                tensor.numeric_dtype(),
                tensor
                    .materialize_complex_f64()
                    .expect("complex sparse storage")
            ),
            None => format!(
                "sparse:{}x{}:{:?}:{:?}:{:?}:{:?}",
                tensor.rows,
                tensor.cols,
                tensor.col_ptrs,
                tensor.row_indices,
                tensor.numeric_dtype(),
                tensor.materialize_f64()
            ),
        },
        Value::ComplexTensor(tensor) => {
            let values = (0..tensor::complex_tensor_element_len(tensor))
                .map(|index| {
                    tensor
                        .numeric_value_at(index)
                        .expect("validated complex tensor storage length")
                })
                .collect::<Vec<_>>();
            format!("complex:{:?}:{values:?}", tensor.shape())
        }
        Value::Cell(cell) => format!("cell:{:?}:{}", cell.shape, values_fingerprint(cell.data())),
        Value::Struct(struct_value) => format!(
            "struct:{}",
            struct_value
                .fields
                .iter()
                .map(|(name, value)| format!("{name}={}", value_fingerprint(value)))
                .collect::<Vec<_>>()
                .join(",")
        ),
        Value::StructArray(array) => format!(
            "struct-array:{:?}:{}:{}",
            array.shape(),
            array
                .field_names()
                .map(ToOwned::to_owned)
                .collect::<Vec<_>>()
                .join(","),
            (0..array.len())
                .map(|index| array
                    .field_names()
                    .filter_map(|name| array
                        .field_values(name)
                        .and_then(|values| values.get(index)))
                    .map(value_fingerprint)
                    .collect::<Vec<_>>()
                    .join(","))
                .collect::<Vec<_>>()
                .join(";")
        ),
        Value::Closure(closure) => format!(
            "closure:{}:{:?}:{}",
            closure.function_name,
            closure.bound_function(),
            values_fingerprint(&closure.captures)
        ),
        other => crate::value_text!(other),
    }
}

fn memoize_error(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin("memoize");
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
pub(crate) fn reset_memoize_registry_for_test() {
    MEMOIZE_REGISTRY.with(|registry| {
        registry.borrow_mut().clear();
    });
}

#[cfg(test)]
mod tests;

//! Object save/load customization hooks.

use crate::execution::{RootedValue, RootedValueLease, RootedValuesBuilder};
use runmat_builtins::BuiltinErrorDescriptor;
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, StructValue, Value};
use std::ops::ControlFlow;

mod assembly;
mod datetime;
pub(crate) use datetime::MatDatetimeReadAuthority;
#[cfg(test)]
#[path = "object_serialization/factor_tests.rs"]
mod factor_tests;
mod mat_deferred;
mod mat_load;
#[cfg(test)]
#[path = "object_serialization/pending_tests.rs"]
mod pending_tests;
mod restore;
pub(crate) use mat_deferred::MatDeferredPreflight;
pub(crate) use mat_load::{classify_mat_load_restoration, MatLoadRestoration};

pub(crate) const SAVEOBJ_METHOD: runmat_types::StaticMethodName =
    runmat_types::StaticMethodName::new("saveobj");
pub(crate) const LOADOBJ_METHOD: runmat_types::StaticMethodName =
    runmat_types::StaticMethodName::new("loadobj");

const MAX_SERIALIZATION_DEPTH: usize = 32;

pub use runmat_builtins::{
    LOADOBJ_DESCRIPTOR, LOADOBJ_EXTENSIONS, LOADOBJ_INTEGER_CAPABILITIES,
    LOADOBJ_PASSTHROUGH_EXTENSION, SAVEOBJ_DESCRIPTOR, SAVEOBJ_INTEGER_AUDIT,
    SERIALIZATION_ERROR_ARGUMENT, SERIALIZATION_ERROR_DISPATCH, SERIALIZATION_ERROR_RECURSION,
};

fn serialization_error(
    builtin: &'static str,
    descriptor: &'static BuiltinErrorDescriptor,
    detail: impl Into<String>,
) -> crate::RuntimeError {
    crate::runtime_descriptor_error_with_detail(builtin, descriptor, detail.into())
}

fn object_class_name(value: &Value) -> Option<runmat_types::ClassIdentity> {
    crate::object_receiver_class_name(value)
}

fn dispatch_registered_method<'a>(
    class_name: &'a runmat_types::ClassIdentity,
    method_name: runmat_types::StaticMethodName,
    args: Vec<Value>,
    builtin: &'static str,
    selected_runtime: Option<&crate::context::RuntimeContext>,
    builtin_issuance: Option<crate::class_registry::BuiltinClassIssuance>,
    retained_args: Option<&RootedValueLease>,
) -> crate::execution::RuntimeContinuationFuture<'a, ControlFlow<RootedValue, RootedValue>> {
    // The callback's inputs must remain rooted even if the admitted future is
    // retained unpolled, cancelled, or dropped by its caller.
    let runtime = selected_runtime
        .cloned()
        .or_else(crate::context::legacy::active);
    let args_root = match retained_args
        .map(|roots| Ok(roots.clone()))
        .unwrap_or_else(|| RootedValueLease::for_values(args.iter()))
    {
        Ok(root) => root,
        Err(error) => {
            return crate::execution::rooted_continuation::admit_rooted_future(
                runtime.as_ref(),
                builtin,
                crate::builtin::builtin_control_error,
                std::future::ready(Err(error.into_runtime_error())),
            );
        }
    };
    crate::execution::rooted_continuation::admit_rooted_future_with(
        runtime,
        builtin,
        crate::builtin::builtin_control_error,
        move |runtime| async move {
            let mut arguments = crate::execution::RootedValues::copy_leased_arguments(
                &args,
                &args_root,
                runtime.as_ref(),
            )?;
            if let Some(issuance) = builtin_issuance {
                // A typed MAT class is an exact current registration, not a
                // license to resolve a same-spelled callable later. Select
                // the registered method after future admission, then invoke
                // only its issued body or canonical builtin identity.
                let current = match runtime.as_ref() {
                    Some(runtime) => issuance.is_current_in_context(runtime),
                    None => issuance.is_current_ordinary(),
                };
                if !current || issuance.class() != class_name {
                    return Err(serialization_error(
                        builtin,
                        &SERIALIZATION_ERROR_DISPATCH,
                        "registered class changed during object restoration",
                    ));
                }
                let method = match runtime.as_ref() {
                    Some(runtime) => {
                        runtime
                            .scope(async {
                                crate::class_registry::lookup_bound_method(
                                    class_name,
                                    &method_name.owned(),
                                )
                            })
                            .await
                    }
                    None => {
                        crate::class_registry::lookup_bound_method(class_name, &method_name.owned())
                    }
                }
                .ok_or_else(|| {
                    serialization_error(
                        builtin,
                        &SERIALIZATION_ERROR_DISPATCH,
                        format!("registered {class_name}.{method_name} is no longer admitted"),
                    )
                })?;
                let current = match runtime.as_ref() {
                    Some(runtime) => issuance.is_current_in_context(runtime),
                    None => issuance.is_current_ordinary(),
                };
                if !current {
                    return Err(serialization_error(
                        builtin,
                        &SERIALIZATION_ERROR_DISPATCH,
                        "registered class changed during object restoration",
                    ));
                }
                if method.declaration.is_abstract {
                    return Err(serialization_error(
                        builtin,
                        &SERIALIZATION_ERROR_DISPATCH,
                        format!("registered {class_name}.{method_name} is abstract"),
                    ));
                }
                if let Some(binding) = method.bound_function {
                    let call = crate::call::RootedFunctionArguments::ordinary(arguments);
                    let result = match runtime.as_ref() {
                        Some(runtime) => {
                            crate::user_functions::try_call_rooted_bound_function_with_environment_in_context(
                                runtime, binding, call, 1, None,
                            )
                            .await
                        }
                        None => crate::user_functions::try_call_rooted_bound_function(
                            binding, call, 1,
                        )
                        .await,
                    }
                    .ok_or_else(|| {
                        serialization_error(
                            builtin,
                            &SERIALIZATION_ERROR_DISPATCH,
                            "issued loadobj body has no rooted invoker",
                        )
                    })??;
                    return crate::call::arguments::project_rooted_legacy_builtin_value_abi(result)
                        .map(ControlFlow::Break);
                }
                let runmat_types::CallableIdentity::Builtin(id) = method.callable else {
                    return Err(serialization_error(
                        builtin,
                        &SERIALIZATION_ERROR_DISPATCH,
                        "registered loadobj lacks an issued executable target",
                    ));
                };
                let sequence = crate::dispatcher::try_call_retained_builtin_sequence_with_outputs(
                    &id.0,
                    arguments.into(),
                    1,
                    runtime.as_ref(),
                )
                .await?
                .ok_or_else(|| {
                    serialization_error(
                        builtin,
                        &SERIALIZATION_ERROR_DISPATCH,
                        "issued loadobj builtin is unavailable",
                    )
                })?;
                return crate::call::arguments::project_rooted_legacy_builtin_value_abi(sequence)
                    .map(ControlFlow::Break);
            }
            if let Some((method, owner)) =
                crate::class_registry::lookup_method(class_name, &method_name.owned())
            {
                let owner_member = format!("{owner}.{method_name}");
                let mut candidates = Vec::with_capacity(2);
                if !method.function_name.trim().is_empty() {
                    candidates.push(method.function_name);
                }
                if !candidates
                    .iter()
                    .any(|candidate| candidate == &owner_member)
                {
                    candidates.push(owner_member);
                }

                for candidate in candidates {
                    let (identity, fallback_policy) =
                        crate::callable_identity_for_handle_name(&candidate);
                    let request = crate::user_functions::CallableRequest::rooted_resolved(
                        identity,
                        fallback_policy,
                        crate::call::RootedFunctionArguments::ordinary(arguments),
                        1,
                    )
                    .with_selected_runtime(runtime.as_ref());
                    match crate::user_functions::try_call_semantic_descriptor_owned(request).await {
                        std::ops::ControlFlow::Break(result) => {
                            return result
                                .and_then(
                                    crate::call::arguments::project_rooted_legacy_builtin_value_abi,
                                )
                                .map(ControlFlow::Break);
                        }
                        std::ops::ControlFlow::Continue(returned) => {
                            arguments = returned.try_into_ordinary().map_err(|_| {
                                serialization_error(
                                    builtin,
                                    &SERIALIZATION_ERROR_DISPATCH,
                                    "save/load callback declined without its original arguments",
                                )
                            })?;
                        }
                    }
                    if runmat_builtins::builtin_name_is_known(&candidate) {
                        if let Some(sequence) =
                            crate::dispatcher::try_call_retained_builtin_sequence_with_outputs(
                                &candidate,
                                arguments.fork().into(),
                                1,
                                runtime.as_ref(),
                            )
                            .await?
                        {
                            return crate::call::arguments::project_rooted_legacy_builtin_value_abi(
                                sequence,
                            )
                            .map(ControlFlow::Break);
                        }
                    }
                }
                return Err(serialization_error(
                    builtin,
                    &SERIALIZATION_ERROR_DISPATCH,
                    format!("{class_name}.{method_name} did not resolve to a callable"),
                ));
            }

            if arguments
                .first()
                .is_some_and(|arg| matches!(arg, Value::Object(_) | Value::HandleObject(_)))
            {
                let request = crate::user_functions::CallableRequest::rooted_resolved(
                    crate::class_member_identity(class_name, method_name.display_name()),
                    runmat_types::CallableFallbackPolicy::ExternalBoundary,
                    crate::call::RootedFunctionArguments::ordinary(arguments),
                    1,
                )
                .with_selected_runtime(runtime.as_ref());
                match crate::user_functions::try_call_semantic_descriptor_owned(request).await {
                    std::ops::ControlFlow::Break(result) => result
                        .and_then(crate::call::arguments::project_rooted_legacy_builtin_value_abi)
                        .map(ControlFlow::Break),
                    std::ops::ControlFlow::Continue(returned) => {
                        let original = returned.try_into_ordinary().map_err(|_| {
                            serialization_error(
                                builtin,
                                &SERIALIZATION_ERROR_DISPATCH,
                                "external callback declined without its original arguments",
                            )
                        })?;
                        let mut values = original.try_into_values()?;
                        Ok(ControlFlow::Continue(RootedValue::from_source_lease(
                            values.next().expect("one callback argument"),
                            &args_root,
                        )))
                    }
                }
            } else {
                let mut values = arguments.try_into_values()?;
                Ok(ControlFlow::Continue(RootedValue::from_source_lease(
                    values.next().expect("one callback argument"),
                    &args_root,
                )))
            }
        },
    )
}

async fn call_saveobj_if_available(
    value: Value,
    runtime: Option<&crate::context::RuntimeContext>,
    roots: &RootedValueLease,
) -> crate::BuiltinResult<ControlFlow<RootedValue, RootedValue>> {
    let Some(class_name) = object_class_name(&value) else {
        return Ok(ControlFlow::Continue(RootedValue::from_source_lease(
            value, roots,
        )));
    };
    dispatch_registered_method(
        &class_name,
        SAVEOBJ_METHOD,
        vec![value],
        SAVEOBJ_METHOD.display_name(),
        runtime,
        None,
        Some(roots),
    )
    .await
}

/// MAT's typed object node retains class/shape separately from this saved
/// element. The returned root stays live while its payload is encoded.
#[cfg(test)]
pub(crate) fn prepare_mat_object_element(
    value: Value,
    runtime: Option<&crate::context::RuntimeContext>,
) -> impl std::future::Future<Output = crate::BuiltinResult<RootedValue>> + '_ {
    let input = MatDeferredPreflight::capture(runtime).and_then(|preflight| {
        let roots = preflight.retain_batch(std::iter::once(&value))?;
        Ok((preflight, roots))
    });
    async move {
        let (preflight, roots) = input?;
        preflight.inspect(&value).await?;
        let (saved, needs_inspection) =
            prepare_mat_preflighted_element(value, runtime, &preflight, &roots).await?;
        if needs_inspection {
            preflight.inspect(saved.value()).await?;
        }
        Ok(saved)
    }
}

/// The workspace writer has already inspected the complete input tree.
/// Callbacks and snapshots of mutable handle targets can introduce a new tree.
pub(crate) async fn prepare_mat_preflighted_element<'a>(
    value: Value,
    runtime: Option<&'a crate::context::RuntimeContext>,
    preflight: &'a MatDeferredPreflight,
    roots: &'a RootedValueLease,
) -> crate::BuiltinResult<(RootedValue, bool)> {
    preflight.check_current()?;
    let selected_facts = crate::object::protocol::selected_graph_receiver_facts(&value)?;
    if let Value::HandleObject(handle) = &value {
        if selected_facts.is_none() && handle.class_name.is(runmat_types::standard::DATETIME) {
            datetime::validate_envelope(false)?;
        }
    }
    if let Value::Object(object) = &value {
        if object.deferred_tall().is_some() {
            return Err(mat_deferred::refuse());
        }
        if object.half_array().is_some() {
            return Err(serialization_error(
                SAVEOBJ_METHOD.display_name(),
                &SERIALIZATION_ERROR_ARGUMENT,
                "half arrays require a typed MAT serializer",
            ));
        }
        if selected_facts.is_none() && object.is_class(runmat_types::standard::DATETIME) {
            return datetime::prepare(
                object,
                preflight.runtime(),
                preflight.captured_host_allocation(),
            )
            .await
            .map(|saved| (saved, false));
        }
        if object.is_class(runmat_types::standard::DECOMPOSITION) {
            let selected = runtime.ok_or_else(|| {
                serialization_error(
                    SAVEOBJ_METHOD.display_name(),
                    &SERIALIZATION_ERROR_DISPATCH,
                    "saving a decomposition factor requires its selected invocation",
                )
            })?;
            crate::builtins::math::linalg::factor::decomposition::validate_factor_object_binding(
                object, selected,
            )
            .await?;
        }
    }
    if let Some(facts) = selected_facts {
        let method = facts.method(&SAVEOBJ_METHOD.owned());
        if let Some(method) = method {
            if method.is_abstract {
                return Err(serialization_error(
                    SAVEOBJ_METHOD.display_name(),
                    &SERIALIZATION_ERROR_DISPATCH,
                    "selected saveobj is abstract",
                ));
            }
            let binding = method.binding.clone().ok_or_else(|| {
                serialization_error(
                    SAVEOBJ_METHOD.display_name(),
                    &SERIALIZATION_ERROR_DISPATCH,
                    "selected saveobj has no admitted body",
                )
            })?;
            let selected = runtime
                .cloned()
                .ok_or_else(|| {
                    serialization_error(
                        SAVEOBJ_METHOD.display_name(),
                        &SERIALIZATION_ERROR_DISPATCH,
                        "selected saveobj requires its issuing runtime",
                    )
                })?
                .with_selected_object_class(std::rc::Rc::clone(&facts))
                .with_selected_method_body(
                    std::rc::Rc::clone(&facts),
                    std::sync::Arc::clone(&method.declaration),
                );
            let arguments = crate::execution::RootedValues::copy_leased_arguments(
                std::slice::from_ref(&value),
                roots,
                Some(&selected),
            )?;
            let descriptor = crate::call::descriptor::CallableDescriptor::bound(
                binding,
                Vec::new(),
                1,
                crate::call::descriptor::CallableCallKind::Direct,
            )
            .with_retained_arguments(arguments.into())?;
            let saved = crate::call::descriptor::execute_retained_callable_descriptor(
                Some(&selected),
                descriptor,
            )
            .await
            .and_then(crate::call::arguments::project_rooted_legacy_builtin_value_abi)?;
            return preflight
                .admit_callback_value(saved)
                .map(|saved| (saved, true));
        }
        return prepare_mat_property_payload(value, preflight, roots);
    }
    let class = object_class_name(&value).ok_or_else(|| {
        serialization_error(
            SAVEOBJ_METHOD.display_name(),
            &SERIALIZATION_ERROR_ARGUMENT,
            "MAT object element has no class identity",
        )
    })?;
    let has_saveobj = match runtime {
        Some(runtime) => {
            runtime
                .scope(async {
                    crate::class_registry::lookup_method(&class, &SAVEOBJ_METHOD.owned()).is_some()
                })
                .await
        }
        None => crate::class_registry::lookup_method(&class, &SAVEOBJ_METHOD.owned()).is_some(),
    };
    if has_saveobj {
        return match call_saveobj_if_available(value, runtime, roots).await? {
            ControlFlow::Break(saved) => preflight
                .admit_callback_value(saved)
                .map(|saved| (saved, true)),
            ControlFlow::Continue(_) => Err(serialization_error(
                SAVEOBJ_METHOD.display_name(),
                &SERIALIZATION_ERROR_DISPATCH,
                format!("registered {class}.saveobj did not resolve"),
            )),
        };
    }
    // An external member can still supply saveobj without a registry entry.
    // Its Decline path requires a property fallback at this output boundary.
    match call_saveobj_if_available(value, runtime, roots).await? {
        ControlFlow::Break(saved) => preflight
            .admit_callback_value(saved)
            .map(|saved| (saved, true)),
        ControlFlow::Continue(original) => {
            if let Value::Object(object) = original.value() {
                if let Some(payload) =
                    crate::builtins::deep_learning::model::mat_layer_collection_properties(
                        object, runtime,
                    )?
                {
                    return Ok((payload, false));
                }
            }
            original.with_owned(|value| prepare_mat_property_payload(value, preflight, roots))
        }
    }
}

fn prepare_mat_property_payload(
    value: Value,
    preflight: &MatDeferredPreflight,
    roots: &RootedValueLease,
) -> crate::BuiltinResult<(RootedValue, bool)> {
    let snapshot = matches!(&value, Value::HandleObject(_));
    let payload = Value::Struct(into_object_properties_payload(value)?);
    if snapshot {
        // The receiver's root retains the live target, not a frozen snapshot
        // of its properties. Admit the snapshot before another callback can
        // mutate the target across a yield.
        preflight
            .admit_new_value(payload)
            .map(|saved| (saved, true))
    } else {
        Ok((RootedValue::from_source_lease(payload, roots), false))
    }
}

fn into_object_properties_payload(value: Value) -> crate::BuiltinResult<StructValue> {
    match value {
        Value::Object(object) if !object.has_native_payload() => {
            let builder = object.into_unbounded_builder().map_err(|_| {
                serialization_error(
                    SAVEOBJ_METHOD.display_name(),
                    &SERIALIZATION_ERROR_ARGUMENT,
                    "admitted object properties require an admitted serialization destination",
                )
            })?;
            Ok(StructValue::from_fields_unbounded(
                builder.into_properties_unbounded(),
            ))
        }
        other => object_properties_payload(&other),
    }
}

async fn call_loadobj_if_available(
    class_name: &str,
    payload: Value,
    runtime: Option<&crate::context::RuntimeContext>,
    builtin_issuance: Option<&crate::class_registry::BuiltinClassIssuance>,
) -> crate::BuiltinResult<Option<RootedValue>> {
    let identity = runmat_types::ClassIdentity::new(class_name).map_err(|error| {
        serialization_error(
            LOADOBJ_METHOD.display_name(),
            &SERIALIZATION_ERROR_ARGUMENT,
            format!("invalid serialized class identity: {error}"),
        )
    })?;
    match dispatch_registered_method(
        &identity,
        LOADOBJ_METHOD,
        vec![payload],
        LOADOBJ_METHOD.display_name(),
        runtime,
        builtin_issuance.cloned(),
        None,
    )
    .await?
    {
        ControlFlow::Break(restored) => Ok(Some(restored)),
        ControlFlow::Continue(_) => Ok(None),
    }
}

/// Restore one mxOBJECT_CLASS element only after the file's class spelling has
/// been resolved against the selected current Runtime/project. The wire node
/// itself never constructs or carries a selected receiver authority.
pub(crate) async fn resolve_mat_object_class(
    class_name: &str,
    runtime: Option<&crate::context::RuntimeContext>,
) -> crate::BuiltinResult<(
    runmat_types::ClassIdentity,
    crate::context::CurrentClassProductResolution,
)> {
    let class = runmat_types::ClassIdentity::new(class_name).map_err(|error| {
        serialization_error(
            LOADOBJ_METHOD.display_name(),
            &SERIALIZATION_ERROR_ARGUMENT,
            format!("invalid serialized class identity: {error}"),
        )
    })?;
    if runmat_types::standard::is_runner_issued_build_result(&class) {
        return Err(serialization_error(
            LOADOBJ_METHOD.display_name(),
            &SERIALIZATION_ERROR_ARGUMENT,
            "runner-issued build results require a typed MAT codec",
        ));
    }
    {
        let _entry = runtime.map(crate::context::RuntimeContext::enter);
        crate::testing::ensure_testing_class_family(&class);
    }
    if class.is(runmat_types::standard::INTEGER_CONSTRAINT) {
        let _entry = runtime.map(crate::context::RuntimeContext::enter);
        crate::builtins::math::optim::integer_constraint::ensure_registered();
    }
    if class.is(runmat_types::standard::DATETIME) {
        let _entry = runtime.map(crate::context::RuntimeContext::enter);
        crate::class_registry::ensure_datetime_registered();
    }
    if class.is(runmat_types::standard::MATLAB_RELEASE) {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime,
            "load",
            "matlabRelease MAT restoration requires owned release fields",
        )?;
        let _entry = runtime.map(crate::context::RuntimeContext::enter);
        super::runtime_compat::ensure_matlab_release_class_registered();
    }
    if class.is(runmat_types::standard::TABLE) || categorical_mat_class(&class).is_some() {
        let _entry = runtime.map(crate::context::RuntimeContext::enter);
        crate::builtins::table::ensure_table_class_registered();
    }
    if crate::builtins::deep_learning::model::is_deep_learning_network_class(&class) {
        let _entry = runtime.map(crate::context::RuntimeContext::enter);
        crate::builtins::deep_learning::model::ensure_network_classes_registered();
    }
    if class.is(runmat_types::standard::LAYER_GRAPH) {
        let _entry = runtime.map(crate::context::RuntimeContext::enter);
        crate::builtins::deep_learning::graph::ensure_layer_graph_class_registered();
    }
    if let Some(kind) = crate::builtins::deep_learning::layers::serialized_layer_kind(&class) {
        let _entry = runtime.map(crate::context::RuntimeContext::enter);
        crate::builtins::deep_learning::layers::ensure_serialized_layer_class_registered(kind);
    }
    let product = match runtime {
        Some(runtime) => runtime.resolve_current_object_class(&class).await?,
        None => crate::class_registry::issue_builtin_class_ordinary(&class)
            .map(crate::context::CurrentClassProductResolution::RegisteredBuiltin)
            .ok_or_else(|| serialization_error(
                LOADOBJ_METHOD.display_name(),
                &SERIALIZATION_ERROR_DISPATCH,
                format!("serialized class '{class}' requires a selected runtime for current-source admission"),
            ))?,
    };
    Ok((class, product))
}

fn categorical_mat_class(
    class: &runmat_types::ClassIdentity,
) -> Option<runmat_types::StaticClassIdentity> {
    [
        runmat_types::standard::CATEGORICAL,
        runmat_types::standard::NOMINAL,
    ]
    .into_iter()
    .find(|kind| class.is(*kind))
}

pub(crate) fn validate_mat_object_product_current(
    product: &crate::context::CurrentClassProductResolution,
    runtime: Option<&crate::context::RuntimeContext>,
) -> crate::BuiltinResult<()> {
    if let crate::context::CurrentClassProductResolution::RegisteredBuiltin(issuance) = product {
        let current = match runtime {
            Some(runtime) => issuance.is_current_in_context(runtime),
            None => issuance.is_current_ordinary(),
        };
        if !current {
            return Err(serialization_error(
                LOADOBJ_METHOD.display_name(),
                &SERIALIZATION_ERROR_DISPATCH,
                "registered class changed during object restoration",
            ));
        }
    }
    Ok(())
}

pub(crate) fn builtin_mat_datetime(
    class: &runmat_types::ClassIdentity,
    product: &crate::context::CurrentClassProductResolution,
) -> bool {
    class.is(runmat_types::standard::DATETIME)
        && matches!(product, crate::context::CurrentClassProductResolution::RegisteredBuiltin(issuance) if issuance.class() == class)
}

pub(crate) fn preflight_builtin_mat_object_payload(
    class: &runmat_types::ClassIdentity,
    product: &crate::context::CurrentClassProductResolution,
    handle: bool,
    array: &crate::builtins::io::mat::format::MatArray,
) -> crate::BuiltinResult<()> {
    if builtin_mat_datetime(class, product) {
        datetime::validate_envelope(!handle)?;
        datetime::validate_wire(array)?;
    }
    Ok(())
}

pub(crate) async fn restore_mat_object_element(
    class: &runmat_types::ClassIdentity,
    product: &crate::context::CurrentClassProductResolution,
    handle: bool,
    payload: Value,
    runtime: Option<&crate::context::RuntimeContext>,
    datetime_authority: &MatDatetimeReadAuthority,
) -> crate::BuiltinResult<RootedValue> {
    if builtin_mat_datetime(class, product) {
        validate_mat_object_product_current(product, runtime)?;
        datetime::validate_envelope(!handle)?;
        let Value::Struct(fields) = payload else {
            return Err(datetime::error(
                "datetime requires its saved property structure",
            ));
        };
        return datetime::restore(&fields, datetime_authority).await;
    }
    let payload = RootedValue::in_optional_context(payload, runtime)?;
    validate_mat_object_product_current(product, runtime)?;
    if let crate::context::CurrentClassProductResolution::Selected(facts) = product {
        if let Some(method) = facts.method(&LOADOBJ_METHOD.owned()) {
            if method.is_abstract {
                return Err(serialization_error(
                    LOADOBJ_METHOD.display_name(),
                    &SERIALIZATION_ERROR_DISPATCH,
                    format!("selected {class}.loadobj is abstract"),
                ));
            }
            let binding = method.binding.clone().ok_or_else(|| {
                serialization_error(
                    LOADOBJ_METHOD.display_name(),
                    &SERIALIZATION_ERROR_DISPATCH,
                    format!("selected {class}.loadobj has no admitted body"),
                )
            })?;
            let selected = runtime
                .cloned()
                .ok_or_else(|| {
                    serialization_error(
                        LOADOBJ_METHOD.display_name(),
                        &SERIALIZATION_ERROR_DISPATCH,
                        "selected loadobj requires its issuing runtime",
                    )
                })?
                .with_selected_object_class(std::rc::Rc::clone(facts))
                .with_selected_method_body(
                    std::rc::Rc::clone(facts),
                    std::sync::Arc::clone(&method.declaration),
                );
            return payload
                .with_owned_async(|value| async move {
                    let descriptor = crate::call::descriptor::CallableDescriptor::bound(
                        binding,
                        vec![value],
                        1,
                        crate::call::descriptor::CallableCallKind::Direct,
                    );
                    crate::call::descriptor::execute_callable_descriptor_in_context(
                        &selected, descriptor,
                    )
                    .await
                    .and_then(crate::call::arguments::project_rooted_legacy_builtin_value_abi)
                })
                .await;
        }
    }
    let has_loadobj = matches!(
        product,
        crate::context::CurrentClassProductResolution::RegisteredBuiltin(_)
    ) && match runtime {
        Some(runtime) => {
            runtime
                .scope(async {
                    crate::class_registry::lookup_method(class, &LOADOBJ_METHOD.owned()).is_some()
                })
                .await
        }
        None => crate::class_registry::lookup_method(class, &LOADOBJ_METHOD.owned()).is_some(),
    };
    if has_loadobj {
        return payload
            .with_owned_async(|value| {
                call_loadobj_if_available(
                    class.display_name(),
                    value,
                    runtime,
                    match product {
                        crate::context::CurrentClassProductResolution::RegisteredBuiltin(
                            issuance,
                        ) => Some(issuance),
                        crate::context::CurrentClassProductResolution::Selected(_) => None,
                    },
                )
            })
            .await?
            .ok_or_else(|| {
                serialization_error(
                    LOADOBJ_METHOD.display_name(),
                    &SERIALIZATION_ERROR_DISPATCH,
                    format!("registered {class}.loadobj did not resolve"),
                )
            });
    }
    if class.is(runmat_types::standard::PATTERN)
        && matches!(
            product,
            crate::context::CurrentClassProductResolution::RegisteredBuiltin(_)
        )
        && crate::builtins::strings::core::pattern::persistence::is_pattern_payload(payload.value())
    {
        return payload.with_owned(|payload| {
            let Value::Struct(fields) = payload else {
                unreachable!("Pattern payload has validated struct envelope")
            };
            if handle {
                return Err(serialization_error(
                    LOADOBJ_METHOD.display_name(),
                    &SERIALIZATION_ERROR_ARGUMENT,
                    "pattern is a value class",
                ));
            }
            crate::builtins::strings::core::pattern::persistence::restore_pattern_mat(
                runtime, &fields,
            )
        });
    }
    if class.is(runmat_types::standard::MATLAB_RELEASE)
        && matches!(
            product,
            crate::context::CurrentClassProductResolution::RegisteredBuiltin(_)
        )
    {
        return payload.with_owned(|payload| {
            if let Value::Struct(fields) = payload {
                if !handle {
                    return super::runtime_compat::restore_matlab_release_mat(runtime, &fields);
                }
            }
            Err(serialization_error(
                LOADOBJ_METHOD.display_name(),
                &SERIALIZATION_ERROR_ARGUMENT,
                "matlabRelease requires the saved properties of a value object",
            ))
        });
    }
    if let Some(kind) = categorical_mat_class(class).filter(|_| {
        matches!(
            product,
            crate::context::CurrentClassProductResolution::RegisteredBuiltin(_)
        )
    }) {
        return payload.with_owned(|payload| {
            let Value::Struct(fields) = payload else {
                return Err(serialization_error(
                    LOADOBJ_METHOD.display_name(),
                    &SERIALIZATION_ERROR_ARGUMENT,
                    format!("{kind} requires its saved property structure"),
                ));
            };
            if handle {
                return Err(serialization_error(
                    LOADOBJ_METHOD.display_name(),
                    &SERIALIZATION_ERROR_ARGUMENT,
                    format!("{kind} is a value class"),
                ));
            }
            crate::builtins::table::restore_categorical_mat(runtime, &fields, kind)
        });
    }
    if !handle
        && matches!(
            product,
            crate::context::CurrentClassProductResolution::RegisteredBuiltin(_)
        )
        && class
            == &crate::builtins::math::linalg::factor::decomposition::DECOMPOSITION_CLASS_IDENTITY
    {
        let runtime = runtime.ok_or_else(|| {
            serialization_error(
                LOADOBJ_METHOD.display_name(),
                &SERIALIZATION_ERROR_DISPATCH,
                "restoring a decomposition factor requires its selected invocation",
            )
        })?;
        return payload.with_owned_async(|payload| async move {
            let Value::Struct(fields) = payload else {
                return Err(serialization_error(
                    LOADOBJ_METHOD.display_name(),
                    &SERIALIZATION_ERROR_ARGUMENT,
                    "decomposition factor requires its saved property recipe",
                ));
            };
            let object = crate::execution::object::construct_object_from_borrowed_fields(
                Some(runtime), class.display_name(), fields.fields.iter(),
            )?;
            object.with_owned_async(|value| async move {
                let Value::Object(object) = value else {
                    return Err(serialization_error(
                        LOADOBJ_METHOD.display_name(),
                        &SERIALIZATION_ERROR_DISPATCH,
                        "decomposition recipe did not construct an object",
                    ));
                };
                let restored = crate::builtins::math::linalg::factor::decomposition::restore_decomposition_factor_object(
                    object, runtime,
                ).await?;
                RootedValue::in_optional_context(Value::Object(restored), Some(runtime))
            }).await
        }).await;
    }
    payload.with_owned(|payload| {
        let Value::Struct(fields) = payload else {
            return Err(serialization_error(
                LOADOBJ_METHOD.display_name(),
                &SERIALIZATION_ERROR_ARGUMENT,
                "object without loadobj requires a saved property structure",
            ));
        };
        let object = crate::execution::object::construct_object_from_borrowed_fields(
            runtime,
            class.display_name(),
            fields.fields.iter(),
        )?;
        if let Value::Object(object) = object.value() {
            crate::builtins::table::validate_persisted_tabular_geometry(object)?;
        }
        if handle {
            let Value::Object(instance) = object.value() else {
                unreachable!("constructed restored object")
            };
            let class_name = instance.class_name_owner().clone();
            object.with_owned(|value| {
                let target = runmat_gc::gc_allocate_rooted(value).map_err(|error| {
                    serialization_error(
                        LOADOBJ_METHOD.display_name(),
                        &SERIALIZATION_ERROR_ARGUMENT,
                        format!("failed to restore serialized handle object: {error}"),
                    )
                })?;
                RootedValue::in_optional_context(
                    Value::HandleObject(runmat_value::HandleRef {
                        class_name,
                        target: target.handle(),
                        valid: true,
                    }),
                    runtime,
                )
            })
        } else {
            Ok(object)
        }
    })
}

/// Rebind a decoded object's storage to the exact current product selected for
/// this file load. Neither the wire class name nor a later ambient registry
/// publication can confer receiver authority.
pub(crate) fn reconcile_mat_object_product(
    value: RootedValue,
    class: &runmat_types::ClassIdentity,
    product: &crate::context::CurrentClassProductResolution,
    handle: bool,
    runtime: Option<&crate::context::RuntimeContext>,
) -> crate::BuiltinResult<RootedValue> {
    let builtin_domain = class.is(runmat_types::standard::INTEGER_CONSTRAINT)
        && matches!(
            product,
            crate::context::CurrentClassProductResolution::RegisteredBuiltin(_)
        );
    let builtin_layer = matches!(
        product,
        crate::context::CurrentClassProductResolution::RegisteredBuiltin(_)
    )
    .then(|| crate::builtins::deep_learning::layers::serialized_layer_kind(class))
    .flatten();
    let builtin_layer_collection = matches!(
        product,
        crate::context::CurrentClassProductResolution::RegisteredBuiltin(_)
    )
        && (crate::builtins::deep_learning::model::is_deep_learning_network_class(class)
            || class.is(runmat_types::standard::LAYER_GRAPH));
    if handle && (builtin_layer.is_some() || builtin_layer_collection) {
        return Err(serialization_error(
            LOADOBJ_METHOD.display_name(),
            &SERIALIZATION_ERROR_ARGUMENT,
            "this deep learning object is a value class",
        ));
    }
    if handle && builtin_domain {
        return Err(serialization_error(
            LOADOBJ_METHOD.display_name(),
            &SERIALIZATION_ERROR_ARGUMENT,
            "IntegerConstraint is a value class, not a handle class",
        ));
    }
    value.try_map_owned(
        |value| match (value, handle) {
            (Value::Object(mut object), false) if object.class_name() == class => {
                match product {
                    crate::context::CurrentClassProductResolution::Selected(facts) => {
                        if let Some(existing) = object.selected_class() {
                            if !std::rc::Rc::ptr_eq(existing, facts) {
                                return Err(serialization_error(
                                    LOADOBJ_METHOD.display_name(),
                                    &SERIALIZATION_ERROR_DISPATCH,
                                    "loadobj returned an object from a different selected product",
                                ));
                            }
                        } else if !object.try_attach_selected_class(std::rc::Rc::clone(facts)) {
                            return Err(serialization_error(
                                LOADOBJ_METHOD.display_name(),
                                &SERIALIZATION_ERROR_DISPATCH,
                                "loadobj returned an object incompatible with its selected product",
                            ));
                        }
                    }
                    crate::context::CurrentClassProductResolution::RegisteredBuiltin(_) => {
                        if object.selected_class().is_some() {
                            return Err(serialization_error(
                                LOADOBJ_METHOD.display_name(),
                                &SERIALIZATION_ERROR_DISPATCH,
                                "registered object carried unrelated selected authority",
                            ));
                        }
                    }
                }
                if builtin_domain {
                    crate::builtins::math::optim::integer_constraint::schema::validate(&object,runtime)
                        .map_err(|error|crate::builtins::math::optim::integer_constraint::validation_error(runtime,error))?;
                }
                if let Some(kind) = builtin_layer {
                    crate::builtins::deep_learning::layers::reconcile_serialized_layer(
                        &mut object, kind, runtime,
                    )?;
                }
                if builtin_layer_collection {
                    crate::builtins::deep_learning::model::reconcile_serialized_layer_collection(
                        &mut object, runtime,
                    )?;
                }
                Ok(Value::Object(object))
            }
            (Value::HandleObject(reference), true) if &reference.class_name == class => {
                runmat_gc::gc_with_value_mut(&reference.target, |target| {
                    let Value::Object(object) = target else {
                        return Err(serialization_error(
                            LOADOBJ_METHOD.display_name(),
                            &SERIALIZATION_ERROR_DISPATCH,
                            "loadobj returned a handle without an object target",
                        ));
                    };
                    if object.class_name() != class {
                        return Err(serialization_error(
                            LOADOBJ_METHOD.display_name(),
                            &SERIALIZATION_ERROR_DISPATCH,
                            "loadobj returned a handle target of another class",
                        ));
                    }
                    match product {
                        crate::context::CurrentClassProductResolution::Selected(facts) => {
                            if let Some(existing) = object.selected_class() {
                                if !std::rc::Rc::ptr_eq(existing, facts) {
                                    return Err(serialization_error(
                                        LOADOBJ_METHOD.display_name(),
                                        &SERIALIZATION_ERROR_DISPATCH,
                                        "loadobj returned a handle from a different selected product",
                                    ));
                                }
                            } else if !object.try_attach_selected_class(std::rc::Rc::clone(facts)) {
                                return Err(serialization_error(
                                    LOADOBJ_METHOD.display_name(),
                                    &SERIALIZATION_ERROR_DISPATCH,
                                    "loadobj returned a handle incompatible with its selected product",
                                ));
                            }
                        }
                        crate::context::CurrentClassProductResolution::RegisteredBuiltin(_) => {
                            if object.selected_class().is_some() {
                                return Err(serialization_error(
                                    LOADOBJ_METHOD.display_name(),
                                    &SERIALIZATION_ERROR_DISPATCH,
                                    "registered handle carried unrelated selected authority",
                                ));
                            }
                        }
                    }
                    Ok(())
                })
                .map_err(|error| {
                    serialization_error(
                        LOADOBJ_METHOD.display_name(),
                        &SERIALIZATION_ERROR_DISPATCH,
                        format!("cannot inspect restored handle target: {error}"),
                    )
                })??;
                Ok(Value::HandleObject(reference))
            }
            _ => Err(serialization_error(
                LOADOBJ_METHOD.display_name(),
                &SERIALIZATION_ERROR_DISPATCH,
                "loadobj result does not match the saved object class and kind",
            )),
        },
        |error| error.into_runtime_error(),
    )
}

fn object_properties_payload(value: &Value) -> crate::BuiltinResult<StructValue> {
    match value {
        Value::Object(object) => {
            crate::builtins::table::validate_persisted_tabular_geometry(object)?;
            if object.has_native_payload()
                && !(object.is_class(crate::builtins::math::linalg::factor::decomposition::DECOMPOSITION_CLASS_IDENTITY)
                    && object.numeric_factor_data().is_some())
            {
                return Err(serialization_error(
                    SAVEOBJ_METHOD.display_name(),
                    &SERIALIZATION_ERROR_ARGUMENT,
                    "GC-owned native object payloads require a typed serializer",
                ));
            }
            let mut payload = runmat_value::UnboundedStructValueBuilder::new();
            for (name, property) in object.properties().iter() {
                payload.insert(name.to_owned(), property.clone());
            }
            Ok(payload.finish())
        }
        Value::HandleObject(handle) => runmat_gc::gc_with_value(&handle.target, |target| {
            if let Value::Object(object) = target {
                if object.has_native_payload() {
                    return Err(serialization_error(
                        SAVEOBJ_METHOD.display_name(),
                        &SERIALIZATION_ERROR_ARGUMENT,
                        "GC-owned native object payloads require a typed serializer",
                    ));
                }
                let mut payload = runmat_value::UnboundedStructValueBuilder::new();
                for (name, property) in object.properties().iter() {
                    payload.insert(name.to_owned(), property.clone());
                }
                Ok(payload.finish())
            } else {
                Err(serialization_error(
                    SAVEOBJ_METHOD.display_name(),
                    &SERIALIZATION_ERROR_ARGUMENT,
                    "handle target is not an object",
                ))
            }
        })
        .map_err(|err| {
            serialization_error(
                SAVEOBJ_METHOD.display_name(),
                &SERIALIZATION_ERROR_ARGUMENT,
                format!("failed to read handle target: {err}"),
            )
        })?,
        other => Err(serialization_error(
            SAVEOBJ_METHOD.display_name(),
            &SERIALIZATION_ERROR_ARGUMENT,
            format!(
                "expected object, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn root_value(value: Value) -> crate::BuiltinResult<RootedValue> {
    RootedValue::new(value).map_err(|error| error.into_runtime_error())
}

pub(crate) async fn restore_value_from_mat_load(value: Value) -> crate::BuiltinResult<RootedValue> {
    restore_value_from_mat_load_in_context(value, None).await
}

pub(crate) async fn restore_value_from_mat_load_in_context(
    value: Value,
    runtime: Option<&crate::context::RuntimeContext>,
) -> crate::BuiltinResult<RootedValue> {
    restore::restore_value_after_load_in_context(value, runtime).await
}

#[runtime_builtin(
    name = "saveobj",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::object_serialization"
)]
pub async fn saveobj_builtin(value: Value) -> crate::BuiltinResult<RootedValue> {
    let preflight = MatDeferredPreflight::capture(None)?;
    let roots = preflight.retain_batch(std::iter::once(&value))?;
    preflight.inspect(&value).await?;
    match value {
        receiver @ (Value::Object(_) | Value::HandleObject(_)) => {
            match call_saveobj_if_available(receiver, preflight.runtime(), &roots).await? {
                ControlFlow::Break(saved) => {
                    let saved = preflight.admit_callback_value(saved)?;
                    preflight.inspect(saved.value()).await?;
                    Ok(saved)
                }
                ControlFlow::Continue(original) => {
                    let (payload, needs_inspection) = original.with_owned(|value| {
                        prepare_mat_property_payload(value, &preflight, &roots)
                    })?;
                    if needs_inspection {
                        preflight.inspect(payload.value()).await?;
                    }
                    Ok(payload)
                }
            }
        }
        other => Err(serialization_error(
            SAVEOBJ_METHOD.display_name(),
            &SERIALIZATION_ERROR_ARGUMENT,
            format!(
                "expected object, got {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

#[runtime_builtin(
    name = "loadobj",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::object_serialization"
)]
pub async fn loadobj_builtin(value: Value) -> crate::BuiltinResult<RootedValue> {
    if !matches!(
        value,
        Value::Object(_) | Value::HandleObject(_) | Value::Struct(_) | Value::StructArray(_)
    ) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &LOADOBJ_PASSTHROUGH_EXTENSION,
            LOADOBJ_METHOD.display_name(),
        )?;
    }
    restore_value_from_mat_load(value).await
}

#[cfg(test)]
mod tests;

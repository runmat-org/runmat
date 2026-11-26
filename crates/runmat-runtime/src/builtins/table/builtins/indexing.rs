use super::*;
use crate::builtins::table::containers::{
    nominal_add_levels, nominal_drop_levels, nominal_is_level, nominal_level_counts,
    nominal_levels, nominal_merge_levels, nominal_reorder_levels, nominal_set_labels,
};
use crate::execution::RootedValue;
use runmat_macros::runtime_builtin;

#[runtime_builtin(
    name = "nominal.addlevels",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn nominal_addlevels(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    new_levels: Value,
) -> BuiltinResult<RootedValue> {
    nominal_add_levels(runtime.as_ref(), value, new_levels).await
}

#[runtime_builtin(
    name = "nominal.setlabels",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn nominal_setlabels(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    labels: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    if rest.len() > 1 {
        return Err(invalid_argument(
            "setlabels accepts only one list of selected levels",
        ));
    }
    nominal_set_labels(runtime.as_ref(), value, labels, rest.first()).await
}

#[runtime_builtin(
    name = "nominal.mergelevels",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn nominal_mergelevels(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    old_levels: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    if rest.len() > 1 {
        return Err(invalid_argument(
            "mergelevels accepts oldlevels and one new level",
        ));
    }
    nominal_merge_levels(runtime.as_ref(), value, old_levels, rest.first()).await
}

#[runtime_builtin(
    name = "nominal.reorderlevels",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn nominal_reorderlevels(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    new_levels: Value,
) -> BuiltinResult<RootedValue> {
    nominal_reorder_levels(runtime.as_ref(), value, new_levels).await
}

#[runtime_builtin(
    name = "islevel",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn islevel_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    levels: Value,
    nominal: Value,
) -> BuiltinResult<RootedValue> {
    nominal_is_level(runtime.as_ref(), nominal, levels).await
}

#[runtime_builtin(
    name = "nominal.droplevels",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn nominal_droplevels(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    if rest.len() > 1 {
        return Err(invalid_argument(
            "droplevels accepts only one list of labels",
        ));
    }
    nominal_drop_levels(runtime.as_ref(), value, rest.first()).await
}

#[runtime_builtin(
    name = "nominal.getlevels",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn nominal_getlevels(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    nominal_levels(runtime.as_ref(), value).await
}

#[runtime_builtin(
    name = "nominal.levelcounts",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn nominal_levelcounts(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    if rest.len() > 1 {
        return Err(invalid_argument("levelcounts accepts only one dimension"));
    }
    nominal_level_counts(runtime.as_ref(), value, rest.first()).await
}

#[runtime_builtin(
    name = "nominal.getlabels",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn nominal_getlabels(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    use crate::context::host_allocation::{HostAllocationPolicy, HostAllocationReceipt};
    let source = RootedValue::in_optional_context(value, runtime.as_ref())?;
    let Value::Object(object) = source.value() else {
        return Err(invalid_argument("getlabels requires a nominal array"));
    };
    if !object.is_class(NOMINAL_CLASS) {
        return Err(invalid_argument("getlabels requires a nominal array"));
    }
    let Some(Value::StringArray(dictionary)) = object.property("Categories") else {
        return Err(invalid_variable("nominal: missing level dictionary"));
    };
    dictionary.validate_layout().map_err(invalid_variable)?;
    let label = |index: usize| {
        dictionary.data()[index]
            .as_str()
            .filter(|label| !label.is_empty())
            .ok_or_else(|| invalid_variable("nominal: invalid level label"))
    };
    let count = dictionary.data().len();
    if let Some(runtime) = runtime.as_ref() {
        let managed = HostAllocationReceipt::policy(Some(runtime))
            .map_err(|cause| nominal_label_allocation(runtime, cause))?
            == HostAllocationPolicy::Managed;
        let values = crate::execution::RootedValues::try_initialize_in_context(
            count,
            runtime,
            |index| -> BuiltinResult<Value> {
                let text = label(index)?;
                if !managed {
                    return Ok(Value::CharArray(CharArray::new_row(text)));
                }
                let count = text.encode_utf16().count();
                crate::builtins::common::character_output::build(
                    runtime,
                    2,
                    count,
                    0,
                    |axis| Ok(if axis == 0 { 1 } else { count }),
                    |units, _, receipt| {
                        for (index, (unit, value)) in
                            units.iter_mut().zip(text.encode_utf16()).enumerate()
                        {
                            if index.is_multiple_of(4096) {
                                receipt
                                    .checkpoint(runtime)
                                    .map_err(|cause| nominal_label_allocation(runtime, cause))?;
                            }
                            *unit = runmat_value::Utf16CodeUnit::from_raw(value);
                        }
                        Ok(())
                    },
                    crate::builtins::common::character_output::CharacterBuildErrors {
                        admission: nominal_label_allocation,
                        invalid: nominal_label_invalid,
                    },
                )
                .map(Value::CharArray)
            },
        )?;
        return crate::execution::structure::cell::from_rooted_values(runtime, &[1, count], values);
    }
    let values = (0..count)
        .map(|index| label(index).map(|text| Value::CharArray(CharArray::new_row(text))))
        .collect::<BuiltinResult<Vec<_>>>()?;
    RootedValue::in_optional_context(
        Value::Cell(CellArray::new(values, 1, count).map_err(invalid_variable)?),
        None,
    )
}

fn nominal_label_allocation(
    runtime: &crate::context::RuntimeContext,
    cause: crate::context::host_allocation::HostAllocationError,
) -> crate::RuntimeError {
    crate::context::host_allocation::host_allocation_runtime_error(
        Some(runtime),
        "RunMat:nominal:AllocationFailed",
        "nominal labels output admission failed",
        cause,
    )
}

fn nominal_label_invalid(message: String) -> crate::RuntimeError {
    invalid_variable(message)
}

#[runtime_builtin(
    name = "nominal.isundefined",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn nominal_isundefined(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
) -> BuiltinResult<RootedValue> {
    let source = RootedValue::in_optional_context(value, runtime.as_ref())?;
    let Value::Object(object) = source.value() else {
        return Err(invalid_argument("isundefined requires a nominal array"));
    };
    if !object.is_class(NOMINAL_CLASS) {
        return Err(invalid_argument("isundefined requires a nominal array"));
    }
    categorical_label_view(object)?
        .observation_mask(runtime.as_ref(), None)
        .await
}

#[runtime_builtin(
    name = "nominal.subsref",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn nominal_subsref(
    runtime: Option<crate::context::RuntimeContext>,
    value: Value,
    subscript: Value,
) -> BuiltinResult<RootedValue> {
    if !matches!(&value, Value::Object(object) if object.is_class(NOMINAL_CLASS)) {
        return Err(invalid_argument("nominal.subsref requires a nominal array"));
    }
    let path = crate::object::indexing::parse_standard_substruct_with_context(
        runtime.as_ref(),
        &subscript,
    )?;
    // General declared-method resolution still copies owned MethodName/class
    // metadata. Admit only this single physical array selection under finite
    // authority; do not turn a decoded path into an unbounded method lookup.
    if !matches!(path.steps(), [step] if step.kind() == crate::object::indexing::ObjectIndexKind::Paren)
    {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime.as_ref(),
            "nominal.subsref",
            "nominal dotted and chained method resolution requires unrestricted host workspace",
        )?;
    }
    if let [member, arguments, ..] = path.steps() {
        if let crate::object::indexing::ObjectIndexSelector::Member(name) = member.selector() {
            let access =
                crate::object::protocol::ObjectAccessContext::from_legacy_function_name(None);
            if arguments.kind() == crate::object::indexing::ObjectIndexKind::Paren
                && crate::object::protocol::resolve_declared_object_method(
                    &value,
                    &runmat_types::MethodName::from(name.as_str()),
                    &access,
                )?
                .is_some()
            {
                return crate::object::protocol::read_builtin_subscript_path(
                    runtime.as_ref(),
                    value,
                    path,
                    crate::object::protocol::SubscriptReadRequest::require_single(access),
                )
                .await?
                .try_into_single();
            }
        }
    }
    let runtime_for_read = runtime.clone();
    crate::object::protocol::execute_owned_subsref_with_context(
        runtime.as_ref(),
        value,
        path,
        |value, step| async move {
            let Value::Object(mut object) = value else {
                return Err(invalid_argument("nominal.subsref requires a nominal array"));
            };
            if !object.is_class(NOMINAL_CLASS) {
                return Err(invalid_argument("nominal.subsref requires a nominal array"));
            }
            if step.kind() != crate::object::indexing::ObjectIndexKind::Paren {
                return Err(invalid_index("nominal supports parenthesis array indexing"));
            }
            let Some(Value::Tensor(codes)) = object.property("Codes") else {
                return Err(invalid_variable("nominal: missing observation codes"));
            };
            let plan = match runtime_for_read.as_ref() {
                Some(runtime) => {
                    crate::object::indexing::plan_for_shape_in_context(
                        runtime,
                        codes.shape(),
                        &step,
                        false,
                    )
                    .await?
                }
                None => {
                    crate::object::indexing::plan_for_shape(codes.shape(), &step, false).await?
                }
            };
            let selected = crate::indexing::read_slice::read_tensor_array_from_plan_in_context(
                runtime_for_read.as_ref(),
                codes,
                &plan,
            )?;
            crate::execution::object::replacement::replace_property(
                runtime_for_read.as_ref(),
                &mut object,
                "Codes",
                Value::Tensor(selected),
                |_, cause| {
                    crate::context::host_allocation::host_allocation_runtime_error(
                        runtime_for_read.as_ref(),
                        "RunMat:nominal:AllocationFailed",
                        "nominal subset publication failed",
                        cause,
                    )
                },
                invalid_variable,
            )?;
            RootedValue::in_optional_context(Value::Object(object), runtime_for_read.as_ref())
        },
        None,
    )
    .await
}

#[runtime_builtin(
    name = "table.subsref",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn table_subsref(
    runtime: Option<crate::context::RuntimeContext>,
    obj: Value,
    subscript: Value,
) -> BuiltinResult<RootedValue> {
    let path = crate::object::indexing::parse_standard_substruct(&subscript)?;
    let obj = Value::Object(into_table_object(obj, "table.subsref")?);
    // VM dotted calls arrive as a full member/parentheses subscript path.
    // The table owns this subsref implementation, so it must delegate its
    // declared methods before interpreting that member as a variable name.
    // Bypass only this receiver's already-selected protocol; suffix receivers
    // and user-defined subsref implementations keep ordinary dispatch.
    if let [member, arguments, ..] = path.steps() {
        if let crate::object::indexing::ObjectIndexSelector::Member(name) = member.selector() {
            let access =
                crate::object::protocol::ObjectAccessContext::from_legacy_function_name(None);
            if arguments.kind() == crate::object::indexing::ObjectIndexKind::Paren
                && crate::object::protocol::resolve_declared_object_method(
                    &obj,
                    &runmat_types::MethodName::from(name.as_str()),
                    &access,
                )?
                .is_some()
            {
                return crate::object::protocol::read_builtin_subscript_path(
                    runtime.as_ref(),
                    obj,
                    path,
                    crate::object::protocol::SubscriptReadRequest::require_single(access),
                )
                .await?
                .try_into_single();
            }
        }
    }
    let runtime_for_read = runtime.clone();
    crate::object::protocol::execute_owned_subsref_with_context(
        runtime.as_ref(),
        obj,
        path,
        |obj, step| async move { table_read_step(runtime_for_read.as_ref(), obj, step).await },
        None,
    )
    .await
}

async fn table_read_step(
    runtime: Option<&crate::context::RuntimeContext>,
    obj: Value,
    step: crate::object::indexing::ObjectSubscript,
) -> BuiltinResult<RootedValue> {
    if step.kind() == crate::object::indexing::ObjectIndexKind::Brace {
        crate::context::host_allocation::require_unbounded_workspace(
            runtime,
            "table.subsref",
            "table brace selector and subset metadata require an unrestricted workspace",
        )?;
    }
    let payload = step.selector_value()?;
    let object = into_table_object(obj, "table.subsref")?;
    let value = match step.kind() {
        crate::object::indexing::ObjectIndexKind::Member => table_member_get(&object, &payload),
        crate::object::indexing::ObjectIndexKind::Paren => {
            table_paren_get_in_context(runtime, &object, &payload)
        }
        crate::object::indexing::ObjectIndexKind::Brace => {
            table_brace_get(runtime, &object, &payload)
        }
    }?;
    match runtime {
        Some(runtime) => RootedValue::in_context(value, runtime),
        None => RootedValue::new(value).map_err(|error| error.into_runtime_error()),
    }
}

#[runtime_builtin(
    name = "table.subsasgn",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn table_subsasgn(
    runtime: Option<crate::context::RuntimeContext>,
    obj: Value,
    subscript: Value,
    rhs: Value,
) -> BuiltinResult<RootedValue> {
    let path = crate::object::indexing::parse_standard_substruct(&subscript)?;
    let runtime_for_read = runtime.clone();
    let runtime_for_write = runtime.clone();
    crate::object::protocol::execute_owned_subsasgn_with_context(
        runtime.as_ref(),
        obj,
        path,
        vec![rhs],
        |obj, step| async move { table_read_step(runtime_for_read.as_ref(), obj, step).await },
        |obj, step, mut values| async move {
            let rhs = values
                .pop()
                .ok_or_else(|| invalid_index("table assignment value is missing"))?;
            table_write_step(runtime_for_write.as_ref(), obj, step, rhs).await
        },
        None,
    )
    .await
}

async fn table_write_step(
    runtime: Option<&crate::context::RuntimeContext>,
    obj: Value,
    step: crate::object::indexing::ObjectSubscript,
    rhs: Value,
) -> BuiltinResult<RootedValue> {
    let payload = step.selector_value()?;
    let mut object = into_table_object(obj, "table.subsasgn")?;
    let value = match step.kind() {
        crate::object::indexing::ObjectIndexKind::Member => {
            let field = scalar_text(&payload, "table member")?;
            table_member_set(runtime, &mut object, &field, rhs)?;
            Ok(Value::Object(object))
        }
        crate::object::indexing::ObjectIndexKind::Paren => {
            table_paren_assign(runtime, object, &payload, rhs)
        }
        crate::object::indexing::ObjectIndexKind::Brace => {
            table_brace_assign(runtime, object, &payload, rhs)
        }
    }?;
    match runtime {
        Some(runtime) => RootedValue::in_context(value, runtime),
        None => RootedValue::new(value).map_err(|error| error.into_runtime_error()),
    }
}

#[runtime_builtin(
    name = "dictionary.subsref",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn dictionary_subsref(
    runtime: Option<crate::context::RuntimeContext>,
    obj: Value,
    subscript: Value,
) -> BuiltinResult<RootedValue> {
    dictionary_protocol_ingress(runtime.as_ref())?;
    let path = crate::object::indexing::parse_standard_substruct(&subscript)?;
    let runtime_for_read = runtime.clone();
    crate::object::protocol::execute_owned_subsref_with_context(
        runtime.as_ref(),
        obj,
        path,
        |obj, step| async move { dictionary_read_step(runtime_for_read.as_ref(), obj, step).await },
        None,
    )
    .await
}

async fn dictionary_read_step(
    runtime: Option<&crate::context::RuntimeContext>,
    obj: Value,
    step: crate::object::indexing::ObjectSubscript,
) -> BuiltinResult<RootedValue> {
    let object = into_dictionary_object(obj, "dictionary.subsref")?;
    let value =
        match step.kind() {
            crate::object::indexing::ObjectIndexKind::Member => {
                let crate::object::indexing::ObjectIndexSelector::Member(field) = step.selector()
                else {
                    return Err(invalid_index(
                        "dictionary: expected a typed member selector",
                    ));
                };
                let field = field.as_str();
                object.properties().get(field).cloned().ok_or_else(|| {
                    invalid_variable(format!("dictionary: unknown property '{field}'"))
                })
            }
            crate::object::indexing::ObjectIndexKind::Paren
            | crate::object::indexing::ObjectIndexKind::Brace => {
                return dictionary_lookup_selector_in_context(runtime, &object, step.selector());
            }
        }?;
    match runtime {
        Some(runtime) => RootedValue::in_context(value, runtime),
        None => RootedValue::new(value).map_err(|error| error.into_runtime_error()),
    }
}

#[runtime_builtin(
    name = "dictionary.subsasgn",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::table::builtins"
)]
pub(crate) async fn dictionary_subsasgn(
    runtime: Option<crate::context::RuntimeContext>,
    obj: Value,
    subscript: Value,
    rhs: Value,
) -> BuiltinResult<RootedValue> {
    dictionary_protocol_ingress(runtime.as_ref())?;
    let path = crate::object::indexing::parse_standard_substruct(&subscript)?;
    let runtime_for_read = runtime.clone();
    let runtime_for_write = runtime.clone();
    crate::object::protocol::execute_owned_subsasgn_with_context(
        runtime.as_ref(),
        obj,
        path,
        vec![rhs],
        |obj, step| async move { dictionary_read_step(runtime_for_read.as_ref(), obj, step).await },
        |obj, step, mut values| async move {
            let rhs = values
                .pop()
                .ok_or_else(|| invalid_index("dictionary assignment value is missing"))?;
            dictionary_write_step(runtime_for_write.as_ref(), obj, step, rhs).await
        },
        None,
    )
    .await
}

async fn dictionary_write_step(
    runtime: Option<&crate::context::RuntimeContext>,
    obj: Value,
    step: crate::object::indexing::ObjectSubscript,
    rhs: Value,
) -> BuiltinResult<RootedValue> {
    let mut object = into_dictionary_object(obj, "dictionary.subsasgn")?;
    let value = match step.kind() {
        crate::object::indexing::ObjectIndexKind::Member => {
            let crate::object::indexing::ObjectIndexSelector::Member(field) = step.selector()
            else {
                return Err(invalid_index(
                    "dictionary: expected a typed member selector",
                ));
            };
            let field = field.as_str();
            if field != "Keys" && field != "Values" {
                return Err(invalid_variable(format!(
                    "dictionary: unknown property '{field}'"
                )));
            }
            crate::execution::object::replacement::replace_property(
                runtime,
                &mut object,
                field,
                rhs,
                |message, source| match runtime {
                    Some(runtime) => {
                        crate::context::host_allocation::host_allocation_runtime_error(
                            Some(runtime),
                            "RunMat:dictionary:HostAllocation",
                            message,
                            source,
                        )
                    }
                    None => invalid_variable(format!("dictionary: {message}: {source}")),
                },
                |message| invalid_variable(format!("dictionary: {message}")),
            )?;
            Value::Object(object)
        }
        crate::object::indexing::ObjectIndexKind::Paren
        | crate::object::indexing::ObjectIndexKind::Brace => {
            return dictionary_assign_selector_in_context(runtime, object, step.selector(), rhs);
        }
    };
    match runtime {
        Some(runtime) => RootedValue::in_context(value, runtime),
        None => RootedValue::new(value).map_err(|error| error.into_runtime_error()),
    }
}

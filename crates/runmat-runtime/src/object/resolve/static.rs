use super::*;

pub(super) fn load_static_member_with_caller(
    cls: &ClassIdentity,
    field: &str,
    caller_function_name: MemberCaller<'_>,
) -> Result<Value, RuntimeError> {
    if let Some((p, owner)) =
        crate::class_registry::lookup_property(cls, &runmat_types::MemberName::from(field))
    {
        if !p.is_static {
            return Err(mex(
                "RunMat:PropertyStaticAccess",
                &format!("Property '{}' is not static", field),
            ));
        }
        if !access_permitted(&owner, &p.get_access, caller_function_name) {
            return Err(mex(
                IDENT_PROPERTY_PRIVATE_ACCESS,
                &format!("Property '{}' is private", field),
            ));
        }
        if let Some(v) = crate::class_registry::get_static_property_value(&owner, field) {
            Ok(v)
        } else if let Some(v) = &p.default_value {
            Ok(v.clone())
        } else {
            Ok(Value::Tensor(
                Tensor::new(vec![], vec![0, 0]).expect("empty tensor"),
            ))
        }
    } else if let Some((m, _owner)) =
        crate::class_registry::lookup_method(cls, &runmat_types::MethodName::from(field))
    {
        if !m.is_static {
            return Err(mex(
                "RunMat:MethodStaticAccess",
                &format!("Method '{}' is not static", field),
            ));
        }
        let binding =
            crate::class_registry::lookup_bound_method(cls, &runmat_types::MethodName::from(field))
                .and_then(|method| method.bound_function);
        let source_file = binding
            .as_ref()
            .and_then(|binding| crate::user_functions::source_file_for(binding.function))
            .map(Into::into);
        Ok(Value::Closure(Closure::from_data(
            runmat_value::ClosureData {
                lexical_environment: None,
                function_name: m.function_name.into(),
                binding,
                source_role: runmat_types::FunctionSourceRole::Method,
                source_file,
                captures: vec![].into(),
            },
        )))
    } else if crate::class_registry::class_has_enumeration_member(cls, field) {
        Ok(enumeration_value_unbounded(cls, field))
    } else if field == CLASS_EMPTY_METHOD && crate::class_registry::get_class(cls).is_some() {
        // Every class inherits the static `empty` method; without arguments it
        // returns a 0x0 object array of the class.
        runmat_value::ObjectArray::empty(cls.clone(), vec![0, 0])
            .map(Value::ObjectArray)
            .map_err(Into::into)
    } else if let Some(value) = super::meta_class::meta_class_property(cls, field) {
        // A class reference is a meta.class value (`?Name`, `metaclass`).
        Ok(value)
    } else if let Some(list) = super::meta_class::meta_class_list_property(cls, field) {
        list.map_err(Into::into)
    } else {
        let qualified = external_qualified_display_name(cls.display_name(), field);
        if let Some(builtin) = crate::dispatcher::observed_dispatch_builtin_name(&qualified) {
            Ok(Value::Closure(Closure::from_data(
                runmat_value::ClosureData {
                    lexical_environment: None,
                    function_name: builtin.0.into(),
                    binding: None,
                    source_role: runmat_types::FunctionSourceRole::Method,
                    source_file: None,
                    captures: vec![].into(),
                },
            )))
        } else {
            Err(format!("Unknown property '{}' on class {}", field, cls).into())
        }
    }
}

/// Nested stores propagate a mutated handle back through the property.
/// The constant binding itself must still point to the original handle.
pub(super) fn constant_handle_writeback(
    owner: &ClassIdentity,
    field: &str,
    rhs: &Value,
    caller: MemberCaller<'_>,
) -> Result<bool, RuntimeError> {
    if !caller.writeback {
        return Ok(false);
    }
    let Value::HandleObject(updated) = rhs else {
        return Ok(false);
    };
    Ok(
        matches!(load_static_member_with_caller(owner,field,caller)?, Value::HandleObject(original) if original == *updated),
    )
}

pub(crate) const CLASS_EMPTY_METHOD: &str = "empty";
const ENUMERATION_MEMBER_PROPERTY: &str = "__enum_member__";
fn enumeration_value_unbounded(class: &ClassIdentity, member: &str) -> Value {
    let mut value = runmat_value::UnboundedObjectBuilder::new(class.clone());
    value.insert(
        ENUMERATION_MEMBER_PROPERTY.to_owned(),
        Value::string(member.to_owned()),
    );
    Value::Object(value.finish())
}
/// Decode the same carrier written by canonical static-member construction.
/// Consumers retain responsibility for their typed class/member contract.
pub(crate) fn enumeration_member_name(object: &runmat_value::ObjectInstance) -> Option<&str> {
    match object.property(ENUMERATION_MEMBER_PROPERTY) {
        Some(Value::String(name)) => name.as_str(),
        _ => None,
    }
}
/// Publish a registered member through the canonical original object allocator.
pub(crate) fn enumeration_value_in(
    runtime: Option<&crate::context::RuntimeContext>,
    class: &ClassIdentity,
    member: &str,
) -> crate::BuiltinResult<RootedValue> {
    crate::context::with_original_scope(runtime, || {
        if !crate::class_registry::class_has_enumeration_member(class, member) {
            return Err(
                crate::build_runtime_error("unregistered enumeration member")
                    .with_identifier("RunMat:EnumerationMember")
                    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
                    .build(),
            );
        }
        let value = Value::String(crate::call::argument_text::copy_str(member, runtime)?.into());
        crate::execution::object::construct_object_from_borrowed_fields(
            runtime,
            class.display_name(),
            [(ENUMERATION_MEMBER_PROPERTY, &value)].into_iter(),
        )
    })
}

/// Materialize a member using its declared constructor. Cache only a successful
/// result, and only for the class revision that issued the constructor.
pub(crate) async fn declared_enum_member(
    runtime: Option<&crate::context::RuntimeContext>,
    class: &ClassIdentity,
    member: &str,
) -> crate::BuiltinResult<RootedValue> {
    let name =
        runmat_types::MethodName::from(class.display_name().rsplit('.').next().unwrap_or_default());
    let (Some(runtime), Some(number), Some(method)) = (
        runtime,
        crate::class_registry::enumeration_number(class, member),
        crate::class_registry::lookup_bound_method(class, &name),
    ) else {
        return enumeration_value_in(runtime, class, member);
    };
    let revision = method.registry_generation;
    if let Some(value) = crate::class_registry::enum_instance(class, member, revision) {
        return RootedValue::in_context(value, runtime);
    }
    let mut receiver = crate::create_class_object_by_identity(class.clone()).await?;
    // A normal constructor call can also have a preallocated receiver. Mark
    // only the receiver used to evaluate the declared member's initializer.
    if let Value::Object(object) = &mut receiver {
        super::property_store::replace_stored_property(
            Some(runtime),
            object,
            ENUMERATION_MEMBER_PROPERTY,
            Value::string(member.to_owned()),
        )?;
    }
    let args = [Value::Num(number)];
    let outputs = crate::with_constructor_receiver(receiver, async {
        if let Some(binding) = method.bound_function {
            crate::user_functions::try_call_bound_function_in_context(runtime, binding, &args, 1)
                .await
        } else {
            crate::user_functions::try_call_semantic_function_by_name_in_context(
                Some(runtime),
                &method.declaration.function_name,
                &args,
                1,
            )
            .await
        }
    })
    .await
    .ok_or_else(|| {
        mex(
            "RunMat:EnumerationMember",
            "Missing enumeration constructor",
        )
    })??;
    let result = outputs.try_into_single()?;
    let mut value = result.value().clone();
    let Value::Object(object) = &mut value else {
        return Err(mex(
            "RunMat:EnumerationMember",
            "Expected an enumeration object",
        ));
    };
    super::property_store::replace_stored_property(
        Some(runtime),
        object,
        ENUMERATION_MEMBER_PROPERTY,
        Value::string(member.to_owned()),
    )?;
    let rooted = RootedValue::in_context(value, runtime)?;
    crate::class_registry::remember_enum_instance(class, member, revision, rooted.value().clone());
    Ok(rooted)
}

/// Resolve scalar conversions from the currently admitted class declaration.
pub async fn lookup_enumeration_value(
    runtime: &crate::context::RuntimeContext,
    class: &ClassIdentity,
    input: &Value,
) -> crate::BuiltinResult<Option<RootedValue>> {
    if matches!(runtime.captured_constructor_receiver(), Some(Value::Object(receiver))
        if receiver.class_name() == class && enumeration_member_name(receiver).is_some())
    {
        return Ok(None);
    }
    let Some(members) = crate::class_registry::class_enumeration_members(class) else {
        return Ok(None);
    };
    let member = match input {
        Value::Num(n) => members
            .into_iter()
            .find(|name| crate::class_registry::enumeration_number(class, name) == Some(*n)),
        Value::Int(n) => n.to_exact_f64().and_then(|number| {
            members
                .into_iter()
                .find(|name| crate::class_registry::enumeration_number(class, name) == Some(number))
        }),
        _ => crate::builtins::common::validation::value_text_scalar_string(input),
    }
    .ok_or_else(|| {
        mex(
            "RunMat:EnumerationMember",
            "Expected a declared enumeration member",
        )
    })?;
    declared_enum_member(Some(runtime), class, &member)
        .await
        .map(Some)
}

pub fn load_static_member(
    class: &ClassIdentity,
    field: &str,
    caller_function_name: Option<&str>,
) -> Result<Value, RuntimeError> {
    load_static_member_with_caller(class, field, MemberCaller::named(caller_function_name))
}

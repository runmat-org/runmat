//! Borrowed frame admission at the same member read owner.
use super::*;
pub fn read_member_sequence_with_context<'a>(
    context: Option<&'a crate::context::RuntimeContext>,
    base: Value,
    field: String,
    allow_init: bool,
    caller_function_name: Option<&'a str>,
) -> impl std::future::Future<Output = Result<RootedValueSequence, RuntimeError>> + 'a {
    read_member_sequence_with_caller(
        context,
        base,
        field,
        allow_init,
        MemberCaller::named(caller_function_name),
    )
}
pub fn read_member_sequence_text_with_context<'a>(
    context: Option<&'a crate::context::RuntimeContext>,
    base: Value,
    field: runmat_value::Utf8Text,
    allow_init: bool,
    caller_function_name: Option<&'a str>,
) -> impl std::future::Future<Output = Result<RootedValueSequence, RuntimeError>> + 'a {
    read_member_sequence_text_with_caller(
        context,
        base,
        field,
        allow_init,
        MemberCaller::named(caller_function_name),
    )
}
fn bare_method(
    base: &Value,
    field: &str,
    access: &crate::object::protocol::ObjectAccessContext,
) -> Result<Option<(crate::object::protocol::ResolvedObjectMethod, bool)>, RuntimeError> {
    use crate::object::protocol;
    // Stored properties and overloaded subsref take precedence. Only
    // literal dot syntax admits a call without explicit parentheses.
    if matches!(base, Value::HandleObject(_) | Value::Object(_))
        && has_stored_member(base, &field.into())? == MemberPresence::Absent
        && ProtocolDispatch::Resolve
            .resolve_member(base, protocol::ObjectProtocol::Subsref, access)?
            .is_none()
    {
        return protocol::resolve_dotted_method(base, &field.into(), access);
    }
    Ok(None)
}

pub async fn read_dotted_statement_with_access(
    context: &crate::context::RuntimeContext,
    base: Value,
    field: String,
    access: &crate::object::protocol::ObjectAccessContext,
) -> Result<Option<RootedValue>, RuntimeError> {
    if let Some((method, is_static)) = bare_method(&base, &field, access)? {
        let args = if is_static { Vec::new() } else { vec![base] };
        let _outputs = crate::output_context::push_output_count(0)?;
        return crate::object::protocol::invoke_resolved_object_method_for_statement(
            Some(context),
            &method,
            crate::execution::RootedValues::in_context(args, context)?.into(),
        )
        .await?
        .into_optional_first();
    }
    read_member_sequence_with_access(Some(context), base, field, false, None, access)
        .await?
        .try_into_single()
        .map(Some)
}

pub fn read_dotted_sequence_with_access<'a>(
    context: &'a crate::context::RuntimeContext,
    base: Value,
    field: String,
    caller: Option<&'a str>,
    access: &'a crate::object::protocol::ObjectAccessContext,
    outputs: usize,
) -> impl std::future::Future<Output = Result<RootedValueSequence, RuntimeError>> + 'a {
    async move {
        use crate::object::protocol;
        if let Some((method, is_static)) = bare_method(&base, &field, access)? {
            let args = if is_static { Vec::new() } else { vec![base] };
            let _outputs = crate::output_context::push_output_count(outputs)?;
            return protocol::invoke_resolved_object_method_in_context(
                context, &method, args, outputs,
            )
            .await;
        }
        read_member_sequence_with_access(Some(context), base, field, false, caller, access).await
    }
}

pub fn read_member_sequence_with_access<'a>(
    context: Option<&'a crate::context::RuntimeContext>,
    base: Value,
    field: String,
    allow_init: bool,
    caller_function_name: Option<&'a str>,
    access: &'a crate::object::protocol::ObjectAccessContext,
) -> impl std::future::Future<Output = Result<RootedValueSequence, RuntimeError>> + 'a {
    read_member_sequence_with_caller(
        context,
        base,
        field,
        allow_init,
        MemberCaller::frame(caller_function_name, access),
    )
}
pub fn read_member_sequence_text_with_access<'a>(
    context: Option<&'a crate::context::RuntimeContext>,
    base: Value,
    field: runmat_value::Utf8Text,
    allow_init: bool,
    caller_function_name: Option<&'a str>,
    access: &'a crate::object::protocol::ObjectAccessContext,
) -> impl std::future::Future<Output = Result<RootedValueSequence, RuntimeError>> + 'a {
    read_member_sequence_text_with_caller(
        context,
        base,
        field,
        allow_init,
        MemberCaller::frame(caller_function_name, access),
    )
}
pub fn load_member_with_access<'a>(
    context: Option<&'a crate::context::RuntimeContext>,
    base: Value,
    field: String,
    allow_init: bool,
    caller_function_name: Option<&'a str>,
    access: &'a crate::object::protocol::ObjectAccessContext,
) -> impl std::future::Future<Output = Result<RootedValue, RuntimeError>> + 'a {
    futures::FutureExt::map(
        read_member_sequence_with_access(
            context,
            base,
            field,
            allow_init,
            caller_function_name,
            access,
        ),
        |result| result.and_then(RootedValueSequence::try_into_single),
    )
}

pub(crate) fn read_member_sequence_text_with_optional_access<'a>(
    context: Option<&'a crate::context::RuntimeContext>,
    base: Value,
    field: runmat_value::Utf8Text,
    allow_init: bool,
    caller_function_name: Option<&'a str>,
    access: Option<&'a crate::object::protocol::ObjectAccessContext>,
) -> impl std::future::Future<Output = Result<RootedValueSequence, RuntimeError>> + 'a {
    let caller = match access {
        Some(access) => MemberCaller::frame(caller_function_name, access),
        None => MemberCaller::named(caller_function_name),
    };
    read_member_sequence_text_with_caller(context, base, field, allow_init, caller)
}

pub(crate) fn read_default_member_sequence_text_with_optional_access<'a>(
    context: Option<&'a crate::context::RuntimeContext>,
    base: Value,
    field: runmat_value::Utf8Text,
    allow_init: bool,
    caller_function_name: Option<&'a str>,
    access: Option<&'a crate::object::protocol::ObjectAccessContext>,
) -> impl std::future::Future<Output = Result<RootedValueSequence, RuntimeError>> + 'a {
    let caller = match access {
        Some(access) => MemberCaller::frame(caller_function_name, access),
        None => MemberCaller::named(caller_function_name),
    };
    read_member_sequence_text_with_dispatch(
        context,
        base,
        field,
        allow_init,
        caller,
        ProtocolDispatch::Default,
    )
}

use runmat_builtins::FUNCTIONS_ERROR_HANDLE_UNSUPPORTED;
use runmat_value::Value;

#[derive(Debug, Clone, Copy)]
enum FunctionHandleKind {
    Simple,
    Anonymous,
    Scoped,
    InvocationScoped,
    Nested,
    Unknown,
}

impl FunctionHandleKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Simple => "simple",
            Self::Anonymous => "anonymous",
            Self::Scoped => "scopedfunction",
            Self::InvocationScoped => "scopedcallable",
            Self::Nested => "nested",
            Self::Unknown => "unknown",
        }
    }
}

fn metadata_struct(
    function: runmat_value::Utf8Text,
    kind: FunctionHandleKind,
    file: runmat_value::Utf8Text,
) -> Value {
    let mut info = runmat_value::UnboundedStructValueBuilder::new();
    info.insert(
        "function",
        Value::String(runmat_value::StringElement::Text(function)),
    );
    info.insert("type", Value::string(kind.as_str().to_string()));
    info.insert(
        "file",
        Value::String(runmat_value::StringElement::Text(file)),
    );
    Value::Struct(info.finish())
}

fn role_kind(role: runmat_types::FunctionSourceRole) -> Option<FunctionHandleKind> {
    Some(match role {
        runmat_types::FunctionSourceRole::Primary | runmat_types::FunctionSourceRole::Method => {
            FunctionHandleKind::Simple
        }
        runmat_types::FunctionSourceRole::Local => FunctionHandleKind::Scoped,
        runmat_types::FunctionSourceRole::Nested => FunctionHandleKind::Nested,
        runmat_types::FunctionSourceRole::Anonymous => FunctionHandleKind::Anonymous,
        runmat_types::FunctionSourceRole::Unknown | runmat_types::FunctionSourceRole::Synthetic => {
            return None
        }
    })
}

pub(crate) fn dispatch_functions(handle: Value) -> crate::BuiltinResult<Value> {
    match handle {
        Value::ScopedFunctionHandle(_) => Ok(metadata_struct(
            runmat_value::Utf8Text::new("<invocation-scoped callable>".to_owned()),
            FunctionHandleKind::InvocationScoped,
            runmat_value::Utf8Text::default(),
        )),
        Value::FunctionHandle(name)
        | Value::ExternalFunctionHandle(name)
        | Value::MethodFunctionHandle(name) => Ok(metadata_struct(
            name.into_text_owner(),
            FunctionHandleKind::Simple,
            runmat_value::Utf8Text::default(),
        )),
        Value::BoundFunctionHandle(handle) => {
            let data = handle.into_data();
            let kind = role_kind(data.source_role).unwrap_or(FunctionHandleKind::Unknown);
            let file = data.source_file.unwrap_or_default();
            Ok(metadata_struct(data.name, kind, file))
        }
        Value::Closure(closure) => {
            let data = closure.into_data();
            let kind = role_kind(data.source_role).unwrap_or(FunctionHandleKind::Unknown);
            let file = data.source_file.unwrap_or_default();
            Ok(metadata_struct(data.function_name, kind, file))
        }
        _ => Err(crate::runtime_descriptor_error(
            "functions",
            &FUNCTIONS_ERROR_HANDLE_UNSUPPORTED,
        )),
    }
}

#[runmat_macros::runtime_builtin(
    name = "functions",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::function_metadata"
)]
pub fn functions_builtin_registered(handle: Value) -> crate::BuiltinResult<Value> {
    dispatch_functions(handle)
}

#[cfg(test)]
mod tests;

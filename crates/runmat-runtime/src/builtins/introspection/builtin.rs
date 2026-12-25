#[cfg(test)]
use runmat_builtins::{
    BuiltinIntegerBackendRule, BuiltinOutputMode, BuiltinParamArity, BUILTIN_DESCRIPTOR,
    BUILTIN_INTEGER_CAPABILITIES,
};
use runmat_macros::runtime_builtin;
#[cfg(test)]
use runmat_value::Value;

use crate::execution::RootedValue;

#[cfg(test)]
#[path = "builtin/ownership_tests.rs"]
mod ownership_tests;

async fn call_registered(
    runtime: Option<&crate::context::RuntimeContext>,
    name: &str,
    arguments: crate::call::BuiltinArguments,
    requested_outputs: usize,
) -> crate::BuiltinResult<RootedValue> {
    crate::context::check_active_host()?;
    let result = crate::dispatcher::call_retained_registered_builtin_sequence_with_outputs(
        name,
        arguments,
        requested_outputs,
        runtime,
    )
    .await
    .and_then(crate::call::arguments::project_rooted_legacy_builtin_value_abi);
    crate::context::check_active_host()?;
    result
}

#[runtime_builtin(
    name = "builtin",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::builtin"
)]
pub async fn builtin_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    name: runmat_value::Utf8Text,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<RootedValue> {
    let requested_outputs = crate::output_count::current_output_count().unwrap_or(1);
    call_registered(runtime.as_ref(), &name, rest, requested_outputs).await
}

#[cfg(test)]
mod tests;

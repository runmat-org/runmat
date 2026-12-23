//! Hidden `switch` case test shared by the bytecode and native executors.
//!
//! MATLAB `switch` (R2026a reference page) matches a case when:
//! - the switch or case value is text: `strcmp(case, switch)` is true, so char
//!   vectors of different lengths simply do not match;
//! - otherwise: `case == switch` is true (objects use their `eq`);
//! - the case is a cell array: any element matches by the two rules above.
//!
//! The result is a value the executors reduce with their branch truth rule
//! (nonempty and all nonzero).

use crate::execution::RootedValue;
use runmat_macros::runtime_builtin;
use runmat_value::Value;

pub const SWITCH_CASE_MATCHES_BUILTIN_NAME: &str = "__runmat_switch_case_matches__";

fn is_text(value: &Value) -> bool {
    matches!(
        value,
        Value::CharArray(_) | Value::String(_) | Value::StringArray(_)
    )
}

async fn call(
    runtime: Option<&crate::context::RuntimeContext>,
    name: &str,
    args: &[Value],
) -> crate::BuiltinResult<RootedValue> {
    match runtime {
        Some(runtime) => crate::call_builtin_async_in_context(runtime, name, args).await,
        None => crate::call_builtin_async(name, args).await,
    }
}

async fn element_matches(
    runtime: Option<&crate::context::RuntimeContext>,
    switch_value: &Value,
    case: &Value,
) -> crate::BuiltinResult<RootedValue> {
    if is_text(switch_value) || is_text(case) {
        return call(runtime, "strcmp", &[case.clone(), switch_value.clone()]).await;
    }
    call(runtime, "eq", &[case.clone(), switch_value.clone()]).await
}

async fn truth(
    runtime: Option<&crate::context::RuntimeContext>,
    value: &Value,
) -> crate::BuiltinResult<bool> {
    match runtime {
        Some(runtime) => {
            crate::condition::control_flow_truth_from_value(runtime, value, "switch case").await
        }
        None => crate::condition::logical_truth_from_value(value, "switch case").await,
    }
}

#[runtime_builtin(
    name = "__runmat_switch_case_matches__",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::switch_case_matches"
)]
pub async fn switch_case_matches_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    switch_value: Value,
    case: Value,
) -> crate::BuiltinResult<RootedValue> {
    let runtime = runtime.as_ref();
    let Value::Cell(cell) = &case else {
        return element_matches(runtime, &switch_value, &case).await;
    };
    for element in cell.iter_column_major() {
        if matches!(element, Value::Cell(_)) {
            continue;
        }
        let result = element_matches(runtime, &switch_value, element).await?;
        if truth(runtime, result.value()).await? {
            return RootedValue::new(Value::Bool(true)).map_err(|error| error.into_runtime_error());
        }
    }
    RootedValue::new(Value::Bool(false)).map_err(|error| error.into_runtime_error())
}

#[cfg(test)]
mod tests;

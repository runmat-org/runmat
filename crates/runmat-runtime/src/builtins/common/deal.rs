use crate::build_runtime_error;
pub use runmat_builtins::{
    DEAL_DESCRIPTOR, DEAL_EXTENSIONS, DEAL_INTEGER_CAPABILITIES, DEAL_RESIDENT_INPUT_EXTENSION,
};
use runmat_value::Value;
#[runmat_macros::runtime_builtin(
    name = "deal",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::common::deal"
)]
pub async fn deal_builtin_registered(
    runtime: Option<crate::context::RuntimeContext>,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let out_count = crate::output_count::current_output_count().unwrap_or(1);
    let valid_count = rest.len() == 1 || rest.len() == out_count;
    if !valid_count {
        return Err(build_runtime_error(
            "deal: the number of outputs must match the number of inputs unless there is exactly one input",
        )
        .with_builtin("deal")
        .with_identifier("RunMat:deal:InputOutputCountMismatch")
        .build());
    }
    if rest.iter().any(crate::value_contains_gpu) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &DEAL_RESIDENT_INPUT_EXTENSION,
            "deal",
        )?;
    }
    if out_count == 0 {
        return Ok(Value::output_list(Vec::new()));
    }
    if rest.len() == 1 && out_count == 1 {
        return Ok(rest.into_iter().next().expect("one deal input"));
    }
    let arguments = rest.into_function_arguments();
    let outputs = crate::execution::RootedValues::transform_arguments(
        &arguments,
        out_count,
        None,
        runtime.as_ref(),
        |index| {
            Ok(arguments
                .get(if arguments.len() == 1 { 0 } else { index })
                .expect("validated deal output arity")
                .clone())
        },
    )?;
    Ok(outputs.with_owned_output_storage(Value::OutputList))
}

#[cfg(all(test, feature = "wgpu"))]
#[path = "deal/wgpu_tests.rs"]
mod wgpu_tests;

#[cfg(test)]
mod tests;

//! Language dispatch for placement by the selected native graphics host.

use crate::{call::BuiltinArguments, context::RuntimeContext, BuiltinResult};
use runmat_builtins::{BuiltinErrorDescriptor, MOVEGUI_INVALID_INPUT, MOVEGUI_TOO_MANY_OUTPUTS};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

#[runtime_builtin(
    name = "movegui",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    builtin_path = "crate::builtins::plotting::movegui"
)]
pub async fn movegui_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<Value> {
    if requested_outputs.is_some_and(|count| count != 0) {
        return Err(descriptor_error(&MOVEGUI_TOO_MANY_OUTPUTS));
    }
    if arguments.len() > 2 {
        return Err(descriptor_error(&MOVEGUI_INVALID_INPUT));
    }
    let unavailable = crate::context::native_placement_unavailable;
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    {
        let runtime = runtime.ok_or_else(unavailable)?;
        runtime
            .scope(runtime.place_native_figure_arguments(arguments.view()))
            .await?;
        Ok(Value::output_list(Vec::new()))
    }
    #[cfg(not(all(feature = "gui", not(target_arch = "wasm32"))))]
    {
        let _ = runtime;
        Err(unavailable())
    }
}

fn descriptor_error(descriptor: &BuiltinErrorDescriptor) -> crate::RuntimeError {
    let mut error = crate::build_runtime_error(descriptor.message).with_builtin("movegui");
    if let Some(identifier) = descriptor.identifier {
        error = error.with_identifier(identifier);
    }
    error.build()
}

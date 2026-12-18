use super::{controls::error, service};
use crate::context::RuntimeContext;
use runmat_builtins::{PREFDIR_DESCRIPTOR, PREFDIR_ERROR_TOO_MANY_OUTPUTS};
use runmat_macros::runtime_builtin;
use runmat_value::{CharArray, Value};

#[runtime_builtin(
    name = "prefdir",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::repl_fs::preferences::prefdir"
)]
pub(in crate::builtins::io::repl_fs) async fn prefdir_builtin(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &PREFDIR_DESCRIPTOR,
        &PREFDIR_ERROR_TOO_MANY_OUTPUTS,
        "prefdir",
    )?;
    if args.len() > 1 {
        return Err(error("prefdir", "prefdir: too many input arguments"));
    }
    let create = match args.get(0) {
        None => false,
        Some(Value::Num(1.0) | Value::Bool(true)) => true,
        Some(Value::Num(0.0) | Value::Bool(false)) => false,
        _ => return Err(error("prefdir", "prefdir: expected a scalar zero or one")),
    };
    let (runtime, preferences) = service::required(runtime, "prefdir")?;
    let path = preferences
        .directory(runtime, create)
        .await
        .map_err(|source| service::service_error("prefdir", source))?
        .ok_or_else(|| error("prefdir", "prefdir: this host has no settings directory"))?;
    Ok(Value::CharArray(CharArray::new_row(
        &crate::builtins::common::fs::path_to_string(&path),
    )))
}

use runmat_builtins::{ISFOLDER_ERROR_ARITY, ISFOLDER_ERROR_PATH};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

#[runtime_builtin(
    name = "isfolder",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::repl_fs::path_predicate::isfolder"
)]
async fn isfolder_builtin(args: crate::call::BuiltinArguments) -> crate::BuiltinResult<Value> {
    folder_exists(args, "isfolder").await
}

#[runtime_builtin(
    name = "isdir",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::repl_fs::path_predicate::isfolder"
)]
async fn isdir_builtin(args: crate::call::BuiltinArguments) -> crate::BuiltinResult<Value> {
    folder_exists(args, "isdir").await
}

async fn folder_exists(
    args: crate::call::BuiltinArguments,
    name: &'static str,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::ISFOLDER_DESCRIPTOR,
        &runmat_builtins::ISFOLDER_ERROR_TOO_MANY_OUTPUTS,
        name,
    )?;
    super::execute::evaluate(
        args.view(),
        name,
        &ISFOLDER_ERROR_ARITY,
        &ISFOLDER_ERROR_PATH,
        runmat_filesystem::FsMetadata::is_dir,
    )
    .await
}

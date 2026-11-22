mod errors;
mod exclusions;
mod execute;
mod input;
mod output;
mod root;
mod traversal;

#[cfg(test)]
mod tests;

use runmat_macros::runtime_builtin;
use runmat_value::Value;

#[runtime_builtin(
    name = "genpath",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::repl_fs::genpath"
)]
async fn genpath_builtin(args: crate::call::BuiltinArguments) -> crate::BuiltinResult<Value> {
    execute::run(args).await
}

pub(crate) async fn test_fixture_folders(
    folder: &str,
    include_subfolders: bool,
) -> crate::BuiltinResult<Vec<String>> {
    let root = root::resolve(Some(folder)).await?;
    if include_subfolders {
        traversal::collect(&root, &exclusions::Exclusions::default()).await
    } else {
        Ok(vec![root.canonical])
    }
}

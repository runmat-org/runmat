mod arguments;
pub(crate) mod packages;
mod errors;
mod execute;
mod operation;
pub(crate) mod specification;

#[cfg(test)]
mod tests;

use runmat_macros::runtime_builtin;
use runmat_value::Value;

#[runtime_builtin(
    name = "addpath",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::repl_fs::addpath"
)]
async fn addpath_builtin(args: crate::call::BuiltinArguments) -> crate::BuiltinResult<Value> {
    execute::run(args).await
}

pub(crate) async fn install_test_fixture_path(
    runtime: &crate::context::RuntimeContext,
    directories: Vec<String>,
    at_end: bool,
) -> crate::BuiltinResult<crate::builtins::common::path_state::TestPathFixtureScope> {
    let path_error = |source| {
        crate::build_runtime_error(format!("PathFixture: {source}"))
            .with_identifier("RunMat:Testing:InvalidFixture")
            .with_source(source)
            .build()
    };
    let path = runtime.search_path().ok_or_else(|| {
        path_error(std::io::Error::new(
            std::io::ErrorKind::NotConnected,
            "active test has no selected search path",
        ))
    })?;
    let snapshot = path.snapshot_for_test_fixture().map_err(path_error)?;
    let request = arguments::Request {
        directories,
        position: if at_end {
            arguments::Position::End
        } else {
            arguments::Position::Begin
        },
    };
    let next = runtime
        .scope(operation::plan_from(request, snapshot.entries.clone()))
        .await?;
    runtime
        .cpu_cooperation()
        .checkpoint(0)
        .await
        .map_err(|source| source.into_runtime_error())?;
    path.install_test_fixture_path(snapshot, next)
        .map_err(path_error)
}

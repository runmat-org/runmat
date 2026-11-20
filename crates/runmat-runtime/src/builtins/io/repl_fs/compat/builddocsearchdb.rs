//! Public entry for the selected documentation indexer.

use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use crate::execution::RootedValueSequence;
use crate::BuiltinResult;

#[runmat_macros::runtime_builtin(
    name = "builddocsearchdb",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    output_sequence = true,
    builtin_path = "crate::builtins::io::repl_fs::compat::builddocsearchdb"
)]
async fn builddocsearchdb_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValueSequence> {
    let runtime = runtime.ok_or_else(|| {
        crate::runtime_error::semantic_error(
            "RunMat:builddocsearchdb:RuntimeContextUnavailable",
            "builddocsearchdb requires a selected Runtime session",
        )
    })?;
    runtime
        .build_toolbox_documentation_from_arguments(
            arguments.view(),
            requested_outputs.unwrap_or(0),
        )
        .await?;
    Ok(RootedValueSequence::empty())
}

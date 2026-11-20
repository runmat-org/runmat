//! Public web calls use the existing selected browser and Viewer owners.

use crate::call::BuiltinArguments;
use crate::context::{RuntimeContext, MAX_VIEWER_DOCUMENT_BYTES};
use crate::execution::RootedValueSequence;
use crate::BuiltinResult;

#[runmat_macros::runtime_builtin(
    name = "web",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    output_sequence = true,
    builtin_path = "crate::builtins::io::repl_fs::file_dialog::web"
)]
async fn web_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValueSequence> {
    let runtime = runtime.ok_or_else(|| {
        crate::runtime_error::semantic_error(
            "RunMat:web:RuntimeContextUnavailable",
            "web requires a selected Runtime session",
        )
    })?;
    runtime
        .execute_web_call(
            arguments.iter(),
            requested_outputs.unwrap_or(1),
            MAX_VIEWER_DOCUMENT_BYTES,
        )
        .await
}

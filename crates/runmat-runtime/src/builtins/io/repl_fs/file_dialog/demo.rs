//! Open product examples in the selected external browser.

use crate::call::BuiltinArguments;
use crate::context::RuntimeContext;
use crate::execution::RootedValueSequence;
use crate::BuiltinResult;

#[runmat_macros::runtime_builtin(
    name = "demo",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    output_sequence = true,
    builtin_path = "crate::builtins::io::repl_fs::file_dialog::demo"
)]
async fn demo_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValueSequence> {
    let runtime = runtime.ok_or_else(|| {
        crate::runtime_error::semantic_error(
            "RunMat:demo:BrowserUnavailable",
            "demo requires a browser launcher in the selected session",
        )
    })?;
    runtime
        .execute_selected_demo_call(arguments.iter(), requested_outputs.unwrap_or(0))
        .await?;
    Ok(RootedValueSequence::empty())
}

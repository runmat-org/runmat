//! Original-owner optional residual progress; off mode does not format a line.
use super::*;
use crate::context::RuntimeContext;
use runmat_builtins::OptimDisplay;
pub(super) enum Event {
    Iteration,
    Final,
}
pub(super) fn emit(
    runtime: Option<&RuntimeContext>,
    display: OptimDisplay,
    event: Event,
    line: impl FnOnce() -> String,
) -> BuiltinResult<()> {
    let enabled = match event {
        Event::Iteration => display == OptimDisplay::Iter,
        Event::Final => matches!(display, OptimDisplay::Iter | OptimDisplay::Final),
    };
    if enabled {
        crate::context::with_original_scope(runtime, || {
            crate::console::record_console_line(crate::console::ConsoleStream::Stdout, line())
        })?;
    }
    Ok(())
}
pub(super) fn finish(
    name: &str,
    runtime: Option<RuntimeContext>,
    display: OptimDisplay,
    result: LeastSquaresResult,
) -> BuiltinResult<LeastSquaresResult> {
    // An equation solver must check the residual before announcing convergence.
    if name != "fsolve" {
        terminal(name, runtime.as_ref(), display, &result)?;
    }
    Ok(result)
}

pub(in crate::builtins::math::optim) fn terminal(
    name: &str,
    runtime: Option<&RuntimeContext>,
    display: OptimDisplay,
    result: &LeastSquaresResult,
) -> BuiltinResult<()> {
    emit(runtime, display, Event::Final, || {
        format!(
            "{name}: {} iterations={} funcCount={}",
            result.message, result.iterations, result.func_count,
        )
    })
}

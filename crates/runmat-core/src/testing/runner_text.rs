//! Project completed test events to the calling session's selected console.

use runmat_runtime::console::ConsoleStream;
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::testing::{RunnerTextOutput, TestVerbosity};
use runmat_runtime::BuiltinResult;
use runmat_test::result::DiagnosticSeverity;

use super::CoreTestRun;

pub(super) fn report(
    caller: &RuntimeContext,
    run: &CoreTestRun,
    settings: RunnerTextOutput,
) -> BuiltinResult<()> {
    let write = |text: &str| caller.record_process_console(ConsoleStream::Stdout, text);
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut incomplete = 0usize;
    for result in &run.results {
        let state = result.state;
        passed += usize::from(state.is_success());
        failed += usize::from(state.failed);
        incomplete += usize::from(state.incomplete);
        if settings.progress >= TestVerbosity::Concise {
            write(if state.is_success() {
                "PASS "
            } else if state.failed {
                "FAIL "
            } else if state.incomplete {
                "INCOMPLETE "
            } else {
                "NOT RUN "
            })?;
            let name = result
                .report_identity
                .as_ref()
                .map_or(result.test_id.as_str(), |identity| {
                    identity.display_name.as_str()
                });
            write(name)?;
            write("\n")?;
        }
        if settings.diagnostics == TestVerbosity::None {
            continue;
        }
        for diagnostic in result
            .attempts
            .iter()
            .flat_map(|attempt| &attempt.diagnostics)
        {
            if diagnostic.identifier == "RunMat:Test:Log" {
                let level = diagnostic
                    .details
                    .iter()
                    .find(|detail| detail.label == "Verbosity")
                    .and_then(|detail| detail.value.parse().ok())
                    .and_then(TestVerbosity::from_level);
                if !level
                    .is_some_and(|level| level > TestVerbosity::None && level <= settings.logging)
                {
                    continue;
                }
            } else if diagnostic.severity == DiagnosticSeverity::Information
                && settings.diagnostics < TestVerbosity::Detailed
            {
                continue;
            }
            if settings.diagnostics >= TestVerbosity::Detailed && !diagnostic.identifier.is_empty()
            {
                write(&diagnostic.identifier)?;
                write(": ")?;
            }
            write(&diagnostic.message)?;
            write("\n")?;
            if settings.diagnostics == TestVerbosity::Verbose {
                for detail in &diagnostic.details {
                    write("  ")?;
                    write(&detail.label)?;
                    write(": ")?;
                    write(&detail.value)?;
                    write("\n")?;
                }
            }
        }
    }
    if settings.progress >= TestVerbosity::Terse {
        write(&format!(
            "{passed} passed, {failed} failed, {incomplete} incomplete\n"
        ))?;
    }
    Ok(())
}

//! Report each completed case to the calling session's selected console.

use runmat_runtime::console::ConsoleStream;
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::testing::{RunnerTextOutput, TestVerbosity};
use runmat_runtime::BuiltinResult;
use runmat_test::result::{DiagnosticSeverity, TestResult};

use super::CoreTestRun;

pub(super) fn report_case(
    caller: &RuntimeContext,
    result: &TestResult,
    settings: RunnerTextOutput,
) -> BuiltinResult<()> {
    let write = |text: &str| caller.record_process_console(ConsoleStream::Stdout, text);
    let state = result.state;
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
        return Ok(());
    }
    for diagnostic in result
        .attempts
        .iter()
        .flat_map(|attempt| &attempt.diagnostics)
    {
        if runmat_test::lifecycle::QualificationKind::passing_kind(&diagnostic.identifier).is_some()
        {
            continue;
        }
        if diagnostic.identifier == "RunMat:Test:Log" {
            if TestVerbosity::logged_level(diagnostic).is_none_or(|level| level > settings.logging)
            {
                continue;
            }
        } else if diagnostic.severity == DiagnosticSeverity::Information
            && settings.diagnostics < TestVerbosity::Detailed
        {
            continue;
        }
        if settings.diagnostics >= TestVerbosity::Detailed && !diagnostic.identifier.is_empty() {
            write(&diagnostic.identifier)?;
            write(": ")?;
        }
        write(&diagnostic.message)?;
        write("\n")?;
        for message in diagnostic.failure_diagnostics() {
            write(message)?;
            write("\n")?;
        }
        if settings.diagnostics >= TestVerbosity::Detailed {
            if diagnostic.severity == DiagnosticSeverity::Error {
                if let Some(source) = &diagnostic.source {
                    write(&format!(
                        "  {}:{}:{}\n",
                        source.relative_path, source.span.start_line, source.span.start_column
                    ))?;
                }
            }
            for detail in diagnostic.report_details(settings.diagnostics == TestVerbosity::Verbose)
            {
                write("  ")?;
                write(&detail.label)?;
                write(": ")?;
                write(&detail.value)?;
                write("\n")?;
            }
        }
    }
    Ok(())
}

pub(super) fn report_summary(
    caller: &RuntimeContext,
    run: &CoreTestRun,
    settings: RunnerTextOutput,
) -> BuiltinResult<()> {
    if settings.progress >= TestVerbosity::Terse {
        let (passed, failed, incomplete) = run.results.iter().fold(
            (0usize, 0usize, 0usize),
            |(passed, failed, incomplete), result| {
                (
                    passed + usize::from(result.state.is_success()),
                    failed + usize::from(result.state.failed),
                    incomplete + usize::from(result.state.incomplete),
                )
            },
        );
        caller.record_process_console(
            ConsoleStream::Stdout,
            &format!("{passed} passed, {failed} failed, {incomplete} incomplete\n"),
        )?;
    }
    Ok(())
}

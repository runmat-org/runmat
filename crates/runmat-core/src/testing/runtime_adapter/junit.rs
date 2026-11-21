//! Publish reports to the invoking runner's captured filesystem, not the child test's CWD.

use std::path::Path;

use runmat_runtime::builtins::testing::testrunner::JunitPluginSettings;
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::testing::{CapturedTestArtifact, TestVerbosity};
use runmat_runtime::BuiltinResult;
use runmat_test::event::TestEventPayload;
use runmat_test_runner::reporter::{JunitFailureDetail, JunitReporter, Reporter};

pub(super) struct ReportTarget {
    destination: CapturedTestArtifact,
    detail: JunitFailureDetail,
}

pub(super) fn capture(
    caller: Option<&RuntimeContext>,
    plugins: Vec<JunitPluginSettings>,
) -> BuiltinResult<Vec<ReportTarget>> {
    if plugins.is_empty() {
        return Ok(Vec::new());
    }
    let caller =
        caller.ok_or_else(|| report_error("report creation requires a selected caller"))?;
    runmat_runtime::testing::WorkerTestArtifactBoundary::check_caller_publication(caller)?;
    plugins
        .into_iter()
        .map(|plugin| {
            let destination =
                CapturedTestArtifact::capture(caller, Path::new(plugin.filename.as_str()))?;
            let detail = match plugin.detail {
                TestVerbosity::None => JunitFailureDetail::None,
                TestVerbosity::Terse => JunitFailureDetail::Terse,
                TestVerbosity::Concise => JunitFailureDetail::Concise,
                TestVerbosity::Detailed => JunitFailureDetail::Detailed,
                TestVerbosity::Verbose => JunitFailureDetail::Verbose,
            };
            Ok(ReportTarget {
                destination,
                detail,
            })
        })
        .collect()
}

pub(super) async fn write_reports(
    targets: Vec<ReportTarget>,
    run: &crate::testing::CoreTestRun,
    runtime: &RuntimeContext,
) -> BuiltinResult<()> {
    if targets.is_empty() {
        return Ok(());
    }
    let Some(TestEventPayload::RunFinished { result }) =
        run.events.last().map(|event| &event.payload)
    else {
        return Err(report_error(
            "the selected test run did not produce a terminal result",
        ));
    };
    for target in targets {
        if runtime.is_cancelled() {
            return Err(report_error(
                "test run was canceled before writing the JUnit report",
            ));
        }
        target.destination.check_before_write()?;
        let mut reporter = JunitReporter::for_xml_plugin(target.detail);
        for event in &run.events {
            reporter
                .event(event)
                .map_err(|error| report_error(error.to_string()))?;
        }
        let report = reporter
            .finish(result)
            .map_err(|error| report_error(error.to_string()))?;
        target.destination.publish(&report.bytes).await?;
    }
    Ok(())
}

fn report_error(message: impl Into<String>) -> runmat_runtime::RuntimeError {
    super::runtime_error("RunMat:Testing:JUnitReport", message)
}

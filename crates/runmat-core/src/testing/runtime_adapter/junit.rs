//! Publish reports to the invoking runner's captured filesystem, not the child test's CWD.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use runmat_filesystem::FsProvider;
use runmat_runtime::builtins::testing::testrunner::JunitPluginSettings;
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::testing::TestVerbosity;
use runmat_runtime::BuiltinResult;
use runmat_test::event::TestEventPayload;
use runmat_test_runner::reporter::{JunitFailureDetail, JunitReporter, Reporter};

pub(super) struct ReportTarget {
    provider: Arc<dyn FsProvider>,
    path: PathBuf,
    detail: JunitFailureDetail,
}

pub(super) async fn capture(
    caller: Option<&RuntimeContext>,
    plugins: Vec<JunitPluginSettings>,
) -> BuiltinResult<Vec<ReportTarget>> {
    if plugins.is_empty() {
        return Ok(Vec::new());
    }
    let caller =
        caller.ok_or_else(|| report_error("report creation requires a selected caller"))?;
    caller
        .scope(async move {
            plugins
                .into_iter()
                .map(|plugin| {
                    let (provider, path) = runmat_filesystem::capture_provider_path(Path::new(
                        plugin.filename.as_str(),
                    ))
                    .map_err(|error| {
                        report_error(format!("could not resolve report destination: {error}"))
                    })?;
                    let detail = match plugin.detail {
                        TestVerbosity::None => JunitFailureDetail::None,
                        TestVerbosity::Terse => JunitFailureDetail::Terse,
                        TestVerbosity::Concise => JunitFailureDetail::Concise,
                        TestVerbosity::Detailed => JunitFailureDetail::Detailed,
                        TestVerbosity::Verbose => JunitFailureDetail::Verbose,
                    };
                    Ok(ReportTarget {
                        provider,
                        path,
                        detail,
                    })
                })
                .collect()
        })
        .await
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
        let mut reporter = JunitReporter::for_xml_plugin(target.detail);
        for event in &run.events {
            reporter
                .event(event)
                .map_err(|error| report_error(error.to_string()))?;
        }
        let report = reporter
            .finish(result)
            .map_err(|error| report_error(error.to_string()))?;
        if runtime.is_cancelled() {
            return Err(report_error(
                "test run was canceled before writing the JUnit report",
            ));
        }
        target
            .provider
            .write(&target.path, &report.bytes)
            .await
            .map_err(|error| report_error(format!("could not write the JUnit report: {error}")))?;
    }
    Ok(())
}

fn report_error(message: impl Into<String>) -> runmat_runtime::RuntimeError {
    super::runtime_error("RunMat:Testing:JUnitReport", message)
}

use std::collections::{BTreeMap, HashMap};

use runmat_runtime::builtins::diagnostics::runtests::MatlabTestFilters;
use runmat_runtime::testing::{
    DiagnosticRecordingSettings, RunnerTextOutput, TestRunnerExecution, TestRunnerOutput,
};
use runmat_test::discovery::{FrozenTestRunSnapshot, SavedRunSource};
use runmat_value::Value;

use super::run::SuiteEntry;
use crate::{CompatMode, RunMatSession};

mod junit;

#[derive(Default)]
struct MatlabRunOptions {
    coverage: Option<MatlabCoverageSelection>,
    tap: Vec<runmat_runtime::builtins::testing::testrunner::TapFormat>,
    junit: Vec<runmat_runtime::builtins::testing::testrunner::JunitPluginSettings>,
    // An explicit suite runner may be silent or record no diagnostics.
    // Only an implicit runtests runner takes the default plugin settings.
    runner: Option<TestRunnerOutput>,
    exact_suite: Option<Vec<SuiteEntry>>,
    suite_source_revisions: BTreeMap<String, runmat_execution::Digest>,
}

pub(crate) fn services(
    compat: CompatMode,
    project: Option<runmat_package::FrozenProjectHandoff>,
    #[cfg(not(target_arch = "wasm32"))]
    child_tasks: runmat_runtime::context::RuntimeLocalTaskChildFactory,
    #[cfg(not(target_arch = "wasm32"))] parent_mex_lane: Option<
        runmat_runtime::foreign::MexNativeLaneChildFactory,
    >,
) -> runmat_runtime::testing::RuntimeTestServices {
    let run_project = project.clone();
    #[cfg(not(target_arch = "wasm32"))]
    let run_child_tasks = child_tasks.clone();
    #[cfg(not(target_arch = "wasm32"))]
    let run_parent_mex_lane = parent_mex_lane.clone();
    let run = move |caller: Option<runmat_runtime::context::RuntimeContext>,
                    args: runmat_runtime::call::BuiltinArguments,
                    options: MatlabRunOptions| {
        let project = run_project.clone();
        #[cfg(not(target_arch = "wasm32"))]
        let child_tasks = run_child_tasks.clone();
        #[cfg(not(target_arch = "wasm32"))]
        let parent_mex_lane = run_parent_mex_lane.clone();
        run_arguments_continuation(
            compat,
            project,
            caller,
            args,
            options,
            #[cfg(not(target_arch = "wasm32"))]
            child_tasks,
            #[cfg(not(target_arch = "wasm32"))]
            parent_mex_lane,
        )
    };
    let suite_run = run.clone();
    let discover_project = project;
    #[cfg(not(target_arch = "wasm32"))]
    let discover_child_tasks = child_tasks;
    #[cfg(not(target_arch = "wasm32"))]
    let discover_parent_mex_lane = parent_mex_lane;
    runmat_runtime::testing::RuntimeTestServices::new(
        move |caller, suite, plugins, output| {
            let (args, exact_suite, suite_source_revisions) =
                match suite_targets(&suite, caller.as_ref()) {
                    Ok(selection) => selection,
                    Err(error) => return Box::pin(async move { Err(error) }),
                };
            let coverage = plugins.iter().find_map(coverage_plugin_selection);
            let mut tap = Vec::new();
            let junit = match plugins.iter().try_fold(Vec::new(), |mut reports, plugin| {
                if let Some(format) =
                    runmat_runtime::builtins::testing::testrunner::tap_format(plugin)?
                {
                    tap.push(format);
                }
                if let Some(report) =
                    runmat_runtime::builtins::testing::testrunner::junit_plugin_settings(plugin)?
                {
                    reports.push(report);
                }
                Ok::<_, runmat_runtime::RuntimeError>(reports)
            }) {
                Ok(reports) => reports,
                Err(error) => return Box::pin(async move { Err(error) }),
            };
            let args =
                match runmat_runtime::call::BuiltinArguments::from_borrowed(&args, caller.as_ref())
                {
                    Ok(args) => args,
                    Err(error) => return Box::pin(async move { Err(error) }),
                };
            suite_run(
                caller,
                args,
                MatlabRunOptions {
                    coverage,
                    junit,
                    tap,
                    runner: Some(output),
                    exact_suite: Some(exact_suite),
                    suite_source_revisions,
                },
            )
        },
        move |caller, args| run(caller, args, MatlabRunOptions::default()),
        move |caller, args| {
            let project = discover_project.clone();
            #[cfg(not(target_arch = "wasm32"))]
            let child_tasks = discover_child_tasks.clone();
            #[cfg(not(target_arch = "wasm32"))]
            let parent_mex_lane = discover_parent_mex_lane.clone();
            Box::pin(discover_arguments(
                compat,
                project,
                caller,
                args,
                #[cfg(not(target_arch = "wasm32"))]
                child_tasks,
                #[cfg(not(target_arch = "wasm32"))]
                parent_mex_lane,
            ))
        },
    )
}

/// The service request owns its inputs and the complete child session. Queue
/// it on the caller's already-active driver before entering another lifecycle
/// or interpreter, rather than merely boxing a still-nested borrowed poll.
fn run_arguments_continuation(
    compat: CompatMode,
    project: Option<runmat_package::FrozenProjectHandoff>,
    caller: Option<runmat_runtime::context::RuntimeContext>,
    args: runmat_runtime::call::BuiltinArguments,
    options: MatlabRunOptions,
    #[cfg(not(target_arch = "wasm32"))]
    child_tasks: runmat_runtime::context::RuntimeLocalTaskChildFactory,
    #[cfg(not(target_arch = "wasm32"))] parent_mex_lane: Option<
        runmat_runtime::foreign::MexNativeLaneChildFactory,
    >,
) -> runmat_runtime::testing::RunSuiteFuture {
    let Some(runtime) = caller.as_ref().cloned() else {
        // Preserve the existing context-free error/argument-validation path;
        // there is no active parent supervisor to participate in here.
        return Box::pin(run_arguments(
            compat,
            project,
            caller,
            args,
            options,
            #[cfg(not(target_arch = "wasm32"))]
            child_tasks,
            #[cfg(not(target_arch = "wasm32"))]
            parent_mex_lane,
        ));
    };
    let publication = runtime.clone();
    // Factory admission accounts for the concrete owned request before it is
    // constructed. Its completion stays rooted across sibling scheduling.
    let admitted =
        runmat_runtime::execution::admit_rooted_result_with(&runtime, move || async move {
            let result = run_arguments(
                compat,
                project,
                caller,
                args,
                options,
                #[cfg(not(target_arch = "wasm32"))]
                child_tasks,
                #[cfg(not(target_arch = "wasm32"))]
                parent_mex_lane,
            )
            .await?;
            runmat_runtime::execution::RootedValue::in_context(result, &publication)
        });
    Box::pin(async move {
        let rooted =
            runmat_runtime::context::run_owned_request_continuation(&runtime, admitted?).await?;
        Ok(rooted.with_owned(|value| value))
    })
}

async fn run_arguments(
    compat: CompatMode,
    project: Option<runmat_package::FrozenProjectHandoff>,
    caller: Option<runmat_runtime::context::RuntimeContext>,
    args: runmat_runtime::call::BuiltinArguments,
    mut options: MatlabRunOptions,
    #[cfg(not(target_arch = "wasm32"))]
    child_tasks: runmat_runtime::context::RuntimeLocalTaskChildFactory,
    #[cfg(not(target_arch = "wasm32"))] parent_mex_lane: Option<
        runmat_runtime::foreign::MexNativeLaneChildFactory,
    >,
) -> runmat_runtime::BuiltinResult<Value> {
    let parallel_caller = if let Some(runner) = options
        .runner
        .as_ref()
        .filter(|runner| runner.execution == TestRunnerExecution::SelectedLocalProcessPool)
    {
        use super::run_parallel::parallel_failure;
        if runner.stop_on_failure {
            return Err(parallel_failure(
                "StopOnFailuresPlugin requires a serial test runner",
            ));
        }
        let caller = caller
            .as_ref()
            .filter(|caller| caller.execution().supports_test_parallel_waves())
            .ok_or_else(|| {
                parallel_failure("this host does not admit selected parallel test suites")
            })?;
        if options.exact_suite.is_none() || project.is_some() || runner.prebuilt_fixtures.is_some()
        {
            return Err(parallel_failure(
                "parallel workers cannot retain selected project state or live prebuilt fixtures",
            ));
        }
        Some(
            caller
                .clone()
                .with_cancellation_token(caller.cancellation()),
        )
    } else {
        None
    };
    let (snapshot, filters, (requested_coverage, strict), runner_text) = snapshot_from_arguments(
        compat,
        project.as_ref(),
        args,
        caller.as_ref(),
        options.exact_suite.as_deref_mut(),
    )
    .await?;
    validate_suite_sources(&snapshot, &options.suite_source_revisions)?;
    let report_targets = junit::capture(caller.as_ref(), options.junit)?;
    let runner = options
        .runner
        .unwrap_or_else(|| TestRunnerOutput::with_default_plugins(runner_text));
    let local_artifacts = caller.as_ref().map(|caller| {
        runmat_runtime::testing::LocalTestArtifacts::capture_for_runner(
            caller,
            runner.artifacts_root.as_ref().map(|root| root.as_str()),
        )
    });
    let reporter = runner.text.zip(caller.clone());
    let parent = caller.as_ref().map(|runtime| runtime.cancellation());
    let mut session = construct_child_session(
        compat,
        caller.as_ref(),
        #[cfg(not(target_arch = "wasm32"))]
        child_tasks,
        #[cfg(not(target_arch = "wasm32"))]
        parent_mex_lane,
    )?;
    // The child owns the outer continuation receipt before test procedures
    // create nested invocations. Retire only after report publication.
    let _admission = session.admit_execution(parent.as_ref());
    let _worker_artifacts = runmat_runtime::testing::WorkerTestArtifactBoundary::inherit(
        caller.as_ref(),
        session.runtime_context(),
    )?;
    if let Some(project) = project {
        #[cfg(not(target_arch = "wasm32"))]
        install_child_project(&mut session, project)?.await?;
        #[cfg(target_arch = "wasm32")]
        session
            .install_project_handoff(project)
            .map_err(|error| runtime_error("RunMat:Testing:ProjectHandoff", error.to_string()))?;
    }
    // `Strict`: a warning a test issues while this child session runs it
    // records a verification failure for that test.
    session.runtime_context().set_strict_tests(strict);
    let runtime = session
        .runtime_context()
        .clone()
        .with_cancellation_token(session.runtime_context().cancellation());
    let test_session = &mut session;
    let test_snapshot = &snapshot;
    let test_selector = match options.exact_suite.as_deref() {
        Some(selection) => super::run::TestSelection::ExactSuite(selection),
        None => super::run::TestSelection::Matlab(&filters),
    };
    let selected_artifacts = local_artifacts.clone();
    let mut completed_run = None;
    let completed_report = &mut completed_run;
    let mut reporting_error = None;
    let mut report_case = |result: &runmat_test::result::TestResult| {
        if let Some((settings, destination)) = &reporter {
            if reporting_error.is_none() {
                reporting_error =
                    super::runner_text::report_case(destination, result, *settings).err();
            }
        }
    };
    let case_reporter = reporter
        .is_some()
        .then_some(&mut report_case as &mut dyn FnMut(&runmat_test::result::TestResult));
    let retain_exceptions = runner.recording.is_some();
    let record_passing = runner
        .recording
        .is_some_and(|recording| recording.include_passing);
    let selected_prebuilt = runner.prebuilt_fixtures;
    // The nested lifecycle/child-execution future is large. Construct its
    // one exact-admitted continuation inside the admission boundary, after
    // the caller's poll frame has passed only these small references. A
    // by-value future argument would still reserve its large temporary in
    // this frame during every nested VM poll. Core owns the metadata report;
    // the shared continuation boundary returns only unit, not raw Values.
    runmat_runtime::execution::admit_domain_continuation_with(&runtime, move || async move {
        let run = if let Some(caller) = parallel_caller.as_ref() {
            let evidence = runmat_test::result::TestEvidenceOptions {
                diagnostic_records: retain_exceptions,
                passing_diagnostics: record_passing,
            };
            test_session
                .run_selected_parallel_suite(
                    test_snapshot,
                    test_selector,
                    caller,
                    evidence,
                    case_reporter,
                )
                .await?
        } else {
            test_session
                .run_test_snapshot_with_case_reporter(
                    test_snapshot,
                    test_selector,
                    case_reporter,
                    retain_exceptions,
                    record_passing,
                    runner.stop_on_failure,
                    selected_artifacts,
                    selected_prebuilt,
                )
                .await
                .map_err(domain_error)?
        };
        *completed_report = Some(run);
        Ok(())
    })?
    .await?;
    let run = completed_run.expect("successful test continuation produces its report");
    if let Some(error) = reporting_error {
        return Err(error);
    }
    let coverage = options.coverage.or(requested_coverage);
    junit::write_reports(report_targets, &run, &runtime).await?;
    if !options.tap.is_empty() {
        use runmat_runtime::builtins::testing::testrunner::TapFormat;
        use runmat_test_runner::reporter::{Reporter, TapReporter};
        let destination = caller
            .as_ref()
            .ok_or_else(|| runtime_error("RunMat:Testing:TapReport", "No caller console"))?;
        let Some(runmat_test::event::TestEventPayload::RunFinished { result }) =
            run.events.last().map(|event| &event.payload)
        else {
            return Err(runtime_error(
                "RunMat:Testing:TapReport",
                "No terminal test result",
            ));
        };
        for format in options.tap {
            let mut tap = match format {
                TapFormat::Original => TapReporter::original_format(),
                TapFormat::Version13 => TapReporter::default(),
            };
            let report = tap
                .finish(result)
                .map_err(|error| runtime_error("RunMat:Testing:TapReport", error.to_string()))?;
            let text = std::str::from_utf8(&report.bytes)
                .map_err(|error| runtime_error("RunMat:Testing:TapReport", error.to_string()))?;
            destination
                .record_process_console(runmat_runtime::console::ConsoleStream::Stdout, text)?;
        }
    }
    let value = result_value(
        &runtime,
        &run,
        coverage.as_ref(),
        runner.recording,
        local_artifacts.as_ref(),
    )?;
    if let Some((settings, destination)) = reporter {
        super::runner_text::report_summary(&destination, &run, settings)?;
    }
    Ok(value)
}

async fn discover_arguments(
    compat: CompatMode,
    project: Option<runmat_package::FrozenProjectHandoff>,
    caller: Option<runmat_runtime::context::RuntimeContext>,
    args: runmat_runtime::call::BuiltinArguments,
    #[cfg(not(target_arch = "wasm32"))]
    child_tasks: runmat_runtime::context::RuntimeLocalTaskChildFactory,
    #[cfg(not(target_arch = "wasm32"))] parent_mex_lane: Option<
        runmat_runtime::foreign::MexNativeLaneChildFactory,
    >,
) -> runmat_runtime::BuiltinResult<Value> {
    let (snapshot, filters, _, _) =
        snapshot_from_arguments(compat, project.as_ref(), args, caller.as_ref(), None)
            .await
            .map_err(|source| {
                let identifier = source
                    .identifier()
                    .map(|value| value.replacen("RunMat:runtests:", "RunMat:testsuite:", 1));
                let mut error = runmat_runtime::build_runtime_error(source.message().replacen(
                    "runtests:",
                    "testsuite:",
                    1,
                ))
                .with_builtin("testsuite")
                .with_source(source);
                if let Some(identifier) = identifier {
                    error = error.with_identifier(identifier);
                }
                error.build()
            })?;
    let parent = caller.as_ref().map(|runtime| runtime.cancellation());
    let mut session = construct_child_session(
        compat,
        caller.as_ref(),
        #[cfg(not(target_arch = "wasm32"))]
        child_tasks,
        #[cfg(not(target_arch = "wasm32"))]
        parent_mex_lane,
    )?;
    let _admission = session.admit_execution(parent.as_ref());
    if let Some(project) = project {
        #[cfg(not(target_arch = "wasm32"))]
        install_child_project(&mut session, project)?.await?;
        #[cfg(target_arch = "wasm32")]
        session
            .install_project_handoff(project)
            .map_err(|error| runtime_error("RunMat:Testing:ProjectHandoff", error.to_string()))?;
    }
    let discovery = session
        .discover_tests(&snapshot)
        .map_err(domain_error)?
        .select_cases(|test| filters.matches(test));
    let runtime = session.runtime_context();
    let count = discovery.suites.iter().map(|suite| suite.tests.len()).sum();
    let class_capture = discovery
        .suites
        .iter()
        .flat_map(|suite| &suite.tests)
        .any(|test| test.procedure.kind == runmat_test::descriptor::ProcedureKind::Method)
        .then(|| capture_suite_source_revisions(runtime, &snapshot))
        .transpose()?;
    let mut tests = discovery.suites.into_iter().flat_map(|suite| {
        let class_file = display_source_path(&suite.source);
        suite
            .tests
            .into_iter()
            .map(move |test| (test, class_file.clone()))
    });
    // These projected objects contain text/scalar children only; there are no
    // unregistered GC identities between initializer calls.
    let values =
        runmat_runtime::execution::RootedValues::try_initialize_in_context(count, runtime, |_| {
            let (test, class_file) = tests.next().expect("discovery count matches its tests");
            let value = runmat_runtime::testing::test_suite_object_in_context(runtime, &test)?;
            let file = display_source_path(&test.procedure.source);
            let mut updates = vec![("TestFile", projected_text(runtime, &file)?)];
            if test.procedure.kind == runmat_test::descriptor::ProcedureKind::Method {
                updates.push((
                    "__runmat_suite_class_file",
                    projected_text(runtime, &class_file)?,
                ));
                updates.push((
                    "__runmat_suite_sources",
                    class_capture
                        .as_ref()
                        .expect("class discovery capture")
                        .value()
                        .clone(),
                ));
            }
            runmat_runtime::testing::replace_object_properties_in_context(
                runtime,
                value,
                updates.iter().map(|(key, value)| (*key, value)),
            )
            .map(|value| value.with_owned(|value| value))
        })?;
    runmat_runtime::testing::object_array_or_scalar_in_context(
        runtime,
        runmat_runtime::testing::TEST_SUITE_CLASS,
        values,
    )
    .map(|value| value.with_owned(|value| value))
}

async fn snapshot_from_arguments(
    compat: CompatMode,
    project: Option<&runmat_package::FrozenProjectHandoff>,
    args: runmat_runtime::call::BuiltinArguments,
    runtime: Option<&runmat_runtime::context::RuntimeContext>,
    exact_suite: Option<&mut [SuiteEntry]>,
) -> runmat_runtime::BuiltinResult<(
    FrozenTestRunSnapshot,
    MatlabTestFilters,
    (Option<MatlabCoverageSelection>, bool),
    RunnerTextOutput,
)> {
    use runmat_runtime::builtins::diagnostics::runtests::{
        resolve_runtests_targets, ResolvedTestTargets,
    };
    let resolved = if exact_suite.as_ref().is_some_and(|suite| suite.is_empty()) {
        // An explicit empty TestSuite never triggers runtests' default
        // current-directory discovery; reporters still receive a terminal run.
        ResolvedTestTargets {
            targets: Vec::new(),
            coverage: false,
            report_coverage_for: Vec::new(),
            strict: false,
            filters: MatlabTestFilters::default(),
            runner_text: RunnerTextOutput::default(),
        }
    } else {
        resolve_runtests_targets(args, runtime).await?
    };
    if let Some(suite) = exact_suite {
        bind_function_suite_sources(suite, &resolved.targets)?;
    }
    let mut sources = BTreeMap::new();
    let filters = resolved.filters;
    let coverage = resolved.coverage.then(|| MatlabCoverageSelection {
        sources: resolved.report_coverage_for.clone(),
        ..MatlabCoverageSelection::default()
    });
    let strict = resolved.strict;
    for case in resolved.targets {
        // Runtime read each selected source once. Freeze those exact bytes;
        // semantic discovery and execution must not reopen a mutable path.
        let source = case.source;
        let file_name = case
            .source_path
            .file_name()
            .and_then(|value| value.to_str())
            .ok_or_else(|| {
                runtime_error(
                    "RunMat:runtests:InvalidSourcePath",
                    format!("invalid test source path '{}'", case.source_path.display()),
                )
            })?
            .to_owned();
        let owner = case
            .source_path
            .parent()
            .map(|path| format!("path:{}", path.to_string_lossy()))
            .unwrap_or_else(|| "path:runtime".into());
        sources.insert(
            (owner.clone(), file_name.clone()),
            SavedRunSource {
                owner_identity: owner,
                relative_path: file_name,
                content: source,
            },
        );
    }

    let (graph_digest, source_digest) = project
        .map(|handoff| {
            let revision = handoff.revision();
            (
                revision.graph_digest.to_string(),
                revision.source_revision.to_string(),
            )
        })
        .unwrap_or_else(|| {
            (
                runmat_execution::Digest::sha256(b"runtime-live").to_string(),
                "runtime-live".into(),
            )
        });
    let snapshot = FrozenTestRunSnapshot::freeze(
        graph_digest,
        source_digest,
        crate::program_environment(compat),
        runmat_execution::Digest::sha256(b"runtime-default").to_string(),
        sources.into_values().collect(),
        Vec::new(),
    )
    .map_err(domain_error)?;
    Ok((snapshot, filters, (coverage, strict), resolved.runner_text))
}

/// Project local factory entries into the frozen discovery path space. A
/// Windows provider may identify the exact same selected file with a
/// verbatim spelling. Neither path shape nor a matching basename authorizes
/// the projection: the same resolution must have observed the access path,
/// and the captured bytes must match the factory's original source.
fn bind_function_suite_sources(
    suite: &mut [SuiteEntry],
    selected: &[runmat_runtime::builtins::diagnostics::runtests::ResolvedTestTarget],
) -> runmat_runtime::BuiltinResult<()> {
    if !suite
        .iter()
        .any(|entry| matches!(entry, SuiteEntry::LocalFunction { .. }))
    {
        return Ok(());
    }
    let stale = || {
        runtime_error(
            "RunMat:Testing:StaleSuiteSource",
            "the selected functiontests source changed; recreate the TestSuite",
        )
    };
    let mut by_access_path = BTreeMap::new();
    for target in selected {
        for access in target.access_paths() {
            if by_access_path
                .insert(access, target)
                .is_some_and(|previous| previous.source_path != target.source_path)
            {
                return Err(stale());
            }
        }
    }
    let mut revisions = BTreeMap::new();
    for entry in suite {
        let SuiteEntry::LocalFunction {
            file,
            source_revision,
            ..
        } = entry
        else {
            continue;
        };
        let target = by_access_path.get(file.as_path()).ok_or_else(stale)?;
        let digest = revisions
            .entry(target.source_path.as_path())
            .or_insert_with(|| runmat_execution::Digest::sha256(target.source.as_bytes()));
        if *digest != *source_revision {
            return Err(stale());
        }
        file.clone_from(&target.source_path);
    }
    Ok(())
}

/// Construct the selected project-install future inside its admitted owner.
/// Keeping this cold branch out of the test driver's inline state avoids
/// reserving its preparation temporaries during every nested test poll.
#[cfg(not(target_arch = "wasm32"))]
fn install_child_project<'a>(
    session: &'a mut RunMatSession,
    project: runmat_package::FrozenProjectHandoff,
) -> runmat_runtime::BuiltinResult<runmat_runtime::execution::RuntimeContinuationFuture<'a, ()>> {
    let runtime = session
        .runtime_context()
        .clone()
        .with_cancellation_token(session.runtime_context().cancellation());
    runmat_runtime::execution::admit_domain_continuation_with(&runtime, move || async move {
        session
            .install_project_handoff(project)
            .await
            .map(|_| ())
            .map_err(|error| runtime_error("RunMat:Testing:ProjectHandoff", error.to_string()))
    })
}

fn construct_child_session(
    compat: CompatMode,
    caller: Option<&runmat_runtime::context::RuntimeContext>,
    #[cfg(not(target_arch = "wasm32"))]
    child_tasks: runmat_runtime::context::RuntimeLocalTaskChildFactory,
    #[cfg(not(target_arch = "wasm32"))] parent_mex_lane: Option<
        runmat_runtime::foreign::MexNativeLaneChildFactory,
    >,
) -> runmat_runtime::BuiltinResult<RunMatSession> {
    let caller = caller.ok_or_else(|| {
        runtime_error(
            "RunMat:Testing:RequiresExecutor",
            "test child requires the originating runtime context",
        )
    })?;
    #[cfg(not(target_arch = "wasm32"))]
    let mut session = RunMatSession::with_options_on_parent_driver_with_mex(
        false,
        false,
        &child_tasks,
        caller,
        parent_mex_lane,
    )
    .map_err(|error| runtime_error("RunMat:Testing:SessionInitialization", error.to_string()))?;
    #[cfg(target_arch = "wasm32")]
    let mut session =
        RunMatSession::with_options_for_test_child(false, false, caller).map_err(|error| {
            runtime_error("RunMat:Testing:SessionInitialization", error.to_string())
        })?;
    session.set_compat_mode(compat);
    session.inherit_caller_test_path(caller).map_err(|error| {
        runtime_error("RunMat:Testing:SessionInitialization", error.to_string())
    })?;
    Ok(session)
}

fn result_value(
    runtime: &runmat_runtime::context::RuntimeContext,
    run: &super::CoreTestRun,
    coverage_selection: Option<&MatlabCoverageSelection>,
    recording: Option<DiagnosticRecordingSettings>,
    artifacts: Option<&runmat_runtime::testing::LocalTestArtifacts>,
) -> runmat_runtime::BuiltinResult<Value> {
    let coverage = if let Some(selection) = coverage_selection {
        let aggregate = runmat_test::coverage::merge_coverage(run.coverage.clone())
            .map_err(|error| runtime_error("RunMat:Testing:Coverage", error.to_string()))?;
        Some(filter_matlab_coverage(aggregate, selection))
    } else {
        None
    };
    let tests = run
        .plan
        .tests()
        .map(|test| (test.id.clone(), test))
        .collect::<HashMap<_, _>>();
    let case_records = recording.map(|_| case_record_events(&run.events));
    let values = runmat_runtime::execution::RootedValues::try_initialize_in_context(
        run.results.len(),
        runtime,
        |index| {
            let result = &run.results[index];
            let descriptor = tests.get(&result.test_id).ok_or_else(|| {
                runtime_error(
                    "RunMat:Testing:ResultProjection",
                    "result has no matching test descriptor",
                )
            })?;
            let value = runmat_runtime::testing::test_result_object_in_context(
                runtime,
                &descriptor.display_name,
                result,
            )?;
            let file = display_source_path(&descriptor.procedure.source);
            let details = match recording {
                None => Value::Struct(runmat_value::StructValue::new()),
                Some(settings) => {
                    let events = case_records
                        .as_ref()
                        .and_then(|records| {
                            let attempt = result.attempts.last()?.attempt;
                            records.get(&(&result.test_id, attempt))
                        })
                        .ok_or_else(|| {
                            runtime_error(
                                "RunMat:Testing:ResultProjection",
                                "result has no matching case event stream",
                            )
                        })?;
                    runmat_runtime::testing::recorded_test_details_from_events(
                        runtime,
                        &descriptor.display_name,
                        events.iter().copied(),
                        &run.exceptions,
                        settings,
                        artifacts,
                    )?
                    .with_owned(|value| value)
                }
            };
            let updates = [
                ("TestFile", projected_text(runtime, &file)?),
                (
                    "Duration",
                    Value::Num(
                        run.observed_duration(&result.test_id)
                            .map_or(f64::NAN, |duration| duration.as_secs_f64()),
                    ),
                ),
                ("Details", details),
            ];
            let value = runmat_runtime::testing::replace_object_properties_in_context(
                runtime,
                value,
                updates.iter().map(|(key, value)| (*key, value)),
            )?;
            let value = if let Some(coverage) = &coverage {
                let statements = coverage.summary(runmat_test::coverage::CoverageMetric::Statement);
                let functions = coverage.summary(runmat_test::coverage::CoverageMetric::Function);
                // The per-file line report a TestTask writes as its Cobertura
                // CodeCoverageResults file, from the same selected coverage,
                // with folders relative to the current folder.
                let root = runmat_filesystem::current_dir()
                    .map(|folder| folder.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let cobertura = String::from_utf8_lossy(
                    &runmat_test_runner::coverage::render_cobertura_report(
                        coverage,
                        &runmat_test::coverage::CoverageFilter::default(),
                        &root,
                    )
                    .bytes,
                )
                .into_owned();
                let fields = [
                    ("Cobertura", projected_text(runtime, &cobertura)?),
                    ("StatementsCovered", Value::Num(statements.covered as f64)),
                    (
                        "StatementsTotal",
                        Value::Num(statements.instrumented as f64),
                    ),
                    ("FunctionsCovered", Value::Num(functions.covered as f64)),
                    ("FunctionsTotal", Value::Num(functions.instrumented as f64)),
                ];
                let summary = runmat_runtime::testing::object_from_fields_in_context(
                    runtime,
                    "RunMatCoverageResult",
                    fields.iter().map(|(key, value)| (*key, value)),
                )?;
                let updates = [("Coverage", summary.value().clone())];
                runmat_runtime::testing::replace_object_properties_in_context(
                    runtime,
                    value,
                    updates.iter().map(|(key, value)| (*key, value)),
                )?
            } else {
                value
            };
            // This report schema has no GC edges; exact object/text owners move
            // into the final admitted result slots before their roots retire.
            Ok::<_, runmat_runtime::RuntimeError>(value.with_owned(|value| value))
        },
    )?;
    runmat_runtime::testing::object_array_or_scalar_in_context(
        runtime,
        runmat_runtime::testing::TEST_RESULT_CLASS,
        values,
    )
    .map(|value| value.with_owned(|value| value))
}

fn case_record_events(
    events: &[runmat_test::event::TestEvent],
) -> HashMap<(&runmat_test::identity::TestId, u32), Vec<&runmat_test::event::TestEvent>> {
    use runmat_test::event::TestEventPayload;
    let mut result = HashMap::new();
    for event in events {
        match &event.payload {
            TestEventPayload::TestStarted { test_id, attempt } => {
                result.entry((test_id, *attempt)).or_insert_with(Vec::new);
            }
            TestEventPayload::Qualification {
                test_id, attempt, ..
            }
            | TestEventPayload::Diagnostic {
                test_id, attempt, ..
            } => {
                if let Some(case) = result.get_mut(&(test_id, *attempt)) {
                    case.push(event);
                }
            }
            _ => {}
        }
    }
    result
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct MatlabCoverageSelection {
    folders: Vec<String>,
    including_subfolders: bool,
    /// `ReportCoverageFor`: absolute source files, and folders that include
    /// their subfolders.
    sources: Vec<String>,
}

fn coverage_plugin_selection(value: &Value) -> Option<MatlabCoverageSelection> {
    let Value::Object(object) = value else {
        return None;
    };
    if !object
        .class_name()
        .is(runmat_types::standard::UNIT_TEST_CODE_COVERAGE_PLUGIN)
    {
        return None;
    }
    let paths = |key: &str| -> Option<Vec<String>> {
        match object.properties().get(key) {
            Some(Value::StringArray(folders)) => folders
                .data()
                .iter()
                .map(|text| text.as_str().map(str::to_owned))
                .collect::<Option<Vec<_>>>(),
            _ => Some(Vec::new()),
        }
    };
    let folders = paths("Folders")?;
    let sources = paths("Files")?;
    if folders.is_empty() && sources.is_empty() {
        return None;
    }
    let including_subfolders = matches!(
        object.properties().get("IncludingSubfolders"),
        Some(Value::Bool(true))
    );
    Some(MatlabCoverageSelection {
        folders,
        including_subfolders,
        sources,
    })
}

fn filter_matlab_coverage(
    mut coverage: runmat_test::coverage::CoverageAggregate,
    selection: &MatlabCoverageSelection,
) -> runmat_test::coverage::CoverageAggregate {
    if selection.folders.is_empty() && selection.sources.is_empty() {
        return coverage;
    }
    coverage.sites.retain(|site| selection.includes(site));
    let retained = coverage
        .sites
        .iter()
        .map(|site| site.id.as_str())
        .collect::<std::collections::BTreeSet<_>>();
    coverage
        .counts
        .retain(|site_id, _| retained.contains(site_id.as_str()));
    coverage
}

impl MatlabCoverageSelection {
    fn includes(&self, site: &runmat_test::coverage::CoverageSite) -> bool {
        let relative = normalize_coverage_path(&site.relative_path);
        let mut candidates = vec![relative.clone()];
        if let Some(owner) = site.owner_identity.strip_prefix("path:") {
            let owner = normalize_coverage_path(owner);
            candidates.push(if owner.is_empty() {
                relative
            } else {
                format!("{owner}/{relative}")
            });
        }
        let source = self.sources.iter().any(|source| {
            let source = normalize_coverage_path(source);
            candidates.iter().any(|candidate| {
                candidate == &source
                    || candidate.starts_with(&(source.clone() + "/"))
                    || (source.contains(['*', '?']) && wildcard_path_match(&source, candidate))
            })
        });
        source
            || self.folders.iter().any(|folder| {
                let root = normalize_coverage_path(folder);
                candidates.iter().any(|candidate| {
                    let parent = candidate.rsplit_once('/').map_or("", |(parent, _)| parent);
                    if self.including_subfolders {
                        parent == root || parent.starts_with(&(root.clone() + "/"))
                    } else {
                        parent == root
                    }
                })
            })
    }
}

/// A SourceFiles glob against a path: `*` and `?` match within one folder
/// name, `**` matches any number of folders.
fn wildcard_path_match(pattern: &str, path: &str) -> bool {
    fn matches(pattern: &[u8], path: &[u8]) -> bool {
        match pattern {
            [] => path.is_empty(),
            [b'*', b'*', b'/', rest @ ..] => {
                matches(rest, path)
                    || path
                        .iter()
                        .position(|byte| *byte == b'/')
                        .is_some_and(|slash| matches(pattern, &path[slash + 1..]))
            }
            [b'*', b'*', rest @ ..] => (0..=path.len()).any(|skip| matches(rest, &path[skip..])),
            [b'*', rest @ ..] => (0..=path.len())
                .take_while(|skip| *skip == 0 || path[skip - 1] != b'/')
                .any(|skip| matches(rest, &path[skip..])),
            [b'?', rest @ ..] => path
                .first()
                .is_some_and(|byte| *byte != b'/' && matches(rest, &path[1..])),
            [byte, rest @ ..] => path.first() == Some(byte) && matches(rest, &path[1..]),
        }
    }
    matches(pattern.as_bytes(), path.as_bytes())
}

fn normalize_coverage_path(path: &str) -> String {
    path.replace('\\', "/")
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_owned()
}

pub(super) fn display_source_path(source: &runmat_test::descriptor::SourceDescriptor) -> String {
    source_path_for_identity(&source.owner_identity, &source.relative_path)
}

fn source_path_for_identity(owner: &str, relative_path: &str) -> String {
    if let Some(parent) = owner.strip_prefix("path:") {
        return std::path::Path::new(parent)
            .join(relative_path)
            .to_string_lossy()
            .into_owned();
    }
    relative_path.to_owned()
}

/// Keep the original selected source graph alongside the public TestFile.
/// Clone the same immutable cell backing into each discovered class case.
fn capture_suite_source_revisions(
    runtime: &runmat_runtime::context::RuntimeContext,
    snapshot: &FrozenTestRunSnapshot,
) -> runmat_runtime::BuiltinResult<runmat_runtime::execution::RootedValue> {
    let mut fields = Vec::new();
    for source in &snapshot.sources {
        let path = source_path_for_identity(&source.owner_identity, &source.relative_path);
        let digest = runmat_execution::Digest::sha256(source.content.as_bytes()).to_string();
        fields.push(projected_text(runtime, &path)?);
        fields.push(projected_text(runtime, &digest)?);
    }
    let source_list = runmat_value::CellArray::new(fields, 2, snapshot.sources.len())
        .map_err(|reason| runtime_error("RunMat:Testing:InvalidSuite", reason))?;
    runmat_runtime::execution::RootedValue::in_context(Value::Cell(source_list), runtime)
}

fn validate_suite_sources(
    snapshot: &FrozenTestRunSnapshot,
    expected: &BTreeMap<String, runmat_execution::Digest>,
) -> runmat_runtime::BuiltinResult<()> {
    if expected.is_empty() {
        return Ok(());
    }
    let mut resolved = 0usize;
    for source in &snapshot.sources {
        let path = source_path_for_identity(&source.owner_identity, &source.relative_path);
        let Some(expected) = expected.get(&path) else {
            continue;
        };
        if runmat_execution::Digest::sha256(source.content.as_bytes()) != *expected {
            break;
        }
        resolved += 1;
    }
    if resolved != expected.len() {
        return Err(runtime_error(
            "RunMat:Testing:StaleSuiteSource",
            "the selected class test source graph changed; recreate the TestSuite",
        ));
    }
    Ok(())
}

type SuiteTargets = (
    Vec<Value>,
    Vec<SuiteEntry>,
    BTreeMap<String, runmat_execution::Digest>,
);

fn suite_targets(
    suite: &Value,
    caller: Option<&runmat_runtime::context::RuntimeContext>,
) -> runmat_runtime::BuiltinResult<SuiteTargets> {
    use runmat_runtime::testing::TEST_SUITE_CLASS;
    runmat_runtime::context::host_allocation::require_unbounded_workspace(
        caller,
        "matlab.unittest.TestRunner.run",
        "test suite discovery has no finite workspace bound",
    )?;
    let invalid_suite = || {
        runtime_error(
            "RunMat:Testing:InvalidSuite",
            "provide a TestSuite array returned by the test discovery service",
        )
    };
    let objects = match suite {
        Value::Object(object) if object.is_class(TEST_SUITE_CLASS) => std::slice::from_ref(suite),
        Value::ObjectArray(array) if array.class_name().is(TEST_SUITE_CLASS) => array.data(),
        _ => return Err(invalid_suite()),
    };
    let mut files = Vec::with_capacity(objects.len());
    let mut seen = std::collections::HashSet::new();
    let mut identities = Vec::with_capacity(objects.len());
    let mut revisions = BTreeMap::new();
    let mut manifests = HashMap::new();
    for value in objects {
        let Value::Object(object) = value else {
            return Err(invalid_suite());
        };
        if !object.is_class(TEST_SUITE_CLASS) {
            return Err(invalid_suite());
        }
        use runmat_value::StringElement::Text;
        let Some(file @ Value::String(Text(path))) = object.property("TestFile") else {
            return Err(invalid_suite());
        };
        if path.as_str().is_empty() {
            return Err(invalid_suite());
        }
        if let Some(Value::String(Text(id))) = object.property("__runmat_test_selection") {
            let class_source = match (
                object.property("__runmat_suite_class_file"),
                object.property("__runmat_suite_sources"),
            ) {
                (Some(Value::String(Text(class_file))), Some(Value::Cell(sources))) => {
                    if sources.data().is_empty() || sources.shape() != [2, sources.data().len() / 2]
                    {
                        return Err(invalid_suite());
                    }
                    // The whole suite remains borrowed. Use its immutable
                    // cell backing only to avoid re-reading shared manifests.
                    let paths = match manifests.entry(sources.data().as_ptr()) {
                        std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            let mut paths = std::collections::HashSet::new();
                            for pair in sources.data().chunks_exact(2) {
                                let [source @ Value::String(Text(source_path)), Value::String(Text(hash))] =
                                    pair
                                else {
                                    return Err(invalid_suite());
                                };
                                let path = source_path.as_str();
                                let digest = hash.as_str().parse().map_err(|_| invalid_suite())?;
                                if !paths.insert(path)
                                    || revisions
                                        .insert(path.to_owned(), digest)
                                        .is_some_and(|previous| previous != digest)
                                {
                                    return Err(invalid_suite());
                                }
                                if seen.insert(path) {
                                    files.push(source.clone());
                                }
                            }
                            entry.insert(paths)
                        }
                    };
                    if !paths.contains(class_file.as_str()) || !paths.contains(path.as_str()) {
                        return Err(invalid_suite());
                    }
                    Some(class_file.clone())
                }
                (None, None) => {
                    if seen.insert(path.as_str()) {
                        files.push(file.clone());
                    }
                    None
                }
                _ => return Err(invalid_suite()),
            };
            identities.push(SuiteEntry::Semantic {
                identity: id.clone(),
                class_source,
            });
        } else if matches!(
            object.property("__runmat_procedure"),
            Some(Value::BoundFunctionHandle(_) | Value::FunctionHandle(_))
        ) {
            let Some(Value::String(Text(name))) = object.property("ProcedureName") else {
                return Err(invalid_suite());
            };
            let Some(Value::String(Text(revision))) =
                object.property("__runmat_functiontests_source_revision")
            else {
                return Err(invalid_suite());
            };
            let source_revision = revision.as_str().parse().map_err(|_| invalid_suite())?;
            if seen.insert(path.as_str()) {
                files.push(file.clone());
            }
            identities.push(SuiteEntry::LocalFunction {
                file: std::path::PathBuf::from(path.as_str()),
                name: name.clone(),
                source_revision,
            });
        } else {
            return Err(invalid_suite());
        }
    }
    Ok((vec![cell_value(files)], identities, revisions))
}

fn cell_value(values: Vec<Value>) -> Value {
    let count = values.len();
    Value::Cell(
        runmat_value::CellArray::new(values, 1, count)
            .expect("runtime test target rows have valid dimensions"),
    )
}

pub(super) fn domain_error(error: runmat_test::TestDomainError) -> runmat_runtime::RuntimeError {
    runtime_error("RunMat:Testing:Domain", error.to_string())
}

fn runtime_error(
    identifier: &'static str,
    message: impl Into<String>,
) -> runmat_runtime::RuntimeError {
    runmat_runtime::build_runtime_error(message)
        .with_identifier(identifier)
        .build()
}

fn projected_text(
    runtime: &runmat_runtime::context::RuntimeContext,
    source: &str,
) -> runmat_runtime::BuiltinResult<Value> {
    runmat_runtime::call::argument_text::copy_str(source, Some(runtime))
        .map(|text| Value::String(text.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_test::coverage::{CoverageAggregate, CoverageMetric, CoverageSite};

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn owned_runtime_test_request_yields_before_loading_child_source() {
        use runmat_runtime::context::{
            RuntimeContext, RuntimeLocalTaskSupervisor, RuntimeServicePorts,
        };
        use std::{rc::Rc, sync::Arc, task::Poll};
        let _serial = runmat_filesystem::provider_override_lock();
        let _filesystem = runmat_filesystem::replace_provider(Arc::new(
            runmat_filesystem::MemoryFsProvider::with_current_dir("/suite"),
        ));
        let supervisor = RuntimeLocalTaskSupervisor::new();
        let runtime = RuntimeContext::new(Rc::new(
            runmat_runtime::execution::RuntimeExecutionService::new(),
        ));
        let ports = RuntimeServicePorts::default()
            .with_local_tasks(supervisor.submission_port(runtime.local_identity()));
        let runtime = runtime.with_service_ports(ports);
        let request = || {
            run_arguments_continuation(
                CompatMode::RunMat,
                None,
                Some(runtime.clone()),
                runmat_runtime::call::BuiltinArguments::from_borrowed(
                    &[Value::String("/suite/missingTests.m".into())],
                    Some(&runtime),
                )
                .unwrap(),
                MatlabRunOptions::default(),
                supervisor.child_scope_factory(),
                None,
            )
        };
        // Idle-host behavior remains direct and supplies the independent
        // original source error for the active-driver request below.
        let host = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let direct = host.block_on(request()).unwrap_err();
        let queued = host
            .block_on(supervisor.drive_until(async {
                let mut future = request();
                let first =
                    std::future::poll_fn(|context| Poll::Ready(future.as_mut().poll(context)))
                        .await;
                assert!(
                    first.is_pending(),
                    "child source/lifecycle must not poll on the parent's request stack"
                );
                future.await
            }))
            .unwrap()
            .unwrap_err();
        assert_eq!(queued.identifier, direct.identifier);
        assert_eq!(queued.message(), direct.message());
        assert_eq!(queued.failure_origin, direct.failure_origin);
    }

    #[test]
    fn runtests_freezes_original_source_and_leaves_procedure_selection_to_core() {
        use runmat_filesystem::FsProvider;
        use std::path::Path;
        use std::sync::Arc;
        let _serial = runmat_filesystem::provider_override_lock();
        let provider = Arc::new(runmat_filesystem::MemoryFsProvider::with_current_dir(
            "/suite",
        ));
        let source = "function helper()\nend\nfunction testAlpha()\n assert(true);\nend\nfunction betaTest()\n assert(true);\nend\n";
        futures::executor::block_on(
            provider.write(Path::new("/suite/functionTests.m"), source.as_bytes()),
        )
        .unwrap();
        let _selected = runmat_filesystem::replace_provider(provider.clone());
        let args = runmat_runtime::call::BuiltinArguments::from_borrowed(
            &[
                Value::String("/suite/functionTests.m".into()),
                Value::String("Name".into()),
                Value::String("functionTests/testAlph?".into()),
            ],
            None,
        )
        .unwrap();
        let (snapshot, filters, _, _) = futures::executor::block_on(snapshot_from_arguments(
            CompatMode::RunMat,
            None,
            args,
            None,
            None,
        ))
        .unwrap();
        assert_eq!(snapshot.sources.len(), 1);
        assert_eq!(snapshot.sources[0].content, source);

        // Preserve an access spelling that resolves to a different path key,
        // just as a native Windows provider can return a verbatim path.
        let access = "/suite/../suite/functionTests.m";
        let factory_args = || {
            runmat_runtime::call::BuiltinArguments::from_borrowed(
                &[Value::String(access.into())],
                None,
            )
            .unwrap()
        };
        let factory_suite = || {
            [SuiteEntry::LocalFunction {
                file: std::path::PathBuf::from(access),
                name: "testAlpha".into(),
                source_revision: runmat_execution::Digest::sha256(source.as_bytes()),
            }]
        };
        let mut factory = factory_suite();
        let (factory_snapshot, _, _, _) = futures::executor::block_on(snapshot_from_arguments(
            CompatMode::RunMat,
            None,
            factory_args(),
            None,
            Some(&mut factory),
        ))
        .unwrap();
        let SuiteEntry::LocalFunction { file, .. } = &factory[0] else {
            panic!("factory suite remains a local function");
        };
        assert_eq!(file, Path::new("/suite/functionTests.m"));
        futures::executor::block_on(provider.write(
            Path::new("/suite/functionTests.m"),
            b"error('source replaced');",
        ))
        .unwrap();
        let mut stale = factory_suite();
        let error = futures::executor::block_on(snapshot_from_arguments(
            CompatMode::RunMat,
            None,
            factory_args(),
            None,
            Some(&mut stale),
        ))
        .expect_err("a canonical path alone cannot authorize a replacement source");
        assert_eq!(error.identifier(), Some("RunMat:Testing:StaleSuiteSource"));
        assert_eq!(
            snapshot.sources[0].content, source,
            "freeze must not reopen the source"
        );
        let session = RunMatSession::with_options(false, false).unwrap();
        let discovery = session
            .discover_tests(&snapshot)
            .unwrap()
            .select_cases(|test| filters.matches(test));
        let names: Vec<_> = discovery
            .suites
            .iter()
            .flat_map(|suite| suite.tests.iter().map(|test| test.display_name.as_str()))
            .collect();
        assert_eq!(names, ["functionTests/testAlpha"]);
        let rediscovered = session.discover_tests(&factory_snapshot).unwrap();
        let (_, order) = super::super::run::TestSelection::ExactSuite(&factory)
            .select(rediscovered, super::super::run::SuiteOccurrence::Serial)
            .expect("exact factory procedure matches the captured discovery revision");
        assert_eq!(order.unwrap().len(), 1);
    }

    fn site(id: &str, owner: &str, path: &str) -> CoverageSite {
        CoverageSite {
            id: id.into(),
            counter_key: id.len() as u64,
            metric: CoverageMetric::Statement,
            owner_identity: owner.into(),
            relative_path: path.into(),
            semantic_path: "covered".into(),
            source_id: 0,
            start_byte: 0,
            end_byte: 1,
            start_line: 1,
            start_column: 1,
            end_line: 1,
            end_column: 2,
            instrumented: true,
            unsupported_reason: None,
        }
    }

    #[test]
    fn matlab_coverage_folder_policy_controls_projected_sites() {
        let immediate = site("immediate", "path:/workspace/src", "covered.m");
        let nested = site("nested", "path:/workspace/src/nested", "other.m");
        let unrelated = site("unrelated", "path:/workspace/tests", "coveredTest.m");
        let coverage = CoverageAggregate {
            program_revision: Some("program".into()),
            sites: vec![immediate.clone(), nested.clone(), unrelated],
            counts: BTreeMap::from([
                (immediate.id.clone(), 1),
                (nested.id.clone(), 1),
                ("unrelated".into(), 1),
            ]),
        };

        let immediate_only = filter_matlab_coverage(
            coverage.clone(),
            &MatlabCoverageSelection {
                folders: vec!["/workspace/src".into()],
                including_subfolders: false,
                ..MatlabCoverageSelection::default()
            },
        );
        assert_eq!(immediate_only.sites, vec![immediate]);
        assert_eq!(immediate_only.counts.len(), 1);

        let recursive = filter_matlab_coverage(
            coverage,
            &MatlabCoverageSelection {
                folders: vec!["/workspace/src".into()],
                including_subfolders: true,
                ..MatlabCoverageSelection::default()
            },
        );
        assert_eq!(
            recursive.sites,
            vec![
                site("immediate", "path:/workspace/src", "covered.m"),
                nested
            ]
        );
        assert_eq!(recursive.counts.len(), 2);
    }

    #[test]
    fn report_coverage_for_keeps_only_the_named_source_files() {
        let solver = site("solver", "path:/workspace", "quadraticSolver.m");
        let helper = site("helper", "path:/workspace/src/util", "helper.m");
        let test = site("test", "path:/workspace/tests", "solverTest.m");
        let coverage = CoverageAggregate {
            program_revision: Some("program".into()),
            sites: vec![solver.clone(), helper.clone(), test],
            counts: BTreeMap::from([
                (solver.id.clone(), 1),
                (helper.id.clone(), 2),
                ("test".into(), 1),
            ]),
        };
        let select = |sources: &[&str]| {
            filter_matlab_coverage(
                coverage.clone(),
                &MatlabCoverageSelection {
                    sources: sources.iter().map(|source| (*source).to_owned()).collect(),
                    ..MatlabCoverageSelection::default()
                },
            )
            .sites
        };
        assert_eq!(
            select(&["/workspace/quadraticSolver.m"]),
            vec![solver.clone()]
        );
        assert_eq!(select(&["/workspace/src"]), vec![helper.clone()]);
        assert_eq!(select(&["/workspace/src/**/*.m"]), vec![helper.clone()]);
        assert_eq!(select(&["/workspace/*.m"]), vec![solver]);
        assert_eq!(select(&["/workspace/src/*.m"]), Vec::<CoverageSite>::new());
    }
}

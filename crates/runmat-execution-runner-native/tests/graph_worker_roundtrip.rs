//! Real stdio worker boundary for a selected V3 graph. The test binary is its
//! own execution worker so no installed CLI path or in-process worker stub is
//! needed.

use std::ffi::OsStr;
use std::rc::Rc;

use runmat_core::abi::{ExecutionRequest, HostExecutionPolicy, SourceInput};
use runmat_core::RunMatSession;
use runmat_execution_runner_native::{NativeExecutionConfig, NativeExecutionService};
use runmat_runtime::execution::{ExecutionServiceError, RuntimeExecutionServices};
use runmat_value::Value;

#[path = "support/native_host.rs"]
mod native_host;

fn main() {
    native_host::run(run);
}

fn run() {
    if std::env::args_os().nth(1).as_deref()
        == Some(OsStr::new(
            runmat_process_host::HiddenMode::ExecutionWorker.marker(),
        ))
    {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("worker runtime")
            .block_on(runmat_execution_runner_native::run_worker_stdio())
            .expect("stdio execution worker");
        return;
    }
    let class_worker_only = std::env::args_os()
        .skip(1)
        .any(|argument| argument == OsStr::new("--class-worker-only"));
    let test_class_group_only = std::env::args_os()
        .skip(1)
        .any(|argument| argument == OsStr::new("--test-class-group-only"));
    let test_parallel_suite_only = std::env::args_os()
        .skip(1)
        .any(|argument| argument == OsStr::new("--test-parallel-suite-only"));
    let test_parallel_runner_only = std::env::args_os()
        .skip(1)
        .any(|argument| argument == OsStr::new("--test-parallel-runner-only"));
    let authored_test_plugin_only = std::env::args_os()
        .skip(1)
        .any(|argument| argument == OsStr::new("--authored-test-plugin-only"));
    let minibatchqueue_only = std::env::args_os()
        .skip(1)
        .any(|argument| argument == OsStr::new("--minibatchqueue-only"));
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime")
        .block_on(roundtrip(
            class_worker_only,
            test_class_group_only,
            test_parallel_suite_only,
            test_parallel_runner_only,
            authored_test_plugin_only,
            minibatchqueue_only,
        ));
}

async fn execute(session: &mut RunMatSession, name: &str, source: &str) {
    let started = std::time::Instant::now();
    eprintln!("native graph worker: starting {name}");
    let request = ExecutionRequest::for_source(
        SourceInput::Text {
            name: name.into(),
            text: source.into(),
        },
        session.compat_mode(),
        HostExecutionPolicy::default(),
        session.workspace_handle(),
    );
    let response = session.execute_request(request).await;
    let outcome = response.result.expect("graph session execution");
    assert!(
        outcome
            .diagnostics
            .iter()
            .all(|diagnostic| diagnostic.severity != runmat_core::abi::DiagnosticSeverity::Error),
        "unexpected graph diagnostics: {:?}",
        outcome.diagnostics
    );
    eprintln!(
        "native graph worker: completed {name} in {:?}",
        started.elapsed()
    );
}

async fn roundtrip(
    class_worker_only: bool,
    test_class_group_only: bool,
    test_parallel_suite_only: bool,
    test_parallel_runner_only: bool,
    authored_test_plugin_only: bool,
    minibatchqueue_only: bool,
) {
    let temporary = tempfile::tempdir().expect("isolated worker state");
    let mut config = NativeExecutionConfig::for_current_executable().expect("host inventory");
    config.executable = std::env::current_exe().expect("test executable");
    config.worker_arguments = vec![runmat_process_host::HiddenMode::ExecutionWorker
        .marker()
        .into()];
    config.store_root = temporary.path().join("native-session");
    config.max_workers = 2;
    let service = NativeExecutionService::new(config).expect("native worker service");
    let service = Rc::new(if authored_test_plugin_only {
        service.with_staged_test_plugin_waves()
    } else {
        service
    });
    let mut session = RunMatSession::with_options(false, false).expect("session");
    session.install_execution_services(service.clone());
    if minibatchqueue_only {
        minibatchqueue_preprocesses_on_pool_workers(&mut session).await;
        return;
    }
    if test_parallel_runner_only {
        selected_runner_produces_typed_parallel_results(&mut session, temporary.path()).await;
        return;
    }
    if test_class_group_only || test_parallel_suite_only || authored_test_plugin_only {
        selected_pool_keeps_test_class_lifecycle(
            &mut session,
            &service,
            test_parallel_suite_only,
            authored_test_plugin_only.then(|| temporary.path()),
        )
        .await;
        return;
    }
    if class_worker_only {
        execute(&mut session, "class_worker_pool.m", "pool = parpool(1);").await;
        retained_constructorless_class_uses_selected_worker_products(
            &mut session,
            temporary.path(),
        )
        .await;
        return;
    }

    execute(
        &mut session,
        "graph_submit.m",
        "pool = parpool(1);\nh = makeCounter();\nfuture = parfeval(pool, @returnHandle, 1, h);\nfunction h = makeCounter()\nshared = 40;\nfunction y = bump(delta)\nshared = shared + delta;\ny = shared;\nend\nh = @bump;\nend\nfunction out = returnHandle(input)\nfprintf(1, 'unrequested worker stdout');\nfprintf(2, 'unrequested worker stderr');\nout = input;\nend",
    )
    .await;

    let future_object = session
        .get_variables()
        .expect("session variables")
        .get("future")
        .expect("submitted future")
        .clone();
    let task = runmat_runtime::parallel::future::execution_value(&future_object)
        .expect("future object carries an execution handle")
        .clone();
    assert!(matches!(&task, Value::Task(_)));
    let foreign = runmat_runtime::context::RuntimeContext::new(Rc::new(
        runmat_runtime::execution::RuntimeExecutionService::new(),
    ));
    assert!(matches!(
        service.begin_await_in_context(task, &foreign),
        Err(ExecutionServiceError::ForeignScope)
    ));

    execute(
        &mut session,
        "graph_fetch.m",
        "first = fetchOutputs(future); second = fetchOutputs(future); firstValue = feval(first, 1); secondValue = feval(second, 1); clientValue = feval(h, 1);",
    )
    .await;
    let variables = session.get_variables().expect("fetched variables");
    assert_eq!(variables.get("firstValue"), Some(&Value::Num(41.0)));
    assert_eq!(variables.get("secondValue"), Some(&Value::Num(42.0)));
    assert_eq!(variables.get("clientValue"), Some(&Value::Num(41.0)));

    execute(
        &mut session,
        "graph_builtin_zero_outputs.m",
        "zeroFuture = parfeval(pool, @disp, 0, 'GRAPH_ZERO_OUTPUT'); fetchOutputs(zeroFuture); assert(strcmp(zeroFuture.State,'finished')); oneFuture = parfeval(pool, @plus, 1, 2, 3); oneOutput = fetchOutputs(oneFuture); assert(oneOutput==5); caught=false; try; rejectedFuture = parfeval(pool, @disp, 1, 'NOT_A_VALID_OUTPUT'); rejectedOutput=fetchOutputs(rejectedFuture); catch; caught=true; end; assert(caught);",
    )
    .await;

    execute(
        &mut session,
        "graph_worker_numerical_threads.m",
        r#"supported=true;
try
    clientBefore=maxNumCompThreads(4294967295);
catch err
    assert(strcmp(err.identifier,'RunMat:maxNumCompThreads:UnsupportedBackend'));
    supported=false;
end
if supported
one=parfeval(pool,@workerThreadPolicy,1); first=fetchOutputs(one);
two=parfeval(pool,@workerThreadPolicy,1); second=fetchOutputs(two);
assert(first>0 && first<4294967295 && first==second);
assert(maxNumCompThreads()==4294967295);
assert(maxNumCompThreads('automatic')==4294967295);
assert(maxNumCompThreads()==clientBefore);
end
function baseline=workerThreadPolicy()
assert(~isempty(getCurrentTask()));
baseline=maxNumCompThreads();
limit=1+double(baseline==1);
assert(maxNumCompThreads(limit)==baseline);
assert(maxNumCompThreads()==limit);
A=[1 2;0 3]; B=eye(2); [V,D]=eig(A,B);
assert(norm(A*V-B*V*D)<1e-8);
assert(maxNumCompThreads('automatic')==limit);
assert(maxNumCompThreads()==baseline);
maxNumCompThreads(limit);
end"#,
    )
    .await;

    parallel_numerical_callbacks_use_real_selected_workers(&mut session).await;
    parallel_pattern_callbacks_use_real_selected_workers(&mut session).await;
    minibatchqueue_preprocesses_on_pool_workers(&mut session).await;
    parfor_get_secret_with_unrelayable_store_stays_on_client(&mut session).await;
    parfor_get_secret_runs_on_worker_processes(&mut session).await;

    retained_constructorless_class_uses_selected_worker_products(&mut session, temporary.path())
        .await;
    selected_pool_keeps_test_class_lifecycle(&mut session, &service, false, None).await;
}

async fn selected_runner_produces_typed_parallel_results(
    session: &mut RunMatSession,
    selected_root: &std::path::Path,
) {
    let source = selected_root.join("nativeRunnerTest.m");
    let report = selected_root.join("selected-native-runner.xml");
    let quote = |path: &std::path::Path| {
        path.to_str()
            .expect("UTF-8 fixture path")
            .replace('\\', "/")
            .replace('\'', "''")
    };
    std::fs::write(
        &source,
        concat!(
        "function tests = nativeRunnerTest()\ntests = functiontests(localfunctions);\nend\n",
        "function testPass(testCase)\ntestCase.verifyTrue(true);\nend\n",
        "function testFail(testCase)\ntestCase.verifyEqual(2,3,'selected native report');\nend\n",
    ),
    )
    .expect("saved test source in the selected fixture root");
    execute(
        session,
        "native_runner_inputs.m",
        &format!(
            r#"
suite = testsuite('{}');
orderedSuite = [suite(2) suite(1) suite(2)];
emptySuite = testsuite('{}','ProcedureName','absentCase');
runner = testrunner(OutputDetail="None");
plugin = matlab.unittest.plugins.XMLPlugin.producingJUnitFormat('{}');
runner.addPlugin(plugin);
"#,
            quote(&source),
            quote(&source),
            quote(&report),
        ),
    )
    .await;
    let variables = session.get_variables().expect("selected runner values");
    let runner = variables.get("runner").unwrap().clone();
    let ordered = variables.get("orderedSuite").unwrap().clone();
    let empty = variables.get("emptySuite").unwrap().clone();
    let results = session
        .run_suite_with_selected_native_pool(runner.clone(), ordered)
        .await
        .expect("native ingress runs the selected TestRunner and plugins");
    let Value::ObjectArray(results) = results.value() else {
        panic!("expected a typed TestResult row: {:?}", results.value());
    };
    assert!(results
        .class_name()
        .is(runmat_runtime::testing::TEST_RESULT_CLASS));
    assert_eq!(results.shape(), [1, 3]);
    let case = |index| match &results.data()[index] {
        Value::Object(result) => result,
        _ => panic!("a result member must be a TestResult object"),
    };
    let first = case(0);
    let second = case(1);
    let repeated = case(2);
    assert_eq!(first.property("Name"), repeated.property("Name"));
    assert_ne!(first.property("Name"), second.property("Name"));
    for result in [first, second, repeated] {
        assert!(
            matches!(result.property("Duration"), Some(Value::Num(elapsed)) if elapsed.is_finite() && *elapsed >= 0.0)
        );
    }
    let failed = [first, second]
        .into_iter()
        .find(|result| matches!(result.property("Failed"), Some(Value::Bool(true))))
        .expect("portable failed qualification still has a result");
    let Some(Value::Struct(details)) = failed.property("Details") else {
        panic!("recording plugin must project actual diagnostic details");
    };
    assert!(
        matches!(details.fields.get("DiagnosticRecord"), Some(Value::Object(record))
        if record.class_name().is(runmat_types::standard::UNIT_TEST_QUALIFICATION_RECORD))
    );
    let xml = std::fs::read_to_string(&report).expect("caller-owned JUnit report");
    assert!(xml.contains("selected native report"));
    assert_eq!(xml.matches("<testcase ").count(), 3);
    let empty = session
        .run_suite_with_selected_native_pool(runner, empty)
        .await
        .expect("canonical empty suite does not discover the current directory");
    assert!(matches!(empty.value(), Value::ObjectArray(results)
        if results.class_name().is(runmat_runtime::testing::TEST_RESULT_CLASS) && results.data().is_empty()));
}

async fn selected_pool_keeps_test_class_lifecycle(
    session: &mut RunMatSession,
    service: &Rc<NativeExecutionService>,
    exercise_suite: bool,
    authored_plugin_root: Option<&std::path::Path>,
) {
    use runmat_execution::{Digest, PoolBackend, PoolRequest};
    use runmat_execution_artifact::ProgramExecutionResponse;
    use runmat_test::descriptor::TestSelector;
    use runmat_test::discovery::{FrozenTestRunSnapshot, SavedRunSource};
    use runmat_test::event::TestEventPayload;
    use runmat_test::result::TestEvidenceOptions;

    let source = |name| SavedRunSource {
        owner_identity: "path:workspace".into(),
        relative_path: format!("{name}.m"),
        content: format!(
            r#"classdef {name} < matlab.unittest.TestCase
properties
  State = 0
end
methods(TestClassSetup)
  function init(testCase)
    testCase.State = 20;
    disp('{name}-setup');
  end
end
methods(Test)
  function testFirst(testCase)
    assert(testCase.State == 20);
    testCase.State = 50;
  end
  function testSecond(testCase)
    assert(testCase.State == 20);
  end
end
methods(TestClassTeardown)
  function done(testCase)
    assert(testCase.State == 20);
    disp('{name}-teardown');
  end
end
end"#
        ),
    };
    let snapshot = FrozenTestRunSnapshot::freeze(
        Digest::sha256("local-pool-class-groups").to_string(),
        "sha256:local-pool-class-sources",
        runmat_core::program_environment(session.compat_mode()),
        Digest::sha256("local-pool-class-settings").to_string(),
        vec![source("PoolTestA"), source("PoolTestB"), SavedRunSource {
            owner_identity: "path:workspace".into(),
            relative_path: "poolFunctionTest.m".into(),
            content: concat!(
                "function tests = poolFunctionTest()\ntests = functiontests(localfunctions);\nend\n",
                "function testFail(testCase)\ntestCase.log('Terse','observed worker log');\n",
                "testCase.verifyEqual(1,2);\ntestCase.verifyTrue(true);\nend\n",
                "function testException(testCase)\n",
                "error('Fixture:ObservedError','original worker exception');\nend\n",
            ).into(),
        }],
        Vec::new(),
    )
    .expect("freeze synthetic class sources");
    let plan = session
        .prepare_tests(&snapshot, &TestSelector::default())
        .expect("discover test class activation")
        .plan;
    let groups: Vec<_> = plan
        .suites
        .iter()
        .flat_map(|suite| &suite.fixture_groups)
        .filter(|group| group.requires_class_owned_attempt())
        .map(|group| group.id.clone())
        .collect();
    assert_eq!(groups.len(), 2);
    let pool = service
        .ensure_pool(PoolRequest {
            num_threads: None,
            backend: Some(PoolBackend::LocalProcesses),
            workers: Some(2),
        })
        .expect("exact local worker pool")
        .handle;
    if let Some(root) = authored_plugin_root {
        selected_authored_plugin_runs_on_native_worker_and_reports_to_client(
            session,
            service,
            root,
            pool,
            &snapshot,
            &plan,
            runmat_test::result::ParallelTestAssignment::Class(groups[0].clone()),
        )
        .await;
        return;
    }
    let runtime = runmat_runtime::context::RuntimeContext::new(service.clone());
    let submission = runmat_test_runner::worker::RunSubmission::new(plan.clone(), snapshot.clone())
        .expect("frozen test worker submission");
    let unassigned = runmat_test_runner_execution::TestClassGroupWorkload::new(
        submission,
        groups[0].clone(),
        1,
        pool.clone(),
    )
    .expect("selected workload")
    .program_request()
    .expect("class producer");
    assert!(matches!(
        runmat_execution_runner_native::execute_host_program_request(unassigned).await,
        ProgramExecutionResponse::Failure { message }
            if message.contains("require a reserved local process worker")
    ));
    let mut stale = pool.clone();
    stale.generation += 1;
    assert!(matches!(
        service
            .execute_test_class_groups(
                stale,
                snapshot.clone(),
                plan.clone(),
                groups.clone(),
                &runtime
            )
            .expect("admit stale-handle rejection")
            .await,
        Err(ExecutionServiceError::UnknownHandle)
    ));
    if exercise_suite {
        let names = [
            "PoolTestB/testSecond",
            "poolFunctionTest/testFail",
            "PoolTestA/testFirst",
            "PoolTestB/testFirst",
            "PoolTestA/testFirst",
            "PoolTestA/testSecond",
            "poolFunctionTest/testException",
        ];
        let ids = names
            .iter()
            .map(|name| {
                plan.tests()
                    .find(|test| test.display_name == *name)
                    .expect("case in saved fixture")
                    .id
                    .clone()
            })
            .collect::<Vec<_>>();
        let mut reported = Vec::new();
        let evidence = TestEvidenceOptions {
            diagnostic_records: true,
            passing_diagnostics: true,
        };
        let mut report = |result: &runmat_test::result::TestResult| {
            reported.push(
                result
                    .report_identity
                    .as_ref()
                    .unwrap()
                    .display_name
                    .clone(),
            );
        };
        let unsupported = RunMatSession::with_options(false, false).expect("nonpool host");
        let refusal = unsupported
            .run_test_snapshot_in_selected_test_pool(&snapshot, &ids, evidence, None)
            .await
            .expect_err("the nonpool host must not execute the suite serially");
        assert_eq!(refusal.identifier(), Some("RunMat:Testing:ParallelSuite"));
        let run = session
            .run_test_snapshot_in_selected_test_pool(&snapshot, &ids, evidence, Some(&mut report))
            .await
            .expect("the selected native pool ran the exact suite");
        assert_eq!(reported, names);
        assert_eq!(run.results.len(), names.len());
        assert!(run.results[1].state.failed, "{:?}", run.results[1]);
        assert!(
            run.results
                .iter()
                .enumerate()
                .all(|(index, result)| { index == 1 || index == 6 || result.state.is_success() }),
            "{:?}",
            run.results
        );
        assert!(!run.results[6].state.is_success());
        assert!(run
            .results
            .iter()
            .all(|case| run.observed_duration(&case.test_id).is_some()));
        assert_ne!(run.results[2].test_id, run.results[4].test_id);
        let all_output = run
            .results
            .iter()
            .flat_map(|result| &result.attempts)
            .map(|attempt| attempt.output.as_str())
            .collect::<String>();
        for marker in [
            "PoolTestA-setup",
            "PoolTestB-setup",
            "PoolTestA-teardown",
            "PoolTestB-teardown",
        ] {
            assert_eq!(all_output.matches(marker).count(), 1, "{all_output}");
        }
        assert!(run.events.iter().enumerate().all(|(sequence, event)| {
            event.sequence == sequence as u64 && event.run_id == run.plan.run_id
        }));
        assert!(run.events.iter().any(|event| matches!(&event.payload,
            TestEventPayload::Diagnostic { test_id, diagnostic, .. }
                if test_id == &run.results[1].test_id && diagnostic.message.contains("observed worker log"))));
        assert!(run.events.iter().any(|event| matches!(&event.payload,
            TestEventPayload::Diagnostic { test_id, diagnostic, .. }
                if test_id == &run.results[1].test_id
                    && runmat_test::lifecycle::QualificationKind::passing_kind(&diagnostic.identifier).is_some())));
        let exact_event = run.events.iter().find(|event| matches!(&event.payload,
            TestEventPayload::Diagnostic { test_id, diagnostic, .. }
                if test_id == &run.results[6].test_id && diagnostic.identifier == "runmat:test:UncaughtError"))
            .expect("uncaught error has the original selected result event");
        let error = run
            .observed_exception(exact_event.sequence)
            .expect("owned portable diagnostic");
        assert_eq!(error.identifier(), Some("Fixture:ObservedError"));
        assert_eq!(error.message(), "original worker exception");
        assert!(error.source.is_none());
        assert!(
            error.context.call_frames.iter().any(|frame| {
                frame.source_id.is_none()
                    && frame.source_owner.is_none()
                    && frame.diagnostic_source.as_ref().is_some_and(|source| {
                        source.is_detached()
                            && source.display_name() == "poolFunctionTest.m"
                            && source
                                .line_column(frame.span)
                                .is_some_and(|(line, _)| line == 10)
                    })
            }),
            "{:?}",
            error.context
        );
        assert!(matches!(
            &run.events.first().unwrap().payload,
            runmat_test::event::TestEventPayload::RunStarted
        ));
        assert!(matches!(&run.events.last().unwrap().payload,
            runmat_test::event::TestEventPayload::RunFinished { result } if result.tests == run.results));
        return;
    }
    let results = service
        .execute_test_class_groups(pool, snapshot, plan.clone(), groups.clone(), &runtime)
        .expect("admit selected process owner")
        .await
        .expect("both physical workers settled and retired");
    assert_eq!(results.len(), groups.len());
    for (result, group) in results.iter().zip(&groups) {
        result.check_selection(&plan, group, 1).unwrap();
        assert_eq!(result.results.len(), 2);
        let output = result
            .results
            .iter()
            .map(|case| {
                assert!(case.state.is_success(), "{:?}", case.diagnostics);
                case.output.as_str()
            })
            .collect::<String>();
        assert_eq!(output.matches("-setup").count(), 1, "{output}");
        assert_eq!(output.matches("-teardown").count(), 1, "{output}");
    }
}

async fn selected_authored_plugin_runs_on_native_worker_and_reports_to_client(
    session: &mut RunMatSession,
    service: &NativeExecutionService,
    root: &std::path::Path,
    pool: runmat_execution::PoolHandle,
    snapshot: &runmat_test::discovery::FrozenTestRunSnapshot,
    plan: &runmat_test::plan::TestPlan,
    assignment: runmat_test::result::ParallelTestAssignment,
) {
    let path = root.join("NativeSuitePlugin.m");
    let source = r#"
classdef NativeSuitePlugin < matlab.unittest.plugins.TestRunnerPlugin & matlab.unittest.plugins.Parallelizable
    properties
        Allow = true
        WorkerStage = 0
        ClientStage = 0
    end
    methods
        function plugin = NativeSuitePlugin(allow)
            plugin.Allow = allow;
        end
        function tf = supportsParallel(plugin)
            tf = plugin.Allow;
        end
    end
    methods (Access=protected)
        function runTestSuite(plugin,data)
            assert(data.Group == 1 && data.NumGroups == 1);
            assert(numel(data.TestSuite) == 2 && isempty(data.TestResult));
            assert(plugin.WorkerStage == 0 && plugin.ClientStage == 0);
            plugin.WorkerStage = 1;
            plugin.storeIn(data.CommunicationBuffer,11);
            runTestSuite@matlab.unittest.plugins.TestRunnerPlugin(plugin,data);
            results = data.TestResult;
            assert(numel(results) == 2 && results(1).Passed && results(2).Passed);
            assert(plugin.WorkerStage == 1);
            plugin.WorkerStage = 2;
            foreignDenied = false;
            try
                plugin.storeIn(data,99);
            catch err
                foreignDenied = strcmp(err.identifier,'RunMat:Testing:ProtectedRunTest');
            end
            assert(foreignDenied);
            storeIn(plugin,data.CommunicationBuffer,plugin.WorkerStage + 40);
        end
        function reportFinalizedSuite(plugin,data)
            assert(data.Group == 1 && data.NumGroups == 1);
            assert(numel(data.TestSuite) == 2);
            results = data.TestResult;
            assert(numel(results) == 2 && results(1).Passed && results(2).Passed);
            assert(plugin.WorkerStage == 0 && plugin.ClientStage == 0);
            stored = plugin.retrieveFrom(data.CommunicationBuffer);
            again = retrieveFrom(plugin,data.CommunicationBuffer,DefaultData=99);
            assert(stored == 42 && again == 42);
            reportFinalizedSuite@matlab.unittest.plugins.TestRunnerPlugin(plugin,data);
            plugin.ClientStage = 17;
        end
    end
end
"#;
    std::fs::write(&path, source).expect("authored .m plugin");
    session
        .select_staged_parallel_test_plugin_source(
            path,
            runmat_types::ClassIdentity::new("NativeSuitePlugin").expect("class"),
            runmat_execution::Digest::sha256(source.as_bytes()),
        )
        .expect("stage exactly this original plugin source");
    let quoted_root = root
        .to_str()
        .expect("UTF-8 source root")
        .replace('\\', "/")
        .replace('\'', "''");
    execute(session, "native_plugin_selection.m", &format!(
        "addpath('{quoted_root}'); plugin = NativeSuitePlugin(true); denied = NativeSuitePlugin(false);"
    )).await;
    let variables = session
        .get_variables()
        .expect("original client plugin instances");
    let evidence = runmat_test::result::TestEvidenceOptions::default();
    let denied = session
        .run_staged_authored_test_group(
            variables.get("denied").expect("denied plugin"),
            snapshot,
            plan,
            &assignment,
            evidence,
            |_, _| async { panic!("supportsParallel denial must precede any worker submission") },
        )
        .await
        .expect_err("the actual selected client declined worker execution");
    assert!(
        denied.message().contains("declined parallel execution"),
        "{denied}"
    );
    let selected_assignment = assignment.clone();
    let original_pool = pool.clone();
    let receipt = session
        .run_staged_authored_test_group(
            variables.get("plugin").expect("original live client"),
            snapshot,
            plan,
            &assignment,
            evidence,
            move |runtime, receivers| async move {
                let (receipt, buffer) = service
                    .execute_staged_test_plugin_assignment(
                        original_pool,
                        runmat_execution_runner_native::StagedTestPluginAssignment {
                            snapshot,
                            plan,
                            assignment: selected_assignment,
                            options: evidence,
                        },
                        receivers,
                        &runtime,
                    )
                    .await?;
                Ok((receipt, buffer.retrieve(0).expect("authored slot").cloned()))
            },
        )
        .await
        .expect("authored worker callback and original client finalization");
    let attempts = receipt.settlement.attempts();
    assert_eq!(attempts.len(), 2);
    assert!(attempts.iter().all(|attempt| attempt.state.is_success()));
    let output = attempts
        .iter()
        .map(|attempt| attempt.output.as_str())
        .collect::<String>();
    assert_eq!(output.matches("-setup").count(), 1, "{output}");
    assert_eq!(output.matches("-teardown").count(), 1, "{output}");
    execute(session, "native_plugin_report.m",
        "assert(plugin.ClientStage == 17); assert(plugin.WorkerStage == 0); assert(denied.ClientStage == 0);"
    ).await;

    // The native group runs once whether the worker invokes an override or
    // inherits TestRunnerPlugin's implementation. Reporting is independent.
    for (class, callback, writes_buffer) in [
        (
            "NativeReportOnlyPlugin",
            r#"
        function reportFinalizedSuite(plugin,data)
            results = data.TestResult;
            assert(numel(results) == 2 && results(1).Passed && results(2).Passed);
            assert(retrieveFrom(plugin,data.CommunicationBuffer,DefaultData=67) == 67);
            reportFinalizedSuite@matlab.unittest.plugins.TestRunnerPlugin(plugin,data);
            plugin.ClientStage = 81;
        end
"#,
            false,
        ),
        (
            "NativeWorkerOnlyPlugin",
            r#"
        function runTestSuite(plugin,data)
            assert(isempty(data.TestResult));
            runTestSuite@matlab.unittest.plugins.TestRunnerPlugin(plugin,data);
            assert(numel(data.TestResult) == 2);
            storeIn(plugin,data.CommunicationBuffer,29);
        end
"#,
            true,
        ),
    ] {
        let source = format!(
            r#"
classdef {class} < matlab.unittest.plugins.TestRunnerPlugin & matlab.unittest.plugins.Parallelizable
    properties
        ClientStage = 0
    end
    methods
        function plugin = {class}()
            plugin.ClientStage = 0;
        end
    end
    methods (Access=protected)
        {callback}
    end
end
"#
        );
        let path = root.join(format!("{class}.m"));
        std::fs::write(&path, &source).expect("authored single-override plugin");
        session
            .select_staged_parallel_test_plugin_source(
                path,
                runmat_types::ClassIdentity::new(class).expect("class"),
                runmat_execution::Digest::sha256(source.as_bytes()),
            )
            .expect("stage the exact single-override source");
        execute(
            session,
            "native_plugin_single_hook.m",
            &format!("oneHook = {class}();"),
        )
        .await;
        let variables = session
            .get_variables()
            .expect("selected single-override receiver");
        let pool = pool.clone();
        let selected_assignment = assignment.clone();
        let settled = session
            .run_staged_authored_test_group(
                variables
                    .get("oneHook")
                    .expect("original selected receiver"),
                snapshot,
                plan,
                &assignment,
                evidence,
                move |runtime, receivers| async move {
                    let (receipt, buffer) = service
                        .execute_staged_test_plugin_assignment(
                            pool,
                            runmat_execution_runner_native::StagedTestPluginAssignment {
                                snapshot,
                                plan,
                                assignment: selected_assignment,
                                options: evidence,
                            },
                            receivers,
                            &runtime,
                        )
                        .await?;
                    let stored = buffer.retrieve(0).expect("original selected slot").cloned();
                    assert_eq!(stored.is_some(), writes_buffer);
                    Ok((receipt, stored))
                },
            )
            .await
            .expect("inherited suite hook leaves the original group admissible");
        let attempts = settled.settlement.attempts();
        assert_eq!(attempts.len(), 2);
        assert!(attempts.iter().all(|attempt| attempt.state.is_success()));
        assert_eq!(
            attempts
                .iter()
                .map(|attempt| attempt.output.matches("-setup").count())
                .sum::<usize>(),
            1
        );
        assert_eq!(
            attempts
                .iter()
                .map(|attempt| attempt.output.matches("-teardown").count())
                .sum::<usize>(),
            1
        );
        let expected = if writes_buffer { 0 } else { 81 };
        execute(
            session,
            "native_plugin_single_hook_report.m",
            &format!("assert(oneHook.ClientStage == {expected});"),
        )
        .await;
    }
}

async fn retained_constructorless_class_uses_selected_worker_products(
    session: &mut RunMatSession,
    root: &std::path::Path,
) {
    let base_dir = root.join("base_revision");
    let derived_dir = root.join("derived_revision");
    std::fs::create_dir(&base_dir).expect("Base source directory");
    std::fs::create_dir(&derived_dir).expect("Derived source directory");
    let base_source = base_dir.join("RevisionBase.m");
    std::fs::write(
        &base_source,
        "classdef RevisionBase < dynamicprops\n properties\n seed = 11\n end\n methods\n function v = marker(obj)\n v = obj.seed + 100;\n end\n end\nend",
    )
    .expect("old constructorless Base source");
    std::fs::write(
        derived_dir.join("RevisionDerived.m"),
        "classdef RevisionDerived < RevisionBase\n methods\n function obj = RevisionDerived()\n obj@RevisionBase();\n obj.seed = obj.seed + 1;\n end\n end\nend",
    )
    .expect("Derived source");
    let base_path = base_dir.to_string_lossy().replace('\'', "''");
    let derived_path = derived_dir.to_string_lossy().replace('\'', "''");
    execute(
        session,
        "class_old.m",
        &format!(
            "addpath('{base_path}'); addpath('{derived_path}'); old_obj = RevisionDerived(); old_ctor = @RevisionDerived; old_seed = old_obj.seed; old_client_marker = old_obj.marker(); old_metadata = addprop(old_obj, 'tag'); old_obj.tag = 7; old_pair = {{old_obj, old_metadata}}; old_empty = old_obj([]);"
        ),
    )
    .await;
    assert_eq!(
        session.get_variables().unwrap().get("old_seed"),
        Some(&Value::Num(12.0))
    );
    assert_eq!(
        session.get_variables().unwrap().get("old_client_marker"),
        Some(&Value::Num(112.0))
    );
    std::fs::write(
        &base_source,
        "classdef RevisionBase < dynamicprops\n properties\n seed = 31\n end\n methods\n function v = marker(obj)\n v = obj.seed + 200;\n end\n end\nend",
    )
    .expect("new constructorless Base source");
    execute(
        session,
        "class_new.m",
        "new_obj = RevisionDerived(); new_ctor = @RevisionDerived; new_seed = new_obj.seed; new_client_marker = new_obj.marker(); old_client_marker_after = old_obj.marker(); new_empty = new_obj([]);",
    )
    .await;
    assert_eq!(
        session.get_variables().unwrap().get("new_seed"),
        Some(&Value::Num(32.0))
    );
    assert_eq!(
        session.get_variables().unwrap().get("new_client_marker"),
        Some(&Value::Num(232.0))
    );
    assert_eq!(
        session
            .get_variables()
            .unwrap()
            .get("old_client_marker_after"),
        Some(&Value::Num(112.0))
    );
    execute(
        session,
        "class_worker_submit.m",
        "oldFuture = parfeval(pool, @constructSeed, 1, old_ctor); newFuture = parfeval(pool, @constructSeed, 1, new_ctor); oldMethodFuture = parfeval(pool, @readMarker, 1, old_obj); newMethodFuture = parfeval(pool, @readMarker, 1, new_obj); oldEchoFuture = parfeval(pool, @echoObject, 1, old_obj); oldAliasFuture = parfeval(pool, @probeAlias, 1, old_obj, old_obj); oldPairFuture = parfeval(pool, @echoObject, 1, old_pair); oldEmptyFuture = parfeval(pool, @echoObject, 1, old_empty); newEmptyFuture = parfeval(pool, @echoObject, 1, new_empty);\nfunction seed = constructSeed(ctor)\n obj = feval(ctor);\n seed = obj.seed;\nend\nfunction marker = readMarker(obj)\n marker = obj.marker();\nend\nfunction obj = echoObject(input)\n obj = input;\nend\nfunction observed = probeAlias(left, right)\n left.seed = 99;\n observed = right.seed;\nend",
    )
    .await;
    execute(
        session,
        "class_worker_fetch.m",
        "old_worker_seed = fetchOutputs(oldFuture); new_worker_seed = fetchOutputs(newFuture); old_worker_marker = fetchOutputs(oldMethodFuture); new_worker_marker = fetchOutputs(newMethodFuture); old_returned = fetchOutputs(oldEchoFuture); old_returned_marker = old_returned.marker(); old_worker_alias = fetchOutputs(oldAliasFuture); returned_pair = fetchOutputs(oldPairFuture); returned_obj = returned_pair{1}; returned_metadata = returned_pair{2}; returned_findprop = findprop(returned_obj, 'tag'); returned_metadata.Hidden = true; returned_hidden = returned_findprop.Hidden; returned_obj.tag = 13; returned_tag = returned_obj.tag; returned_old_empty = fetchOutputs(oldEmptyFuture); returned_new_empty = fetchOutputs(newEmptyFuture);",
    )
    .await;
    let variables = session.get_variables().expect("scalar worker results");
    assert_eq!(variables.get("old_worker_seed"), Some(&Value::Num(12.0)));
    assert_eq!(variables.get("new_worker_seed"), Some(&Value::Num(32.0)));
    assert_eq!(variables.get("old_worker_marker"), Some(&Value::Num(112.0)));
    assert_eq!(variables.get("new_worker_marker"), Some(&Value::Num(232.0)));
    assert_eq!(
        variables.get("old_returned_marker"),
        Some(&Value::Num(112.0))
    );
    assert_eq!(variables.get("old_worker_alias"), Some(&Value::Num(99.0)));
    assert_eq!(variables.get("returned_hidden"), Some(&Value::Bool(true)));
    assert_eq!(variables.get("returned_tag"), Some(&Value::Num(13.0)));
    let (Some(Value::HandleObject(returned_metadata)), Some(Value::HandleObject(found_metadata))) = (
        variables.get("returned_metadata"),
        variables.get("returned_findprop"),
    ) else {
        panic!("returned dynamic property metadata is a handle");
    };
    assert_eq!(returned_metadata.target, found_metadata.target);
    for (original, returned) in [
        ("old_empty", "returned_old_empty"),
        ("new_empty", "returned_new_empty"),
    ] {
        let (Some(Value::ObjectArray(original)), Some(Value::ObjectArray(returned))) =
            (variables.get(original), variables.get(returned))
        else {
            panic!("selected zero-length object slice is an object array");
        };
        assert!(original.is_empty() && returned.is_empty());
        assert_eq!(original.shape(), returned.shape());
        assert_eq!(original.selected_provenance().len(), 1);
        assert_eq!(returned.selected_provenance().len(), 1);
        assert_eq!(
            original.selected_provenance()[0].constructor(),
            returned.selected_provenance()[0].constructor()
        );
    }
}

async fn parallel_numerical_callbacks_use_real_selected_workers(session: &mut RunMatSession) {
    execute(session,"parallel_differences.m",r#"pool=parpool(2);
opts=optimoptions('fminunc','UseParallel','on','Display','off','MaxFunctionEvaluations',18);
[pdx,pdf,pdflag,pdout,pdg]=fminunc(@parallelObjective,[0;0],opts);
assert(pdflag==1);assert(pdout.funcCount>=6 && pdout.funcCount<=18);assert(mod(pdout.funcCount,3)==0);assert(all(size(pdx)==[2 1]));assert(all(abs(pdx-1)<1e-6));assert(pdf<1e-12);assert(all(abs(pdg)<1e-6));
function f=parallelObjective(x)
% Symmetric accepted/trial base points remain on the caller. Only an FD
% coordinate perturbation is asymmetric and must carry a real worker task.
if x(1)~=x(2)
 assert(~isempty(getCurrentTask()));
end
f=(x(1)-1)^2+(x(2)-1)^2;
end"#).await;
}

async fn parallel_pattern_callbacks_use_real_selected_workers(session: &mut RunMatSession) {
    execute(
        session,
        "parallel_pattern_budget.m",
        r#"
opts=optimoptions('patternsearch','UseParallel','on','Display','off',...
    'UseCompletePoll',false,'Cache','on','MaxFunctionEvaluations',3,'MaxIterations',1);
[x,f,flag,out]=patternsearch(@workerPatternObjective,[0 0],[],[],[],[],[],[],[],opts);
assert(out.funccount==3); assert(flag==0); assert(all(size(x)==[1 2]));
assert(f==sum((x-1).^2));
function f=workerPatternObjective(x)
if any(x~=0); assert(~isempty(getCurrentTask())); end
f=sum((x-1).^2);
end
"#,
    )
    .await;
    execute(session, "parallel_pattern_nonlinear.m", r#"
opts=optimoptions('patternsearch','UseParallel','on','Display','off',...
    'MaxFunctionEvaluations',20,'MaxIterations',2);
[x,f,flag,out]=patternsearch(@workerPatternObjective,[0 0],[],[],[],[],[],[],@workerPatternConstraint,opts);
assert(out.funccount<=20); assert(out.constraintcallcount==out.funccount);
assert(all(size(x)==[1 2])); assert(f==sum((x-1).^2)); assert(sum(x)<=2+1e-6);
function [c,ceq]=workerPatternConstraint(x)
if any(x~=0); assert(~isempty(getCurrentTask())); end
c=sum(x)-2; ceq=[];
end
"#).await;
    execute(
        session,
        "parallel_pattern_error.m",
        r#"
opts=optimoptions('patternsearch','UseParallel','on','Display','off',...
    'MaxFunctionEvaluations',6,'MaxIterations',1);
caught=false;
try
    patternsearch(@workerPatternFailure,[0 0],[],[],[],[],[],[],[],opts);
catch original
    caught=strcmp(original.identifier,'RunMat:Test:PatternWorker');
end
assert(caught);
function f=workerPatternFailure(x)
if any(x~=0)
    assert(~isempty(getCurrentTask()));
    error('RunMat:Test:PatternWorker','original worker callback failure');
end
f=sum((x-1).^2);
end
"#,
    )
    .await;
}

/// minibatchqueue PreprocessingEnvironment="parallel" (and its earlier
/// spelling DispatchInBackground=true) runs MiniBatchFcn on pool workers and
/// opens the pool when none is open; "background" uses the open pool.
async fn minibatchqueue_preprocesses_on_pool_workers(session: &mut RunMatSession) {
    execute(
        session,
        "minibatchqueue_parallel.m",
        r#"X = reshape(1:24, 6, 4);
ds = arrayDatastore(X);
mbq = minibatchqueue(ds, MiniBatchSize=4, MiniBatchFcn=@workerBatch, ...
    PreprocessingEnvironment="parallel", OutputAsDlarray=false);
assert(strcmp(mbq.PreprocessingEnvironment, 'parallel'));
total = 0; n = 0;
while hasdata(mbq)
    B = next(mbq);
    assert(isa(B, 'single') && size(B, 2) == 4);
    total = total + sum(B(:)); n = n + size(B, 1);
end
assert(n == 6 && total == 2*sum(X(:)));
assert(~isempty(gcp('nocreate')));
legacy = minibatchqueue(ds, MiniBatchSize=3, MiniBatchFcn=@workerBatch, ...
    DispatchInBackground=true, OutputAsDlarray=false);
assert(strcmp(legacy.PreprocessingEnvironment, 'parallel'));
B = next(legacy); assert(isequal(size(B), [3 4]) && isequal(B, single(2*X(1:3,:))));
background = minibatchqueue(ds, MiniBatchSize=6, MiniBatchFcn=@workerBatch, ...
    PreprocessingEnvironment="background", OutputAsDlarray=false);
B = next(background); assert(isequal(B, single(2*X)));
failing = minibatchqueue(ds, MiniBatchSize=2, MiniBatchFcn=@failingBatch, ...
    PreprocessingEnvironment="parallel");
caught = false;
try
    next(failing);
catch err
    caught = contains(err.message, 'worker batch failure');
end
assert(caught);
function B = workerBatch(rows)
assert(~isempty(getCurrentTask()));
B = 2*cat(1, rows{:});
end
function B = failingBatch(rows)
assert(~isempty(getCurrentTask()));
error('RunMat:Test:MiniBatch', 'worker batch failure');
end"#,
    )
    .await;
}

/// The fixture secret. Tests never print it; they compare a character-code sum.
const FIXTURE_SECRET: &str = "fixture-secret-9Z";

fn fixture_code_sum() -> f64 {
    FIXTURE_SECRET.bytes().map(f64::from).sum()
}

/// A test store holding the fixture secret.
fn fixture_vault() -> runmat_runtime::context::MemorySecretVault {
    let vault = runmat_runtime::context::MemorySecretVault::new();
    runmat_runtime::context::RuntimeSecretVault::relay(&vault)
        .expect("memory store relays")
        .request(runmat_runtime::context::SecretVaultRequest::Write {
            name: runmat_runtime::context::SecretName::parse("Team/Api").unwrap(),
            value: runmat_runtime::context::SecretValue::new(FIXTURE_SECRET.into()).unwrap(),
            overwrite: true,
        })
        .expect("store the fixture secret in the test vault");
    vault
}

fn number(session: &RunMatSession, name: &str) -> f64 {
    match session
        .get_variables()
        .expect("session variables")
        .get(name)
        .unwrap_or_else(|| panic!("{name} is not in the workspace"))
    {
        Value::Num(value) => *value,
        other => panic!("{name} is not a scalar: {other:?}"),
    }
}

/// A session store that a worker's parent can answer from (an in-memory test
/// store, never the machine's credential store). Every iteration must run on a
/// worker process, read the stored value, and see the stored name set.
async fn parfor_get_secret_runs_on_worker_processes(session: &mut RunMatSession) {
    session.install_secret_vault(Rc::new(fixture_vault()));
    execute(
        session,
        "parfor_secret_workers.m",
        r#"
pool = parpool(2);
codes = zeros(1, 6);
onWorker = zeros(1, 6);
known = zeros(1, 6);
parfor i = 1:6
    token = getSecret("Team/Api");
    codes(i) = sum(double(char(token)));
    onWorker(i) = ~isempty(getCurrentTask());
    known(i) = isSecret("Team/Api") && ~isSecret("Team/Absent");
end
workerCount = sum(onWorker);
knownCount = sum(known);
codeSum = sum(codes);
codeMin = min(codes);
codeMax = max(codes);
gotId = "";
try
    parfor i = 1:2
        getSecret("Team/Absent");
    end
catch err
    gotId = string(err.identifier);
end
missingRelayed = double(strcmp(gotId, "RunMat:getSecret:NotFound"));
"#,
    )
    .await;
    assert_eq!(
        number(session, "workerCount"),
        6.0,
        "every iteration ran on a worker process"
    );
    assert_eq!(number(session, "knownCount"), 6.0);
    let expected = fixture_code_sum();
    assert_eq!(number(session, "codeMin"), expected);
    assert_eq!(number(session, "codeMax"), expected);
    assert_eq!(number(session, "codeSum"), expected * 6.0);
    assert_eq!(
        number(session, "missingRelayed"),
        1.0,
        "worker refusals keep their identifier"
    );
}

/// A store that only its own thread can reach is not relayed to a worker: the
/// loop stays on the client, where the session's store answers.
struct ThreadBoundVault(runmat_runtime::context::MemorySecretVault);

impl runmat_runtime::context::RuntimeSecretVault for ThreadBoundVault {
    fn request(
        &self,
        request: runmat_runtime::context::SecretVaultRequest,
        cancellation: runmat_execution::CancellationToken,
    ) -> runmat_runtime::context::RuntimeServiceFuture<
        Result<
            runmat_runtime::context::SecretVaultReply,
            runmat_runtime::context::SecretVaultError,
        >,
    > {
        runmat_runtime::context::RuntimeSecretVault::request(&self.0, request, cancellation)
    }
}

async fn parfor_get_secret_with_unrelayable_store_stays_on_client(session: &mut RunMatSession) {
    session.install_secret_vault(Rc::new(ThreadBoundVault(fixture_vault())));
    execute(
        session,
        "parfor_secret_unrelayable.m",
        r#"
codes = zeros(1, 4);
onWorker = zeros(1, 4);
parfor i = 1:4
    token = getSecret("Team/Api");
    codes(i) = sum(double(char(token)));
    onWorker(i) = ~isempty(getCurrentTask());
end
workerCount = sum(onWorker);
codeSum = sum(codes);
"#,
    )
    .await;
    assert_eq!(
        number(session, "workerCount"),
        0.0,
        "no iteration ran on a worker process"
    );
    assert_eq!(number(session, "codeSum"), fixture_code_sum() * 4.0);
}

use runmat_test::descriptor::TestSelector;
use runmat_test::discovery::{FrozenTestRunSnapshot, PreparedTestRun, TestDiscovery};
use runmat_test::TestDomainError;

use crate::RunMatSession;

impl RunMatSession {
    /// Discover tests against the exact frozen run snapshot. If a project
    /// handoff is installed, its graph and saved-source revision must match.
    pub fn discover_tests(
        &self,
        snapshot: &FrozenTestRunSnapshot,
    ) -> Result<TestDiscovery, TestDomainError> {
        // Native link-time registration and the generated WASM registry must
        // expose the same builtin semantics before HIR lowers bare builtin
        // forms such as `functiontests(localfunctions)`.
        runmat_runtime::builtins::wasm_registry::register_all();
        let compatibility = super::snapshot_environment::compatibility(snapshot)?;
        if let Some(installed) = self.project_revision() {
            if *snapshot.program_revision.graph_digest()
                != runmat_execution::Digest::from_bytes(*installed.graph_digest.bytes())
            {
                return Err(TestDomainError::InvalidField {
                    field: "program_revision.graph_digest",
                    reason: "test snapshot does not match the installed project graph".into(),
                });
            }
            if snapshot.base_source_digest != installed.source_revision.to_string() {
                return Err(TestDomainError::InvalidField {
                    field: "base_source_digest",
                    reason: "saved sources changed after the test snapshot was frozen".into(),
                });
            }
        }
        Ok(runmat_static_analysis::testing::discover_frozen_tests(
            snapshot,
            compatibility,
        ))
    }

    /// Discover and materialize the canonical plan for one immutable snapshot.
    ///
    /// Hosts retain the unfiltered discovery for their test explorer while the
    /// selected plan is derived by the shared Rust domain model.
    pub fn prepare_tests(
        &self,
        snapshot: &FrozenTestRunSnapshot,
        selector: &TestSelector,
    ) -> Result<PreparedTestRun, TestDomainError> {
        let discovery = self.discover_tests(snapshot)?;
        let invocation_identity =
            serde_json::to_string(selector).map_err(|error| TestDomainError::InvalidField {
                field: "selector",
                reason: format!("failed to encode deterministic test selection: {error}"),
            })?;
        let plan = discovery
            .clone()
            .select(selector)
            .into_plan(invocation_identity)?;
        Ok(PreparedTestRun {
            snapshot: snapshot.clone(),
            discovery,
            plan,
        })
    }
}

#[cfg(test)]
mod tests {
    use runmat_test::discovery::{FrozenTestRunSnapshot, SavedRunSource};

    use crate::RunMatSession;

    fn digest(value: &str) -> String {
        runmat_execution::Digest::sha256(value).to_string()
    }

    #[test]
    fn core_discovers_from_the_caller_frozen_snapshot() {
        let snapshot = FrozenTestRunSnapshot::freeze(
            digest("graph"),
            "sha256:base-sources",
            crate::program_environment(crate::CompatMode::Matlab),
            digest("config"),
            vec![SavedRunSource {
                owner_identity: "path:workspace".into(),
                relative_path: "tests/core_test.m".into(),
                content: "%% core section\nassert(1 == 1)\n".into(),
            }],
            Vec::new(),
        )
        .unwrap();
        let session = RunMatSession::with_options(false, false).unwrap();
        let discovery = session.discover_tests(&snapshot).unwrap();

        assert!(discovery.diagnostics.is_empty());
        assert_eq!(discovery.suites.len(), 1);
        assert_eq!(discovery.suites[0].tests.len(), 1);
        assert_eq!(discovery.program_revision, snapshot.program_revision);
    }

    #[test]
    fn core_prepares_the_selected_plan_and_preserves_full_discovery() {
        let snapshot = FrozenTestRunSnapshot::freeze(
            digest("graph"),
            "sha256:base-sources",
            crate::program_environment(crate::CompatMode::Matlab),
            digest("config"),
            vec![SavedRunSource {
                owner_identity: "path:workspace".into(),
                relative_path: "tests/core_test.m".into(),
                content: "%% first\nassert(1 == 1)\n%% second\nassert(2 == 2)\n".into(),
            }],
            Vec::new(),
        )
        .unwrap();
        let session = RunMatSession::with_options(false, false).unwrap();
        let prepared = session
            .prepare_tests(
                &snapshot,
                &runmat_test::descriptor::TestSelector {
                    names: vec!["first".into()],
                    ..Default::default()
                },
            )
            .unwrap();

        assert_eq!(prepared.discovery.suites[0].tests.len(), 2);
        assert_eq!(prepared.plan.tests().count(), 1);
        assert_eq!(prepared.snapshot, snapshot);
    }

    #[test]
    fn selected_shared_fixture_initializer_returns_an_actual_retained_handle() {
        let content = r#"classdef (SharedTestFixtures={matlab.unittest.fixtures.TemporaryFolderFixture()}) SharedFixtureTest < matlab.unittest.TestCase
  methods(Test)
    function testUnused(testCase)
      error('the class test body is not its fixture initializer');
    end
  end
end"#;
        let snapshot = FrozenTestRunSnapshot::freeze(
            digest("graph"),
            "sha256:base-sources",
            crate::program_environment(crate::CompatMode::Matlab),
            digest("config"),
            vec![SavedRunSource {
                owner_identity: "path:workspace".into(),
                relative_path: "SharedFixtureTest.m".into(),
                content: content.into(),
            }],
            Vec::new(),
        )
        .unwrap();
        let mut session = RunMatSession::with_options(false, false).unwrap();
        session.configure_test_snapshot(&snapshot).unwrap();
        let discovered = session.discover_tests(&snapshot).unwrap();
        let [request] = discovered.pending_materialization.as_slice() else {
            panic!("expected one class-declared fixture initializer");
        };
        let catalog = super::super::source_catalog::TestSourceCatalog::from_snapshot(&snapshot);
        let source = catalog.executable_source(&request.source).unwrap();
        let control = crate::InvocationControl::default();
        let mut changed = request.clone();
        changed.expression = "{}".into();
        let mismatch = futures::executor::block_on(session.evaluate_test_fixture_declaration(
            source.clone(),
            &snapshot,
            &changed,
            &control,
        ));
        assert!(mismatch.is_err());
        let fixture = futures::executor::block_on(
            session.evaluate_test_fixture_declaration(source, &snapshot, request, &control),
        )
        .expect("run only the selected class fixture initializer");
        let runmat_value::Value::Cell(fixtures) = fixture.value() else {
            panic!("expected a retained cell of fixture handles");
        };
        let [runmat_value::Value::HandleObject(fixture)] = fixtures.data() else {
            panic!("the original constructor must return one live fixture handle");
        };
        assert_eq!(
            fixture.class_name.display_name(),
            "matlab.unittest.fixtures.TemporaryFolderFixture"
        );
    }

    #[test]
    fn selected_class_path_fixture_is_live_across_tests_and_retires_after_run() {
        let _serial = runmat_filesystem::provider_override_lock();
        let files = std::sync::Arc::new(runmat_filesystem::MemoryFsProvider::with_current_dir(
            "/suite",
        ));
        files
            .write_project_path("/suite/fixture-support/marker", b"")
            .unwrap();
        let base = r#"classdef RetainedCaseBase < matlab.unittest.TestCase
  properties
    ClassState = 0
    MethodState = 0
  end
  methods(TestClassSetup)
    function prepareBaseClass(testCase)
      assert(testCase.ClassState == 0 && testCase.MethodState == 0);
      testCase.ClassState = 7;
    end
  end
  methods(TestMethodSetup)
    function prepareBaseMethod(testCase)
      assert(testCase.ClassState == 41 && testCase.MethodState == 0);
      testCase.MethodState = 8;
    end
  end
  methods(Test, TestTags={'fixture-owned'})
    function testFirst(testCase)
      assert(testCase.ClassState == 41 && testCase.MethodState == 17);
      testCase.MethodState = 19;
      fixture = testCase.getSharedTestFixtures();
      assert(isa(fixture, 'matlab.unittest.fixtures.PathFixture'));
      assert(contains(fixture.Folders(1), 'fixture-support'));
      assert(contains(path(), 'fixture-support'));
    end
  end
end"#;
        let content = r#"classdef (SharedTestFixtures={matlab.unittest.fixtures.PathFixture('fixture-support')}) SharedPathTest < RetainedCaseBase
  methods(TestClassSetup)
    function prepareClass(testCase)
      assert(testCase.ClassState == 7 && testCase.MethodState == 0);
      testCase.ClassState = 41;
      testCase.addTeardown(@() assert(testCase.ClassState == 41 && testCase.MethodState == 0));
      disp('retained-class-setup');
    end
  end
  methods(TestMethodSetup)
    function prepareMethod(testCase)
      assert(testCase.ClassState == 41 && testCase.MethodState == 8);
      testCase.MethodState = 17;
    end
  end
  methods(Test, TestTags={'fixture-owned'})
    function testSecond(testCase)
      assert(testCase.ClassState == 41 && testCase.MethodState == 17);
      testCase.MethodState = 19;
      fixture = testCase.getSharedTestFixtures("matlab.unittest.fixtures.PathFixture");
      assert(contains(fixture.Folders(1), 'fixture-support'));
      assert(isempty(testCase.getSharedTestFixtures("matlab.unittest.fixtures.TemporaryFolderFixture")));
      assert(contains(path(), 'fixture-support'));
    end
  end
  methods(TestMethodTeardown)
    function finishMethod(testCase)
      assert(testCase.ClassState == 41 && testCase.MethodState == 19);
      disp('retained-method-teardown');
    end
  end
  methods(TestClassTeardown)
    function finishClass(testCase)
      assert(testCase.ClassState == 41 && testCase.MethodState == 0);
      disp('retained-class-teardown');
    end
  end
end"#;
        files
            .write_project_path("/suite/SharedPathTest.m", content.as_bytes())
            .unwrap();
        files
            .write_project_path("/suite/RetainedCaseBase.m", base.as_bytes())
            .unwrap();
        let _selected = runmat_filesystem::replace_provider(files.clone());
        let snapshot = FrozenTestRunSnapshot::freeze(
            digest("graph"),
            "sha256:base-sources",
            crate::program_environment(crate::CompatMode::Matlab),
            digest("config"),
            [("SharedPathTest.m", content), ("RetainedCaseBase.m", base)]
                .into_iter()
                .map(|(relative_path, content)| SavedRunSource {
                    owner_identity: "path:workspace".into(),
                    relative_path: relative_path.into(),
                    content: content.into(),
                })
                .collect(),
            Vec::new(),
        )
        .unwrap();
        let mut session = RunMatSession::with_options(false, false).unwrap();
        let run = futures::executor::block_on(session.run_test_snapshot(
            &snapshot,
            &runmat_test::descriptor::TestSelector {
                names: vec!["SharedPathTest".into()],
                ..Default::default()
            },
        ))
        .expect("selected class-declared fixture run");
        assert_eq!(run.results.len(), 2);
        assert!(
            run.results.iter().all(|result| result.state.is_success()),
            "{:?}",
            run.results
        );
        for result in &run.results {
            let output = &result.attempts[0].output;
            assert_eq!(output.matches("retained-method-teardown").count(), 1);
        }
        for marker in ["retained-class-setup", "retained-class-teardown"] {
            assert_eq!(
                run.results
                    .iter()
                    .map(|result| result.attempts[0].output.matches(marker).count())
                    .sum::<usize>(),
                1,
                "{marker} must execute once for the selected class"
            );
        }
        use runmat_test::{event::TestEventPayload, lifecycle::ExecutionPhase};
        assert_eq!(
            run.events
                .iter()
                .filter(|event| matches!(
                    event.payload,
                    TestEventPayload::PhaseFinished {
                        phase: ExecutionPhase::DynamicTeardown,
                        ..
                    }
                ))
                .count(),
            1,
            "the class's registered callback runs once"
        );
        let last_class_cleanup = run
            .events
            .iter()
            .filter(|event| {
                matches!(
                    event.payload,
                    TestEventPayload::PhaseFinished {
                        phase: ExecutionPhase::ClassTeardown | ExecutionPhase::DynamicTeardown,
                        ..
                    }
                )
            })
            .map(|event| event.sequence)
            .max()
            .expect("class cleanup");
        let settled = run
            .events
            .iter()
            .filter(|event| matches!(event.payload, TestEventPayload::TestFinished { .. }))
            .map(|event| event.sequence)
            .collect::<Vec<_>>();
        assert_eq!(settled.len(), 2);
        assert!(settled
            .iter()
            .all(|sequence| *sequence > last_class_cleanup));
        assert!(
            runmat_test::plan::validate_plan(&run.plan).is_err(),
            "the live class fixture cannot be replayed by a portable worker"
        );
        let path = session.runtime_context().search_path().unwrap();
        assert!(!path.current_string().contains("fixture-support"));
        #[cfg(not(target_arch = "wasm32"))]
        {
            let outcome = crate::execute_text_request_for_testing(
                &mut session,
                r#"
files = {'SharedPathTest.m', 'RetainedCaseBase.m'};
suite = testsuite(files, Name='SharedPathTest/test*', Tag='fixture-*', ProcedureName='test*');
inherited = testsuite(files, Name='SharedPathTest/testFirst');
assert(numel(inherited) == 1 && endsWith(inherited.TestFile, 'RetainedCaseBase.m'));
assert(isempty(testsuite(files, Name='testFirst')));
assert(isempty(testsuite(files, Tag='unrelated')));
runner = testrunner('minimal');
prebuilt = matlab.unittest.fixtures.PathFixture('fixture-support');
runner.PrebuiltFixtures = prebuilt;
assert(isequal(runner.PrebuiltFixtures, prebuilt));
missing = runner.run(suite);
assert(numel(missing) == 2 && missing(1).Failed && missing(2).Failed);
addpath('fixture-support');
ordered = suite([2 1 2]);
passing = runner.run(ordered);
assert(numel(passing) == 3 && passing(1).Passed && passing(2).Passed && passing(3).Passed);
assert(passing(1).Name == ordered(1).Name && passing(2).Name == ordered(2).Name && passing(3).Name == ordered(3).Name);
assert(isempty(runner.run(suite([]))));
assert(contains(path(), 'fixture-support'));
rmpath('fixture-support');
runner.PrebuiltFixtures = [];
assert(isempty(runner.PrebuiltFixtures));
"#,
            )
            .expect("execute the stock TestRunner with a manually prepared fixture");
            assert!(outcome.error.is_none(), "{:?}", outcome.error);
            files
                .write_project_path(
                    "/suite/RetainedCaseBase.m",
                    format!("{base}\n% same spelling, changed source revision\n").as_bytes(),
                )
                .unwrap();
            let stale = crate::execute_text_request_for_testing(
                &mut session,
                r#"
try
    runner.run(suite);
    error('RunMat:Witness:ExpectedStale', 'the retained class graph unexpectedly ran');
catch cause
    assert(strcmp(cause.identifier, 'RunMat:Testing:StaleSuiteSource'));
end"#,
            )
            .expect("check the exact inherited suite revision");
            assert!(stale.error.is_none(), "{:?}", stale.error);
        }
    }

    #[test]
    fn class_setup_runs_after_another_class_in_the_same_run() {
        let _serial = runmat_filesystem::provider_override_lock();
        let files = std::sync::Arc::new(runmat_filesystem::MemoryFsProvider::with_current_dir(
            "/suite",
        ));
        let plain = r#"classdef APlainTest < matlab.unittest.TestCase
  methods(Test)
    function testPlain(tc)
      assert(1 + 1 == 2);
      tc.applyFixture(matlab.unittest.fixtures.SuppressedWarningsFixture({'sample:notice','sample:other'}));
      state = warning('query','sample:notice');
      assert(strcmp(state.state,'off'));
      original = pwd();
      folder = tc.applyFixture(matlab.unittest.fixtures.WorkingFolderFixture());
      assert(strcmp(pwd(),folder.Folder));
      assert(~strcmp(pwd(),original));
      tc.applyFixture(matlab.unittest.fixtures.CurrentFolderFixture(original));
      assert(strcmp(pwd(),original));
    end
  end
end"#;
        let with_setup = r#"classdef BSetupTest < matlab.unittest.TestCase
  properties
    Prepared = 0
  end
  methods(TestClassSetup)
    function prepareClass(testCase)
      state = warning('query','sample:notice');
      assert(strcmp(state.state,'on'));
      testCase.Prepared = 5;
      disp('b-class-setup');
    end
  end
  methods(Test)
    function testPrepared(testCase)
      testCase.verifyEqual(testCase.Prepared, 5);
      testCase.verifySize(ones(2,3), [2 3]);
      testCase.verifyClass(testCase.Prepared, 'double');
      testCase.verifyInstanceOf(testCase, 'matlab.unittest.TestCase');
      testCase.verifyLength(ones(2,3),3);
      testCase.verifyNumElements(ones(2,3),6);
      testCase.verifyWarningFree(@() sum([1 2]));
      testCase.verifyReturnsTrue(@() true);
      testCase.verifyMatches('abc123','[0-9]+');
      testCase.verifySubstring('abc123','bc');
      testCase.verifyGreaterThanOrEqual(5,5);
      testCase.verifyLessThanOrEqual(5,5);
      testCase.verifyEqual([0.25 9], [0 8], 'AbsTol', 0.25, 'RelTol', 0.125);
      testCase.verifyError(@() error('Example:Bad','bad input'), 'Example:Bad');
      testCase.verifyWarning(@() warning('Example:Notice','notice'), 'Example:Notice');
    end
  end
end"#;
        let mock = r#"classdef CMockTest < matlab.mock.TestCase
  methods(Test)
    function testMock(tc)
      tc.verifyTrue(true);
    end
  end
end"#;
        let timing = r#"classdef DTimingTest < matlab.perftest.TestCase
  methods(Test)
    function testTiming(tc)
      tc.verifyEqual(1 + 1, 2);
    end
  end
end"#;
        let sources = [
            ("APlainTest.m", plain),
            ("BSetupTest.m", with_setup),
            ("CMockTest.m", mock),
            ("DTimingTest.m", timing),
        ];
        for (name, content) in sources {
            files
                .write_project_path(format!("/suite/{name}"), content.as_bytes())
                .unwrap();
        }
        let _selected = runmat_filesystem::replace_provider(files.clone());
        let snapshot = FrozenTestRunSnapshot::freeze(
            digest("two-class-graph"),
            "sha256:two-class-sources",
            crate::program_environment(crate::CompatMode::Matlab),
            digest("config"),
            sources
                .into_iter()
                .map(|(relative_path, content)| SavedRunSource {
                    owner_identity: "path:workspace".into(),
                    relative_path: relative_path.into(),
                    content: content.into(),
                })
                .collect(),
            Vec::new(),
        )
        .unwrap();
        let mut session = RunMatSession::with_options(false, false).unwrap();
        let run = futures::executor::block_on(
            session.run_test_snapshot(&snapshot, &runmat_test::descriptor::TestSelector::default()),
        )
        .expect("run all classes");
        assert_eq!(run.results.len(), sources.len());
        assert_eq!(
            runmat_filesystem::current_dir().unwrap(),
            std::path::Path::new("/suite")
        );
        assert!(
            run.results.iter().all(|result| result.state.is_success()),
            "{:?}",
            run.results
        );
        let setup_runs = run
            .results
            .iter()
            .flat_map(|result| &result.attempts)
            .map(|attempt| attempt.output.matches("b-class-setup").count())
            .sum::<usize>();
        assert_eq!(setup_runs, 1, "BSetupTest's class setup runs once");
    }
}

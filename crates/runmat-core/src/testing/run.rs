use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

use runmat_runtime::context::RuntimeObservationClockMode;
use runmat_test::context::TestExecutionContext;
use runmat_test::descriptor::{FixtureScope, ProcedureKind, TestSelector};
use runmat_test::discovery::{FrozenTestRunSnapshot, TestDiscovery};
use runmat_test::event::{RedactionPolicy, SequencedEventSink, TestEvent, TestEventPayload};
use runmat_test::identity::{TestId, TestIdentityInput};
use runmat_test::lifecycle::{
    FixtureScopeKey, LifecycleCase, LifecycleEngine, LifecycleStep, NeverCancelled,
};
use runmat_test::result::{aggregate_run_state, merge_attempts, RunResult, TestResult};
use runmat_test::TestDomainError;

use crate::{InvocationControl, RunMatSession};

use super::executor::CoreTestExecutor;
use super::shared_fixtures::{ActiveSharedFixtures, SharedFixtures};
use super::source_catalog::TestSourceCatalog;

#[derive(Clone, Copy)]
pub(super) enum TestSelection<'a> {
    Filter(&'a TestSelector),
    Matlab(&'a runmat_runtime::builtins::diagnostics::runtests::MatlabTestFilters),
    ExactSuite(&'a [SuiteEntry]),
}

pub(super) enum SuiteEntry {
    Semantic {
        identity: runmat_value::Utf8Text,
        class_source: Option<runmat_value::Utf8Text>,
    },
    /// The functiontests factory retains a real local function separately
    /// from discovery; match only that function in its issuing source file.
    LocalFunction {
        file: runmat_value::Utf8Text,
        name: runmat_value::Utf8Text,
    },
}

#[derive(Clone, Copy)]
pub(super) enum SuiteOccurrence {
    Serial,
    Portable,
}

pub(super) fn portable_occurrence(
    test: &runmat_test::descriptor::TestDescriptor,
    repeat: usize,
) -> TestId {
    if repeat == 0 {
        return test.id.clone();
    }
    TestId::derive(&TestIdentityInput {
        owner_identity: &test.procedure.source.owner_identity,
        relative_source_identity: &test.procedure.source.relative_path,
        semantic_scheme: "runmat-portable-suite-occurrence-v1",
        semantic_item_path: test.id.as_str(),
        parameter_identity: &repeat.to_string(),
        fixture_identity: test.fixture_group_id.as_str(),
    })
}

impl TestSelection<'_> {
    pub(super) fn select(
        self,
        mut discovery: TestDiscovery,
        occurrences: SuiteOccurrence,
    ) -> Result<(TestDiscovery, Option<Vec<TestId>>), TestDomainError> {
        let identities = match self {
            Self::Filter(filter) => {
                return Ok((discovery.select(filter), None));
            }
            Self::Matlab(filter) => {
                return Ok((discovery.select_cases(|test| filter.matches(test)), None));
            }
            Self::ExactSuite(identities) => identities,
        };
        // Carry the source, semantic procedure and parameter key issued at
        // discovery; composing suites does not carry their old plan IDs.
        let mut slots = BTreeMap::<(&str, Option<&str>), Vec<usize>>::new();
        let mut functions = BTreeMap::<&Path, BTreeMap<&str, Vec<usize>>>::new();
        for (slot, entry) in identities.iter().enumerate() {
            match entry {
                SuiteEntry::Semantic {
                    identity,
                    class_source,
                } => slots
                    .entry((
                        identity.as_str(),
                        class_source.as_ref().map(|source| source.as_str()),
                    ))
                    .or_default()
                    .push(slot),
                SuiteEntry::LocalFunction { file, name } => functions
                    .entry(Path::new(file.as_str()))
                    .or_default()
                    .entry(name.as_str())
                    .or_default()
                    .push(slot),
            }
        }
        let mut order = vec![None; identities.len()];
        for suite in &mut discovery.suites {
            let class_source = super::runtime_adapter::display_source_path(&suite.source);
            let mut selected = Vec::new();
            for test in std::mem::take(&mut suite.tests) {
                let identity = test.local_suite_selection();
                let class_source =
                    (test.procedure.kind == ProcedureKind::Method).then_some(class_source.as_str());
                let mut indices = slots
                    .get(&(identity.as_str(), class_source))
                    .cloned()
                    .unwrap_or_default();
                if !functions.is_empty() && test.procedure.kind == ProcedureKind::Function {
                    let file = super::runtime_adapter::display_source_path(&test.procedure.source);
                    if let Some((_, name)) = test.procedure.display_name.rsplit_once('/') {
                        if let Some(matching) = functions
                            .get(Path::new(&file))
                            .and_then(|by_name| by_name.get(name))
                        {
                            indices.extend_from_slice(matching);
                        }
                    }
                }
                if indices.is_empty() {
                    continue;
                }
                if indices.iter().any(|&slot| order[slot].is_some()) {
                    return Err(TestDomainError::InvalidField {
                        field: "TestSuite",
                        reason: "a selected test matches multiple procedures in the saved source"
                            .into(),
                    });
                }
                indices.sort_unstable();
                // The plan, receipts and result projection require distinct
                // IDs per scheduled case. The first occurrence keeps the
                // original discovered identity; only repeated slots get a
                // derived local occurrence identity.
                if matches!(occurrences, SuiteOccurrence::Portable) {
                    // A worker can independently authenticate every occurrence
                    // against discovery, without knowing the caller's ordering.
                    for (ordinal, slot) in indices.into_iter().enumerate() {
                        let mut occurrence = test.clone();
                        occurrence.id = portable_occurrence(&test, ordinal);
                        order[slot] = Some(occurrence.id.clone());
                        selected.push(occurrence);
                    }
                } else {
                    for &slot in &indices[1..] {
                        let mut repeat = test.clone();
                        repeat.id = TestId::derive(&TestIdentityInput {
                            owner_identity: &test.procedure.source.owner_identity,
                            relative_source_identity: &test.procedure.source.relative_path,
                            semantic_scheme: "runmat-local-suite-occurrence-v1",
                            semantic_item_path: test.id.as_str(),
                            parameter_identity: &slot.to_string(),
                            fixture_identity: test.fixture_group_id.as_str(),
                        });
                        order[slot] = Some(repeat.id.clone());
                        selected.push(repeat);
                    }
                    order[indices[0]] = Some(test.id.clone());
                    selected.push(test);
                }
            }
            suite.tests = selected;
        }
        let order = order.into_iter().collect::<Option<Vec<_>>>().ok_or_else(|| {
            TestDomainError::InvalidField {
                field: "TestSuite",
                reason: "a selected test no longer matches discovery in the saved source; recreate the suite".into(),
            }
        })?;
        discovery.suites.retain(|suite| !suite.tests.is_empty());
        Ok((discovery, Some(order)))
    }
}

#[derive(Clone, Debug)]
pub struct CoreTestRun {
    pub plan: runmat_test::plan::TestPlan,
    pub results: Vec<TestResult>,
    pub events: Vec<TestEvent>,
    pub coverage: Vec<runmat_test::coverage::CoverageFragment>,
    pub(super) durations: BTreeMap<TestId, Duration>,
    pub(super) exceptions: BTreeMap<u64, runmat_runtime::runtime_error::RuntimeErrorOwner>,
}

impl CoreTestRun {
    /// Elapsed physical time for this case's executed lifecycle, when the
    /// selected session supplied a comparable pair of clock observations.
    pub fn observed_duration(&self, test: &TestId) -> Option<Duration> {
        self.durations.get(test).copied()
    }
}

impl RunMatSession {
    /// Discover, plan, and execute one immutable test snapshot through the
    /// shared portable lifecycle engine.
    pub async fn run_test_snapshot(
        &mut self,
        snapshot: &FrozenTestRunSnapshot,
        selector: &TestSelector,
    ) -> Result<CoreTestRun, TestDomainError> {
        self.run_test_snapshot_with_case_reporter(
            snapshot,
            TestSelection::Filter(selector),
            None,
            false,
            false,
            None,
            None,
        )
        .await
    }

    pub(super) async fn run_test_snapshot_with_case_reporter(
        &mut self,
        snapshot: &FrozenTestRunSnapshot,
        selection: TestSelection<'_>,
        mut report_case: Option<&mut dyn FnMut(&TestResult)>,
        retain_exceptions: bool,
        record_passing: bool,
        local_artifacts: Option<runmat_runtime::testing::LocalTestArtifacts>,
        prebuilt_fixtures: Option<runmat_runtime::execution::RootedValue>,
    ) -> Result<CoreTestRun, TestDomainError> {
        let (mut discovery, order) =
            selection.select(self.discover_tests(snapshot)?, SuiteOccurrence::Serial)?;
        self.configure_test_snapshot(snapshot)?;
        let _admission = self.admit_execution(None);
        let catalog = TestSourceCatalog::from_snapshot(snapshot);
        let control =
            InvocationControl::default().with_cancellation(self.interrupt_handle().token());
        let prebuilt = match &prebuilt_fixtures {
            Some(value) => runmat_runtime::testing::RetainedPathFixture::capture_prebuilt(
                self.runtime_context(),
                value.value(),
            )
            .map_err(|error| TestDomainError::InvalidField {
                field: "PrebuiltFixtures",
                reason: error.to_string(),
            })?,
            None => Vec::new(),
        };
        let shared = SharedFixtures::materialize(self, &catalog, &mut discovery, &control).await?;
        // Method descriptors name their defining files, which can be
        // ancestors. Construction authority belongs to the discovered suite.
        let selected_classes = discovery
            .suites
            .iter()
            .filter(|suite| {
                suite
                    .tests
                    .iter()
                    .any(|test| test.procedure.kind == ProcedureKind::Method)
            })
            .map(|suite| (suite.id.clone(), suite.source.clone()))
            .collect::<BTreeMap<_, _>>();
        let plan =
            discovery.into_plan_with_local_shared_fixtures("runmat-core", &shared.retained)?;
        let parameters = plan
            .tests()
            .map(|test| (test.id.clone(), test.parameters.clone()))
            .collect::<BTreeMap<_, _>>();
        let fixture_runtime = self.runtime_context().clone();
        let coverage = runmat_runtime::coverage::CoverageSession::start(self.runtime_context());
        let clock = self
            .runtime_context()
            .service_ports()
            .physical_observation_clock(RuntimeObservationClockMode::Performance)
            .ok()
            .flatten();
        let mut executor = CoreTestExecutor::new(self, catalog, parameters, control);
        if let Some(artifacts) = local_artifacts {
            executor.bind_local_artifacts(artifacts);
        }
        if record_passing {
            executor.enable_passing_diagnostics();
        }
        if retain_exceptions {
            executor.retain_exceptions();
        }
        let lifecycle = LifecycleEngine::new(RedactionPolicy::new(
            Vec::<String>::new(),
            runmat_test::protocol::ProtocolLimits::default().max_output_bytes_per_attempt as usize,
        ));
        let cancellation = NeverCancelled;
        let mut events = Vec::new();
        let mut sink = SequencedEventSink::new(plan.run_id.clone(), &mut events);
        let mut results = Vec::new();
        let mut durations: BTreeMap<TestId, Duration> = BTreeMap::new();
        let mut abort_run = false;
        let mut active_shared = ActiveSharedFixtures::default();
        sink.emit(TestEventPayload::RunStarted);
        let canonical = plan.suites.iter().flat_map(|suite| {
            suite
                .fixture_groups
                .iter()
                .flat_map(move |group| group.tests.iter().map(move |test| (suite, group, test)))
        });
        // Keep the portable plan's canonical order while executing the
        // language call's exact order through the same lifecycle and sink.
        let use_canonical_order = order.is_none();
        let ordered = order.map(|order| {
            let mut indexed = canonical
                .clone()
                .map(|case| (&case.2.id, case))
                .collect::<BTreeMap<_, _>>();
            order
                .iter()
                .map(|id| {
                    indexed
                        .remove(id)
                        .expect("the checked plan contains every requested test")
                })
                .collect::<Vec<_>>()
        });
        let mut scheduled = ordered
            .into_iter()
            .flatten()
            .chain(
                use_canonical_order
                    .then_some(canonical)
                    .into_iter()
                    .flatten(),
            )
            .peekable();
        while let Some((suite, group, test)) = scheduled.next() {
            active_shared
                .select(&fixture_runtime, shared.group(&group.id), &prebuilt)
                .await?;
            executor.bind_shared_fixture_receivers(active_shared.retained_receivers());
            let class_source = selected_classes.get(&suite.id);
            let class_scope = FixtureScopeKey {
                scope: FixtureScope::Class,
                identity: group.id.as_str().to_owned(),
            };
            let mut tests = vec![test];
            if class_source.is_some() {
                // One activation spans exactly the adjacent occurrences of
                // this class. Never move a test across another supplied
                // occurrence merely to extend a fixture lifetime.
                while scheduled.peek().is_some_and(|(next_suite, next_group, _)| {
                    next_suite.id == suite.id && next_group.id == group.id
                }) {
                    tests.push(scheduled.next().expect("selected adjacent class").2);
                }
            }
            let mut admission = executor
                .prepare_class_case(class_source, &class_scope)
                .await;
            let mut fixtures = group.fixtures.iter().collect::<Vec<_>>();
            if class_source.is_some() && admission.is_ok() {
                admission = executor.order_class_fixtures(&mut fixtures);
            }
            let cases = tests
                .iter()
                .map(|test| {
                    lifecycle_case(
                        &plan.run_id,
                        &fixtures,
                        test,
                        class_source.is_some().then_some(&class_scope),
                        1,
                    )
                })
                .collect::<Vec<_>>();
            let mut started = None;
            let mut observe = |context: &TestExecutionContext, entering: bool| {
                if entering {
                    started = clock.as_ref().and_then(|clock| clock.observe());
                } else if let Some(duration) = clock
                    .as_ref()
                    .zip(started.take())
                    .and_then(|(clock, start)| clock.observe()?.checked_elapsed_since(&start).ok())
                {
                    let elapsed = durations.entry(context.test_id.clone()).or_default();
                    *elapsed = elapsed.saturating_add(duration);
                }
            };
            let outcomes = if class_source.is_some() {
                lifecycle
                    .execute_admitted_class_group(
                        &cases,
                        &mut executor,
                        &cancellation,
                        &mut sink,
                        &class_scope,
                        admission.map_err(|failure| failure.fault),
                        observe,
                    )
                    .await
            } else {
                debug_assert!(admission.is_ok());
                let case = &cases[0];
                observe(&case.context, true);
                let outcome = lifecycle
                    .execute(case, &mut executor, &cancellation, &mut sink)
                    .await;
                observe(&case.context, false);
                Ok(vec![outcome])
            };
            executor.retire_class_case();
            let outcomes = outcomes?;
            for (test, outcome) in tests.into_iter().zip(outcomes) {
                abort_run |= outcome.attempt.abort_run;
                if let Some(mut result) = merge_attempts(test.id.clone(), vec![outcome.attempt]) {
                    result.report_identity =
                        Some(runmat_test::result::TestReportIdentity::from_plan(
                            &suite.display_name,
                            test,
                        ));
                    if let Some(report_case) = report_case.as_deref_mut() {
                        report_case(&result);
                    }
                    results.push(result);
                }
            }
            if abort_run {
                break;
            }
        }
        active_shared.finish()?;
        let run_result = RunResult {
            run_id: plan.run_id.clone(),
            state: aggregate_run_state(results.iter().map(|result| &result.state)),
            tests: results.clone(),
        };
        sink.emit(TestEventPayload::RunFinished { result: run_result });
        drop(sink);
        let coverage = executor.coverage_fragments(&coverage.counts());
        let exceptions = executor.take_exceptions();
        Ok(CoreTestRun {
            plan,
            results,
            events,
            coverage,
            durations,
            exceptions,
        })
    }
}

pub(super) fn lifecycle_case(
    run_id: &runmat_test::identity::RunId,
    fixtures: &[&runmat_test::descriptor::FixtureDescriptor],
    test: &runmat_test::descriptor::TestDescriptor,
    class: Option<&FixtureScopeKey>,
    attempt: u32,
) -> LifecycleCase {
    let scope = |fixture: &runmat_test::descriptor::FixtureDescriptor| {
        if let Some(class) = class {
            if fixture.scope == FixtureScope::Class {
                return class.clone();
            }
        }
        FixtureScopeKey {
            scope: fixture.scope,
            identity: if class.is_some() && fixture.scope == FixtureScope::Test {
                test.id.as_str()
            } else {
                fixture.id.as_str()
            }
            .to_owned(),
        }
    };
    LifecycleCase {
        context: TestExecutionContext {
            run_id: run_id.clone(),
            test_id: test.id.clone(),
            attempt,
            random_seed: 0,
        },
        setups: fixtures
            .iter()
            .filter_map(|fixture| {
                Some(LifecycleStep {
                    scope: scope(fixture),
                    procedure: fixture.setup.clone()?,
                })
            })
            .collect(),
        body: test.procedure.clone(),
        declared_teardowns: fixtures
            .iter()
            .filter_map(|fixture| {
                Some(LifecycleStep {
                    scope: scope(fixture),
                    procedure: fixture.teardown.clone()?,
                })
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use runmat_test::descriptor::TestSelector;
    use runmat_test::discovery::{FrozenTestRunSnapshot, SavedRunSource};
    use runmat_test::result::TerminalDisposition;

    use super::TestSelection;
    use crate::RunMatSession;

    fn digest(value: &str) -> String {
        runmat_execution::Digest::sha256(value).to_string()
    }

    fn snapshot(path: &str, content: &str) -> FrozenTestRunSnapshot {
        FrozenTestRunSnapshot::freeze(
            digest("graph"),
            "sha256:base-sources",
            crate::program_environment(crate::CompatMode::Matlab),
            digest("config"),
            vec![SavedRunSource {
                owner_identity: "path:workspace".into(),
                relative_path: path.into(),
                content: content.into(),
            }],
            Vec::new(),
        )
        .unwrap()
    }

    #[test]
    fn function_test_executes_exact_discovered_procedure_without_workspace_publication() {
        let mut session = RunMatSession::with_options(false, false).unwrap();
        let before = session.workspace_snapshot().unwrap();
        let mut reported = Vec::new();
        let run = futures::executor::block_on(session.run_test_snapshot_with_case_reporter(
            &snapshot(
                "tests/arithmeticTest.m",
                "function tests = arithmeticTest()\n tests = functiontests(localfunctions);\nend\nfunction testAddition(testCase)\n testCase.verifyEqual(1 + 1, 2);\nend\n",
            ),
            TestSelection::Filter(&TestSelector::default()),
            Some(&mut |result| reported.push((result.test_id.clone(), result.state))),
            false,
            false,
            None,
            None,
        ))
        .unwrap();

        assert_eq!(run.results.len(), 1, "{run:#?}");
        assert_eq!(
            reported,
            [(run.results[0].test_id.clone(), run.results[0].state)]
        );
        assert_eq!(
            run.results[0].state.disposition,
            TerminalDisposition::Passed,
            "{run:#?}"
        );
        let after = session.workspace_snapshot().unwrap();
        assert_eq!(after.version, before.version);
        assert_eq!(
            after
                .values
                .iter()
                .map(|entry| entry.name.as_str())
                .collect::<Vec<_>>(),
            before
                .values
                .iter()
                .map(|entry| entry.name.as_str())
                .collect::<Vec<_>>()
        );
        assert!(run.events.iter().any(|event| matches!(
            event.payload,
            runmat_test::event::TestEventPayload::RunFinished { .. }
        )));
    }

    #[test]
    fn function_test_qualifications_produce_distinct_pass_and_fail_results() {
        let mut session = RunMatSession::with_options(false, false).unwrap();
        let run = futures::executor::block_on(session.run_test_snapshot(
            &snapshot(
                "sampleTest.m",
                "function tests = sampleTest()\n    tests = functiontests(localfunctions);\nend\n\nfunction testPass(testCase)\n    testCase.verifyEqual(2 + 2, 4);\nend\n\nfunction testFail(testCase)\n    testCase.verifyEqual(2 + 2, 5);\nend\n",
            ),
            &TestSelector::default(),
        ))
        .unwrap();

        assert_eq!(run.results.len(), 2, "{run:#?}");
        // Plan order is by stable opaque test identity, not source order.
        let result_for = |case_name| {
            run.results
                .iter()
                .find(|result| {
                    result
                        .report_identity
                        .as_ref()
                        .is_some_and(|identity| identity.case_name == case_name)
                })
                .unwrap_or_else(|| panic!("missing result for {case_name}: {run:#?}"))
        };
        let passed = result_for("testPass");
        let failed = result_for("testFail");
        assert_eq!(
            passed.state.disposition,
            TerminalDisposition::Passed,
            "{run:#?}"
        );
        assert_eq!(
            failed.state.disposition,
            TerminalDisposition::Failed,
            "{run:#?}"
        );
        assert!(failed.state.failed);
        assert!(!failed.attempts[0].diagnostics.is_empty());
        #[cfg(not(target_arch = "wasm32"))]
        for result in [passed, failed] {
            assert!(run
                .observed_duration(&result.test_id)
                .is_some_and(|duration| !duration.is_zero()));
        }
    }

    #[test]
    fn script_section_uses_the_frozen_span_and_reports_failure() {
        let mut session = RunMatSession::with_options(false, false).unwrap();
        let run = futures::executor::block_on(session.run_test_snapshot(
            &snapshot(
                "tests/sectionsTest.m",
                "%% passing section\nassert(sectionValue(2) == 6)\n%% failing section\nassert(sectionValue(2) == 7)\nfunction value = sectionValue(x)\nvalue = x * 3;\nend\n",
            ),
            &TestSelector {
                names: vec!["failing".into()],
                ..TestSelector::default()
            },
        ))
        .unwrap();

        assert_eq!(run.results.len(), 1, "{run:#?}");
        assert!(run.results[0].state.failed);
        assert_eq!(
            run.results[0].state.disposition,
            TerminalDisposition::Failed
        );
        assert_eq!(run.results[0].attempts[0].diagnostics.len(), 1);
    }

    #[test]
    fn captured_section_and_helper_use_worker_project_origin() {
        let worker = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(worker.path().join("src")).unwrap();
        std::fs::write(
            worker.path().join("runmat.toml"),
            "[package]\nname = \"captured-test\"\n[sources]\nroots = [\"src\"]\n",
        )
        .unwrap();
        std::fs::write(
            worker.path().join("src/ordinary.m"),
            "function y = ordinary(x)\ny = x;\nend\n",
        )
        .unwrap();
        let handoff = runmat_package::FrozenProjectHandoff::new(
            runmat_package::build_frozen_project(
                &worker.path().join("runmat.toml"),
                BTreeSet::new(),
            )
            .unwrap(),
        );
        let revision = handoff.revision();
        let snapshot = FrozenTestRunSnapshot::freeze(
            revision.graph_digest.to_string(),
            revision.source_revision.to_string(),
            crate::program_environment(crate::CompatMode::Matlab),
            digest("captured-tests"),
            vec![
                SavedRunSource {
                    owner_identity: "path:workspace".into(),
                    relative_path: "tests/helper.m".into(),
                    content: "function y = helper(x)\ny = x + 1;\nend\n".into(),
                },
                SavedRunSource {
                    owner_identity: "path:workspace".into(),
                    relative_path: "tests/sectionTest.m".into(),
                    content: "%% selected\nassert(localHelper(2) == 4)\nfunction y = localHelper(x)\ny = helper(x) + 1;\nend\n".into(),
                },
            ],
            Vec::new(),
        )
        .unwrap();
        // Neither test source exists in the worker filesystem. The installed
        // project supplies only the worker-local path origin and dependencies.
        let mut session = RunMatSession::with_options(false, false).unwrap();
        futures::executor::block_on(session.install_project_handoff(handoff)).unwrap();
        let run = futures::executor::block_on(
            session.run_test_snapshot(&snapshot, &TestSelector::default()),
        )
        .unwrap();
        assert_eq!(run.results.len(), 1, "{run:#?}");
        assert_eq!(
            run.results[0].state.disposition,
            TerminalDisposition::Passed,
            "{run:#?}"
        );
    }
}

use runmat_execution::cancellation::CancellationToken;
use std::collections::BTreeMap;

use runmat_test::descriptor::{FixtureScope, ProcedureKind, SourceDescriptor, TestDescriptor};
use runmat_test::discovery::FrozenTestRunSnapshot;
use runmat_test::event::{RedactionPolicy, SequencedEventSink, TestEvent};
use runmat_test::executor::ExecutionFault;
use runmat_test::identity::{FixtureGroupId, TestId};
use runmat_test::lifecycle::{CancellationProbe, FixtureScopeKey, LifecycleEngine};
use runmat_test::plan::{validate_plan, FixtureGroupPlan, SuitePlan, TestPlan};
use runmat_test::result::{
    AttemptResult, ObservedTestAssignment, ObservedTestDuration, ParallelTestAssignment,
    PortableTestException, SettledParallelAssignment, TestEvidenceOptions,
};
use runmat_test::TestDomainError;

use crate::{InvocationControl, RunMatSession};

use super::case_observations::{capture_exception, CaseTiming};
use super::executor::CoreTestExecutor;
use super::run::lifecycle_case;
use super::source_catalog::TestSourceCatalog;

#[derive(Clone, Debug)]
pub struct CoreTestAttempt {
    pub result: AttemptResult,
    pub events: Vec<TestEvent>,
    pub coverage: Vec<runmat_test::coverage::CoverageFragment>,
}

pub use runmat_test::result::ClassGroupExecution as CoreTestClassGroup;

struct PlannedSelection<'a> {
    plan: &'a TestPlan,
    group: &'a FixtureGroupPlan,
    tests: &'a [&'a TestDescriptor],
    class_source: Option<SourceDescriptor>,
    attempt: u32,
}

struct MeasuredTestGroup {
    group: CoreTestClassGroup,
    durations: Vec<ObservedTestDuration>,
    exceptions: Vec<PortableTestException>,
}

struct AttemptCancellation(CancellationToken);

impl CancellationProbe for AttemptCancellation {
    fn is_cancelled(&self) -> bool {
        self.0.is_cancelled()
    }
}

impl RunMatSession {
    /// Execute one exact case from a prevalidated immutable plan. Coordination,
    /// retries, timeouts, and worker ownership remain outside Core.
    /// A class fixture that spans several cases requires one class-owned run.
    pub async fn execute_planned_test(
        &mut self,
        snapshot: &FrozenTestRunSnapshot,
        plan: &TestPlan,
        test_id: &TestId,
        attempt: u32,
        cancellation: CancellationToken,
    ) -> Result<CoreTestAttempt, TestDomainError> {
        let details = self
            .execute_planned_test_details(snapshot, plan, test_id, attempt, cancellation, None)
            .await?
            .group;
        Ok(CoreTestAttempt {
            result: details
                .results
                .into_iter()
                .next()
                .expect("validated one attempt"),
            events: details.events,
            coverage: details.coverage,
        })
    }

    async fn execute_planned_test_details(
        &mut self,
        snapshot: &FrozenTestRunSnapshot,
        plan: &TestPlan,
        test_id: &TestId,
        attempt: u32,
        cancellation: CancellationToken,
        evidence: Option<TestEvidenceOptions>,
    ) -> Result<MeasuredTestGroup, TestDomainError> {
        validate_attempt(snapshot, plan, attempt)?;
        let (suite, group, test) = plan
            .suites
            .iter()
            .find_map(|suite| {
                suite.fixture_groups.iter().find_map(|group| {
                    group
                        .tests
                        .iter()
                        .find(|test| test.id == *test_id)
                        .map(|test| (suite, group, test))
                })
            })
            .ok_or_else(|| TestDomainError::InvalidField {
                field: "test_id",
                reason: format!("test '{}' is not present in the plan", test_id.as_str()),
            })?;
        group.require_executable_fixtures()?;
        let tests = [test];
        let class_source = if test.procedure.kind == ProcedureKind::Method {
            if group.requires_class_owned_attempt() {
                return Err(invalid_class(
                    "a class fixture spanning multiple methods requires one class-owned execution",
                ));
            }
            Some(self.planned_class_source(snapshot, suite, group, &tests)?)
        } else {
            None
        };
        self.execute_planned_selection(
            snapshot,
            PlannedSelection {
                plan,
                group,
                tests: &tests,
                class_source,
                attempt,
            },
            cancellation,
            evidence,
        )
        .await
    }

    /// Internal portable executor for a worker that owns a whole class
    /// assignment. The current per-test native/Web/distributed protocols
    /// do not call this entry. A group retry is one fresh activation with
    /// a new shared attempt ordinal, never a replay of a partial result.
    #[doc(hidden)]
    pub async fn execute_planned_test_class(
        &mut self,
        snapshot: &FrozenTestRunSnapshot,
        plan: &TestPlan,
        group_id: &FixtureGroupId,
        attempt: u32,
        cancellation: CancellationToken,
    ) -> Result<CoreTestClassGroup, TestDomainError> {
        let details = self
            .execute_planned_test_class_details(
                snapshot,
                plan,
                group_id,
                attempt,
                cancellation,
                None,
            )
            .await?;
        Ok(details.group)
    }

    async fn execute_planned_test_class_details(
        &mut self,
        snapshot: &FrozenTestRunSnapshot,
        plan: &TestPlan,
        group_id: &FixtureGroupId,
        attempt: u32,
        cancellation: CancellationToken,
        evidence: Option<TestEvidenceOptions>,
    ) -> Result<MeasuredTestGroup, TestDomainError> {
        validate_attempt(snapshot, plan, attempt)?;
        validate_plan(plan)?;
        let (suite, group) = plan
            .suites
            .iter()
            .find_map(|suite| {
                suite
                    .fixture_groups
                    .iter()
                    .find(|group| group.id == *group_id)
                    .map(|group| (suite, group))
            })
            .ok_or_else(|| {
                invalid_class("the assigned class fixture group is not in the selected plan")
            })?;
        if !group.requires_class_owned_attempt()
            || group
                .tests
                .iter()
                .any(|test| test.procedure.kind != ProcedureKind::Method)
        {
            return Err(invalid_class(
                "only multiple methods with one declared class fixture are class-owned work",
            ));
        }
        if group.tests.len()
            > runmat_test::protocol::ProtocolLimits::default().max_tests_per_plan as usize
        {
            return Err(invalid_class(
                "the selected class exceeds the test plan limit",
            ));
        }
        let tests = group.tests.iter().collect::<Vec<_>>();
        let class_source = Some(self.planned_class_source(snapshot, suite, group, &tests)?);
        self.execute_planned_selection(
            snapshot,
            PlannedSelection {
                plan,
                group,
                tests: &tests,
                class_source,
                attempt,
            },
            cancellation,
            evidence,
        )
        .await
    }

    /// Native process assignment selected by the authenticated suite host.
    #[doc(hidden)]
    pub async fn execute_observed_test_assignment(
        &mut self,
        snapshot: &FrozenTestRunSnapshot,
        plan: &TestPlan,
        assignment: &ParallelTestAssignment,
        cancellation: CancellationToken,
        options: TestEvidenceOptions,
    ) -> Result<ObservedTestAssignment, TestDomainError> {
        options.validate().map_err(invalid_observation)?;
        validate_plan(plan)?;
        assignment.validate(plan).map_err(invalid_observation)?;
        let selected = match assignment {
            ParallelTestAssignment::Case(id) => {
                self.execute_planned_test_details(
                    snapshot,
                    plan,
                    id,
                    1,
                    cancellation,
                    Some(options),
                )
                .await?
            }
            ParallelTestAssignment::Class(group) => {
                self.execute_planned_test_class_details(
                    snapshot,
                    plan,
                    group,
                    1,
                    cancellation,
                    Some(options),
                )
                .await?
            }
        };
        let settlement = match assignment {
            ParallelTestAssignment::Case(_) => {
                let group = selected.group;
                SettledParallelAssignment::Case {
                    result: group.results.into_iter().next().expect("selected one case"),
                    events: group.events,
                    coverage: group.coverage,
                }
            }
            ParallelTestAssignment::Class(_) => SettledParallelAssignment::Class(selected.group),
        };
        let receipt = ObservedTestAssignment {
            settlement,
            durations: selected.durations,
            exceptions: selected.exceptions,
        };
        receipt
            .validate(snapshot, plan, assignment, options)
            .map_err(|message| invalid_observation(&message))?;
        Ok(receipt)
    }

    /// Execute the same observed group as the ordinary native worker, while
    /// its admitted authored lifecycle override is suspended at its explicit
    /// superclass call. The hook cannot select a case or create a new worker.
    /// No receipt is published if the selected callback fails after delegation.
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub async fn execute_observed_test_assignment_with_hook(
        &mut self,
        snapshot: &FrozenTestRunSnapshot,
        plan: &TestPlan,
        assignment: &ParallelTestAssignment,
        cancellation: CancellationToken,
        options: TestEvidenceOptions,
        hook: runmat_runtime::testing::SelectedWorkerSuiteHook,
        project_settlement: impl FnOnce(&ObservedTestAssignment) -> runmat_runtime::BuiltinResult<()>,
    ) -> runmat_runtime::BuiltinResult<ObservedTestAssignment> {
        let runtime = self.runtime_context().clone();
        let cancelled = || {
            runmat_runtime::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(None)
        };
        if cancellation.is_cancelled() || runtime.is_cancelled() {
            return Err(cancelled());
        }
        // Fail before polling user code if the selected case or class group
        // cannot be executed by this same scheduler.
        options
            .validate()
            .and_then(|()| assignment.validate(plan))
            .map_err(|message| {
                super::runtime_adapter::domain_error(invalid_observation(message))
            })?;
        validate_plan(plan).map_err(super::runtime_adapter::domain_error)?;
        let mut receipt = None;
        let receipt_slot = &mut receipt;
        let driver_cancellation = cancellation.clone();
        hook.drive(&runtime, &plan.run_id, assignment, || async move {
            let observed = self
                .execute_observed_test_assignment(
                    snapshot,
                    plan,
                    assignment,
                    driver_cancellation,
                    options,
                )
                .await
                .map_err(super::runtime_adapter::domain_error)?;
            // The same live PluginData gets its settlement before the exact
            // authored override resumes. A result receipt is still private.
            project_settlement(&observed)?;
            *receipt_slot = Some(observed);
            Ok(())
        })
        .await?;
        if cancellation.is_cancelled() || runtime.is_cancelled() {
            return Err(cancelled());
        }
        receipt.ok_or_else(|| {
            runmat_runtime::build_runtime_error("the selected test group did not settle")
                .with_identifier("RunMat:Testing:ParallelSuite")
                .build()
        })
    }

    fn planned_class_source(
        &self,
        snapshot: &FrozenTestRunSnapshot,
        suite: &SuitePlan,
        group: &FixtureGroupPlan,
        tests: &[&TestDescriptor],
    ) -> Result<SourceDescriptor, TestDomainError> {
        group.require_executable_fixtures()?;
        // An installed plan selects cases, not constructor authority. Match
        // every case and fixture to the frozen discovery before construction.
        let selected = self
            .discover_tests(snapshot)?
            .suites
            .into_iter()
            .find(|candidate| candidate.id == suite.id && candidate.fixture_group_id == group.id)
            .ok_or_else(|| invalid_class("the assigned class is absent from frozen discovery"))?;
        let indexed = selected
            .tests
            .iter()
            .map(|test| (test.local_suite_selection(), test))
            .collect::<BTreeMap<_, _>>();
        let mut occurrences = BTreeMap::<_, BTreeMap<_, _>>::new();
        for planned in &group.tests {
            occurrences
                .entry(planned.local_suite_selection())
                .or_default()
                .insert(&planned.id, planned);
        }
        let exact = occurrences.into_iter().all(|(identity, planned)| {
            let Some(original) = indexed.get(&identity).copied() else {
                return false;
            };
            (0..planned.len()).all(|ordinal| {
                let mut expected = (*original).clone();
                expected.id = super::run::portable_occurrence(original, ordinal);
                planned.get(&expected.id).copied() == Some(&expected)
            })
        });
        if selected.fixtures != group.fixtures
            || !exact
            || tests
                .iter()
                .any(|requested| !group.tests.contains(requested))
        {
            return Err(invalid_class(
                "the selected class test or fixture declarations differ from frozen discovery",
            ));
        }
        Ok(selected.source)
    }

    async fn execute_planned_selection(
        &mut self,
        snapshot: &FrozenTestRunSnapshot,
        selection: PlannedSelection<'_>,
        cancellation: CancellationToken,
        evidence: Option<TestEvidenceOptions>,
    ) -> Result<MeasuredTestGroup, TestDomainError> {
        let PlannedSelection {
            plan,
            group,
            tests,
            class_source,
            attempt,
        } = selection;
        self.configure_test_snapshot(snapshot)?;
        let _admission = self.admit_execution(Some(&cancellation));
        let worker_artifacts = evidence
            .is_some()
            .then(|| {
                runmat_runtime::testing::WorkerTestArtifactBoundary::install(self.runtime_context())
            })
            .transpose()
            .map_err(|error| invalid_observation(error.message()))?;
        let parameters = tests
            .iter()
            .map(|test| (test.id.clone(), test.parameters.clone()))
            .collect::<BTreeMap<_, _>>();
        let catalog = TestSourceCatalog::from_snapshot(snapshot);
        let control = InvocationControl::default().with_cancellation(cancellation.clone());
        let coverage = runmat_runtime::coverage::CoverageSession::start(self.runtime_context());
        let mut timing = evidence.map(|_| CaseTiming::new(self.runtime_context()));
        let mut executor = CoreTestExecutor::new(self, catalog, parameters, control);
        if let Some(artifacts) = &worker_artifacts {
            executor.bind_local_artifacts(artifacts.artifacts().clone());
        }
        if evidence.is_some_and(|options| options.diagnostic_records) {
            executor.retain_exceptions();
        }
        if evidence.is_some_and(|options| options.passing_diagnostics) {
            executor.enable_passing_diagnostics();
        }
        let lifecycle = LifecycleEngine::new(RedactionPolicy::new(
            Vec::<String>::new(),
            runmat_test::protocol::ProtocolLimits::default().max_output_bytes_per_attempt as usize,
        ));
        let class_scope = FixtureScopeKey {
            scope: FixtureScope::Class,
            identity: group.id.as_str().to_owned(),
        };
        let mut fixtures = group.fixtures.iter().collect::<Vec<_>>();
        let mut admission = if class_source.is_some() && cancellation.is_cancelled() {
            Err(ExecutionFault::Cancelled(
                "cancelled before class construction".into(),
            ))
        } else {
            executor
                .prepare_class_case(class_source.as_ref(), &class_scope)
                .await
                .map_err(|failure| failure.fault)
        };
        if class_source.is_some() && admission.is_ok() {
            admission = executor
                .order_class_fixtures(&mut fixtures)
                .map_err(|failure| failure.fault);
        }
        let cases = tests
            .iter()
            .map(|test| {
                lifecycle_case(
                    &plan.run_id,
                    &fixtures,
                    test,
                    class_source.is_some().then_some(&class_scope),
                    attempt,
                )
            })
            .collect::<Vec<_>>();
        let mut events = Vec::new();
        let mut sink = SequencedEventSink::new(plan.run_id.clone(), &mut events);
        let cancellation = AttemptCancellation(cancellation);
        let mut observe = |context: &runmat_test::context::TestExecutionContext, entering| {
            if let Some(timing) = timing.as_mut() {
                timing.observe(context, entering);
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
                    admission,
                    observe,
                )
                .await
        } else {
            debug_assert!(admission.is_ok());
            observe(&cases[0].context, true);
            let outcome = lifecycle
                .execute(&cases[0], &mut executor, &cancellation, &mut sink)
                .await;
            observe(&cases[0].context, false);
            Ok(vec![outcome])
        };
        executor.retire_class_case();
        drop(sink);
        let results = outcomes?
            .into_iter()
            .map(|outcome| outcome.attempt)
            .collect::<Vec<_>>();
        if results.len() != tests.len()
            || results
                .iter()
                .zip(tests)
                .any(|(result, test)| result.test_id != test.id || result.attempt != attempt)
        {
            return Err(invalid_class(
                "lifecycle results differ from the ordered selected attempts",
            ));
        }
        let coverage = executor.coverage_fragments(&coverage.counts());
        if let Some(artifacts) = &worker_artifacts {
            artifacts
                .ensure_no_artifacts_requested()
                .map_err(invalid_observation)?;
        }
        let exceptions = executor
            .take_exceptions()
            .into_iter()
            .map(|(sequence, original)| {
                capture_exception(sequence, original, snapshot)
                    .map_err(|message| invalid_observation(&message))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(MeasuredTestGroup {
            group: CoreTestClassGroup {
                run_id: plan.run_id.clone(),
                group_id: group.id.clone(),
                attempt,
                results,
                events,
                coverage,
            },
            durations: timing.map_or_else(Vec::new, CaseTiming::into_wire),
            exceptions,
        })
    }
}

fn invalid_observation(reason: &str) -> TestDomainError {
    TestDomainError::InvalidField {
        field: "test evidence",
        reason: reason.into(),
    }
}

fn validate_attempt(
    snapshot: &FrozenTestRunSnapshot,
    plan: &TestPlan,
    attempt: u32,
) -> Result<(), TestDomainError> {
    if snapshot.program_revision != plan.program_revision {
        return Err(TestDomainError::InvalidField {
            field: "plan.program_revision",
            reason: "test plan and frozen source snapshot revisions differ".into(),
        });
    }
    if attempt == 0 {
        return Err(TestDomainError::InvalidField {
            field: "attempt",
            reason: "attempt numbers start at one".into(),
        });
    }
    Ok(())
}

fn invalid_class(reason: &str) -> TestDomainError {
    TestDomainError::InvalidField {
        field: "fixtures.class",
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use runmat_execution::cancellation::CancellationSource;
    use runmat_execution::CancellationReason;
    use runmat_test::descriptor::TestSelector;
    use runmat_test::discovery::SavedRunSource;
    use runmat_test::event::TestEventPayload;
    use runmat_test::result::TerminalDisposition;

    use super::*;

    #[test]
    fn portable_class_attempt_uses_both_exact_fixture_declarations() {
        let sources = [
            (
                "PortableRoot.m",
                r#"classdef PortableRoot < matlab.unittest.TestCase
  properties
    State = 0
  end
  methods
    function obj = PortableRoot()
      global frozenCtorOrder
      assert(nargin == 0);
      assert(frozenCtorOrder == 123);
      frozenCtorOrder = 1234;
      assert(obj.State == 0);
      obj.State = 2;
    end
  end
end"#,
            ),
            (
                "PortableReturn.m",
                r#"classdef PortableReturn < PortableRoot
  methods
    function obj = PortableReturn()
      global frozenCtorOrder
      assert(nargin == 0);
      assert(frozenCtorOrder == 12);
      frozenCtorOrder = 123;
      return
    end
  end
end"#,
            ),
            (
                "PortableBase.m",
                r#"classdef PortableBase < PortableReturn
  methods
    function obj = PortableBase(seed)
      global frozenCtorOrder
      assert(nargin == 1);
      frozenCtorOrder = frozenCtorOrder * 10 + 2;
      if seed == 7
        assert(frozenCtorOrder == 12);
        if frozenCtorOrder == 12 && obj.State == 2
          assert(frozenCtorOrder == 1234);
        else
          error('Fixture:MissingSuperclassInitialization','conditional first use missed initialization');
        end
      end
      obj.State = seed;
    end
  end
  methods(TestClassSetup)
    function prepareBase(testCase)
      assert(testCase.State == 7);
      testCase.State = 10;
    end
  end
  methods(TestClassTeardown)
    function finishBase(testCase)
      assert(testCase.State == 30);
      disp('portable-base-finish');
    end
  end
end"#,
            ),
            (
                "PortableMiddle.m",
                "classdef PortableMiddle < PortableBase\nend",
            ),
            (
                "PortableFirst.m",
                r#"classdef PortableFirst < PortableMiddle
  methods
    function obj = PortableFirst()
      global frozenCtorOrder
      frozenCtorOrder = 1;
      seed = 7;
      obj@PortableMiddle(seed);
      assert(frozenCtorOrder == 1234);
      assert(obj.State == 7);
    end
  end
end"#,
            ),
            (
                "PortableDerived.m",
                r#"classdef PortableDerived < PortableFirst
  methods(TestClassSetup)
    function prepare(testCase)
      assert(testCase.State == 10);
      testCase.State = 20;
      disp('portable-class-setup');
    end
  end
  methods(Test)
    function testFirst(testCase)
      assert(testCase.State == 20);
      testCase.State = 100;
    end
    function testSecond(testCase)
      assert(testCase.State == 20);
    end
  end
  methods(TestClassTeardown)
    function finish(testCase)
      assert(testCase.State == 20);
      testCase.State = 30;
    end
  end
end"#,
            ),
        ];
        let digest = |input| runmat_execution::Digest::sha256(input).to_string();
        let snapshot = FrozenTestRunSnapshot::freeze(
            digest("graph"),
            "sha256:portable-fixtures",
            crate::program_environment(crate::CompatMode::Matlab),
            digest("config"),
            sources
                .into_iter()
                .map(|(relative_path, text)| SavedRunSource {
                    owner_identity: "path:workspace".into(),
                    relative_path: relative_path.into(),
                    content: text.into(),
                })
                .collect::<Vec<_>>(),
            Vec::new(),
        )
        .unwrap();
        let mut session = RunMatSession::with_options(false, false).unwrap();
        let mut all = session
            .prepare_tests(&snapshot, &TestSelector::default())
            .unwrap();
        let suite = &all.plan.suites[0];
        let group = &suite.fixture_groups[0];
        let cases: Vec<_> = group.tests.iter().collect();
        let mut wrong_span = session
            .planned_class_source(&snapshot, suite, group, &cases)
            .expect("class declaration from frozen discovery");
        let class = runmat_types::ClassIdentity::new(&wrong_span.semantic_path).unwrap();
        wrong_span.span.end_byte -= 1;
        let source = TestSourceCatalog::from_snapshot(&snapshot)
            .executable_source(&wrong_span)
            .unwrap();
        let refused = futures::executor::block_on(session.compile_test_class_executable_unit(
            source,
            &wrong_span,
            &snapshot,
            &class,
        ))
        .expect_err("matching class name and bytes cannot replace the exact frozen declaration");
        assert!(
            refused
                .to_string()
                .contains("selected source does not define the registered class constructor"),
            "{refused}"
        );
        let group = &mut all.plan.suites[0].fixture_groups[0];
        group
            .tests
            .sort_by(|left, right| left.display_name.cmp(&right.display_name));
        let group_id = group.id.clone();
        let id = all
            .plan
            .tests()
            .next()
            .expect("selected class methods")
            .id
            .clone();
        let cancellation = CancellationSource::new();
        let denied = futures::executor::block_on(session.execute_planned_test(
            &snapshot,
            &all.plan,
            &id,
            1,
            cancellation.token(),
        ))
        .expect_err("a one-attempt worker cannot replay a shared class activation");
        assert!(matches!(
            denied,
            TestDomainError::InvalidField {
                field: "fixtures.class",
                ..
            }
        ));

        let grouped = futures::executor::block_on(session.execute_planned_test_class(
            &snapshot,
            &all.plan,
            &group_id,
            2,
            cancellation.token(),
        ))
        .expect("settle one portable class activation");
        grouped.check_selection(&all.plan, &group_id, 2).unwrap();
        assert!(grouped.check_selection(&all.plan, &group_id, 3).is_err());
        let mut reversed = grouped.clone();
        reversed.results.reverse();
        assert!(reversed.check_selection(&all.plan, &group_id, 2).is_err());
        assert_eq!(grouped.run_id, all.plan.run_id);
        assert_eq!(grouped.group_id, group_id);
        assert_eq!(grouped.attempt, 2);
        assert_eq!(grouped.results.len(), 2);
        for (actual, planned) in grouped.results.iter().zip(all.plan.tests()) {
            assert_eq!(actual.test_id, planned.id);
            assert_eq!(actual.attempt, 2);
            assert!(actual.state.is_success(), "{:?}", actual.diagnostics);
        }
        for marker in ["portable-class-setup", "portable-base-finish"] {
            assert_eq!(
                grouped
                    .results
                    .iter()
                    .map(|result| result.output.matches(marker).count())
                    .sum::<usize>(),
                1
            );
        }
        let retired = CancellationSource::new();
        retired.cancel(CancellationReason::User);
        let cancelled = futures::executor::block_on(session.execute_planned_test_class(
            &snapshot,
            &all.plan,
            &group_id,
            3,
            retired.token(),
        ))
        .expect("settle an already cancelled class assignment without running it");
        cancelled.check_selection(&all.plan, &group_id, 3).unwrap();
        assert_eq!(cancelled.results.len(), 2);
        assert!(cancelled.results.iter().all(|result| {
            result.attempt == 3 && result.state.disposition == TerminalDisposition::Cancelled
        }));
        assert!(!cancelled
            .events
            .iter()
            .any(|event| matches!(event.payload, TestEventPayload::PhaseStarted { .. })));

        let selected = session
            .prepare_tests(
                &snapshot,
                &TestSelector {
                    names: vec!["PortableDerived/testFirst".into()],
                    ..Default::default()
                },
            )
            .unwrap();
        let case = selected
            .plan
            .tests()
            .next()
            .expect("selected one class method");
        let mut falsified = selected.plan.clone();
        falsified.suites[0].fixture_groups[0]
            .fixtures
            .pop()
            .expect("frozen fixture");
        let denied = futures::executor::block_on(session.execute_planned_test(
            &snapshot,
            &falsified,
            &case.id,
            3,
            cancellation.token(),
        ))
        .expect_err("a valid topology is not an alternate fixture graph");
        assert!(matches!(
            denied,
            TestDomainError::InvalidField {
                field: "fixtures.class",
                ..
            }
        ));
        let result = futures::executor::block_on(session.execute_planned_test(
            &snapshot,
            &selected.plan,
            &case.id,
            3,
            cancellation.token(),
        ))
        .unwrap();
        assert!(
            result.result.state.is_success(),
            "{:?}",
            result.result.diagnostics
        );
        assert_eq!(result.result.attempt, 3);
        assert_eq!(
            result.result.output.matches("portable-base-finish").count(),
            1
        );
    }
}

use runmat_execution::cancellation::CancellationToken;
use std::collections::BTreeMap;

use runmat_test::descriptor::{FixtureScope, ProcedureKind};
use runmat_test::discovery::FrozenTestRunSnapshot;
use runmat_test::event::{RedactionPolicy, SequencedEventSink, TestEvent};
use runmat_test::identity::TestId;
use runmat_test::lifecycle::{CancellationProbe, FixtureScopeKey, LifecycleEngine};
use runmat_test::plan::TestPlan;
use runmat_test::result::AttemptResult;
use runmat_test::TestDomainError;

use crate::{InvocationControl, RunMatSession};

use super::executor::CoreTestExecutor;
use super::run::lifecycle_case;
use super::source_catalog::TestSourceCatalog;

#[derive(Clone, Debug)]
pub struct CoreTestAttempt {
    pub result: AttemptResult,
    pub events: Vec<TestEvent>,
    pub coverage: Vec<runmat_test::coverage::CoverageFragment>,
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
        let class_source = if test.procedure.kind == ProcedureKind::Method {
            if group.tests.len() > 1
                && group.fixtures.iter().any(|fixture| {
                    fixture.scope == FixtureScope::Class
                        && (fixture.setup.is_some() || fixture.teardown.is_some())
                })
            {
                return Err(TestDomainError::InvalidField {
                    field: "fixtures.class",
                    reason: "a class fixture spanning multiple methods requires one class-owned execution".into(),
                });
            }
            // Per-attempt transport carries a test ID, not constructor
            // authority. Recover it from this exact frozen discovery and
            // compare the selected procedures before acquiring any receiver.
            let discover = self.discover_tests(snapshot)?;
            let selected = discover.suites.into_iter().find(|candidate| {
                candidate.id == suite.id && candidate.fixture_group_id == group.id
                    && candidate.tests.iter().any(|candidate| candidate == test)
                    && candidate.fixtures == group.fixtures
            }).ok_or_else(|| TestDomainError::InvalidField {
                field: "fixtures.class",
                reason: "the selected class test or fixture declarations differ from frozen discovery".into(),
            })?;
            Some(selected.source)
        } else {
            None
        };
        self.configure_test_snapshot(snapshot)?;
        let _admission = self.admit_execution(Some(&cancellation));
        let parameters = plan
            .tests()
            .map(|test| (test.id.clone(), test.parameters.clone()))
            .collect::<BTreeMap<_, _>>();
        let catalog = TestSourceCatalog::from_snapshot(snapshot);
        let control = InvocationControl::default().with_cancellation(cancellation.clone());
        let coverage = runmat_runtime::coverage::CoverageSession::start(self.runtime_context());
        let mut executor = CoreTestExecutor::new(self, catalog, parameters, control);
        let lifecycle = LifecycleEngine::new(RedactionPolicy::new(
            Vec::<String>::new(),
            runmat_test::protocol::ProtocolLimits::default().max_output_bytes_per_attempt as usize,
        ));
        let class_scope = FixtureScopeKey {
            scope: FixtureScope::Class,
            identity: group.id.as_str().to_owned(),
        };
        let mut fixtures = group.fixtures.iter().collect::<Vec<_>>();
        let mut admission = executor
            .prepare_class_case(class_source.as_ref(), &class_scope)
            .await;
        if class_source.is_some() && admission.is_ok() {
            admission = executor.order_class_fixtures(&mut fixtures);
        }
        let case = lifecycle_case(
            &plan.run_id,
            &fixtures,
            test,
            class_source.is_some().then_some(&class_scope),
            attempt,
        );
        let mut events = Vec::new();
        let mut sink = SequencedEventSink::new(plan.run_id.clone(), &mut events);
        let cancellation = AttemptCancellation(cancellation);
        let outcome = if class_source.is_some() {
            lifecycle
                .execute_admitted_class_group(
                    &[case],
                    &mut executor,
                    &cancellation,
                    &mut sink,
                    &class_scope,
                    admission.map_err(|failure| failure.fault),
                    |_, _| {},
                )
                .await?
                .pop()
                .expect("selected single-class attempt")
        } else {
            debug_assert!(admission.is_ok());
            lifecycle
                .execute(&case, &mut executor, &cancellation, &mut sink)
                .await
        };
        executor.retire_class_case();
        drop(sink);
        let coverage = executor.coverage_fragments(&coverage.counts());
        Ok(CoreTestAttempt {
            result: outcome.attempt,
            events,
            coverage,
        })
    }
}

#[cfg(test)]
mod tests {
    use runmat_execution::cancellation::CancellationSource;
    use runmat_test::descriptor::TestSelector;
    use runmat_test::discovery::SavedRunSource;

    use super::*;

    #[test]
    fn portable_class_attempt_uses_both_exact_fixture_declarations() {
        let sources = [
            (
                "PortableBase.m",
                r#"classdef PortableBase < matlab.unittest.TestCase
  properties
    State = 0
  end
  methods(TestClassSetup)
    function prepare(testCase)
      assert(testCase.State == 0);
      testCase.State = 10;
    end
  end
  methods(TestClassTeardown)
    function finish(testCase)
      assert(testCase.State == 30);
      disp('portable-base-finish');
    end
  end
end"#,
            ),
            (
                "PortableDerived.m",
                r#"classdef PortableDerived < PortableBase
  methods(TestClassSetup)
    function prepare(testCase)
      assert(testCase.State == 10);
      testCase.State = 20;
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
        let all = session
            .prepare_tests(&snapshot, &TestSelector::default())
            .unwrap();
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

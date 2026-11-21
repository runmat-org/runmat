//! Admit and settle the selected suite on its foreground native process pool.
use std::collections::{BTreeMap, BTreeSet};

use runmat_execution::{PoolBackend, PoolRequest, PoolSnapshot, PoolState};
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::execution::ExecutionServiceError;
use runmat_runtime::{BuiltinResult, RuntimeError};
use runmat_test::descriptor::ProcedureKind;
use runmat_test::discovery::{FrozenTestRunSnapshot, TestDiscovery};
use runmat_test::event::{SequencedEventSink, TestEventPayload};
use runmat_test::identity::TestId;
use runmat_test::plan::TestPlan;
use runmat_test::result::{
    aggregate_run_state, merge_attempts, ParallelTestAssignment, RunResult,
    SettledParallelAssignment, TestEvidenceOptions, TestReportIdentity, TestResult,
};

use super::run::{CoreTestRun, SuiteEntry, SuiteOccurrence, TestSelection};
use crate::RunMatSession;

struct ParallelPlan {
    plan: TestPlan,
    ordered: Vec<TestId>,
    assignments: Vec<ParallelTestAssignment>,
}

impl ParallelPlan {
    fn select(discovery: TestDiscovery, selection: TestSelection<'_>) -> BuiltinResult<Self> {
        let (discovery, order) = selection
            .select(discovery, SuiteOccurrence::Portable)
            .map_err(super::runtime_adapter::domain_error)?;
        let identity = order
            .as_ref()
            .map(|ids| {
                serde_json::to_vec(ids)
                    .map(|bytes| runmat_execution::Digest::sha256(bytes).to_string())
                    .map_err(|_| parallel_failure("failed to encode the ordered suite identity"))
            })
            .transpose()?;
        let mut plan = discovery
            .into_plan(identity.unwrap_or_else(|| "runmat-core-selected-pool-v1".into()))
            .map_err(super::runtime_adapter::domain_error)?;
        let ordered = order.unwrap_or_else(|| plan.tests().map(|case| case.id.clone()).collect());
        let positions = ordered
            .iter()
            .enumerate()
            .map(|(index, id)| (id, index))
            .collect::<BTreeMap<_, _>>();
        if ordered.len()
            > runmat_test::protocol::ProtocolLimits::default().max_tests_per_plan as usize
        {
            return Err(parallel_failure("suite exceeds the worker test plan limit"));
        }
        let mut assignments = Vec::new();
        for group in plan
            .suites
            .iter_mut()
            .flat_map(|suite| &mut suite.fixture_groups)
        {
            group
                .require_executable_fixtures()
                .map_err(super::runtime_adapter::domain_error)?;
            group.tests.sort_by_key(|test| positions[&test.id]);
            if group.requires_class_owned_attempt() {
                let first = group
                    .tests
                    .first()
                    .expect("owned class has selected methods");
                assignments.push((
                    positions[&first.id],
                    ParallelTestAssignment::Class(group.id.clone()),
                ));
            } else {
                assignments.extend(group.tests.iter().map(|test| {
                    (
                        positions[&test.id],
                        ParallelTestAssignment::Case(test.id.clone()),
                    )
                }));
            }
        }
        assignments.sort_by_key(|(position, _)| *position);
        let assignments = assignments
            .into_iter()
            .map(|(_, assignment)| assignment)
            .collect::<Vec<_>>();
        for assignment in &assignments {
            assignment.validate(&plan).map_err(parallel_failure)?;
        }
        Ok(Self {
            plan,
            ordered,
            assignments,
        })
    }
}

impl RunMatSession {
    /// Run an ordered selection of discovered case IDs against the same
    /// frozen source, on the session's selected native worker pool.
    #[doc(hidden)]
    pub async fn run_test_snapshot_in_selected_test_pool(
        &self,
        snapshot: &FrozenTestRunSnapshot,
        ordered: &[TestId],
        evidence: TestEvidenceOptions,
        report_case: Option<&mut dyn FnMut(&TestResult)>,
    ) -> BuiltinResult<CoreTestRun> {
        let caller = self.runtime_context();
        require_selected_test_backend(caller)?;
        let discovery = self
            .discover_tests(snapshot)
            .map_err(super::runtime_adapter::domain_error)?;
        let discovered = discovery
            .suites
            .iter()
            .flat_map(|suite| {
                suite
                    .tests
                    .iter()
                    .map(move |test| (&test.id, (&suite.source, test)))
            })
            .collect::<BTreeMap<_, _>>();
        let selection = ordered
            .iter()
            .map(|id| {
                let (source, test) = discovered
                    .get(id)
                    .copied()
                    .ok_or_else(|| parallel_failure("case does not belong to the frozen suite"))?;
                Ok(SuiteEntry::Semantic {
                    identity: test.local_suite_selection().as_str().into(),
                    class_source: (test.procedure.kind == ProcedureKind::Method).then(|| {
                        super::runtime_adapter::display_source_path(source)
                            .as_str()
                            .into()
                    }),
                })
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        execute(
            snapshot,
            ParallelPlan::select(discovery, TestSelection::ExactSuite(&selection))?,
            caller,
            evidence,
            report_case,
        )
        .await
    }

    pub(super) async fn run_selected_parallel_suite(
        &self,
        snapshot: &FrozenTestRunSnapshot,
        selection: TestSelection<'_>,
        caller: &RuntimeContext,
        evidence: TestEvidenceOptions,
        report_case: Option<&mut dyn FnMut(&TestResult)>,
    ) -> BuiltinResult<CoreTestRun> {
        require_selected_test_backend(caller)?;
        let selection = ParallelPlan::select(
            self.discover_tests(snapshot)
                .map_err(super::runtime_adapter::domain_error)?,
            selection,
        )?;
        execute(snapshot, selection, caller, evidence, report_case).await
    }
}

fn require_selected_test_backend(caller: &RuntimeContext) -> BuiltinResult<()> {
    if !caller.execution().supports_test_parallel_waves() {
        return Err(parallel_failure(
            "this host does not admit selected parallel test suites",
        ));
    }
    runmat_runtime::context::host_allocation::require_unbounded_workspace(
        Some(caller),
        "parallel test suite",
        "the selected process pool requires a complete source plan and run result",
    )
}

async fn execute(
    snapshot: &FrozenTestRunSnapshot,
    selection: ParallelPlan,
    caller: &RuntimeContext,
    evidence: TestEvidenceOptions,
    mut report_case: Option<&mut dyn FnMut(&TestResult)>,
) -> BuiltinResult<CoreTestRun> {
    let execution = caller.execution();
    evidence.validate().map_err(parallel_failure)?;
    let pool = selected_pool(caller)?;
    let ParallelPlan {
        plan,
        ordered,
        assignments,
    } = selection;
    let scheduled_cases = plan
        .suites
        .iter()
        .flat_map(|suite| {
            suite.fixture_groups.iter().flat_map(move |group| {
                group
                    .tests
                    .iter()
                    .map(move |test| (&test.id, (&suite.display_name, test)))
            })
        })
        .collect::<BTreeMap<_, _>>();
    let mut events = Vec::new();
    let mut sink = SequencedEventSink::new(plan.run_id.clone(), &mut events);
    let mut by_id = BTreeMap::new();
    let mut coverage = Vec::new();
    let mut durations = BTreeMap::new();
    let mut exceptions = BTreeMap::new();
    sink.emit(TestEventPayload::RunStarted);
    let mut stopped = false;
    let cancellation = caller.cancellation();
    for wave in assignments.chunks(pool.workers as usize) {
        if cancellation.is_cancelled() {
            return Err(execution_failure(caller, ExecutionServiceError::Cancelled));
        }
        let settled = execution
            .execute_test_parallel_wave(
                pool.handle.clone(),
                snapshot,
                &plan,
                wave,
                Some(evidence),
                caller,
            )
            .map_err(|error| execution_failure(caller, error))?
            .await
            .map_err(|error| execution_failure(caller, error))?;
        if settled.len() != wave.len() {
            return Err(parallel_failure(
                "test pool omitted a selected worker assignment",
            ));
        }
        for (observed, assignment) in settled.into_iter().zip(wave) {
            observed
                .validate(snapshot, &plan, assignment, evidence)
                .map_err(|error| parallel_failure(&error))?;
            for measurement in observed.durations {
                let elapsed = measurement
                    .duration()
                    .ok_or_else(|| parallel_failure("observed test duration is invalid"))?;
                if durations.insert(measurement.test_id, elapsed).is_some() {
                    return Err(parallel_failure(
                        "test duration was measured by two assignments",
                    ));
                }
            }
            let mut captured = observed.exceptions.into_iter().peekable();
            let (attempts, events, fragments) = match observed.settlement {
                SettledParallelAssignment::Case {
                    result,
                    events,
                    coverage,
                } => (vec![result], events, coverage),
                SettledParallelAssignment::Class(class) => {
                    (class.results, class.events, class.coverage)
                }
            };
            for event in events {
                // Group-local causality is retained, including teardown
                // events on an older case; the caller owns run sequences.
                if captured
                    .peek()
                    .is_some_and(|record| record.event_sequence == event.sequence)
                {
                    let evidence = captured.next().expect("matching worker diagnostic");
                    let error = runmat_runtime::testing::decode_observed_test_exception(
                        caller,
                        evidence.exception,
                    )
                    .map_err(|error| parallel_failure(&error))?;
                    exceptions.insert(sink.next_sequence(), error);
                }
                sink.emit(event.payload);
            }
            coverage.extend(fragments);
            for attempt in attempts {
                stopped |= attempt.abort_run;
                let (suite, test) = scheduled_cases[&attempt.test_id];
                let mut result = merge_attempts(test.id.clone(), vec![attempt])
                    .ok_or_else(|| parallel_failure("invalid parallel test attempt"))?;
                result.report_identity = Some(TestReportIdentity::from_plan(suite, test));
                if by_id.insert(test.id.clone(), result).is_some() {
                    return Err(parallel_failure(
                        "parallel test case settled more than once",
                    ));
                }
            }
        }
        if stopped {
            // A fatal assertion cannot undo cases already assigned in
            // this wave. No untouched case is run in a later wave.
            break;
        }
    }
    if !stopped && by_id.len() != ordered.len() {
        return Err(parallel_failure(
            "parallel test run has missing selected results",
        ));
    }
    let results = ordered
        .into_iter()
        .filter_map(|id| by_id.remove(&id))
        .collect::<Vec<_>>();
    sink.emit(TestEventPayload::RunFinished {
        result: RunResult {
            run_id: plan.run_id.clone(),
            state: aggregate_run_state(results.iter().map(|result| &result.state)),
            tests: results.clone(),
        },
    });
    for result in &results {
        if let Some(reporter) = report_case.as_deref_mut() {
            reporter(result);
        }
    }
    drop(sink);
    Ok(CoreTestRun {
        plan,
        results,
        events,
        coverage,
        durations,
        exceptions,
    })
}

fn selected_pool(caller: &RuntimeContext) -> BuiltinResult<PoolSnapshot> {
    let service = caller.execution();
    let selected = service
        .current_pool()
        .map_err(|error| execution_failure(caller, error))?;
    let pool = match selected {
        Some(pool) => pool,
        None => service
            .ensure_pool(PoolRequest::automatic())
            .map_err(|error| execution_failure(caller, error))?,
    };
    if pool.backend != PoolBackend::LocalProcesses
        || pool.state != PoolState::Ready
        || pool.workers == 0
    {
        return Err(parallel_failure(
            "parallel test suite requires the selected local process pool",
        ));
    }
    Ok(pool)
}

fn execution_failure(caller: &RuntimeContext, error: ExecutionServiceError) -> RuntimeError {
    error.into_runtime_error_in_context(Some(caller))
}

pub(super) fn parallel_failure(message: &str) -> RuntimeError {
    runmat_runtime::build_runtime_error(message)
        .with_builtin("matlab.unittest.TestRunner.runInParallel")
        .with_identifier("RunMat:Testing:ParallelSuite")
        .build()
}

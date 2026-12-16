mod command;
mod control_requests;
mod execution_config;
mod local;
mod pool;
mod process;
mod stdio;

pub use command::ProcessBackendConfig;
pub use execution_config::NativeWorkerExecutionConfig;
pub use local::{LocalBackend, LocalBackendConfig, LocalSession};
pub use process::{ProcessBackend, ProcessSession};
pub use stdio::run_core_worker_stdio;

// A worker processes one fixture group in plan order. Keep the existing
// per-method transport, but execute and validate the entire class before
// returning its first receipt. Never recreate a class to resume mid-group.
#[derive(Default)]
struct ClassReceipts(std::collections::VecDeque<runmat_test_runner::worker::WorkerExecution>);

impl ClassReceipts {
    async fn execute(
        &mut self,
        session: &mut runmat_core::RunMatSession,
        snapshot: &runmat_test::discovery::FrozenTestRunSnapshot,
        plan: &runmat_test::plan::TestPlan,
        id: &runmat_test::identity::TestId,
        attempt: u32,
        token: runmat_execution::cancellation::CancellationToken,
    ) -> Result<runmat_test_runner::worker::WorkerExecution, String> {
        use runmat_test::event::TestEventPayload;
        use runmat_test_runner::worker::WorkerExecution;

        if self.0.is_empty() {
            let group = plan
                .suites
                .iter()
                .flat_map(|suite| &suite.fixture_groups)
                .find(|g| {
                    g.requires_class_owned_attempt() && g.tests.iter().any(|test| &test.id == id)
                });
            let Some(group) = group else {
                let item = session
                    .execute_planned_test(snapshot, plan, id, attempt, token)
                    .await
                    .map_err(|e| e.to_string())?;
                return Ok(WorkerExecution {
                    result: item.result,
                    events: item.events,
                    coverage: item.coverage,
                });
            };
            if &group.tests[0].id != id {
                return Err("cannot resume a class fixture after losing its worker".into());
            }
            let receipt = session
                .execute_planned_test_class(snapshot, plan, &group.id, attempt, token)
                .await
                .map_err(|e| e.to_string())?;
            receipt.check_selection(plan, &group.id, attempt)?;
            let mut events = std::collections::BTreeMap::new();
            for event in receipt.events {
                let key = match &event.payload {
                    TestEventPayload::TestStarted { test_id, .. }
                    | TestEventPayload::PhaseStarted { test_id, .. }
                    | TestEventPayload::PhaseFinished { test_id, .. }
                    | TestEventPayload::Qualification { test_id, .. }
                    | TestEventPayload::Diagnostic { test_id, .. }
                    | TestEventPayload::Output { test_id, .. }
                    | TestEventPayload::Artifact { test_id, .. } => test_id,
                    TestEventPayload::TestFinished { result } => &result.test_id,
                    _ => return Err("unexpected event in class fixture".into()),
                };
                let batch = events.entry(key.clone()).or_insert_with(Vec::new);
                let mut event = event;
                event.sequence = batch.len() as u64;
                batch.push(event);
            }
            let mut coverage = receipt.coverage;
            for result in receipt.results {
                self.0.push_back(WorkerExecution {
                    events: events.remove(&result.test_id).unwrap_or_default(),
                    result,
                    coverage: std::mem::take(&mut coverage),
                });
            }
        }
        self.0
            .pop_front()
            .filter(|item| &item.result.test_id == id && item.result.attempt == attempt)
            .ok_or_else(|| "worker received a class method out of order".into())
    }
}

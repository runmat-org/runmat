use wasm_bindgen::prelude::*;

use crate::api::session::{install_wasm_interrupt, RunMatWasm};
use crate::wire::errors::js_error;

#[wasm_bindgen]
impl RunMatWasm {
    /// Execute one exact planned test in this session. Browser worker adapters
    /// use this narrow endpoint; scheduling remains in the portable Rust
    /// coordinator.
    // The owning in-flight guard preserves the real session across await and
    // rejects a concurrent request before replacing cancellation authority.
    #[wasm_bindgen(js_name = executeTestAttempt)]
    pub async fn execute_test_attempt_js(&self, input: JsValue) -> Result<JsValue, JsValue> {
        self.ensure_not_disposed()?;
        let input: TestAttemptInput = serde_wasm_bindgen::from_value(input)
            .map_err(|error| js_error(&format!("Test attempt input is invalid: {error}")))?;
        let mut session = self.take_session()?;
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let _interrupt = install_wasm_interrupt(&self.active_interrupt, cancellation.clone());
        let attempt = session
            .execute_planned_test(
                &input.snapshot,
                &input.plan,
                &input.test_id,
                input.attempt,
                cancellation.token(),
            )
            .await
            .map_err(|error| js_error(&format!("Test attempt failed: {error}")))?;
        serde_wasm_bindgen::to_value(&SerializableAttempt::from(attempt))
            .map_err(|error| js_error(&format!("Test attempt serialization failed: {error}")))
    }

    /// Execute one class fixture group from a frozen plan in this selected worker
    /// session. There is no per-method fallback: the class fixture and the
    /// ordered result receipt belong to one execution and cancellation source.
    #[wasm_bindgen(js_name = executeTestClassGroup)]
    pub async fn execute_test_class_group_js(&self, input: JsValue) -> Result<JsValue, JsValue> {
        self.ensure_not_disposed()?;
        let input: TestClassGroupInput = serde_wasm_bindgen::from_value(input)
            .map_err(|error| js_error(&format!("Test class group input is invalid: {error}")))?;
        let mut session = self.take_session()?;
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let _interrupt = install_wasm_interrupt(&self.active_interrupt, cancellation.clone());
        let settled = session
            .execute_planned_test_class(
                &input.snapshot,
                &input.plan,
                &input.group_id,
                input.attempt,
                cancellation.token(),
            )
            .await
            .map_err(|error| js_error(&format!("Test class group failed: {error}")))?;
        serde_wasm_bindgen::to_value(&SerializableClassGroup::from(settled))
            .map_err(|error| js_error(&format!("Test class group serialization failed: {error}")))
    }
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct TestAttemptInput {
    snapshot: runmat_test::discovery::FrozenTestRunSnapshot,
    plan: runmat_test::plan::TestPlan,
    test_id: runmat_test::identity::TestId,
    attempt: u32,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct TestClassGroupInput {
    snapshot: runmat_test::discovery::FrozenTestRunSnapshot,
    plan: runmat_test::plan::TestPlan,
    group_id: runmat_test::identity::FixtureGroupId,
    attempt: u32,
}

#[derive(serde::Serialize)]
struct SerializableAttempt {
    result: runmat_test::result::AttemptResult,
    events: Vec<runmat_test::event::TestEvent>,
    coverage: Vec<runmat_test::coverage::CoverageFragment>,
}

impl From<runmat_core::testing::CoreTestAttempt> for SerializableAttempt {
    fn from(value: runmat_core::testing::CoreTestAttempt) -> Self {
        Self {
            result: value.result,
            events: value.events,
            coverage: value.coverage,
        }
    }
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
struct SerializableClassGroup {
    run_id: runmat_test::identity::RunId,
    group_id: runmat_test::identity::FixtureGroupId,
    attempt: u32,
    results: Vec<runmat_test::result::AttemptResult>,
    events: Vec<runmat_test::event::TestEvent>,
    coverage: Vec<runmat_test::coverage::CoverageFragment>,
}

impl From<runmat_core::testing::CoreTestClassGroup> for SerializableClassGroup {
    fn from(value: runmat_core::testing::CoreTestClassGroup) -> Self {
        Self {
            run_id: value.run_id,
            group_id: value.group_id,
            attempt: value.attempt,
            results: value.results,
            events: value.events,
            coverage: value.coverage,
        }
    }
}

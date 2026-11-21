//! One selected test service composition for interpreter and native hosts.
use super::RunMatSession;

impl RunMatSession {
    pub(super) fn builtin_test_services(&self) -> runmat_runtime::testing::RuntimeTestServices {
        crate::testing::runtime_adapter::services(
            self.compat_mode,
            self.project_handoff.clone(),
            #[cfg(not(target_arch = "wasm32"))]
            self.local_tasks.child_scope_factory(),
            #[cfg(not(target_arch = "wasm32"))]
            Some(self.mex_runtime.native_lane_child_factory()),
        )
    }

    /// Submit an already selected native TestRunner/TestSuite pair through the
    /// same Core lifecycle and result projection as a language invocation.
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn run_suite_with_selected_native_pool(
        &mut self,
        runner: runmat_value::Value,
        suite: runmat_value::Value,
    ) -> runmat_runtime::BuiltinResult<runmat_runtime::execution::RootedValue> {
        self.configure_runtime_context();
        let admission = self.admit_execution(None);
        let runtime = self
            .runtime_context()
            .clone()
            .with_cancellation_token(admission.token());
        let runner = runmat_runtime::execution::RootedValue::in_context(runner, &runtime)?;
        let suite = runmat_runtime::execution::RootedValue::in_context(suite, &runtime)?;
        let services = runmat_runtime::testing::install_test_services_in(
            &runtime,
            self.builtin_test_services(),
        );
        let driver = self.local_task_driver();
        let result = driver
            .participate_foreground(runtime.scope(
                runmat_runtime::builtins::testing::testrunner::run_in_selected_native_pool(
                    runtime.clone(),
                    runner.value().clone(),
                    suite.value().clone(),
                ),
            ))
            .await?;
        drop(services);
        drop(suite);
        drop(runner);
        drop(admission);
        result
    }
}

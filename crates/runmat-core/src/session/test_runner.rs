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

    /// Explicit native acceptance ingress. The selected native host submits
    /// the group and must verify its original physical retirement and durable
    /// delivery before returning the receipt to this callback owner.
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn run_staged_authored_test_group<F>(
        &mut self,
        plugin: &runmat_value::Value,
        snapshot: &runmat_test::discovery::FrozenTestRunSnapshot,
        plan: &runmat_test::plan::TestPlan,
        assignment: &runmat_test::result::ParallelTestAssignment,
        evidence: runmat_test::result::TestEvidenceOptions,
        submit: impl FnOnce(
            runmat_runtime::context::RuntimeContext,
            runmat_execution::value::PortableSelectedCode,
        ) -> F,
    ) -> runmat_runtime::BuiltinResult<runmat_test::result::ObservedTestAssignment>
    where
        F: std::future::Future<
            Output = Result<
                (
                    runmat_test::result::ObservedTestAssignment,
                    Option<runmat_execution::value::ValuePayload>,
                ),
                runmat_runtime::execution::ExecutionServiceError,
            >,
        >,
    {
        use runmat_runtime::execution::RootedValue;
        use runmat_runtime::testing::{report_selected_plugin_group, SelectedSuitePluginData};

        if self.selected_parallel_plugin_source.is_none() {
            return Err(plugin_error("no exact authored plugin source is selected"));
        }
        evidence
            .validate()
            .and_then(|()| assignment.validate(plan))
            .map_err(plugin_error)?;
        if plan.program_revision != snapshot.program_revision {
            return Err(plugin_error(
                "the selected test plan differs from the frozen program",
            ));
        }
        self.configure_runtime_context();
        let admission = self.admit_execution(None);
        let runtime = self
            .runtime_context()
            .clone()
            .with_cancellation_token(admission.token());
        let plugin = RootedValue::in_context(plugin.clone(), &runtime)?;
        let driver = self.local_task_driver();
        let result = driver
            .participate_foreground(runtime.scope(async {
                if !runmat_runtime::testing::selected_plugin_supports_parallel(&runtime, &plugin)
                    .await?
                {
                    return Err(plugin_error(
                        "the original authored plugin declined parallel execution",
                    ));
                }
                let receivers = self.capture_staged_authored_plugin(&runtime, &plugin)?;
                let (receipt, communication) = submit(runtime.clone(), receivers)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(Some(&runtime)))?;
                receipt
                    .validate(snapshot, plan, assignment, evidence)
                    .map_err(|message| plugin_error(&message))?;
                let data = SelectedSuitePluginData::finalized(
                    &runtime,
                    plan,
                    assignment,
                    1,
                    1,
                    &receipt,
                    communication,
                )?;
                report_selected_plugin_group(
                    &runtime,
                    plan.run_id.clone(),
                    assignment.clone(),
                    plugin,
                    &data,
                )
                .await?;
                Ok(receipt)
            }))
            .await?;
        drop(admission);
        result
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn capture_staged_authored_plugin(
        &self,
        runtime: &runmat_runtime::context::RuntimeContext,
        plugin: &runmat_runtime::execution::RootedValue,
    ) -> runmat_runtime::BuiltinResult<runmat_execution::value::PortableSelectedCode> {
        use super::source_evaluation::{SelectedGraphPrimary, SelectedGraphSnapshot};
        use runmat_runtime::execution::RootedValues;
        use std::{rc::Rc, sync::Arc};

        let facts =
            runmat_runtime::testing::selected_worker_plugin_receiver(runtime, plugin.value())?;
        let binding = facts.constructor();
        let registry = self
            .source_evaluator
            .selected_binding_view(binding)?
            .ok_or_else(|| plugin_error("the authored plugin constructor is no longer selected"))?;
        let function = runmat_hir::FunctionId(binding.function);
        let body = registry
            .get(function)
            .ok_or_else(|| plugin_error("the authored plugin constructor is unavailable"))?;
        let (origin, owner) = body
            .binding_origin
            .zip(body.selected_source_owner.as_ref())
            .ok_or_else(|| plugin_error("the authored plugin source owner is unavailable"))?;
        if !self
            .selected_parallel_plugin_source
            .as_ref()
            .is_some_and(|selected| selected.matches_issued_class(facts.class(), owner))
        {
            return Err(plugin_error(
                "the plugin was issued by a different selected source",
            ));
        }
        let product = body
            .selected_executable_product
            .as_ref()
            .filter(|product| {
                product.source_owner().same_issuance(owner) && product.interop_receipt().is_none()
            })
            .ok_or_else(|| plugin_error("the authored plugin has no pure selected executable"))?;
        let capture_runtime = owner
            .bind_runtime(runtime.clone())
            .map_err(|error| plugin_error(&error.to_string()))?;
        let primary = SelectedGraphPrimary::retained(
            Arc::clone(product.canonical_v3()),
            owner.clone(),
            registry,
            function,
            origin,
        )
        .map_err(|error| plugin_error(&error))?;
        let selected = SelectedGraphSnapshot::program(Rc::new(primary), &self.source_evaluator);
        let receivers = RootedValues::try_initialize_in_context(1, runtime, |_| {
            Ok::<_, runmat_runtime::RuntimeError>(plugin.value().clone())
        })?;
        selected
            .capture_test_plugin_receivers(
                &capture_runtime,
                &receivers,
                runmat_execution::value::ValueLimits::default(),
            )
            .map_err(|error| plugin_error(&error.to_string()))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn plugin_error(message: &str) -> runmat_runtime::RuntimeError {
    runmat_runtime::build_runtime_error(message)
        .with_identifier("RunMat:Testing:StagedAuthoredPlugin")
        .build()
}

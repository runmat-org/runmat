use super::*;
mod foreign;

impl RunMatSession {
    /// Opt this session into bounded profiler controls. Actual storage and
    /// clock selection remain subject to each invocation's existing authority.
    pub fn install_profiler_control_budget(
        &mut self,
        budget: runmat_runtime::context::ProfilerControlBudget,
    ) -> Result<(), RuntimeError> {
        self.runtime_context
            .install_profiler_control_budget(budget)
            .map_err(|error| {
                runmat_runtime::build_runtime_error(error.to_string())
                    .with_identifier("RunMat:Profiler:ControlUnavailable")
                    .with_source(error)
                    .build()
            })
    }

    pub fn enable_command_exit(&mut self) {
        self.runtime_context.enable_command_exit();
    }

    pub fn take_command_exit(&mut self) -> Option<u8> {
        self.runtime_context.take_command_exit()
    }

    pub(crate) fn runtime_context(&self) -> &runmat_runtime::context::RuntimeContext {
        &self.runtime_context
    }

    /// Release AppData grants when a host disposes this idle session but
    /// continues holding its shell. An in-flight session retires on drop.
    #[doc(hidden)]
    pub fn retire_graphics_app_data(&self) {
        self.runtime_context.retire_graphics_app_data();
    }

    /// Select one already-reviewed local source for the staged authored
    /// parallel-plugin frontend. This grants no filesystem or runner rights.
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    pub fn select_staged_parallel_test_plugin_source(
        &mut self,
        path: PathBuf,
        class: runmat_types::ClassIdentity,
        revision: runmat_execution::Digest,
    ) -> Result<(), RuntimeError> {
        if self.is_executing
            || self.runtime_context.execution_assignment().is_some()
            || self.project_handoff.is_some()
        {
            return Err(build_runtime_error(
                "the staged authored plugin source belongs to an idle local test client",
            )
            .with_identifier("RunMat:Testing:SelectedPluginSource")
            .build());
        }
        self.selected_parallel_plugin_source = Some(Arc::new(
            dynamic::SelectedParallelPluginSource::new(path, class, revision)?,
        ));
        self.dynamic_function_cache.clear();
        Ok(())
    }

    pub(crate) fn configure_runtime_context(&self) {
        self.runtime_context
            .set_language_mode(runtime_language_mode(self.compat_mode));
        self.runtime_context
            .set_runmat_extensions_enabled(self.compat_mode.allows_runmat_extensions());
        self.runtime_context
            .set_top_level_await_enabled(self.top_level_await_enabled);
        self.runtime_context
            .set_dynamic_eval_enabled(self.dynamic_eval_enabled);
    }

    /// Install an exact environment owned by this session and its nested invocations.
    /// Missing names remain absent; this never changes the worker process environment.
    pub fn install_environment_snapshot(
        &mut self,
        entries: Vec<(String, String)>,
    ) -> std::io::Result<()> {
        self.runtime_context.install_environment_snapshot(entries)?;
        let path = self
            .environment_snapshot()
            .into_iter()
            .find_map(|(name, value)| (name == "RUNMAT_PATH").then_some(value))
            .unwrap_or_default();
        self.runtime_context = self
            .runtime_context
            .clone()
            .with_search_path(std::sync::Arc::new(
                runmat_runtime::builtins::common::path_state::SearchPath::new(path),
            ));
        self.dynamic_function_cache.clear();
        Ok(())
    }

    pub fn environment_snapshot(&self) -> Vec<(String, String)> {
        self.runtime_context.environment_snapshot()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn install_native_interface_artifact(
        &self,
        library_path: &std::path::Path,
        manifest_path: &std::path::Path,
    ) -> Result<String, RuntimeError> {
        self.native_ffi_adapter
            .install_prepared_artifact(library_path, manifest_path)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn install_java_project_artifacts(
        &self,
        artifacts: &[(runmat_java::JavaArtifactIdentity, std::path::PathBuf)],
    ) -> Result<(), RuntimeError> {
        self.java_adapter.install_project_artifacts(artifacts)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn install_python_artifact_bundle(
        &self,
        bundle: &runmat_python::PythonArtifactBundle,
    ) -> Result<(), RuntimeError> {
        self.python_adapter.install_artifact_bundle(bundle)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn install_portable_python_artifact_bundle(
        &self,
        bundle: &runmat_python::PythonArtifactBundle,
    ) -> Result<(), RuntimeError> {
        self.python_adapter.install_portable_artifact_bundle(bundle)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn install_mex_artifact(
        &self,
        module_path: &std::path::Path,
    ) -> Result<String, RuntimeError> {
        self.mex_runtime.install_artifact(module_path)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn admit_interop_manifest(
        &self,
        manifest: &runmat_types::InteropManifest,
    ) -> Result<runmat_runtime::foreign::InteropAdmissionPlan, RuntimeError> {
        self.foreign_runtime.admit(manifest)
    }

    pub fn execution_runtime_context(
        &self,
        revision: runmat_execution::ProgramRevision,
    ) -> runmat_runtime::context::RuntimeContext {
        self.configure_runtime_context();
        self.configure_dynamic_function_services();
        self.runtime_context
            .clone()
            .with_cancellation_token(self.runtime_context.cancellation())
            .with_program_revision(Some(revision))
    }

    /// Replace the root execution service used by this session and every
    /// nested invocation compiled from it.
    pub fn install_execution_services(
        &mut self,
        services: std::rc::Rc<dyn runmat_runtime::execution::RuntimeExecutionServices>,
    ) {
        self.runtime_context = self.runtime_context.clone().with_execution(services);
    }

    /// Install a session-local async FEA host. Ordinary scripts do not contact it.
    pub fn install_fea_run_admission_service(
        &mut self,
        service: std::rc::Rc<dyn runmat_runtime::analysis::fea_run_admission::AsyncFeaRunAdmission>,
    ) {
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_fea_run_admission(service);
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
    }

    /// Install an exact invocation-owned builtin worker port supplied by the
    /// host. Ordinary serial sessions do not gain worker authority.
    pub fn install_owned_builtin_work_service(
        &mut self,
        service: std::rc::Rc<dyn runmat_runtime::execution::RuntimeOwnedBuiltinWorkService>,
    ) {
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_owned_builtin_work(service);
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
    }

    /// Install the host's parallel/resource authority. Placement consumes the
    /// service's current allocation lease; it does not reserve or schedule
    /// work independently of that authority.
    pub fn install_parallel_service(
        &mut self,
        service: std::rc::Rc<dyn runmat_runtime::context::RuntimeParallelService>,
    ) {
        let old_managed = self
            .runtime_context
            .service_ports()
            .parallel()
            .and_then(|owner| owner.managed_host_effect_ledger());
        let next_managed = service.managed_host_effect_ledger();
        if let Some(old) = old_managed {
            let same_epoch_owner = next_managed.as_ref().is_some_and(|next| {
                old.same_owner(next) && old.snapshot().epoch == service.placement_resources().epoch
            });
            if !same_epoch_owner {
                // The ledger may be shared with another session. Invalidate
                // only this session's outstanding staged calls; existing
                // returned Values retain their global charges until drop.
                self.runtime_context
                    .invalidate_host_effect_session_authority();
            }
        }
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_parallel(service);
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
    }

    /// The session's `pctconfig` settings. A host that opens a listening
    /// port for this session binds inside `ports` and advertises `hostname`
    /// with the bound port.
    pub fn listener_settings(&self) -> runmat_execution::host::ListenerSettings {
        self.runtime_context.listener_settings()
    }

    /// Install the host that executes admitted generated analysis inputs.
    pub fn install_analysis_service(
        &mut self,
        service: std::rc::Rc<dyn runmat_runtime::context::RuntimeAnalysisService>,
    ) {
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_analysis(service);
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
    }

    /// Preallocate finite in-flight placement observation slots on the same
    /// managed ledger as the installed parallel service. This does not create
    /// a host-effect resource certificate or change ordinary unbounded calls.
    pub fn install_managed_host_effect_placement(
        &mut self,
        capacity: runmat_accelerate::placement::ManagedPlacementCapacity,
    ) -> Result<(), RuntimeError> {
        let parallel = self
            .runtime_context
            .service_ports()
            .parallel()
            .ok_or_else(|| managed_placement_error("parallel allocation service is absent"))?;
        let ledger = parallel.managed_host_effect_ledger().ok_or_else(|| {
            managed_placement_error("parallel service has no managed allocation owner")
        })?;
        let before = ledger.snapshot();
        if !before.current || before.epoch != parallel.placement_resources().epoch {
            return Err(managed_placement_error(
                "parallel allocation epoch is stale",
            ));
        }
        let replacement = std::rc::Rc::new(
            runmat_accelerate::placement::PlacementSession::new_with_managed_observations(
                runmat_accelerate::placement::PlacementSessionConfig::default(),
                &ledger,
                capacity,
            )
            .map_err(|source| {
                runmat_runtime::build_runtime_error(
                    "managed placement backing could not be reserved",
                )
                .with_identifier("RunMat:Placement:InsufficientResourceEvidence")
                .with_source(source)
                .build()
            })?,
        );
        let profile = self.placement_session.profile_snapshot();
        replacement.restore_profile(profile).map_err(|source| {
            runmat_runtime::build_runtime_error("placement profile could not be transferred")
                .with_identifier(source.code)
                .with_source(source)
                .build()
        })?;
        let after = ledger.snapshot();
        if !after.current
            || after.epoch != before.epoch
            || parallel.placement_resources().epoch != after.epoch
        {
            return Err(managed_placement_error(
                "parallel allocation owner changed during setup",
            ));
        }
        self.placement_session
            .invalidate(runmat_execution::PlacementInvalidation::All);
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_placement(replacement.clone());
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
        self.placement_session = replacement;
        Ok(())
    }

    /// Install one host-owned complete-call resource evidence service. The
    /// service must use the same managed allocation authority exposed by the
    /// installed parallel port; this does not create a separate quota.
    pub fn install_host_effect_resource_service(
        &mut self,
        service: std::rc::Rc<dyn runmat_runtime::context::RuntimeHostEffectResourceService>,
    ) {
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_host_effect_resources(service);
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
    }

    /// Return the bounded, portable feedback profile owned by this session.
    /// The profile contains operation/candidate identities, digests, and
    /// aggregate counts/timings only; persistence remains an explicit host
    /// decision.
    pub fn placement_profile_snapshot(
        &self,
    ) -> runmat_accelerate::placement::PlacementProfileSnapshot {
        self.placement_session.profile_snapshot()
    }

    /// Restore a compatible bounded placement profile into this session.
    pub fn restore_placement_profile(
        &self,
        profile: runmat_accelerate::placement::PlacementProfileSnapshot,
    ) -> Result<(), runmat_accelerate::placement::PlacementPlanError> {
        self.placement_session.restore_profile(profile)
    }

    /// Install an async stdin handler (Phase 2). This is the preferred input path for
    /// poll-driven execution (`ExecuteFuture`).
    ///
    /// The handler is invoked when `input()` / `pause()` needs a line or keypress, and the
    /// returned future is awaited by the runtime.
    pub fn install_async_input_handler<F, Fut>(&mut self, handler: F)
    where
        F: Fn(InputRequest) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<InputResponse, String>> + 'static,
    {
        self.async_input_handler = Some(Arc::new(move |req: InputRequest| {
            let fut = handler(req);
            Box::pin(fut)
        }));
    }

    pub fn clear_async_input_handler(&mut self) {
        self.async_input_handler = None;
    }

    pub fn telemetry_consent(&self) -> bool {
        self.telemetry_consent
    }

    pub fn set_telemetry_consent(&mut self, consent: bool) {
        self.telemetry_consent = consent;
    }

    pub fn telemetry_client_id(&self) -> Option<&str> {
        self.telemetry_client_id.as_deref()
    }

    pub fn set_telemetry_client_id(&mut self, cid: Option<String>) {
        self.telemetry_client_id = cid;
    }

    /// Request cooperative cancellation for the currently running execution.
    pub fn cancel_execution(&self) {
        self.cancellation
            .handle()
            .cancel(runmat_execution::CancellationReason::User);
        self.runtime_context
            .execution()
            .drain_scope(runmat_execution::CancellationReason::User);
    }

    /// Cancellation authority for the current or next admitted execution.
    /// Obtain a fresh handle for each top-level request. A retained handle can
    /// never cancel a later execution generation, even after this request ends.
    pub fn interrupt_handle(&self) -> runmat_execution::cancellation::CancellationSource {
        self.cancellation.handle()
    }

    /// Get execution statistics
    pub fn stats(&self) -> &ExecutionStats {
        &self.stats
    }

    /// Reset execution statistics
    pub fn reset_stats(&mut self) {
        self.stats = ExecutionStats::default();
    }

    /// Control whether fusion plan snapshots are emitted in [`crate::abi::ExecutionOutcome`].
    pub fn set_emit_fusion_plan(&mut self, enabled: bool) {
        self.emit_fusion_plan = enabled;
    }

    /// Return the active language compatibility mode.
    pub fn compat_mode(&self) -> CompatMode {
        self.compat_mode
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn execution_host_inventory(
        &self,
        trust_tier: runmat_execution::security::ExecutionTrustTier,
    ) -> Result<runmat_execution::host::ExecutionHostInventory> {
        let environment = crate::program_environment(self.compat_mode);
        let mut adapters = self.foreign_runtime.execution_host_inventory();
        adapters.sort_by(|left, right| left.adapter.cmp(&right.adapter));
        let inventory = runmat_execution::host::ExecutionHostInventory {
            schema_version: runmat_execution::host::EXECUTION_HOST_SCHEMA_VERSION,
            semantic_schema: environment.semantic_schema,
            compiler_schema: environment.compiler_schema,
            runtime_fingerprint: environment.runtime_fingerprint,
            catalog_fingerprint: environment.catalog_fingerprint,
            compatibility_modes: [
                runmat_execution::LanguageCompatibilityMode::RunMat,
                runmat_execution::LanguageCompatibilityMode::Matlab,
                runmat_execution::LanguageCompatibilityMode::Strict,
            ]
            .into_iter()
            .collect(),
            target: runmat_execution::host::ExecutionHostTarget::Native(
                runmat_native_codegen::NativeTarget::current()
                    .execution_identity()
                    .map_err(|error| anyhow::anyhow!(error.to_string()))?,
            ),
            capabilities: runmat_types::CapabilitySet(
                [
                    runmat_types::CapabilityRequirement::HostRuntime,
                    runmat_types::CapabilityRequirement::Filesystem,
                    runmat_types::CapabilityRequirement::Network,
                    runmat_types::CapabilityRequirement::UserInterface,
                    runmat_types::CapabilityRequirement::Accelerator,
                    runmat_types::CapabilityRequirement::NativeCode,
                    runmat_types::CapabilityRequirement::ForeignRuntime,
                    runmat_types::CapabilityRequirement::ParallelRuntime,
                    runmat_types::CapabilityRequirement::DistributedRuntime,
                ]
                .into_iter()
                .collect(),
            ),
            adapters,
            process_stack_available: true,
            host_bridge_available: false,
            trust_tier,
        };
        inventory
            .validate()
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        Ok(inventory)
    }

    /// Set the language compatibility mode (`runmat`, `matlab`, or `strict`).
    pub fn set_compat_mode(&mut self, mode: CompatMode) {
        self.compat_mode = mode;
        self.runtime_context
            .set_language_mode(runtime_language_mode(mode));
        self.runtime_context
            .set_runmat_extensions_enabled(mode.allows_runmat_extensions());
    }

    pub fn set_callstack_limit(&mut self, limit: usize) {
        self.callstack_limit = limit;
        self.runtime_context.set_callstack_limit(limit);
    }

    pub fn set_error_namespace(&mut self, namespace: impl Into<String>) {
        let namespace = namespace.into();
        let namespace = if namespace.trim().is_empty() {
            runmat_runtime::context::DEFAULT_ERROR_NAMESPACE.to_string()
        } else {
            namespace
        };
        self.error_namespace = namespace.clone();
        self.runtime_context.set_error_namespace(namespace.clone());
        runmat_hir::set_error_namespace(&namespace);
    }

    /// Configure garbage collector
    pub fn configure_gc(&self, config: GcConfig) -> Result<()> {
        gc_configure(config)
            .map_err(|e| anyhow::anyhow!("Failed to configure garbage collector: {}", e))
    }

    /// Get GC statistics
    pub fn gc_stats(&self) -> runmat_gc::GcStats {
        gc_stats()
    }

    /// Show detailed system information
    pub fn show_system_info(&self) {
        let gc_stats = self.gc_stats();
        let workspace_vars = match self.base_workspace.snapshot() {
            Ok(snapshot) => snapshot.len(),
            Err(error) => {
                tracing::warn!(%error, "could not inspect base workspace for session status");
                0
            }
        };
        info!(
            jit = %if self.has_jit() { "available" } else { "disabled/failed" },
            verbose = self.verbose,
            total_executions = self.stats.total_executions,
            jit_compiled = self.stats.jit_compiled,
            interpreter_fallback = self.stats.interpreter_fallback,
            native_osr_transfers = self.stats.native_osr_transfers,
            vectorized_native_regions = self.stats.vectorized_native_regions,
            avg_time_ms = self.stats.average_execution_time_ms,
            total_allocations = gc_stats
                .total_allocations
                .load(std::sync::atomic::Ordering::Relaxed),
            minor_collections = gc_stats
                .minor_collections
                .load(std::sync::atomic::Ordering::Relaxed),
            major_collections = gc_stats
                .major_collections
                .load(std::sync::atomic::Ordering::Relaxed),
            current_memory_mb = gc_stats
                .current_memory_usage
                .load(std::sync::atomic::Ordering::Relaxed) as f64
                / 1024.0
                / 1024.0,
            workspace_vars,
            "RunMat Session Status"
        );
    }

    /// Complete foreign-extension lifecycle while the originating runtime
    /// context and callback services are still available.
    pub async fn shutdown_foreign_runtime(&mut self) -> Result<(), RuntimeError> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.source_evaluator
                .retire_selected_foreign_hosts(&self.runtime_context, &self.local_tasks)
                .await?;
            // Keep the canonical session MEX callback scope and retirement
            // ordering after selected hosts have retired. A retained MEX
            // callback must not drop native services or their byte roots.
            let mex_retirement = self
                .local_tasks
                .participate_foreground(
                    self.mex_runtime
                        .shutdown_gracefully_retirement(self.runtime_context.clone()),
                )
                .await?;
            match mex_retirement {
                runmat_runtime::foreign::MexSessionRetirement::Retained(error) => {
                    return Err(error);
                }
                runmat_runtime::foreign::MexSessionRetirement::Retired(mex_result) => {
                    let native_result = self.native_ffi_adapter.shutdown().await;
                    mex_result?;
                    native_result?;
                }
            }
        }
        Ok(())
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn has_jit(&self) -> bool {
        self.native_tiering_enabled
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn has_jit(&self) -> bool {
        false
    }
}

fn managed_placement_error(message: &'static str) -> RuntimeError {
    runmat_runtime::build_runtime_error(message)
        .with_identifier("RunMat:Placement:InsufficientResourceEvidence")
        .build()
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use runmat_runtime::context::host_effect::ManagedHostEffectLedger;
    use runmat_runtime::context::{
        ParallelCapability, RuntimeHostEffectResourceService, RuntimeParallelResources,
        RuntimeParallelService,
    };

    use super::RunMatSession;

    struct FixedAllocation;

    struct ManagedAllocation(ManagedHostEffectLedger);

    struct NoEvidence;

    impl RuntimeHostEffectResourceService for NoEvidence {
        fn admission(
            &self,
            _: &runmat_runtime::context::host_effect::HostEffectRequest<'_>,
            _: &runmat_runtime::context::RuntimeContext,
        ) -> Option<runmat_runtime::context::host_effect::HostEffectResourceAdmission> {
            None
        }
    }

    impl RuntimeParallelService for ManagedAllocation {
        fn supports(&self, _capability: ParallelCapability) -> bool {
            false
        }

        fn placement_resources(&self) -> RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..RuntimeParallelResources::default()
            }
        }

        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }

    impl RuntimeParallelService for FixedAllocation {
        fn supports(&self, _capability: ParallelCapability) -> bool {
            false
        }

        fn placement_resources(&self) -> RuntimeParallelResources {
            RuntimeParallelResources {
                cpu_millicores_available: 250,
                memory_available_bytes: Some(4_096),
                epoch: 7,
            }
        }
    }

    #[test]
    fn session_exposes_explicit_profile_and_scheduler_composition() {
        let mut session = RunMatSession::with_options(false, false).unwrap();
        assert!(session.placement_profile_snapshot().feedback.is_empty());

        session.install_parallel_service(Rc::new(FixedAllocation));
        let resources = session
            .runtime_context()
            .service_ports()
            .parallel()
            .unwrap()
            .placement_resources();
        assert_eq!(resources.cpu_millicores_available, 250);
        assert_eq!(resources.memory_available_bytes, Some(4_096));
        assert_eq!(resources.epoch, 7);
    }

    #[tokio::test]
    #[cfg(not(target_arch = "wasm32"))]
    // The guard serializes with tests that replace the process filesystem
    // provider; this single-threaded test runtime runs nothing else meanwhile.
    #[allow(clippy::await_holding_lock)]
    async fn selected_profiler_budget_reaches_real_compiled_calls_and_retained_info() {
        // The script below is a real file read through the process provider.
        let _serial = runmat_filesystem::provider_override_lock();
        use runmat_runtime::context::{
            ProfilerControlBudget, ProfilerLanguageProjection, RuntimeContext,
        };
        use runmat_value::Value;
        async fn control(
            runtime: &RuntimeContext,
            words: &[&str],
            outputs: usize,
        ) -> ProfilerLanguageProjection {
            let values = words
                .iter()
                .map(|word| Value::from(*word))
                .collect::<Vec<_>>();
            let args =
                runmat_runtime::call::BuiltinArguments::from_borrowed(&values, Some(runtime))
                    .unwrap();
            runtime
                .dispatch_selected_profile_arguments(args, outputs)
                .await
                .unwrap()
        }
        let mut session = RunMatSession::with_options(false, false).unwrap();
        let selected = ProfilerControlBudget {
            invocations: 4,
            lines: 128,
            maximum_history: 8,
        };
        assert_eq!(session.runtime_context().profiler_control_budget(), None);
        let initial_status = runmat_runtime::call_builtin_async_with_outputs_in_context(
            session.runtime_context(),
            "profile",
            &[Value::from("status")],
            1,
        )
        .await
        .unwrap();
        let Value::Struct(status) = initial_status.value() else {
            panic!("native default profiler status");
        };
        let Value::CharArray(state) = &status.fields["ProfilerStatus"] else {
            panic!("profiler status uses a character row");
        };
        assert_eq!(state.try_row_string().unwrap().as_deref(), Some("off"));
        session.install_profiler_control_budget(selected).unwrap();
        let runtime = session.runtime_context().clone();
        let start = session
            .compile_executable_unit(
                crate::ExecutableSource::new(
                    "selected-profiler-budget",
                    "start_profile.m",
                    "profile on -historysize 8\n",
                ),
                None,
            )
            .await
            .unwrap();
        session
            .invoke_executable(
                &start,
                crate::ProcedureInvocation::entrypoint(),
                &crate::InvocationControl::default(),
            )
            .await
            .unwrap();
        assert!(runtime.profiler_collector_status().unwrap().running);
        let unit = session
            .compile_executable_unit(
                crate::ExecutableSource::new(
                    "selected-profiler-budget",
                    "entry.m",
                    "function y=entry()\ny=child();\nend\nfunction y=child()\ny=3;\nend\n",
                ),
                None,
            )
            .await
            .unwrap();
        let output = session
            .invoke_executable(
                &unit,
                crate::ProcedureInvocation {
                    target: crate::ProcedureTarget::Function("entry".into()),
                    arguments: crate::ProcedureArguments::Source(vec![]),
                    requested_outputs: 1,
                },
                &crate::InvocationControl::default(),
            )
            .await
            .unwrap();
        assert_eq!(output.as_slice(), &[Value::Num(3.)]);
        let ProfilerLanguageProjection::Info(info) = control(&runtime, &["info"], 1).await else {
            panic!("retained real observations")
        };
        assert_eq!(info.snapshot().functions().len(), 2);
        assert_eq!(info.snapshot().status.completed, 2);
        assert_eq!(info.snapshot().status.active, 0);
        let prerequisites = info.prerequisites();
        assert!(!prerequisites.function_names_unavailable);
        assert_eq!(prerequisites.known_function_fields.rows, 2);
        assert_eq!(prerequisites.known_function_fields.missing_total_times, 0);
        assert!(prerequisites.function_table_schema_unqualified);
        assert_eq!(
            prerequisites.clock_precision_unavailable,
            info.snapshot().clock_domain.nominal_resolution().is_none()
        );
        #[cfg(any(target_os = "linux", target_os = "macos", windows))]
        assert!(info
            .snapshot()
            .clock_precision()
            .is_some_and(|step| !step.is_zero()));
        let known_report = info.project_known_report_fields(&runtime).await.unwrap();
        let Value::Struct(report) = known_report.fields().value() else {
            panic!("known report structure")
        };
        let mut expected_report_fields = vec!["FunctionTable", "FunctionHistory"];
        if let Some(precision) = info.snapshot().clock_precision() {
            expected_report_fields.push("ClockPrecision");
            assert_eq!(
                report.fields["ClockPrecision"],
                Value::Num(precision.as_secs_f64())
            );
        }
        if let Some(speed_hz) = info.snapshot().clock_speed_hz() {
            expected_report_fields.push("ClockSpeed");
            assert!(speed_hz.is_finite() && speed_hz > 0.);
            assert_eq!(report.fields["ClockSpeed"], Value::Num(speed_hz));
        }
        expected_report_fields.push("Name");
        assert_eq!(
            report.fields.keys().collect::<Vec<_>>(),
            expected_report_fields
        );
        let Value::CharArray(name) = &report.fields["Name"] else {
            panic!("profiler name is a character row")
        };
        assert_eq!(name.try_row_string().unwrap().as_deref(), Some("RunMat"));
        let Value::StructArray(table) = &report.fields["FunctionTable"] else {
            panic!("FunctionTable structure column")
        };
        assert_eq!(table.shape(), &[2, 1]);
        let expected_fields = [
            (
                "FunctionName",
                known_report.common_availability.function_name,
            ),
            ("FileName", known_report.common_availability.file_name),
            ("NumCalls", true),
            ("TotalTime", known_report.common_availability.total_time),
        ];
        assert_eq!(
            table.field_names().collect::<Vec<_>>(),
            expected_fields
                .iter()
                .filter_map(|(name, available)| available.then_some(*name))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            table.field_values("NumCalls").unwrap(),
            &[Value::Num(1.), Value::Num(1.)]
        );
        let names = table.field_values("FunctionName").unwrap();
        assert!(table
            .field_values("TotalTime")
            .unwrap()
            .iter()
            .all(|value| matches!(value, Value::Num(time) if time.is_finite() && *time >= 0.)));
        for (value, expected) in names.iter().zip(["entry", "entry>child"]) {
            let Value::CharArray(name) = value else {
                panic!("character FunctionName")
            };
            assert_eq!(name.try_row_string().unwrap().as_deref(), Some(expected));
        }
        let entry_links = info
            .project_observed_function_relations(&runtime, 0)
            .await
            .unwrap();
        let child_links = info
            .project_observed_function_relations(&runtime, 1)
            .await
            .unwrap();
        assert_eq!(
            (entry_links.observed_children, entry_links.observed_parents),
            (1, 0)
        );
        assert_eq!(
            (child_links.observed_children, child_links.observed_parents),
            (0, 1)
        );
        assert!(!entry_links.complete_call_coverage);
        assert!(entry_links.parents().is_none() && child_links.children().is_none());
        let Value::Struct(children) = entry_links.children().unwrap().value() else {
            panic!("observed child relation");
        };
        let Value::Struct(parents) = child_links.parents().unwrap().value() else {
            panic!("observed parent relation");
        };
        assert_eq!(
            children.fields.keys().collect::<Vec<_>>(),
            ["Index", "NumCalls", "TotalTime"]
        );
        assert_eq!(
            parents.fields.keys().collect::<Vec<_>>(),
            ["Index", "NumCalls"]
        );
        assert_eq!(children.fields["Index"], Value::Num(2.));
        assert_eq!(children.fields["NumCalls"], Value::Num(1.));
        assert_eq!(parents.fields["Index"], Value::Num(1.));
        assert_eq!(parents.fields["NumCalls"], Value::Num(1.));
        assert_eq!(
            children.fields["TotalTime"],
            Value::Num(info.snapshot().edges()[0].elapsed.as_secs_f64())
        );
        let Value::Tensor(history) = &report.fields["FunctionHistory"] else {
            panic!("double history")
        };
        assert_eq!(history.shape(), &[4, 4]);
        for ((column, event), index) in history
            .as_f64_slice()
            .unwrap()
            .chunks_exact(4)
            .zip(info.snapshot().history())
            .zip([1., 2., 2., 1.])
        {
            assert_eq!(column[0], f64::from(u8::from(event.exit)));
            assert_eq!(column[1], index);
            let epoch = event.timestamp.as_ref().unwrap().epoch_since_unix();
            assert_eq!(column[2], epoch.as_secs() as f64);
            assert_eq!(column[3], f64::from(epoch.subsec_micros()));
        }
        assert!(known_report.common_availability.function_name);
        assert_eq!(known_report.row_availability().len(), 2);
        assert!(!known_report.history_truncated);
        assert!(known_report.prerequisites.function_table_schema_unqualified);
        assert!(!runtime.profiler_collector_status().unwrap().running);
        assert_eq!(runtime.profiler_configuration().unwrap().0.invocations, 4);
        control(&runtime, &["clear"], 0).await;
        assert_eq!(info.snapshot().functions().len(), 2);
        assert_eq!(children.fields["Index"], Value::Num(2.));
        assert_eq!(
            history.as_f64_slice().unwrap()[1],
            1.,
            "paired output survives collector clear"
        );
        assert_eq!(
            session.runtime_context().profiler_control_budget(),
            Some(selected)
        );
        // A script file run by path: its trailing function is a script-local
        // function owned by the script. Direct text is a REPL submission,
        // whose functions are session (Primary) definitions.
        let script_dir = tempfile::tempdir().unwrap();
        let script_path = script_dir.path().join("profiler_script_owner.m");
        std::fs::write(
            &script_path,
            "profile on -history\nanswer = later();\nassert(answer == 7);\n\
             function y = later()\ny = 7;\nend\n",
        )
        .unwrap();
        let script = crate::abi::ExecutionRequest::for_source(
            crate::abi::SourceInput::Path(script_path.to_string_lossy().into_owned()),
            session.compat_mode(),
            crate::abi::HostExecutionPolicy::default(),
            session.workspace_handle(),
        );
        let outcome = session.execute_request(script).await.result.unwrap();
        assert!(!outcome.has_errors(), "{:?}", outcome.diagnostics);
        drop(outcome);
        let ProfilerLanguageProjection::Info(info) = control(&runtime, &["info"], 1).await else {
            panic!("script collector observations")
        };
        let row = info
            .snapshot()
            .functions()
            .iter()
            .find(|row| {
                row.definition_metadata()
                    .is_some_and(|metadata| metadata.local_name() == Some("later"))
            })
            .unwrap_or_else(|| {
                panic!(
                    "observed authored script local; rows: {:?}",
                    info.snapshot()
                        .functions()
                        .iter()
                        .map(|row| row
                            .definition_metadata()
                            .map(|m| (m.local_name().map(str::to_owned), format!("{m:?}"))))
                        .collect::<Vec<_>>()
                )
            });
        let source = row.source_facts().expect("selected authored source");
        let owner = row
            .definition_metadata()
            .and_then(|metadata| metadata.name_owner())
            .expect("the exact admitted script owns the local declaration");
        assert_eq!(
            owner.kind(),
            runmat_value::FunctionObservationNameOwnerKind::SourceScript
        );
        assert_eq!(
            owner.source_role(),
            runmat_types::FunctionSourceRole::Synthetic
        );
        assert_eq!(owner.display_name(), source.name());
        assert_eq!(source.name(), script_path.to_string_lossy());
        assert!(info.prerequisites().function_table_schema_unqualified);
        let ordinary = RunMatSession::with_options(false, false).unwrap();
        assert_eq!(ordinary.runtime_context().profiler_control_budget(), None);
        let native_runtime = ordinary.runtime_context();
        let start = [
            Value::from("on"),
            Value::from("-historysize"),
            Value::Num(8.),
        ];
        let outputs = runmat_runtime::call_builtin_sequence_async_with_outputs_in_context(
            native_runtime,
            "profile",
            &start,
            0,
        )
        .await
        .unwrap();
        assert!(outputs.as_slice().is_empty());
        assert!(native_runtime.profiler_collector_status().unwrap().running);
        assert_eq!(
            native_runtime.profiler_configuration().unwrap().0.history,
            8
        );
        assert_eq!(
            native_runtime
                .profiler_control_budget()
                .unwrap()
                .maximum_history,
            5_000_000
        );
        control(native_runtime, &["clear"], 0).await;
        // A profile snapshot projects only in its own session; the ordinary
        // native session reports its own collector, which has no statistics.
        let native_info = control(native_runtime, &["info"], 1).await;
        assert!(matches!(
            native_info,
            ProfilerLanguageProjection::EmptyInfo(_)
        ));
        drop(info);
        let report = native_info
            .into_language_value(native_runtime)
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(report.value(), runmat_value::Value::Struct(fields)
                if fields.fields.get("FunctionTable").is_some()));

        let saturated = session
            .compile_executable_unit(
                crate::ExecutableSource::new(
                    "selected-profiler-budget",
                    "capacity_case.m",
                    "function y=capacity_case(fail)\ny=0;\nfor i=1:8\ny=step(y);\nend\nif fail\nerror('RunMat:ProfilerFixture:TargetFailure','target failed');\nend\nend\nfunction y=step(y)\ny=y+1;\nend\n",
                ),
                None,
            )
            .await
            .unwrap();
        for fail in [false, true] {
            control(&runtime, &["on"], 0).await;
            let result = session
                .invoke_executable(
                    &saturated,
                    crate::ProcedureInvocation {
                        target: crate::ProcedureTarget::Function("capacity_case".into()),
                        arguments: crate::ProcedureArguments::Source(vec![Value::Bool(fail)]),
                        requested_outputs: 1,
                    },
                    &crate::InvocationControl::default(),
                )
                .await;
            if fail {
                let Err(crate::RunError::Runtime(error)) = result else {
                    panic!("the real target error must survive collector saturation");
                };
                assert_eq!(
                    error.identifier(),
                    Some("RunMat:ProfilerFixture:TargetFailure")
                );
            } else {
                assert_eq!(result.unwrap().as_slice(), &[Value::Num(8.)]);
            }
            let stopped = runtime.snapshot_stopped_profiler().await.unwrap();
            assert_eq!(
                stopped.status.truncated_by,
                Some(runmat_runtime::context::ProfilerTruncatedBy::Invocations)
            );
            assert_eq!(stopped.status.invocations, 4);
            assert_eq!(
                stopped.status.completed, 3,
                "unfinished parent remains incomplete"
            );
            assert_eq!(stopped.status.active, 0);
            assert!(stopped.status.fault.is_none());
            control(&runtime, &["clear"], 0).await;
        }

        // A real selected input host drives Rust controls during actual VM
        // calls. This is not a registered MATLAB profile command or viewer.
        struct ControlHost(
            Rc<std::cell::RefCell<Vec<runmat_runtime::context::ProfilerInfoProjection>>>,
        );
        impl runmat_runtime::context::RuntimeHostService for ControlHost {
            fn console(
                &self,
                _: runmat_runtime::console::ConsoleStream,
                _: runmat_runtime::console::ConsoleText,
            ) {
            }
            fn warning(&self, _: runmat_runtime::warning_store::RuntimeWarning) {}
            fn accepts_queued_interaction(&self) -> bool {
                false
            }
            fn interact(
                &self,
                request: runmat_runtime::context::HostInteraction,
            ) -> runmat_runtime::context::RuntimeServiceFuture<
                Result<
                    runmat_runtime::interaction::InteractionResponse,
                    runmat_runtime::RuntimeError,
                >,
            > {
                // The existing interaction host has no explicit context
                // argument; capture its original scoped invocation once.
                let runtime =
                    runmat_runtime::context::legacy::active().expect("selected input scope");
                let snapshots = self.0.clone();
                Box::pin(async move {
                    let runmat_runtime::context::HostInteraction::Line { prompt, .. } = request
                    else {
                        panic!("line interaction")
                    };
                    let values = prompt
                        .split_ascii_whitespace()
                        .map(Value::from)
                        .collect::<Vec<_>>();
                    let args = runmat_runtime::call::BuiltinArguments::from_borrowed(
                        &values,
                        Some(&runtime),
                    )?;
                    let requested = usize::from(prompt == "info");
                    let result = runtime
                        .dispatch_selected_profile_arguments(args, requested)
                        .await?;
                    match result {
                        ProfilerLanguageProjection::Changed => {}
                        ProfilerLanguageProjection::Info(info) => snapshots.borrow_mut().push(info),
                        _ => panic!("control fixture requested only On/Info"),
                    }
                    Ok(runmat_runtime::interaction::InteractionResponse::Line(
                        "0".into(),
                    ))
                })
            }
        }
        let snapshots = Rc::new(std::cell::RefCell::new(Vec::new()));
        let ports = session
            .runtime_context
            .service_ports()
            .clone()
            .with_host(Rc::new(ControlHost(snapshots.clone())));
        session.runtime_context = session.runtime_context.clone().with_service_ports(ports);
        // Profile options persist in a session: the script section above
        // selected `-history`. Timestamps are recorded in `-timestamp` mode,
        // and `resume` must carry the recorded ones.
        control(
            &session.runtime_context,
            &["-historysize", "4", "-timestamp"],
            0,
        )
        .await;
        let live = session.compile_executable_unit(crate::ExecutableSource::new(
            "live-selected-profiler-control", "entry.m",
            "function y=entry()\ninput('on','s');\ny=outer();\ninput('info','s');\nend\nfunction y=outer()\ny=inner();\ninput('resume -historysize 8','s');\ny=leaf();\ninput('info','s');\ninput('on','s');\ny=leaf();\nend\nfunction y=inner()\ninput('info','s');\ny=2;\nend\nfunction y=leaf()\ny=3;\nend\n",
        ), None).await.unwrap();
        let output = session
            .invoke_executable(
                &live,
                crate::ProcedureInvocation {
                    target: crate::ProcedureTarget::Function("entry".into()),
                    arguments: crate::ProcedureArguments::Source(vec![]),
                    requested_outputs: 1,
                },
                &crate::InvocationControl::default(),
            )
            .await
            .unwrap();
        assert_eq!(output.as_slice(), &[Value::Num(3.)]);
        let snapshots = snapshots.borrow();
        assert_eq!(snapshots.len(), 3);
        let stopped = snapshots[0].snapshot();
        assert_eq!(
            (
                stopped.status.completed,
                stopped.status.control_stopped,
                stopped.status.active
            ),
            (0, 2, 0)
        );
        assert_eq!(stopped.functions().len(), 2);
        assert_eq!(stopped.history().len(), 2);
        assert!(stopped.history().iter().all(|event| !event.exit));
        assert!(stopped
            .lines()
            .iter()
            .any(|line| line.control_stopped_instructions() == Some(1)));
        assert_eq!(stopped.status.fault, None);
        let stop_prerequisites = snapshots[0].prerequisites();
        assert_eq!(
            stop_prerequisites.known_function_fields.missing_total_times,
            2
        );
        assert_eq!(stop_prerequisites.control_stopped_invocations, 2);
        assert!(stop_prerequisites.function_table_schema_unqualified);
        let resumed = snapshots[1].snapshot();
        assert_eq!(
            (
                resumed.status.completed,
                resumed.status.control_stopped,
                resumed.status.active
            ),
            (1, 2, 0)
        );
        assert_eq!(resumed.functions().len(), 3);
        assert_eq!(resumed.history().len(), 4);
        assert_eq!(resumed.history()[0].exit, stopped.history()[0].exit);
        assert_eq!(resumed.history()[0].function, stopped.history()[0].function);
        assert_eq!(
            resumed.history()[0]
                .timestamp
                .as_ref()
                .unwrap()
                .checked_elapsed_since(stopped.history()[0].timestamp.as_ref().unwrap()),
            Ok(std::time::Duration::ZERO)
        );
        assert_eq!(resumed.status.fault, None);
        let restarted = snapshots[2].snapshot();
        assert_eq!(
            (
                restarted.status.completed,
                restarted.status.control_stopped,
                restarted.status.active
            ),
            (1, 0, 0)
        );
        assert_eq!(restarted.functions().len(), 1);
        assert_eq!(restarted.history().len(), 2);
        assert_eq!(restarted.status.fault, None);
    }

    #[test]
    fn managed_placement_setup_uses_installed_parallel_ledger_and_is_failure_atomic() {
        let ledger = ManagedHostEffectLedger::new_with_epoch(16 * 1024, 9);
        let mut first = RunMatSession::with_options(false, false).unwrap();
        let mut second = RunMatSession::with_options(false, false).unwrap();
        first.install_parallel_service(Rc::new(ManagedAllocation(ledger.clone())));
        second.install_parallel_service(Rc::new(ManagedAllocation(ledger.clone())));
        let capacity = runmat_accelerate::placement::ManagedPlacementCapacity {
            in_flight_slots: 1,
            feedback_series: 1,
            signature_bytes_per_series: 1024,
        };
        first
            .install_managed_host_effect_placement(capacity)
            .expect("one preallocated slot on first session");
        let charged = ledger.snapshot().live_reserved_bytes;
        assert!(charged > 0);
        second
            .install_managed_host_effect_placement(capacity)
            .expect("independent session shares the ledger, not slot identity");
        assert_eq!(ledger.snapshot().live_reserved_bytes, charged * 2);
        let prior = first.placement_session.clone();
        let error = first
            .install_managed_host_effect_placement(
                runmat_accelerate::placement::ManagedPlacementCapacity {
                    in_flight_slots: usize::MAX,
                    ..capacity
                },
            )
            .expect_err("unrepresentable backing must not replace placement");
        assert_eq!(
            error.identifier(),
            Some("RunMat:Placement:InsufficientResourceEvidence")
        );
        assert!(Rc::ptr_eq(&prior, &first.placement_session));
        assert_eq!(ledger.snapshot().live_reserved_bytes, charged * 2);
        drop(prior);
        drop(first);
        assert_eq!(ledger.snapshot().live_reserved_bytes, charged);
        drop(second);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }

    #[test]
    fn host_resource_installation_preserves_parallel_and_placement_ports() {
        let mut session = RunMatSession::with_options(false, false).unwrap();
        let ledger = ManagedHostEffectLedger::new_with_epoch(16, 5);
        let parallel: Rc<dyn RuntimeParallelService> = Rc::new(ManagedAllocation(ledger.clone()));
        session.install_parallel_service(parallel.clone());
        let previous_placement = session
            .runtime_context()
            .service_ports()
            .placement()
            .cloned();
        let resources: Rc<dyn RuntimeHostEffectResourceService> = Rc::new(NoEvidence);
        session.install_host_effect_resource_service(resources.clone());
        let ports = session.runtime_context().service_ports();
        assert!(Rc::ptr_eq(ports.parallel().unwrap(), &parallel));
        assert!(Rc::ptr_eq(
            ports.host_effect_resources().unwrap(),
            &resources
        ));
        assert_eq!(
            ports
                .parallel()
                .unwrap()
                .managed_host_effect_ledger()
                .unwrap()
                .snapshot()
                .capacity_bytes,
            16
        );
        if let Some(previous) = previous_placement {
            assert!(Rc::ptr_eq(ports.placement().unwrap(), &previous));
        }
    }

    #[test]
    fn rebind_preserves_same_managed_owner_and_invalidates_only_this_session() {
        let mut session = RunMatSession::with_options(false, false).unwrap();
        let first = ManagedHostEffectLedger::new_with_epoch(16, 5);
        session.install_parallel_service(Rc::new(ManagedAllocation(first.clone())));
        let claim = first.reserve_stage(8).expect("original session owner");
        session.install_parallel_service(Rc::new(ManagedAllocation(first.clone())));
        assert!(first.snapshot().current);
        assert_eq!(first.snapshot().free_bytes(), 8);

        let replacement = ManagedHostEffectLedger::new_with_epoch(16, 6);
        session.install_parallel_service(Rc::new(ManagedAllocation(replacement.clone())));
        assert!(first.snapshot().current);
        assert_eq!(first.snapshot().live_reserved_bytes, 8);
        assert!(first.reserve_stage(1).is_ok());
        assert!(replacement.reserve_stage(16).is_ok());
        drop(claim);
        assert_eq!(first.snapshot().live_reserved_bytes, 0);
    }

    #[test]
    fn one_session_rebind_does_not_revoke_another_sessions_shared_ledger() {
        let shared = ManagedHostEffectLedger::new_with_epoch(16, 5);
        let mut first = RunMatSession::with_options(false, false).unwrap();
        let mut second = RunMatSession::with_options(false, false).unwrap();
        first.install_parallel_service(Rc::new(ManagedAllocation(shared.clone())));
        second.install_parallel_service(Rc::new(ManagedAllocation(shared.clone())));
        let second_claim = shared.reserve_stage(8).expect("other session claim");

        first.install_parallel_service(Rc::new(ManagedAllocation(
            ManagedHostEffectLedger::new_with_epoch(16, 6),
        )));
        assert!(shared.snapshot().current);
        assert_eq!(
            second
                .runtime_context()
                .service_ports()
                .parallel()
                .expect("second session owner")
                .placement_resources()
                .memory_available_bytes,
            Some(8)
        );
        let following = shared.reserve_stage(8).expect("second issuer remains live");
        drop(following);
        drop(second_claim);
        assert_eq!(shared.snapshot().live_reserved_bytes, 0);
    }
}

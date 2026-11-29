use super::*;
use std::rc::Rc;

#[path = "run/batch_input.rs"]
mod batch_input;
#[path = "run/command.rs"]
mod command;
#[path = "run/contextual.rs"]
mod contextual;
#[path = "run/phases.rs"]
mod phases;
mod preparation;
mod request_scope;
#[cfg(not(target_arch = "wasm32"))]
mod script_vault;
#[cfg(not(target_arch = "wasm32"))]
pub use script_vault::{ApprovedForegroundScriptVault, ForegroundScriptVaultChallenge};
#[path = "run/selected_class_product.rs"]
mod selected_class_product;
#[path = "run/selected_source_owner.rs"]
mod selected_source_owner;

enum SourceSelection {
    Literal,
    BatchStatement,
    #[cfg(not(target_arch = "wasm32"))]
    CapturedProjectStartup,
    #[cfg(not(target_arch = "wasm32"))]
    ApprovedForegroundVault(ApprovedForegroundScriptVault),
}

#[cfg(not(target_arch = "wasm32"))]
fn entrypoint_target_function(
    assembly: &runmat_hir::HirAssembly,
) -> Option<runmat_hir::FunctionId> {
    assembly
        .entrypoints
        .first()
        .map(|entrypoint| entrypoint.target)
}

#[cfg(not(target_arch = "wasm32"))]
fn mir_local_fact_count_for_entrypoint(
    analysis: &runmat_mir::analysis::AnalysisStore,
    assembly: &runmat_hir::HirAssembly,
) -> usize {
    let function = entrypoint_target_function(assembly)
        .and_then(|function| analysis.function_for_local(function))
        .map(|facts| facts.function);
    analysis.local_value_count(function)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
fn discover_source_catalog(
    source_name: Option<&str>,
) -> Option<runmat_package::DiscoveredSourceSymbols> {
    use runmat_package::discover_source_symbols_from_source_name;
    use std::path::{Path, PathBuf};

    let Ok(cwd) = runmat_filesystem::current_dir() else {
        let source_name = source_name?;
        let source_path = PathBuf::from(source_name);
        if crate::diagnostic_path::host_path_is_absolute(&source_path) {
            let source_cwd = source_path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("/"));
            return discover_source_symbols_from_source_name(source_name, &source_cwd)
                .ok()
                .flatten();
        }
        return None;
    };
    let source_name = source_name?;
    discover_source_symbols_from_source_name(source_name, &cwd)
        .ok()
        .flatten()
}

#[cfg(all(test, not(target_arch = "wasm32")))]
fn discover_known_project_symbols(source_name: Option<&str>) -> HashSet<String> {
    discover_source_catalog(source_name)
        .map(|catalog| catalog.symbols)
        .unwrap_or_default()
}

impl RunMatSession {
    pub(super) fn configure_debugger_source_service(&self) {
        use runmat_parser::debugger::{
            parse_debug_stop_request, DebugStopLocation, DebugStopRequest,
        };
        use runmat_runtime::debug_context::{
            breakpoints::EventBreakpoint, DebuggerCommand, SavedBreakpoint,
        };
        let compat = self.compat_mode;
        let awaits = self.top_level_await_enabled;
        let project = self.project_handoff.clone();
        self.runtime_context
            .set_debugger_command_handler(Some(Rc::new(move |runtime, command| {
                let project = project.clone();
                Box::pin(async move {
                    let (words, event_enabled) = match command {
                        DebuggerCommand::Words(words) => (words, true),
                        DebuggerCommand::ClearEvent(words) => (words, false),
                        DebuggerCommand::ClearFile { file, location } => {
                            let mut words = vec!["in", file.as_str()];
                            if let Some(location) = location.as_deref() { words.extend(["at", location]); }
                            let DebugStopRequest::File { target, location: selected, .. } =
                                parse_debug_stop_request(&words, ParserOptions::new(compat)).map_err(|error| {
                                    build_runtime_error(format!("dbclear: {error}")).with_identifier("RunMat:dbclear:InvalidInput").build()
                                })?
                            else { return Err(build_runtime_error("dbclear requires a file").with_identifier("RunMat:dbclear:InvalidInput").build()) };
                            if location.is_some() {
                                let unit = compile_debugger_unit(&runtime, target.path, compat, awaits, project.as_ref()).await?;
                                let (_, site) = unit.prepare_debugger_breakpoint(&runtime, target.function_path, selected)?;
                                runtime.remove_source_breakpoint(&site);
                            } else {
                                let source = runmat_runtime::builtins::io::repl_fs::run::resolve_debuggable_source(&runtime, target.path).await?;
                                let path = runmat_runtime::builtins::common::fs::path_to_string(&source.path);
                                runtime.clear_source_breakpoints(Some(&path), target.function_path);
                            }
                            return Ok(());
                        }
                        DebuggerCommand::Restore(saved) => {
                            let mut compiled = HashMap::new();
                            let mut sites = Vec::with_capacity(saved.len());
                            let mut events = Vec::new();
                            for record in &saved {
                                let item = match record {
                                    SavedBreakpoint::File(item) => item,
                                    SavedBreakpoint::Event(event) => { events.push(event.clone()); continue; }
                                };
                                let unit = match compiled.entry(item.file.as_str()) {
                                    std::collections::hash_map::Entry::Occupied(entry) => {
                                        entry.into_mut()
                                    }
                                    std::collections::hash_map::Entry::Vacant(entry) => entry
                                        .insert(
                                            compile_debugger_unit(
                                                &runtime,
                                                &item.file,
                                                compat,
                                                awaits,
                                                project.as_ref(),
                                            )
                                            .await?,
                                        ),
                                };
                                let location = match item.anonymous {
                                    Some(ordinal) => DebugStopLocation::Anonymous {
                                        line: item.line,
                                        ordinal,
                                    },
                                    None => DebugStopLocation::Line(item.line),
                                };
                                let (_, site) =
                                    unit.prepare_debugger_breakpoint(&runtime, None, location)?;
                                sites.push((site, item.expression.as_deref()));
                            }
                            runtime.record_source_breakpoints(sites)?;
                            for event in events { runtime.set_event_breakpoint(event, true)?; }
                            return Ok(());
                        }
                    };
                    let words = words.iter().map(String::as_str).collect::<Vec<_>>();
                    let request = parse_debug_stop_request(&words, ParserOptions::new(compat))
                        .map_err(|error| {
                            build_runtime_error(format!("dbstop: {error}"))
                                .with_identifier("RunMat:dbstop:InvalidInput")
                                .build()
                        })?;
                    if let DebugStopRequest::Event(event) = request {
                        use runmat_parser::debugger::DebugStopEvent;
                        use runmat_runtime::debug_context::breakpoints::DebuggerMessageEvent;
                        let event = match event {
                            DebugStopEvent::UnsuppressedOutput => EventBreakpoint::UnsuppressedOutput,
                            DebugStopEvent::Warning(identifier) => EventBreakpoint::Message {
                                kind: DebuggerMessageEvent::Warning,
                                identifier: identifier.map(Arc::from),
                            },
                            DebugStopEvent::Error(identifier) => EventBreakpoint::Message {
                                kind: DebuggerMessageEvent::Error,
                                identifier: identifier.map(Arc::from),
                            },
                            DebugStopEvent::CaughtError(identifier) => EventBreakpoint::Message {
                                kind: DebuggerMessageEvent::CaughtError,
                                identifier: identifier.map(Arc::from),
                            },
                            DebugStopEvent::Nonfinite => EventBreakpoint::Nonfinite,
                        };
                        runtime.set_event_breakpoint(event, event_enabled)?;
                        return Ok(());
                    }
                    let DebugStopRequest::File {
                        target,
                        location,
                        condition,
                    } = request
                    else {
                        unreachable!("event handled above");
                    };
                    if !event_enabled {
                        return Err(build_runtime_error("dbclear if requires an event")
                            .with_identifier("RunMat:dbclear:InvalidInput").build());
                    }
                    let unit = compile_debugger_unit(
                        &runtime,
                        target.path,
                        compat,
                        awaits,
                        project.as_ref(),
                    )
                    .await?;
                    unit.register_debugger_breakpoint(
                        &runtime,
                        target.function_path,
                        location,
                        condition,
                    )?;
                    Ok(())
                })
            })));
    }

    pub(super) fn configure_dynamic_function_services(&self) {
        self.configure_debugger_source_service();
        #[cfg(not(target_arch = "wasm32"))]
        self.runtime_context
            .set_native_name_observer(Some(self.mex_runtime.name_observer()));
        let dynamic_environment = Rc::new(super::dynamic::DynamicFunctionEnvironment {
            compat: self.compat_mode,
            selected_parallel_plugin_source: self.selected_parallel_plugin_source.clone(),
            top_level_await_enabled: self.top_level_await_enabled,
            cache: Rc::clone(&self.dynamic_function_cache),
            project_handoff: self.project_handoff.clone(),
            source_evaluator: Rc::clone(&self.source_evaluator),
            #[cfg(not(target_arch = "wasm32"))]
            mex_runtime: std::rc::Rc::clone(&self.mex_runtime),
        });
        #[cfg(not(target_arch = "wasm32"))]
        self.program_service
            .set_build_tool_environment(&dynamic_environment);
        let class_environment = dynamic_environment.clone();
        let class_resolver: std::rc::Rc<runmat_runtime::context::CurrentClassProductResolver> =
            std::rc::Rc::new(move |runtime, class| {
                let environment = Rc::clone(&class_environment);
                runmat_runtime::context::admit_current_class_product_with(
                    &runtime.clone(),
                    move || {
                        super::dynamic::resolve_current_class_product(runtime, class, environment)
                    },
                )
            });
        self.runtime_context
            .set_current_class_product_resolver(Some(class_resolver));
        let loader: std::rc::Rc<runmat_runtime::user_functions::DynamicFunctionLoader> =
            std::rc::Rc::new(
                move |runtime, name, args, requested_outputs, phase, input_callsite| {
                    let environment = Rc::clone(&dynamic_environment);
                    runmat_runtime::execution::admit_dynamic_function_load_with(
                        &runtime.clone(),
                        move || {
                            super::dynamic::load_dynamic_function(
                                runtime,
                                name,
                                args,
                                requested_outputs,
                                phase,
                                input_callsite,
                                environment,
                            )
                        },
                    )
                },
            );
        self.runtime_context
            .set_dynamic_function_loader(Some(loader));

        let dynamic_function_cache = Rc::clone(&self.dynamic_function_cache);
        #[cfg(not(target_arch = "wasm32"))]
        let mex_runtime = std::rc::Rc::clone(&self.mex_runtime);
        let clearer: std::rc::Rc<runmat_runtime::user_functions::DynamicFunctionClearer> =
            std::rc::Rc::new(move |runtime, request| {
                let dynamic_function_cache = Rc::clone(&dynamic_function_cache);
                #[cfg(not(target_arch = "wasm32"))]
                let mex_runtime = std::rc::Rc::clone(&mex_runtime);
                runmat_runtime::execution::admit_domain_continuation_with(
                    &runtime.clone(),
                    move || async move {
                        if !matches!(
                        request,
                        runmat_runtime::user_functions::DynamicFunctionClearRequest::NativeExtensions
                    ) {
                        match &request {
                            runmat_runtime::user_functions::DynamicFunctionClearRequest::All => {
                                dynamic_function_cache.clear();
                            }
                            runmat_runtime::user_functions::DynamicFunctionClearRequest::Named(
                                name,
                            ) => {
                                dynamic_function_cache.clear_named(name);
                            }
                            runmat_runtime::user_functions::DynamicFunctionClearRequest::NativeExtensions => {}
                        }
                    }
                        #[cfg(not(target_arch = "wasm32"))]
                        mex_runtime
                            .clear_gracefully(&request, runtime.clone())
                            .await?;
                        // A successful typed function clear invalidates its
                        // selected session's persistent bindings. Do this after
                        // fallible module retirement so a failed clear cannot
                        // erase live function state.
                        let authority = runtime.session_variable_authority();
                        match &request {
                        runmat_runtime::user_functions::DynamicFunctionClearRequest::All => {
                            authority.clear_all_persistents()?;
                        }
                        runmat_runtime::user_functions::DynamicFunctionClearRequest::Named(name) => {
                            authority.clear_persistent_function(name)?;
                        }
                        runmat_runtime::user_functions::DynamicFunctionClearRequest::NativeExtensions => {}
                    }
                        Ok(())
                    },
                )
            });
        self.runtime_context
            .set_dynamic_function_clearer(Some(clearer));

        let refresh_cache = Rc::clone(&self.dynamic_function_cache);
        let refresher: std::rc::Rc<runmat_runtime::user_functions::DynamicFunctionRefresher> =
            std::rc::Rc::new(move |runtime, _request| {
                let cache = Rc::clone(&refresh_cache);
                runmat_runtime::execution::admit_domain_continuation_with(
                    &runtime.clone(),
                    move || async move {
                        // This refresh is one invocation-owned cache mutation.
                        // Yield/cancel before changing either revision or entries;
                        // the two mutations then form one short synchronous step.
                        runtime
                            .cpu_cooperation()
                            .checkpoint(1)
                            .await
                            .map_err(|source| source.into_runtime_error())?;
                        // RunMat has one live source cache, not a separate persisted
                        // matlabroot/toolbox cache. All four public requests refresh
                        // its lookup revision and compiled source entries; none
                        // unload a MEX module or clear workspace values.
                        if let Some(path) = runtime.search_path() {
                            path.refresh_generation().map_err(|source| {
                                build_runtime_error(format!("rehash: {source}"))
                                    .with_builtin("rehash")
                                    .with_source(source)
                                    .build()
                            })?;
                        }
                        cache.clear();
                        Ok(())
                    },
                )
            });
        self.runtime_context
            .set_dynamic_function_refresher(Some(refresher));
    }

    async fn run(
        &mut self,
        input: &str,
        return_original_error: bool,
        #[cfg(not(target_arch = "wasm32"))] vault: Option<ApprovedForegroundScriptVault>,
    ) -> std::result::Result<
        runmat_runtime::execution::RootedResult<crate::abi::ExecutionOutcome>,
        RunError,
    > {
        self.runtime_context = self.runtime_context.clone().with_fresh_plot_receipts();
        self.configure_runtime_context();
        let runtime = self
            .runtime_context
            .clone()
            .with_cancellation_token(self.runtime_context.cancellation());
        runtime
            .scope(self.run_in_context(
                input,
                return_original_error,
                #[cfg(not(target_arch = "wasm32"))]
                vault,
            ))
            .await
    }

    fn run_in_context<'a>(
        &'a mut self,
        input: &'a str,
        return_original_error: bool,
        #[cfg(not(target_arch = "wasm32"))] vault: Option<ApprovedForegroundScriptVault>,
    ) -> impl std::future::Future<
        Output = std::result::Result<
            runmat_runtime::execution::RootedResult<crate::abi::ExecutionOutcome>,
            RunError,
        >,
    > + 'a {
        runmat_runtime::execution::after_result(
            contextual::prepare(
                self,
                input,
                return_original_error,
                #[cfg(not(target_arch = "wasm32"))]
                vault,
                #[cfg(not(target_arch = "wasm32"))]
                false,
            ),
            contextual::execute,
        )
    }
    /// Execute a structured runtime/workspace ABI request.
    pub async fn execute_request(
        &mut self,
        request: crate::abi::ExecutionRequest,
    ) -> crate::abi::ExecutionResponse {
        self.execute_request_selected(request, SourceSelection::Literal)
            .await
    }

    /// Project startup consumes the original language failure, rather than
    /// reconstructing it from the host-facing, namespaced diagnostic.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) async fn execute_captured_project_startup(
        &mut self,
        request: crate::abi::ExecutionRequest,
    ) -> crate::abi::ExecutionResponse {
        self.execute_request_selected(request, SourceSelection::CapturedProjectStartup)
            .await
    }

    /// Execute one approved local script in a fresh, foreground host session
    /// that does not automatically export workspace data or record history.
    /// The grant is passed out of band and consumed by this invocation.
    #[cfg(not(target_arch = "wasm32"))]
    pub async fn execute_request_with_approved_script_vault(
        &mut self,
        request: crate::abi::ExecutionRequest,
        vault: ApprovedForegroundScriptVault,
    ) -> crate::abi::ExecutionResponse {
        if let Err(error) = self
            .check_foreground_script_vault_host(&request)
            .and_then(|()| vault.check_owner(self.runtime_context.local_identity(), &request))
        {
            return crate::abi::ExecutionResponse {
                dependency_lock: None,
                source_context: unresolved_source_context(&request.source),
                result: Err(error),
            };
        }
        self.execute_request_selected(request, SourceSelection::ApprovedForegroundVault(vault))
            .await
    }

    /// Execute a startup statement. A bare filename stem can select a script
    /// or a zero-argument function through this session's ordered search path.
    pub async fn execute_batch_request(
        &mut self,
        request: crate::abi::ExecutionRequest,
    ) -> crate::abi::ExecutionResponse {
        self.execute_request_selected(request, SourceSelection::BatchStatement)
            .await
    }

    async fn execute_request_selected(
        &mut self,
        request: crate::abi::ExecutionRequest,
        selection: SourceSelection,
    ) -> crate::abi::ExecutionResponse {
        self.execute_request_at_selected_owner(
            request,
            selection,
            #[cfg(target_arch = "wasm32")]
            None,
        )
        .await
    }

    #[cfg(target_arch = "wasm32")]
    pub(super) async fn execute_request_with_browser_input_owner(
        &mut self,
        request: crate::abi::ExecutionRequest,
        app_input: Option<super::host_services::WebAppExecutionInputPublisher>,
    ) -> crate::abi::ExecutionResponse {
        self.execute_request_at_selected_owner(request, SourceSelection::Literal, app_input)
            .await
    }

    async fn execute_request_at_selected_owner(
        &mut self,
        request: crate::abi::ExecutionRequest,
        selection: SourceSelection,
        #[cfg(target_arch = "wasm32")] app_input: Option<
            super::host_services::WebAppExecutionInputPublisher,
        >,
    ) -> crate::abi::ExecutionResponse {
        let _admission = self.admit_execution(None);
        #[cfg(not(target_arch = "wasm32"))]
        {
            let local_tasks = self.local_tasks.clone();
            // The driver rejects admission before polling its child. Keep the
            // request outside that child until admission so an error can
            // report its source without copying source text on the hot path.
            let mut request = Some(request);
            return match local_tasks
                .participate_foreground(async {
                    self.execute_request_with_cleanup(
                        request.take().expect("execution request polled only once"),
                        selection,
                    )
                    .await
                })
                .await
            {
                Ok(response) => response,
                Err(error) => crate::abi::ExecutionResponse {
                    dependency_lock: None,
                    source_context: unresolved_source_context(
                        &request
                            .as_ref()
                            .expect("rejected foreground request was not polled")
                            .source,
                    ),
                    result: Err(RunError::Runtime(error)),
                },
            };
        }
        #[cfg(target_arch = "wasm32")]
        {
            if let Some(publish) = app_input {
                let failure_context = unresolved_source_context(&request.source);
                let failure = |error| crate::abi::ExecutionResponse {
                    dependency_lock: None,
                    source_context: failure_context,
                    result: Err(RunError::Runtime(error)),
                };
                let Some(queue) = self.graphics_callbacks.clone() else {
                    return failure(
                        build_runtime_error("no selected Browser app input owner")
                            .with_identifier("RunMat:graphics:WebInputUnavailable")
                            .build(),
                    );
                };
                let runtime = self
                    .runtime_context
                    .clone()
                    .with_cancellation_token(_admission.token());
                if !runtime.service_ports().supports_web_app_execution_input() {
                    return failure(
                        build_runtime_error(
                            "the selected Browser host does not provide foreground app input",
                        )
                        .with_identifier("RunMat:graphics:WebInputUnavailable")
                        .build(),
                    );
                }
                let owning_runtime = runtime.clone();
                return match queue
                    .drive_execution_with_host_input(&runtime, move |ingress| async move {
                        let _input = super::host_services::WebAppExecutionInputOwner::publish(
                            owning_runtime,
                            ingress,
                            publish,
                        )?;
                        Ok(self.execute_request_with_cleanup(request, selection).await)
                    })
                    .await
                {
                    Ok(Ok(response)) => response,
                    Ok(Err(error)) => failure(error),
                    Err(error) => failure(error.into_runtime_error()),
                };
            }
            self.execute_request_with_cleanup(request, selection).await
        }
    }

    async fn execute_request_with_cleanup(
        &mut self,
        request: crate::abi::ExecutionRequest,
        selection: SourceSelection,
    ) -> crate::abi::ExecutionResponse {
        let command_start = Instant::now();
        let profiling_root = self.admit_command_profiling();
        let receipt = self
            .runtime_context
            .command_profiling()
            .cloned()
            .expect("admitted command");
        let mut response = runmat_execution::profiling::observe_command_future(
            receipt,
            self.execute_request_and_cleanup(request, selection),
        )
        .await;
        // The owned future and its final selected poll/drop scope have retired
        // before the sole root publishes an immutable CPU snapshot.
        if let Some(admission) = profiling_root {
            let canonical_device_route = admission.canonical_device_route
                && self
                    .runtime_context
                    .command_device_access()
                    .is_some_and(|access| !access.has_raw_export())
                && self
                    .runtime_context
                    .service_ports()
                    .same_device_route_owners(&self.canonical_device_route_ports);
            self.observe_command_device_time_at_seal(&admission.root);
            let snapshot = admission.root.seal();
            let command_wall_ms = command_start.elapsed().as_millis() as u64;
            response.result = response.result.and_then(|outcome| {
                outcome.try_map_owned(
                    |mut outcome| {
                        outcome.profiling = Some(execution_profiling(
                            command_wall_ms,
                            &snapshot,
                            canonical_device_route,
                        ));
                        Ok::<_, RunError>(outcome)
                    },
                    |error| RunError::Runtime(error.into_runtime_error()),
                )
            });
        }
        response
    }

    async fn execute_request_and_cleanup(
        &mut self,
        request: crate::abi::ExecutionRequest,
        selection: SourceSelection,
    ) -> crate::abi::ExecutionResponse {
        let _input = self.install_lifecycle_input();
        let mut response = self.execute_request_inner(request, selection).await;
        if let Err(error) = self.lifecycle_host.service_safepoint(&self.runtime_context) {
            if response
                .result
                .as_ref()
                .is_ok_and(|outcome| !outcome.has_errors())
            {
                response.result = Err(RunError::Runtime(error));
            } else {
                tracing::warn!(%error, "cleanup safepoint failed after an execution error");
            }
        }
        if let Err(error) = self
            .lifecycle_host
            .drain_gracefully(&self.runtime_context)
            .await
        {
            if response
                .result
                .as_ref()
                .is_ok_and(|outcome| !outcome.has_errors())
            {
                response.result = Err(RunError::Runtime(error));
            } else {
                tracing::warn!(%error, "cleanup callback failed after an execution error");
            }
        }
        response
    }

    async fn execute_request_inner(
        &mut self,
        mut request: crate::abi::ExecutionRequest,
        selection: SourceSelection,
    ) -> crate::abi::ExecutionResponse {
        let requested_outputs = request.requested_outputs;
        #[cfg(not(target_arch = "wasm32"))]
        let return_original_error = matches!(&selection, SourceSelection::CapturedProjectStartup);
        #[cfg(target_arch = "wasm32")]
        let return_original_error = false;
        if let Err(error) = self.ensure_user_path_hydrated().await {
            return crate::abi::ExecutionResponse {
                dependency_lock: None,
                source_context: unresolved_source_context(&request.source),
                result: Err(error),
            };
        }
        if !self.product_settings_applied {
            // Session start applies matlab.commandwindow display settings and
            // the matlab.general.randomnumbers default generator.
            self.product_settings_applied = true;
            if let Err(error) =
                runmat_runtime::context::apply_session_start(&self.runtime_context).await
            {
                return crate::abi::ExecutionResponse {
                    dependency_lock: None,
                    source_context: unresolved_source_context(&request.source),
                    result: Err(RunError::Runtime(
                        runmat_runtime::context::settings_service_error(error),
                    )),
                };
            }
        }
        let mut named_function = None;
        if matches!(selection, SourceSelection::BatchStatement) {
            match batch_input::resolve(
                &self.runtime_context,
                &request.source,
                request.compatibility,
            )
            .await
            {
                Ok(Some(source)) => {
                    request.source = source.input;
                    named_function = source.function;
                }
                Ok(None) => {}
                Err(error) => {
                    return crate::abi::ExecutionResponse {
                        dependency_lock: None,
                        source_context: unresolved_source_context(&request.source),
                        result: Err(RunError::Runtime(error)),
                    };
                }
            }
        }
        let resolved = match source_input_text(request.source.clone()).await {
            Ok(resolved) => resolved,
            Err(err) => {
                return crate::abi::ExecutionResponse {
                    dependency_lock: None,
                    source_context: unresolved_source_context(&request.source),
                    result: Err(err),
                };
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let vault = match selection {
            SourceSelection::ApprovedForegroundVault(vault) => {
                if let Err(error) = vault.check_source(&request, &resolved) {
                    return crate::abi::ExecutionResponse {
                        dependency_lock: None,
                        source_context: crate::abi::ExecutionSourceContext {
                            name: resolved.display_name,
                            text: Some(resolved.text),
                            identity: None,
                        },
                        result: Err(error),
                    };
                }
                Some(vault)
            }
            _ => None,
        };
        let mut scope = match request_scope::RequestExecutionScope::for_request(
            self, &request, &resolved,
        )
        .await
        {
            Ok(scope) => scope,
            Err(error) => {
                return crate::abi::ExecutionResponse {
                    dependency_lock: None,
                    source_context: crate::abi::ExecutionSourceContext {
                        name: resolved.display_name,
                        text: Some(resolved.text),
                        identity: None,
                    },
                    result: Err(error),
                };
            }
        };
        let session = scope.session();
        let source_identity = session.active_source_identity.clone();

        let result = match named_function {
            Some(function) => session.run_batch_function(&resolved.text, function).await,
            None => {
                session
                    .run(
                        &resolved.text,
                        return_original_error,
                        #[cfg(not(target_arch = "wasm32"))]
                        vault,
                    )
                    .await
            }
        };
        drop(scope);

        crate::abi::ExecutionResponse {
            dependency_lock: None,
            source_context: crate::abi::ExecutionSourceContext {
                name: resolved.display_name,
                text: Some(resolved.text),
                identity: source_identity,
            },
            result: result.and_then(|outcome| {
                outcome.try_map_owned(
                    |outcome| apply_requested_output_policy(outcome, &requested_outputs),
                    |error| RunError::Runtime(error.into_runtime_error()),
                )
            }),
        }
    }

    #[tracing::instrument(
        name = "runtime.execute",
        skip_all,
        fields(input_len = input.len(), verbose = self.verbose)
    )]
    fn execute_internal<'a>(
        &'a mut self,
        input: &'a str,
        preserve_layout_var_names: bool,
        return_original_error: bool,
        #[cfg(not(target_arch = "wasm32"))] vault: Option<ApprovedForegroundScriptVault>,
    ) -> impl std::future::Future<Output = std::result::Result<SessionExecution, RunError>> + 'a
    {
        // Attach the span when constructing the request-owned future. An
        // async instrument wrapper otherwise reserves its full construction
        // frame during every nested interpreter poll.
        tracing::Instrument::instrument(
            self.execute_internal_inner(
                input,
                preserve_layout_var_names,
                return_original_error,
                #[cfg(not(target_arch = "wasm32"))]
                vault,
            ),
            tracing::Span::current(),
        )
    }

    fn execute_internal_inner<'a>(
        &'a mut self,
        input: &'a str,
        preserve_layout_var_names: bool,
        return_original_error: bool,
        #[cfg(not(target_arch = "wasm32"))] vault: Option<ApprovedForegroundScriptVault>,
    ) -> impl std::future::Future<Output = std::result::Result<SessionExecution, RunError>> + 'a
    {
        runmat_runtime::execution::after_result(
            self.prepare_command(
                input,
                preserve_layout_var_names,
                return_original_error,
                #[cfg(not(target_arch = "wasm32"))]
                vault,
            ),
            command::run,
        )
    }

    /// Interpret bytecode with persistent variable context
    async fn interpret_with_context(
        &mut self,
        unit: &crate::ExecutableUnit,
        bytecode: &runmat_vm::Bytecode,
        variable_array: runmat_vm::InterpreterVars,
        runtime: runmat_runtime::context::RuntimeContext,
        admission: Option<runmat_vm::PendingWorkspaceAdmission>,
    ) -> runmat_vm::WorkspaceInterpreterOutcome {
        // A BuildTool continuation may borrow the exact foreground
        // interpreter's source scope. It does not borrow this session again.
        #[cfg(not(target_arch = "wasm32"))]
        let _build_tool_frame =
            if self.foreground_script_host && !unit.has_local_script_vault_code() {
                self.program_service
                    .enter_foreground_build_tool(unit, &runtime)
            } else {
                None
            };
        let source_name = self.current_source_name().to_string();
        let dynamic_admission = Some(self.source_evaluator.dynamic_admission_port());
        if runtime.has_source_breakpoints() && self.current_source_fullpath_name().is_some() {
            match prepare_script_debugger(unit, bytecode, &runtime) {
                Ok(Some(prepared)) => {
                    return prepared
                        .execute_with_workspace(
                            variable_array,
                            Some(&source_name),
                            admission,
                            dynamic_admission,
                        )
                        .await
                }
                Ok(None) => {}
                Err(error) => {
                    return runmat_vm::WorkspaceInterpreterOutcome {
                        outcome: Err(error),
                        workspace: None,
                    }
                }
            }
        }
        runmat_vm::interpret_workspace(
            bytecode,
            variable_array,
            Some(source_name.as_str()),
            runtime,
            admission,
            dynamic_admission,
        )
        .await
    }

    fn abi_workspace_upserts(
        &self,
        workspace_names: Vec<String>,
    ) -> std::result::Result<Vec<crate::abi::WorkspaceBindingValue>, RunError> {
        let workspace = self.logical_workspace_values().map_err(RunError::Runtime)?;
        let mut workspace_names = workspace_names;
        workspace_names.sort();
        workspace_names.dedup();
        let mut upserts = Vec::new();
        for name in workspace_names {
            let Some(value) = workspace.get(&name) else {
                continue;
            };
            let key = self
                .admitted_workspace_binding_key(&name)
                .map_err(RunError::Runtime)?;
            upserts.push(crate::abi::WorkspaceBindingValue {
                key,
                name: runmat_hir::BindingName(name),
                value: value.clone(),
            });
        }
        Ok(upserts)
    }

    fn abi_workspace_removals(
        &self,
        previous_workspace_bindings: HashMap<String, crate::abi::WorkspaceBindingKey>,
        include_missing_names: bool,
    ) -> std::result::Result<(Vec<crate::abi::WorkspaceBindingRemoval>, bool), RunError> {
        let workspace = self.logical_workspace_names().map_err(RunError::Runtime)?;
        let mut removed_names = false;
        let mut removed = previous_workspace_bindings
            .into_iter()
            .filter(|(name, previous_key)| {
                if !workspace.contains(name) {
                    removed_names |= include_missing_names;
                    return include_missing_names;
                }
                self.workspace_bindings
                    .borrow()
                    .get(name.as_str())
                    .map(|binding| &binding.key)
                    .is_some_and(|current_key| current_key != previous_key)
            })
            .collect::<Vec<_>>();
        removed.sort_by(|left, right| left.0.cmp(&right.0));
        Ok((
            removed
                .into_iter()
                .map(|(name, key)| crate::abi::WorkspaceBindingRemoval {
                    key,
                    name: runmat_hir::BindingName(name),
                })
                .collect(),
            removed_names,
        ))
    }
}

async fn compile_debugger_unit(
    runtime: &runmat_runtime::context::RuntimeContext,
    file: &str,
    compat: runmat_parser::CompatMode,
    awaits: bool,
    project: Option<&runmat_package::FrozenProjectHandoff>,
) -> Result<crate::ExecutableUnit, RuntimeError> {
    runtime
        .cpu_cooperation()
        .await_cancellable(runtime.scope(super::dynamic::compile_debugger_source(
            runtime, file, compat, awaits, project,
        )))
        .await
        .map_err(|error| error.into_runtime_error())?
}

pub(super) fn prepare_script_debugger<'a>(
    unit: &crate::ExecutableUnit,
    bytecode: &'a runmat_vm::Bytecode,
    runtime: &runmat_runtime::context::RuntimeContext,
) -> Result<Option<runmat_vm::PreparedScriptStatementStop<'a>>, RuntimeError> {
    let invalid = |message: String| {
        build_runtime_error(message)
            .with_identifier("RunMat:Debug:StatementStopUnavailable")
            .build()
    };
    let owner = unit.selected_source_owner(runtime).map_err(invalid)?;
    if !runtime.has_source_breakpoints_in(&owner) {
        return Ok(None);
    }
    let (runmat_execution::ExecutableEntrypointKind::Script, Some(body)) =
        unit.entrypoint_identity(None).map_err(invalid)?
    else {
        return Ok(None);
    };
    let origin = runmat_execution::FunctionBindingOrigin::from_revision(
        &unit.revision().program_revision,
        body,
    )
    .map_err(|error| invalid(error.to_string()))?;
    runmat_vm::prepare_active_script_stop(runtime, &owner, bytecode, origin)
}

fn apply_requested_output_policy(
    mut outcome: crate::abi::ExecutionOutcome,
    requested_outputs: &runmat_hir::RequestedOutputCount,
) -> Result<crate::abi::ExecutionOutcome, RunError> {
    use crate::abi::RuntimeFlow;
    use runmat_hir::RequestedOutputCount;
    use runmat_value::{ValueSequence, ValueSequenceKind};

    let flow = match outcome.flow {
        RuntimeFlow::DynamicList(handle) => {
            outcome.flow = match requested_outputs {
                RequestedOutputCount::Zero | RequestedOutputCount::Exactly(0) => {
                    RuntimeFlow::NoValue
                }
                _ => RuntimeFlow::DynamicList(handle),
            };
            return Ok(outcome);
        }
        RuntimeFlow::NoValue => Ok(ValueSequence::empty()),
        RuntimeFlow::Single(value) => ValueSequence::single(value),
        RuntimeFlow::OutputList(values) => ValueSequence::from_output_storage(values),
    }
    .map_err(runmat_runtime::sequence::sequence_error_to_runtime)
    .map_err(RunError::Runtime)?;

    outcome.flow = match requested_outputs {
        RequestedOutputCount::Zero => RuntimeFlow::NoValue,
        RequestedOutputCount::One => first_runtime_flow_value(flow)?,
        RequestedOutputCount::Exactly(count) => {
            if *count == 0 {
                RuntimeFlow::NoValue
            } else if *count == 1 {
                first_runtime_flow_value(flow)?
            } else {
                let mut values = flow.into_output_storage();
                values.truncate(*count);
                RuntimeFlow::OutputList(values)
            }
        }
        RequestedOutputCount::CurrentFunctionNargout
        | RequestedOutputCount::DestinationSequenceCardinality => match flow.kind() {
            ValueSequenceKind::Single => first_runtime_flow_value(flow)?,
            ValueSequenceKind::CommaSeparated => {
                RuntimeFlow::OutputList(flow.into_output_storage())
            }
        },
    };
    Ok(outcome)
}

fn first_runtime_flow_value(
    sequence: runmat_value::ValueSequence,
) -> Result<crate::abi::RuntimeFlow, RunError> {
    sequence
        .into_output_storage()
        .try_into_first()
        .map_err(|_| {
            RunError::Runtime(runmat_runtime::sequence::sequence_error_to_runtime(
                runmat_value::ValueSequenceError::SharedOutputStorage,
            ))
        })
        .map(|value| {
            value
                .map(crate::abi::RuntimeFlow::Single)
                .unwrap_or(crate::abi::RuntimeFlow::NoValue)
        })
}

fn resolve_source_identity(
    source: &crate::abi::SourceInput,
    source_text: &str,
) -> Option<crate::abi::SourceIdentity> {
    match source {
        crate::abi::SourceInput::Path(path) => {
            Some(crate::abi::SourceIdentity::PathAndContentHash {
                path: path.clone(),
                hash: source_text_hash(source_text),
            })
        }
        crate::abi::SourceInput::CapturedPath(source) => {
            Some(crate::abi::SourceIdentity::PathAndContentHash {
                path: source.access_path().to_owned(),
                hash: source_text_hash(source_text),
            })
        }
        crate::abi::SourceInput::Text { name, .. } => {
            if name.starts_with('<') {
                None
            } else {
                Some(crate::abi::SourceIdentity::PathAndContentHash {
                    path: name.clone(),
                    hash: source_text_hash(source_text),
                })
            }
        }
    }
}

fn source_text_hash(source_text: &str) -> String {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    source_text.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

pub(super) fn unresolved_source_context(
    source: &crate::abi::SourceInput,
) -> crate::abi::ExecutionSourceContext {
    let name = match source {
        crate::abi::SourceInput::Path(path) => path.clone(),
        crate::abi::SourceInput::Text { name, .. } => name.clone(),
        crate::abi::SourceInput::CapturedPath(source) => source.display_name().to_owned(),
    };
    crate::abi::ExecutionSourceContext {
        name,
        text: match source {
            crate::abi::SourceInput::Text { text, .. } => Some(text.clone()),
            crate::abi::SourceInput::CapturedPath(source) => Some(source.text().to_owned()),
            crate::abi::SourceInput::Path(_) => None,
        },
        identity: None,
    }
}

fn runtime_error_span(error: &runmat_runtime::RuntimeError) -> Option<runmat_hir::Span> {
    error.span.as_ref().map(|span| {
        let start = span.offset();
        runmat_hir::Span {
            start,
            end: start + span.len().max(1),
        }
    })
}

impl RunMatSession {
    fn command_diagnostics(
        &self,
        runtime: &runmat_runtime::context::RuntimeContext,
        mut error: Option<RuntimeError>,
        return_original_error: bool,
    ) -> std::result::Result<Vec<crate::abi::RuntimeDiagnostic>, RunError> {
        let warnings = runmat_runtime::warning_store::take_all();
        let diary_error = runmat_runtime::console::take_diary_error();
        if error.is_none() {
            if let Some(diary_error) = diary_error {
                error = Some(
                    build_runtime_error(format!(
                        "diary: failed to write diary file ({diary_error})"
                    ))
                    .with_identifier("RunMat:diary:IO")
                    .with_source(diary_error)
                    .build(),
                );
            }
        }

        let mut diagnostics = Vec::new();
        if let Some(mut error) = error {
            if return_original_error {
                self.populate_callstack(&mut error, runtime);
                return Err(RunError::Runtime(error));
            }
            self.normalize_error_namespace(&mut error);
            self.populate_callstack(&mut error, runtime);
            diagnostics.push(crate::abi::RuntimeDiagnostic {
                code: error
                    .identifier()
                    .unwrap_or("RunMat:RuntimeError")
                    .to_owned(),
                severity: crate::abi::DiagnosticSeverity::Error,
                message: error.message().to_owned(),
                span: runtime_error_span(&error),
                callstack: if !error.context.call_stack.is_empty() {
                    error.context.call_stack.clone()
                } else {
                    error
                        .context
                        .call_frames
                        .iter()
                        .map(|frame| frame.function.clone())
                        .collect()
                },
                callstack_elided: error.context.call_frames_elided,
            });
        }
        diagnostics.extend(
            warnings
                .iter()
                .map(|warning| crate::abi::RuntimeDiagnostic {
                    code: warning.identifier.clone(),
                    severity: crate::abi::DiagnosticSeverity::Warning,
                    message: warning.message.clone(),
                    span: None,
                    callstack: Vec::new(),
                    callstack_elided: 0,
                }),
        );
        Ok(diagnostics)
    }
}

fn execution_workspace_mapping(bytecode: &runmat_vm::Bytecode) -> HashMap<String, usize> {
    let Some(layout) = &bytecode.layout else {
        return HashMap::new();
    };
    let mut mapping = HashMap::new();
    for entrypoint in layout.entrypoints.values() {
        for export in &entrypoint.exports {
            mapping.insert(export.name.clone(), export.slot.0);
        }
    }
    // The VM compiler reserves later reads of names that a current-workspace
    // eval may create. They are not entrypoint exports yet, but the pending
    // workspace admission must know their exact slots before eval runs; the
    // separate assigned snapshot keeps them unassigned until a real write.
    for slot in &bytecode.initially_unassigned_slots {
        if let Some(name) = bytecode.var_names.get(slot) {
            mapping.insert(name.clone(), *slot);
        }
    }
    mapping
}

fn entry_function(assembly: &runmat_hir::HirAssembly) -> Option<&runmat_hir::HirFunction> {
    let entrypoint = assembly.entrypoints.first()?;
    assembly
        .functions
        .iter()
        .find(|function| function.id == entrypoint.target)
}

fn entry_statement_count(assembly: &runmat_hir::HirAssembly) -> usize {
    entry_function(assembly)
        .map(|function| function.body.statements.len())
        .unwrap_or(0)
}

fn first_entry_statement(assembly: &runmat_hir::HirAssembly) -> Option<&runmat_hir::HirStmt> {
    entry_function(assembly)?.body.statements.first()
}

struct SessionExecution {
    outcome: runmat_runtime::execution::RootedResult<crate::abi::ExecutionOutcome>,
    workspace_snapshot: WorkspaceSnapshot,
}

#[derive(Debug)]
struct ResolvedSourceInput {
    display_name: String,
    fullpath_name: Option<String>,
    #[cfg(not(target_arch = "wasm32"))]
    path_was_canonicalized: bool,
    text: String,
}

async fn source_input_text(
    source: crate::abi::SourceInput,
) -> std::result::Result<ResolvedSourceInput, RunError> {
    match source {
        crate::abi::SourceInput::CapturedPath(source) => {
            let (display_name, access_path, text) = source.into_parts();
            Ok(ResolvedSourceInput {
                display_name,
                fullpath_name: Some(access_path),
                #[cfg(not(target_arch = "wasm32"))]
                path_was_canonicalized: false,
                text,
            })
        }
        crate::abi::SourceInput::Text { name, text } => Ok(ResolvedSourceInput {
            display_name: name,
            fullpath_name: None,
            #[cfg(not(target_arch = "wasm32"))]
            path_was_canonicalized: false,
            text,
        }),
        crate::abi::SourceInput::Path(path) => {
            let resolved = resolve_path_source_input(&path).await?;
            let source_name = crate::diagnostic_path::display_path_for_current_cwd(&resolved);
            // Keep the requested route for presentation, but identify and read
            // the same physical file that source selection and breakpoints use.
            let canonical = runmat_filesystem::canonicalize_async(&resolved).await;
            #[cfg(not(target_arch = "wasm32"))]
            let path_was_canonicalized = canonical.is_ok();
            let source_path = canonical.unwrap_or(resolved);
            let source_fullpath_name = source_path.to_string_lossy().to_string();

            let text = match runmat_runtime::builtins::io::repl_fs::pcode::read_source_text_async(
                &source_path,
            )
            .await
            {
                Ok(text) => text,
                Err(
                    runmat_runtime::builtins::io::repl_fs::pcode::PcodeSourceReadError::InvalidPcode(
                        err,
                    ),
                ) => {
                    return Err(RunError::Runtime(
                        runmat_runtime::builtins::io::repl_fs::pcode::invalid_pcode_runtime_error(
                            format!("{} ({err})", source_path.display()),
                        ),
                    ));
                }
                Err(runmat_runtime::builtins::io::repl_fs::pcode::PcodeSourceReadError::Io(err)) => {
                    return Err(RunError::Runtime(
                        build_runtime_error(format!(
                            "failed to read source path '{}': {err}",
                            source_path.display()
                        ))
                        .with_identifier("RunMat:SourceReadFailed")
                        .with_source(err)
                        .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
                        .build(),
                    ));
                }
            };
            Ok(ResolvedSourceInput {
                display_name: source_name,
                fullpath_name: Some(source_fullpath_name),
                #[cfg(not(target_arch = "wasm32"))]
                path_was_canonicalized,
                text,
            })
        }
    }
}

impl crate::abi::SourceInput {
    /// Read once through the same resolver as Path and retain those exact bytes
    /// for repeated invocations such as benchmark warmup and measured runs.
    pub async fn capture_path(path: impl Into<String>) -> Result<Self, RunError> {
        let resolved = source_input_text(Self::Path(path.into())).await?;
        let access_path = resolved.fullpath_name.ok_or_else(|| {
            RunError::Runtime(
                build_runtime_error("captured path source has no issued access path")
                    .with_identifier("RunMat:ExecutableSourceIdentity")
                    .build(),
            )
        })?;
        Ok(Self::CapturedPath(crate::abi::CapturedPathSource::new(
            resolved.display_name,
            access_path,
            resolved.text,
        )))
    }
}

async fn resolve_path_source_input(
    path: &str,
) -> std::result::Result<std::path::PathBuf, RunError> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use runmat_config::project::resolve_project_source_input_from;
        use std::path::Path;

        let cwd = runmat_filesystem::current_dir().map_err(|err| {
            RunError::Runtime(
                build_runtime_error(format!(
                    "failed to resolve current working directory while resolving source path '{path}': {err}"
                ))
                .with_identifier("RunMat:SourceResolveFailed")
                .with_source(err)
                .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
                .build(),
            )
        })?;

        let source_path = std::path::PathBuf::from(path);
        let candidate = crate::diagnostic_path::resolve_against_base(path, &cwd);

        if runmat_runtime::builtins::common::path_search::path_is_file(&candidate)
            .await
            .map_err(|error| RunError::Runtime(error.into_runtime_error("source resolution")))?
        {
            return runmat_runtime::builtins::io::repl_fs::pcode::prefer_pcode_source_path(
                &candidate,
            )
            .await
            .map_err(|error| RunError::Runtime(error.into_runtime_error("source resolution")));
        }

        if source_path.extension().is_none() {
            for extension in ["p", "m"] {
                let with_ext = candidate.with_extension(extension);
                if runmat_runtime::builtins::common::path_search::path_is_file(&with_ext)
                    .await
                    .map_err(|error| {
                        RunError::Runtime(error.into_runtime_error("source resolution"))
                    })?
                {
                    return runmat_runtime::builtins::io::repl_fs::pcode::prefer_pcode_source_path(
                        &with_ext,
                    )
                    .await
                    .map_err(|error| {
                        RunError::Runtime(error.into_runtime_error("source resolution"))
                    });
                }
            }
        }

        let resolved = resolve_project_source_input_from(&cwd, Path::new(path)).map_err(|err| {
            RunError::Runtime(
                build_runtime_error(format!(
                    "failed to resolve source input '{}' from working directory {}: {}",
                    path,
                    cwd.display(),
                    err
                ))
                .with_identifier("RunMat:EntrypointResolveFailed")
                .build(),
            )
        })?;
        let resolved = if resolved.is_absolute() {
            resolved
        } else {
            cwd.join(resolved)
        };
        runmat_runtime::builtins::io::repl_fs::pcode::prefer_pcode_source_path(&resolved)
            .await
            .map_err(|error| RunError::Runtime(error.into_runtime_error("source resolution")))
    }

    #[cfg(target_arch = "wasm32")]
    {
        use std::path::PathBuf;

        let cwd = runmat_filesystem::current_dir().map_err(|err| {
            RunError::Runtime(
                build_runtime_error(format!(
                    "failed to resolve current working directory while resolving source path '{path}': {err}"
                ))
                .with_identifier("RunMat:SourceResolveFailed")
                .with_source(err)
                .with_gpu_gather_retry(runmat_runtime::GpuGatherRetry::Never)
                .build(),
            )
        })?;
        let source_path = PathBuf::from(path);
        let candidate = crate::diagnostic_path::resolve_against_base(path, &cwd);

        if runmat_runtime::builtins::common::path_search::path_is_file(&candidate)
            .await
            .map_err(|error| RunError::Runtime(error.into_runtime_error("source resolution")))?
        {
            return Ok(
                runmat_runtime::builtins::io::repl_fs::pcode::prefer_pcode_source_path(&candidate)
                    .await
                    .map_err(|error| {
                        RunError::Runtime(error.into_runtime_error("source resolution"))
                    })?,
            );
        }

        if source_path.extension().is_none() {
            for extension in ["p", "m"] {
                let with_ext = candidate.with_extension(extension);
                if runmat_runtime::builtins::common::path_search::path_is_file(&with_ext)
                    .await
                    .map_err(|error| {
                        RunError::Runtime(error.into_runtime_error("source resolution"))
                    })?
                {
                    return Ok(
                        runmat_runtime::builtins::io::repl_fs::pcode::prefer_pcode_source_path(
                            &with_ext,
                        )
                        .await
                        .map_err(|error| {
                            RunError::Runtime(error.into_runtime_error("source resolution"))
                        })?,
                    );
                }
            }
        }

        Ok(candidate)
    }
}

#[cfg(test)]
mod tests {
    use super::apply_requested_output_policy;
    #[cfg(not(target_arch = "wasm32"))]
    use super::discover_known_project_symbols;
    #[cfg(not(target_arch = "wasm32"))]
    use super::source_input_text;
    #[cfg(not(target_arch = "wasm32"))]
    use crate::abi::SourceInput;
    use crate::abi::{ExecutionOutcome, RuntimeFlow};
    #[cfg(not(target_arch = "wasm32"))]
    use crate::RunError;
    use runmat_hir::RequestedOutputCount;
    use runmat_value::Value;
    #[cfg(not(target_arch = "wasm32"))]
    use std::fs;
    #[cfg(not(target_arch = "wasm32"))]
    use std::path::{Path, PathBuf};
    #[cfg(not(target_arch = "wasm32"))]
    use std::sync::Arc;

    #[test]
    fn requested_output_policy_maps_checked_zero_one_and_many_results() {
        let outcome = |flow| ExecutionOutcome {
            flow,
            ..ExecutionOutcome::default()
        };

        let zero = apply_requested_output_policy(
            outcome(RuntimeFlow::output_list(vec![Value::Num(1.0)])),
            &RequestedOutputCount::Zero,
        )
        .unwrap();
        assert!(matches!(zero.flow, RuntimeFlow::NoValue));

        let one = apply_requested_output_policy(
            outcome(RuntimeFlow::output_list(vec![
                Value::Num(1.0),
                Value::Num(2.0),
            ])),
            &RequestedOutputCount::One,
        )
        .unwrap();
        assert!(matches!(one.flow, RuntimeFlow::Single(Value::Num(1.0))));

        let many = apply_requested_output_policy(
            outcome(RuntimeFlow::Single(Value::Num(1.0))),
            &RequestedOutputCount::Exactly(3),
        )
        .unwrap();
        assert!(matches!(
            many.flow,
            RuntimeFlow::OutputList(ref values) if values.as_slice() == [Value::Num(1.0)]
        ));
    }

    #[test]
    fn requested_output_policy_rejects_legacy_sequences_at_any_depth() {
        for flow in [
            RuntimeFlow::Single(Value::output_list(vec![Value::Num(1.0)])),
            RuntimeFlow::output_list(vec![Value::output_list(vec![Value::Num(1.0)])]),
        ] {
            let error = apply_requested_output_policy(
                ExecutionOutcome {
                    flow,
                    ..ExecutionOutcome::default()
                },
                &RequestedOutputCount::Zero,
            )
            .unwrap_err();
            let RunError::Runtime(error) = error else {
                panic!("expected runtime error");
            };
            assert_eq!(error.identifier(), Some("RunMat:NestedLegacyOutputList"));
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    struct CwdGuard {
        original: PathBuf,
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn cwd_lock() -> runmat_filesystem::ProviderOverrideGuard {
        runmat_filesystem::provider_override_lock()
    }

    #[cfg(not(target_arch = "wasm32"))]
    impl Drop for CwdGuard {
        fn drop(&mut self) {
            let _ = std::env::set_current_dir(&self.original);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn push_cwd(path: &Path) -> CwdGuard {
        let original = std::env::current_dir().expect("read cwd");
        std::env::set_current_dir(path).expect("set cwd");
        CwdGuard { original }
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn source_input_path_resolves_named_manifest_entrypoint() {
        let _guard = cwd_lock();
        let tmp = tempfile::TempDir::new().unwrap();
        fs::create_dir_all(tmp.path().join("src")).unwrap();
        fs::write(tmp.path().join("src/main.m"), "x = 1;").unwrap();
        fs::write(
            tmp.path().join("runmat.toml"),
            r#"
[package]
name = "demo"

[sources]
roots = ["src"]

[entrypoints.main]
path = "src/main"
"#,
        )
        .unwrap();
        let _cwd = push_cwd(tmp.path());
        let resolved =
            futures::executor::block_on(source_input_text(SourceInput::Path("main".to_string())))
                .expect("named entrypoint should resolve");
        assert_eq!(
            PathBuf::from(&resolved.display_name),
            PathBuf::from("src").join("main.m")
        );
        let resolved_path = std::path::PathBuf::from(
            resolved
                .fullpath_name
                .as_deref()
                .expect("path source should carry fullpath name"),
        )
        .canonicalize()
        .unwrap();
        let expected = tmp.path().join("src/main.m").canonicalize().unwrap();
        assert_eq!(
            resolved_path, expected,
            "resolved source path should match manifest entrypoint target"
        );
        assert_eq!(resolved.text, "x = 1;");
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn source_input_path_infers_m_extension_for_relative_path() {
        let _guard = cwd_lock();
        let tmp = tempfile::TempDir::new().unwrap();
        fs::create_dir_all(tmp.path().join("src")).unwrap();
        fs::write(tmp.path().join("src/main.m"), "x = 1;").unwrap();
        let _cwd = push_cwd(tmp.path());

        let resolved = futures::executor::block_on(source_input_text(SourceInput::Path(
            "src/main".to_string(),
        )))
        .expect("path without extension should infer .m");

        assert_eq!(
            PathBuf::from(&resolved.display_name),
            PathBuf::from("src").join("main.m")
        );
        assert_eq!(resolved.text.trim(), "x = 1;");
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn source_input_path_prefers_runmat_pcode_over_m_extension() {
        let _guard = cwd_lock();
        let tmp = tempfile::TempDir::new().unwrap();
        fs::create_dir_all(tmp.path().join("src")).unwrap();
        fs::write(tmp.path().join("src/main.m"), "x = 1;").unwrap();
        let encoded = runmat_runtime::builtins::io::repl_fs::pcode::encode_pcode_source(
            "x = 2;",
            "src/main.m",
            runmat_runtime::builtins::io::repl_fs::pcode::PcodeAlgorithm::R2007b,
        );
        fs::write(tmp.path().join("src/main.p"), encoded).unwrap();
        let _cwd = push_cwd(tmp.path());

        let resolved = futures::executor::block_on(source_input_text(SourceInput::Path(
            "src/main".to_string(),
        )))
        .expect("path without extension should prefer .p over .m");

        assert_eq!(
            PathBuf::from(&resolved.display_name),
            PathBuf::from("src").join("main.p")
        );
        assert_eq!(resolved.text.trim(), "x = 2;");
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn source_input_path_prefers_runmat_pcode_over_explicit_m_path() {
        let _guard = cwd_lock();
        let tmp = tempfile::TempDir::new().unwrap();
        fs::create_dir_all(tmp.path().join("src")).unwrap();
        fs::write(tmp.path().join("src/main.m"), "x = 1;").unwrap();
        let encoded = runmat_runtime::builtins::io::repl_fs::pcode::encode_pcode_source(
            "x = 3;",
            "src/main.m",
            runmat_runtime::builtins::io::repl_fs::pcode::PcodeAlgorithm::R2007b,
        );
        fs::write(tmp.path().join("src/main.p"), encoded).unwrap();
        let _cwd = push_cwd(tmp.path());

        let resolved = futures::executor::block_on(source_input_text(SourceInput::Path(
            "src/main.m".to_string(),
        )))
        .expect("explicit .m path should prefer sibling .p");

        assert_eq!(
            PathBuf::from(&resolved.display_name),
            PathBuf::from("src").join("main.p")
        );
        assert_eq!(resolved.text.trim(), "x = 3;");
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn source_input_manifest_entrypoint_prefers_runmat_pcode_over_m_path() {
        let _guard = cwd_lock();
        let tmp = tempfile::TempDir::new().unwrap();
        fs::create_dir_all(tmp.path().join("src")).unwrap();
        fs::write(tmp.path().join("src/main.m"), "x = 1;").unwrap();
        let encoded = runmat_runtime::builtins::io::repl_fs::pcode::encode_pcode_source(
            "x = 4;",
            "src/main.m",
            runmat_runtime::builtins::io::repl_fs::pcode::PcodeAlgorithm::R2007b,
        );
        fs::write(tmp.path().join("src/main.p"), encoded).unwrap();
        fs::write(
            tmp.path().join("runmat.toml"),
            r#"
[package]
name = "demo"

[sources]
roots = ["src"]

[entrypoints.main]
path = "src/main"
"#,
        )
        .unwrap();
        let _cwd = push_cwd(tmp.path());

        let resolved =
            futures::executor::block_on(source_input_text(SourceInput::Path("main".to_string())))
                .expect("named entrypoint should resolve to P-code sibling");

        assert_eq!(
            PathBuf::from(&resolved.display_name),
            PathBuf::from("src").join("main.p")
        );
        assert_eq!(resolved.text.trim(), "x = 4;");
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn source_input_path_infers_m_extension_from_memory_provider() {
        let _guard = cwd_lock();
        let provider = runmat_filesystem::MemoryFsProvider::new();
        provider.write_project_path("/main.m", b"x = 1;").unwrap();

        runmat_filesystem::with_provider_override(Arc::new(provider), || {
            let resolved = futures::executor::block_on(source_input_text(SourceInput::Path(
                "main".to_string(),
            )))
            .expect("memory provider should resolve path without extension");

            assert_eq!(
                PathBuf::from(&resolved.display_name),
                PathBuf::from("main.m")
            );
            assert_eq!(resolved.text, "x = 1;");
        });
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn source_input_path_errors_for_invalid_named_entrypoint_target() {
        let _guard = cwd_lock();
        let tmp = tempfile::TempDir::new().unwrap();
        fs::create_dir_all(tmp.path().join("src")).unwrap();
        fs::write(
            tmp.path().join("runmat.toml"),
            r#"
[package]
name = "demo"

[sources]
roots = ["src"]

[entrypoints.server]
module = "app.server"
function = "main"
"#,
        )
        .unwrap();
        let _cwd = push_cwd(tmp.path());
        let err =
            futures::executor::block_on(source_input_text(SourceInput::Path("server".to_string())))
                .expect_err("invalid module/function entrypoint should report resolve error");
        let RunError::Runtime(runtime_err) = err else {
            panic!("expected runtime error");
        };
        assert_eq!(
            runtime_err.identifier.as_deref(),
            Some("RunMat:EntrypointResolveFailed")
        );
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn discover_known_project_symbols_reads_manifest_source_context() {
        let _guard = cwd_lock();
        let tmp = tempfile::TempDir::new().unwrap();
        fs::create_dir_all(tmp.path().join("+stats")).unwrap();
        fs::write(
            tmp.path().join("runmat.toml"),
            r#"
[package]
name = "demo"

[sources]
roots = ["."]
"#,
        )
        .unwrap();
        fs::write(
            tmp.path().join("+stats/summarize.m"),
            "function y = summarize(x); y = x; end",
        )
        .unwrap();
        fs::write(tmp.path().join("main.m"), "x = 1;").unwrap();
        let _cwd = push_cwd(tmp.path());

        let symbols = discover_known_project_symbols(Some(
            tmp.path().join("main.m").to_string_lossy().as_ref(),
        ));
        assert!(
            symbols.contains("stats.summarize"),
            "source-context discovery should include project symbols for eval-hook lowering"
        );
    }

    #[test]
    #[cfg(not(target_arch = "wasm32"))]
    fn discover_known_project_symbols_includes_dependency_alias_qualified_names() {
        let _guard = cwd_lock();
        let tmp = tempfile::TempDir::new().unwrap();
        let dep_root = tmp.path().join("deps/statslib");
        fs::create_dir_all(&dep_root).unwrap();
        fs::write(
            tmp.path().join("runmat.toml"),
            r#"
[package]
name = "demo"

[sources]
roots = ["."]

[dependencies]
statsdep = { path = "deps/statslib" }
"#,
        )
        .unwrap();
        fs::write(
            dep_root.join("runmat.toml"),
            r#"
[package]
name = "statslib"

[sources]
roots = ["."]
"#,
        )
        .unwrap();
        fs::write(
            dep_root.join("summarize.m"),
            "function y = summarize(x); y = x; end",
        )
        .unwrap();
        fs::write(tmp.path().join("main.m"), "x = 1;").unwrap();
        let _cwd = push_cwd(tmp.path());

        let symbols = discover_known_project_symbols(Some(
            tmp.path().join("main.m").to_string_lossy().as_ref(),
        ));
        assert!(
            symbols.contains("summarize"),
            "expected base dependency symbol in known-project discovery"
        );
        assert!(
            !symbols.contains("statslib.summarize"),
            "dependency package identity must not become a MATLAB namespace"
        );
        assert!(
            symbols.contains("statsdep.summarize"),
            "expected dependency-alias-qualified symbol in known-project discovery"
        );
    }
}

//! Executable backend selection and concrete future construction.
//!
//! Leaf constructors keep unselected backend state out of invocation poll
//! frames. Each selected future uses the existing single admitted owner.

use runmat_runtime::context::RuntimeContext;
use runmat_runtime::execution::{
    admit_executable_sequence, RootedValueSequence, RuntimeContinuationFuture,
};
use runmat_runtime::RuntimeError;

#[cfg(not(target_arch = "wasm32"))]
use super::NativeProcedureTarget;
use super::{runtime_error, ProcedureCall, RunError, RunMatSession};

type SelectedInvocation<'a> =
    Result<RuntimeContinuationFuture<'a, RootedValueSequence>, RuntimeError>;

#[cfg(not(target_arch = "wasm32"))]
fn ordered_compiler_requires_interpreter() -> RuntimeError {
    runmat_runtime::build_runtime_error(
        "the staged ordered compiler requires interpreter execution",
    )
    .with_identifier("RunMat:ExecutableBackend")
    .build()
}

pub(super) struct FunctionStopSelection<'a> {
    pub(super) admitted: Box<runmat_vm::AdmittedExecutableUnit>,
    pub(super) source_owner: &'a runmat_runtime::source_context::SelectedProgramSourceOwner,
    pub(super) sites: runmat_vm::StatementStopSites,
}

#[derive(Clone, Copy)]
struct SelectionContext<'a> {
    unit: &'a crate::ExecutableUnit,
    runtime: &'a RuntimeContext,
    bytecode: &'a runmat_vm::Bytecode,
}

struct ResolvedProcedure {
    function: runmat_hir::FunctionId,
    call: ProcedureCall,
}

impl RunMatSession {
    pub(super) fn select_executable_continuation<'a>(
        &'a mut self,
        unit: &'a crate::ExecutableUnit,
        invocation: crate::executable::AdmittedProcedureInvocation,
        runtime: &'a RuntimeContext,
        bytecode: &'a runmat_vm::Bytecode,
        function_stop: Option<FunctionStopSelection<'a>>,
        #[cfg(not(target_arch = "wasm32"))] backend: crate::ExecutableBackendPolicy,
    ) -> Result<RuntimeContinuationFuture<'a, RootedValueSequence>, RunError> {
        let context = SelectionContext {
            unit,
            runtime,
            bytecode,
        };
        let selected = match invocation.target {
            crate::ProcedureTarget::Entrypoint => {
                if function_stop.is_some() {
                    return Err(runtime_error(
                        "RunMat:Debug:StatementStopUnavailable",
                        "a function pause requires a selected procedure target",
                    ));
                }
                if invocation.requested_outputs > 1 {
                    return Err(runtime_error(
                        "RunMat:ExecutableArity",
                        "scripts do not define multiple output ordinals",
                    ));
                }
                if !invocation.arguments.is_empty() {
                    return Err(runtime_error(
                        "RunMat:ExecutableArity",
                        "executable entrypoint does not accept invocation arguments",
                    ));
                }
                self.select_entrypoint(
                    context,
                    invocation.requested_outputs,
                    #[cfg(not(target_arch = "wasm32"))]
                    backend,
                )
            }
            crate::ProcedureTarget::SemanticFunction(function) => {
                let origin = runmat_execution::FunctionBindingOrigin::from_revision(
                    &unit.revision().program_revision,
                    function,
                )
                .map_err(|error| {
                    runtime_error("RunMat:UndefinedExecutableProcedure", error.to_string())
                })?;
                let function = unit
                    .local_function_for_origin(origin)
                    .map_err(|error| runtime_error("RunMat:UndefinedExecutableProcedure", error))?
                    .ok_or_else(|| {
                        runtime_error(
                            "RunMat:UndefinedExecutableProcedure",
                            "executable unit does not own the semantic procedure",
                        )
                    })?;
                self.select_procedure(
                    context,
                    ResolvedProcedure {
                        function,
                        call: ProcedureCall {
                            arguments: invocation.arguments,
                            requested_outputs: invocation.requested_outputs,
                            lexical_environment: None,
                        },
                    },
                    function_stop,
                    #[cfg(not(target_arch = "wasm32"))]
                    backend,
                )
            }
            crate::ProcedureTarget::Function(name) => {
                let function = unit
                    .named_procedure(&name)
                    .map_err(|error| runtime_error("RunMat:UndefinedExecutableProcedure", error))?
                    .ok_or_else(|| {
                        runtime_error(
                            "RunMat:UndefinedExecutableProcedure",
                            format!("executable unit does not contain semantic procedure '{name}'"),
                        )
                    })?;
                self.select_procedure(
                    context,
                    ResolvedProcedure {
                        function,
                        call: ProcedureCall {
                            arguments: invocation.arguments,
                            requested_outputs: invocation.requested_outputs,
                            lexical_environment: None,
                        },
                    },
                    function_stop,
                    #[cfg(not(target_arch = "wasm32"))]
                    backend,
                )
            }
            crate::ProcedureTarget::RetainedCallable(callback) => {
                let (selected, function) = crate::executable::callback::select_owned(
                    unit,
                    runtime,
                    &bytecode.function_registry,
                    callback,
                )
                .map_err(RunError::Runtime)?;
                let lexical_environment = match selected.selected_target() {
                    runmat_runtime::call::descriptor::CallableTarget::BoundLexical {
                        closure,
                        ..
                    } => closure.as_closure().lexical_environment.clone(),
                    _ => None,
                };
                let arguments = selected
                    .prepare_arguments(Some(runtime), invocation.arguments)
                    .map_err(RunError::Runtime)?;
                self.select_procedure(
                    context,
                    ResolvedProcedure {
                        function,
                        call: ProcedureCall {
                            arguments: runmat_runtime::call::BuiltinArguments::new(arguments),
                            requested_outputs: invocation.requested_outputs,
                            lexical_environment,
                        },
                    },
                    function_stop,
                    #[cfg(not(target_arch = "wasm32"))]
                    backend,
                )
            }
        };
        selected.map_err(RunError::Runtime)
    }

    fn select_entrypoint<'a>(
        &'a mut self,
        context: SelectionContext<'a>,
        requested_outputs: usize,
        #[cfg(not(target_arch = "wasm32"))] backend: crate::ExecutableBackendPolicy,
    ) -> SelectedInvocation<'a> {
        if context.unit.is_selected_ordered_compiler_output() {
            #[cfg(not(target_arch = "wasm32"))]
            if backend == crate::ExecutableBackendPolicy::ForcedGenericNative {
                return Err(ordered_compiler_requires_interpreter());
            }
            return self.construct_interpreted_entrypoint(context, requested_outputs);
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            // Native entrypoints do not expose workspace assignments as
            // ordinal returns. Keep an explicit script `ans` request on the
            // interpreter path unless the caller required native execution.
            if requested_outputs == 1 {
                if backend == crate::ExecutableBackendPolicy::ForcedGenericNative {
                    return Err(runmat_runtime::build_runtime_error(
                        "native script entrypoints do not expose the ans binding",
                    )
                    .with_identifier("RunMat:ExecutableBackend")
                    .build());
                }
                return self.construct_interpreted_entrypoint(context, requested_outputs);
            }
            if backend == crate::ExecutableBackendPolicy::ForcedGenericNative {
                return self.construct_generic_entrypoint(context);
            }
            if self.native_tiering_enabled && !context.runtime.has_debugger_breakpoints() {
                return self.construct_tiered_entrypoint(context);
            }
        }
        self.construct_interpreted_entrypoint(context, requested_outputs)
    }

    fn select_procedure<'a>(
        &'a mut self,
        context: SelectionContext<'a>,
        target: ResolvedProcedure,
        function_stop: Option<FunctionStopSelection<'a>>,
        #[cfg(not(target_arch = "wasm32"))] backend: crate::ExecutableBackendPolicy,
    ) -> SelectedInvocation<'a> {
        if let Some(stop) = function_stop {
            #[cfg(not(target_arch = "wasm32"))]
            if backend == crate::ExecutableBackendPolicy::ForcedGenericNative {
                return Err(runmat_runtime::build_runtime_error(
                    "a selected function pause requires the interpreter",
                )
                .with_identifier("RunMat:Debug:StatementStopUnavailable")
                .build());
            }
            let prepared = stop.admitted.prepare_projected_function_statement_stop(
                context.runtime,
                stop.source_owner,
                &context.bytecode.function_registry,
                target.function,
                stop.sites,
            )?;
            let ProcedureCall {
                arguments,
                requested_outputs,
                lexical_environment,
            } = target.call;
            return admit_executable_sequence(
                context.runtime,
                prepared.invoke_with_source(
                    arguments.into_function_arguments(),
                    requested_outputs,
                    lexical_environment,
                    Some(self.source_evaluator.dynamic_admission_port()),
                ),
            );
        }
        if context.unit.is_selected_ordered_compiler_output() {
            #[cfg(not(target_arch = "wasm32"))]
            if backend == crate::ExecutableBackendPolicy::ForcedGenericNative {
                return Err(ordered_compiler_requires_interpreter());
            }
            return self.construct_interpreted_procedure(context, target);
        }
        if self.program_service.is_authoring_build_file(context.unit) {
            return self.construct_interpreted_procedure(context, target);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if backend == crate::ExecutableBackendPolicy::ForcedGenericNative
            || (self.native_tiering_enabled && !context.runtime.has_debugger_breakpoints())
        {
            let origin = context
                .unit
                .functions()
                .get(target.function)
                .filter(|_| context.unit.owns_callable(target.function))
                .and_then(|body| body.binding_origin);
            if let Some(origin) = origin {
                if backend == crate::ExecutableBackendPolicy::ForcedGenericNative {
                    return self.construct_generic_procedure(context, target, origin);
                }
                return self.construct_tiered_procedure(context, target, origin);
            }
            if backend == crate::ExecutableBackendPolicy::ForcedGenericNative {
                return Err(runmat_runtime::build_runtime_error(
                    "semantic function has no exact origin in this native compiler product",
                )
                .with_identifier("RunMat:ExecutableBackend")
                .build());
            }
        }
        self.construct_interpreted_procedure(context, target)
    }

    fn construct_interpreted_entrypoint<'a>(
        &'a mut self,
        context: SelectionContext<'a>,
        requested_outputs: usize,
    ) -> SelectedInvocation<'a> {
        admit_executable_sequence(
            context.runtime,
            self.invoke_entrypoint_interpreted(
                context.unit,
                context.runtime,
                context.bytecode,
                requested_outputs,
                None,
            ),
        )
    }

    fn construct_interpreted_procedure<'a>(
        &'a mut self,
        context: SelectionContext<'a>,
        target: ResolvedProcedure,
    ) -> SelectedInvocation<'a> {
        admit_executable_sequence(
            context.runtime,
            self.invoke_procedure_interpreted(
                context.unit,
                context.runtime,
                context.bytecode,
                target.function,
                target.call,
            ),
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn construct_generic_entrypoint<'a>(
        &'a mut self,
        context: SelectionContext<'a>,
    ) -> SelectedInvocation<'a> {
        admit_executable_sequence(
            context.runtime,
            self.invoke_generic_native(
                context.unit,
                context.runtime,
                &context.bytecode.function_registry,
                None,
                ProcedureCall {
                    arguments: runmat_runtime::call::BuiltinArguments::from_borrowed(
                        &[],
                        Some(context.runtime),
                    )?,
                    requested_outputs: 0,
                    lexical_environment: None,
                },
            ),
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn construct_tiered_entrypoint<'a>(
        &'a mut self,
        context: SelectionContext<'a>,
    ) -> SelectedInvocation<'a> {
        admit_executable_sequence(
            context.runtime,
            self.invoke_tiered_entrypoint(context.unit, context.runtime, context.bytecode),
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn construct_generic_procedure<'a>(
        &'a mut self,
        context: SelectionContext<'a>,
        target: ResolvedProcedure,
        origin: runmat_execution::FunctionBindingOrigin,
    ) -> SelectedInvocation<'a> {
        admit_executable_sequence(context.runtime, async move {
            self.invoke_generic_native(
                context.unit,
                context.runtime,
                &context.bytecode.function_registry,
                Some(origin),
                target.call,
            )
            .await
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn construct_tiered_procedure<'a>(
        &'a mut self,
        context: SelectionContext<'a>,
        target: ResolvedProcedure,
        origin: runmat_execution::FunctionBindingOrigin,
    ) -> SelectedInvocation<'a> {
        admit_executable_sequence(context.runtime, async move {
            self.invoke_tiered_procedure(
                context.unit,
                context.runtime,
                context.bytecode,
                NativeProcedureTarget {
                    function: target.function,
                    origin,
                },
                target.call,
            )
            .await
        })
    }
}

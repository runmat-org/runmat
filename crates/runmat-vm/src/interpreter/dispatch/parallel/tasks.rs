use crate::bytecode::program::ExecutionContext;
use crate::program_execution::callable_admission::{
    bind_selected_semantic_target, callable_execution_contract, CallableExecutionContract,
};
use crate::FunctionRegistry;
use runmat_runtime::RuntimeError;
use runmat_value::Value;

use super::{execution_error, pop};

mod outputs;
mod pool_call;
mod script;
use outputs::{fetch_next_outputs, root_join_outputs, select_outputs, split_outputs};
pub use pool_call::run_callable_on_pool_worker;

pub(super) fn schedule_feval(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    context: &ExecutionContext,
    function_registry: &FunctionRegistry,
    mut values: Vec<Value>,
    on_all: bool,
) -> Result<(), RuntimeError> {
    let explicit_pool = matches!(values.first(), Some(Value::Pool(_)));
    let pool = if explicit_pool {
        pool_handle(values.remove(0))?
    } else {
        context
            .runtime
            .execution()
            .ensure_pool(runmat_execution::PoolRequest::automatic())
            .map_err(execution_error)?
            .handle
    };
    if values.len() < 2 {
        return Err(crate::interpreter::errors::mex(
            "NotEnoughInputs",
            "parallel evaluation requires a function handle and output count",
        ));
    }
    let callable = values.remove(0);
    let requested_outputs = requested_outputs(values.remove(0))?;
    let descriptor = resolved_feval_descriptor(
        &context.runtime,
        callable,
        values,
        requested_outputs,
        function_registry,
    )?;
    if !on_all {
        let future = create_future(context, descriptor, function_registry)?;
        let task = context
            .runtime
            .execution()
            .spawn_in_context(&future, Some(&pool), &context.runtime)
            .map_err(execution_error)?;
        stack.try_push(runmat_runtime::parallel::future::wrap_task(task))?;
        return Ok(());
    }
    let worker_count = context
        .runtime
        .execution()
        .inspect_pool(&pool)
        .map_err(execution_error)?
        .workers;
    let mut tasks = Vec::with_capacity(worker_count as usize);
    for _ in 0..worker_count {
        let future = create_future(context, descriptor.clone(), function_registry)?;
        tasks.push(
            context
                .runtime
                .execution()
                .spawn_in_context(&future, Some(&pool), &context.runtime)
                .map_err(execution_error)?,
        );
    }
    stack.try_push(
        runmat_runtime::parallel::future::wrap_on_all_tasks(tasks)
            .map_err(|error| crate::interpreter::errors::mex("FutureArray", &error))?,
    )?;
    Ok(())
}

pub(super) fn spawn(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    context: &ExecutionContext,
    explicit_pool: bool,
) -> Result<(), RuntimeError> {
    let Value::Future(future) = pop(stack, "spawn instruction expected a future on the stack")?
    else {
        return Err(crate::interpreter::errors::mex(
            "SpawnOperandInvalid",
            "spawn expects a lazy future",
        ));
    };
    let task = if explicit_pool {
        let pool = pool_handle(pop(stack, "pool spawn expected a pool on the stack")?)?;
        context
            .runtime
            .execution()
            .spawn_in_context(&future, Some(&pool), &context.runtime)
            .map_err(execution_error)?
    } else {
        context
            .runtime
            .execution()
            .spawn_in_context(&future, None, &context.runtime)
            .map_err(execution_error)?
    };
    stack.try_push(if explicit_pool {
        runmat_runtime::parallel::future::wrap_task(task)
    } else {
        Value::Task(task.into())
    })?;
    Ok(())
}

pub(super) fn create_future(
    context: &ExecutionContext,
    descriptor: runmat_runtime::call::descriptor::CallableDescriptor,
    function_registry: &FunctionRegistry,
) -> Result<runmat_execution::FutureHandle, RuntimeError> {
    let call = prepare_deferred_call(context, descriptor, function_registry)?;
    context
        .runtime
        .execution()
        .create_future(call)
        .map_err(execution_error)
}

fn prepare_deferred_call(
    context: &ExecutionContext,
    descriptor: runmat_runtime::call::descriptor::CallableDescriptor,
    function_registry: &FunctionRegistry,
) -> Result<runmat_runtime::execution::DeferredCall, RuntimeError> {
    runmat_runtime::execution::validate_spawn_captures(&descriptor.args)?;
    let CallableExecutionContract {
        capabilities,
        spawn_safety,
    } = callable_execution_contract(&descriptor, function_registry)?;
    let mut invocation = runmat_runtime::execution::DeferredInvocation::callable(descriptor);
    let graph_required =
        runmat_runtime::execution::value_codec::deferred_invocation_requires_graph(&invocation);
    let builtin = matches!(
        &invocation,
        runmat_runtime::execution::DeferredInvocation::Callable(descriptor)
            if matches!(&descriptor.target, runmat_runtime::call::descriptor::CallableTarget::Resolved { identity, .. }
                if matches!(identity.as_identity(), runmat_hir::CallableIdentity::Builtin(_)))
    );
    let program = if !context.runtime.execution().requires_program_capture() {
        runmat_runtime::execution::DeferredProgram::Local
    } else if builtin && !graph_required && context.graph_program.is_none() {
        // A builtin has typed catalog authority but no V3 function body. Keep
        // its existing direct V2 worker route instead of inventing a graph
        // callable owner or rejecting previously supported async builtins.
        let bytes = crate::encode_interpreter_program_v2(function_registry).map_err(|error| {
            crate::interpreter::errors::mex(
                "ExecutionProgram",
                &format!("failed to capture the exact async builtin program: {error}"),
            )
        })?;
        runmat_runtime::execution::DeferredProgram::InterpreterV2(std::sync::Arc::from(bytes))
    } else {
        let selected = context.graph_program.as_ref().ok_or_else(|| {
            crate::interpreter::errors::mex(
                "ExecutionProgram",
                "async worker execution has no selected V3 executable authority",
            )
        })?;
        runmat_runtime::execution::DeferredProgram::SelectedGraph(
            selected.clone().with_validation_workspace(
                runmat_runtime::execution::value_codec::ValidationWorkspaceOwner::capture(
                    &context.runtime,
                ),
            ),
        )
    };
    if matches!(
        &program,
        runmat_runtime::execution::DeferredProgram::SelectedGraph(_)
    ) && builtin
    {
        let runmat_runtime::execution::DeferredInvocation::Callable(descriptor) = invocation else {
            unreachable!("future admission created a callable invocation")
        };
        let descriptor = *descriptor;
        let runmat_runtime::call::descriptor::CallableTarget::Resolved {
            identity,
            fallback_policy: runmat_hir::CallableFallbackPolicy::None,
        } = descriptor.target
        else {
            return Err(crate::interpreter::errors::mex(
                "ExecutionProgram",
                "graph builtin requires an exact selected catalog target",
            ));
        };
        let runmat_hir::CallableIdentity::Builtin(name) = identity.as_identity() else {
            return Err(crate::interpreter::errors::mex(
                "ExecutionProgram",
                "graph builtin requires an exact selected catalog target",
            ));
        };
        invocation = runmat_runtime::execution::DeferredInvocation::Program {
            callable: runmat_execution::ProgramCallable::Builtin { name: name.clone() },
            context: runmat_execution::ProgramInvocationContext::Direct,
            arguments: descriptor.args,
            requested_outputs: descriptor.requested_outputs,
            region_owner: None,
        };
    }
    // A local service may retain this lazy call across commands too. Capture
    // the selected body now, before a later command can replace its numeric ID.
    // Bare VM embeddings have no selected source graph and remain local-only.
    if !builtin && context.graph_program.is_some() {
        let runmat_runtime::execution::DeferredInvocation::Callable(descriptor) = &mut invocation
        else {
            unreachable!("future admission created a callable invocation")
        };
        bind_selected_semantic_target(descriptor, function_registry)?;
    }
    let program_revision = program
        .program_revision(context.runtime.program_revision())
        .cloned();
    Ok(runmat_runtime::execution::DeferredCall {
        spawn_safety,
        invocation,
        retry: runmat_execution::RetryPolicy::Never,
        program_revision,
        environment: runmat_runtime::execution::capture_deferred_environment(&context.runtime)?,
        console: context
            .runtime
            .service_ports()
            .host()
            .and_then(|host| host.console_limits()),
        capabilities,
        program,
    })
}

pub(super) async fn submit_batch(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    context: &ExecutionContext,
    function_registry: &FunctionRegistry,
    mut values: Vec<Value>,
) -> Result<(), RuntimeError> {
    let mut target = runmat_runtime::parallel::cluster::BatchJobTarget::Local(Default::default());
    let explicit_cluster = values
        .first()
        .is_some_and(runmat_runtime::parallel::cluster::is_cluster);
    if explicit_cluster {
        target =
            runmat_runtime::parallel::cluster::job_target(&context.runtime, &values.remove(0))?;
    }
    // Callable handles always use the ordinary function form, including its
    // output-count diagnostic when an invalid text value is supplied for N.
    if values.first().is_some_and(batch_profile_text)
        && (values.len() == 1 || (values.len() >= 3 && batch_profile_text(&values[1])))
    {
        return script::submit(stack, context, values, explicit_cluster, target).await;
    }
    // Validate all inputs before admitting work. In particular a script name
    // cannot accidentally become a zero-argument function submission.
    if values.len() < 3 {
        return Err(crate::interpreter::errors::mex("RunMat:batch:UnsupportedSignature",
            "batch supports batch([cluster,] script), batch([cluster,] expression) and batch([cluster,] function, N, {arguments})"));
    }
    let script::ScriptOptions {
        profile,
        attachments,
        settings,
        ..
    } = function_options(&values[3..], explicit_cluster)?;
    let explicit_settings = settings.is_explicit();
    let profile = profile.cloned();
    let attached_paths = attachments
        .map(|value| {
            runmat_runtime::execution::pinned_attachment_paths(
                value,
                &context.runtime,
                runmat_runtime::execution::AttachmentCaller::Batch,
            )
        })
        .transpose()?
        .unwrap_or_default();
    let callable = values.remove(0);
    if !matches!(
        &callable,
        Value::FunctionHandle(_)
            | Value::ExternalFunctionHandle(_)
            | Value::BoundFunctionHandle(_)
            | Value::ScopedFunctionHandle(_)
            | Value::MethodFunctionHandle(_)
            | Value::Closure(_)
            | Value::String(_)
            | Value::StringArray(_)
            | Value::CharArray(_)
    ) {
        return Err(crate::interpreter::errors::mex(
            "RunMat:batch:InvalidFunction",
            "batch function forms require a function handle or scalar function name",
        ));
    }
    let outputs = requested_outputs(values.remove(0))?;
    let Value::Cell(arguments) = values.remove(0) else {
        return Err(crate::interpreter::errors::mex(
            "RunMat:batch:InvalidArguments",
            "batch function arguments must be supplied in a cell array",
        ));
    };
    arguments.validate_layout().map_err(|cause| {
        crate::interpreter::errors::mex("RunMat:batch:InvalidArguments", &cause)
    })?;
    let descriptor = resolved_feval_descriptor(
        &context.runtime,
        callable,
        // Argument expansion follows C{:}, not the cell's row-major physical
        // pages. Reuse its canonical projection without flattening nested cells.
        arguments.to_column_major(),
        outputs,
        function_registry,
    )?;
    let mut call = prepare_deferred_call(context, descriptor, function_registry)?;
    // Selected remote profile resolution can suspend before the job service
    // takes ownership. Retain this exact captured invocation across that gap.
    let _selection_roots = profile
        .as_ref()
        .map(|_| {
            runmat_runtime::execution::RootedValueLease::for_deferred_invocation_in_context(
                &call.invocation,
                &context.runtime,
            )
        })
        .transpose()?;
    if let Some(profile) = profile {
        // Resolve through parcluster's selected session owner only after all
        // arguments and the original callable have been validated/captured.
        let cluster = runmat_runtime::parallel::cluster::select(
            &context.runtime,
            runmat_runtime::call::FunctionArgumentView::from_slice(std::slice::from_ref(&profile)),
        )
        .await?;
        target = runmat_runtime::parallel::cluster::job_target(&context.runtime, &cluster)?;
    }
    let cluster_workers = match &target {
        runmat_runtime::parallel::cluster::BatchJobTarget::Local(cluster) => cluster.num_workers,
        runmat_runtime::parallel::cluster::BatchJobTarget::Remote(_) => None,
    };
    let settings = settings.resolve(&context.runtime, cluster_workers)?;
    let job = match target {
        runmat_runtime::parallel::cluster::BatchJobTarget::Remote(token) => {
            if explicit_settings {
                return Err(crate::interpreter::errors::mex(
                    "RunMat:batch:UnsupportedSignature",
                    "batch CurrentFolder, EnvironmentVariables, AdditionalPaths, AutoAddClientPath and Pool apply to local jobs",
                ));
            }
            if !attached_paths.is_empty() {
                return Err(crate::interpreter::errors::mex(
                    "RunMat:batch:UnsupportedSignature",
                    "batch AttachedFiles currently requires a local retained function job",
                ));
            }
            context
                .runtime
                .execution()
                .submit_remote_job_in_context(&token, call, &context.runtime)
                .map_err(execution_error)?
                .await
                .map_err(execution_error)?
        }
        runmat_runtime::parallel::cluster::BatchJobTarget::Local(cluster) => {
            runmat_runtime::parallel::cluster::require_local_jobs(&context.runtime)?;
            let mut options = context
                .runtime
                .execution()
                .local_job_options()
                .map_err(execution_error)?;
            cluster.apply_to_job_options(&mut options);
            if let Some(settings) = settings {
                settings.apply_to_call(&mut call, &mut options)?;
            }
            let pending = if attached_paths.is_empty() {
                context
                    .runtime
                    .execution()
                    .submit_job_in_context(call, options, &context.runtime)
            } else {
                runmat_runtime::execution::submit_job_with_attachment_inputs_in_context(
                    call,
                    options,
                    attached_paths,
                    &context.runtime,
                )
            };
            pending
                .map_err(execution_error)?
                .await
                .map_err(execution_error)?
        }
    };
    stack.try_push(Value::Job(job.into()))?;
    Ok(())
}

/// `submit(job)` (MATLAB R2026a submit): each task that `createTask` added
/// becomes one durable function job on the local supervisor, captured as
/// `batch(fcn, N, {args})` captures its callable. The job records the task
/// jobs; `wait`, `fetchOutputs` and `State` read them.
pub(super) async fn submit_job(
    stack: &mut crate::interpreter::stack::InterpreterStack,
    context: &ExecutionContext,
    function_registry: &FunctionRegistry,
    mut values: Vec<Value>,
) -> Result<(), RuntimeError> {
    if values.len() != 1 {
        return Err(crate::interpreter::errors::mex(
            "RunMat:submit:InvalidInput",
            "submit requires one job that createJob returned",
        ));
    }
    let job = values.remove(0);
    let job_group =
        runmat_runtime::parallel::cluster::job_group::pending_tasks(&context.runtime, &job)?;
    runmat_runtime::parallel::cluster::require_local_jobs(&context.runtime)?;
    let cluster =
        runmat_runtime::parallel::cluster::job_group::cluster_settings(&context.runtime, &job)?;
    let task_hooks = if cfg!(target_arch = "wasm32") {
        Vec::new()
    } else {
        let folder = runmat_runtime::execution::client_current_folder(&context.runtime)?;
        runmat_runtime::execution::search_path_task_hooks(&context.runtime, &folder, &[])?
    };
    let mut submitted = Vec::with_capacity(job_group.len());
    for task in job_group {
        let outputs = requested_outputs(task.outputs)?;
        let Value::Cell(arguments) = task.arguments else {
            return Err(crate::interpreter::errors::mex(
                "RunMat:createTask:InvalidArguments",
                "task arguments must be supplied in a cell array",
            ));
        };
        let descriptor = resolved_feval_descriptor(
            &context.runtime,
            task.function,
            arguments.to_column_major(),
            outputs,
            function_registry,
        )?;
        let call = prepare_deferred_call(context, descriptor, function_registry)?;
        let mut options = context
            .runtime
            .execution()
            .local_job_options()
            .map_err(execution_error)?;
        cluster.apply_to_job_options(&mut options);
        // Tasks of a createJob job find their hooks in the installation
        // folder; the job has no AttachedFiles or AdditionalPaths.
        options.task_hooks = task_hooks.clone();
        let handle = context
            .runtime
            .execution()
            .submit_job_in_context(call, options, &context.runtime)
            .map_err(execution_error)?
            .await
            .map_err(execution_error)?;
        submitted.push(Value::Job(handle.into()));
    }
    runmat_runtime::parallel::cluster::job_group::record_submitted(
        &context.runtime,
        &job,
        submitted,
    )?;
    stack.try_push(job)?;
    Ok(())
}

/// Function jobs take every `batch` name-value option except `Workspace`,
/// which belongs to Script and expression jobs.
fn function_options(
    values: &[Value],
    explicit_cluster: bool,
) -> Result<script::ScriptOptions<'_>, RuntimeError> {
    // The function form has no Workspace option at all, so its signature
    // error comes before any check of the option's value.
    if values
        .iter()
        .step_by(2)
        .any(|name| batch_option_name(name, "Workspace"))
    {
        return Err(crate::interpreter::errors::mex(
            "RunMat:batch:UnsupportedSignature",
            "batch Workspace applies to Script and expression jobs; pass function inputs in the argument cell array",
        ));
    }
    script::script_options(values, explicit_cluster)
}

fn batch_profile_option(
    options: &[Value],
    explicit_cluster: bool,
) -> Result<Option<&Value>, RuntimeError> {
    if options.is_empty() {
        return Ok(None);
    }
    if options.len() != 2 || !batch_option_name(&options[0], "Profile") {
        return Err(crate::interpreter::errors::mex(
            "RunMat:batch:UnsupportedSignature",
            "batch jobs currently accept only one Profile name-value option",
        ));
    }
    if explicit_cluster {
        return Err(crate::interpreter::errors::mex(
            "RunMat:batch:UnsupportedSignature",
            "combining an explicit cluster and Profile requires a pinned precedence contract",
        ));
    }
    if !batch_profile_text(&options[1]) {
        return Err(crate::interpreter::errors::mex("RunMat:batch:InvalidProfile",
            "batch Profile must be a nonempty nonmissing text scalar without NUL or malformed UTF-16"));
    }
    Ok(Some(&options[1]))
}

fn batch_option_name(value: &Value, expected: &str) -> bool {
    match value {
        Value::String(text) => text
            .as_str()
            .is_some_and(|text| text.eq_ignore_ascii_case(expected)),
        Value::StringArray(array) if array.data().len() == 1 => array.data()[0]
            .as_str()
            .is_some_and(|text| text.eq_ignore_ascii_case(expected)),
        Value::CharArray(array)
            if array.rows == 1
                && array.validate_layout().is_ok()
                && array.shape.iter().skip(2).all(|dimension| *dimension == 1) =>
        {
            array.data().len() == expected.len()
                && array
                    .data()
                    .iter()
                    .zip(expected.bytes())
                    .all(|(unit, byte)| {
                        unit.raw() <= 127 && (unit.raw() as u8).eq_ignore_ascii_case(&byte)
                    })
        }
        _ => false,
    }
}

fn batch_profile_text(value: &Value) -> bool {
    match value {
        Value::String(text) => text
            .as_str()
            .is_some_and(|text| !text.is_empty() && !text.contains('\0')),
        Value::StringArray(array) if array.data().len() == 1 => array.data()[0]
            .as_str()
            .is_some_and(|text| !text.is_empty() && !text.contains('\0')),
        Value::CharArray(array)
            if array.rows == 1
                && array.validate_layout().is_ok()
                && array.shape.len() <= 2
                && !array.data().is_empty() =>
        {
            std::char::decode_utf16(array.data().iter().map(|unit| unit.raw()))
                .all(|character| character.is_ok_and(|character| character != '\0'))
        }
        _ => false,
    }
}

pub(super) fn semantic_descriptor(
    function: runmat_hir::FunctionId,
    requested_outputs: usize,
    arguments: Vec<Value>,
    binding: Option<runmat_value::BoundFunctionBinding>,
) -> runmat_runtime::call::descriptor::CallableDescriptor {
    let mut descriptor = runmat_runtime::call::descriptor::CallableDescriptor::resolved(
        runmat_hir::CallableIdentity::BoundFunction(function),
        arguments,
        requested_outputs,
        runmat_hir::CallableFallbackPolicy::None,
        runmat_runtime::call::descriptor::CallableCallKind::Direct,
    );
    if let Some(binding) = binding {
        descriptor.target = runmat_runtime::call::descriptor::CallableTarget::Bound(binding);
    }
    descriptor
}

fn resolved_feval_descriptor(
    runtime: &runmat_runtime::context::RuntimeContext,
    callable: Value,
    arguments: Vec<Value>,
    requested_outputs: usize,
    function_registry: &FunctionRegistry,
) -> Result<runmat_runtime::call::descriptor::CallableDescriptor, RuntimeError> {
    let descriptor = crate::call::feval::select_feval_descriptor(
        runtime,
        callable,
        arguments,
        requested_outputs,
        function_registry,
    );
    if matches!(
        &descriptor.target,
        runmat_runtime::call::descriptor::CallableTarget::FevalForward(_)
    ) {
        return Err(crate::interpreter::errors::mex(
            "InvalidParallelCallable",
            "parallel evaluation expects a named, anonymous, or captured function handle or a scalar function name",
        ));
    }
    // A name that selects no compiled definition or builtin is undefined, as
    // it is for feval. Local and nested functions are reachable only through a
    // handle created in their file (MATLAB feval documentation).
    if let runmat_runtime::call::descriptor::CallableTarget::Resolved { identity, .. } =
        &descriptor.target
    {
        if let runmat_hir::CallableIdentity::DynamicName(name) = identity.as_identity() {
            return Err(crate::interpreter::errors::mex(
                "UndefinedFunction",
                &format!("Undefined function: {}", name.0),
            ));
        }
    }
    Ok(descriptor)
}

fn requested_outputs(value: Value) -> Result<usize, RuntimeError> {
    match value {
        Value::Int(value) => value.try_to_usize().ok_or_else(|| {
            crate::interpreter::errors::mex(
                "InvalidOutputCount",
                "parfeval output count must be a nonnegative integer scalar",
            )
        }),
        Value::Num(value)
            if value.is_finite()
                && value >= 0.0
                && value.fract() == 0.0
                && value <= usize::MAX as f64 =>
        {
            Ok(value as usize)
        }
        _ => Err(crate::interpreter::errors::mex(
            "InvalidOutputCount",
            "parfeval output count must be a nonnegative integer scalar",
        )),
    }
}

pub(super) async fn await_value(
    context: &ExecutionContext,
    value: Value,
) -> Result<runmat_runtime::execution::RootedValue, RuntimeError> {
    await_sequence(context, value).await?.try_into_single()
}

async fn await_sequence(
    context: &ExecutionContext,
    value: Value,
) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
    use runmat_runtime::execution::AwaitAction;

    let mut value = runmat_runtime::parallel::future::execution_value(&value)
        .cloned()
        .unwrap_or(value);
    loop {
        match context
            .runtime
            .execution()
            .begin_await_in_context(value, &context.runtime)
            .map_err(execution_error)?
        {
            AwaitAction::Passthrough(value) => {
                let sequence = runmat_value::ValueSequence::single(value)
                    .map_err(runmat_runtime::sequence::sequence_error_to_runtime)?;
                return runmat_runtime::execution::RootedValueSequence::new(sequence)
                    .map_err(execution_error);
            }
            AwaitAction::Completed(sequence) => {
                runmat_runtime::parallel::queue::drain(&context.runtime).await?;
                return Ok(sequence);
            }
            AwaitAction::Pending(pending) => {
                if let Some(waiting) = context
                    .runtime
                    .execution()
                    .wait_pending(&pending, &context.runtime)
                    .map_err(execution_error)?
                {
                    runmat_runtime::parallel::queue::during_wait(&context.runtime, waiting)
                        .await?
                        .map_err(execution_error)?;
                } else {
                    yield_once(context).await?;
                }
                value = pending;
            }
            AwaitAction::ExecuteFuture { handle, call } => {
                let mut running = runmat_runtime::execution::RunningFutureLease::new(
                    context.runtime.clone(),
                    handle,
                );
                let result = match &call.invocation {
                    runmat_runtime::execution::DeferredInvocation::Callable(descriptor) => {
                        match context
                            .runtime
                            .clone()
                            .with_invocation_environment(&call.environment)
                        {
                            Ok(invocation) => {
                                invocation
                                    .scope(crate::call::execute_callable_descriptor(
                                        &invocation,
                                        descriptor.as_ref().clone(),
                                    ))
                                    .await
                            }
                            Err(error) => Err(execution_error(
                                runmat_runtime::execution::ExecutionServiceError::Failed(
                                    error.to_string(),
                                ),
                            )),
                        }
                    }
                    runmat_runtime::execution::DeferredInvocation::Program { .. } => {
                        if matches!(
                            &call.program,
                            runmat_runtime::execution::DeferredProgram::SelectedGraph(_)
                        ) {
                            execute_selected_graph_on_driver(context, *call).await
                        } else {
                            crate::execute_deferred_program_in_context(
                                *call,
                                context.runtime.clone(),
                            )
                            .await
                            .map_err(execution_error)
                            .and_then(|sequence| {
                                runmat_runtime::execution::RootedValueSequence::new(sequence)
                                    .map_err(execution_error)
                            })
                        }
                    }
                };
                let (stored, result) = match result {
                    Ok(sequence) => (Ok(sequence.clone()), Ok(sequence)),
                    Err(error) => {
                        let original = runmat_runtime::runtime_error::RuntimeErrorOwner::new(error);
                        (
                            Err(runmat_runtime::execution::ExecutionServiceError::LocalizedRuntimeFailure(original.clone())),
                            Err(RuntimeError::from_shared_original(original)),
                        )
                    }
                };
                running.complete(stored).map_err(execution_error)?;
                return result;
            }
        }
    }
}

// The service transfers a selected call to the awaiter. The queued owner
// keeps its argument roots alive even when the driver has not polled it yet;
// field order retires the call before the root lease on every exit.
struct QueuedSelectedGraphCall {
    call: runmat_runtime::execution::DeferredCall,
    _argument_roots: runmat_runtime::execution::RootedValueLease,
}

impl QueuedSelectedGraphCall {
    async fn execute(
        self,
        runtime: runmat_runtime::context::RuntimeContext,
    ) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
        crate::program_execution::execute_deferred_graph_in_context(&self.call, runtime)
            .await
            .map_err(execution_error)
    }
}

async fn execute_selected_graph_on_driver(
    context: &ExecutionContext,
    call: runmat_runtime::execution::DeferredCall,
) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
    let runmat_runtime::execution::DeferredInvocation::Program { arguments, .. } = &call.invocation
    else {
        return Err(crate::interpreter::errors::mex(
            "ParallelTaskInvocation",
            "selected graph task requires a program invocation",
        ));
    };
    let driver = context.process_driver.as_ref().ok_or_else(|| {
        crate::interpreter::errors::mex(
            "ParallelProcessDriver",
            "selected graph task requires its invocation continuation owner",
        )
    })?;
    let argument_roots = runmat_runtime::execution::RootedValueLease::for_value_slices_in_context(
        &[arguments.as_slice()],
        &context.runtime,
    )?;
    let queued = QueuedSelectedGraphCall {
        call,
        _argument_roots: argument_roots,
    };
    let child_runtime = context.runtime.clone();
    let policy = runmat_runtime::context::host_allocation::HostAllocationReceipt::policy(Some(
        &context.runtime,
    ))
    .map_err(|source| {
        runmat_runtime::context::host_allocation::host_allocation_runtime_error(
            Some(&context.runtime),
            "RunMat:Interpreter:ParallelTaskScope",
            "parallel graph task scope admission failed",
            source,
        )
    })?;
    match policy {
        runmat_runtime::context::host_allocation::HostAllocationPolicy::Unbounded => driver
            .enqueue_owned_in_context(&context.runtime, move || queued.execute(child_runtime))?,
        runmat_runtime::context::host_allocation::HostAllocationPolicy::Managed => {
            let scope = context.runtime.prepare_poll_scope()?;
            driver.enqueue_owned_scoped_in_context(&context.runtime, scope, move || {
                queued.execute(child_runtime)
            })?
        }
    }
    .await
}

pub(super) async fn fetch_next(
    context: &ExecutionContext,
    futures: &Value,
    timeout_seconds: Option<f64>,
    requested_outputs: usize,
) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
    use runmat_execution::TaskResultClaim;

    let tasks = runmat_runtime::parallel::future::tasks(futures).ok_or_else(|| {
        crate::interpreter::errors::mex(
            "InvalidFutureArray",
            "fetchNext expects a parallel.FevalFuture scalar or array",
        )
    })?;
    if tasks.is_empty() {
        return Err(crate::interpreter::errors::mex(
            "NoUnreadFutures",
            "fetchNext requires at least one unread future",
        ));
    }
    let started = runmat_time::Instant::now();
    loop {
        match context
            .runtime
            .execution()
            .claim_next_task_result(&tasks)
            .map_err(execution_error)?
        {
            TaskResultClaim::Claimed { index } => {
                let task = tasks
                    .get(index)
                    .expect("execution service returned a validated task index");
                let result_count = requested_outputs.saturating_sub(1);
                if requested_outputs > 0
                    && usize::from(task.outputs.requested_outputs) != result_count
                {
                    return Err(crate::interpreter::errors::mex(
                        "OutputCountMismatch",
                        "fetchNext output count must match the selected future",
                    ));
                }
                let result = await_sequence(context, Value::Task(task.clone())).await;
                context
                    .runtime
                    .execution()
                    .mark_task_result_read(task)
                    .map_err(execution_error)?;
                let result = result?;
                return fetch_next_outputs(index, result, requested_outputs, &context.runtime);
            }
            TaskResultClaim::Exhausted => {
                return Err(crate::interpreter::errors::mex(
                    "NoUnreadFutures",
                    "fetchNext found no unread futures",
                ));
            }
            TaskResultClaim::Pending => {
                if timeout_seconds.is_some_and(|timeout| started.elapsed().as_secs_f64() >= timeout)
                {
                    return empty_outputs(requested_outputs);
                }
                yield_once(context).await?;
            }
        }
    }
}

/// Output count of a statement call `fetchOutputs(F);` (nargout = 0): one
/// when the job or every future provides a first output, else none.
pub(super) fn statement_output_count(futures: &Value) -> usize {
    if matches!(futures, Value::Job(_))
        || runmat_runtime::parallel::cluster::job_group::is_job(futures)
    {
        return 1;
    }
    match runmat_runtime::parallel::future::output_tasks(futures) {
        Some(tasks)
            if !tasks.is_empty() && tasks.iter().all(|task| task.outputs.requested_outputs > 0) =>
        {
            1
        }
        _ => 0,
    }
}

pub(super) async fn fetch_outputs(
    context: &ExecutionContext,
    futures: &Value,
    requested_outputs: usize,
    uniform_output: bool,
) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
    let job_group = runmat_runtime::parallel::cluster::job_group::is_job(futures);
    if matches!(futures, Value::Job(_)) || job_group {
        if requested_outputs > 1 || !uniform_output {
            return Err(crate::interpreter::errors::mex(
                "RunMat:fetchOutputs:InvalidJobOptions",
                "fetchOutputs(job) returns one cell array and does not accept future-array options",
            ));
        }
        let cell = if job_group {
            runmat_runtime::parallel::cluster::job_group::fetch(&context.runtime, futures).await?
        } else {
            runmat_runtime::parallel::cluster::fetch(&context.runtime, futures.clone()).await?
        };
        return runmat_runtime::execution::RootedValueSequence::in_context(
            runmat_value::ValueSequence::single(cell)
                .map_err(runmat_runtime::sequence::sequence_error_to_runtime)?,
            &context.runtime,
        );
    }
    let tasks = runmat_runtime::parallel::future::output_tasks(futures).ok_or_else(|| {
        crate::interpreter::errors::mex(
            "InvalidFuture",
            "fetchOutputs expects a parallel future scalar or array",
        )
    })?;
    if tasks.is_empty() {
        return empty_outputs(requested_outputs);
    }
    let mut worker_outputs = Vec::with_capacity(tasks.len());
    for task in &tasks {
        // A future that failed raises its own error first (MATLAB
        // fetchOutputs reference), whatever output count was requested.
        let result = await_sequence(context, Value::Task(task.clone())).await;
        context
            .runtime
            .execution()
            .mark_task_result_read(task)
            .map_err(execution_error)?;
        let result = result?;
        if usize::from(task.outputs.requested_outputs) < requested_outputs {
            return Err(crate::interpreter::errors::mex(
                "OutputCountMismatch",
                "each future must provide at least the requested number of outputs",
            ));
        }
        if tasks.len() == 1 {
            return select_outputs(result, requested_outputs);
        }
        worker_outputs.push(split_outputs(result, requested_outputs, &context.runtime)?);
    }
    let mut combined =
        runmat_runtime::execution::RootedValuesBuilder::with_capacity(requested_outputs);
    for output_index in 0..requested_outputs {
        let values = worker_outputs
            .iter()
            .map(|outputs| outputs[output_index].clone())
            .collect::<Vec<_>>();
        if uniform_output {
            let descriptor = runmat_runtime::call::descriptor::CallableDescriptor::resolved(
                runmat_hir::CallableIdentity::Builtin(runmat_hir::BuiltinId("vertcat".into())),
                values,
                1,
                runmat_hir::CallableFallbackPolicy::None,
                runmat_runtime::call::descriptor::CallableCallKind::Direct,
            );
            let output = crate::call::execute_callable_descriptor(&context.runtime, descriptor)
                .await?
                .try_into_single()?;
            combined.push_owned(output);
        } else {
            combined
                .push(Value::Cell(
                    runmat_value::CellArray::new_with_shape(values, vec![tasks.len(), 1])
                        .map_err(|error| crate::interpreter::errors::mex("FetchOutputs", &error))?,
                ))
                .map_err(execution_error)?;
        }
    }
    combined
        .finish()
        .map_err(execution_error)?
        .with_owned_output_storage(|storage| root_join_outputs(storage, &context.runtime))
}

pub(super) fn fetch_outputs_options(arguments: &[Value]) -> Result<bool, RuntimeError> {
    let mut uniform_output = true;
    for pair in arguments.chunks_exact(2) {
        let name = String::try_from(&pair[0]).map_err(|_| {
            crate::interpreter::errors::mex(
                "InvalidOption",
                "fetchOutputs option names must be text scalars",
            )
        })?;
        if !name.eq_ignore_ascii_case("UniformOutput") {
            return Err(crate::interpreter::errors::mex(
                "InvalidOption",
                &format!("fetchOutputs does not recognize option '{name}'"),
            ));
        }
        uniform_output = match &pair[1] {
            Value::Bool(value) => *value,
            Value::Num(value) if *value == 0.0 || *value == 1.0 => *value != 0.0,
            Value::Int(value) if value.to_f64() == 0.0 || value.to_f64() == 1.0 => {
                value.to_f64() != 0.0
            }
            _ => {
                return Err(crate::interpreter::errors::mex(
                    "InvalidOption",
                    "fetchOutputs UniformOutput must be a logical scalar",
                ))
            }
        };
    }
    Ok(uniform_output)
}

/// The state a future `wait` blocks for.
#[derive(Clone, Copy)]
pub(super) enum FutureWaitState {
    Running,
    Finished,
}

/// `wait(F,state)` and `wait(F,state,timeout)`: state is "finished" (the
/// default) or "running"; timeout is a real nonnegative scalar in seconds.
pub(super) fn future_wait_options(
    options: &[Value],
) -> Result<(FutureWaitState, Option<f64>), RuntimeError> {
    if options.len() > 2 {
        return Err(crate::interpreter::errors::mex(
            "RunMat:wait:UnsupportedOptions",
            "wait accepts futures, an optional state and an optional timeout",
        ));
    }
    let state = match options.first() {
        None => FutureWaitState::Finished,
        Some(value) => {
            let text = match value {
                Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
                    String::try_from(value).ok()
                }
                _ => None,
            };
            match text.as_deref() {
                Some(text) if text.eq_ignore_ascii_case("finished") => FutureWaitState::Finished,
                Some(text) if text.eq_ignore_ascii_case("running") => FutureWaitState::Running,
                _ => {
                    return Err(crate::interpreter::errors::mex(
                        "RunMat:wait:InvalidState",
                        "future wait state must be \"finished\" or \"running\"",
                    ))
                }
            }
        }
    };
    let timeout = options
        .get(1)
        .map(|value| {
            let seconds = match value {
                Value::Num(_) | Value::Int(_) | Value::Tensor(_) => {
                    f64::try_from(value).unwrap_or(f64::NAN)
                }
                _ => f64::NAN,
            };
            if seconds.is_nan() || seconds < 0.0 {
                return Err(crate::interpreter::errors::mex(
                    "RunMat:wait:InvalidTimeout",
                    "wait timeout must be a real nonnegative scalar in seconds",
                ));
            }
            Ok(seconds)
        })
        .transpose()?;
    Ok((state, timeout))
}

/// Block until every future reaches `state`, or until `timeout` seconds
/// pass. A future that failed or was cancelled has finished; `wait` does not
/// raise its error (fetchOutputs does).
pub(super) async fn wait_futures(
    context: &ExecutionContext,
    tasks: &[runmat_value::SharedTaskHandle],
    state: FutureWaitState,
    timeout: Option<f64>,
) -> Result<bool, RuntimeError> {
    use runmat_execution::ExecutionHandleState as State;
    if timeout.is_none() && matches!(state, FutureWaitState::Finished) {
        // Awaiting drives a future this client runs itself; the result
        // stays with the future for a later fetch.
        for task in tasks {
            if let Err(error) = await_sequence(context, Value::Task(task.clone())).await {
                if context.runtime.is_cancelled() {
                    return Err(error);
                }
            }
        }
        return Ok(true);
    }
    let started = runmat_time::Instant::now();
    loop {
        runmat_runtime::parallel::queue::drain(&context.runtime).await?;
        let mut reached = true;
        for task in tasks {
            let snapshot = context
                .runtime
                .execution()
                .inspect_task(task)
                .map_err(execution_error)?;
            let done = match state {
                FutureWaitState::Running => {
                    !matches!(snapshot.state, State::Deferred | State::Queued)
                }
                FutureWaitState::Finished => matches!(
                    snapshot.state,
                    State::Finished | State::Failed | State::Cancelled
                ),
            };
            if !done {
                reached = false;
                break;
            }
        }
        if reached {
            return Ok(true);
        }
        if timeout.is_some_and(|timeout| started.elapsed().as_secs_f64() >= timeout) {
            return Ok(false);
        }
        yield_once(context).await?;
    }
}

pub(super) fn timeout_seconds(value: Value) -> Result<f64, RuntimeError> {
    let seconds = match value {
        Value::Num(value) => value,
        Value::Int(value) => value.to_f64(),
        _ => f64::NAN,
    };
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(crate::interpreter::errors::mex(
            "InvalidTimeout",
            "fetchNext timeout must be a finite nonnegative real scalar",
        ));
    }
    Ok(seconds)
}

fn empty_outputs(
    requested_outputs: usize,
) -> Result<runmat_runtime::execution::RootedValueSequence, RuntimeError> {
    let empty = || {
        Value::Tensor(
            runmat_value::Tensor::new(Vec::new(), vec![0, 0])
                .expect("the canonical empty tensor shape is valid"),
        )
    };
    let sequence = match requested_outputs {
        0 => runmat_value::ValueSequence::empty(),
        1 => runmat_value::ValueSequence::single(empty())
            .map_err(runmat_runtime::sequence::sequence_error_to_runtime)?,
        count => {
            runmat_value::ValueSequence::comma_separated((0..count).map(|_| empty()).collect())
                .map_err(runmat_runtime::sequence::sequence_error_to_runtime)?
        }
    };
    runmat_runtime::execution::RootedValueSequence::new(sequence).map_err(execution_error)
}

pub(super) async fn yield_once(context: &ExecutionContext) -> Result<(), RuntimeError> {
    if matches!(
        context.runtime.execution().cpu_cooperation_policy(),
        runmat_runtime::execution::CpuCooperationPolicy::WorkQuantum(_)
    ) {
        return context
            .runtime
            .execution()
            .cooperate_cpu()
            .await
            .map_err(execution_error);
    }
    let mut yielded = false;
    futures::future::poll_fn(|context| {
        if yielded {
            std::task::Poll::Ready(())
        } else {
            yielded = true;
            context.waker().wake_by_ref();
            std::task::Poll::Pending
        }
    })
    .await;
    Ok(())
}

pub(super) fn pool_handle(value: Value) -> Result<runmat_execution::PoolHandle, RuntimeError> {
    match value {
        Value::Pool(pool) => Ok(pool.handle),
        _ => Err(crate::interpreter::errors::mex(
            "PoolOperandInvalid",
            "parallel scheduling expects a valid pool",
        )),
    }
}

#[cfg(test)]
mod batch_profile_tests {
    use super::*;

    #[test]
    fn batch_profile_options_validate_before_selected_profile_resolution() {
        assert!(batch_profile_option(&[], false).unwrap().is_none());
        for profile in [
            Value::from("Processes"),
            Value::CharArray(runmat_value::CharArray::new_row("local")),
        ] {
            let options = [Value::from("Profile"), profile];
            assert_eq!(
                batch_profile_option(&options, false).unwrap(),
                Some(&options[1])
            );
            assert_eq!(
                batch_profile_option(&options, true)
                    .unwrap_err()
                    .identifier(),
                Some("RunMat:batch:UnsupportedSignature")
            );
        }
        for profile in [
            Value::Num(1.),
            Value::from(""),
            Value::from("foreign\0profile"),
            Value::CharArray(
                runmat_value::CharArray::from_code_units(vec![0xd800.into()], 1, 1).unwrap(),
            ),
        ] {
            assert_eq!(
                batch_profile_option(&[Value::from("Profile"), profile], false)
                    .unwrap_err()
                    .identifier(),
                Some("RunMat:batch:InvalidProfile")
            );
        }
        for options in [
            vec![Value::from("Profile")],
            vec![Value::from("Workspace"), Value::Num(0.)],
            vec![
                Value::from("Profile"),
                Value::from("local"),
                Value::from("Profile"),
                Value::from("Processes"),
            ],
        ] {
            assert_eq!(
                function_options(&options, false).unwrap_err().identifier(),
                Some("RunMat:batch:UnsupportedSignature")
            );
        }
        let mixed = [
            Value::from("AttachedFiles"),
            Value::from("taskStartup.m"),
            Value::from("Profile"),
            Value::from("local"),
        ];
        let parsed = function_options(&mixed, false).unwrap();
        assert_eq!(parsed.attachments, Some(&mixed[1]));
        assert_eq!(parsed.profile, Some(&mixed[3]));
        let repeated = [
            Value::from("AttachedFiles"),
            Value::from("taskStartup.m"),
            Value::from("AttachedFiles"),
            Value::from("taskFinish.m"),
        ];
        assert!(function_options(&repeated, true).is_err());
    }
}

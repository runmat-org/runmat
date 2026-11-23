//! Invocation-local rendezvous for protected TestRunnerPlugin lifecycle methods.
//! Only the selected source method can continue an admitted case or suite
//! group. Its scheduler owns test execution and teardown.

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::rc::Rc;
use std::sync::Arc;

use futures::channel::oneshot;
use futures::future::{select, Either};
use runmat_execution::{CancellationToken, PoolBackend, ProgramExecutionAssignment};
use runmat_test::context::TestExecutionContext;
use runmat_test::identity::RunId;
use runmat_test::result::ParallelTestAssignment;
use runmat_types::{ClassIdentity, ClassMethodOwner, MemberAccess, MethodName};
use runmat_value::{BoundFunctionBinding, SelectedObjectClassFacts, Value, ValueSequence};

use crate::call::descriptor::{CallableCallKind, CallableDescriptor};
use crate::context::{RuntimeContext, RuntimeContextLocalId};
use crate::execution::{RootedValue, RootedValueSequence, RuntimeContinuationFuture};
use crate::runtime_error::semantic_error;
use crate::RuntimeError;

const METHOD: &str = "runTest";
const SUITE_METHOD: &str = "runTestSuite";
const REPORT_METHOD: &str = "reportFinalizedSuite";
const PLUGIN: runmat_types::StaticClassIdentity = runmat_types::standard::UNIT_TEST_RUNNER_PLUGIN;
const RUNNER: runmat_types::StaticClassIdentity = runmat_types::standard::UNIT_TEST_RUNNER;
const DATA: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlab.unittest.plugins.plugindata.RunPluginData");

fn is_locally_selected(runtime: &RuntimeContext, binding: &BoundFunctionBinding) -> bool {
    binding.authority.admits_local(&runtime.session_lease())
        && binding.authority.local_lease(binding.function).is_some()
}

#[doc(hidden)]
pub fn selected_worker_plugin_receiver(
    runtime: &RuntimeContext,
    plugin: &Value,
) -> Result<Rc<SelectedObjectClassFacts>, RuntimeError> {
    let Value::HandleObject(handle) = plugin else {
        return Err(hook_error("the selected plugin is not a handle instance"));
    };
    if !crate::is_handle_valid(handle) {
        return Err(hook_error("the selected plugin instance is no longer live"));
    }
    crate::object::protocol::selected_graph_receiver_facts(plugin)?
        .filter(|class| {
            class.ancestry().iter().any(|parent| parent.is(PLUGIN))
                && class
                    .ancestry()
                    .iter()
                    .any(|parent| parent.is(runmat_types::standard::UNIT_TEST_PARALLELIZABLE))
                && is_locally_selected(runtime, class.constructor())
        })
        .ok_or_else(|| hook_error("the plugin has no local selected parallel definition"))
}

/// Run the public compatibility decision on the original client instance.
/// Worker restoration never repeats this method on copied receiver state.
#[doc(hidden)]
pub async fn selected_plugin_supports_parallel(
    runtime: &RuntimeContext,
    plugin: &RootedValue,
) -> Result<bool, RuntimeError> {
    if !runtime.execution().supports_test_parallel_waves()
        || runtime.execution_assignment().is_some()
        || runtime.is_cancelled()
    {
        return Err(hook_error(
            "the plugin decision requires its live native test client",
        ));
    }
    let class = selected_worker_plugin_receiver(runtime, plugin.value())?;
    let Some(method) = class.method(&MethodName::from("supportsParallel")) else {
        // Parallelizable itself admits parallel execution unless an authored
        // override on the selected receiver declares otherwise.
        return Ok(true);
    };
    if method.access != MemberAccess::Public
        || method.owner.is_static
        || method.owner.role != runmat_types::ClassMethodRole::Ordinary
        || method.is_abstract
    {
        return Err(hook_error(
            "supportsParallel is not a public instance method",
        ));
    }
    let binding = method
        .binding
        .clone()
        .filter(|binding| is_locally_selected(runtime, binding))
        .ok_or_else(|| hook_error("supportsParallel has no local selected method body"))?;
    let declaration = Arc::clone(&method.declaration);
    let arguments = crate::call::BuiltinArguments::from_borrowed(
        std::slice::from_ref(plugin.value()),
        Some(runtime),
    )?;
    let descriptor =
        CallableDescriptor::bound(binding.clone(), Vec::new(), 1, CallableCallKind::Direct)
            .with_retained_arguments(arguments)?;
    let selected = runtime
        .clone()
        .with_selected_object_class(Rc::clone(&class))
        .with_selected_method_body(class, declaration);
    let outputs =
        crate::call::descriptor::execute_retained_callable_descriptor(Some(&selected), descriptor)
            .await?;
    if runtime.is_cancelled()
        || !matches!(plugin.value(), Value::HandleObject(handle) if crate::is_handle_valid(handle))
    {
        return Err(hook_error(
            "the original plugin was retired during supportsParallel",
        ));
    }
    match outputs.as_slice() {
        [Value::Bool(value)] => Ok(*value),
        [Value::LogicalArray(value)] => match value.data.as_slice() {
            [0] => Ok(false),
            [1] => Ok(true),
            _ => Err(hook_error("supportsParallel must return a scalar logical")),
        },
        _ => Err(hook_error("supportsParallel must return a scalar logical")),
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum LifecycleSelection {
    Case(TestExecutionContext),
    WorkerSuite {
        worker: ProgramExecutionAssignment,
        run: RunId,
        suite: ParallelTestAssignment,
    },
    ClientReport {
        run: RunId,
        suite: ParallelTestAssignment,
    },
}

impl LifecycleSelection {
    fn method(&self) -> &'static str {
        match self {
            Self::Case(_) => METHOD,
            Self::WorkerSuite { .. } => SUITE_METHOD,
            Self::ClientReport { .. } => REPORT_METHOD,
        }
    }

    fn data_class(&self) -> runmat_types::StaticClassIdentity {
        match self {
            Self::Case(_) => DATA,
            Self::WorkerSuite { .. } => super::suite_plugin_data::WORKER_DATA,
            Self::ClientReport { .. } => super::suite_plugin_data::FINALIZED_DATA,
        }
    }

    fn verify_worker(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        if let Self::WorkerSuite { worker, .. } = self {
            if worker.backend != PoolBackend::LocalProcesses
                || runtime.execution_assignment().as_ref() != Some(worker)
            {
                return Err(hook_error(
                    "the selected suite continuation is not on its original worker assignment",
                ));
            }
        }
        if matches!(self, Self::ClientReport { .. }) && runtime.execution_assignment().is_some() {
            return Err(hook_error(
                "finalized suite reporting belongs to the native client",
            ));
        }
        Ok(())
    }
}

pub(crate) struct ProtectedRunTestHook {
    session: RuntimeContextLocalId,
    selection: LifecycleSelection,
    runner: Option<RootedValue>,
    plugin: RootedValue,
    data: RootedValue,
    communication: Option<Rc<super::suite_plugin_data::SelectedCommunicationBuffer>>,
    class: Rc<SelectedObjectClassFacts>,
    owner: ClassMethodOwner,
    binding: BoundFunctionBinding,
    alive: Rc<Cell<bool>>,
    resume: RefCell<Option<oneshot::Sender<RunTestMethodRequest>>>,
}

/// A one-shot request to execute exactly the method scope represented by the
/// scheduler's original attempt. It carries no executable program or source.
struct RunTestMethodRequest {
    selection: LifecycleSelection,
    completion: oneshot::Sender<()>,
    alive: Rc<Cell<bool>>,
}

impl RunTestMethodRequest {
    /// Acknowledge only after the existing scheduler has settled the selected
    /// setup, body, teardown, and corresponding result projection.
    fn complete(self, selection: &LifecycleSelection) -> Result<(), RuntimeError> {
        if !self.alive.get() || &self.selection != selection {
            return Err(hook_error(
                "the superclass continuation names a different scheduler selection",
            ));
        }
        self.completion.send(()).map_err(|()| {
            hook_error("the selected protected method stopped waiting for the test attempt")
        })
    }
}

/// Retire the pending capability on every outer completion, error, or drop.
/// Holding an old runtime projection or PluginData object does not reopen it.
struct RunTestHookLifetime(Rc<ProtectedRunTestHook>);

impl Drop for RunTestHookLifetime {
    fn drop(&mut self) {
        self.0.alive.set(false);
        self.0.resume.borrow_mut().take();
    }
}

pub struct SelectedRunTestHook {
    callback: RuntimeContinuationFuture<'static, RootedValueSequence>,
    request: oneshot::Receiver<RunTestMethodRequest>,
    lifetime: RunTestHookLifetime,
}

impl SelectedRunTestHook {
    /// Poll the real selected override until it either settles or delegates
    /// to its base. The driver is owned by the original scheduler: it must
    /// update the exact PluginData before returning a successful receipt.
    pub async fn drive<F, Fut>(
        self,
        attempt: &TestExecutionContext,
        drive_method: F,
    ) -> Result<(), RuntimeError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(), RuntimeError>>,
    {
        self.drive_selection(&LifecycleSelection::Case(attempt.clone()), drive_method)
            .await
    }

    async fn drive_selection<F, Fut>(
        self,
        selection: &LifecycleSelection,
        drive_method: F,
    ) -> Result<(), RuntimeError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(), RuntimeError>>,
    {
        let Self {
            callback,
            request,
            lifetime,
        } = self;
        if selection != &lifetime.0.selection {
            return Err(hook_error(
                "the selected plugin belongs to a different scheduler selection",
            ));
        }
        match select(callback, request).await {
            Either::Left((result, _)) => {
                result?;
                Err(hook_error(
                    "the selected plugin returned without delegating to its superclass",
                ))
            }
            Either::Right((request, callback)) => {
                let request = request.map_err(|_| {
                    hook_error("the selected plugin retired before delegating to its superclass")
                })?;
                drive_method().await?;
                request.complete(selection)?;
                // Resume this exact callback after the original method has
                // settled. Do not re-enter the class method or replay tests.
                callback.await?;
                Ok(())
            }
        }
    }
}

/// One already-restored authored plugin around exactly one admitted worker
/// group. This does not create, pick, or run a worker assignment.
#[doc(hidden)]
pub struct SelectedWorkerSuiteHook {
    session: RuntimeContextLocalId,
    cancellation: CancellationToken,
    selection: LifecycleSelection,
    dispatch: WorkerSuiteDispatch,
}

// One dispatch is built per worker suite run; boxing the authored hook buys nothing.
#[allow(clippy::large_enum_variant)]
enum WorkerSuiteDispatch {
    Authored(SelectedRunTestHook),
    FrameworkDefault {
        plugin: RootedValue,
        class: Rc<SelectedObjectClassFacts>,
        data: RootedValue,
    },
}

impl SelectedWorkerSuiteHook {
    pub async fn drive<F, Fut>(
        self,
        runtime: &RuntimeContext,
        run: &RunId,
        suite: &ParallelTestAssignment,
        drive_suite: F,
    ) -> Result<(), RuntimeError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(), RuntimeError>>,
    {
        let worker = runtime.execution_assignment().ok_or_else(|| {
            hook_error("the selected suite continuation has no worker assignment")
        })?;
        if runtime.local_identity() != self.session
            || runtime.is_cancelled()
            || self.cancellation.is_cancelled()
        {
            return Err(hook_error(
                "the selected suite continuation belongs to a different or retired runtime",
            ));
        }
        let selection = LifecycleSelection::WorkerSuite {
            worker,
            run: run.clone(),
            suite: suite.clone(),
        };
        if self.selection != selection {
            return Err(hook_error(
                "the selected plugin belongs to a different scheduler selection",
            ));
        }
        selection.verify_worker(runtime)?;
        match self.dispatch {
            WorkerSuiteDispatch::Authored(hook) => {
                hook.drive_selection(&selection, drive_suite).await
            }
            WorkerSuiteDispatch::FrameworkDefault {
                plugin,
                class,
                data,
            } => {
                require_framework_handle(data.value(), selection.data_class())?;
                let current = selected_worker_plugin_receiver(runtime, plugin.value())?;
                if !Rc::ptr_eq(&class, &current) {
                    return Err(hook_error("the selected default plugin receiver changed"));
                }
                // The framework's default performs the already-selected group
                // once. With no override there is no suspended method to resume.
                drive_suite().await
            }
        }
    }
}

/// Prepare the registered plugin's actual protected method on its selected
/// issuing runtime. Only Core's admitted scheduler supplies test data and
/// drives the companion request while the callback is suspended.
#[doc(hidden)]
pub fn prepare_selected_run_test_hook(
    runtime: &RuntimeContext,
    attempt: TestExecutionContext,
    runner: RootedValue,
    plugin: RootedValue,
    data: RootedValue,
) -> Result<SelectedRunTestHook, RuntimeError> {
    require_framework_handle(runner.value(), RUNNER)?;
    prepare_lifecycle_hook(
        runtime,
        LifecycleSelection::Case(attempt),
        Some(runner),
        plugin,
        data,
        None,
    )
}

#[doc(hidden)]
pub fn prepare_selected_worker_suite_hook(
    runtime: &RuntimeContext,
    worker: ProgramExecutionAssignment,
    run: RunId,
    suite: ParallelTestAssignment,
    plugin: RootedValue,
    data: &super::SelectedSuitePluginData,
) -> Result<SelectedWorkerSuiteHook, RuntimeError> {
    data.verify_selection(runtime, &run, &suite)?;
    let selection = LifecycleSelection::WorkerSuite { worker, run, suite };
    selection.verify_worker(runtime)?;
    let class = selected_worker_plugin_receiver(runtime, plugin.value())?;
    let dispatch = if uses_framework_suite_default(&class, selection.method()) {
        require_framework_handle(data.receiver().value(), selection.data_class())?;
        WorkerSuiteDispatch::FrameworkDefault {
            plugin,
            class,
            data: data.receiver().clone(),
        }
    } else {
        WorkerSuiteDispatch::Authored(prepare_lifecycle_hook(
            runtime,
            selection.clone(),
            None,
            plugin,
            data.receiver().clone(),
            Some(data.communication()),
        )?)
    };
    Ok(SelectedWorkerSuiteHook {
        session: runtime.local_identity(),
        cancellation: runtime.cancellation(),
        selection,
        dispatch,
    })
}

/// Deliver one already-settled group on the original selected client.
/// Superclass delegation acknowledges reporting; it never drives tests again.
#[doc(hidden)]
pub async fn report_selected_plugin_group(
    runtime: &RuntimeContext,
    run: RunId,
    suite: ParallelTestAssignment,
    plugin: RootedValue,
    data: &super::SelectedSuitePluginData,
) -> Result<(), RuntimeError> {
    data.verify_selection(runtime, &run, &suite)?;
    let selection = LifecycleSelection::ClientReport { run, suite };
    selection.verify_worker(runtime)?;
    let class = selected_worker_plugin_receiver(runtime, plugin.value())?;
    if uses_framework_suite_default(&class, selection.method()) {
        // The framework has already validated and settled this receipt.
        // With no customization there is no client method to invoke.
        return require_framework_handle(data.receiver().value(), selection.data_class());
    }
    prepare_lifecycle_hook(
        runtime,
        selection.clone(),
        None,
        plugin,
        data.receiver().clone(),
        Some(data.communication()),
    )?
    .drive_selection(&selection, || async { Ok(()) })
    .await
}

fn uses_framework_suite_default(class: &SelectedObjectClassFacts, method: &str) -> bool {
    let declarations = class.declarations();
    // Match the same two exact framework parent edges that the staged
    // frontend admits. A method with a declaration but no usable body is an
    // error, including private, static, abstract or foreign authored methods.
    declarations
        .class_declarations()
        .get(class.class())
        .is_some_and(|decl| {
            let parents = &decl.direct_superclasses;
            parents.len() == 2
                && parents.iter().any(|class| class.is(PLUGIN))
                && parents
                    .iter()
                    .any(|class| class.is(runmat_types::standard::UNIT_TEST_PARALLELIZABLE))
        })
        && !declarations
            .owner_methods()
            .keys()
            .any(|owner| owner.method.0 == method)
}

fn prepare_lifecycle_hook(
    runtime: &RuntimeContext,
    selection: LifecycleSelection,
    runner: Option<RootedValue>,
    plugin: RootedValue,
    data: RootedValue,
    communication: Option<Rc<super::suite_plugin_data::SelectedCommunicationBuffer>>,
) -> Result<SelectedRunTestHook, RuntimeError> {
    selection.verify_worker(runtime)?;
    require_framework_handle(data.value(), selection.data_class())?;
    let Value::HandleObject(handle) = plugin.value() else {
        return Err(hook_error("the registered plugin is not a handle instance"));
    };
    if !crate::is_handle_valid(handle) {
        return Err(hook_error(
            "the registered plugin instance is no longer live",
        ));
    }
    if let Some(runner) = &runner {
        require_registered_plugin(runner.value(), handle)?;
    }
    let class = match &selection {
        LifecycleSelection::Case(_) => {
            crate::object::protocol::selected_graph_receiver_facts(plugin.value())?
                .filter(|class| class.ancestry().iter().any(|parent| parent.is(PLUGIN)))
                .ok_or_else(|| {
                    hook_error("the plugin has no selected TestRunnerPlugin definition")
                })?
        }
        LifecycleSelection::WorkerSuite { .. } | LifecycleSelection::ClientReport { .. } => {
            selected_worker_plugin_receiver(runtime, plugin.value())?
        }
    };
    let method = class
        .method(&MethodName::from(selection.method()))
        .filter(|method| {
            method.access == MemberAccess::Protected
                && !method.owner.is_static
                && !method.is_abstract
                && &method.owner.declaring_class == class.class()
        })
        .ok_or_else(|| {
            hook_error("the registered plugin has no selected protected lifecycle override")
        })?;
    let binding = method
        .binding
        .clone()
        .filter(|binding| is_locally_selected(runtime, binding))
        .ok_or_else(|| hook_error("the protected lifecycle body belongs to a different runtime"))?;
    let declaration = Arc::clone(&method.declaration);
    let arguments = crate::call::BuiltinArguments::from_borrowed(
        &[plugin.value().clone(), data.value().clone()],
        Some(runtime),
    )?;
    let descriptor =
        CallableDescriptor::bound(binding.clone(), Vec::new(), 0, CallableCallKind::Direct)
            .with_retained_arguments(arguments)?;
    let (resume, request) = oneshot::channel();
    let hook = Rc::new(ProtectedRunTestHook {
        session: runtime.local_identity(),
        selection,
        runner,
        plugin,
        data,
        communication,
        class: Rc::clone(&class),
        owner: declaration.owner.clone(),
        binding: binding.clone(),
        alive: Rc::new(Cell::new(true)),
        resume: RefCell::new(Some(resume)),
    });
    let selected = runtime
        .clone()
        .with_selected_object_class(class.clone())
        .with_selected_method_body(class, declaration)
        .with_protected_run_test_hook(Rc::clone(&hook));
    let callback = crate::execution::rooted_continuation::admit_rooted_future_with(
        Some(selected),
        "protected TestRunnerPlugin lifecycle override",
        crate::execution::rooted_continuation::semantic_control_error,
        move |selected| async move {
            crate::call::descriptor::execute_retained_callable_descriptor(
                selected.as_ref(),
                descriptor,
            )
            .await
        },
    );
    Ok(SelectedRunTestHook {
        callback,
        request,
        lifetime: RunTestHookLifetime(hook),
    })
}

fn use_group_communication(
    runtime: &RuntimeContext,
    plugin: &Value,
    receiver: &Value,
) -> Result<Rc<super::suite_plugin_data::SelectedCommunicationBuffer>, RuntimeError> {
    let hook = runtime
        .protected_run_test_hook()
        .filter(|hook| hook.alive.get() && hook.session == runtime.local_identity())
        .ok_or_else(|| {
            hook_error("the plugin buffer requires its active selected group callback")
        })?;
    hook.selection.verify_worker(runtime)?;
    if runtime.is_cancelled()
        || runtime
            .selected_method_frame_access(
                &hook.owner,
                runmat_types::FunctionId(hook.binding.function),
            )?
            .is_none()
        || !same_live_handle(plugin, hook.plugin.value())
    {
        return Err(hook_error(
            "the current plugin does not own this group buffer",
        ));
    }
    let communication = hook
        .communication
        .as_ref()
        .filter(|communication| same_live_handle(receiver, communication.receiver().value()))
        .ok_or_else(|| hook_error("the supplied buffer is not from the active group"))?;
    Ok(Rc::clone(communication))
}

pub(crate) fn store_group_value(
    runtime: &RuntimeContext,
    plugin: &Value,
    receiver: &Value,
    value: &Value,
) -> Result<(), RuntimeError> {
    use_group_communication(runtime, plugin, receiver)?.store(value)
}

pub(crate) fn retrieve_group_value(
    runtime: &RuntimeContext,
    plugin: &Value,
    receiver: &Value,
    default: Option<&Value>,
) -> Result<Value, RuntimeError> {
    use_group_communication(runtime, plugin, receiver)?.retrieve(default)
}

/// Intercept just the protected base method, after the language superclass
/// path authenticated the active receiver method. All other superclass calls
/// still resolve their ordinary frozen body.
pub(crate) async fn resume_selected_run_test_hook(
    runtime: &RuntimeContext,
    superclass: &ClassIdentity,
    name: &MethodName,
    args: &[Value],
    class: &Rc<SelectedObjectClassFacts>,
    requested_outputs: usize,
) -> Option<Result<RootedValueSequence, RuntimeError>> {
    if !superclass.is(PLUGIN) {
        return None;
    }
    let hook = runtime.protected_run_test_hook()?;
    if name.0 != hook.selection.method() {
        return None;
    }
    Some(
        async {
            if requested_outputs != 0 || !hook.alive.get() || runtime.is_cancelled() {
                return Err(hook_error(
                    "the test lifecycle requires a live no-output superclass call",
                ));
            }
            if runtime.local_identity() != hook.session
                || !Rc::ptr_eq(class, &hook.class)
                || runtime
                    .selected_method_frame_access(
                        &hook.owner,
                        runmat_types::FunctionId(hook.binding.function),
                    )?
                    .is_none()
            {
                return Err(hook_error(
                    "the current method frame does not own this test continuation",
                ));
            }
            hook.selection.verify_worker(runtime)?;
            if let Some(runner) = &hook.runner {
                require_framework_handle(runner.value(), RUNNER)?;
            }
            let [plugin, data] = args else {
                return Err(hook_error(
                    "the test lifecycle requires the original plugin and PluginData",
                ));
            };
            if !same_live_handle(plugin, hook.plugin.value())
                || !same_live_handle(data, hook.data.value())
            {
                return Err(hook_error(
                    "the test lifecycle must receive the original plugin and PluginData instances",
                ));
            }
            let request = hook.resume.borrow_mut().take().ok_or_else(|| {
                hook_error("this test method continuation has already been consumed or retired")
            })?;
            let (complete, completion) = oneshot::channel();
            request
                .send(RunTestMethodRequest {
                    selection: hook.selection.clone(),
                    completion: complete,
                    alive: Rc::clone(&hook.alive),
                })
                .map_err(|_| hook_error("the selected test scheduler is no longer active"))?;
            completion
                .await
                .map_err(|_| hook_error("the selected test was not settled by its scheduler"))?;
            hook.selection.verify_worker(runtime)?;
            if !hook.alive.get() || runtime.is_cancelled() {
                return Err(hook_error("the selected test continuation was retired"));
            }
            RootedValueSequence::in_context(ValueSequence::empty(), runtime)
        }
        .await,
    )
}

fn same_live_handle(candidate: &Value, selected: &Value) -> bool {
    matches!((candidate, selected), (Value::HandleObject(candidate), Value::HandleObject(selected))
        if candidate.class_name == selected.class_name && candidate.target == selected.target
            && crate::is_handle_valid(candidate))
}

fn require_registered_plugin(
    runner: &Value,
    plugin: &runmat_value::HandleRef,
) -> Result<(), RuntimeError> {
    let Value::HandleObject(runner) = runner else {
        return Err(hook_error("the selected runner is not a handle instance"));
    };
    let registered = runmat_gc::gc_with_value(&runner.target, |target| {
        let Value::Object(object) = target else {
            return false;
        };
        let Some(Value::Cell(plugins)) = object.property("Plugins") else {
            return false;
        };
        plugins.data().iter().any(|entry| {
            matches!(entry, Value::HandleObject(entry) if entry.class_name == plugin.class_name
                && entry.target == plugin.target)
        })
    })
    .map_err(|_| hook_error("the selected runner is no longer available"))?;
    if !registered {
        return Err(hook_error(
            "the plugin was not registered on the selected runner",
        ));
    }
    Ok(())
}

fn require_framework_handle(
    value: &Value,
    class: runmat_types::StaticClassIdentity,
) -> Result<(), RuntimeError> {
    let Value::HandleObject(handle) = value else {
        return Err(hook_error(
            "the runner or PluginData is not a selected framework handle",
        ));
    };
    if !handle.class_name.is(class) || !crate::is_handle_valid(handle) {
        return Err(hook_error(
            "the selected framework handle is foreign or retired",
        ));
    }
    let authentic = runmat_gc::gc_with_value(&handle.target, |target| {
        matches!(target, Value::Object(object) if object.is_class(class) && object.selected_class().is_none())
    }).map_err(|_| hook_error("the selected framework handle is no longer available"))?;
    if !authentic {
        return Err(hook_error(
            "the selected framework handle has no native definition",
        ));
    }
    Ok(())
}

fn hook_error(message: &'static str) -> RuntimeError {
    semantic_error("RunMat:Testing:ProtectedRunTest", message)
}

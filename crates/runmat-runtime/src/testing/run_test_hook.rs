//! The invocation-local rendezvous for a protected TestRunnerPlugin method.
//! Only the selected source method can continue an admitted case. The case's
//! scheduler remains the sole owner of test execution and fixture teardown.

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::rc::Rc;

use futures::channel::oneshot;
use futures::future::{select, Either};
use runmat_test::context::TestExecutionContext;
use runmat_types::{ClassIdentity, ClassMethodOwner, MemberAccess, MethodName};
use runmat_value::{BoundFunctionBinding, SelectedObjectClassFacts, Value, ValueSequence};

use crate::call::descriptor::{CallableCallKind, CallableDescriptor};
use crate::context::{RuntimeContext, RuntimeContextLocalId};
use crate::execution::{RootedValue, RootedValueSequence, RuntimeContinuationFuture};
use crate::runtime_error::semantic_error;
use crate::RuntimeError;

const METHOD: &str = "runTest";
const PLUGIN: runmat_types::StaticClassIdentity = runmat_types::standard::UNIT_TEST_RUNNER_PLUGIN;
const RUNNER: runmat_types::StaticClassIdentity = runmat_types::standard::UNIT_TEST_RUNNER;
const DATA: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("matlab.unittest.plugins.plugindata.RunPluginData");

pub(crate) struct ProtectedRunTestHook {
    session: RuntimeContextLocalId,
    attempt: TestExecutionContext,
    runner: RootedValue,
    plugin: RootedValue,
    data: RootedValue,
    class: Rc<SelectedObjectClassFacts>,
    owner: ClassMethodOwner,
    binding: BoundFunctionBinding,
    alive: Rc<Cell<bool>>,
    resume: RefCell<Option<oneshot::Sender<RunTestMethodRequest>>>,
}

/// A one-shot request to execute exactly the method scope represented by the
/// scheduler's original attempt. It carries no executable program or source.
struct RunTestMethodRequest {
    attempt: TestExecutionContext,
    completion: oneshot::Sender<()>,
    alive: Rc<Cell<bool>>,
}

impl RunTestMethodRequest {
    /// Acknowledge only after the existing scheduler has settled the selected
    /// setup, body, teardown, and corresponding result projection.
    fn complete(self, attempt: &TestExecutionContext) -> Result<(), RuntimeError> {
        if !self.alive.get() || &self.attempt != attempt {
            return Err(hook_error(
                "the superclass continuation names a different test attempt",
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
        let Self {
            callback,
            request,
            lifetime,
        } = self;
        if attempt != &lifetime.0.attempt {
            return Err(hook_error(
                "the selected plugin belongs to a different test attempt",
            ));
        }
        match select(callback, request).await {
            Either::Left((result, _)) => {
                result?;
                Err(hook_error(
                    "the selected plugin returned without calling runTest on its superclass",
                ))
            }
            Either::Right((request, callback)) => {
                let request = request.map_err(|_| {
                    hook_error("the selected plugin retired before delegating to its superclass")
                })?;
                drive_method().await?;
                request.complete(attempt)?;
                // Resume this exact callback after the original method has
                // settled. Do not re-enter the class method or replay tests.
                callback.await?;
                Ok(())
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
    require_framework_handle(data.value(), DATA)?;
    let Value::HandleObject(handle) = plugin.value() else {
        return Err(hook_error("the registered plugin is not a handle instance"));
    };
    if !crate::is_handle_valid(handle) {
        return Err(hook_error(
            "the registered plugin instance is no longer live",
        ));
    }
    require_registered_plugin(runner.value(), handle)?;
    let class = crate::object::protocol::selected_graph_receiver_facts(plugin.value())?
        .filter(|class| class.ancestry().iter().any(|parent| parent.is(PLUGIN)))
        .ok_or_else(|| hook_error("the plugin has no selected TestRunnerPlugin definition"))?;
    let method = class
        .method(&MethodName::from(METHOD))
        .filter(|method| {
            method.access == MemberAccess::Protected
                && !method.owner.is_static
                && !method.is_abstract
                && &method.owner.declaring_class == class.class()
        })
        .ok_or_else(|| {
            hook_error("the registered plugin has no selected protected runTest override")
        })?;
    let binding = method
        .binding
        .clone()
        .filter(|binding| {
            binding.authority.admits_local(&runtime.session_lease())
                && binding.authority.local_lease(binding.function).is_some()
        })
        .ok_or_else(|| hook_error("the protected runTest body belongs to a different runtime"))?;
    let owner = method.owner.clone();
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
        attempt,
        runner,
        plugin,
        data,
        class: Rc::clone(&class),
        owner: owner.clone(),
        binding: binding.clone(),
        alive: Rc::new(Cell::new(true)),
        resume: RefCell::new(Some(resume)),
    });
    let selected = runtime
        .clone()
        .with_selected_object_class(class.clone())
        .with_selected_method_body(class, owner, binding)
        .with_protected_run_test_hook(Rc::clone(&hook));
    let callback = crate::execution::rooted_continuation::admit_rooted_future_with(
        Some(selected),
        "protected TestRunnerPlugin.runTest override",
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
    if !superclass.is(PLUGIN) || name.0 != METHOD {
        return None;
    }
    let Some(hook) = runtime.protected_run_test_hook() else {
        return None;
    };
    Some(
        async {
            if requested_outputs != 0 || !hook.alive.get() || runtime.is_cancelled() {
                return Err(hook_error(
                    "runTest requires a live no-output superclass call",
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
            require_framework_handle(hook.runner.value(), RUNNER)?;
            let [plugin, data] = args else {
                return Err(hook_error(
                    "runTest requires the original plugin and PluginData",
                ));
            };
            if !same_live_handle(plugin, hook.plugin.value())
                || !same_live_handle(data, hook.data.value())
            {
                return Err(hook_error(
                    "runTest must receive the original plugin and PluginData instances",
                ));
            }
            let request = hook.resume.borrow_mut().take().ok_or_else(|| {
                hook_error("this test method continuation has already been consumed or retired")
            })?;
            let (complete, completion) = oneshot::channel();
            request
                .send(RunTestMethodRequest {
                    attempt: hook.attempt.clone(),
                    completion: complete,
                    alive: Rc::clone(&hook.alive),
                })
                .map_err(|_| hook_error("the selected test scheduler is no longer active"))?;
            completion
                .await
                .map_err(|_| hook_error("the selected test was not settled by its scheduler"))?;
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

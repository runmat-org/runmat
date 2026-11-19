//! Session-local scheduler callback and its publication boundary.

use super::{host_allocation::CapturedHostAllocation, RuntimeContext};
use crate::call::{
    descriptor::{CallableTarget, RepeatableCallable},
    BuiltinArguments,
};
use crate::execution::{RootedValue, RootedValueSequence};
use crate::{BuiltinResult, RuntimeError};
use runmat_value::Value;
use std::cell::{Cell, RefCell};
use std::future::{poll_fn, Future};
use std::rc::Rc;

const MESSAGE: &str = "dctSchedulerMessage";
const SETTER: &str = "setSchedulerMessageHandler";

#[derive(Default)]
pub(crate) struct SchedulerMessages {
    handler: RefCell<Option<Rc<RepeatableCallable>>>,
    delivering: Cell<bool>,
}

impl std::fmt::Debug for SchedulerMessages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SchedulerMessages")
            .field("delivering", &self.delivering.get())
            .finish_non_exhaustive()
    }
}

struct Delivery<'a>(&'a Cell<bool>);

impl Drop for Delivery<'_> {
    fn drop(&mut self) {
        self.0.set(false);
    }
}

fn error(name: &'static str, identifier: &'static str, message: &'static str) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin(name)
        .with_identifier(identifier)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn authority_error(
    runtime: &RuntimeContext,
    name: &'static str,
    source: super::host_allocation::HostAllocationError,
) -> RuntimeError {
    let mut failure = super::host_allocation::host_allocation_runtime_error(
        Some(runtime),
        "RunMat:schedulerMessages:AuthorityChanged",
        "scheduler message authority is no longer current",
        source,
    );
    failure.context = failure.context.with_builtin(name);
    failure.gpu_gather_retry = crate::GpuGatherRetry::Never;
    failure
}

pub(crate) fn install(
    runtime: &RuntimeContext,
    callback: &Value,
) -> BuiltinResult<RootedValueSequence> {
    if !callback.is_function_handle() {
        return Err(error(
            SETTER,
            "RunMat:setSchedulerMessageHandler:InvalidInput",
            "setSchedulerMessageHandler expects a function handle",
        ));
    }
    let unavailable = || {
        error(
        SETTER,
        "RunMat:setSchedulerMessageHandler:UnretainedHandler",
        "scheduler messages require a callable selected by the current program and valid beyond this invocation",
    )
    };
    if matches!(callback, Value::ScopedFunctionHandle(_)) {
        return Err(unavailable());
    }
    let program = runtime.selected_graph_program().ok_or_else(unavailable)?;
    super::host_allocation::require_unbounded_workspace(
        Some(runtime),
        SETTER,
        "retaining a scheduler callback requires an unrestricted workspace",
    )?;
    let authority = capture_unbounded(runtime, SETTER)?;
    let original = RootedValue::in_captured_context(callback.clone(), runtime, &authority)?;
    let selected = {
        let _selected = runtime.enter();
        program.select_repeatable_callable(runtime, original)
    }?;
    if matches!(
        selected.selected_target(),
        CallableTarget::Scoped(_)
            | CallableTarget::FevalForward(_)
            | CallableTarget::RetainedFevalForward(_)
    ) {
        return Err(unavailable());
    }
    authority
        .check(runtime)
        .map_err(|cause| authority_error(runtime, SETTER, cause))?;
    let previous = runtime
        .state()
        .scheduler_messages
        .handler
        .replace(Some(Rc::new(selected)));
    drop(previous);
    Ok(RootedValueSequence::empty())
}

pub(crate) async fn publish(
    runtime: &RuntimeContext,
    arguments: BuiltinArguments,
) -> BuiltinResult<RootedValueSequence> {
    let Some(level) = arguments.first().and_then(double_scalar) else {
        return Err(invalid_message());
    };
    if !level.is_finite()
        || level < 0.0
        || level.fract() != 0.0
        || !arguments.get(1).is_some_and(scalar_format)
    {
        return Err(invalid_message());
    }
    let messages = &runtime.state().scheduler_messages;
    let Some(handler) = messages.handler.borrow().clone() else {
        return Ok(RootedValueSequence::empty());
    };
    super::host_allocation::require_unbounded_workspace(
        Some(runtime),
        MESSAGE,
        "arbitrary scheduler format and callback scratch require an unrestricted workspace",
    )?;
    let authority = capture_unbounded(runtime, MESSAGE)?;
    if messages.delivering.replace(true) {
        return Err(error(
            MESSAGE,
            "RunMat:dctSchedulerMessage:HandlerBusy",
            "a scheduler message handler is already running in this session",
        ));
    }
    let _delivery = Delivery(&messages.delivering);
    let check = || {
        authority
            .check(runtime)
            .map_err(|cause| authority_error(runtime, MESSAGE, cause))?;
        if !messages
            .handler
            .borrow()
            .as_ref()
            .is_some_and(|current| Rc::ptr_eq(current, &handler))
        {
            return Err(error(
                MESSAGE,
                "RunMat:dctSchedulerMessage:HandlerChanged",
                "the selected scheduler message handler changed during delivery",
            ));
        }
        Ok(())
    };
    let format = arguments.into_range(1..).map_err(|_| invalid_message())?;
    let text = poll_checked(
        &check,
        crate::dispatcher::call_retained_builtin_single("sprintf", format, Some(runtime)),
    )
    .await?;
    let arguments =
        BuiltinArguments::from_borrowed(std::slice::from_ref(text.value()), Some(runtime))?;
    poll_checked(&check, handler.invoke_retained(Some(runtime), arguments, 0)).await?;
    Ok(RootedValueSequence::empty())
}

async fn poll_checked<T>(
    check: &impl Fn() -> BuiltinResult<()>,
    future: impl Future<Output = BuiltinResult<T>>,
) -> BuiltinResult<T> {
    let mut future = std::pin::pin!(future);
    poll_fn(|cx| {
        check()?;
        let result = future.as_mut().poll(cx);
        check()?;
        result
    })
    .await
}

fn capture_unbounded(
    runtime: &RuntimeContext,
    name: &'static str,
) -> BuiltinResult<CapturedHostAllocation> {
    let authority = CapturedHostAllocation::capture(runtime)
        .map_err(|cause| authority_error(runtime, name, cause))?;
    if authority.is_managed() {
        let cause = super::host_allocation::HostAllocationError::Resource(
            super::host_effect::HostEffectAllocationError::Unavailable,
        );
        return Err(authority_error(runtime, name, cause));
    }
    Ok(authority)
}

fn invalid_message() -> RuntimeError {
    error(
        MESSAGE,
        "RunMat:dctSchedulerMessage:InvalidInput",
        "dctSchedulerMessage expects a nonnegative integer level and a format string",
    )
}

fn scalar_format(value: &Value) -> bool {
    match value {
        Value::String(text) => text.as_str().is_some(),
        Value::StringArray(array) => {
            array.validate_layout().is_ok()
                && matches!(array.data(), [text] if text.as_str().is_some())
        }
        Value::CharArray(array) => {
            array.validate_layout().is_ok()
                && crate::builtins::common::shape::effective_rank(array.shape()) == 2
                && (array.rows == 1 || (array.rows == 0 && array.cols == 0))
        }
        _ => false,
    }
}

fn double_scalar(value: &Value) -> Option<f64> {
    match value {
        Value::Num(value) => Some(*value),
        Value::Tensor(tensor) if tensor.len() == 1 && tensor.shape().iter().all(|&n| n == 1) => {
            tensor.as_f64_slice()?.first().copied()
        }
        _ => None,
    }
}

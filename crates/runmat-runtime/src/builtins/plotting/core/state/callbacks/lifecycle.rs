//! Foreground lifecycle calls use the same retained callable and source owner
//! as pointer callbacks. They never create a host gesture or drain the queue.

use super::super::{
    graphics_receiver, map_figure_error, registry, FigureState, GraphicsPropertySelection,
    PlotRegistry,
};
use super::{retain_behavior_in_context, PlotCallableToken};
use crate::builtins::plotting::coordinate_admission::CoordinateWork;
use crate::context::{GraphicsLifecycleDiscovery, RuntimeContext, SessionSourceEvaluation};
use crate::execution::RootedValue;
use crate::BuiltinResult;
use runmat_value::{GraphicsReceiverRef, Tensor, Value};
use std::{future::Future, sync::Arc};

const MAX_COMMAND_BYTES: usize = 4096;

#[derive(Clone)]
pub(in super::super) struct LifecycleAction {
    body: Option<PlotCallableToken>,
    name: &'static str,
}

impl LifecycleAction {
    pub(in super::super) fn prepare(
        runtime: &RuntimeContext,
        value: &Value,
        name: &'static str,
        source_label: &'static str,
    ) -> BuiltinResult<Self> {
        let work = CoordinateWork::admit(Some(runtime), name)?;
        if !body_present(value, name)? {
            return Ok(Self { body: None, name });
        }
        let token = retain_behavior_in_context(Some(runtime), value.clone(), name)?;
        let selected = token
            .prepare_behavior(runtime)?
            .ok_or_else(|| error(name, "no selected lifecycle callback owner"))?;
        let source = token
            .source_text(&selected)
            .map(|source| {
                SessionSourceEvaluation::prepare(
                    &selected,
                    Arc::from(source),
                    Arc::from(source_label),
                    0,
                )
            })
            .transpose()?;
        if let Some(source) = source {
            token.retain_prepared_source(runtime, source)?;
        }
        work.check()?;
        Ok(Self {
            body: Some(token),
            name,
        })
    }

    pub(in super::super) fn authored(&self, runtime: &RuntimeContext) -> BuiltinResult<Value> {
        match &self.body {
            Some(token) => token.resolve_in_context(runtime),
            None => Ok(Value::CharArray(runmat_value::CharArray::new_row(""))),
        }
    }

    pub(in super::super) fn is_callable(&self) -> bool {
        self.body.is_some()
    }

    /// True when the callback is a value of `runtime`'s session. A Figure
    /// set up by another (or an ended) session keeps that session's callback.
    #[cfg_attr(
        not(any(
            all(feature = "gui", not(target_arch = "wasm32")),
            all(feature = "plot-web", target_arch = "wasm32")
        )),
        allow(dead_code)
    )]
    pub(in super::super) fn belongs_to(&self, runtime: &RuntimeContext) -> bool {
        self.body
            .as_ref()
            .is_some_and(|token| token.belongs_to(runtime))
    }

    pub(in super::super) async fn invoke(
        &self,
        runtime: &RuntimeContext,
        receiver: &GraphicsReceiverRef,
        validate: impl Fn(&PlotRegistry, &GraphicsPropertySelection) -> BuiltinResult<()>,
    ) -> BuiltinResult<()> {
        self.invoke_with_event(runtime, receiver, None, validate)
            .await
    }

    /// Run the callback with a typed event built from its source object.
    /// `None` passes the empty event that lifecycle calls use.
    pub(in super::super) async fn invoke_with_event(
        &self,
        runtime: &RuntimeContext,
        receiver: &GraphicsReceiverRef,
        event: Option<&EventBuilder<'_>>,
        validate: impl Fn(&PlotRegistry, &GraphicsPropertySelection) -> BuiltinResult<()>,
    ) -> BuiltinResult<()> {
        let Some(token) = &self.body else {
            return Ok(());
        };
        let selection = GraphicsPropertySelection::capture(receiver.clone())
            .map_err(|cause| map_figure_error(self.name, cause))?;
        {
            let guard = registry();
            validate(&guard, &selection)?;
        }
        let mut selected = token
            .prepare_behavior(runtime)?
            .ok_or_else(|| error(self.name, "lifecycle callback owner has retired"))?;
        let source = token.prepared_source(&selected)?;
        let cancellation = runtime.cancellation();
        selected = selected
            .with_cancellation_token(cancellation.clone())
            .with_graphics_callback_mutation(runtime.graphics_callback_mutation());
        let discovery = GraphicsLifecycleDiscovery::new(
            runtime,
            selection.figure_receiver().clone(),
            receiver.clone(),
        );
        selected = selected.with_graphics_lifecycle_discovery(&discovery);
        // Restore only the foreground operation's already-selected graphics
        // port. The retained body cannot admit a different host/session.
        let services = selected
            .service_ports()
            .clone()
            .with_selected_foreground_graphics(runtime.service_ports());
        selected = selected.with_service_ports(services);
        let work = CoordinateWork::admit(Some(runtime), self.name)?;
        #[cfg(all(
            feature = "app-ui",
            any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32"),
            )
        ))]
        let foreground_policy = super::super::app_control::foreground_lifecycle_policy(
            runtime,
            receiver,
            self.name == "DeleteFcn",
        );
        #[cfg(all(
            feature = "app-ui",
            any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32"),
            )
        ))]
        let foreground_queue = runtime
            .service_ports()
            .graphics_callback_queue()
            .and_then(crate::context::WeakRuntimeGraphicsCallbackQueue::upgrade)
            .filter(|queue| {
                !queue.has_active_callback() && runtime.graphics_callback_mutation().is_none()
            })
            .filter(|_| foreground_policy.is_some());
        #[cfg(all(
            feature = "app-ui",
            any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32"),
            )
        ))]
        if foreground_queue.is_none()
            && foreground_policy.is_some_and(|(_, _, interruptible)| !interruptible)
        {
            return Err(error(
                self.name,
                "a noninterruptible lifecycle requires its foreground callback frame",
            ));
        }
        #[cfg(all(
            feature = "app-ui",
            any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32"),
            )
        ))]
        let foreground = foreground_queue
            .as_ref()
            .map(|queue| {
                queue.begin_control_foreground_lifecycle(
                    runtime,
                    receiver,
                    self.name == "DeleteFcn",
                )
            })
            .transpose()?;
        #[cfg(all(
            feature = "app-ui",
            any(
                all(feature = "gui", not(target_arch = "wasm32")),
                all(feature = "plot-web", target_arch = "wasm32"),
            )
        ))]
        if let Some(foreground) = &foreground {
            selected = selected.with_foreground_graphics_lifecycle(foreground.permit());
        }
        let check = || {
            #[cfg(all(
                feature = "app-ui",
                any(
                    all(feature = "gui", not(target_arch = "wasm32")),
                    all(feature = "plot-web", target_arch = "wasm32"),
                )
            ))]
            if foreground.as_ref().is_some_and(|scope| !scope.is_live()) {
                return Err(error(
                    self.name,
                    "the selected lifecycle callback owner retired",
                ));
            }
            if !cancellation.same_generation(&runtime.cancellation()) {
                return Err(error(self.name, "lifecycle invocation was replaced"));
            }
            work.check()?;
            let guard = registry();
            let current = GraphicsPropertySelection::capture_in_registry(receiver.clone(), &guard)
                .map_err(|cause| map_figure_error(self.name, cause))?;
            if !current
                .figure_receiver()
                .shares_lease(selection.figure_receiver())
            {
                return Err(error(
                    self.name,
                    "lifecycle receiver changed its owning Figure",
                ));
            }
            validate(&guard, &current)?;
            Ok(())
        };
        let task = selected.scope(async {
            if let Some(source) = source {
                source.evaluate(selected.clone()).await?;
                Ok(())
            } else {
                invoke_callable(&selected, &work, receiver, token, event, self.name).await
            }
        });
        let mut task = std::pin::pin!(task);
        let guarded = std::future::poll_fn(|cx| {
            if let Err(cause) = check() {
                return std::task::Poll::Ready(Err(cause));
            }
            discovery.during_poll(|| task.as_mut().poll(cx))
        });
        runtime
            .cpu_cooperation()
            .await_cancellable(guarded)
            .await
            .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))??;
        check()
    }
}

/// Recheck the callback's exact source under the read's existing registry
/// guard. A relocated or retired source cannot lend visibility to a Figure.
pub(in super::super) fn can_discover(
    guard: &PlotRegistry,
    state: &FigureState,
    runtime: &RuntimeContext,
) -> bool {
    let Some(figure) = state.figure_receiver.as_ref() else {
        return false;
    };
    if state.control_owner != Some(runtime.local_identity()) {
        return false;
    }
    runtime
        .graphics_lifecycle_discovery_source(figure)
        .is_some_and(|source| {
            GraphicsPropertySelection::capture_in_registry(source, guard)
                .is_ok_and(|selection| selection.figure_receiver().shares_lease(figure))
        })
}

/// Builds a callback's typed event from its rooted source object.
pub(in super::super) type EventBuilder<'a> =
    dyn Fn(&RuntimeContext, &Value) -> BuiltinResult<RootedValue> + 'a;

pub(in super::super) async fn invoke_callable(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    receiver: &GraphicsReceiverRef,
    callable: &PlotCallableToken,
    event: Option<&EventBuilder<'_>>,
    name: &'static str,
) -> BuiltinResult<()> {
    let source = graphics_receiver::graphics_receiver_object(receiver.clone())
        .map_err(|cause| {
            super::super::super::plotting_error_with_source(name, cause.to_string(), cause)
        })?
        .ok_or_else(|| error(name, "graphics receiver retired before callback"))?;
    let source = RootedValue::in_context(source, runtime)?;
    if let Some(event) = event {
        let event = event(runtime, source.value())?;
        return invoke_bound(runtime, work, source.value(), event.value(), callable, name).await;
    }
    // Lifecycle calls have no typed interaction event.
    let empty_event = Tensor::new(Vec::new(), vec![0, 0])
        .map_err(|cause| super::super::super::plotting_error(name, cause))?;
    invoke_bound(
        runtime,
        work,
        source.value(),
        &Value::Tensor(empty_event),
        callable,
        name,
    )
    .await
}

pub(in super::super) async fn invoke_bound(
    runtime: &RuntimeContext,
    work: &CoordinateWork<'_>,
    source: &Value,
    event: &Value,
    callable: &PlotCallableToken,
    name: &'static str,
) -> BuiltinResult<()> {
    let mut args = vec![source.clone(), event.clone()];
    let function = match callable.resolve_in_context(runtime)? {
        Value::Cell(cell) => {
            let (function, extras) = cell
                .data()
                .split_first()
                .filter(|(function, _)| function.is_function_handle())
                .ok_or_else(|| error(name, "callback cell no longer has a function handle"))?;
            args.extend_from_slice(extras);
            function.clone()
        }
        function if function.is_function_handle() => function,
        _ => return Err(error(name, "graphics callback is not a function handle")),
    };
    work.check()?;
    crate::call_feval_sequence_async_with_outputs_in_context(runtime, function, &args, 0).await?;
    Ok(())
}

pub(in super::super) fn body_present(value: &Value, name: &'static str) -> BuiltinResult<bool> {
    let invalid = || {
        error(
            name,
            "expected a function handle, callback cell or bounded command text",
        )
    };
    match value {
        Value::Tensor(value) if value.is_empty() => Ok(false),
        Value::Cell(cell) if cell.validate_layout().is_ok() => {
            if cell.data().is_empty() {
                Ok(false)
            } else if cell.data().len() <= 64 && cell.data()[0].is_function_handle() {
                Ok(true)
            } else {
                Err(invalid())
            }
        }
        Value::String(value) => value
            .as_str()
            .filter(|text| text.len() <= MAX_COMMAND_BYTES)
            .map(|text| !text.trim().is_empty())
            .ok_or_else(invalid),
        Value::CharArray(value)
            if matches!(value.shape(), [1, _] | [0, 0])
                && value.data().len() <= MAX_COMMAND_BYTES
                && value.validate_layout().is_ok() =>
        {
            if value.data().is_empty() {
                return Ok(false);
            }
            value
                .try_row_string()
                .ok()
                .flatten()
                .filter(|text| text.len() <= MAX_COMMAND_BYTES)
                .map(|text| !text.trim().is_empty())
                .ok_or_else(invalid)
        }
        _ if value.is_function_handle() => Ok(true),
        _ => Err(invalid()),
    }
}

fn error(name: &'static str, detail: &str) -> crate::RuntimeError {
    super::plotting_error(name, format!("{name}: {detail}"))
}

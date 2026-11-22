//! Foreground lifecycle calls use the same retained callable and source owner
//! as pointer callbacks. They never create a host gesture or drain the queue.

use super::*;
use crate::context::SessionSourceEvaluation;
use std::future::Future;

#[derive(Clone)]
pub(super) struct LifecycleAction {
    body: Option<callbacks::PlotCallableToken>,
    name: &'static str,
}

impl LifecycleAction {
    pub(super) fn prepare(
        runtime: &RuntimeContext,
        value: &Value,
        name: &'static str,
    ) -> BuiltinResult<Self> {
        if !activation::body_present(value, name)? {
            return Ok(Self { body: None, name });
        }
        let token = callbacks::retain_behavior_in_context(Some(runtime), value.clone(), name)?;
        let selected = token
            .prepare_behavior(runtime)?
            .ok_or_else(|| error(name, "no selected lifecycle callback owner"))?;
        let source = token
            .source_text(&selected)
            .map(|source| {
                SessionSourceEvaluation::prepare(
                    &selected,
                    Arc::from(source),
                    Arc::from(if name == "CreateFcn" {
                        "<menu CreateFcn>"
                    } else {
                        "<menu DeleteFcn>"
                    }),
                    0,
                )
            })
            .transpose()?;
        if let Some(source) = source {
            token.retain_prepared_source(runtime, source)?;
        }
        Ok(Self {
            body: Some(token),
            name,
        })
    }

    pub(super) fn authored(&self, runtime: &RuntimeContext) -> BuiltinResult<Value> {
        match &self.body {
            Some(token) => token.resolve_in_context(runtime),
            None => Ok(Value::CharArray(runmat_value::CharArray::new_row(""))),
        }
    }

    pub(super) fn is_callable(&self) -> bool {
        self.body.is_some()
    }

    pub(super) async fn invoke(
        &self,
        runtime: &RuntimeContext,
        receiver: &GraphicsReceiverRef,
    ) -> BuiltinResult<()> {
        let Some(token) = &self.body else {
            return Ok(());
        };
        let selection = GraphicsPropertySelection::capture(receiver.clone())
            .map_err(|cause| map_figure_error(self.name, cause))?;
        {
            let guard = registry();
            owned_figure(&guard, runtime, &selection, self.name)?;
        }
        let mut selected = token
            .prepare_behavior(runtime)?
            .ok_or_else(|| error(self.name, "lifecycle callback owner has retired"))?;
        let source = token.prepared_source(&selected)?;
        let cancellation = runtime.cancellation();
        selected = selected
            .with_cancellation_token(cancellation.clone())
            .with_graphics_callback_mutation(runtime.graphics_callback_mutation());
        // Restore only the foreground operation's already-selected graphics
        // port. The retained body cannot admit a different host/session.
        let services = selected
            .service_ports()
            .clone()
            .with_selected_foreground_graphics(runtime.service_ports());
        selected = selected.with_service_ports(services);
        let work = CoordinateWork::admit(Some(runtime), self.name)?;
        let check = || {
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
            owned_figure(&guard, runtime, &current, self.name)?;
            Ok(())
        };
        let task = selected.scope(async {
            if let Some(source) = source {
                source.evaluate(selected.clone()).await?;
                Ok(())
            } else {
                activation::invoke_callable(&selected, &work, receiver, token, self.name).await
            }
        });
        let mut task = std::pin::pin!(task);
        let guarded = std::future::poll_fn(|cx| {
            if let Err(cause) = check() {
                return std::task::Poll::Ready(Err(cause));
            }
            task.as_mut().poll(cx)
        });
        runtime
            .cpu_cooperation()
            .await_cancellable(guarded)
            .await
            .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))??;
        check()
    }
}

//! Menu lifecycle properties adapt their ownership check to the shared graphics action.

use super::*;

#[derive(Clone)]
pub(super) struct LifecycleAction {
    action: callbacks::lifecycle::LifecycleAction,
    name: &'static str,
}

impl LifecycleAction {
    pub(super) fn prepare(
        runtime: &RuntimeContext,
        value: &Value,
        name: &'static str,
    ) -> BuiltinResult<Self> {
        let label = if name == "CreateFcn" {
            "<menu CreateFcn>"
        } else {
            "<menu DeleteFcn>"
        };
        Ok(Self {
            action: callbacks::lifecycle::LifecycleAction::prepare(runtime, value, name, label)?,
            name,
        })
    }

    pub(super) fn authored(&self, runtime: &RuntimeContext) -> BuiltinResult<Value> {
        self.action.authored(runtime)
    }

    pub(super) fn is_callable(&self) -> bool {
        self.action.is_callable()
    }

    pub(super) async fn invoke(
        &self,
        runtime: &RuntimeContext,
        receiver: &GraphicsReceiverRef,
    ) -> BuiltinResult<()> {
        self.action
            .invoke(runtime, receiver, |guard, selection| {
                owned_figure(guard, runtime, selection, self.name).map(|_| ())
            })
            .await
    }
}

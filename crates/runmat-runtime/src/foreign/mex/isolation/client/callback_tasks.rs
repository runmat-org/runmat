use super::*;
use futures::stream::FuturesUnordered;
use runmat_execution::cancellation::CancellationSource;
use std::collections::HashSet;
use std::pin::Pin;
use std::rc::Rc;

type CallbackKey = (u64, u64);
type CallbackFuture = Pin<Box<dyn Future<Output = MexCallbackResult> + 'static>>;

#[derive(Default)]
pub(super) struct ClientCallbackTasks {
    pending: FuturesUnordered<CallbackFuture>,
    active: HashMap<CallbackKey, CancellationSource>,
    completed: HashSet<CallbackKey>,
}

impl ClientCallbackTasks {
    pub(super) fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    pub(super) async fn next(&mut self) -> Option<MexCallbackResult> {
        self.pending.next().await
    }

    pub(super) fn start(
        &mut self,
        callback: MexCallbackRequest,
        origin: RuntimeContext,
        snapshots: Rc<SharedSnapshotStore>,
    ) -> Result<(), MexWireError> {
        callback
            .validate()
            .map_err(|error| wire_error("RunMat:MEX:CallbackProtocol", error.to_string(), None))?;
        let child_depth = origin.mex_callback_ancestry().child().ok_or_else(|| {
            wire_error(
                "RunMat:MEX:CallbackDepth",
                "callback depth limit exceeded",
                None,
            )
        })?;
        if callback.depth != child_depth.wire() {
            return Err(wire_error(
                "RunMat:MEX:CallbackProtocol",
                "callback depth does not match the originating invocation",
                None,
            ));
        }
        let key = (callback.request_id, callback.callback_id);
        if self.active.contains_key(&key) || self.completed.contains(&key) {
            return Err(wire_error(
                "RunMat:MEX:CallbackProtocol",
                "duplicate callback identity",
                None,
            ));
        }
        let cancellation = CancellationSource::new();
        let origin = callback_runtime(
            origin.with_mex_callback_ancestry(child_depth),
            &cancellation,
        );
        self.active.insert(key, cancellation);
        self.pending
            .push(Box::pin(handle_callback(callback, origin, snapshots)));
        Ok(())
    }

    pub(super) fn cancel(
        &mut self,
        cancellation: MexCallbackCancellation,
    ) -> Result<(), MexWireError> {
        let key = (cancellation.request_id, cancellation.callback_id);
        if let Some(source) = self.active.get(&key) {
            source.cancel(runmat_execution::CancellationReason::User);
            return Ok(());
        }
        if self.completed.contains(&key) {
            return Ok(());
        }
        Err(wire_error(
            "RunMat:MEX:CallbackProtocol",
            "cancellation refers to an unknown callback",
            None,
        ))
    }

    pub(super) fn finish(&mut self, response: &MexCallbackResult) -> Result<(), MexWireError> {
        let key = (response.request_id, response.callback_id);
        if self.active.remove(&key).is_none() {
            return Err(wire_error(
                "RunMat:MEX:CallbackProtocol",
                "completed callback identity is not active",
                None,
            ));
        }
        self.completed.insert(key);
        Ok(())
    }

    pub(super) fn release_request(&mut self, request_id: u64) {
        // OriginReleased is terminal for the host-side request. Completed IDs
        // no longer need tombstones; still-running callbacks keep their exact
        // reply route, but must stop executing effects for an orphaned host.
        for ((request, _), source) in &self.active {
            if *request == request_id {
                source.cancel(runmat_execution::CancellationReason::User);
            }
        }
        self.completed.retain(|(request, _)| *request != request_id);
    }
}

fn callback_runtime(origin: RuntimeContext, cancellation: &CancellationSource) -> RuntimeContext {
    let combined = origin.cancellation().or(&cancellation.token());
    origin.with_cancellation_token(combined)
}

#[cfg(test)]
mod tests;

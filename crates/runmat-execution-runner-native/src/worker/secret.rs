//! getSecret on a local worker process. The worker sends each request to its
//! parent, which answers from the session's own store (the same vault the
//! session reads), so a worker never opens the machine's credential store.
use std::cell::{Cell, RefCell};
use std::rc::Rc;

use futures::channel::oneshot;
use runmat_execution::CancellationToken;
use runmat_runtime::context::secret_vault_wire::{parse_reply, request_json};
use runmat_runtime::context::{
    RuntimeSecretVault, RuntimeServiceFuture, SecretVaultError, SecretVaultReply,
    SecretVaultRequest,
};

use super::collective::WorkerControlChannel;
use crate::protocol::{SecretWire, WorkerDriverMessage, WorkerProcessMessage};

thread_local! {
    static WORKER_VAULT: RefCell<Option<Rc<WorkerSecretVault>>> = const { RefCell::new(None) };
}

/// Make the parent relay this worker process's secret store.
pub(super) fn install(channel: WorkerControlChannel) {
    WORKER_VAULT.with(|vault| {
        *vault.borrow_mut() = Some(Rc::new(WorkerSecretVault {
            channel,
            routed: Cell::new(false),
            pending: RefCell::new(None),
        }));
    });
}

/// The relayed store of this worker process, if it is one.
pub(crate) fn current() -> Option<Rc<dyn RuntimeSecretVault>> {
    WORKER_VAULT.with(|vault| {
        vault
            .borrow()
            .clone()
            .map(|vault| vault as Rc<dyn RuntimeSecretVault>)
    })
}

/// While a control reader owns the parent channel (a running Graph), replies
/// arrive through [`deliver`] instead of a direct read.
pub(super) fn set_routed(routed: bool) {
    WORKER_VAULT.with(|vault| {
        if let Some(vault) = vault.borrow().as_ref() {
            vault.routed.set(routed);
        }
    });
}

/// Hand a routed reply to the waiting request. Returns false when no request
/// is waiting, which the reader treats as a protocol error.
pub(super) fn deliver(reply: SecretWire) -> bool {
    WORKER_VAULT.with(|vault| {
        vault
            .borrow()
            .as_ref()
            .and_then(|vault| vault.pending.borrow_mut().take())
            .is_some_and(|sender| sender.send(reply).is_ok())
    })
}

pub(super) struct WorkerSecretVault {
    channel: WorkerControlChannel,
    routed: Cell<bool>,
    pending: RefCell<Option<oneshot::Sender<SecretWire>>>,
}

impl WorkerSecretVault {
    async fn exchange(&self, request: SecretWire) -> Result<SecretWire, SecretVaultError> {
        let payload = serde_json::to_vec(&WorkerProcessMessage::SecretRequest { request })
            .map_err(|_| transport("the request could not be encoded"))?;
        if self.routed.get() {
            let (sender, receiver) = oneshot::channel();
            if self.pending.borrow_mut().replace(sender).is_some() {
                return Err(transport("another secret request is pending"));
            }
            self.channel
                .write_payload(payload)
                .await
                .map_err(|_| transport("the parent process stopped"))?;
            return receiver
                .await
                .map_err(|_| transport("the parent process stopped"));
        }
        let reply = self
            .channel
            .exchange(payload)
            .await
            .map_err(|_| transport("the parent process stopped"))?;
        match serde_json::from_slice::<WorkerDriverMessage>(&reply) {
            Ok(WorkerDriverMessage::SecretReply { reply }) => Ok(reply),
            _ => Err(transport("the parent process sent an unrelated reply")),
        }
    }
}

impl RuntimeSecretVault for WorkerSecretVault {
    fn request(
        &self,
        request: SecretVaultRequest,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<SecretVaultReply, SecretVaultError>> {
        let Some(vault) = WORKER_VAULT.with(|vault| vault.borrow().clone()) else {
            return Box::pin(async { Err(SecretVaultError::Unavailable) });
        };
        Box::pin(async move {
            if cancellation.is_cancelled() {
                return Err(transport("the request was cancelled"));
            }
            let reply = vault.exchange(SecretWire(request_json(&request))).await?;
            parse_reply(&request, &reply.0)
        })
    }
}

fn transport(detail: &str) -> SecretVaultError {
    SecretVaultError::HostFailure(format!("worker secret relay: {detail}"))
}

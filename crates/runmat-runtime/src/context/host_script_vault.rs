//! Dedicated user-script credential lookups on a selected local host.

use super::{host_allocation::require_unbounded_workspace, RuntimeContext, RuntimeServiceFuture};
use crate::RuntimeError;
use runmat_execution::{
    cancellation::CancellationSource, CancellationReason, CancellationToken, ProgramRevision,
};
use std::borrow::Cow;
use std::future::{poll_fn, Future};
use std::pin::pin;
use std::rc::Rc;
use std::sync::Arc;
use std::task::Poll;
use zeroize::Zeroizing;

const MAX_VALUE_BYTES: usize = 1024 * 1024;

/// Exact, case-sensitive user-script vault name. Slash is part of a name.
pub struct ScriptSecretName(Box<str>);

impl ScriptSecretName {
    /// Maximum UTF-8 byte count for a vault name.
    pub const MAX_BYTES: usize = 1024;

    pub fn parse(name: &str) -> Result<Self, ScriptVaultError> {
        if name.is_empty() || name.len() > Self::MAX_BYTES || name.chars().any(char::is_control) {
            return Err(ScriptVaultError::InvalidName);
        }
        Ok(Self(name.into()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Explicit transfer from the host. The value cannot be serialized through
/// this type, is redacted in diagnostics and is cleared when dropped. Once
/// revealed, the caller owns an ordinary string and is responsible for it.
pub struct ScriptSecretValue(Zeroizing<String>);

impl ScriptSecretValue {
    pub fn new(value: String) -> Result<Self, ScriptVaultError> {
        let value = Zeroizing::new(value);
        if value.len() > MAX_VALUE_BYTES {
            return Err(ScriptVaultError::ValueTooLarge);
        }
        Ok(Self(value))
    }

    pub fn into_revealed_text(mut self) -> String {
        std::mem::take(&mut *self.0)
    }
}

impl std::fmt::Debug for ScriptSecretValue {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("ScriptSecretValue([redacted])")
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScriptVaultQuery {
    /// Request existence alone; the host must not return the secret value.
    Probe,
    /// Request an explicit value in the caller's admitted invocation.
    Read,
}

#[derive(Debug)]
pub enum ScriptVaultReply {
    Found,
    Value(ScriptSecretValue),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScriptVaultError {
    Unavailable,
    Denied,
    NotFound,
    InvalidName,
    ValueTooLarge,
    HostFailure,
    InvalidResponse,
}

impl ScriptVaultError {
    fn into_runtime_error(self) -> RuntimeError {
        let (identifier, message) = match self {
            Self::Unavailable => (
                "RunMat:getSecret:Unavailable",
                "The selected host does not provide a script vault",
            ),
            Self::Denied => (
                "RunMat:getSecret:Denied",
                "The selected host denied script vault access",
            ),
            Self::NotFound => (
                "RunMat:getSecret:NotFound",
                "The requested name is absent from the script vault",
            ),
            Self::InvalidName => (
                "RunMat:getSecret:InvalidName",
                "Use a nonempty secret name without control characters",
            ),
            Self::ValueTooLarge => (
                "RunMat:getSecret:ValueTooLarge",
                "The secret value exceeds the supported size",
            ),
            Self::HostFailure => (
                "RunMat:getSecret:HostFailure",
                "The script vault could not complete the lookup",
            ),
            Self::InvalidResponse => (
                "RunMat:getSecret:InvalidResponse",
                "The script vault returned an invalid lookup response",
            ),
        };
        crate::build_runtime_error(message)
            .with_builtin("getSecret")
            .with_identifier(identifier)
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build()
    }
}

/// The host grants access only to its selected user-script namespace. It
/// must keep account/session credentials and provider payloads out of this
/// port and reject access after the selected project or user revokes it.
/// Install this only where the invocation does not automatically export its
/// workspace or persist its value history.
pub trait RuntimeScriptSecretVault {
    fn query(
        &self,
        name: ScriptSecretName,
        query: ScriptVaultQuery,
        cancellation: CancellationToken,
    ) -> RuntimeServiceFuture<Result<ScriptVaultReply, ScriptVaultError>>;
}

#[derive(Clone)]
pub(super) struct InvocationScriptVault {
    owner: Rc<dyn RuntimeScriptSecretVault>,
    generation: CancellationToken,
    revision: Arc<ProgramRevision>,
    revoked: CancellationToken,
}

/// The foreground host retains this until the command completes. Dropping
/// it closes retained context clones and wakes pending credential lookups.
#[must_use = "keep this lease until the selected foreground command completes"]
pub struct ScriptVaultLease(CancellationSource);

impl Drop for ScriptVaultLease {
    fn drop(&mut self) {
        self.0.cancel(CancellationReason::ParentScope);
    }
}

impl RuntimeContext {
    /// Install a selected vault after binding the foreground command's
    /// source revision and execution generation. New commands and retained
    /// callbacks do not inherit this port. The host owns the alias grant.
    pub fn with_invocation_script_vault(
        mut self,
        owner: Rc<dyn RuntimeScriptSecretVault>,
    ) -> Result<(Self, ScriptVaultLease), ScriptVaultError> {
        let generation = self.cancellation();
        if !self.allows_foreground_script_vault()
            || !generation.has_execution_generation()
            || self.script_secret_vault.is_some()
        {
            return Err(ScriptVaultError::Denied);
        }
        let revision = self
            .program_revision_owner()
            .cloned()
            .ok_or(ScriptVaultError::Denied)?;
        let revoked = CancellationSource::new();
        self.script_secret_vault = Some(InvocationScriptVault {
            owner,
            generation,
            revision,
            revoked: revoked.token(),
        });
        Ok((self.without_value_tracing(), ScriptVaultLease(revoked)))
    }

    /// Whether this Runtime owner represents a native foreground host. This
    /// reports eligibility only; it never admits a vault or reads a value.
    pub fn allows_foreground_script_vault(&self) -> bool {
        self.startup_mode() == super::RuntimeStartupMode::Standard
            && self.service_ports().allows_foreground_script_vault()
            && self.execution_assignment().is_none()
            && self.execution_job().is_none()
    }

    fn owns_script_vault(&self, vault: &InvocationScriptVault) -> bool {
        self.allows_foreground_script_vault()
            && !vault.revoked.is_cancelled()
            && vault.generation.same_generation(&self.cancellation())
            && self.program_revision() == Some(vault.revision.as_ref())
    }

    pub async fn query_script_secret(
        &self,
        name: &str,
        query: ScriptVaultQuery,
    ) -> Result<ScriptVaultReply, RuntimeError> {
        self.query_script_secret_with_name(query, || Some(Cow::Borrowed(name)))
            .await
    }

    /// Resolve the interpreter's text argument only after the command's
    /// vault and workspace authority have been checked. A failed text
    /// projection has the same redacted diagnostic as an invalid name.
    pub async fn query_script_secret_with_name<'a>(
        &self,
        query: ScriptVaultQuery,
        project_name: impl FnOnce() -> Option<Cow<'a, str>>,
    ) -> Result<ScriptVaultReply, RuntimeError> {
        let vault = self
            .script_secret_vault
            .as_ref()
            .filter(|_| self.allows_foreground_script_vault())
            .ok_or_else(|| ScriptVaultError::Unavailable.into_runtime_error())?;
        if !self.owns_script_vault(vault) {
            return Err(ScriptVaultError::Denied.into_runtime_error());
        }
        require_unbounded_workspace(
            Some(self),
            "getSecret",
            "the selected script vault requires unrestricted workspace",
        )?;
        let name = project_name()
            .ok_or(ScriptVaultError::InvalidName)
            .and_then(|name| ScriptSecretName::parse(&name))
            .map_err(ScriptVaultError::into_runtime_error)?;
        let cancellation = self.cancellation().or(&vault.revoked);
        let mut request =
            pin!(async { vault.owner.query(name, query, cancellation.clone()).await });
        let reply = crate::execution::await_cancellable_with_token(
            &cancellation,
            poll_fn(|task| {
                if self.owns_script_vault(vault) {
                    request.as_mut().poll(task)
                } else {
                    Poll::Ready(Err(ScriptVaultError::Denied))
                }
            }),
        )
        .await;
        if !self.owns_script_vault(vault) {
            return Err(ScriptVaultError::Denied.into_runtime_error());
        }
        let reply = reply
            .map_err(|error| error.into_runtime_error_in_context(Some(self)))?
            .map_err(ScriptVaultError::into_runtime_error)?;
        if matches!(
            (query, &reply),
            (ScriptVaultQuery::Probe, ScriptVaultReply::Found)
                | (ScriptVaultQuery::Read, ScriptVaultReply::Value(_))
        ) {
            Ok(reply)
        } else {
            Err(ScriptVaultError::InvalidResponse.into_runtime_error())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::RuntimeServicePorts;
    use futures::{
        channel::oneshot,
        executor::block_on,
        task::{waker_ref, ArcWake},
    };
    use runmat_execution::{Digest, JobId, ProgramEnvironment};
    use std::{
        cell::RefCell,
        sync::atomic::{AtomicUsize, Ordering},
        task::Context,
    };

    #[derive(Default)]
    struct Vault {
        observed: RefCell<Vec<ScriptVaultQuery>>,
        value_on_probe: bool,
        pending: RefCell<Option<oneshot::Receiver<ScriptSecretValue>>>,
    }

    impl RuntimeScriptSecretVault for Vault {
        fn query(
            &self,
            name: ScriptSecretName,
            query: ScriptVaultQuery,
            cancellation: CancellationToken,
        ) -> RuntimeServiceFuture<Result<ScriptVaultReply, ScriptVaultError>> {
            assert!(!cancellation.is_cancelled());
            self.observed.borrow_mut().push(query);
            if name.as_str() != "Team/Api" {
                return Box::pin(async { Err(ScriptVaultError::NotFound) });
            }
            if let Some(pending) = self.pending.borrow_mut().take() {
                return Box::pin(async move {
                    pending
                        .await
                        .map(ScriptVaultReply::Value)
                        .map_err(|_| ScriptVaultError::HostFailure)
                });
            }
            let reply = if query == ScriptVaultQuery::Probe && !self.value_on_probe {
                ScriptVaultReply::Found
            } else {
                ScriptVaultReply::Value(
                    ScriptSecretValue::new("synthetic fixture text".into()).unwrap(),
                )
            };
            Box::pin(async { Ok(reply) })
        }
    }

    fn session(ports: RuntimeServicePorts) -> RuntimeContext {
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
            .with_service_ports(ports)
    }

    fn revision(source: &[u8]) -> ProgramRevision {
        let environment = ProgramEnvironment::new(
            1,
            1,
            Digest::sha256(b"runtime"),
            Digest::sha256(b"catalog"),
            "runmat",
        )
        .unwrap();
        ProgramRevision::new(
            Digest::sha256(b"graph"),
            Digest::sha256(source),
            environment,
        )
        .unwrap()
    }

    fn selected_session(
        ports: RuntimeServicePorts,
        generation: &CancellationSource,
    ) -> RuntimeContext {
        session(ports)
            .with_cancellation_token(generation.token())
            .with_program_revision(Some(revision(b"original")))
    }

    #[test]
    fn script_vault_separates_probe_and_value_with_exact_names() {
        let vault = Rc::new(Vault::default());
        let generation = CancellationSource::new();
        let (runtime, _lease) = selected_session(RuntimeServicePorts::default(), &generation)
            .with_invocation_script_vault(vault.clone())
            .unwrap();
        let query = |name: &str, mode| block_on(runtime.query_script_secret(name, mode));
        assert!(matches!(
            query("Team/Api", ScriptVaultQuery::Probe).unwrap(),
            ScriptVaultReply::Found
        ));
        let value = query("Team/Api", ScriptVaultQuery::Read).unwrap();
        assert_eq!(
            crate::value_text!(value),
            "Value(ScriptSecretValue([redacted]))"
        );
        let ScriptVaultReply::Value(value) = value else {
            panic!("expected an explicit value")
        };
        assert_eq!(value.into_revealed_text(), "synthetic fixture text");
        assert_eq!(
            query("team/api", ScriptVaultQuery::Read)
                .unwrap_err()
                .identifier(),
            Some("RunMat:getSecret:NotFound")
        );
        assert_eq!(
            query("bad\0name", ScriptVaultQuery::Read)
                .unwrap_err()
                .identifier(),
            Some("RunMat:getSecret:InvalidName")
        );
        assert_eq!(
            *vault.observed.borrow(),
            [
                ScriptVaultQuery::Probe,
                ScriptVaultQuery::Read,
                ScriptVaultQuery::Read
            ]
        );

        let (malformed, _malformed_lease) =
            selected_session(RuntimeServicePorts::default(), &generation)
                .with_invocation_script_vault(Rc::new(Vault {
                    value_on_probe: true,
                    ..Vault::default()
                }))
                .unwrap();
        let error = block_on(malformed.query_script_secret("Team/Api", ScriptVaultQuery::Probe))
            .unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:getSecret:InvalidResponse"));
        assert!(!format!("{error:?}").contains("synthetic fixture text"));
    }

    #[test]
    fn script_vault_is_not_copied_to_workers_and_stops_on_cancel() {
        let vault = Rc::new(Vault::default());
        let ports = RuntimeServicePorts::default();
        let cancellation = CancellationSource::new();
        let host_flag_only = session(ports.clone())
            .with_cancellation_token(CancellationToken::default())
            .with_program_revision(Some(revision(b"original")));
        assert_eq!(
            host_flag_only
                .with_invocation_script_vault(vault.clone())
                .err(),
            Some(ScriptVaultError::Denied)
        );
        let command = selected_session(ports.clone(), &cancellation);
        assert_eq!(
            block_on(
                command.query_script_secret_with_name(ScriptVaultQuery::Probe, || {
                    panic!("an unapproved command must not project the name")
                })
            )
            .unwrap_err()
            .identifier(),
            Some("RunMat:getSecret:Unavailable")
        );
        let (runtime, lease) = command
            .clone()
            .with_invocation_script_vault(vault.clone())
            .unwrap();
        assert!(command.allows_value_tracing());
        assert!(!runtime.allows_value_tracing());
        assert!(!runtime.observes_debugger_breakpoints());
        let query = |scope: &RuntimeContext| {
            block_on(scope.query_script_secret("Team/Api", ScriptVaultQuery::Read))
        };
        for worker in [
            runtime.fork_parallel_lab(ports).unwrap(),
            runtime.fork_selected_script_worker().unwrap(),
        ] {
            assert!(!worker.allows_value_tracing());
            assert_eq!(
                query(&worker).unwrap_err().identifier(),
                Some("RunMat:getSecret:Unavailable")
            );
        }
        {
            let _job = runtime.enter_execution_job(Some(JobId::derive(&[b"script-vault-test"])));
            assert_eq!(
                query(&runtime).unwrap_err().identifier(),
                Some("RunMat:getSecret:Unavailable")
            );
        }
        let later = runtime
            .clone()
            .with_cancellation_token(CancellationSource::new().token());
        let callback = runtime
            .clone()
            .try_with_inherited_callback_invocation_authority_from(&runtime)
            .unwrap();
        let callback_on_protected_caller = command
            .clone()
            .try_with_inherited_callback_invocation_authority_from(&runtime)
            .unwrap();
        let timer = runtime.background_callback_runtime(false, "timer").unwrap();
        for closed in [&later, &callback, &callback_on_protected_caller, &timer] {
            assert!(!closed.allows_value_tracing());
            assert_eq!(
                query(closed).unwrap_err().identifier(),
                Some("RunMat:getSecret:Unavailable")
            );
        }
        #[cfg(feature = "plot-core")]
        {
            let capture = command.capture_background_callback(false).unwrap();
            assert!(capture(&command).unwrap().allows_value_tracing());
            assert!(!capture(&runtime).unwrap().allows_value_tracing());
            let retained = runtime.capture_background_callback(false).unwrap();
            assert!(!retained(&command).unwrap().allows_value_tracing());
            let graphics = retained(&runtime).unwrap();
            assert!(!graphics.allows_value_tracing());
            assert_eq!(
                query(&graphics).unwrap_err().identifier(),
                Some("RunMat:getSecret:Unavailable")
            );
        }
        let unrelated = session(RuntimeServicePorts::default());
        let nested = {
            let _active = runtime.enter();
            assert!(!command.allows_value_tracing());
            assert!(unrelated.allows_value_tracing());
            command
                .prepare_poll_scope()
                .unwrap()
                .construct_result_unboxed(|child| async move { Ok(child) })
        };
        assert!(command.allows_value_tracing());
        assert!(!block_on(nested).unwrap().allows_value_tracing());
        let changed = runtime
            .clone()
            .with_child_program_revision(revision(b"modified"));
        assert_eq!(
            query(&changed).unwrap_err().identifier(),
            Some("RunMat:getSecret:Denied")
        );
        {
            let replacement = CancellationSource::new();
            let _binding = runtime.scoped_cancellation_token(replacement.token());
            assert_eq!(
                query(&runtime).unwrap_err().identifier(),
                Some("RunMat:getSecret:Denied")
            );
        }
        cancellation.cancel(CancellationReason::User);
        assert!(crate::runtime_error::error_has_control_cancellation_origin(
            &query(&runtime).unwrap_err()
        ));
        drop(lease);
        assert!(!runtime.allows_value_tracing());
        assert!(!runtime.observes_debugger_breakpoints());
        assert!(command.allows_value_tracing());
        assert_eq!(
            query(&runtime).unwrap_err().identifier(),
            Some("RunMat:getSecret:Denied")
        );
        assert!(vault.observed.borrow().is_empty());
    }

    #[test]
    fn script_vault_discards_ready_value_after_invocation_replacement() {
        struct WakeCount(AtomicUsize);
        impl ArcWake for WakeCount {
            fn wake_by_ref(arc_self: &Arc<Self>) {
                arc_self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let (send, receive) = oneshot::channel();
        let vault = Rc::new(Vault {
            pending: RefCell::new(Some(receive)),
            ..Vault::default()
        });
        let cancellation = CancellationSource::new();
        let (runtime, lease) = selected_session(RuntimeServicePorts::default(), &cancellation)
            .with_invocation_script_vault(vault.clone())
            .unwrap();
        let mut lookup = pin!(runtime.query_script_secret("Team/Api", ScriptVaultQuery::Read));
        let wake_count = Arc::new(WakeCount(AtomicUsize::new(0)));
        let waker = waker_ref(&wake_count);
        let mut task = Context::from_waker(&waker);
        assert!(lookup.as_mut().poll(&mut task).is_pending());
        assert_eq!(*vault.observed.borrow(), [ScriptVaultQuery::Read]);

        let replacement = CancellationSource::new();
        {
            let _binding = runtime.scoped_cancellation_token(replacement.token());
            send.send(ScriptSecretValue::new("late synthetic value".into()).unwrap())
                .unwrap();
            let Poll::Ready(Err(error)) = lookup.as_mut().poll(&mut task) else {
                panic!("a replaced invocation must refuse the value");
            };
            assert_eq!(error.identifier(), Some("RunMat:getSecret:Denied"));
        }

        let (_send, receive) = oneshot::channel();
        *vault.pending.borrow_mut() = Some(receive);
        let mut lookup = pin!(runtime.query_script_secret("Team/Api", ScriptVaultQuery::Read));
        assert!(lookup.as_mut().poll(&mut task).is_pending());
        let before = wake_count.0.load(Ordering::Relaxed);
        drop(lease);
        assert!(wake_count.0.load(Ordering::Relaxed) > before);
        let Poll::Ready(Err(error)) = lookup.as_mut().poll(&mut task) else {
            panic!("closing the lease must end the pending lookup");
        };
        assert_eq!(error.identifier(), Some("RunMat:getSecret:Denied"));
    }
}

//! Native foreground script grants stay with the command that received them.

use std::path::{Path, PathBuf};
use std::rc::Rc;

use runmat_execution::Digest;
use runmat_runtime::context::{
    RuntimeContext, RuntimeContextLocalId, RuntimeScriptSecretVault, ScriptVaultLease,
};

use crate::session::source_evaluation::SelectedGraphPrimary;
use crate::{
    abi::{ExecutionRequest, HostExecutionPolicy, SourceInput, WorkspaceHandle},
    CompatMode, RunError, RunMatSession,
};

use super::{
    contextual, request_scope::RequestExecutionScope, source_input_text, ResolvedSourceInput,
};

/// An in-process, one-use identity for a prepared local script. Obtaining
/// this value neither installs a provider nor consents to secret access.
pub struct ForegroundScriptVaultChallenge {
    path: PathBuf,
    source: Digest,
    product: Digest,
    runtime: RuntimeContextLocalId,
    workspace: WorkspaceHandle,
    compatibility: CompatMode,
    host_policy: HostExecutionPolicy,
    requested_outputs: runmat_hir::RequestedOutputCount,
    _local: std::marker::PhantomData<Rc<()>>,
}

impl ForegroundScriptVaultChallenge {
    /// The verified local path the host can show in an approval prompt.
    pub fn canonical_path(&self) -> &Path {
        &self.path
    }

    /// Consume the challenge after the host explicitly approves this exact
    /// product and selects its invocation-scoped provider.
    pub fn approve(self, owner: Rc<dyn RuntimeScriptSecretVault>) -> ApprovedForegroundScriptVault {
        ApprovedForegroundScriptVault {
            challenge: self,
            owner,
        }
    }
}

/// An embedding host's approval for one exact executable from a local `.m`
/// file. The host owns the approval prompt, account, aliases and vault. The
/// approval is not part of the wire request or session settings.
pub struct ApprovedForegroundScriptVault {
    challenge: ForegroundScriptVaultChallenge,
    owner: Rc<dyn RuntimeScriptSecretVault>,
}

impl ApprovedForegroundScriptVault {
    pub(super) fn check_owner(
        &self,
        runtime: RuntimeContextLocalId,
        request: &ExecutionRequest,
    ) -> Result<(), RunError> {
        if self.challenge.runtime != runtime
            || self.challenge.workspace != request.workspace
            || self.challenge.compatibility != request.compatibility
            || self.challenge.host_policy != request.host_policy
            || self.challenge.requested_outputs != request.requested_outputs
        {
            return Err(denied(
                "The command differs from the approved foreground request",
            ));
        }
        Ok(())
    }

    pub(super) fn check_source(
        &self,
        request: &ExecutionRequest,
        resolved: &ResolvedSourceInput,
    ) -> Result<(), RunError> {
        if verified_script_path(&request.source, resolved)? != self.challenge.path
            || Digest::sha256(resolved.text.as_bytes()) != self.challenge.source
        {
            return Err(denied(
                "The resolved local script differs from the approved file",
            ));
        }
        Ok(())
    }

    pub(super) fn bind(
        self,
        runtime: RuntimeContext,
        graph: Option<&SelectedGraphPrimary>,
    ) -> Result<(RuntimeContext, ScriptVaultLease), RunError> {
        let graph =
            graph.ok_or_else(|| denied("Vault approval needs a selected script product"))?;
        let product = graph.script_vault_product_digest().map_err(denied)?;
        if product != self.challenge.product {
            return Err(denied("The executable differs from the approved revision"));
        }
        runtime
            .with_invocation_script_vault(self.owner)
            .map_err(|_| denied("The current command cannot admit a script vault"))
    }
}

impl RunMatSession {
    /// Prepare a vault approval challenge for the native CLI's fresh local
    /// script session. Source discovery and compilation run, but execution,
    /// workspace projection, registry publication, and provider access do not.
    /// An approved run subsequently resolves and validates the source again.
    pub async fn preflight_foreground_script_vault(
        &mut self,
        request: &ExecutionRequest,
    ) -> Result<ForegroundScriptVaultChallenge, RunError> {
        self.check_foreground_script_vault_host(request)?;
        let _admission = self.admit_execution(None);
        let local_tasks = self.local_tasks.clone();
        local_tasks
            .participate_foreground(self.prepare_foreground_script_vault(request))
            .await
            .map_err(RunError::Runtime)?
    }

    pub(super) fn check_foreground_script_vault_host(
        &self,
        request: &ExecutionRequest,
    ) -> Result<(), RunError> {
        if !self.foreground_script_host
            || self.verbose
            || self.is_executing
            || self.stats.total_executions != 0
            || request.workspace != self.workspace_handle()
            || !matches!(&request.source, SourceInput::Path(_))
            || !self.runtime_context.allows_foreground_script_vault()
            || runmat_runtime::context::legacy::active_local_identity().is_some()
            || !self.function_registry.functions.is_empty()
            || !self
                .logical_workspace_names()
                .map_err(RunError::Runtime)?
                .is_empty()
        {
            return Err(denied(
                "Vault approval requires a fresh native foreground script session",
            ));
        }
        Ok(())
    }

    async fn prepare_foreground_script_vault(
        &mut self,
        request: &ExecutionRequest,
    ) -> Result<ForegroundScriptVaultChallenge, RunError> {
        let runtime = self.runtime_context.clone();
        let mut cooperation = runtime.cpu_cooperation();
        let cancelled = |error: runmat_runtime::execution::ExecutionServiceError| {
            RunError::Runtime(error.into_runtime_error_in_context(Some(&runtime)))
        };
        cooperation.checkpoint(0).await.map_err(cancelled)?;
        self.ensure_user_path_hydrated().await?;
        let resolved = source_input_text(request.source.clone()).await?;
        let path = verified_script_path(&request.source, &resolved)?.to_path_buf();
        let source = Digest::sha256(resolved.text.as_bytes());
        let mut scope = RequestExecutionScope::for_request(self, request, &resolved).await?;
        let product = runtime
            .scope(contextual::prepare_vault_product(
                scope.session(),
                &resolved.text,
            ))
            .await?;
        cooperation.checkpoint(0).await.map_err(cancelled)?;
        Ok(ForegroundScriptVaultChallenge {
            path,
            source,
            product,
            runtime: runtime.local_identity(),
            workspace: request.workspace,
            compatibility: request.compatibility,
            host_policy: request.host_policy.clone(),
            requested_outputs: request.requested_outputs,
            _local: std::marker::PhantomData,
        })
    }
}

fn verified_script_path<'a>(
    source: &SourceInput,
    resolved: &'a ResolvedSourceInput,
) -> Result<&'a Path, RunError> {
    let path = resolved
        .fullpath_name
        .as_deref()
        .map(Path::new)
        .filter(|path| {
            path.is_absolute()
                && path
                    .extension()
                    .and_then(|value| value.to_str())
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("m"))
        });
    match path {
        Some(path) if matches!(source, SourceInput::Path(_)) && resolved.path_was_canonicalized => {
            Ok(path)
        }
        _ => Err(denied("Vault approval requires a verified local .m file")),
    }
}

/// Check non-lexical shadows under the same selected runtime. Never invoke a
/// candidate. Source and project declarations retain HIR's existing priority.
pub(super) async fn ensure_no_vault_name_shadow(runtime: &RuntimeContext) -> Result<(), RunError> {
    use runmat_runtime::user_functions::{
        observe_runtime_name, RuntimeNameCandidate, RuntimeNameFilter, RuntimeNameQuery,
        RuntimeNameRoute,
    };

    let resolution = runtime
        .cpu_cooperation()
        .await_cancellable(observe_runtime_name(
            runmat_types::SCRIPT_SECRET_BUILTIN,
            RuntimeNameQuery {
                route: RuntimeNameRoute::DynamicCall,
                filter: RuntimeNameFilter::Any,
                all: false,
            },
        ))
        .await
        .map_err(|error| RunError::Runtime(error.into_runtime_error_in_context(Some(runtime))))?
        .map_err(|_| denied("The vault could not verify ordinary getSecret name resolution"))?;
    match resolution.selected() {
        None | Some(RuntimeNameCandidate::File(_) | RuntimeNameCandidate::Directory(_)) => Ok(()),
        Some(_) => Err(denied(
            "An ordinary getSecret binding shadows the script vault call",
        )),
    }
}

pub(super) fn denied(message: &'static str) -> RunError {
    RunError::Runtime(
        runmat_runtime::build_runtime_error(message)
            .with_identifier("RunMat:getSecret:Denied")
            .build(),
    )
}

#[cfg(test)]
mod tests;

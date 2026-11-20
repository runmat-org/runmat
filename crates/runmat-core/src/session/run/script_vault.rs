//! Native foreground script grants stay with the command that received them.

use std::path::{Path, PathBuf};
use std::rc::Rc;

use runmat_execution::Digest;
use runmat_runtime::context::{RuntimeContext, RuntimeScriptSecretVault, ScriptVaultLease};

use crate::session::source_evaluation::SelectedGraphPrimary;
use crate::{abi::SourceInput, RunError};

/// An embedding host's approval for one exact executable from a local `.m`
/// file. The host owns the approval prompt, account, aliases and vault. The
/// approval is not part of the wire request or session settings.
pub struct ApprovedForegroundScriptVault {
    path: PathBuf,
    product: Digest,
    owner: Rc<dyn RuntimeScriptSecretVault>,
}

impl ApprovedForegroundScriptVault {
    pub fn new(
        canonical_path: PathBuf,
        approved_product: Digest,
        owner: Rc<dyn RuntimeScriptSecretVault>,
    ) -> Result<Self, RunError> {
        if !canonical_path.is_absolute()
            || !canonical_path
                .extension()
                .and_then(|value| value.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("m"))
        {
            return Err(denied("Vault approval requires an absolute local .m path"));
        }
        Ok(Self {
            path: canonical_path,
            product: approved_product,
            owner,
        })
    }

    pub(super) fn check_source(
        &self,
        input: &SourceInput,
        path: Option<&str>,
    ) -> Result<(), RunError> {
        if !matches!(input, SourceInput::Path(_))
            || path.map(Path::new) != Some(self.path.as_path())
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
        if product != self.product {
            return Err(denied("The executable differs from the approved revision"));
        }
        runtime
            .with_invocation_script_vault(self.owner)
            .map_err(|_| denied("The current command cannot admit a script vault"))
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

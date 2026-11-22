//! Private persisted selection for pre-opened directories from an approved
//! native profile. No native directory path enters the request or its hash.

use crate::{NativeExecutionError, NativeExecutionResult};
use runmat_execution::Digest;
use runmat_runtime::context::MAX_WORKER_SHARED_ROOTS;
use serde::{Deserialize, Serialize};

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub use linux::SelectedSharedRootProfile;
#[cfg(target_os = "linux")]
pub(super) use linux::LinuxSharedRootIssuer;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetainedGraphSharedRoots {
    profile: Digest,
    issuer: uuid::Uuid,
    ordered_grants: Vec<Digest>,
}

impl RetainedGraphSharedRoots {
    #[cfg(target_os = "linux")]
    pub(super) fn check_ticket(
        &self,
        ticket: &crate::shared_root_transfer::SharedRootTicket,
    ) -> NativeExecutionResult<()> {
        ticket.check_profile_selection(self.profile, self.issuer, &self.ordered_grants)
    }

    pub(super) fn bind_request(&self, digest: Digest) -> NativeExecutionResult<Digest> {
        let grants = &self.ordered_grants;
        if grants.is_empty()
            || grants.len() > MAX_WORKER_SHARED_ROOTS
            || grants
                .iter()
                .enumerate()
                .any(|(index, grant)| grants[..index].contains(grant))
        {
            return Err(NativeExecutionError::Protocol(
                "invalid ordered shared directory grant selection".into(),
            ));
        }
        let mut bytes = Vec::with_capacity(grants.len() * 32 + 96);
        bytes.extend_from_slice(b"runmat-local-graph-shared-roots-v1\0");
        bytes.extend_from_slice(digest.bytes());
        bytes.extend_from_slice(self.profile.bytes());
        bytes.extend_from_slice(self.issuer.as_bytes());
        for grant in grants {
            bytes.extend_from_slice(grant.bytes());
        }
        Ok(Digest::sha256(bytes))
    }
}

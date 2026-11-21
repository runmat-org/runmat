//! Immutable pool-generation data. The artifact is private to the original
//! LocalDriver, and the private launch passes only an exact attempt reference.

use crate::{local_store::ArtifactStore, supervisor::ExplicitGraphTaskHooks};
use crate::{NativeExecutionError, NativeExecutionResult};
use runmat_execution::{
    identity::ArtifactId, resource::ResourceRequest, Digest, PoolBackend, PoolHandle,
    ProgramExecutionAssignment,
};
use serde::{Deserialize, Serialize};

const MAX_MANIFEST_WIRE: u64 = 8 * 1024 * 1024;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PoolAttachmentSnapshot {
    pool: PoolHandle,
    artifact: ArtifactId,
    digest: Digest,
    length: u64,
    bytes: u64,
    resident_bytes: u64,
    validation_bytes: u64,
}

impl PoolAttachmentSnapshot {
    pub(crate) fn publish(
        store: &ArtifactStore,
        pool: PoolHandle,
        data: ExplicitGraphTaskHooks,
        objects: &crate::FilesystemObjectStore,
    ) -> NativeExecutionResult<Self> {
        if pool.generation == 0 {
            return Err(invalid("pool attachment generation must be nonzero"));
        }
        data.require_data_only().map_err(invalid)?;
        let bytes = data.validate().map_err(invalid)?;
        data.check_streamed_files(objects)
            .map_err(|error| invalid(error.to_string()))?;
        let resident_bytes = data.direct_resident_bytes();
        let validation_bytes = data.validation_bytes();
        let payload = runmat_canonical_codec::encode_json_bounded(&data, MAX_MANIFEST_WIRE)?;
        let length = payload.len() as u64;
        let digest = Digest::sha256(&payload);
        let artifact = Self::artifact_id(&pool, digest);
        store.put(artifact, &payload)?;
        Ok(Self {
            pool,
            artifact,
            digest,
            length,
            bytes,
            resident_bytes,
            validation_bytes,
        })
    }

    pub(crate) fn pool(&self) -> &PoolHandle {
        &self.pool
    }

    pub(crate) fn materialized_bytes(&self) -> u64 {
        self.bytes
    }

    /// Quote temporary JSON/base64 decode and the retained binary bytes.
    /// The untagged manifest can keep encoded strings while constructing the
    /// decoded entries. Bound that overlap independently of scratch.
    pub(crate) fn memory_bytes(&self) -> NativeExecutionResult<u64> {
        self.length
            .checked_mul(4)
            .and_then(|wire| wire.checked_add(self.resident_bytes))
            .and_then(|bytes| bytes.checked_add(self.validation_bytes))
            .and_then(|bytes| {
                bytes.checked_add(
                    128 * 1024
                        + runmat_execution_artifact::cache::MAX_VERIFIED_OBJECT_PART_BYTES as u64,
                )
            })
            .ok_or_else(|| invalid("pool attachment memory floor overflows"))
    }

    fn artifact_id(pool: &PoolHandle, digest: Digest) -> ArtifactId {
        ArtifactId::derive(&[
            b"runmat-native-pool-attachment-v1",
            pool.scope_id.bytes(),
            pool.id.bytes(),
            digest.bytes(),
        ])
    }

    pub(crate) fn open(
        &self,
        store: &ArtifactStore,
    ) -> NativeExecutionResult<ExplicitGraphTaskHooks> {
        if self.length == 0
            || self.length > MAX_MANIFEST_WIRE
            || self.resident_bytes > runmat_runtime::execution::MAX_GRAPH_ATTACHMENT_BYTES
            || self.pool.generation == 0
            || self.artifact != Self::artifact_id(&self.pool, self.digest)
        {
            return Err(invalid(
                "pool attachment artifact differs from its scoped identity",
            ));
        }
        let manifest: ExplicitGraphTaskHooks =
            store.read_verified(self.artifact, &self.digest, self.length, MAX_MANIFEST_WIRE)?;
        manifest.require_data_only().map_err(invalid)?;
        if manifest.validate().map_err(invalid)? != self.bytes
            || manifest.direct_resident_bytes() != self.resident_bytes
        {
            return Err(invalid(
                "pool attachment artifact differs from its admitted footprint",
            ));
        }
        if manifest.validation_bytes() != self.validation_bytes {
            return Err(invalid(
                "pool attachment validation footprint differs from its admission",
            ));
        }
        Ok(manifest)
    }

    pub(crate) fn reissue_checked(
        &self,
        store: &ArtifactStore,
        objects: &crate::FilesystemObjectStore,
        generation: u64,
    ) -> NativeExecutionResult<Self> {
        if generation <= self.pool.generation {
            return Err(invalid("pool attachment successor generation is stale"));
        }
        self.open(store)?
            .check_streamed_files(objects)
            .map_err(|error| invalid(error.to_string()))?;
        let mut successor = self.clone();
        successor.pool.generation = generation;
        Ok(successor)
    }

    pub(crate) fn open_from_private_parent(&self) -> NativeExecutionResult<ExplicitGraphTaskHooks> {
        let root = std::env::var_os(crate::driver::NATIVE_ARTIFACT_STORE_ROOT_ENV)
            .ok_or_else(|| invalid("private pool attachment artifact store is absent"))?;
        self.open(&ArtifactStore::from_existing_root(root.into())?)
    }

    pub(crate) fn verify_assignment(
        &self,
        assignment: &ProgramExecutionAssignment,
        resources: &ResourceRequest,
    ) -> NativeExecutionResult<()> {
        if self.pool.scope_id != assignment.scope_id
            || self.pool.id != assignment.pool_id
            || assignment.backend != PoolBackend::LocalProcesses
            || self.pool.generation == 0
            || self.bytes > resources.scratch_bytes
            || self.memory_bytes()? > resources.memory_bytes
        {
            return Err(invalid(
                "pool attachments differ from the assigned pool or reservation",
            ));
        }
        Ok(())
    }

    pub(crate) fn admit_local_task(
        &self,
        task: &mut runmat_execution_runner::TaskSubmission,
    ) -> NativeExecutionResult<()> {
        let request = &mut task.request;
        if request.scope_id != self.pool.scope_id || request.pool_id != self.pool.id {
            return Err(invalid("task differs from its attachment pool"));
        }
        let resources = &mut request.resources;
        resources.memory_bytes = resources
            .memory_bytes
            .checked_add(self.memory_bytes()?)
            .ok_or_else(|| invalid("pool Direct memory floor overflows"))?;
        resources.scratch_bytes = resources
            .scratch_bytes
            .checked_add(self.bytes)
            .ok_or_else(|| invalid("pool Direct scratch floor overflows"))?;
        Ok(())
    }
}

fn invalid(message: impl Into<String>) -> NativeExecutionError {
    NativeExecutionError::Protocol(message.into())
}

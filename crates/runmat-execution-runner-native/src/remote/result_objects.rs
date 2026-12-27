use std::sync::Arc;

use runmat_execution::value::ValueRef;
use runmat_execution_artifact::{ArtifactError, LargeResultBudget, ProgramExecutionResponse};

use super::{object_transfer::RemoteObjectStore, RemotePoolDriver};
use crate::{NativeExecutionError, NativeExecutionResult};

/// The largest object that the server takes in one request.
pub(super) const STORED_ENVELOPE_BYTES: u64 = 16 * 1024 * 1024;

/// Move a result that exceeds the inline limits into `store`, where the publisher reads it piece
/// by piece. `budget` holds what the run was given.
pub(super) fn store_large_result(
    response: ProgramExecutionResponse,
    store: &RemoteObjectStore,
    run_id: &str,
    budget: LargeResultBudget,
) -> ProgramExecutionResponse {
    response
        .store_large_result(run_id, budget, &mut |piece| {
            store
                .register(piece)
                .map_err(|error| ArtifactError::Invalid(error.to_string()))
        })
        .unwrap_or_else(|error| ProgramExecutionResponse::Failure {
            message: format!("the result of the run could not be stored: {error}"),
        })
}

/// Keeps result bytes with the execution owner until the publisher requests one logical object.
pub(super) enum RemoteResultObjects {
    Local(RemoteObjectStore),
    Pool(Arc<RemotePoolDriver>),
    /// The response carries every value inline (Graph and runtime failures).
    None,
}

impl RemoteResultObjects {
    pub(super) fn read(
        &self,
        reference: &ValueRef,
        authorization_scope: &str,
    ) -> NativeExecutionResult<Vec<u8>> {
        let bytes = match self {
            Self::Local(store) => store
                .object(reference, authorization_scope)
                .map_err(protocol)?,
            Self::Pool(pool) => pool
                .execution_object(reference)?
                .map(|bytes| bytes.as_ref().to_vec()),
            Self::None => None,
        };
        bytes.ok_or_else(|| protocol("result object is absent from its execution owner"))
    }
}

fn protocol(error: impl std::fmt::Display) -> NativeExecutionError {
    NativeExecutionError::Protocol(error.to_string())
}

//! One captured route controls workspace geometry, query and numerical work.
use crate::context::host_allocation::HostAllocationError;
use crate::context::{NumericalThreadLimit, RuntimeContext, RuntimeContextLocalId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Control {
    owner: Option<RuntimeContextLocalId>,
    limit: Option<NumericalThreadLimit>,
}
impl Control {
    pub(super) fn capture(runtime: Option<&RuntimeContext>) -> Self {
        let limit = runtime.and_then(RuntimeContext::dense_evd_thread_limit);
        Self {
            owner: limit.and_then(|_| runtime.map(RuntimeContext::local_identity)),
            limit,
        }
    }
    pub(super) fn native_automatic(self) -> bool {
        cfg!(all(feature = "blas-lapack", not(target_arch = "wasm32"))) && self.limit.is_none()
    }
    pub(super) fn check(self, runtime: Option<&RuntimeContext>) -> Result<(), HostAllocationError> {
        if self == Self::capture(runtime) {
            Ok(())
        } else {
            Err(HostAllocationError::StaleAuthority)
        }
    }
}

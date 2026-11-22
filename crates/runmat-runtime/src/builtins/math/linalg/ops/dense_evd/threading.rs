//! One captured route controls workspace geometry, query and numerical work.
use crate::context::host_allocation::HostAllocationError;
use crate::context::{NumericalThreadLimit, RuntimeContext, RuntimeContextLocalId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Control {
    owner: Option<RuntimeContextLocalId>,
    limit: Option<NumericalThreadLimit>,
    native_single: bool,
}
impl Control {
    pub(super) fn capture(runtime: Option<&RuntimeContext>) -> Self {
        let limit = runtime.and_then(RuntimeContext::dense_evd_thread_limit);
        #[cfg(all(
            feature = "blas-lapack",
            not(target_arch = "wasm32"),
            target_os = "macos"
        ))]
        let native_single = crate::lapack::accelerate_threading::available()
            && limit.map_or_else(
                || runtime.is_some_and(RuntimeContext::captured_single_threaded_blas_default),
                |limit| limit.maximum() == 1,
            );
        #[cfg(not(all(
            feature = "blas-lapack",
            not(target_arch = "wasm32"),
            target_os = "macos"
        )))]
        let native_single = false;
        Self {
            owner: runtime
                .filter(|_| limit.is_some() || native_single)
                .map(RuntimeContext::local_identity),
            limit,
            native_single,
        }
    }
    pub(super) fn uses_native(self) -> bool {
        cfg!(all(feature = "blas-lapack", not(target_arch = "wasm32")))
            && (self.limit.is_none() || self.native_single)
    }
    #[cfg(all(
        feature = "blas-lapack",
        not(target_arch = "wasm32"),
        target_os = "macos"
    ))]
    pub(super) fn native_single(self) -> bool {
        self.native_single
    }
    pub(super) fn check(self, runtime: Option<&RuntimeContext>) -> Result<(), HostAllocationError> {
        if self == Self::capture(runtime) {
            Ok(())
        } else {
            Err(HostAllocationError::StaleAuthority)
        }
    }
}

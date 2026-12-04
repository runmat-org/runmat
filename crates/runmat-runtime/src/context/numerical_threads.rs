//! Explicit numerical ceilings. A ceiling restricts concurrency; it does not
//! issue a CPU grant, construct a pool, or change process-global BLAS settings.
use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NumericalThreadLimit(NonZeroU32);

impl NumericalThreadLimit {
    pub const fn new(maximum: u32) -> Option<Self> {
        match NonZeroU32::new(maximum) {
            Some(value) => Some(Self(value)),
            None => None,
        }
    }
    pub const fn maximum(self) -> u32 {
        self.0.get()
    }
    pub(super) fn restrict(self, other: Self) -> Self {
        if self.maximum() <= other.maximum() {
            self
        } else {
            other
        }
    }
}

fn automatic_maximum() -> Option<NumericalThreadLimit> {
    #[cfg(all(
        feature = "blas-lapack",
        not(target_arch = "wasm32"),
        not(target_os = "macos")
    ))]
    // A macOS block follows under its own cfg, so this early return stays.
    #[allow(clippy::needless_return)]
    {
        extern "C" {
            fn openblas_get_num_threads() -> std::ffi::c_int;
            fn openblas_get_parallel() -> std::ffi::c_int;
        }
        // SAFETY: blas-lapack links the selected system OpenBLAS on these
        // targets. Its public getter takes no pointers and does not change
        // the configured thread count. Never use a process-global setter.
        // OpenMP can replace blas_cpu_number from the calling thread's OpenMP
        // state on kernel entry. Its getter alone is not automatic authority.
        let parallel = unsafe { openblas_get_parallel() };
        if !matches!(parallel, 0 | 1) {
            return None;
        }
        // The return precedes the other cfg blocks of this function.
        #[allow(clippy::needless_return)]
        return u32::try_from(unsafe { openblas_get_num_threads() })
            .ok()
            .and_then(NumericalThreadLimit::new);
    }
    #[cfg(all(
        feature = "blas-lapack",
        not(target_arch = "wasm32"),
        target_os = "macos"
    ))]
    {
        // The Single model is one thread; the selected EVD owner reapplies
        // it on its own kernel thread. The Multi model uses every logical
        // core, as MATLAB's automatic maxNumCompThreads reports. A smaller
        // selected count applies per operation through the session limit.
        if crate::lapack::accelerate_threading::observed_single_threaded() {
            NumericalThreadLimit::new(1)
        } else if crate::lapack::accelerate_threading::observed_multi_threaded() {
            std::thread::available_parallelism()
                .ok()
                .and_then(|cores| u32::try_from(cores.get()).ok())
                .and_then(NumericalThreadLimit::new)
        } else {
            None
        }
    }
    #[cfg(not(all(feature = "blas-lapack", not(target_arch = "wasm32"))))]
    {
        NumericalThreadLimit::new(1)
    }
}

fn automatic_is_current(captured: Option<NumericalThreadLimit>) -> bool {
    #[cfg(all(
        feature = "blas-lapack",
        not(target_arch = "wasm32"),
        target_os = "macos"
    ))]
    if captured.is_some_and(|limit| limit.maximum() == 1) {
        // A captured single model is enforced per operation. Changes to
        // another caller's TLS do not alter this selected provider's default.
        return crate::lapack::accelerate_threading::available();
    }
    captured == automatic_maximum()
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SessionThreadPolicy {
    initialized: bool,
    automatic: Option<NumericalThreadLimit>,
    requested: Option<NumericalThreadLimit>,
}

impl SessionThreadPolicy {
    pub(super) fn initialize(&mut self) {
        if self.initialized {
            return;
        }
        self.initialized = true;
        self.automatic = automatic_maximum();
    }
    fn current(self) -> Option<NumericalThreadLimit> {
        self.requested.or_else(|| {
            // Foreign code can change a process-global backend independently
            // of this session. Refuse stale automatic authority rather than
            // silently changing the captured default or overwriting it.
            self.automatic
                .filter(|&count| automatic_is_current(Some(count)))
        })
    }
    fn exact_host_default(
        self,
        host: Option<NumericalThreadLimit>,
    ) -> Option<NumericalThreadLimit> {
        // An explicit host cap of one determines the controlled route's
        // entire possible maximum even when the linked backend's native
        // automatic preference is unknown. Do not replace a stale known one.
        host.filter(|limit| self.initialized && self.automatic.is_none() && limit.maximum() == 1)
    }
    pub(super) fn current_for_host(
        self,
        host: Option<NumericalThreadLimit>,
    ) -> Option<NumericalThreadLimit> {
        self.current()
            .map(|current| host.map_or(current, |host| host.restrict(current)))
            .or_else(|| self.exact_host_default(host))
    }
    #[cfg(all(
        feature = "blas-lapack",
        not(target_arch = "wasm32"),
        target_os = "macos"
    ))]
    pub(super) fn captured_single_threaded_default(self) -> bool {
        self.automatic.is_some_and(|limit| limit.maximum() == 1)
    }
    /// A job worker starts with its cluster's thread count requested.
    pub(super) fn start_with(&mut self, limit: NumericalThreadLimit) {
        self.initialize();
        self.requested = Some(limit);
    }
    pub(super) fn requested(self) -> Option<NumericalThreadLimit> {
        self.requested
    }
    pub(super) fn select(
        &mut self,
        request: Option<NumericalThreadLimit>,
        host: Option<NumericalThreadLimit>,
    ) -> Option<NumericalThreadLimit> {
        let previous = self.current_for_host(host)?;
        if request.is_none()
            && self.exact_host_default(host).is_none()
            && !automatic_is_current(self.automatic)
        {
            return None;
        }
        self.requested = request;
        Some(previous)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stale_automatic_readback_refuses_reset_without_mutation() {
        let Some(actual) = automatic_maximum() else {
            let mut unsupported = SessionThreadPolicy::default();
            unsupported.initialize();
            assert!(unsupported.current().is_none());
            assert!(unsupported
                .select(NumericalThreadLimit::new(1), None)
                .is_none());
            assert!(unsupported.requested.is_none());
            return;
        };
        // One more than the backend's count: on macOS a captured count of one stays current
        // while Accelerate is available, so one is not a stale value there.
        let different = NumericalThreadLimit::new(actual.maximum() + 1);
        let mut policy = SessionThreadPolicy {
            initialized: true,
            automatic: different,
            requested: None,
        };
        assert!(policy.current().is_none());
        assert!(policy.select(NumericalThreadLimit::new(1), None).is_none());
        assert!(policy.requested.is_none());
        policy.requested = NumericalThreadLimit::new(3);
        assert_eq!(policy.current().unwrap().maximum(), 3);
        assert!(policy.select(None, None).is_none());
        assert_eq!(policy.requested.unwrap().maximum(), 3);
    }

    #[cfg(all(
        feature = "blas-lapack",
        not(target_arch = "wasm32"),
        target_os = "macos"
    ))]
    #[test]
    fn accelerate_multi_threaded_model_reports_every_logical_core() {
        if !crate::lapack::accelerate_threading::observed_multi_threaded() {
            return;
        }
        let cores = std::thread::available_parallelism().unwrap().get() as u32;
        assert_eq!(automatic_maximum().unwrap().maximum(), cores);
        let mut policy = SessionThreadPolicy::default();
        policy.initialize();
        assert_eq!(policy.current_for_host(None).unwrap().maximum(), cores);
        // A selected count applies and `automatic` restores the core count.
        let one = NumericalThreadLimit::new(1);
        assert_eq!(policy.select(one, None).unwrap().maximum(), cores);
        assert_eq!(policy.current_for_host(None), one);
        assert_eq!(policy.select(None, None), one);
        assert_eq!(policy.current_for_host(None).unwrap().maximum(), cores);
    }
}

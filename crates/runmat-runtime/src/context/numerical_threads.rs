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
        // The portable math owner is sequential. An unconfigured native BLAS
        // route has no authoritative numeric readback and stays unavailable.
        if !cfg!(all(feature = "blas-lapack", not(target_arch = "wasm32"))) {
            self.automatic = NumericalThreadLimit::new(1);
        }
    }
    pub(super) fn current(self) -> Option<NumericalThreadLimit> {
        self.requested.or(self.automatic)
    }
    pub(super) fn requested(self) -> Option<NumericalThreadLimit> {
        self.requested
    }
    pub(super) fn select(
        &mut self,
        request: Option<NumericalThreadLimit>,
    ) -> Option<NumericalThreadLimit> {
        let previous = self.current()?;
        self.requested = request;
        Some(previous)
    }
}

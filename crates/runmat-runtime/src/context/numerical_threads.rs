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

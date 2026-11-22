//! A local error's optional authored language cause owner. Async does not
//! interpret these values; the MException layer owns their concrete type.

use std::{any::Any, fmt};

#[cfg(not(target_arch = "wasm32"))]
pub type SharedAuthoredExceptionCauses<T> = std::sync::Arc<T>;
#[cfg(target_arch = "wasm32")]
pub type SharedAuthoredExceptionCauses<T> = std::rc::Rc<T>;

#[cfg(not(target_arch = "wasm32"))]
type Erased = dyn Any + Send + Sync;
#[cfg(target_arch = "wasm32")]
type Erased = dyn Any;

#[derive(Clone)]
pub struct AuthoredExceptionCauseOwner(SharedAuthoredExceptionCauses<Erased>);

impl AuthoredExceptionCauseOwner {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn retain<T: Any + Send + Sync>(owner: SharedAuthoredExceptionCauses<T>) -> Self {
        Self(owner)
    }

    #[cfg(target_arch = "wasm32")]
    pub fn retain<T: Any>(owner: SharedAuthoredExceptionCauses<T>) -> Self {
        Self(owner)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn downcast<T: Any + Send + Sync>(&self) -> Option<SharedAuthoredExceptionCauses<T>> {
        self.0.clone().downcast().ok()
    }

    #[cfg(target_arch = "wasm32")]
    pub fn downcast<T: Any>(&self) -> Option<SharedAuthoredExceptionCauses<T>> {
        self.0.clone().downcast().ok()
    }
}

impl fmt::Debug for AuthoredExceptionCauseOwner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("AuthoredExceptionCauseOwner")
    }
}

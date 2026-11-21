//! One immutable direct-call projection; no runtime issuance is cached here.
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use runmat_vm::SelectedExecutableCode;

use super::ExecutableUnit;

#[derive(Debug, Default)]
pub(super) struct DirectCodeCache(RefCell<Option<CachedCode>>);

#[derive(Debug)]
struct CachedCode {
    interop: runmat_types::InteropManifest,
    selected_ordered: bool,
    code: Rc<SelectedExecutableCode>,
}

impl ExecutableUnit {
    #[cfg(test)]
    pub(crate) fn cached_direct_code(
        &self,
        interop: &runmat_types::InteropManifest,
    ) -> Option<Rc<SelectedExecutableCode>> {
        self.cached_code_for(interop, false)
    }

    pub(crate) fn cached_local_compiler_code(
        &self,
        interop: &runmat_types::InteropManifest,
    ) -> Option<Rc<SelectedExecutableCode>> {
        self.cached_code_for(interop, self.is_selected_ordered_compiler_output())
    }

    fn cached_code_for(
        &self,
        interop: &runmat_types::InteropManifest,
        selected_ordered: bool,
    ) -> Option<Rc<SelectedExecutableCode>> {
        self.direct_code_cache
            .0
            .borrow()
            .as_ref()
            .filter(|cached| {
                &cached.interop == interop && cached.selected_ordered == selected_ordered
            })
            .map(|cached| Rc::clone(&cached.code))
    }

    pub(crate) fn admit_direct_code(
        &self,
        interop: runmat_types::InteropManifest,
        encode: impl FnOnce() -> Result<Arc<[u8]>, String>,
    ) -> Result<Rc<SelectedExecutableCode>, String> {
        self.admit_code_for(interop, false, encode)
    }

    pub(crate) fn admit_local_compiler_code(
        &self,
        interop: runmat_types::InteropManifest,
        encode: impl FnOnce() -> Result<Arc<[u8]>, String>,
    ) -> Result<Rc<SelectedExecutableCode>, String> {
        self.admit_code_for(interop, self.is_selected_ordered_compiler_output(), encode)
    }

    fn admit_code_for(
        &self,
        interop: runmat_types::InteropManifest,
        selected_ordered: bool,
        encode: impl FnOnce() -> Result<Arc<[u8]>, String>,
    ) -> Result<Rc<SelectedExecutableCode>, String> {
        if let Some(code) = self.cached_code_for(&interop, selected_ordered) {
            return Ok(code);
        }
        let encoded = encode()?;
        let code = if selected_ordered {
            SelectedExecutableCode::admit_selected_compiler(encoded)?
        } else {
            SelectedExecutableCode::admit(encoded)?
        };
        *self.direct_code_cache.0.borrow_mut() = Some(CachedCode {
            interop,
            selected_ordered,
            code: Rc::clone(&code),
        });
        Ok(code)
    }

    /// A consuming identity/projection change must not poison an unchanged
    /// clone's cache or reuse that clone's differently selected product.
    pub(crate) fn reset_direct_code_cache(&mut self) {
        self.direct_code_cache = Rc::new(DirectCodeCache::default());
    }
}

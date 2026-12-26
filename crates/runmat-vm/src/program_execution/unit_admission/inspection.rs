//! Read-only facts of one admitted unit, shared by repeated checks of the same bytes.
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use runmat_execution::executable::{
    ExecutableStaticImport, LinkedNativeStaticImport, SelectedBodySemanticDigest,
};
use runmat_execution::{ExecutableSourceMapV2, ExecutableUnitEnvelope, FunctionBindingOrigin};
use runmat_mir::analysis::AnalysisRevision;

use super::{admit_executable_unit, AdmittedExecutableUnit, ExecutableUnitAdmissionError};

/// Admitted facts without the bytecode or registry, whose definition owners belong to one admission.
#[derive(Clone, Debug)]
pub struct InspectedExecutableUnit(Rc<AdmittedExecutableUnit>);

/// Admit a unit for inspection only; the latest unit on this thread is reused for identical bytes and catalog.
pub fn inspect_executable_unit(
    bytes: &Arc<[u8]>,
) -> Result<InspectedExecutableUnit, ExecutableUnitAdmissionError> {
    thread_local! {
        static LAST: RefCell<Option<(AnalysisRevision, InspectedExecutableUnit)>> = const { RefCell::new(None) };
    }
    let revision = AnalysisRevision::current();
    let hit = LAST.with(|last| {
        last.borrow()
            .as_ref()
            .filter(|(admitted_under, unit)| {
                *admitted_under == revision
                    && (Arc::ptr_eq(&unit.0.canonical_v3, bytes) || unit.0.canonical_v3 == *bytes)
            })
            .map(|(_, unit)| unit.clone())
    });
    if let Some(unit) = hit {
        return Ok(unit);
    }
    let mut admitted = admit_executable_unit(bytes)?;
    admitted.canonical_v3 = Arc::clone(bytes);
    let unit = InspectedExecutableUnit(Rc::new(admitted));
    let previous = LAST.with(|last| last.borrow_mut().replace((revision, unit.clone())));
    drop(previous);
    Ok(unit)
}

impl InspectedExecutableUnit {
    pub(crate) fn admitted(&self) -> &AdmittedExecutableUnit {
        &self.0
    }

    pub fn envelope(&self) -> &ExecutableUnitEnvelope {
        self.0.envelope()
    }

    pub fn admitted_source_map(&self) -> &ExecutableSourceMapV2 {
        self.0.admitted_source_map()
    }

    pub fn static_imports(&self) -> &[ExecutableStaticImport] {
        self.0.static_imports()
    }

    pub fn linked_native_imports(&self) -> &[LinkedNativeStaticImport] {
        self.0.linked_native_imports()
    }

    pub fn retained_callable_origin_fingerprints(
        &self,
    ) -> Result<HashMap<FunctionBindingOrigin, String>, crate::RetainedCallableStageError> {
        self.0.retained_callable_origin_fingerprints()
    }

    pub fn admitted_semantic_body_digests(
        &self,
    ) -> Result<
        HashMap<FunctionBindingOrigin, SelectedBodySemanticDigest>,
        crate::RetainedCallableStageError,
    > {
        self.0.admitted_semantic_body_digests()
    }
}

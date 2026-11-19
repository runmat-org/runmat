//! Deferred plans are session authorities. A MAT save hook cannot serialize
//! one or conceal it in an object's replacement payload.

use std::collections::HashSet;

use runmat_gc_api::{GcHandle, Tracer};
use runmat_value::{ExactHostNumericAllocationError, Value, ValueTraceWorkspace};

#[derive(Default)]
struct Targets {
    pending: Vec<GcHandle>,
    seen: HashSet<GcHandle>,
}

impl Tracer for Targets {
    fn mark(&mut self, handle: GcHandle) {
        if self.seen.insert(handle) {
            self.pending.push(handle);
        }
    }
}

pub(crate) fn reject_deferred_tall(value: &Value) -> crate::BuiltinResult<()> {
    let probe =
        |value: &Value| matches!(value, Value::Object(object) if object.deferred_tall().is_some());
    let unsupported = || {
        crate::runtime_error::semantic_error(
            "RunMat:tall:PersistenceUnsupported",
            "gather a tall value before saving it to a MAT file",
        )
    };
    let traversal_error = |source: ExactHostNumericAllocationError| {
        crate::runtime_error::semantic_error_with_source(
            "RunMat:tall:PersistenceInspection",
            "could not inspect source data for MAT serialization",
            source,
        )
    };
    let mut targets = Targets::default();
    if ValueTraceWorkspace::unbounded()
        .try_trace_matching(value, &mut targets, probe)
        .map_err(traversal_error)?
    {
        return Err(unsupported());
    }
    while let Some(handle) = targets.pending.pop() {
        let found = runmat_gc::gc_with_value(&handle, |value| {
            ValueTraceWorkspace::unbounded().try_trace_matching(value, &mut targets, probe)
        })
        .map_err(|source| {
            crate::runtime_error::semantic_error_with_source(
                "RunMat:tall:PersistenceInspection",
                "could not inspect a handle for MAT serialization",
                source,
            )
        })?
        .map_err(traversal_error)?;
        if found {
            return Err(unsupported());
        }
    }
    Ok(())
}

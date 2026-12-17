//! Compact GC roots for values owned outside the pinned interpreter frame.
//! GPU allocations are retained by the values themselves, not by these roots.
use runmat_gc::{ExplicitRoot, GcHandle, Trace, Tracer};
use runmat_value::Value;
use std::collections::HashSet;

#[cfg(test)]
mod tests;

pub(crate) struct ManagedRoots {
    _roots: Vec<ExplicitRoot>,
}

#[derive(Default)]
struct Handles(HashSet<GcHandle>);

impl Tracer for Handles {
    fn mark(&mut self, handle: GcHandle) {
        self.0.insert(handle);
    }
}

impl ManagedRoots {
    pub(crate) fn from_values<'a>(
        values: impl IntoIterator<Item = &'a Value>,
    ) -> Result<Self, String> {
        let mut handles = Handles::default();
        for value in values {
            value.trace(&mut handles);
        }
        Self::retain(handles)
    }

    pub(crate) fn from_traced(value: &impl Trace) -> Result<Self, String> {
        let mut handles = Handles::default();
        value.trace(&mut handles);
        Self::retain(handles)
    }

    fn retain(handles: Handles) -> Result<Self, String> {
        // Cleanup callbacks need to see suspended arguments in the ownership
        // graph. An opaque scanner makes the entire graph indeterminate.
        handles
            .0
            .into_iter()
            .map(runmat_gc::gc_root)
            .collect::<Result<Vec<_>, _>>()
            .map(|roots| Self { _roots: roots })
            .map_err(|error| error.to_string())
    }
}

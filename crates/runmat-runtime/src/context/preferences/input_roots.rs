//! GC liveness for caller Values held by a pending preference service future.
//! The durable document owns encoded payloads; these roots only cover the
//! preparation interval, including an IndexedDB observer after caller drop.

use super::PreferenceServiceError;
use crate::execution::RootedValueHandles;
use runmat_value::Value;

pub(in crate::context) struct PreferenceInputRoots {
    _roots: RootedValueHandles,
}

impl PreferenceInputRoots {
    pub(super) fn for_values(values: &[Value]) -> Result<Self, PreferenceServiceError> {
        Self::new(values.iter())
    }

    pub(super) fn for_entries(entries: &[(String, Value)]) -> Result<Self, PreferenceServiceError> {
        Self::new(entries.iter().map(|(_, value)| value))
    }

    fn new<'a>(values: impl Iterator<Item = &'a Value>) -> Result<Self, PreferenceServiceError> {
        let roots = RootedValueHandles::for_values(values).map_err(|source| {
            PreferenceServiceError::Storage(
                crate::build_runtime_error("could not retain preference input")
                    .with_source(source)
                    .build(),
            )
        })?;
        Ok(Self { _roots: roots })
    }
}

#[cfg(test)]
#[path = "input_roots_tests.rs"]
mod tests;

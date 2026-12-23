//! The selected upload's typed output and provider-owned physical evidence
//! remain attached to the receipt until the realized result is published.

use runmat_accelerate_api::{
    provider_for_handle, same_provider_instance, AccelProvider, GpuTensorHandle, GpuTensorLayout,
    GpuTensorStorage, ProviderElementType, ProviderLayout, ProviderPrecision,
    ProviderRepresentation, ProviderResidency, ProviderStorage,
};

pub(crate) struct AdmittedHostUploadOutputs {
    pub(crate) provider: &'static dyn AccelProvider,
    pub(crate) outputs: Vec<ProviderRepresentation>,
    /// A provider can certify an exact physical one-output route. Absence is
    /// unavailable evidence, not an inferred logical byte count.
    pub(crate) one_output_requested_bytes: Option<u64>,
}

pub(super) enum UploadPublication {
    NotApplicable,
    RejectedNoAdmission,
    Selected {
        admitted: AdmittedHostUploadOutputs,
        state: SelectedUploadPublication,
    },
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum SelectedUploadPublication {
    Pending,
    Validated,
    Rejected,
}

impl UploadPublication {
    pub(super) fn validate(&mut self, handles: &[&GpuTensorHandle]) -> bool {
        let (admitted, state) = match self {
            Self::Selected { admitted, state } => (admitted, state),
            Self::NotApplicable => {
                *self = Self::RejectedNoAdmission;
                return false;
            }
            Self::RejectedNoAdmission => return false,
        };
        if *state == SelectedUploadPublication::Rejected {
            return false;
        }
        if admitted.admits(handles) {
            *state = SelectedUploadPublication::Validated;
            true
        } else {
            *state = SelectedUploadPublication::Rejected;
            false
        }
    }

    pub(super) fn rejected(&self) -> bool {
        matches!(self, Self::RejectedNoAdmission)
            || matches!(
                self,
                Self::Selected {
                    state: SelectedUploadPublication::Rejected,
                    ..
                }
            )
    }

    pub(super) fn can_publish(&self) -> bool {
        matches!(self, Self::NotApplicable)
            || matches!(
                self,
                Self::Selected {
                    state: SelectedUploadPublication::Validated,
                    ..
                }
            )
    }
}

impl AdmittedHostUploadOutputs {
    pub(super) fn admits(&self, handles: &[&GpuTensorHandle]) -> bool {
        if handles.len() != self.outputs.len() || handles.is_empty() {
            return false;
        }
        if self.one_output_requested_bytes.is_some() && handles.len() != 1 {
            return false;
        }
        handles
            .iter()
            .zip(&self.outputs)
            .all(|(&handle, expected)| {
                handle.device_id() == self.provider.device_id()
                    && handle.allocation_lease().validate_live().is_ok()
                    && provider_for_handle(handle)
                        .is_some_and(|owner| same_provider_instance(owner, self.provider))
                    && expected.residency == ProviderResidency::Device
                    && expected.shape.len() == handle.shape().len()
                    && expected
                        .shape
                        .iter()
                        .zip(handle.shape())
                        .all(|(&expected, &actual)| u64::try_from(actual).ok() == Some(expected))
                    && matches_storage(expected.storage, handle)
                    && matches_layout(expected.layout, handle)
                    && matches_element(expected.element_type, handle)
                    && self
                        .one_output_requested_bytes
                        .is_none_or(|bytes| handle.physical().requested_bytes() == bytes)
            })
    }
}

fn matches_storage(expected: ProviderStorage, handle: &GpuTensorHandle) -> bool {
    matches!(
        (expected, runmat_accelerate_api::handle_storage(handle)),
        (ProviderStorage::DenseReal, GpuTensorStorage::Real)
            | (
                ProviderStorage::DenseComplexInterleaved,
                GpuTensorStorage::ComplexInterleaved
            )
    )
}

fn matches_layout(expected: ProviderLayout, handle: &GpuTensorHandle) -> bool {
    matches!(
        (expected, handle.view().layout()),
        (
            ProviderLayout::ColumnMajorContiguous,
            GpuTensorLayout::Contiguous
        ) | (ProviderLayout::Strided, GpuTensorLayout::Transpose(_))
    )
}

fn matches_element(expected: ProviderElementType, handle: &GpuTensorHandle) -> bool {
    use ProviderElementType::*;
    if expected == Logical {
        return runmat_accelerate_api::handle_is_logical(handle)
            && runmat_accelerate_api::handle_storage(handle) == GpuTensorStorage::Real;
    }
    if runmat_accelerate_api::handle_is_logical(handle) {
        return false;
    }
    if let Some(integer) = runmat_accelerate_api::handle_integer_type(handle) {
        return ProviderElementType::from(integer) == expected;
    }
    match expected {
        F32 | ComplexF32 => {
            runmat_accelerate_api::handle_precision(handle) == Some(ProviderPrecision::F32)
        }
        F64 | ComplexF64 => {
            runmat_accelerate_api::handle_precision(handle) == Some(ProviderPrecision::F64)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests;

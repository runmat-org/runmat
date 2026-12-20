//! Fresh and explicitly reused provider-output publication receipts.

use super::conditional_output_owner_valid;
use runmat_accelerate_api::{AccelProvider, GpuTensorHandle, ProviderFeasibilityQuery};

#[derive(Clone, Copy)]
pub(in crate::context::provider_operation) enum DirectProviderOutputContract {
    Fresh,
    ReusedInputs,
}

pub(in crate::context::provider_operation) enum DirectProviderPublication {
    NoOutput,
    Pending {
        outputs: usize,
        requested_bytes: u64,
    },
    ReusedPending {
        outputs: usize,
        already_live_bytes: u64,
    },
    Validated {
        outputs: usize,
        requested_bytes: u64,
    },
    ReusedValidated {
        outputs: usize,
        already_live_bytes: u64,
    },
    Rejected,
}

impl DirectProviderPublication {
    pub(in crate::context::provider_operation) fn from_query(
        query: &ProviderFeasibilityQuery,
        requested_bytes: Option<u64>,
        already_live_bytes: u64,
        contract: DirectProviderOutputContract,
    ) -> Option<Self> {
        match contract {
            DirectProviderOutputContract::Fresh => {
                Self::fresh(query.outputs.len(), requested_bytes)
            }
            DirectProviderOutputContract::ReusedInputs => (!query.outputs.is_empty()
                && query.inputs == query.outputs
                && requested_bytes == Some(0))
            .then_some(Self::ReusedPending {
                outputs: query.outputs.len(),
                already_live_bytes,
            }),
        }
    }

    fn fresh(outputs: usize, requested_bytes: Option<u64>) -> Option<Self> {
        if outputs == 0 {
            return Some(Self::NoOutput);
        }
        requested_bytes.map(|requested_bytes| Self::Pending {
            outputs,
            requested_bytes,
        })
    }

    pub(super) fn validate(
        &mut self,
        provider: &'static dyn AccelProvider,
        handles: &[&GpuTensorHandle],
    ) -> bool {
        let (outputs, requested_bytes) = match *self {
            Self::Pending {
                outputs,
                requested_bytes,
            }
            | Self::Validated {
                outputs,
                requested_bytes,
            } => (outputs, requested_bytes),
            Self::NoOutput
            | Self::ReusedPending { .. }
            | Self::ReusedValidated { .. }
            | Self::Rejected => {
                *self = Self::Rejected;
                return false;
            }
        };
        let actual_bytes = handles.iter().try_fold(0_u64, |total, handle| {
            conditional_output_owner_valid(provider, handle)
                .then(|| total.checked_add(handle.physical().requested_bytes()))
                .flatten()
        });
        if handles.len() == outputs && actual_bytes == Some(requested_bytes) {
            *self = Self::Validated {
                outputs,
                requested_bytes,
            };
            true
        } else {
            *self = Self::Rejected;
            false
        }
    }

    pub(super) fn validate_reused(
        &mut self,
        provider: &'static dyn AccelProvider,
        handles: &[&GpuTensorHandle],
        borrowed: &[&GpuTensorHandle],
    ) -> bool {
        let (outputs, already_live_bytes) = match *self {
            Self::ReusedPending {
                outputs,
                already_live_bytes,
            }
            | Self::ReusedValidated {
                outputs,
                already_live_bytes,
            } => (outputs, already_live_bytes),
            Self::NoOutput | Self::Pending { .. } | Self::Validated { .. } | Self::Rejected => {
                *self = Self::Rejected;
                return false;
            }
        };
        let actual_live_bytes = borrowed.iter().try_fold(0_u64, |total, input| {
            conditional_output_owner_valid(provider, input)
                .then(|| total.checked_add(input.physical().requested_bytes()))
                .flatten()
        });
        let exact_reuse = handles.iter().zip(borrowed).all(|(output, input)| {
            conditional_output_owner_valid(provider, output)
                && output == input
                && output.view_identity() == input.view_identity()
        });
        if handles.len() == outputs
            && borrowed.len() == outputs
            && exact_reuse
            && actual_live_bytes == Some(already_live_bytes)
        {
            *self = Self::ReusedValidated {
                outputs,
                already_live_bytes,
            };
            true
        } else {
            *self = Self::Rejected;
            false
        }
    }

    pub(super) fn can_publish(&self) -> bool {
        matches!(
            self,
            Self::NoOutput | Self::Validated { .. } | Self::ReusedValidated { .. }
        )
    }
}

#[cfg(test)]
mod tests;

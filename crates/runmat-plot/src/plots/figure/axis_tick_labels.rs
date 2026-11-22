//! One canonical manual label value, with optional exact retained backing.

use crate::core::plot_utils::PreparedTickLabels;
use runmat_execution::resource::ExactShared;
use runmat_value::{
    ExactHostAllocationClaim, ExactHostAllocationPermit, ExactHostNumericAllocationError,
};
use std::ops::Deref;

#[derive(Debug, Clone)]
pub struct AxisTickLabels(LabelBacking);

#[derive(Debug, Clone)]
enum LabelBacking {
    // Existing authoring and deserialization retain their ordinary behavior.
    Ordinary(Vec<String>),
    Prepared(ExactShared<RetainedLabels>),
}

#[derive(Debug)]
struct RetainedLabels {
    labels: PreparedTickLabels,
    // ExactShared frees the outer header, then labels drop, then the claim.
    _claim: Option<ExactHostAllocationClaim>,
}

impl AxisTickLabels {
    /// Retain prepared immutable storage without allocating or copying text.
    /// Ordinary authoring/import has no prepared receipt to hand off.
    pub fn retain_prepared(&self) -> Option<Self> {
        match &self.0 {
            LabelBacking::Ordinary(_) => None,
            LabelBacking::Prepared(labels) => Some(Self(LabelBacking::Prepared(labels.clone()))),
        }
    }

    /// Physical bytes including the shared owner, excluding the permit's
    /// separate exact-claim control allocation.
    pub fn prepared_backing_bytes(labels: &PreparedTickLabels) -> Option<usize> {
        labels
            .backing_bytes()?
            .checked_add(ExactShared::<RetainedLabels>::requested_bytes())
    }

    /// Take the already-owned payload without duplicating text. A managed
    /// caller supplies its exact retained permit before the header allocation.
    pub fn from_prepared(
        labels: PreparedTickLabels,
        permit: Option<&dyn ExactHostAllocationPermit>,
    ) -> Result<Self, ExactHostNumericAllocationError> {
        let bytes = Self::prepared_backing_bytes(&labels)
            .ok_or(ExactHostNumericAllocationError::LayoutOverflow)?;
        let claim = permit
            .map(|permit| permit.reserve_exact_claim(bytes))
            .transpose()?;
        ExactShared::try_new(RetainedLabels {
            labels,
            _claim: claim,
        })
        .map(|labels| Self(LabelBacking::Prepared(labels)))
        .map_err(|_| ExactHostNumericAllocationError::AllocationFailed)
    }

    pub(crate) fn retained_bytes(&self) -> Option<usize> {
        match &self.0 {
            LabelBacking::Ordinary(labels) => crate::plots::clone_budget::strings(labels),
            LabelBacking::Prepared(labels) => Self::prepared_backing_bytes(&labels.get().labels),
        }
    }

    pub(crate) fn into_serialized_vec(self) -> Vec<String> {
        match self.0 {
            LabelBacking::Ordinary(labels) => labels,
            // Serialization owns a separate copy; relinquishing the
            // original exact claim cannot expose the original allocation.
            LabelBacking::Prepared(labels) => labels.get().labels.labels().to_vec(),
        }
    }
}

impl From<Vec<String>> for AxisTickLabels {
    fn from(labels: Vec<String>) -> Self {
        Self(LabelBacking::Ordinary(labels))
    }
}

impl Deref for AxisTickLabels {
    type Target = [String];

    fn deref(&self) -> &Self::Target {
        match &self.0 {
            LabelBacking::Ordinary(labels) => labels,
            LabelBacking::Prepared(labels) => labels.get().labels.labels(),
        }
    }
}

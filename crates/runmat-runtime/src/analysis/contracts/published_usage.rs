//! Resource usage as a published study record holds it.
use runmat_analysis_fea::planning::resource::ResourceUsageEvidence;
use serde::{Deserialize, Serialize};

/// Reading [`ResourceUsageEvidence`] rebuilds every memory plan with this version's estimates.
/// A study of an earlier release was planned with the estimates of that release, so its plans can
/// differ or lack an entry. Such usage is shown as it was stored and never planned with; a
/// record of this version that holds it is refused.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum PublishedResourceUsage {
    Checked(Box<ResourceUsageEvidence>),
    Unchecked(serde_json::Value),
}

impl From<ResourceUsageEvidence> for PublishedResourceUsage {
    fn from(usage: ResourceUsageEvidence) -> Self {
        Self::Checked(Box::new(usage))
    }
}

//! Requested cumulative evaluation workspace through captured storage authority.
use super::{AssessmentEvaluationError as Error, ScalarEvidenceSource};

pub(super) struct Workspace {
    maximum: Option<u64>,
}
impl Workspace {
    pub(super) fn capture(source: &(impl ScalarEvidenceSource + ?Sized)) -> Result<Self, Error> {
        Ok(Self {
            maximum: source.workspace_limit()?,
        })
    }
    /// Bytes one run's evidence may occupy: the captured run allowance when the publication
    /// supplies one, otherwise the memory this process may use now, from the same authority.
    pub(super) fn run_artifact_bytes(&self) -> Result<u64, Error> {
        match self.maximum {
            Some(maximum) => Ok(maximum),
            None => crate::analysis::configuration::publication_staging_budget()
                .map_err(Error::InvalidEvidence),
        }
    }
    /// Whether the captured allowance holds `bytes` in total.
    pub(super) fn holds(&self, bytes: u64) -> bool {
        self.maximum.is_none_or(|maximum| bytes <= maximum)
    }
    pub(super) fn admit(&self, inventory: &impl serde::Serialize) -> Result<u64, Error> {
        let Some(maximum) = self.maximum else {
            return Ok(0);
        };
        let bytes = crate::analysis::storage::publication::resident(inventory, maximum).map_err(
            |error| match error {
                crate::analysis::storage::AnalysisPublicationError::ResourceLimit { .. } => {
                    Error::ResourceLimit
                }
                other => Error::InvalidEvidence(other.to_string()),
            },
        )?;
        if bytes > maximum {
            return Err(Error::ResourceLimit);
        }
        Ok(bytes)
    }
}

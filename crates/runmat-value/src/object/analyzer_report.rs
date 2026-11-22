//! Private source facts attached to a live analyzer report. They are not
//! properties and carry no filesystem permission.
use crate::ExactHostNumericAllocationError;
use runmat_execution::Digest;
use std::{
    mem::size_of,
    path::{Path, PathBuf},
    sync::Weak,
};

#[derive(Debug, PartialEq, Eq)]
pub struct AnalyzerSourceRevision {
    pub path: PathBuf,
    pub digest: Digest,
}

#[derive(Debug)]
pub struct AnalyzerReportEvidence {
    revisions: Vec<AnalyzerSourceRevision>,
    configuration_file: Option<PathBuf>,
    live_origin: Option<LiveAnalyzerOrigin>,
}

#[derive(Debug)]
struct LiveAnalyzerOrigin {
    session: Weak<()>,
    provider: Weak<dyn Send + Sync>,
}

impl PartialEq for AnalyzerReportEvidence {
    fn eq(&self, other: &Self) -> bool {
        self.revisions == other.revisions && self.configuration_file == other.configuration_file
    }
}

impl Eq for AnalyzerReportEvidence {}

impl AnalyzerReportEvidence {
    pub fn new(
        revisions: Vec<AnalyzerSourceRevision>,
        configuration_file: Option<PathBuf>,
    ) -> Self {
        Self {
            revisions,
            configuration_file,
            live_origin: None,
        }
    }

    /// Attach comparison-only provenance for a live analyzed source. The
    /// object gains no I/O authority, and persistence never retains this.
    pub fn with_live_origin(mut self, session: Weak<()>, provider: Weak<dyn Send + Sync>) -> Self {
        self.live_origin = Some(LiveAnalyzerOrigin { session, provider });
        self
    }

    pub fn live_provider_identity(&self, session: &Weak<()>) -> Option<&Weak<dyn Send + Sync>> {
        let origin = self.live_origin.as_ref()?;
        origin.session.ptr_eq(session).then_some(&origin.provider)
    }

    pub fn sources(&self) -> &[AnalyzerSourceRevision] {
        &self.revisions
    }

    pub fn configuration_file(&self) -> Option<&Path> {
        self.configuration_file.as_deref()
    }

    pub(super) fn retained_physical_bytes(&self) -> Result<usize, ExactHostNumericAllocationError> {
        let fail = ExactHostNumericAllocationError::LayoutOverflow;
        let descriptors = self
            .revisions
            .capacity()
            .checked_mul(size_of::<AnalyzerSourceRevision>())
            .ok_or(fail)?;
        let descriptors = descriptors
            .checked_add(
                self.configuration_file
                    .as_ref()
                    .map_or(0, PathBuf::capacity),
            )
            .ok_or(fail)?;
        self.revisions
            .iter()
            .try_fold(descriptors, |bytes, source| {
                bytes.checked_add(source.path.capacity()).ok_or(fail)
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ObjectInstance, ObjectPersistencePayloadKind};

    #[test]
    fn analyzer_revisions_stay_with_the_object_without_public_fields() {
        let path = PathBuf::from("/project/input.m");
        let digest = Digest::sha256(b"x = 1");
        let session = std::sync::Arc::new(());
        let other_session = std::sync::Arc::new(());
        let provider: std::sync::Arc<dyn Send + Sync> = std::sync::Arc::new(());
        let report = ObjectInstance::new("codeIssues").with_analyzer_report_evidence(
            AnalyzerReportEvidence::new(
                vec![AnalyzerSourceRevision {
                    path: path.clone(),
                    digest,
                }],
                Some("/project/rules.json".into()),
            )
            .with_live_origin(
                std::sync::Arc::downgrade(&session),
                std::sync::Arc::downgrade(&provider),
            ),
        );
        let copy = report.clone();
        let facts = report.analyzer_report_evidence().unwrap();
        assert!(std::ptr::eq(
            facts,
            copy.analyzer_report_evidence().unwrap()
        ));
        assert_eq!(facts.sources()[0], AnalyzerSourceRevision { path, digest });
        assert_eq!(
            facts.configuration_file(),
            Some(Path::new("/project/rules.json"))
        );
        let live = facts
            .live_provider_identity(&std::sync::Arc::downgrade(&session))
            .unwrap();
        assert!(live.ptr_eq(&std::sync::Arc::downgrade(&provider)));
        assert!(facts
            .live_provider_identity(&std::sync::Arc::downgrade(&other_session))
            .is_none());
        assert!(ObjectInstance::new("codeIssues")
            .analyzer_report_evidence()
            .is_none());
        assert_eq!(report.property_count(), 0);
        assert_eq!(
            report.persistence_payload_kind(),
            ObjectPersistencePayloadKind::AnalyzerReport
        );
    }
}

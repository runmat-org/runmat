use serde::{Deserialize, Serialize};

use crate::descriptor::SourceDescriptor;
use crate::lifecycle::ExecutionPhase;

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub identifier: String,
    pub message: String,
    pub severity: DiagnosticSeverity,
    pub phase: ExecutionPhase,
    pub source: Option<SourceDescriptor>,
    #[serde(default)]
    pub details: Vec<DiagnosticDetail>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverity {
    Information,
    Warning,
    Error,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DiagnosticDetail {
    pub label: String,
    pub value: String,
}

const FRAMEWORK_DIAGNOSTIC_DETAIL: &str = "FrameworkDiagnostic";
const LOG_EPOCH_MILLIS_DETAIL: &str = "ObservedEpochMillis";
pub const ADDITIONAL_FAILURE_DIAGNOSTIC: &str = "AdditionalFailureDiagnostic";
const EVALUATED_FAILURE_CALLBACK_PREFIX: &str = "__runmat_evaluated_failure_callback.";
const EVALUATED_FAILURE_ARTIFACT_PREFIX: &str = "__runmat_evaluated_failure_artifact.";
const LOCAL_ARTIFACT_RECEIPT: &str = "__runmat_local_diagnostic_artifact_receipt";
const ADDITIONAL_ARTIFACT_PREFIX: &str = "__runmat_additional_diagnostic_artifact.";

impl Diagnostic {
    /// Retain an opaque correlation key for local result projection. Its
    /// originating provider and local paths remain outside the event protocol.
    pub fn set_local_artifact_receipt(&mut self, receipt: String) {
        self.details.push(DiagnosticDetail {
            label: LOCAL_ARTIFACT_RECEIPT.into(),
            value: receipt,
        });
    }

    pub fn local_artifact_receipt(&self) -> Option<&str> {
        self.details
            .iter()
            .find(|detail| detail.label == LOCAL_ARTIFACT_RECEIPT)
            .map(|detail| detail.value.as_str())
    }

    pub fn has_local_artifact_receipts(&self) -> bool {
        self.details.iter().any(|detail| {
            detail.label == LOCAL_ARTIFACT_RECEIPT
                || detail.label.starts_with(ADDITIONAL_ARTIFACT_PREFIX)
                || detail.label.starts_with(EVALUATED_FAILURE_ARTIFACT_PREFIX)
        })
    }

    pub fn additional_visible_details(&self) -> impl Iterator<Item = &DiagnosticDetail> {
        self.details.iter().filter(|detail| {
            detail.label != LOCAL_ARTIFACT_RECEIPT
                && detail.label != ADDITIONAL_FAILURE_DIAGNOSTIC
                && !detail.label.starts_with(ADDITIONAL_ARTIFACT_PREFIX)
        })
    }

    /// Show comparison operands for failed checks at normal detail. Other
    /// properties remain available to verbose reports.
    pub fn report_details(&self, verbose: bool) -> impl Iterator<Item = &DiagnosticDetail> {
        self.additional_visible_details().filter(move |detail| {
            verbose
                || (self.severity == DiagnosticSeverity::Error
                    && matches!(detail.label.as_str(), "Actual" | "Expected" | "ActualSize"))
        })
    }

    pub fn append_failure_callback_result(
        &mut self,
        id: u64,
        text: String,
        receipt: Option<String>,
    ) {
        self.details.push(DiagnosticDetail {
            label: format!("{EVALUATED_FAILURE_CALLBACK_PREFIX}{id}"),
            value: text,
        });
        if let Some(receipt) = receipt {
            self.details.push(DiagnosticDetail {
                label: format!("{EVALUATED_FAILURE_ARTIFACT_PREFIX}{id}"),
                value: receipt,
            });
        }
    }

    /// Consume internal callback receipts before any diagnostic publication.
    pub fn take_failure_callback_results(
        &mut self,
    ) -> (
        std::collections::BTreeMap<u64, String>,
        std::collections::BTreeMap<u64, String>,
    ) {
        let mut results = std::collections::BTreeMap::new();
        let mut receipts = std::collections::BTreeMap::new();
        self.details.retain_mut(|detail| {
            let (id, owner) = if let Some(id) =
                detail.label.strip_prefix(EVALUATED_FAILURE_CALLBACK_PREFIX)
            {
                (id, &mut results)
            } else if let Some(id) = detail.label.strip_prefix(EVALUATED_FAILURE_ARTIFACT_PREFIX) {
                (id, &mut receipts)
            } else {
                return true;
            };
            if let Ok(id) = id.parse() {
                owner
                    .entry(id)
                    .or_insert_with(|| std::mem::take(&mut detail.value));
            }
            false
        });
        (results, receipts)
    }

    pub fn append_failure_diagnostic(&mut self, text: String, receipt: Option<&str>) {
        if let Some(receipt) = receipt {
            let index = self.failure_diagnostics().count();
            self.details.push(DiagnosticDetail {
                label: format!("{ADDITIONAL_ARTIFACT_PREFIX}{index}"),
                value: receipt.into(),
            });
        }
        self.details.push(DiagnosticDetail {
            label: ADDITIONAL_FAILURE_DIAGNOSTIC.into(),
            value: text,
        });
    }

    pub fn additional_artifact_receipt(&self, index: usize) -> Option<&str> {
        self.details.iter().find_map(|detail| {
            (detail
                .label
                .strip_prefix(ADDITIONAL_ARTIFACT_PREFIX)?
                .parse::<usize>()
                .ok()?
                == index)
                .then_some(detail.value.as_str())
        })
    }

    pub fn failure_diagnostics(&self) -> impl Iterator<Item = &str> {
        self.details
            .iter()
            .filter(|detail| detail.label == ADDITIONAL_FAILURE_DIAGNOSTIC)
            .map(|detail| detail.value.as_str())
    }

    /// Preserve the original failure message for existing consumers while
    /// retaining the underlying framework explanation for language records.
    pub fn set_qualification_messages(&mut self, framework: String, user: Option<String>) {
        match user {
            Some(message) => {
                self.message = message;
                self.details.push(DiagnosticDetail {
                    label: FRAMEWORK_DIAGNOSTIC_DETAIL.into(),
                    value: framework,
                });
            }
            None => self.message = framework,
        }
    }

    /// The pair contains the framework explanation and optional user text.
    /// Workers that omit the distinction still supply one framework report.
    pub fn qualification_messages(&self) -> (&str, Option<&str>) {
        self.details
            .iter()
            .find(|detail| detail.label == FRAMEWORK_DIAGNOSTIC_DETAIL)
            .map_or((self.message.as_str(), None), |detail| {
                (detail.value.as_str(), Some(self.message.as_str()))
            })
    }

    pub fn set_log_epoch_millis(&mut self, epoch_millis: u64) {
        self.details.push(DiagnosticDetail {
            label: LOG_EPOCH_MILLIS_DETAIL.into(),
            value: epoch_millis.to_string(),
        });
    }

    pub fn log_epoch_millis(&self) -> Option<u64> {
        self.details
            .iter()
            .find(|detail| detail.label == LOG_EPOCH_MILLIS_DETAIL)?
            .value
            .parse()
            .ok()
    }
}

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
const LOCAL_ARTIFACT_RECEIPT: &str = "__runmat_local_diagnostic_artifact_receipt";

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

    pub fn additional_visible_details(&self) -> impl Iterator<Item = &DiagnosticDetail> {
        self.details.iter().filter(|detail| {
            detail.label != LOCAL_ARTIFACT_RECEIPT && detail.label != ADDITIONAL_FAILURE_DIAGNOSTIC
        })
    }

    pub fn append_failure_callback_text(&mut self, id: u64, text: String) {
        self.details.push(DiagnosticDetail {
            label: format!("{EVALUATED_FAILURE_CALLBACK_PREFIX}{id}"),
            value: text,
        });
    }

    /// Consume internal callback receipts before any diagnostic publication.
    pub fn take_failure_callback_text(&mut self) -> std::collections::BTreeMap<u64, String> {
        let mut results = std::collections::BTreeMap::new();
        self.details.retain_mut(|detail| {
            if let Some(id) = detail.label.strip_prefix(EVALUATED_FAILURE_CALLBACK_PREFIX) {
                if let Ok(id) = id.parse() {
                    results
                        .entry(id)
                        .or_insert_with(|| std::mem::take(&mut detail.value));
                }
                false
            } else {
                true
            }
        });
        results
    }

    pub fn append_failure_diagnostic(&mut self, text: String) {
        self.details.push(DiagnosticDetail {
            label: ADDITIONAL_FAILURE_DIAGNOSTIC.into(),
            value: text,
        });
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

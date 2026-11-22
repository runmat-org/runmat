use serde::{Deserialize, Serialize};

use crate::descriptor::ProcedureDescriptor;
use crate::lifecycle::{FixtureScopeKey, QualificationKind};
use crate::result::{Artifact, Diagnostic};

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum TestCommand {
    AddTeardown {
        scope: FixtureScopeKey,
        procedure: ProcedureDescriptor,
    },
    Qualify {
        qualification: QualificationKind,
        diagnostic: Diagnostic,
    },
    RecordDiagnostic {
        diagnostic: Diagnostic,
    },
    RegisterFailureText {
        messages: Vec<String>,
        include_assumptions: bool,
    },
    RegisterFailureCallback {
        id: u64,
        include_assumptions: bool,
    },
    UncaughtFailureCallbacks {
        results: Vec<(u64, String)>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        artifact_receipts: Vec<(u64, String)>,
    },
    AttachArtifact {
        artifact: Artifact,
    },
}

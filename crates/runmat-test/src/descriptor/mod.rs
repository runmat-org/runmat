mod fixture;
mod parameter;
mod procedure;
mod requirement;
mod selector;
mod source;

pub use fixture::{FixtureDescriptor, FixtureScope, SharedFixtureDeclaration};
pub use parameter::ParameterDescriptor;
pub use procedure::{ProcedureDescriptor, ProcedureKind};
pub use requirement::{ResourceRequirement, TestCapability, TestRequirements};
pub use selector::TestSelector;
pub use source::{SourceDescriptor, SourceSpan};

use serde::{Deserialize, Serialize};

use crate::identity::{FixtureGroupId, SuiteId, TestId, TestIdentityInput};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TestDescriptor {
    pub id: TestId,
    pub suite_id: SuiteId,
    pub fixture_group_id: FixtureGroupId,
    pub display_name: String,
    pub procedure: ProcedureDescriptor,
    #[serde(default)]
    pub parameters: Vec<ParameterDescriptor>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub requirements: TestRequirements,
}

impl TestDescriptor {
    /// The method, local function or script section without source or
    /// parameter decoration, as exposed by TestSuite.ProcedureName.
    pub fn procedure_name(&self) -> &str {
        match self.procedure.kind {
            ProcedureKind::Function | ProcedureKind::Method => {
                if let Some((_, item)) = self.procedure.semantic_path.rsplit_once("::") {
                    return item.rsplit('/').next().unwrap_or(item);
                }
            }
            _ => {}
        }
        let display = self.procedure.display_name.as_str();
        display.split_once('/').map_or(display, |(_, name)| name)
    }

    /// Identifies the exact source, semantic entry and parameter selection
    /// when the language combines TestSuites discovered in separate snapshots.
    /// This is a rediscovery key, not a portable plan or execution authority.
    pub fn local_suite_selection(&self) -> TestId {
        let parameters = self
            .parameters
            .iter()
            .map(|parameter| parameter.id.as_str())
            .collect::<Vec<_>>()
            .join(",");
        TestId::derive(&TestIdentityInput {
            owner_identity: &self.procedure.source.owner_identity,
            relative_source_identity: &self.procedure.source.relative_path,
            semantic_scheme: "runmat-local-suite-selection-v1",
            semantic_item_path: &self.procedure.semantic_path,
            parameter_identity: &parameters,
            fixture_identity: &self.display_name,
        })
    }
}

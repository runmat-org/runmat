use serde::{Deserialize, Serialize};

use crate::identity::{FixtureGroupId, FixtureId};

use super::{ProcedureDescriptor, SourceDescriptor};

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FixtureDescriptor {
    pub id: FixtureId,
    pub group_id: FixtureGroupId,
    pub display_name: String,
    pub scope: FixtureScope,
    pub setup: Option<ProcedureDescriptor>,
    pub teardown: Option<ProcedureDescriptor>,
    #[serde(default)]
    pub dependencies: Vec<FixtureId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_declaration: Option<SharedFixtureDeclaration>,
}

/// Discovery metadata for a member of a class-declared SharedTestFixtures
/// expression. A matching request supplies neither a handle nor permission
/// to skip setup or teardown.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SharedFixtureDeclaration {
    pub request: FixtureId,
    pub source: SourceDescriptor,
    pub member_ordinal: usize,
    pub normalized_identity: String,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FixtureScope {
    Run,
    Suite,
    Class,
    Test,
}

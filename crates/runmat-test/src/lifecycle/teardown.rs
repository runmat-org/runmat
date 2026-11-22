use serde::{Deserialize, Serialize};

use crate::descriptor::{FixtureScope, ProcedureDescriptor};

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub struct FixtureScopeKey {
    pub scope: FixtureScope,
    pub identity: String,
}

impl FixtureScopeKey {
    pub fn admits_failure_diagnostic_from(&self, registered: &Self) -> bool {
        // Test setup, body and teardown share an attempt despite different
        // fixture and case IDs. Shared scopes cannot cross sibling fixtures.
        self == registered
            || (self.scope == FixtureScope::Test && registered.scope == FixtureScope::Test)
            || registered.scope < self.scope
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct LifecycleStep {
    pub scope: FixtureScopeKey,
    pub procedure: ProcedureDescriptor,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RegisteredTeardown {
    pub scope: FixtureScopeKey,
    pub procedure: ProcedureDescriptor,
    pub registration_order: u64,
}

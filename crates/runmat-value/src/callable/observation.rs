//! Immutable observation facts on the canonical definition owner, not authority.
use crate::{ExactHostAllocationClaim, Utf8Text};
use runmat_types::FunctionSourceRole;

#[derive(Debug)]
pub struct FunctionObservationMetadata {
    display_name: Utf8Text,
    qualified_binding_name: Option<Utf8Text>,
    local_name: Option<Utf8Text>,
    source_role: FunctionSourceRole,
    // ExactShared frees its block before this payload retires the claim.
    _claim: Option<ExactHostAllocationClaim>,
}
impl FunctionObservationMetadata {
    pub fn new(
        display_name: Utf8Text,
        qualified_binding_name: Option<Utf8Text>,
        local_name: Option<Utf8Text>,
        source_role: FunctionSourceRole,
        claim: Option<ExactHostAllocationClaim>,
    ) -> Self {
        Self {
            display_name,
            qualified_binding_name,
            local_name,
            source_role,
            _claim: claim,
        }
    }
    pub fn display_name(&self) -> &str {
        self.display_name.as_str()
    }
    pub fn qualified_binding_name(&self) -> Option<&str> {
        self.qualified_binding_name
            .as_ref()
            .map(|name| name.as_str())
    }
    pub fn local_name(&self) -> Option<&str> {
        self.local_name.as_ref().map(|name| name.as_str())
    }
    pub fn source_role(&self) -> FunctionSourceRole {
        self.source_role
    }
    pub fn matches(
        &self,
        display_name: &str,
        qualified_binding_name: Option<&str>,
        local_name: Option<&str>,
        source_role: FunctionSourceRole,
    ) -> bool {
        self.display_name() == display_name
            && self.qualified_binding_name() == qualified_binding_name
            && self.local_name() == local_name
            && self.source_role == source_role
    }
}

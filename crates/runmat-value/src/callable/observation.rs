//! Immutable observation facts on the canonical definition owner, not authority.
use crate::{ExactHostAllocationClaim, Utf8Text};
use runmat_types::FunctionSourceRole;

#[derive(Debug)]
pub struct FunctionObservationClassOwner {
    declaring_class: Utf8Text,
    method: Utf8Text,
    is_static: bool,
    role: runmat_types::ClassMethodRole,
}
impl FunctionObservationClassOwner {
    pub fn new(
        declaring_class: Utf8Text,
        method: Utf8Text,
        is_static: bool,
        role: runmat_types::ClassMethodRole,
    ) -> Self {
        Self {
            declaring_class,
            method,
            is_static,
            role,
        }
    }
    pub fn declaring_class(&self) -> &str {
        self.declaring_class.as_str()
    }
    pub fn method(&self) -> &str {
        self.method.as_str()
    }
    pub fn is_static(&self) -> bool {
        self.is_static
    }
    pub fn role(&self) -> runmat_types::ClassMethodRole {
        self.role
    }
    pub fn matches(&self, owner: &runmat_types::ClassMethodOwner) -> bool {
        self.declaring_class() == owner.declaring_class.display_name()
            && self.method() == owner.method.display_name()
            && self.is_static == owner.is_static
            && self.role == owner.role
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FunctionObservationNameOwnerKind {
    LexicalParent,
    SourcePrimary,
    /// The containing script's admitted source, not a callable parent.
    SourceScript,
}
#[derive(Debug)]
pub struct FunctionObservationNameOwner {
    display_name: Utf8Text,
    source_role: FunctionSourceRole,
    origin: runmat_execution::FunctionBindingOrigin,
    kind: FunctionObservationNameOwnerKind,
}
impl FunctionObservationNameOwner {
    pub fn new(
        display_name: Utf8Text,
        source_role: FunctionSourceRole,
        origin: runmat_execution::FunctionBindingOrigin,
        kind: FunctionObservationNameOwnerKind,
    ) -> Self {
        Self {
            display_name,
            source_role,
            origin,
            kind,
        }
    }
    pub fn display_name(&self) -> &str {
        self.display_name.as_str()
    }
    pub fn source_role(&self) -> FunctionSourceRole {
        self.source_role
    }
    pub fn origin(&self) -> runmat_execution::FunctionBindingOrigin {
        self.origin
    }
    pub fn kind(&self) -> FunctionObservationNameOwnerKind {
        self.kind
    }
}

#[derive(Debug)]
pub struct FunctionObservationMetadata {
    display_name: Utf8Text,
    qualified_binding_name: Option<Utf8Text>,
    local_name: Option<Utf8Text>,
    source_role: FunctionSourceRole,
    class_owner: Option<FunctionObservationClassOwner>,
    name_owner: Option<FunctionObservationNameOwner>,
    // ExactShared frees its block before this payload retires the claim.
    _claim: Option<ExactHostAllocationClaim>,
}
impl FunctionObservationMetadata {
    pub fn new(
        display_name: Utf8Text,
        qualified_binding_name: Option<Utf8Text>,
        local_name: Option<Utf8Text>,
        source_role: FunctionSourceRole,
        class_owner: Option<FunctionObservationClassOwner>,
        name_owner: Option<FunctionObservationNameOwner>,
        claim: Option<ExactHostAllocationClaim>,
    ) -> Self {
        Self {
            display_name,
            qualified_binding_name,
            local_name,
            source_role,
            class_owner,
            name_owner,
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
    pub fn class_owner(&self) -> Option<&FunctionObservationClassOwner> {
        self.class_owner.as_ref()
    }
    pub fn name_owner(&self) -> Option<&FunctionObservationNameOwner> {
        self.name_owner.as_ref()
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

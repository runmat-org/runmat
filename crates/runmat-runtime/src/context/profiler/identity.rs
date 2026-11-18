//! One observation identity domain for retained function and script products.
use super::*;
use std::sync::Arc;

/// The same borrowed source view serves retained function and script products.
pub type ProfilerDefinitionSource<'a> = ProfilerScriptSource<'a>;

#[derive(Clone)]
pub(super) enum DefinitionIdentity {
    Function(runmat_value::FunctionDefinitionLease),
    Script(ProfilerScriptDefinition),
}
/// A borrowed observation target, never a callable or name-based resolver.
#[derive(Clone, Copy)]
pub enum ProfilerDefinitionTarget<'a> {
    Function(&'a Arc<runmat_value::FunctionDefinitionOwner>),
    Script(&'a ProfilerScriptDefinition),
}
impl<'a> From<&'a Arc<runmat_value::FunctionDefinitionOwner>> for ProfilerDefinitionTarget<'a> {
    fn from(value: &'a Arc<runmat_value::FunctionDefinitionOwner>) -> Self {
        Self::Function(value)
    }
}
impl<'a> From<&'a ProfilerScriptDefinition> for ProfilerDefinitionTarget<'a> {
    fn from(value: &'a ProfilerScriptDefinition) -> Self {
        Self::Script(value)
    }
}
impl DefinitionIdentity {
    pub(super) fn matches(&self, target: ProfilerDefinitionTarget<'_>) -> bool {
        match (self, target) {
            (Self::Function(lease), ProfilerDefinitionTarget::Function(owner)) => {
                lease.matches(owner)
            }
            (Self::Script(lease), ProfilerDefinitionTarget::Script(owner)) => {
                lease.same_definition(owner)
            }
            _ => false,
        }
    }
    pub(super) fn same_definition(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Function(left), Self::Function(right)) => left == right,
            (Self::Script(left), Self::Script(right)) => left.same_definition(right),
            _ => false,
        }
    }
}
impl SemanticIdentity {
    pub(super) fn source_facts(&self) -> Option<ProfilerScriptSource<'_>> {
        match &self._definition {
            DefinitionIdentity::Script(definition) => definition.source_info(),
            DefinitionIdentity::Function(_) => self
                .source
                .as_ref()
                .and_then(|(owner, reference)| {
                    owner
                        .source_ordinal_for(*reference)
                        .and_then(|ordinal| owner.issued_source_info_for(ordinal))
                })
                .map(ProfilerScriptSource::from_info),
        }
    }
    pub(super) fn source_reference(&self) -> Option<crate::source_context::RuntimeSourceRef> {
        match &self._definition {
            DefinitionIdentity::Script(definition) => definition.source_ref(),
            DefinitionIdentity::Function(_) => {
                self.source.as_ref().map(|(_, reference)| *reference)
            }
        }
    }
}

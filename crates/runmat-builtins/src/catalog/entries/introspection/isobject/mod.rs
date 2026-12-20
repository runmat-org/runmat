use crate::*;
mod contract;
mod documentation;
mod inference;
#[cfg(test)]
mod tests;
pub use contract::*;

pub const ISOBJECT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "isobject" },
    category: "introspection",
    documentation: documentation::DOCUMENTATION,
    descriptor: &ISOBJECT_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::DeterministicReadOnly,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Optional,
        residency: BuiltinResidencyPolicy::Host,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::InspectHandles,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: Some(&ISOBJECT_INTEGER_AUDIT),
    suppress_auto_output: false,
};
pub const ISENUM_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
 identity:BuiltinCatalogIdentity{
 name:"isenum"},
 descriptor:&ISENUM_DESCRIPTOR,
 integer_audit:Some(&BuiltinIntegerAuditDescriptor{
 kind:BuiltinIntegerAuditKind::NotApplicable, canonical_builtin:None,
 notes:"Integer inputs are not enumeration objects."}),
 documentation:BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,
 title:Some("isenum"),
 slug:Some("isenum"),
 summary:"Determine whether a value belongs to an enumeration class.",
 description:"`isenum(A)` returns a scalar logical. An empty array of a declared enumeration class returns true. A heterogeneous array returns false.",
 keywords:&["enumeration","classdef"],
 related:&["isobject","isa"],
 sections:&[BuiltinDocumentationSection{
 heading:"Enumeration members",
 paragraphs:&["For an enumeration class with a numeric superclass, the member retains its class. Converting the member to a number produces a numeric value for which `isenum` returns false."]}],
 examples:&[BuiltinExample{
 id:"enum-number",
 title:"Check a plain integer",
 program:"tf = isenum(int32(1));",
 display_output:None,
 compatibility:BuiltinExampleCompatibility::Matlab,
 harness:BuiltinExampleHarness::Native,
 fixture:BuiltinExampleFixture::None,
 requirements:BuiltinExampleRequirements::NONE,
 verification:BuiltinExampleVerification::Assertions{
 source:"assert(isequal(tf,
 false));"}}],
 evidence:BuiltinDocumentationEvidence{
 implementation:documentation::DOCUMENTATION.evidence.implementation,
 verification:&[BuiltinEvidenceReference{
 kind:BuiltinEvidenceKind::UnitTest,
 label:"Enumeration member and array predicates",
 location:"runmat_core::tests::execute_path_request_supports_enumeration_member_static_access"}],
 notes:&[]
 },
 status:Some(BuiltinDocumentationStatus::Partial),
 ..BuiltinDocumentation::EMPTY
 },
 ..ISOBJECT_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] =
    &[&ISOBJECT_CATALOG_ENTRY, &ISENUM_CATALOG_ENTRY];

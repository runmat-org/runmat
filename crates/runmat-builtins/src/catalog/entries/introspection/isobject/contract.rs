use crate::*;
pub const ISOBJECT_INTEGER_AUDIT: BuiltinIntegerAuditDescriptor = BuiltinIntegerAuditDescriptor { kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None, notes: "Host and automatically resident integers return false; explicitly constructed gpuArray values are wrapper objects and return true without payload access." };

crate::define_metadata_predicate_entry!(
    ISOBJECT_CATALOG_ENTRY,
    descriptor: ISOBJECT_DESCRIPTOR,
    internal_error: ISOBJECT_ERROR_INTERNAL,
    output_error: ISOBJECT_ERROR_TOO_MANY_OUTPUTS,
    name: "isobject",
    upper: "ISOBJECT",
    predicate: crate::MetadataPredicate::Object,
    documentation: super::documentation::DOCUMENTATION,
    input_description: "Value to inspect without converting its contents.",
    output_description: "Scalar logical type-query result.",
    distributed: crate::BuiltinDistributedPolicy::InspectHandles,
    integer_capabilities: &[],
    integer_audit: Some(&ISOBJECT_INTEGER_AUDIT)
);

mod isenum {
    use crate::*;

    const DOC: BuiltinDocumentation = BuiltinDocumentation{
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
        implementation:super::super::documentation::DOCUMENTATION.evidence.implementation,
        verification:&[BuiltinEvidenceReference{
        kind:BuiltinEvidenceKind::UnitTest,
        label:"Enumeration member and array predicates",
        location:"runmat_core::tests::execute_path_request_supports_enumeration_member_static_access"}],
        notes:&[]
     },
        status:Some(BuiltinDocumentationStatus::Partial),
     ..BuiltinDocumentation::EMPTY
     };
    crate::define_metadata_predicate_entry!(
        CATALOG_ENTRY,
        descriptor: ISENUM_DESCRIPTOR,
        internal_error: ISENUM_ERROR_INTERNAL,
        output_error: ISENUM_ERROR_TOO_MANY_OUTPUTS,
        name: "isenum",
        upper: "ISENUM",
        predicate: crate::MetadataPredicate::Enumeration,
        documentation: DOC,
        input_description: "Value to inspect without converting its contents.",
        output_description: "Scalar logical type-query result.",
        distributed: crate::BuiltinDistributedPolicy::InspectHandles,
        integer_capabilities: &[],
        integer_audit: Some(&BuiltinIntegerAuditDescriptor{kind:BuiltinIntegerAuditKind::NotApplicable,canonical_builtin:None,notes:"Integer inputs are not enumeration objects."})
    );
}
pub use self::isenum::{
    CATALOG_ENTRY as ISENUM_CATALOG_ENTRY, ISENUM_DESCRIPTOR, ISENUM_ERROR_INTERNAL,
    ISENUM_ERROR_TOO_MANY_OUTPUTS,
};

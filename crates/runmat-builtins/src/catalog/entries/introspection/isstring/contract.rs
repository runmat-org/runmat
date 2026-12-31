use crate::*;
pub const ISSTRING_INTEGER_AUDIT: BuiltinIntegerAuditDescriptor = BuiltinIntegerAuditDescriptor { kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None, notes: "Integer host and resident values return false from class metadata without payload or provider access." };

crate::define_metadata_predicate_entry!(
    entry: ISSTRING_CATALOG_ENTRY,
    descriptor: ISSTRING_DESCRIPTOR,
    internal_error: ISSTRING_ERROR_INTERNAL,
    output_error: ISSTRING_ERROR_TOO_MANY_OUTPUTS,
    name: "isstring",
    upper: "ISSTRING",
    predicate: crate::MetadataPredicate::String,
    documentation: super::documentation::DOCUMENTATION,
    input_description: "Value to inspect without converting its contents.",
    output_description: "Scalar logical type-query result.",
    distributed: crate::BuiltinDistributedPolicy::InspectHandles,
    integer_capabilities: &[],
    integer_audit: Some(&ISSTRING_INTEGER_AUDIT)
);

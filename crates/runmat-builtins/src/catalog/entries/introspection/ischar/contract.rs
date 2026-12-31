use crate::*;
pub const ISCHAR_INTEGER_AUDIT: BuiltinIntegerAuditDescriptor = BuiltinIntegerAuditDescriptor { kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None, notes: "Integer host and resident values return false from class metadata without payload or provider access." };

crate::define_metadata_predicate_entry!(
    ISCHAR_CATALOG_ENTRY,
    descriptor: ISCHAR_DESCRIPTOR,
    internal_error: ISCHAR_ERROR_INTERNAL,
    output_error: ISCHAR_ERROR_TOO_MANY_OUTPUTS,
    name: "ischar",
    upper: "ISCHAR",
    predicate: crate::MetadataPredicate::Character,
    documentation: super::documentation::DOCUMENTATION,
    input_description: "Value to inspect without converting its contents.",
    output_description: "Scalar logical type-query result.",
    distributed: crate::BuiltinDistributedPolicy::InspectHandles,
    integer_capabilities: &[],
    integer_audit: Some(&ISCHAR_INTEGER_AUDIT)
);

mod isfloat {
    use crate::*;

    const DOC: BuiltinDocumentation = BuiltinDocumentation {
        title: Some("isfloat"),
        slug: Some("isfloat"),
        summary: "Test whether an array has a floating-point type.",
        description: "Test whether an array has a floating-point type.",
        sections: &[BuiltinDocumentationSection {
            heading: "Usage",
            paragraphs: &["Test whether an array has a floating-point type."],
        }],
        keywords: &["isfloat"],
        related: &["ischar"],
        links: &[],
        faqs: &[],
        examples: &[BuiltinExample {
            id: "example",
            title: "Test whether an array has a floating-point type.",
            program: "tf = isfloat(single(2));",
            display_output: None,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(tf && ~isfloat(int32(2)));",
            },
            ..super::super::documentation::DOCUMENTATION.examples[0]
        }],
        ..super::super::documentation::DOCUMENTATION
    };
    crate::define_metadata_predicate_entry!(
        CATALOG_ENTRY,
        descriptor: ISFLOAT_DESCRIPTOR,
        internal_error: ISFLOAT_ERROR_INTERNAL,
        output_error: ISFLOAT_ERROR_TOO_MANY_OUTPUTS,
        name: "isfloat",
        upper: "ISFLOAT",
        predicate: crate::MetadataPredicate::Float,
        documentation: DOC,
        input_description: "Value to inspect without converting its contents.",
        output_description: "Scalar logical type-query result.",
        distributed: crate::BuiltinDistributedPolicy::InspectHandles,
        integer_capabilities: &[],
        integer_audit: Some(&super::ISCHAR_INTEGER_AUDIT)
    );
}
pub use self::isfloat::{
    CATALOG_ENTRY as ISFLOAT_CATALOG_ENTRY, ISFLOAT_DESCRIPTOR, ISFLOAT_ERROR_INTERNAL,
    ISFLOAT_ERROR_TOO_MANY_OUTPUTS,
};

mod isinteger {
    use crate::*;
    const INTEGER_INPUTS: [crate::BuiltinIntegerInputCapability; 1] =
        [crate::BuiltinIntegerInputCapability {
            name: "A",
            classes: &crate::ALL_INTEGER_CLASSES,
            availability: crate::BuiltinIntegerInputAvailability::Documented,
            scalar_double: crate::BuiltinIntegerScalarDoubleRule::NotApplicable,
            notes: "Every signed and unsigned fixed-width integer class is an integer type.",
        }];
    const INTEGER_CAPABILITIES: [crate::BuiltinIntegerCapabilityDescriptor; 1] =
    [crate::BuiltinIntegerCapabilityDescriptor {
        form: "tf = isinteger(integer_A)",
        inputs: &INTEGER_INPUTS,
        computation_domain: crate::BuiltinIntegerComputationDomain::Structural,
        output_class: crate::BuiltinIntegerOutputClassRule::Logical,
        overflow: crate::BuiltinIntegerOverflowRule::NotApplicable,
        backend: crate::BuiltinIntegerBackendRule::HostAndGpu,
        overload: crate::BuiltinIntegerOverloadKind::FunctionSpecific,
        notes: "Returns one logical scalar from authoritative host storage or coherent resident class metadata without reading payload values.",
    }];

    const DOC: BuiltinDocumentation = BuiltinDocumentation {
        title: Some("isinteger"),
        slug: Some("isinteger"),
        summary: "Test whether an array has an integer type.",
        description: "Test whether an array has an integer type.",
        sections: &[BuiltinDocumentationSection {
            heading: "Usage",
            paragraphs: &["Test whether an array has an integer type."],
        }],
        keywords: &["isinteger"],
        related: &["ischar"],
        links: &[],
        faqs: &[],
        examples: &[BuiltinExample {
            id: "example",
            title: "Test whether an array has an integer type.",
            program: "tf = isinteger(int32(2));",
            display_output: None,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(tf && ~isinteger(single(2)) && ~isinteger(2) && ~isinteger(true));",
            },
            ..super::super::documentation::DOCUMENTATION.examples[0]
        }],
        ..super::super::documentation::DOCUMENTATION
    };
    crate::define_metadata_predicate_entry!(
        CATALOG_ENTRY,
        descriptor: ISINTEGER_DESCRIPTOR,
        internal_error: ISINTEGER_ERROR_INTERNAL,
        output_error: ISINTEGER_ERROR_TOO_MANY_OUTPUTS,
        name: "isinteger",
        upper: "ISINTEGER",
        predicate: crate::MetadataPredicate::Integer,
        documentation: DOC,
        input_description: "Value to inspect without converting its contents.",
        output_description: "Scalar logical type-query result.",
        distributed: crate::BuiltinDistributedPolicy::InspectHandles,
        integer_capabilities: &INTEGER_CAPABILITIES,
        integer_audit: None
    );
}
pub use self::isinteger::{
    CATALOG_ENTRY as ISINTEGER_CATALOG_ENTRY, ISINTEGER_DESCRIPTOR, ISINTEGER_ERROR_INTERNAL,
    ISINTEGER_ERROR_TOO_MANY_OUTPUTS,
};

use crate::fea_contract::quantity_entry::{QuantityForm, QuantityInput, UnitConversion};
use crate::fea_contract::{
    catalog_entry::{self, ConstructorDocumentationDefinition, ConstructorEntryDefinition},
    identities,
    quantity_entry::{
        quantity_descriptor, QUANTITY_INPUTS, QUANTITY_INTEGER_CAPABILITIES, QUANTITY_OUTPUTS,
    },
};
use crate::*;

const ROTATION_DEGREES_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "value = fea.Rotation.degrees(value)",
    inputs: &QUANTITY_INPUTS,
    outputs: &QUANTITY_OUTPUTS,
}];
pub const ROTATION_DEGREES_DESCRIPTOR: BuiltinDescriptor =
    quantity_descriptor(&ROTATION_DEGREES_SIGNATURES);
const ROTATION_DEGREES_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "rotation-degrees",
    title: "A 90 degree rotation",
    program: "value = fea.Rotation.degrees(90);",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isa(value, 'fea.Rotation'));\nassert(abs(value.radians - 1.5707963267948966) <= 1e-12);",
    },
}];
pub(super) const ENTRY: BuiltinCatalogEntry = QuantityForm {
    class: identities::FEA_ROTATION_CLASS,
    input: QuantityInput::Scalar("radians"),
    unit: UnitConversion::Degrees,
}
.attach(catalog_entry::entry(ConstructorEntryDefinition {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    name: "fea.Rotation.degrees",
    documentation: catalog_entry::documentation(ConstructorDocumentationDefinition {
        title: "fea.Rotation.degrees",
        summary: "Create a typed Rotation value from degrees.",
        description: "`value = fea.Rotation.degrees(x)` returns a `fea.Rotation` holding a rotation angle, with `x` given in degrees and stored in radians (rad).",
        keywords: &[
                "fea",
                "quantity",
                "units",
                "Rotation",
                "degrees",
            ],
        related: &[
                "fea.Rotation.radians",
                "fea.StructuralDofValue.rotation",
                "fea.PeriodicTransform.rotation",
            ],
        sections: &[
        BuiltinDocumentationSection { heading: "Behavior", paragraphs: &[
                "The argument is a rotation angle in degrees. It is converted to radians (rad) by multiplying by pi/180, and the result is an immutable `fea.Rotation` whose `radians` property holds the canonical value in radians (rad).",
                "The input must be a finite real numeric scalar; integer classes are accepted and converted once to double precision. Logical, complex, text, non-scalar, and accelerator-resident values are rejected. Any finite real value is accepted, including negative values.",
            ] },
        BuiltinDocumentationSection { heading: "Use in a study", paragraphs: &[
                "Pass the value to constructors that take a rotation angle, such as `fea.StructuralDofValue.rotation`, `fea.PeriodicTransform.rotation`. Constructors check the value's class, so a quantity of the wrong dimension is rejected rather than silently reinterpreted.",
            ] },
        BuiltinDocumentationSection { heading: "Errors", paragraphs: &[
                "`RunMat:fea:InvalidInput` reports a missing, non-numeric, non-finite, non-scalar, or out-of-range value.",
            ] },
        ],
        examples: ROTATION_DEGREES_EXAMPLES,
        faqs: super::FAQS,
        links: super::LINKS,
        implementation: super::IMPLEMENTATION,
        verification: super::VERIFICATION,
        notes: &[],
    }),
    descriptor: &ROTATION_DEGREES_DESCRIPTOR,
    inference: crate::fea_contract::quantity_entry::infer,
    integer_capabilities: &QUANTITY_INTEGER_CAPABILITIES,
    integer_audit: None,
    filesystem_read: false,
    distributed: BuiltinDistributedPolicy::Unsupported,
}));

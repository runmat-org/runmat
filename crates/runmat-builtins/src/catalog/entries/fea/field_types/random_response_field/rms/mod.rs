use crate::fea_contract::{
    catalog_entry::{self, ConstructorDocumentationDefinition, ConstructorEntryDefinition},
    selector_entry::{self, LINEAR_QUANTITY_INPUT, SELECTOR_OUTPUT},
};
use crate::*;

const RMS_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "field = fea.RandomResponseField.rms(quantity)",
    inputs: &LINEAR_QUANTITY_INPUT,
    outputs: &SELECTOR_OUTPUT,
}];
pub const RMS_DESCRIPTOR: BuiltinDescriptor = selector_entry::selector_descriptor(&RMS_SIGNATURES);
const RMS_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "rms-stress",
    title: "Select the RMS of a structural quantity",
    program: "selector = fea.RandomResponseField.rms(fea.StructuralField.stress());",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isa(selector, 'fea.RandomResponseField'));",
    },
}];
pub(super) const ENTRY: BuiltinCatalogEntry = catalog_entry::entry(ConstructorEntryDefinition {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    name: "fea.RandomResponseField.rms",
    documentation: catalog_entry::documentation(ConstructorDocumentationDefinition {
        title: "fea.RandomResponseField.rms",
        summary: "Select the random-vibration root-mean-square (RMS) of a structural field such as stress or displacement.",
        description: "`field = fea.RandomResponseField.rms(quantity)` returns a `fea.RandomResponseField` selector for the root-mean-square (RMS) response of a structural quantity under random (PSD) excitation, for example `fea.RandomResponseField.rms(fea.StructuralField.stress())`.",
        keywords: &[
                "fea",
                "random vibration",
                "PSD",
                "RMS",
                "stress",
                "displacement",
            ],
        related: &[
                "fea.RandomResponseField.rms",
                "fea.RandomResponseField.variance",
                "fea.StructuralField.stress",
                "fea.field",
            ],
        sections: &[
        BuiltinDocumentationSection { heading: "Behavior", paragraphs: &[
                "The result selects field id `structural.random_response.rms.<quantity>`, for example `structural.random_response.rms.stress`. Shape and location are those of the wrapped quantity; units are the same units as the wrapped quantity (for stress, pascals).",
                "The quantity must be one of `fea.StructuralField.displacement()`, `.rotation()`, `.strain()`, `.stress()`, `.vonMises()`, `.shellMembraneForce()`, `.shellBendingMoment()`, or `.shellTransverseShear()`. Other derived quantities, such as strain energy, are rejected.",
                "The RMS is computed per component from the modal transfer of the excitation spectrum, before any nonlinear transform. It is a statistic of each component, not a simultaneous state; equivalent stresses must not be formed from these components. Select `fea.StructuralField.vonMises()` instead.",
                "The von Mises RMS is the root mean square of the instantaneous von Mises stress, computed from the modal covariance and the signed modal stresses. Von Mises stress is not normally distributed, so three times its RMS is a design level and not exactly the 99.73 percent level.",
                "Produced by modal random-response steps that follow a modal extraction in the study's sequence.",
            ] },
        BuiltinDocumentationSection { heading: "Use in a study", paragraphs: &[
                "Pass the selector to `fea.field` with the random-response step result, for example `fea.field(run.step(\"random\"), selector)`, then page or plot the field.",
            ] },
        BuiltinDocumentationSection { heading: "Errors", paragraphs: &[
                "`RunMat:fea:InvalidInput` reports a missing argument, an argument that is not a `fea.StructuralField`, or a structural quantity the step does not provide.",
            ] },
        ],
        examples: RMS_EXAMPLES,
        faqs: super::RR_FAQS,
        links: super::LINKS,
        implementation: super::IMPLEMENTATION,
        verification: super::VERIFICATION,
        notes: &[],
    }),
    descriptor: &RMS_DESCRIPTOR,
    inference: selector_entry::infer_random_response,
    integer_capabilities: &[],
    integer_audit: Some(&selector_entry::STATISTICAL_SELECTOR_INTEGER_AUDIT),
    filesystem_read: false,
    distributed: BuiltinDistributedPolicy::Unsupported,
});

use super::*;

const DETAILS_INTEGER_INPUTS: [BuiltinIntegerInputCapability; 1] = [BuiltinIntegerInputCapability {
    name: "A",
    ..INTEGER_INPUTS[0]
}];
const DETAILS_INTEGER_CAPABILITIES: [BuiltinIntegerCapabilityDescriptor; 1] =
    [BuiltinIntegerCapabilityDescriptor {
        form: "details(A)",
        inputs: &DETAILS_INTEGER_INPUTS,
        notes: "No-output report. Integer arrays print with their class through the ordinary host renderer; resident handles report size and class without a download.",
        ..DISP_INTEGER_CAPABILITIES[0]
    }];

const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection {
        heading: "Objects",
        paragraphs: &[
            "`details(obj)` prints the class name with `with properties:`, every public get-access property, and the values of a scalar object. A handle class is marked `(handle)`, and a nonscalar object array prints its size, for example `2x1 Point array`.",
            "After the properties, the report lists the class's public methods and events and its visible superclasses by name.",
            "`details` never calls an overloaded `disp` or `display` method, so it shows the stored properties of a class whose display is customized. A deleted handle reports `handle to deleted ClassName`.",
        ],
    },
    BuiltinDocumentationSection {
        heading: "Other arrays",
        paragraphs: &[
            "Numeric, logical, character, string, cell, structure, sparse, function handle and table values print with the ordinary display renderer, without a variable name. Empty arrays print their size and class, such as `0×3 empty double matrix`.",
            "A `gpuArray` prints its size and class without downloading its data, and a distributed array prints its size and partition count without gathering a partition. Exceptions, parallel pools, jobs, futures, tasks and Composite values print their supported properties.",
            "An event listener prints `event.listener with properties:` with its Source, EventName, Callback and Enabled values; a deleted listener prints `handle to deleted event.listener`. A class reference prints its class Name, and an object from another language runtime prints its Family and Type.",
            "`details` takes exactly one input and returns no output; other forms raise `RunMat:details:ArgumentCount` or `RunMat:details:TooManyOutputs`.",
        ],
    },
];
const EXAMPLES: &[BuiltinExample] = &[
    BuiltinExample { id: "struct", title: "Show a structure", program: "cfg = struct(\"solver\", \"cg\", \"tolerance\", 1e-6);\ndetails(cfg)", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Succeeds },
    BuiltinExample { id: "exception", title: "Show an exception's properties", program: "err = MException(\"demo:bad\", \"Bad value %d\", 3);\ndetails(err)", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Succeeds },
];
const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("details"),
    slug: Some("details"),
    summary: "Display detailed information about an array or object.",
    description: "`details(A)` prints a detailed report of `A`: for objects, the class, every public property and its value, and the class's methods, events and superclasses; for other arrays, the ordinary display.",
    keywords: &["details", "display", "properties", "object", "class"],
    related: &["disp", "display"],
    sections: SECTIONS,
    examples: EXAMPLES,
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MathWorks R2026a details reference",
        target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/details.html"),
    }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "details reports", location: "builtins::io::disp::render::objects::tests" }],
        notes: &[],
    },
    introduced: Some("0.7.3"),
    status: Some(BuiltinDocumentationStatus::Stable),
};

pub const DETAILS_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "details" },
    documentation: DOCUMENTATION,
    descriptor: &DETAILS_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        ..DISP_CATALOG_ENTRY.contract
    },
    integer_capabilities: &DETAILS_INTEGER_CAPABILITIES,
    ..DISP_CATALOG_ENTRY
};

fn infer(
    request: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 1 {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM-CATALOG-DETAILS-ARITY",
            "details requires exactly one input",
            0,
        ));
    }
    crate::catalog::inference::finish_fixed_outputs(entry, request, Vec::new(), diagnostics)
}

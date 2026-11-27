//! `isnat`: the Not-a-Time predicate for datetime arrays.
use super::*;
use runmat_types::{ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact};

pub const ISNAT_ERROR_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.ISNAT.INPUT",
    identifier: Some("RunMat:isnat:InvalidInput"),
    when: "The input is not a datetime array.",
    message: "isnat: input must be a datetime array",
};
const INPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Datetime array.",
}];
const OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "TF",
    ty: BuiltinParamType::LogicalArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Logical array with the size of A; true where an element of A is NaT.",
}];
pub const ISNAT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "TF = isnat(A)",
        inputs: &INPUT,
        outputs: &OUTPUT,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        CALENDAR_RESIDUAL_ERROR_ARGUMENT,
        CALENDAR_RESIDUAL_ERROR_OUTPUTS,
        ISNAT_ERROR_INPUT,
    ],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 1 {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM-ISNAT-ARITY",
            "isnat expects one input",
            0,
        ));
    }
    let shape = request
        .arguments
        .first()
        .map(|argument| argument.shape.clone())
        .unwrap_or(ShapeFact::Unknown);
    let storage = if shape == ShapeFact::Scalar {
        StorageFact::Scalar
    } else {
        StorageFact::Dense
    };
    let mut out = ValueFact::proven(ValueKindFact::Logical, shape, storage);
    out.residency = ResidencyFact::Host;
    crate::catalog::inference::finish_fixed(entry, request, out, diagnostics)
}

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("isnat"),
    slug: Some("isnat"),
    summary: "Find NaT (Not-a-Time) elements in a datetime array.",
    description: "`TF = isnat(A)` returns a logical array the size of the datetime array A, true where an element of A is NaT and false elsewhere. The input must be a datetime array; any other class, including numeric NaN, raises `RunMat:isnat:InvalidInput`. isnat reads the same element mask that ismissing uses for datetime arrays.",
    keywords: &["isnat", "NaT", "not a time", "datetime", "missing"],
    related: &["datetime", "ismissing", "isdatetime", "isnan"],
    sections: &[BuiltinDocumentationSection {
        heading: "Runtime behavior",
        paragraphs: &[
            "Outputs are host logical arrays with the size of A, including empty arrays. Datetime arrays with a time zone report NaT elements the same way.",
        ],
    }],
    examples: &[BuiltinExample {
        id: "nat",
        title: "Find NaT elements",
        program: "t = datetime([738000 NaN 738100], 'ConvertFrom', 'datenum'); tf = isnat(t);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(islogical(tf)); assert(isequal(tf, [false true false])); assert(isequal(size(isnat(t(1:0))), [1 0])); failed = false; try isnat(NaN); catch err; failed = strcmp(err.identifier, 'RunMat:isnat:InvalidInput'); end; assert(failed);",
        },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MathWorks isnat reference",
        target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/matlab/ref/datetime.isnat.html"),
    }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Runtime implementation",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/datetime/component_builtins.rs"),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "isnat masks and input class",
            location: "crates/runmat-runtime/src/builtins/datetime/tests.rs",
        }],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub const ISNAT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "isnat" },
    documentation: DOCUMENTATION,
    descriptor: &ISNAT_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        ..ISDATETIME_CATALOG_ENTRY.contract
    },
    ..ISDATETIME_CATALOG_ENTRY
};

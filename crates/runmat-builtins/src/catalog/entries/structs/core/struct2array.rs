use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, EffectKind, ValueFact};

pub const STRUCT2ARRAY_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.STRUCT2ARRAY.INVALID_INPUT",
    identifier: Some("RunMat:struct2array:InvalidInput"),
    when: "The call does not supply exactly one structure or structure array.",
    message: "struct2array requires one structure or structure array",
};

pub const STRUCT2ARRAY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.STRUCT2ARRAY.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:struct2array:TooManyOutputs"),
    when: "The call requests more than one output.",
    message: "struct2array returns one array",
};

pub const STRUCT2ARRAY_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "A = struct2array(S)",
        inputs: &[BuiltinParamDescriptor {
            name: "S",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Structure or structure array whose field values are compatible with horizontal concatenation.",
        }],
        outputs: &[BuiltinParamDescriptor {
            name: "A",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Horizontally concatenated field values. Their classes and sizes determine the output.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[STRUCT2ARRAY_INPUT, STRUCT2ARRAY_OUTPUTS],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if request.arguments.len() == 1 {
        Vec::new()
    } else {
        vec![crate::catalog::inference::argument_error(
            STRUCT2ARRAY_INPUT.code,
            STRUCT2ARRAY_INPUT.message,
            0,
        )]
    };
    crate::catalog::inference::finish_fixed(
        entry,
        request,
        ValueFact::unknown(DynamicReason::RuntimeValue),
        diagnostics,
    )
}

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("struct2array"),
    slug: Some("struct2array"),
    summary: "Join structure fields into an array.",
    description: "`A = struct2array(S)` concatenates the field values of `S` horizontally in field order. For a structure array, it visits elements in column-major order and takes all the fields of each element before advancing to the next.",
    keywords: &["structure", "field", "concatenate"],
    related: &["struct", "fieldnames", "orderfields", "horzcat"],
    sections: &[BuiltinDocumentationSection {
        heading: "Field order and output type",
        paragraphs: &[
            "Use `orderfields` first if you need a specific field order. The same size and class rules apply as for `horzcat`. Use `fieldnames` if you also need the field names. An input with no field values produces a 0-by-0 double array.",
            "`struct2array` is a legacy MATLAB toolbox function. Availability in MATLAB depends on the installed toolboxes; RunMat provides this calling form without a toolbox installation.",
        ],
    }],
    examples: &[BuiltinExample {
        id: "structure-fields-in-order",
        title: "Join field values in structure order",
        program: "S = struct('second', [3 4], 'first', [1 2]);\nA = struct2array(S);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(A, [3 4 1 2]));",
        },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[],
        verification: &[],
        notes: &[],
    },
    introduced: None,
    status: None,
};

const ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "struct2array" },
    category: "structs/core",
    descriptor: &STRUCT2ARRAY_DESCRIPTOR,
    documentation: DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::DynamicByDesign,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
        semantic_kind: BuiltinSemanticKind::General,
        ..HORZCAT_CATALOG_ENTRY.contract
    },
    integer_capabilities: &[BuiltinIntegerCapabilityDescriptor {
        form: "A = struct2array(S) with real integer fields",
        inputs: &[BuiltinIntegerInputCapability {
            name: "S",
            notes: "The real integer field values keep their exact classes through projection into horzcat.",
            ..HORZCAT_INTEGER_CAPABILITIES[0].inputs[0]
        }],
        notes: "The selected horizontal concatenation determines the output class, saturation, and residency.",
        ..HORZCAT_INTEGER_CAPABILITIES[0]
    }],
    ..HORZCAT_CATALOG_ENTRY
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&ENTRY];

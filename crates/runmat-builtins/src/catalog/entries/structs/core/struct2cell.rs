use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, EffectKind, ValueFact};

pub const STRUCT2CELL_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.STRUCT2CELL.INVALID_INPUT",
    identifier: Some("RunMat:struct2cell:InvalidInput"),
    when: "The call does not supply exactly one structure or structure array.",
    message: "struct2cell requires one structure or structure array",
};

pub const STRUCT2CELL_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.STRUCT2CELL.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:struct2cell:TooManyOutputs"),
    when: "The call requests more than one output.",
    message: "struct2cell returns one cell array",
};

pub const STRUCT2CELL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "C = struct2cell(S)",
        inputs: &[BuiltinParamDescriptor {
            name: "S",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Structure or structure array of any size.",
        }],
        outputs: &[BuiltinParamDescriptor {
            name: "C",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Cell array of the field values. For p fields and an m-by-n structure array, C is p-by-m-by-n.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[STRUCT2CELL_INPUT, STRUCT2CELL_OUTPUTS],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if request.arguments.len() == 1 {
        Vec::new()
    } else {
        vec![crate::catalog::inference::argument_error(
            STRUCT2CELL_INPUT.code,
            STRUCT2CELL_INPUT.message,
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
    title: Some("struct2cell"),
    slug: Some("struct2cell"),
    summary: "Convert a structure to a cell array.",
    description: "`C = struct2cell(S)` copies the field values of `S` into a cell array. A scalar structure with p fields gives a p-by-1 cell array; a p-field m-by-n structure array gives a p-by-m-by-n cell array.",
    keywords: &["structure", "cell", "field", "conversion"],
    related: &["cell2struct", "fieldnames", "struct"],
    sections: &[BuiltinDocumentationSection {
        heading: "Field order",
        paragraphs: &[
            "The first dimension of `C` follows the field order of `S`, which is the order `fieldnames(S)` returns. `struct2cell` does not return the field names. The remaining dimensions of `C` are the dimensions of `S`.",
            "Field values are copied unchanged: classes, sizes and fixed-width integer payloads stay exact.",
        ],
    }],
    examples: &[
        BuiltinExample {
            id: "values-and-names",
            title: "Return values and field names",
            program: "S.x = linspace(0, 2*pi);\nS.y = sin(S.x);\nS.title = 'y = sin(x)';\nC = struct2cell(S);\nfields = fieldnames(S);",
            display_output: Some("C is a 3-by-1 cell array; fields lists x, y and title in the same order"),
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isequal(size(C), [3 1]));\nassert(isequal(C{3}, 'y = sin(x)'));\nassert(isequal(fields, {'x'; 'y'; 'title'}));",
            },
        },
        BuiltinExample {
            id: "structure-array",
            title: "Convert a structure array",
            program: "S = struct('a', {1, 2, 3}, 'b', {'x', 'y', 'z'});\nC = struct2cell(S);",
            display_output: Some("C is a 2-by-1-by-3 cell array"),
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isequal(size(C), [2 1 3]));\nassert(C{1, 1, 2} == 2);\nassert(isequal(C{2, 1, 3}, 'z'));",
            },
        },
    ],
    example_exemption: None,
    faqs: &[],
    links: &[],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[],
        verification: &[],
        notes: &[],
    },
    introduced: Some("before R2006a"),
    status: None,
};

const ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "struct2cell" },
    category: "structs/core",
    descriptor: &STRUCT2CELL_DESCRIPTOR,
    documentation: DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::DynamicByDesign,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        effects: &[EffectKind::MayThrow],
        semantic_kind: BuiltinSemanticKind::General,
        ..CELL2STRUCT_CATALOG_ENTRY.contract
    },
    integer_capabilities: &[BuiltinIntegerCapabilityDescriptor {
        form: "C = struct2cell(S_with_integer_fields)",
        inputs: &[BuiltinIntegerInputCapability {
            name: "S field values",
            classes: &crate::ALL_INTEGER_CLASSES,
            availability: BuiltinIntegerInputAvailability::Documented,
            scalar_double: BuiltinIntegerScalarDoubleRule::NotApplicable,
            notes: "Integer field values move into cells without conversion or provider access.",
        }],
        computation_domain: BuiltinIntegerComputationDomain::Structural,
        output_class: BuiltinIntegerOutputClassRule::PreserveInput,
        overflow: BuiltinIntegerOverflowRule::NotApplicable,
        backend: BuiltinIntegerBackendRule::HostAndGpu,
        overload: BuiltinIntegerOverloadKind::Multiple,
        notes: "Only container metadata changes; nested host values and resident handles retain identity.",
    }],
    ..CELL2STRUCT_CATALOG_ENTRY
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&ENTRY];

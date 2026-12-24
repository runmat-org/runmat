use crate::*;
use runmat_types::EffectKind;

pub const SPALLOC_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "spalloc" },
    category: "array/creation",
    documentation: DOCUMENTATION,
    descriptor: &SPALLOC_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::NeverSuspends,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[EffectKind::MayThrow],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::GatherToHost,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::Unsupported,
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
    integer_audit: None,
    suppress_auto_output: false,
};

const SIZE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "m",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Row count.",
};
const SPALLOC_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "S = spalloc(m,n,nz,typename)",
        inputs: &[
            SIZE,
            BuiltinParamDescriptor {
                name: "n",
                description: "Column count.",
                ..SIZE
            },
            BuiltinParamDescriptor {
                name: "nz",
                description: "Reserved entries.",
                ..SIZE
            },
            BuiltinParamDescriptor {
                name: "typename",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Optional,
                description: "Storage class.",
                ..SIZE
            },
        ],
        outputs: &[BuiltinParamDescriptor {
            name: "S",
            ty: BuiltinParamType::Any,
            description: "Sparse matrix.",
            ..SIZE
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.SPALLOC.INVALID_INPUT",
        identifier: Some("RunMat:spalloc:InvalidInput"),
        when: "Invalid dimensions, capacity or storage type.",
        message: "spalloc: invalid input",
    }],
};
const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("spalloc"),
    slug: Some("spalloc"),
    summary: "Reserve space for sparse entries.",
    description: "Use spalloc(m,n,nz) to create an empty sparse matrix with room for nz entries.",
    keywords: &["spalloc", "sparse"],
    related: &["sparse", "speye"],
    sections: &[BuiltinDocumentationSection {
        heading: "Storage",
        paragraphs: &["The optional fourth argument selects double, single or logical storage. The default is double."],
    }],
    examples: &[BuiltinExample {
        id: "reserve",
        title: "Insert one entry",
        program: "S = spalloc(3,4,5); S(3,4) = 7;",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(issparse(S) && nnz(S)==1 && S(3,4)==7);",
        },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Sparse storage",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/array/creation/sparse/mod.rs"),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Capacity after assignment",
            location: "crates/runmat-runtime/src/builtins/array/creation/sparse/mod.rs",
        }],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Stable),
};
use crate::catalog::inference::{finish_fixed, literal_text, numeric_kind};

use runmat_types::{
    CallInference, CallRequest, DynamicReason, NumericClass, NumericDomain, ResidencyFact,
    ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let literals = &request.literals.literal_args;
    let typename = literals.get(3).and_then(literal_text);
    let mut output = ValueFact::unknown(DynamicReason::RuntimeValue);
    output.kind = match typename.as_deref() {
        Some(name) if name.eq_ignore_ascii_case("single") => {
            numeric_kind(NumericClass::Single, NumericDomain::Real)
        }
        Some(name) if name.eq_ignore_ascii_case("logical") => ValueKindFact::Logical,
        Some(name) if !name.eq_ignore_ascii_case("double") => ValueKindFact::Unknown,
        _ => numeric_kind(NumericClass::Double, NumericDomain::Real),
    };
    output.shape = ShapeFact::from(vec![
        super::shape_facts::scalar_dimension(request, 0),
        super::shape_facts::scalar_dimension(request, 1),
    ]);
    output.storage = StorageFact::Sparse;
    output.residency = ResidencyFact::Host;
    let mut errors = Vec::new();
    if !(3..=4).contains(&request.arguments.len()) {
        errors.push(crate::catalog::inference::argument_error(
            "RM.SPALLOC.INVALID_INPUT",
            "Expected m, n, nz and an optional type",
            0,
        ));
    }
    finish_fixed(entry, request, output, errors)
}

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[
    &SPALLOC_CATALOG_ENTRY,
];

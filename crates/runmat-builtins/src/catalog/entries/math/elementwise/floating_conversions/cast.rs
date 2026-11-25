use crate::catalog::inference::{
    argument_error, finish_fixed, intrinsic_half_fact, is_intrinsic_half, literal_text,
};
use crate::*;
use runmat_types::{
    standard, CallInference, CallRequest, ClassIdentity, DynamicReason, EffectKind,
    ExecutionStackRequirement, NumericClass, NumericDomain, NumericFact, ResidencyFact,
    StorageFact, ValueFact, ValueKindFact,
};

const TARGET_CLASSES: &[&str] = &[
    "double", "single", "half", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
    "uint64", "logical", "char",
];

const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a cast reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/matlab/ref/cast.html",
    ),
};

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "cast runtime owner",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/elementwise/floating_conversions/cast.rs"),
};

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "B = cast(A, newtype)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "A",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Numeric, logical, char or half array, real or complex, on the host, a GPU or a distributed owner.",
                },
                BuiltinParamDescriptor {
                    name: "newtype",
                    ty: BuiltinParamType::StringScalar,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Lowercase class name: \"double\", \"single\", \"half\", \"int8\", \"int16\", \"int32\", \"int64\", \"uint8\", \"uint16\", \"uint32\", \"uint64\", \"logical\" or \"char\".",
                },
            ],
            outputs: &[BuiltinParamDescriptor {
                name: "B",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "A converted to newtype, with the size, residency and complexity of A.",
            }],
        },
        BuiltinSignatureDescriptor {
            label: "B = cast(A, \"like\", p)",
            inputs: &[
                BuiltinParamDescriptor {
                    name: "A",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Numeric, logical, char or half array, real or complex.",
                },
                BuiltinParamDescriptor {
                    name: "like",
                    ty: BuiltinParamType::StringScalar,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "The keyword \"like\". The name-value form cast(A, like=p) is the same call.",
                },
                BuiltinParamDescriptor {
                    name: "p",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Required,
                    default: None,
                    description: "Prototype whose class, sparsity, complexity, GPU residency and distribution B takes.",
                },
            ],
            outputs: &[BuiltinParamDescriptor {
                name: "B",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "A with the class and sparsity of p; complex unless both A and p are real.",
            }],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.CAST.INVALID_ARGUMENT",
            identifier: Some("RunMat:cast:InvalidArgument"),
            when: "The call is not cast(A, newtype) or cast(A, \"like\", p).",
            message: "Expected cast(A, newtype) or cast(A, \"like\", p).",
        },
        BuiltinErrorDescriptor {
            code: "RM.CAST.INVALID_CLASS_NAME",
            identifier: Some("RunMat:cast:InvalidClassName"),
            when: "newtype is not a character vector or string scalar.",
            message: "newtype must be text naming a class.",
        },
        BuiltinErrorDescriptor {
            code: "RM.CAST.UNSUPPORTED_CLASS",
            identifier: Some("RunMat:cast:UnsupportedClass"),
            when: "newtype is not one of the supported lowercase class names.",
            message: "Unsupported data type.",
        },
        BuiltinErrorDescriptor {
            code: "RM.CAST.INVALID_INPUT",
            identifier: Some("RunMat:cast:InvalidInput"),
            when: "A is not numeric, logical, char or half.",
            message: "A must be numeric, logical, char or half.",
        },
        BuiltinErrorDescriptor {
            code: "RM.CAST.INVALID_PROTOTYPE",
            identifier: Some("RunMat:cast:InvalidPrototype"),
            when: "p is not numeric, logical, char or half.",
            message: "p must be numeric, logical, char or half.",
        },
        BuiltinErrorDescriptor {
            code: "RM.CAST.DISTRIBUTED_PROTOTYPE",
            identifier: Some("RunMat:cast:DistributedPrototype"),
            when: "p is distributed and A is not.",
            message: "Converting a non-distributed A to a distributed prototype requires distributed construction.",
        },
        BuiltinErrorDescriptor {
            code: "RM.CAST.RUNTIME_CONTEXT",
            identifier: Some("RunMat:cast:RuntimeContextUnavailable"),
            when: "No runtime context is selected.",
            message: "cast requires a selected runtime context.",
        },
    ],
};

fn class_fact(class: &str, domain: NumericDomain, source: &ValueFact) -> ValueFact {
    let kind = match class {
        "logical" => ValueKindFact::Logical,
        "char" => ValueKindFact::Character,
        "half" => return intrinsic_half_fact(source.shape.clone()),
        other => match ClassIdentity::new(other.to_owned())
            .ok()
            .as_ref()
            .and_then(NumericClass::from_class_identity)
        {
            Some(class) => ValueKindFact::Numeric(NumericFact { class, domain }),
            None => return ValueFact::unknown(DynamicReason::Unspecified),
        },
    };
    let mut output = source.clone();
    output.kind = kind;
    output
}

fn source_domain(fact: &ValueFact) -> NumericDomain {
    match fact.kind {
        ValueKindFact::Numeric(NumericFact { domain, .. }) => domain,
        _ => NumericDomain::Real,
    }
}

fn admitted(fact: &ValueFact) -> bool {
    matches!(
        fact.kind,
        ValueKindFact::Numeric(_)
            | ValueKindFact::Logical
            | ValueKindFact::Character
            | ValueKindFact::Unknown
            | ValueKindFact::Distributed(_)
    ) || is_intrinsic_half(fact)
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let unknown = || ValueFact::unknown(DynamicReason::Unspecified);
    let output = match request.arguments.as_slice() {
        [source, _] => {
            if !admitted(source) {
                diagnostics.push(argument_error(
                    "RM.CAST.INVALID_INPUT",
                    "A must be numeric, logical, char or half",
                    0,
                ));
            }
            match request.literals.literal_args.get(1).and_then(literal_text) {
                Some(text) if TARGET_CLASSES.contains(&text.as_str()) => {
                    if matches!(
                        source.kind,
                        ValueKindFact::Distributed(_) | ValueKindFact::Unknown
                    ) {
                        unknown()
                    } else {
                        class_fact(&text, source_domain(source), source)
                    }
                }
                Some(_) => {
                    diagnostics.push(argument_error(
                        "RM.CAST.UNSUPPORTED_CLASS",
                        "newtype must be a supported lowercase class name",
                        1,
                    ));
                    unknown()
                }
                None => unknown(),
            }
        }
        [source, _, prototype] => {
            if !admitted(source) {
                diagnostics.push(argument_error(
                    "RM.CAST.INVALID_INPUT",
                    "A must be numeric, logical, char or half",
                    0,
                ));
            }
            if !admitted(prototype) {
                diagnostics.push(argument_error(
                    "RM.CAST.INVALID_PROTOTYPE",
                    "p must be numeric, logical, char or half",
                    2,
                ));
            }
            let class = match &prototype.kind {
                ValueKindFact::Numeric(fact) => Some(fact.class.class_name()),
                ValueKindFact::Logical => Some("logical"),
                ValueKindFact::Character => Some("char"),
                _ if is_intrinsic_half(prototype) => Some(standard::HALF.display_name()),
                _ => None,
            };
            match class {
                Some(class)
                    if !matches!(
                        source.kind,
                        ValueKindFact::Distributed(_) | ValueKindFact::Unknown
                    ) && !matches!(prototype.residency, ResidencyFact::Unknown) =>
                {
                    let domain = if source_domain(source) == NumericDomain::Complex
                        || source_domain(prototype) == NumericDomain::Complex
                    {
                        NumericDomain::Complex
                    } else {
                        NumericDomain::Real
                    };
                    let mut output = class_fact(class, domain, source);
                    if class != "half" {
                        output.residency = prototype.residency.clone();
                        output.storage = match (prototype.storage, source.storage) {
                            (StorageFact::Sparse, _) => StorageFact::Sparse,
                            (_, StorageFact::Sparse) => StorageFact::Dense,
                            (_, storage) => storage,
                        };
                    }
                    output
                }
                _ => unknown(),
            }
        }
        _ => {
            diagnostics.push(argument_error(
                "RM.CAST.INVALID_ARGUMENT",
                "expected cast(A, newtype) or cast(A, \"like\", p)",
                0,
            ));
            unknown()
        }
    };
    finish_fixed(entry, request, output, diagnostics)
}

pub const CAST_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "cast" },
    category: "math/elementwise",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("cast"),
        slug: Some("cast"),
        summary: "Convert an array to another class, or to the class of a prototype.",
        description: "Use `B = cast(A, newtype)` to convert `A` to the class `newtype`. Use `B = cast(A, \"like\", p)` (or `cast(A, like=p)`) to convert `A` to the class, sparsity, complexity, GPU residency and distribution of `p`.",
        keywords: &["cast", "convert class", "like", "data type"],
        related: &["class", "typecast", "double", "single", "half", "int8", "logical", "char", "gpuArray"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Converting to a named class",
                paragraphs: &[
                    "`newtype` is one of `\"double\"`, `\"single\"`, `\"half\"`, `\"int8\"`, `\"int16\"`, `\"int32\"`, `\"int64\"`, `\"uint8\"`, `\"uint16\"`, `\"uint32\"`, `\"uint64\"`, `\"logical\"` or `\"char\"`, spelled in lowercase. Any other spelling, such as `\"Int8\"`, raises `RunMat:cast:UnsupportedClass`. A `newtype` that is not text raises `RunMat:cast:InvalidClassName`.",
                    "Each conversion is the class function of the same name, so `cast(A, \"int8\")` returns exactly `int8(A)`. Values outside an integer class's range saturate to the nearest endpoint, and fractional values round to the nearest integer with ties away from zero. NaN converts to 0 in integer classes.",
                    "A complex `A` stays complex, even when the converted imaginary part is zero (the R2026a rule). Converting complex values to `logical` raises the `logical` error.",
                    "`A` may be numeric, logical, char or half. Other classes, such as string, cell or struct, raise `RunMat:cast:InvalidInput`. A gpuArray `A` stays on its device when the class function keeps it there, and a distributed `A` stays distributed.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Converting like a prototype",
                paragraphs: &[
                    "`cast(A, \"like\", p)` gives `B` the class of `p` (the underlying class for a gpuArray or distributed `p`) and the sparsity of `p`: a sparse `p` makes `B` sparse, and a full `p` makes a sparse `A` full. `B` is real only when both `A` and `p` are real.",
                    "`B` is a gpuArray if and only if `p` is a gpuArray: a host `A` is uploaded, and a gpuArray `A` with a host `p` is gathered. In the same way `B` is distributed if and only if `p` is distributed. A distributed `A` with a host `p` is gathered. A non-distributed `A` with a distributed `p` raises `RunMat:cast:DistributedPrototype`; write `distributed(cast(A, \"like\", gather(p)))` instead.",
                    "`p` may be numeric, logical, char or half; other prototypes raise `RunMat:cast:InvalidPrototype`.",
                ],
            },
        ],
        examples: &[
            BuiltinExample {
                id: "saturate",
                title: "Convert int8 values to uint8",
                program: "a = int8([-5 5]);\nb = cast(a, \"uint8\");",
                display_output: Some("b = uint8([0 5])"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isa(b, 'uint8') && isequal(b, uint8([0 5])));",
                },
            },
            BuiltinExample {
                id: "like-complex",
                title: "Match the class and complexity of a prototype",
                program: "x = int32([-3 5]);\np = 1 + 2i;\nb = cast(x, \"like\", p);",
                display_output: Some("b = [-3 + 0i, 5 + 0i]"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isa(b, 'double') && ~isreal(b) && isequal(real(b), [-3 5]));",
                },
            },
            BuiltinExample {
                id: "like-sparse",
                title: "Match a sparse prototype",
                program: "a = zeros(2, 3, \"uint32\");\np = sparse(eye(2));\nb = cast(a, like=p);",
                display_output: Some("b is a 2-by-3 sparse double matrix of zeros"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(issparse(b) && isa(b, 'double') && isequal(size(b), [2 3]) && nnz(b) == 0);",
                },
            },
        ],
        example_exemption: None,
        faqs: &[],
        links: &[REFERENCE, SOURCE],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[SOURCE],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "cast forms, prototypes and errors",
                location: "crates/runmat-vm/tests/functions.rs::compiled_cast_documented_forms_prototypes_and_errors",
            }],
            notes: &["Reviewed against the MathWorks cast reference (www.mathworks.com/help/matlab/ref/cast.html, R2026a): both syntaxes and like=p, the twelve newtype names (plus half from the half reference), case-sensitive newtype (R2021b), complexity kept for complex A (R2026a), like=p class, sparsity and complexity, gpuArray iff p is a gpuArray, distributed iff p is distributed. Element conversion is the class function of the same name."],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    },
    descriptor: &DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Complete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::Host,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::InspectHandles,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: false,
};

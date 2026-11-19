use crate::catalog::inference::{argument_error, finish_fixed, numeric_kind};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DimensionFact, DynamicReason, EffectKind,
    ExecutionStackRequirement, LiteralValue, NumericClass, NumericDomain, ShapeFact, StorageFact,
    ValueFact,
};

pub(super) fn extend_entries(values: &mut Vec<&'static BuiltinCatalogEntry>) {
    values.push(&DIST_CATALOG_ENTRY);
}

/// Commands for the legacy neural-network weight function. Recognition alone
/// does not imply support for a command's return representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistControl {
    Size,
    WeightDerivative,
    Name,
    DerivativeFunction,
    FullWeightDerivative,
    FullInputDerivative,
    ParameterNames,
    ParameterDefaults,
}

impl DistControl {
    pub const ALL: [Self; 8] = [
        Self::Size,
        Self::WeightDerivative,
        Self::Name,
        Self::DerivativeFunction,
        Self::FullWeightDerivative,
        Self::FullInputDerivative,
        Self::ParameterNames,
        Self::ParameterDefaults,
    ];

    pub const fn keyword(self) -> &'static str {
        match self {
            Self::Size => "size",
            Self::WeightDerivative => "dw",
            Self::Name => "name",
            Self::DerivativeFunction => "deriv",
            Self::FullWeightDerivative => "fullderiv",
            Self::FullInputDerivative => "pfullderiv",
            Self::ParameterNames => "fpnames",
            Self::ParameterDefaults => "fpdefaults",
        }
    }
}

pub const DIST_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DIST.INVALID_INPUT",
    identifier: Some("RunMat:dist:InvalidInput"),
    when: "The command, dimensions, or coordinate matrices do not match a supported form.",
    message: "dist: invalid input",
};

pub const DIST_UNSUPPORTED_FORM: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DIST.UNSUPPORTED_FORM",
    identifier: Some("RunMat:dist:UnsupportedForm"),
    when: "A legacy metadata, derivative, or parameterized computation form is requested.",
    message: "dist: this legacy neural-network call form is not supported",
};

pub const DIST_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DIST.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:dist:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "dist: too many output arguments",
};

pub const DIST_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "Z = dist(W,P)",
            inputs: &[
                param("W", BuiltinParamType::NumericArray, "S-by-R weight matrix."),
                param("P", BuiltinParamType::NumericArray, "R-by-Q input matrix."),
            ],
            outputs: &[param(
                "Z",
                BuiltinParamType::NumericArray,
                "S-by-Q distance matrix.",
            )],
        },
        BuiltinSignatureDescriptor {
            label: "D = dist(pos)",
            inputs: &[param(
                "pos",
                BuiltinParamType::NumericArray,
                "Neurons in columns; coordinates in rows.",
            )],
            outputs: &[param(
                "D",
                BuiltinParamType::NumericArray,
                "One row and column per neuron.",
            )],
        },
        BuiltinSignatureDescriptor {
            label: "dims = dist('size',S,R,FP)",
            inputs: &[
                param(
                    "'size'",
                    BuiltinParamType::StringScalar,
                    "Character vector selecting weight sizing.",
                ),
                param(
                    "S",
                    BuiltinParamType::NumericScalar,
                    "Number of layer neurons.",
                ),
                param(
                    "R",
                    BuiltinParamType::NumericScalar,
                    "Number of input coordinates.",
                ),
                param(
                    "FP",
                    BuiltinParamType::Any,
                    "Empty scalar structure from `struct()`.",
                ),
            ],
            outputs: &[param(
                "dims",
                BuiltinParamType::NumericArray,
                "Double row vector `[S R]`.",
            )],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        DIST_INVALID_INPUT,
        DIST_UNSUPPORTED_FORM,
        DIST_TOO_MANY_OUTPUTS,
    ],
};

const fn param(
    name: &'static str,
    ty: BuiltinParamType,
    description: &'static str,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}

pub const DIST_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "dist" },
    category: "deep_learning",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("dist"),
        slug: Some("dist"),
        summary: "Compute Euclidean distances for legacy neural-network weights and positions.",
        description: "`dist(W,P)` measures the Euclidean distance from each weight row in `W` to each input column in `P`. Use `dist(pos)` to find the distances between the neuron positions stored in the columns of `pos`.",
        keywords: &["distance", "weights", "neurons", "euclidean"],
        related: &["pdist", "pdist2"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Size the weight matrix",
                paragraphs: &["Call `dist('size',S,R,struct())` to get the 1-by-2 row vector `[S R]`. Give the layer size `S` and input size `R` as finite, nonnegative whole numbers of class `double`."],
            },
            BuiltinDocumentationSection {
                heading: "Supported inputs",
                paragraphs: &[
                    "Use real, dense, host double matrices. For `dist(W,P)`, the number of weight columns must equal the number of input rows.",
                    "The legacy metadata and derivative commands, including `dist('dw',W,P,Z,FP)`, are unsupported.",
                ],
            },
        ],
        examples: &[BuiltinExample {
            id: "compare-network-weights",
            title: "Compare two weight vectors to one input",
            program: "W = [0 0; 3 4]; P = [0; 0]; Z = dist(W,P);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isequal(Z, [0; 5]));",
            },
        }],
        example_exemption: None,
        faqs: &[],
        links: &[BuiltinDocumentationLink {
            label: "MATLAB Deep Learning Toolbox reference",
            target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/deeplearning/ref/dist.html"),
        }],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Neural-network weight and position geometry",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/stats/ml/distance/legacy_dist.rs"),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "Compiled dist weight, position and sizing calls",
                location: "crates/runmat-vm/tests/stats_ml.rs",
            }],
            notes: &[],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Partial),
    },
    descriptor: &DIST_DESCRIPTOR,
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
        residency: BuiltinResidencyPolicy::Host,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::Unsupported,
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
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "The legacy weight matrices and explicit size operands accept only real double values.",
    }),
    suppress_auto_output: false,
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let command = match request.literals.literal_args.first() {
        Some(LiteralValue::Character(command)) => Some(command.as_str()),
        _ => None,
    };
    let mut diagnostics = Vec::new();
    let shape = match (command, request.arguments.as_slice()) {
        (Some("size"), [_, _, _, _]) => Some(matrix_shape(Some(1), Some(2))),
        (Some(command), _)
            if DistControl::ALL
                .iter()
                .any(|form| form.keyword() == command) =>
        {
            diagnostics.push(argument_error(
                if command == "size" {
                    DIST_INVALID_INPUT.code
                } else {
                    DIST_UNSUPPORTED_FORM.code
                },
                if command == "size" {
                    "expected dist('size',S,R,FP)"
                } else {
                    DIST_UNSUPPORTED_FORM.message
                },
                0,
            ));
            None
        }
        (Some(_), _) => {
            diagnostics.push(argument_error(
                DIST_INVALID_INPUT.code,
                "unknown neural-network dist command",
                0,
            ));
            None
        }
        (None, [pos]) => {
            let neurons = extent(&pos.shape, 1);
            Some(matrix_shape(neurons, neurons))
        }
        (None, [w, p]) => Some(matrix_shape(extent(&w.shape, 0), extent(&p.shape, 1))),
        // A dynamic command need not have a statically known output type.
        _ => None,
    };
    let fact = shape.map_or_else(
        || ValueFact::unknown(DynamicReason::Unspecified),
        |shape| {
            ValueFact::proven(
                numeric_kind(NumericClass::Double, NumericDomain::Real),
                shape,
                StorageFact::Dense,
            )
        },
    );
    finish_fixed(entry, request, fact, diagnostics)
}

fn matrix_shape(rows: Option<usize>, columns: Option<usize>) -> ShapeFact {
    ShapeFact::Shaped {
        dims: [rows, columns]
            .into_iter()
            .map(|dim| dim.map_or(DimensionFact::Unknown, DimensionFact::Known))
            .collect(),
    }
}

fn extent(shape: &ShapeFact, axis: usize) -> Option<usize> {
    match shape {
        ShapeFact::Scalar => Some(1),
        ShapeFact::Shaped { dims } => match (dims.as_slice(), axis) {
            ([DimensionFact::Known(columns)], 1) => Some(*columns),
            ([_], 0) => Some(1),
            (_, axis) => match dims.get(axis) {
                Some(DimensionFact::Known(extent)) => Some(*extent),
                _ => None,
            },
        },
        _ => None,
    }
}

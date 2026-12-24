use crate::catalog::inference::{argument_error, finish_fixed, numeric_kind};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DimensionFact, DynamicReason, EffectKind,
    ExecutionStackRequirement, LiteralValue, NumericClass, NumericDomain, ShapeFact, StorageFact,
    ValueFact, ValueKindFact,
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
    when: "A legacy metadata or full-derivative command outside the documented forms is requested.",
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
        BuiltinSignatureDescriptor {
            label: "dw = dist('dw',W,P,Z,FP)",
            inputs: &[
                param(
                    "'dw'",
                    BuiltinParamType::StringScalar,
                    "Character vector selecting the weight derivative.",
                ),
                param("W", BuiltinParamType::NumericArray, "S-by-R weight matrix."),
                param("P", BuiltinParamType::NumericArray, "R-by-Q input matrix."),
                param(
                    "Z",
                    BuiltinParamType::NumericArray,
                    "S-by-Q distances from `dist(W,P)`.",
                ),
                param(
                    "FP",
                    BuiltinParamType::Any,
                    "Empty scalar structure from `struct()`.",
                ),
            ],
            outputs: &[param(
                "dw",
                BuiltinParamType::Any,
                "1-by-Q cell of S-by-R derivative matrices.",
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
                heading: "Differentiate with respect to the weights",
                paragraphs: &[
                    "Call `dw = dist('dw',W,P,Z,struct())` with `Z = dist(W,P)` to get the derivative of the distances with respect to the weights. `dw` is a 1-by-Q cell array, one element per input column. Element `q` is the S-by-R matrix `(W - P(:,q)') ./ Z(:,q)`: row `i` is the unit vector from input `q` to weight row `i`.",
                    "Where a weight row equals the input, the distance is zero and the derivative is undefined; `dist` returns 0 in that row, and in any other entry that evaluates to NaN.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Supported inputs",
                paragraphs: &[
                    "Use real, dense matrices of class `double` or `single`. For `dist(W,P)`, the number of weight columns must equal the number of input rows. `Z` in the derivative form must be S-by-Q.",
                    "The result is `single` when any matrix input is `single`, and `double` otherwise. Distances are computed in double precision and rounded once to the result class.",
                    "`FP` is the empty structure `struct()`: `dist` has no function parameters.",
                    "`dist` will be removed in a future MATLAB release. For new networks, use `dlnetwork` workflows.",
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
                label: "Compiled dist weight, position, sizing and derivative calls",
                location: "crates/runmat-vm/tests/stats_ml.rs",
            }],
            notes: &[],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Deprecated),
    },
    descriptor: &DIST_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Complete,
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
        notes: "The legacy weight, input, position and distance matrices accept real single or double values; the size operands accept real double values.",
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
        // The derivative is a cell; its static fact stays dynamic.
        (Some("dw"), [_, _, _, _, _]) => None,
        (Some(command), _)
            if DistControl::ALL
                .iter()
                .any(|form| form.keyword() == command) =>
        {
            diagnostics.push(argument_error(
                match command {
                    "size" | "dw" => DIST_INVALID_INPUT.code,
                    _ => DIST_UNSUPPORTED_FORM.code,
                },
                match command {
                    "size" => "expected dist('size',S,R,FP)",
                    "dw" => "expected dist('dw',W,P,Z,FP)",
                    _ => DIST_UNSUPPORTED_FORM.message,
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
        (None, args) if !entry.descriptor.accepts_input_count(args.len()) => {
            diagnostics.push(argument_error(
                if args.len() == 3 {
                    DIST_UNSUPPORTED_FORM.code
                } else {
                    DIST_INVALID_INPUT.code
                },
                "expected dist(pos), dist(W,P), dist('size',S,R,FP), or dist('dw',W,P,Z,FP)",
                args.len().saturating_sub(1),
            ));
            None
        }
        // A dynamic command need not have a statically known output type.
        _ => None,
    };
    // Single operands make a single result; anything not known to be single
    // or double leaves the class to the runtime.
    let class = if command.is_some() {
        Some(NumericClass::Double)
    } else {
        request
            .arguments
            .iter()
            .try_fold(NumericClass::Double, |class, argument| {
                match &argument.kind {
                    ValueKindFact::Numeric(fact) if fact.class == NumericClass::Single => {
                        Some(NumericClass::Single)
                    }
                    ValueKindFact::Numeric(fact) if fact.class == NumericClass::Double => {
                        Some(class)
                    }
                    _ => None,
                }
            })
    };
    let fact = match (shape, class) {
        (Some(shape), Some(class)) => ValueFact::proven(
            numeric_kind(class, NumericDomain::Real),
            shape,
            StorageFact::Dense,
        ),
        _ => ValueFact::unknown(DynamicReason::Unspecified),
    };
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

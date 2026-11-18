use crate::{
    catalog::inference::{argument_error, finish_fixed},
    *,
};
use runmat_types::{
    standard, CallInference, CallRequest, DynamicReason, EffectKind, ExecutionStackRequirement,
    NumericClass, NumericDomain, ShapeFact, ValueFact, ValueKindFact,
};

const INVALID: &str = "RunMat:deepLearning:InvalidInput";

pub const SOFTMAX_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.INVALID_INPUT",
    identifier: Some(INVALID),
    when: "The input class, array shape, dimension labels, information code, option spelling, or requested output count is invalid.",
    message: "softmax received invalid data or options",
};

const INPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "X",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A numeric matrix for column softmax or a dlarray for channel softmax.",
};
const CODE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "code",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "Legacy information query: name, output, active, fullderiv, fpnames, or fpdefaults.",
};
const DATAFORMAT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "DataFormat",
    ty: BuiltinParamType::PropertyName,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Specify the operation's axes when the input dlarray is unformatted.",
};
const FORMAT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "FMT",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Axis labels including exactly one C; the output remains unformatted.",
};
const OUTPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Y",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The normalized array, with the input floating class and array shape.",
};
const INFO: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "info",
    description: "The requested legacy transfer-function information.",
    ..OUTPUT
};
const DEFAULT: BuiltinSignatureDescriptor = BuiltinSignatureDescriptor {
    label: "Y = softmax(X)",
    inputs: &[INPUT],
    outputs: &[OUTPUT],
};
const AXES: BuiltinSignatureDescriptor = BuiltinSignatureDescriptor {
    label: "Y = softmax(X, 'DataFormat', FMT)",
    inputs: &[INPUT, DATAFORMAT, FORMAT],
    outputs: &[OUTPUT],
};
const QUERY: BuiltinSignatureDescriptor = BuiltinSignatureDescriptor {
    label: "info = softmax(code)",
    inputs: &[CODE],
    outputs: &[INFO],
};
const FUNCTION_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[DEFAULT, AXES, QUERY],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[SOFTMAX_INVALID_INPUT],
};
const METHOD_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[DEFAULT, AXES],
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    ..FUNCTION_DESCRIPTOR
};

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Dispatch and dlarray tape integration",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/autodiff/array_methods/softmax.rs"),
};
const KERNEL: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Shared channel softmax and adjoint",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/model/execution/host/softmax.rs"),
};
const EXAMPLE: BuiltinExample = BuiltinExample {
    id: "channel-softmax",
    title: "Normalize channels in a dlarray",
    program: "x = dlarray(single([1000; 1000]), 'CB');\ny = softmax(x);",
    display_output: Some("0.5 and 0.5"),
    compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(strcmp(y.Format, 'CB')); assert(isequal(y.Data, single([0.5; 0.5])));",
    },
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("softmax"), slug: Some("softmax"),
    summary: "Normalize matrix columns or a dlarray's channel dimension.",
    description: "Use `softmax(N)` to normalize each column of a real single or double matrix. Use `softmax(X)` on a formatted dlarray to normalize its channel dimension.",
    keywords: &["softmax", "normalized exponential", "channel", "dlarray", "probability"],
    related: &["softmaxLayer", "dlarray", "forward", "predict", "dlgradient"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Dimension format and derivatives",
            paragraphs: &[
                "A formatted dlarray must include a C axis. The result retains the input shape, floating class, and labels. With an unformatted dlarray, supply `'DataFormat',FMT` to identify C; it controls computation without assigning labels to the output.",
                "Host softmax subtracts each channel slice's maximum before exponentiation. The standalone dlarray operation and `softmaxLayer` use the same host kernel and derivative. Within `dlfeval`, gradients propagate to the input using the saved normalized output.",
                "With provider-resident input, softmax reorders and reshapes the channel slices on the owning provider and restores their original layout. The provider must support the required layouts and row softmax. The standalone resident route does not record adjoints; supported network operations retain their existing resident reverse path.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Legacy transfer-function queries",
            paragraphs: &[
                "Call `softmax(code)` with `'name'`, `'output'`, `'active'`, `'fullderiv'`, `'fpnames'`, or `'fpdefaults'` to query the name, output range, active range, derivative layout, parameter names, or parameter defaults.",
            ],
        },
    ],
    examples: &[EXAMPLE],
    example_exemption: None, faqs: &[],
    links: &[SOURCE, KERNEL, BuiltinDocumentationLink {
        label: "softmaxLayer", target: BuiltinDocumentationLinkTarget::Builtin("softmaxLayer"),
    }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE, KERNEL],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Semantic channel softmax and shared derivative",
            location: "crates/runmat-runtime/src/builtins/deep_learning/model/execution/host/softmax.rs",
        }],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

macro_rules! entry {
    ($name:literal, $descriptor:ident, $doc:expr, $audience:expr) => {
        BuiltinCatalogEntry {
            audience: $audience,
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            identity: BuiltinCatalogIdentity { name: $name },
            category: "deep_learning",
            documentation: $doc,
            descriptor: &$descriptor,
            contract: BuiltinContractDeclaration {
                maturity: BuiltinContractMaturity::Incomplete,
                inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
                    infer as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
                )),
                compatibility: BuiltinCompatibility::Matlab,
                async_behavior: BuiltinAsyncBehavior::MaySuspend,
                purity: BuiltinPurity::Impure,
                semantic_kind: BuiltinSemanticKind::General,
                workspace_effect: None,
                environment_effect: None,
                effects: &[
                    EffectKind::EnvironmentRead,
                    EffectKind::EnvironmentWrite,
                    EffectKind::MaySuspend,
                    EffectKind::MayThrow,
                ],
                capabilities: &[],
            },
            placement: BuiltinPlacementContract {
                preparation: BuiltinOperandPreparation::RuntimeOwned,
                portability: BuiltinPortability::NativeAndWasm,
                accelerator: BuiltinAcceleratorPolicy::Optional,
                residency: BuiltinResidencyPolicy::Dynamic,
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
            integer_audit: None,
            suppress_auto_output: false,
        }
    };
}
pub const SOFTMAX_FUNCTION_CATALOG_ENTRY: BuiltinCatalogEntry = entry!(
    "softmax",
    FUNCTION_DESCRIPTOR,
    DOCUMENTATION,
    BuiltinCatalogAudience::Public
);
pub const DLARRAY_SOFTMAX_CATALOG_ENTRY: BuiltinCatalogEntry = entry!(
    "dlarray.softmax",
    METHOD_DESCRIPTOR,
    BuiltinDocumentation {
        title: Some("dlarray.softmax"),
        slug: Some("dlarray-softmax"),
        ..DOCUMENTATION
    },
    BuiltinCatalogAudience::Public
);

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let args = &request.arguments;
    let mut diagnostics = Vec::new();
    let unknown = || ValueFact::unknown(DynamicReason::RuntimeValue);
    if !matches!(args.len(), 1 | 3) {
        diagnostics.push(argument_error(
            "RM-DL-SOFTMAX-ARITY",
            "softmax accepts an input and optionally a DataFormat name-value pair",
            args.len().saturating_sub(1),
        ));
    }
    if request
        .literals
        .literal_string_at(1)
        .is_some_and(|key| !key.eq_ignore_ascii_case("DataFormat"))
    {
        diagnostics.push(argument_error(
            "RM-DL-SOFTMAX-OPTION",
            "the only option is DataFormat",
            1,
        ));
    }
    let method_only = entry.identity.name == "dlarray.softmax";
    let result = match args.first() {
        Some(input)
            if matches!(&input.kind, ValueKindFact::Object(object)
            if object.runtime_class.as_ref().is_some_and(|class| class.is(standard::DL_ARRAY))) =>
        {
            input.clone()
        }
        Some(input)
            if !method_only
                && args.len() == 1
                && matches!(&input.kind,
            ValueKindFact::Numeric(numeric) if numeric.domain == NumericDomain::Real
                && matches!(numeric.class, NumericClass::Double | NumericClass::Single)) =>
        {
            if input.shape.known_dims().is_some_and(|dims| dims.len() > 2) {
                diagnostics.push(argument_error(
                    "RM-DL-SOFTMAX-MATRIX",
                    "numeric input must be a matrix",
                    0,
                ));
            }
            input.clone()
        }
        Some(input)
            if !method_only
                && args.len() == 1
                && matches!(
                    &input.kind,
                    ValueKindFact::String | ValueKindFact::Character
                ) =>
        {
            if request
                .literals
                .literal_string_at(0)
                .is_some_and(|code| code.eq_ignore_ascii_case("fullderiv"))
            {
                ValueFact::proven(
                    ValueKindFact::Numeric(runmat_types::NumericFact {
                        class: NumericClass::Double,
                        domain: NumericDomain::Real,
                    }),
                    ShapeFact::Scalar,
                    runmat_types::StorageFact::Dense,
                )
            } else {
                unknown()
            }
        }
        Some(input)
            if !matches!(
                &input.kind,
                ValueKindFact::Unknown | ValueKindFact::Object(_)
            ) =>
        {
            diagnostics.push(argument_error(
                "RM-DL-SOFTMAX-INPUT",
                "expected a floating matrix, information code, or dlarray",
                0,
            ));
            unknown()
        }
        _ => unknown(),
    };
    finish_fixed(entry, request, result, diagnostics)
}

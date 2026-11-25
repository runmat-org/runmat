use crate::catalog::inference::{argument_error, finish_fixed, intrinsic_half_fact};
use crate::*;
use runmat_types::{
    standard, CallInference, CallRequest, EffectKind, ExecutionStackRequirement, ResidencyFact,
    ShapeFact, StorageFact, ValueKindFact,
};

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "Y = half(X)",
        inputs: &[BuiltinParamDescriptor {
            name: "X",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Dense host numeric or logical scalar or array, including complex data.",
        }],
        outputs: &[BuiltinParamDescriptor {
            name: "Y",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "A half object with the original array dimensions and complexity.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.HALF.INVALID_INPUT",
            identifier: Some("RunMat:half:InvalidInput"),
            when: "The input is not an admitted dense host value or the call has invalid arity.",
            message: "Expected one dense logical, single, double, integer or issued half value.",
        },
        BuiltinErrorDescriptor {
            code: "RM.HALF.ALLOCATION",
            identifier: Some("RunMat:half:HostAllocation"),
            when: "The selected host cannot admit the result's binary16 storage.",
            message: "Cannot allocate the half value.",
        },
    ],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let shape = match request.arguments.as_slice() {
        [input] => {
            let host_class = match &input.kind {
                ValueKindFact::Numeric(_) | ValueKindFact::Logical | ValueKindFact::Unknown => true,
                ValueKindFact::Object(object) => object
                    .runtime_class
                    .as_ref()
                    .is_none_or(|class| class.is(standard::HALF)),
                _ => false,
            };
            if !host_class
                || input.storage == StorageFact::Sparse
                || matches!(
                    input.residency,
                    ResidencyFact::Device { .. } | ResidencyFact::Remote { .. }
                )
            {
                diagnostics.push(argument_error(
                    "RM.HALF.INVALID_INPUT",
                    "expected a dense host numeric, logical or half value",
                    0,
                ));
            }
            input.shape.clone()
        }
        _ => {
            diagnostics.push(argument_error(
                "RM.HALF.INVALID_INPUT",
                "expected one input",
                0,
            ));
            ShapeFact::Unknown
        }
    };
    finish_fixed(entry, request, intrinsic_half_fact(shape), diagnostics)
}

pub const HALF_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "half" },
    category: "math/elementwise",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("half"),
        slug: Some("half"),
        summary: "Convert a dense host value to half precision.",
        description: "Use `Y = half(X)` to convert a dense logical, single, double, integer, or half value. Scalars and arrays retain their dimensions. Complex inputs retain both components, even when the imaginary component rounds to zero.",
        keywords: &["half precision", "binary16", "conversion"],
        related: &["cast", "single", "double", "eps", "realmin", "realmax", "flintmax", "reshape"],
        sections: &[BuiltinDocumentationSection {
            heading: "Conversion and storage",
            paragraphs: &[
                "Conversion rounds directly to IEEE 754 binary16, with ties to even. It preserves signed zero and subnormals and rounds overflow to signed infinity. Pass a half value back to `half` to retain its stored components. Use `single` or `double` to widen it, or use `logical` or a fixed-width integer conversion to change its class. `cast(X, \"half\")` and `cast(X, \"like\", H)` convert through the same constructor.",
                "Create half arrays with `zeros`, `ones`, `eye`, `nan`, and `inf`. Pass `'half'` as the class or use `'like'` with a half prototype to preserve its complexity. For an empty half array, use `half.empty` or supply a shape, such as `half.empty(0, 3)`.",
                "Use `eps(\"half\")`, `realmin(\"half\")`, `realmax(\"half\")`, and `flintmax(\"half\")` for scalar limits. These functions also accept a half prototype with `like`. Use `eps(H)` for the spacing at each value in a half array.",
                "The constructor does not gather device values or materialize sparse arrays. MAT files and workspace transport do not yet persist this class. Math support is limited to operations with an explicit half implementation.",
                "Elementwise arithmetic (`+`, `-`, `.*`, `./`, `.\\` and `plus`, `minus`, `times`, `rdivide`, `ldivide`) accepts two half operands, or a half operand with a single or double operand, real or complex, with implicit expansion. The single or double operand is first rounded to half, and the result is half. Each result component is computed exactly or correctly rounded and then rounded once to half, so `half(1) ./ half(3)` equals `half(1/3)`. Overflow gives signed infinity and `0 ./ 0` gives NaN. Combining half with logical values (as the MathWorks half reference states), integer classes or text raises the operation's `InvalidInput` error, such as `RunMat:times:InvalidInput`.",
            ],
        }],
        examples: &[BuiltinExample {
            id: "convert",
            title: "Convert and widen a row",
            program: "H = half([1, 2]);\nY = double(H);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isa(H, 'half')); assert(isequal(Y, [1, 2]));",
            },
        }],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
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
    integer_capabilities: &[BuiltinIntegerCapabilityDescriptor {
        form: "Y = half(integer_X)",
        inputs: &[BuiltinIntegerInputCapability {
            name: "X",
            classes: &ALL_INTEGER_CLASSES,
            availability: BuiltinIntegerInputAvailability::Documented,
            scalar_double: BuiltinIntegerScalarDoubleRule::NotApplicable,
            notes: "Use the exact original integer value to classify binary16 overflow.",
        }],
        computation_domain: BuiltinIntegerComputationDomain::FloatingPoint,
        output_class: BuiltinIntegerOutputClassRule::FunctionSpecific,
        overflow: BuiltinIntegerOverflowRule::NotApplicable,
        backend: BuiltinIntegerBackendRule::HostOnly,
        overload: BuiltinIntegerOverloadKind::ElementwiseShapePreserving,
        notes: "Round finite integer values to binary16 and return signed infinity on binary16 overflow.",
    }],
    integer_audit: None,
    suppress_auto_output: false,
};

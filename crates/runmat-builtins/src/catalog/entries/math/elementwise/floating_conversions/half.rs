use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::{
    standard, CallInference, CallRequest, EffectKind, ExecutionStackRequirement, ObjectFact,
    ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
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
    // The payload is a binary16 intrinsic carried by an object, not one of
    // the Tensor dtypes. Give inference its class and shape without promising
    // ordinary numeric tensor layout, serialization, or provider placement.
    let mut output = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(standard::HALF.owned()),
            properties_complete: false,
            properties: Default::default(),
            handle_semantics: Some(false),
        }),
        shape,
        StorageFact::Opaque,
    );
    output.residency = ResidencyFact::Host;
    finish_fixed(entry, request, output, diagnostics)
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
        related: &["single", "double", "reshape"],
        sections: &[BuiltinDocumentationSection {
            heading: "Conversion and storage",
            paragraphs: &[
                "Conversion rounds directly to IEEE 754 binary16, with ties to even. It preserves signed zero and subnormals and rounds overflow to signed infinity. Use `single` or `double` to widen the result for operations without half support.",
                "The constructor does not gather device values or materialize sparse arrays. MAT files and workspace transport do not yet persist this class. Math support is limited to operations with an explicit half implementation.",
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

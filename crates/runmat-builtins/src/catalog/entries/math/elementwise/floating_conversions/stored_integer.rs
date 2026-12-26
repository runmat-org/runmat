use crate::catalog::inference::{argument_error, finish_fixed, is_intrinsic_half};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, EffectKind, ExecutionStackRequirement, NumericFact,
    ValueFact, ValueKindFact,
};

const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a storedInteger reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/fixedpoint/ref/embedded.fi.storedinteger.html",
    ),
};

const HALF_REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a half reference (storedInteger among the half functions)",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/fixedpoint/ref/half.html",
    ),
};

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "storedInteger runtime owner",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/elementwise/floating_conversions/stored_integer.rs"),
};

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "y = storedInteger(a)",
        inputs: &[BuiltinParamDescriptor {
            name: "a",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Half or built-in integer scalar, vector, matrix or N-D array, real or complex.",
        }],
        outputs: &[BuiltinParamDescriptor {
            name: "y",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Stored integers with the size of a: uint16 binary16 encodings for half, the values themselves for built-in integers.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.STOREDINTEGER.INVALID_INPUT",
            identifier: Some("RunMat:storedInteger:InvalidInput"),
            when: "a is not half or a built-in integer class (for example double, single, logical or char).",
            message: "Input must be a half or built-in integer value.",
        },
        BuiltinErrorDescriptor {
            code: "RM.STOREDINTEGER.TOO_MANY_OUTPUTS",
            identifier: Some("RunMat:storedInteger:TooManyOutputs"),
            when: "More than one output is requested.",
            message: "storedInteger returns one output.",
        },
    ],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        return crate::catalog::inference::finish_positional(
            entry,
            request,
            ValueFact::unknown(DynamicReason::RuntimeValue),
        );
    }
    let mut diagnostics = Vec::new();
    let output = match request.arguments.as_slice() {
        [source] if is_intrinsic_half(source) => {
            // A complex half gives a complex uint16 result; the half fact
            // does not carry complexity, so only the shape is proven.
            let mut output = ValueFact::unknown(DynamicReason::Unspecified);
            output.shape = source.shape.clone();
            output
        }
        [source] => match &source.kind {
            ValueKindFact::Numeric(NumericFact { class, .. })
                if class.integer_class().is_some() =>
            {
                let mut output = source.clone();
                output.residency = runmat_types::ResidencyFact::Host;
                output
            }
            ValueKindFact::Numeric(_)
            | ValueKindFact::Logical
            | ValueKindFact::Character
            | ValueKindFact::String
            | ValueKindFact::Cell(_) => {
                diagnostics.push(argument_error(
                    "RM.STOREDINTEGER.INVALID_INPUT",
                    "input must be a half or built-in integer value",
                    0,
                ));
                ValueFact::unknown(DynamicReason::Unspecified)
            }
            _ => ValueFact::unknown(DynamicReason::Unspecified),
        },
        _ => ValueFact::unknown(DynamicReason::Unspecified),
    };
    finish_fixed(entry, request, output, diagnostics)
}

pub const STORED_INTEGER_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "storedInteger",
    },
    category: "math/elementwise",
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("storedInteger"),
        slug: Some("storedinteger"),
        summary: "Get the stored integer of a half or integer value.",
        description: "`y = storedInteger(a)` returns the integer that `a` stores, as a built-in integer class with the size of `a`. For half input that integer is the IEEE 754 binary16 encoding, returned as `uint16`.",
        keywords: &["storedInteger", "stored integer", "half", "binary16", "bit pattern", "fixed point"],
        related: &["half", "typecast", "uint16", "cast"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Half input",
                paragraphs: &[
                    "A half value stores its 16-bit binary16 encoding: 1 sign bit, 5 exponent bits and 10 fraction bits. `storedInteger` returns that encoding as `uint16`, so `storedInteger(half(1))` is `15360` (`0x3C00`) and `storedInteger(half(-2))` is `49152` (`0xC000`). The result equals `typecast(a, \"uint16\")` reshaped to the size of `a`.",
                    "A complex half array gives a complex `uint16` array whose real and imaginary parts are the encodings of the real and imaginary parts.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Integer input",
                paragraphs: &[
                    "The stored integer of a fixed-point value with fraction length 0 is the value itself. A built-in integer array is such a value, with word length equal to its class width, so `storedInteger` returns it unchanged and in its own class: `storedInteger(int8(-5))` is `int8(-5)`. The output class follows the word-length rule of the reference: 8-bit values give int8 or uint8, 16-bit give int16 or uint16, 32-bit give int32 or uint32 and 64-bit give int64 or uint64.",
                    "RunMat has no `fi` class. Double, single, logical, char and other inputs raise `RunMat:storedInteger:InvalidInput`. A gpuArray input is gathered and the result is a host array.",
                ],
            },
        ],
        examples: &[
            BuiltinExample {
                id: "half",
                title: "Read the binary16 encodings of half values",
                program: "a = half([1 -2 0.5 Inf]);\ny = storedInteger(a);",
                display_output: Some("y = uint16([15360 49152 14336 31744])"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isa(y, 'uint16') && isequal(y, uint16([15360 49152 14336 31744])));",
                },
            },
            BuiltinExample {
                id: "integer",
                title: "Integers store themselves",
                program: "y = storedInteger(int16([-300 7]));",
                display_output: Some("y = int16([-300 7])"),
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isa(y, 'int16') && isequal(y, int16([-300 7])));",
                },
            },
        ],
        example_exemption: None,
        faqs: &[],
        links: &[REFERENCE, HALF_REFERENCE, SOURCE],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[SOURCE],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "fma and storedInteger through the compiled VM",
                location: "crates/runmat-vm/tests/functions.rs::compiled_fma_and_stored_integer",
            }],
            notes: &["Reviewed against the MathWorks storedInteger reference (www.mathworks.com/help/fixedpoint/ref/embedded.fi.storedinteger.html, R2026a): the one syntax, output size equal to the input size, complex support, and the word-length-to-class table; and against the half reference, which lists storedInteger among the half functions. RunMat has no fi class: half (binary16 encoding as uint16) and built-in integers (fraction length 0) are the inputs."],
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
        residency: BuiltinResidencyPolicy::GatherToHost,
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

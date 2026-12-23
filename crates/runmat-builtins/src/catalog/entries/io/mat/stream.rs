use crate::*;
use runmat_types::{EffectKind, ExecutionStackRequirement};
const fn entry(
    name: &'static str,
    documentation: BuiltinDocumentation,
    descriptor: &'static BuiltinDescriptor,
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        audience: crate::BuiltinCatalogAudience::Public,
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        identity: BuiltinCatalogIdentity { name },
        category: "io/mat",
        documentation,
        descriptor,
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
            accelerator: BuiltinAcceleratorPolicy::Optional,
            residency: BuiltinResidencyPolicy::GatherToHost,
            fusion: BuiltinFusionPolicy::Boundary,
            distributed: BuiltinDistributedPolicy::MaterializeArguments,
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
}
use runmat_types::{
    CallInference, CallRequest, NumericClass, NumericDomain, NumericFact, ResidencyFact, ShapeFact,
    StorageFact, ValueFact, ValueKindFact,
};
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use crate::catalog::inference::{argument_error, finish_fixed_outputs};
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 1 {
        diagnostics.push(argument_error(
            "RM-STREAM-ARITY",
            "Expected one argument",
            request.arguments.len().saturating_sub(1),
        ));
    }
    let result = if entry.identity.name == "getByteStreamFromArray" {
        let mut value = ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::UInt8,
                domain: NumericDomain::Real,
            }),
            ShapeFact::from(vec![Some(1), None]),
            StorageFact::Dense,
        );
        value.residency = ResidencyFact::Host;
        value
    } else {
        ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue)
    };
    finish_fixed_outputs(entry, request, vec![result], diagnostics)
}
const ARRAY: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A value supported by durable storage.",
};
const BYTES: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "bytes",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "RunMat uint8 stream.",
};
pub const GET_BYTE_STREAM_FROM_ARRAY_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "bytes = getByteStreamFromArray(A)",
        inputs: &[ARRAY],
        outputs: &[BYTES],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};
pub const GET_BYTE_STREAM_FROM_ARRAY_CATALOG_ENTRY: BuiltinCatalogEntry = entry("getByteStreamFromArray",
BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("getByteStreamFromArray"),
    slug: Some("getByteStreamFromArray"),
    summary: "Encode a value as a uint8 row vector.",
    description: "Use the pair to preserve value types and dimensions in memory. The byte format is specific to RunMat. Use MAT files for exchange with MATLAB.",
    keywords: &[
        "getByteStreamFromArray",
        "serialization"
    ],
    related: &[
        "getArrayFromByteStream"
    ],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Storage",
            paragraphs: &[
                "The stream uses the durable value format. Session resources and callable handles cannot be saved."
            ]
        }
    ],
    examples: &[
        BuiltinExample {
            id: "getByteStreamFromArray-round-trip",
            title: "Restore an integer array",
            program: "A = int32([1 2]); bytes = getByteStreamFromArray(A); B = getArrayFromByteStream(bytes);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isa(bytes,'uint8') && isequal(A,B));"
            }
        }
    ],
    example_exemption: None,
    faqs: &[
    ],
    links: &[
        BuiltinDocumentationLink {
            label: "getArrayFromByteStream",
            target: BuiltinDocumentationLinkTarget::Builtin("getArrayFromByteStream")
        }
    ],
    media: &[
    ],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[
            BuiltinDocumentationLink {
                label: "Value streams",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/mat/stream.rs")
            }
        ],
        verification: &[
            BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Restore structure fields",
                location: "builtins::io::mat::load::tests::level5_struct_arrays_read_and_write_element_major_reference_bytes"
            }
        ],
        notes: &[
        ]
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial)
},
&GET_BYTE_STREAM_FROM_ARRAY_DESCRIPTOR);
pub const GET_ARRAY_FROM_BYTE_STREAM_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "A = getArrayFromByteStream(bytes)",
        inputs: &[BYTES],
        outputs: &[ARRAY],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};
pub const GET_ARRAY_FROM_BYTE_STREAM_CATALOG_ENTRY: BuiltinCatalogEntry = entry("getArrayFromByteStream",
BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("getArrayFromByteStream"),
    slug: Some("getArrayFromByteStream"),
    summary: "Restore a value from a RunMat uint8 vector.",
    description: "Use the pair to preserve value types and dimensions in memory. The byte format is specific to RunMat. Use MAT files for exchange with MATLAB.",
    keywords: &[
        "getArrayFromByteStream",
        "serialization"
    ],
    related: &[
        "getByteStreamFromArray"
    ],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Storage",
            paragraphs: &[
                "The stream uses the durable value format. Session resources and callable handles cannot be saved."
            ]
        }
    ],
    examples: &[
        BuiltinExample {
            id: "getArrayFromByteStream-round-trip",
            title: "Restore an integer array",
            program: "A = int32([1 2]); bytes = getByteStreamFromArray(A); B = getArrayFromByteStream(bytes);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isa(bytes,'uint8') && isequal(A,B));"
            }
        }
    ],
    example_exemption: None,
    faqs: &[
    ],
    links: &[
        BuiltinDocumentationLink {
            label: "getByteStreamFromArray",
            target: BuiltinDocumentationLinkTarget::Builtin("getByteStreamFromArray")
        }
    ],
    media: &[
    ],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[
            BuiltinDocumentationLink {
                label: "Value streams",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/mat/stream.rs")
            }
        ],
        verification: &[
            BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Restore structure fields",
                location: "builtins::io::mat::load::tests::level5_struct_arrays_read_and_write_element_major_reference_bytes"
            }
        ],
        notes: &[
        ]
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial)
},
&GET_ARRAY_FROM_BYTE_STREAM_DESCRIPTOR);

use super::info::GPU_INFO_CATALOG_ENTRY;
use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::{CallInference, CallRequest, ResidencyFact, ValueFact, ValueKindFact};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&CAN_USE_GPU_CATALOG_ENTRY];

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "tf = canUseGPU()",
        inputs: &[],
        outputs: &[BuiltinParamDescriptor {
            name: "tf",
            ty: BuiltinParamType::LogicalArray,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "A logical scalar indicating whether the current execution can use a GPU.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM-CAN-USE-GPU-ARGUMENT",
        identifier: Some("RunMat:canUseGPU:InvalidArgument"),
        when: "The call supplies an input or requests multiple outputs.",
        message: "canUseGPU: expected no inputs and at most one output",
    }],
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("canUseGPU"),
    slug: Some("canUseGPU"),
    summary: "Check whether the current execution can use a GPU.",
    description: "Use `tf = canUseGPU` before choosing a GPU code path. `canUseGPU()` is equivalent. The result is a logical scalar: true when the current session can use a healthy GPU for computation, false otherwise.",
    keywords: &["gpu", "availability", "accelerator"],
    related: &["gpuArray", "gpuDevice", "gpuInfo"],
    sections: &[BuiltinDocumentationSection {
        heading: "Device and execution policy",
        paragraphs: &[
            "The check uses the same device selection and worker assignment as gpuArray. It returns false while the session has deselected its device. A backend explicitly identified as a CPU fallback does not count as a GPU.",
            "The result describes availability at the time of the call. Device loss or a later resource limit can still prevent a GPU operation.",
        ],
    }],
    examples: &[BuiltinExample {
        id: "can-use-gpu",
        title: "Check whether to use the GPU",
        program: "tf = canUseGPU;",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(islogical(tf) && isscalar(tf));",
        },
    }],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Session availability query",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/acceleration/gpu/gpudevice/availability.rs"),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "Provider ownership and lease checks",
            location: "crates/runmat-runtime/src/builtins/acceleration/gpu/gpudevice/tests.rs",
        }],
        notes: &[],
    },
    status: Some(BuiltinDocumentationStatus::Stable),
    ..GPU_INFO_CATALOG_ENTRY.documentation
};

pub const CAN_USE_GPU_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "canUseGPU" },
    descriptor: &DESCRIPTOR,
    documentation: DOCUMENTATION,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Complete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        ..GPU_INFO_CATALOG_ENTRY.contract
    },
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "The function accepts no inputs and returns a logical scalar.",
    }),
    ..GPU_INFO_CATALOG_ENTRY
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = if request.arguments.is_empty() {
        Vec::new()
    } else {
        vec![argument_error(
            "RM-CAN-USE-GPU-ARGUMENT",
            "canUseGPU expects no inputs",
            0,
        )]
    };
    let mut output = ValueFact::scalar(ValueKindFact::Logical);
    output.residency = ResidencyFact::Host;
    finish_fixed(entry, request, output, diagnostics)
}

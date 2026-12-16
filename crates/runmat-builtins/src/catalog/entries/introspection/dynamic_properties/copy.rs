use crate::*;
use runmat_types::*;

pub const COPY_ERROR_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.COPY.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:copy:TooManyOutputs"),
    when: "More than one copy output is requested.",
    message: "copy: expected at most one output.",
};
pub const COPY_ERROR_TARGET: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.COPY.INVALID_TARGET",
    identifier: Some("RunMat:copy:InvalidTarget"),
    when: "The target is not a live Copyable handle.",
    message: "copy: expected a live matlab.mixin.Copyable object.",
};
pub const COPY_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "result = copy(obj)",
        inputs: &[BuiltinParamDescriptor {
            name: "obj",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Live Copyable handle.",
        }],
        outputs: &[BuiltinParamDescriptor {
            name: "result",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Independent handle of the same class.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[COPY_ERROR_TARGET, COPY_ERROR_OUTPUTS],
};
const COPY_INTEGER_AUDIT: BuiltinIntegerAuditDescriptor = BuiltinIntegerAuditDescriptor {
    kind: BuiltinIntegerAuditKind::NotApplicable,
    canonical_builtin: None,
    notes: "The input is a handle. Stored integer properties retain their exact representation.",
};
const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("copy"), slug: Some("copy"),
    summary: "Create a shallow copy of a Copyable handle.",
    description: "Use `result = copy(obj)` to create a separate handle of the same class. Assignments to stored properties on the copy leave the original properties unchanged. Handle-valued properties still refer to the same nested objects.",
    keywords: &["copy","handle","matlab.mixin.Copyable"], related: &["isvalid"],
    example_exemption: Some("Requires a class file deriving from matlab.mixin.Copyable."),
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Handle operations", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/introspection/dynamicprops/operations.rs") }],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Handle aliases and shallow copies", location: "crates/runmat-core/src/tests.rs::execute_path_request_preserves_handle_alias_semantics_for_sibling_classdef" }],
        notes: &[],
    },
    status: Some(BuiltinDocumentationStatus::Partial),
    ..BuiltinDocumentation::EMPTY
};
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let input = request.arguments.first();
    let mut contract = CallContract::fixed(vec![input
        .cloned()
        .unwrap_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue))]);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    if request.arguments.len() != 1
        || !matches!(
            input.map(|v| &v.kind),
            Some(
                ValueKindFact::Unknown
                    | ValueKindFact::Object(ObjectFact {
                        handle_semantics: None | Some(true),
                        ..
                    })
            )
        )
    {
        result
            .diagnostics
            .push(crate::catalog::inference::argument_error(
                "RM-COPY-TARGET",
                "Expected one Copyable handle",
                0,
            ));
    }
    result
}
pub const COPY_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "copy" },
    category: "introspection",
    documentation: DOCUMENTATION,
    descriptor: &COPY_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            runmat_types::EffectKind::MaySuspend,
            runmat_types::EffectKind::MayThrow,
            runmat_types::EffectKind::Unknown,
        ],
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
        execution_stack: runmat_types::ExecutionStackRequirement::Process,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: Some(&COPY_INTEGER_AUDIT),
    suppress_auto_output: false,
};

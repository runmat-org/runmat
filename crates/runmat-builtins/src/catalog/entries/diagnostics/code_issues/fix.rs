use crate::catalog::inference::finish_fixed_outputs;
use crate::*;
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, DynamicReason, EffectKind, ObjectFact,
    ValueFact, ValueKindFact,
};

const INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "report",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "A live codeIssues report.",
    },
    BuiltinParamDescriptor {
        name: "selection",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Check IDs or rows of the report's Issues table.",
    },
    BuiltinParamDescriptor {
        name: "files",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Optional,
        default: None,
        description: "Files from the report for a check-ID selection.",
    },
];

const OUTPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "status",
        description: "A refreshed codeIssues report.",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Optional,
        default: None,
    },
    BuiltinParamDescriptor {
        name: "results",
        description: "A table of outcomes for the selected findings.",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Optional,
        default: None,
    },
];

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let object = |class: &str| {
        ValueFact::scalar(ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(class.into()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        }))
    };
    finish_fixed_outputs(
        entry,
        request,
        vec![
            object("codeIssues"),
            ValueFact::unknown(DynamicReason::RuntimeValue),
        ],
        vec![],
    )
}

pub(super) const ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "codeIssues.fix" },
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "[status, results] = fix(report, selection, files)",
            inputs: INPUTS,
            outputs: OUTPUTS,
        }],
        completion_policy: BuiltinCompletionPolicy::HiddenInternal,
        output_mode: BuiltinOutputMode::ByRequestedOutputCount,
        errors: &[BuiltinErrorDescriptor {
            code: "RM-REPORT-FIX-INPUT",
            identifier: Some("RunMat:CodeAnalyzer:InvalidFixRequest"),
            when: "The report, issue selection, file list or output count is invalid.",
            message: "invalid analyzer fix request",
        }],
    },
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("codeIssues.fix"),
        slug: Some("codeissues-fix"),
        summary: "Apply selected fixes from a checked source report.",
        description: "Internal method target for codeIssues fix.",
        keywords: &["source analysis", "code analyzer", "automatic fixes"],
        example_exemption: Some("The codeIssues documentation describes this hidden method target and the compiled analyzer fixture calls its public forms."),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        semantic_kind: BuiltinSemanticKind::Filesystem,
        effects: &[
            EffectKind::EnvironmentRead, EffectKind::FilesystemRead, EffectKind::FilesystemWrite,
            EffectKind::Clock, EffectKind::HostCallback, EffectKind::MaySuspend, EffectKind::MayThrow,
        ],
        capabilities: &[CapabilityRequirement::HostRuntime, CapabilityRequirement::Filesystem],
        ..super::super::checkcode::CHECKCODE_CATALOG_ENTRY.contract
    },
    integer_capabilities: &[],
    integer_audit: None,
    ..super::super::checkcode::CHECKCODE_CATALOG_ENTRY
};

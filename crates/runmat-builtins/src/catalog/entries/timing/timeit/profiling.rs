//! Session profiling controls and HTML export contracts.

use crate::*;
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, DynamicReason, EffectKind,
    ExecutionStackRequirement, ValueFact,
};

const OPTIONS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "actionAndOptions",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Profiler action and optional history or timer settings.",
}];
const STATUS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "status",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Structure with the selected session's profiler status and settings.",
}];
const REPORT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "profinfo",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Profiler statistics structure containing a FunctionTable.",
};
const FOLDER: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "foldername",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Directory that will contain the HTML report.",
};

const PROFILE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "profile action [options]",
            inputs: OPTIONS,
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "s = profile('status')",
            inputs: OPTIONS,
            outputs: STATUS,
        },
    ],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};
const PROFSAVE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "profsave(profinfo)",
            inputs: &[REPORT],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "profsave(profinfo,foldername)",
            inputs: &[REPORT, FOLDER],
            outputs: &[],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};

fn infer_profile(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let outputs = if request.outputs.requested.known_count() == Some(0) {
        vec![]
    } else {
        vec![ValueFact::unknown(DynamicReason::RuntimeValue)]
    };
    crate::catalog::inference::finish_fixed_outputs(entry, request, outputs, vec![])
}

fn infer_profsave(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_fixed_outputs(entry, request, vec![], vec![])
}

const PLACEMENT: BuiltinPlacementContract = BuiltinPlacementContract {
    preparation: BuiltinOperandPreparation::RuntimeOwned,
    portability: BuiltinPortability::NativeOnly,
    accelerator: BuiltinAcceleratorPolicy::Forbidden,
    residency: BuiltinResidencyPolicy::Host,
    fusion: BuiltinFusionPolicy::Boundary,
    distributed: BuiltinDistributedPolicy::Unsupported,
};
const LINK: BuiltinLinkContract = BuiltinLinkContract {
    reachability: BuiltinReachability::Always,
    policy: BuiltinLinkPolicy::HostRuntime,
    execution_stack: ExecutionStackRequirement::Any,
    artifact_dependencies: &[],
};

pub(super) const PROFILE: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "profile" },
    category: "timing",
    documentation: PROFILE_DOCS,
    descriptor: &PROFILE_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_profile)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::Clock,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[CapabilityRequirement::HostRuntime],
    },
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};

pub(super) const PROFSAVE: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "profsave" },
    category: "timing",
    documentation: PROFSAVE_DOCS,
    descriptor: &PROFSAVE_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_profsave)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::Clock,
            EffectKind::FilesystemWrite,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[
            CapabilityRequirement::HostRuntime,
            CapabilityRequirement::Filesystem,
        ],
    },
    placement: PLACEMENT,
    link: LINK,
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};

const PROFILE_DOCS: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("profile"),
    slug: Some("profile"),
    summary: "Inspect and control the session profiler.",
    description: "Use `s = profile('status')` to read the profiler state. Standard native sessions can start, pause, resume, and clear measurements.",
    keywords: &["profiler", "timing", "performance"],
    related: &["profsave", "timeit"],
    sections: &[BuiltinDocumentationSection {
        heading: "Profiler controls",
        paragraphs: &[
            "`profile on` starts fresh measurements. `profile off` stops collecting. `profile resume` continues the retained collection. `profile clear` stops and discards it.",
            "Use `-history`, `-timestamp`, or `-nohistory` to choose history capture, and `-historysize N` to set the event limit. Set options before collecting or after stopping. The native performance timer is supported.",
            "An ordinary native session admits up to 65,536 invocations and 65,536 line records. The default history setting is 5,000,000 events. If the invocation or line budget fills, recording stops and the program keeps running.",
            "The full `profile('info')` report and `profile viewer` are unavailable. Assign the `status` result to a variable.",
        ],
    }],
    examples: &[BuiltinExample {
        id: "show-profiler-status",
        title: "Read the profiler state",
        program: "s = profile('status');",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::NativeFilesystem,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isfield(s, 'ProfilerStatus'));",
        },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[],
    media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: &[], verification: &[], notes: &[] },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

const PROFSAVE_DOCS: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("profsave"),
    slug: Some("profsave"),
    summary: "Write a supplied profiler report to HTML.",
    description: "Pass a report structure with a FunctionTable to write a summary and one HTML page for each function. The default destination is profile_results in the current folder.",
    keywords: &["profiler", "report", "html"],
    related: &["profile"],
    sections: &[BuiltinDocumentationSection {
        heading: "Save a report",
        paragraphs: &[
            "The function reads FunctionName, NumCalls, and TotalTime. Function pages show any supplied ExecutedLines, Parents, and Children. Each relationship Index refers to a one-based FunctionTable row. The exporter does not read source files named in the report.",
            "The destination requires an unrestricted workspace and a filesystem with atomic replacement. The exporter accepts up to 4,096 functions and 16 MiB of HTML.",
            "Saving the current profiler without a supplied report is unavailable.",
        ],
    }],
    examples: &[],
    example_exemption: Some("The native filesystem publication fixture checks the summary and its linked detail pages."),
    faqs: &[],
    links: &[],
    media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: &[], verification: &[], notes: &[] },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

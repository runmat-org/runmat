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
const INFO: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "p",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Profiler results: FunctionTable, FunctionHistory, ClockPrecision, ClockSpeed, Name and Overhead.",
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
            label: "p = profile('info')",
            inputs: OPTIONS,
            outputs: INFO,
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
            label: "profsave",
            inputs: &[],
            outputs: &[],
        },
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
    crate::catalog::inference::finish_fixed_outputs(
        entry,
        request,
        vec![],
        if entry
            .descriptor
            .accepts_input_count(request.arguments.len())
        {
            vec![]
        } else {
            vec![crate::catalog::inference::argument_error(
                "RM.PROFSAVE.ARITY",
                "profsave accepts optional profile data and a destination folder",
                2,
            )]
        },
    )
}

const PLACEMENT: BuiltinPlacementContract = BuiltinPlacementContract {
    preparation: BuiltinOperandPreparation::RuntimeOwned,
    portability: BuiltinPortability::NativeAndWasm,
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
            EffectKind::FilesystemWrite,
            EffectKind::Clock,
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
    summary: "Measure where code spends its time.",
    description: "`profile on` starts collecting function call counts, times and executed lines. `p = profile('info')` stops collecting and returns the results; `profile viewer` stops and shows them as an HTML report.",
    keywords: &["profiler", "timing", "performance", "FunctionTable", "FunctionHistory"],
    related: &["profsave", "timeit", "tic", "toc"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Actions",
            paragraphs: &[
                "`profile on` clears earlier statistics and starts collecting. `profile resume` starts again without clearing them. `profile off` stops. `profile clear` stops and clears the statistics.",
                "`p = profile('info')` stops the profiler and returns the results. `s = profile('status')` returns ProfilerStatus ('on' or 'off'), DetailLevel ('mmex'), Timer, HistoryTracking ('on', 'off' or 'timestamp') and HistorySize.",
                "`profile viewer` stops the profiler and shows the report in the application's viewer: a summary of every function with calls, total time and self time, and a page per function with its parents, the lines where the most time was spent, its children and every executed line. A host without a viewer raises `RunMat:Profiler:ViewerUnavailable`; use `profsave` there.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Options",
            paragraphs: &[
                "`-timestamp` (the default) records every function entry and exit with its time. `-history` records entries and exits without times. `-nohistory` records only the statistics. `-historysize N` sets how many entry and exit events are kept (default 5,000,000); past that limit the other statistics keep being collected.",
                "`-timer 'performance'` (the default) and `-timer 'processor'` measure wall-clock time with the system's monotonic counter. `-timer 'real'` uses the adjustable system time, so changing the system clock affects it. `-timer 'cpu'` measures process CPU time summed across all threads; a `pause` shows little CPU time.",
                "Options can be given with `on` or `resume`, or alone while the profiler is off. Changing options while the profiler is on raises an error; run `profile off` first.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Results",
            paragraphs: &[
                "`p.FunctionTable` is an N-by-1 structure array with one row per called function: CompleteName (file path and function name), FunctionName (a local function includes its main function, as in `main>helper`), FileName (empty for code that is not in a file), Type, NumCalls, TotalTime (seconds, including children), TotalRecursiveTime (always 0, no longer used), Children (Index, NumCalls and TotalTime of each called function), Parents (Index and NumCalls of each caller), ExecutedLines (rows of line number, executions and seconds, sorted by line), IsRecursive (1 or 0) and PartialData.",
                "PartialData is true when the function was replaced (edited or cleared) during profiling, so its row holds data up to that point, or when collection stopped while the function was running.",
                "`p.FunctionHistory` has one column per event: row 1 is 0 for an entry and 1 for an exit, row 2 is the FunctionTable index. With `-timestamp`, rows 3 and 4 hold the seconds and microseconds since the Epoch. With `-nohistory` it is 2-by-0.",
                "ClockPrecision is the resolution of the selected timer in seconds. ClockSpeed is the CPU frequency estimate in Hz where the host reports one (Linux), otherwise 0. Name is 'RunMat'. Overhead is 0.",
                "An ordinary session records up to 65,536 invocations and 65,536 line records. If that budget fills, recording stops and the program keeps running.",
            ],
        },
    ],
    examples: &[BuiltinExample {
        id: "profile-a-function",
        title: "Profile a function and read its call count",
        program: "profile on\nv = arrayfun(@(k) k^2, 1:3);\nfor k = 1:3\n    v(k) = helper(v(k));\nend\np = profile('info');\nnames = {p.FunctionTable.FunctionName};\nrow = p.FunctionTable(strcmp(names, 'helper'));\nfunction y = helper(x)\n    y = x + 1;\nend",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(row.NumCalls == 3);\nassert(size(row.ExecutedLines, 2) == 3);\ns = profile('status');\nassert(strcmp(s.ProfilerStatus, 'off'));",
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
    summary: "Save profiler results as HTML files.",
    description: "`profsave` writes the current profiler results (the same as `profile('info')`) to the profile_results folder in the current folder. `profsave(profinfo)` saves a structure returned earlier by `profile('info')`, and `profsave(profinfo, foldername)` saves it to foldername, creating the folder if needed.",
    keywords: &["profiler", "report", "html"],
    related: &["profile"],
    sections: &[BuiltinDocumentationSection {
        heading: "Saved files",
        paragraphs: &[
            "file0.html is the summary: every function with its calls, total time, self time (total time less the time in its children) and a time bar. fileK.html is the page for FunctionTable row K, with its parents, the lines where the most time was spent, its children and every executed line. The pages link to each other.",
            "profsave reads FunctionName, NumCalls and TotalTime from each row, and Type, FileName, ExecutedLines, Parents and Children when present. Each relationship Index must refer to a FunctionTable row. Names and paths are written as escaped text, and source files named in the report are not read.",
            "Native files are replaced atomically page by page; the summary is written last. A report can hold up to 4,096 functions and 16 MiB of HTML.",
        ],
    }],
    examples: &[BuiltinExample {
        id: "save-profile-results",
        title: "Save profiler results to a folder",
        program: "profile on\ns = sum(sqrt(1:100));\np = profile('info');\nprofsave(p, 'myresults');",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::NativeFilesystem,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isfile(fullfile('myresults', 'file0.html')));",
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

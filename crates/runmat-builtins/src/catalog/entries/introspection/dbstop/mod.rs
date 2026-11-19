use crate::*;

const COMMAND: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "words",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "File, optional location, and optional condition for the breakpoint.",
}];
const SAVED: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "breakpoints",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Structure array containing saved file breakpoint records.",
}];

pub const DBSTOP_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DBSTOP.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:dbstop:TooManyOutputs"),
    when: "The caller requests a return value.",
    message: "dbstop: too many output arguments",
};

pub const DBSTOP_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "dbstop in file [at location] [if expression]",
            inputs: &COMMAND,
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "dbstop(breakpoints)",
            inputs: &SAVED,
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "dbstop if unsuppressed output",
            inputs: &COMMAND,
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "dbstop if warning [identifier]",
            inputs: &COMMAND,
            outputs: &[],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[DBSTOP_ERROR_TOO_MANY_OUTPUTS],
};

fn infer(
    request: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    crate::catalog::inference::finish_fixed_outputs(entry, request, vec![], vec![])
}

pub const DBSTOP_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "dbstop" },
    category: "introspection",
    documentation: DOCUMENTATION,
    descriptor: &DBSTOP_DESCRIPTOR,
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
            runmat_types::EffectKind::EnvironmentRead,
            runmat_types::EffectKind::EnvironmentWrite,
            runmat_types::EffectKind::FilesystemRead,
            runmat_types::EffectKind::MaySuspend,
            runmat_types::EffectKind::MayThrow,
        ],
        capabilities: &[
            runmat_types::CapabilityRequirement::HostRuntime,
            runmat_types::CapabilityRequirement::Filesystem,
        ],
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
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&DBSTOP_CATALOG_ENTRY];

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("dbstop"),
    slug: Some("dbstop"),
    summary: "Pause execution at a selected statement in a saved MATLAB file.",
    description: "Set a breakpoint before running a saved script or function. Use the debugger prompt to continue or quit when execution reaches the breakpoint.",
    keywords: &["dbstop", "breakpoint", "debugger"],
    related: &["dbstack", "dbtype"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Set a file breakpoint",
            paragraphs: &[
                "Run `dbstop in file` to select the first executable statement. Use `dbstop in file at 12` to select line 12 or the next executable line in that body.",
                "Add `if expression` to pause only when the expression is true in the reached frame. The expression must return a logical scalar.",
                "Run the script or call the function. At the `K>>` prompt, enter `dbcont` to continue or `dbquit` to stop the current run.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Current limits",
            paragraphs: &[
                "Breakpoints apply to the saved revision used when you set them. Set the breakpoint again after editing the file.",
                "`dbstop(b)` restores the file breakpoints in a saved structure. It resolves the recorded files and lines again before installing the breakpoints.",
                "Run `dbstop if unsuppressed output` to pause after RunMat displays a statement's value. Output from `disp` and `fprintf` does not trigger this stop. Remove it with `dbclear if unsuppressed output`.",
                "Run `dbstop if warning` to pause when RunMat emits a warning. Add an identifier to stop only on that warning. Warnings disabled by `warning off` do not trigger a stop.",
                "Error, nonfinite-value, and anonymous-function stops are unavailable in this implementation.",
            ],
        },
    ],
    examples: &[BuiltinExample {
        id: "conditional-file-stop",
        title: "Set a conditional breakpoint",
        program: "dbstop in speed.m at 2 if speed > 20",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::NativeFilesystem,
        fixture: BuiltinExampleFixture::Filesystem(BuiltinFilesystemFixture {
            id: BuiltinExampleFixtureId { local_name: "dbstop-file" },
            root: BuiltinFilesystemRoot::IsolatedWorkspace,
            entries: &[BuiltinFilesystemEntry::File {
                relative_path: "speed.m",
                content: BuiltinFixtureContent::Utf8("speed = 22;\nspeed = speed + 1;\n"),
            }],
        }),
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(exist('speed','var') == 0);",
        },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[],
        verification: &[],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

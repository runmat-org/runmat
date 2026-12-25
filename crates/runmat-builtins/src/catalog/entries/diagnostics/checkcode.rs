use crate::catalog::inference::finish_fixed_outputs;
use crate::*;
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, CellFact, DynamicReason, EffectKind,
    ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

const INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "filename",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Source filename, string array, or cell array of character vectors.",
    },
    BuiltinParamDescriptor {
        name: "filenames or options",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Additional filenames or flags such as '-id', '-notok', and '-modcyc'.",
    },
];
const OUTPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor { name: "result", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Optional, default: None, description: "Message structure array, cell array of per-file message arrays, or character vector with '-string'." },
    BuiltinParamDescriptor { name: "filepaths", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Optional, default: None, description: "Absolute file paths in input order, returned as a cell array of character vectors." },
];

pub const CHECKCODE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "[result, filepaths] = checkcode(filename, ...)",
        inputs: INPUTS,
        outputs: OUTPUTS,
    }],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM-CHECKCODE-INPUT",
        identifier: Some("RunMat:CodeAnalyzer:InvalidInput"),
        when: "Invalid source selector, option, or output count.",
        message: "invalid source analyzer input",
    }],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let text = ValueFact::proven(
        ValueKindFact::Character,
        ShapeFact::from(vec![Some(1), None]),
        StorageFact::Dense,
    );
    let paths = ValueFact::proven(
        ValueKindFact::Cell(CellFact {
            element: Box::new(text),
            elements: vec![],
            elements_complete: false,
        }),
        ShapeFact::from(vec![None, Some(1)]),
        StorageFact::Dense,
    );
    finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::unknown(DynamicReason::RuntimeValue), paths],
        if entry
            .descriptor
            .accepts_input_count(request.arguments.len())
        {
            vec![]
        } else {
            vec![crate::catalog::argument_error(
                "RM-CHECKCODE-ARITY",
                "checkcode requires at least one source filename",
                0,
            )]
        },
    )
}

pub const CHECKCODE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "checkcode" },
    category: "diagnostics",
    descriptor: &CHECKCODE_DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("checkcode"),
        slug: Some("checkcode"),
        summary: "Find diagnostics in a MATLAB source file without running it.",
        description: "Call `checkcode('analysis.m')` to print messages. Assign the result to inspect or filter messages in code.",
        keywords: &["source analysis", "diagnostics", "cyclomatic complexity"],
        related: &["codeIssues", "run", "runtests"],
        sections: &[
            BuiltinDocumentationSection { heading: "Check one or more files", paragraphs: &[
                "Pass one filename, several filenames, a string array, or a cell array of character vectors. A bare filename is looked up in the current folder and then on the active search path. With `'-fullpath'`, supply an absolute `.m` path for each input.",
                "The assigned result contains one row per message and the fields `message`, `fix`, `line`, and `column`. For a multiline diagnostic, `line` lists the affected source lines and `column` gives their inclusive column extents in the same order. Add `'-id'` for the RunMat diagnostic ID. For multiple files or a cell input, the first output is a cell array in input order. The optional second output contains the resolved absolute paths in the same order.",
            ] },
            BuiltinDocumentationSection { heading: "Choose which messages to display", paragraphs: &[
                "Use `'-string'` for a character vector and `'-struct'` for structures. Use `'-notok'` to include messages suppressed by `%#ok`. `'-cyc'` and `'-modcyc'` include McCabe or modified cyclomatic complexity.",
                "In the `'-string'` text, each message starts with its location, such as `L 3 (C 1-4): `. A message whose text has several lines, which a configured `messageText` can produce, keeps them together: the continuation lines follow the first line, separated by newlines, with no location prefix.",
                "The rules come from RunMat's shared source checker. Its message IDs and wording can differ from MATLAB's. By default, `checkcode` uses the active project analyzer configuration. Use `'-config=factory'` for the built-in rules or `'-config=analysis.json'` to select a RunMat analyzer configuration file. If the specified configuration cannot be read, RunMat warns and uses the factory rules.",
                "A settings file that ends in `.txt` uses RunMat's own line format, because MATLAB does not document the format of its saved `.txt` settings. Each line is `CHECKID = on`, `CHECKID = off` or, for a check with a limit such as `LLMNC`, `CHECKID = <positive integer>`, which turns the check on with that limit. `%` starts a comment and blank lines are ignored. Check IDs that RunMat does not implement are ignored. Checks that the file does not name keep their factory settings, and no folder configuration applies. For example, `LLMNC = 100` limits lines to 100 characters and `NOPTS = off` turns off the missing-semicolon check. If the file cannot be read, or a line does not follow this format, RunMat shows a warning, which names the line in the second case, and uses the factory rules.",
                "`checkcode` checks `.m` files, Live Scripts (`.mlx`) and apps (`.mlapp`). In a Live Script, text lines are read as comments, so reported line numbers match the Live Editor's numbering.",
            ] },
        ],
        examples: &[BuiltinExample {
            id: "diagnostic-list",
            title: "Get diagnostic text and the checked path",
            program: "[msg, paths] = checkcode('sample.m', '-string', '-id');",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::NativeFilesystem,
            fixture: BuiltinExampleFixture::Filesystem(BuiltinFilesystemFixture {
                id: BuiltinExampleFixtureId { local_name: "analyzer-source" },
                root: BuiltinFilesystemRoot::IsolatedWorkspace,
                entries: &[BuiltinFilesystemEntry::File { relative_path: "sample.m", content: BuiltinFixtureContent::Utf8("answer = ;\n") }],
            }),
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(ischar(msg));\nassert(~isempty(msg));\nassert(numel(paths) == 1);" },
        }],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[EffectKind::EnvironmentRead, EffectKind::FilesystemRead, EffectKind::HostCallback, EffectKind::MaySuspend, EffectKind::MayThrow],
        capabilities: &[CapabilityRequirement::HostRuntime, CapabilityRequirement::Filesystem],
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
    integer_audit: Some(&BuiltinIntegerAuditDescriptor { kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None, notes: "Source selectors and flags are text." }),
    suppress_auto_output: true,
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&CHECKCODE_CATALOG_ENTRY];

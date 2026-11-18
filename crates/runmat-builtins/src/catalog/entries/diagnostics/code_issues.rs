use crate::catalog::inference::finish_fixed;
use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind, ObjectFact, ValueFact, ValueKindFact};

const OUTPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "issues",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Optional,
    default: None,
    description:
        "A read-only codeIssues value containing the analyzed paths and diagnostic tables.",
}];
const INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "names",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description:
            "One file or folder path, a string array, or a cell array of character vectors.",
    },
    BuiltinParamDescriptor {
        name: "Name, Value",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "IncludeSubfolders or CodeAnalyzerConfiguration.",
    },
];

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "issues = codeIssues",
            inputs: &[],
            outputs: OUTPUTS,
        },
        BuiltinSignatureDescriptor {
            label: "issues = codeIssues(names, Name=Value)",
            inputs: INPUTS,
            outputs: OUTPUTS,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM-CODE-ISSUES-INPUT",
        identifier: Some("RunMat:CodeAnalyzer:InvalidIssueRequest"),
        when: "A path, option, or output count is invalid or unsupported.",
        message: "invalid source issue request",
    }],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish_fixed(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some("codeIssues".into()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        })),
        vec![],
    )
}

pub const CODE_ISSUES_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "codeIssues" },
    descriptor: &DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("codeIssues"), slug: Some("codeissues"),
        summary: "Collect source diagnostics in filterable tables.",
        description: "Use `report = codeIssues('src')` to check the `.m` files under a folder. Read `report.Issues` for diagnostics and `report.SuppressedIssues` for findings covered by source directives.",
        keywords: &["source analysis", "code analyzer", "diagnostics"],
        related: &["checkcode", "table"],
        sections: &[
            BuiltinDocumentationSection { heading: "Select what to check", paragraphs: &[
                "Calling `codeIssues` without an argument checks the current folder. You can pass file or folder paths as a string array or a cell array of character vectors. Set `IncludeSubfolders=false` to check only the named folder.",
                "The report records the selected files, the date from the current session clock, and the RunMat release that analyzed them. The issue tables contain the diagnostic ID, message, severity, location, and whether the checker found a fix. Suppressed findings also identify whether a directive covers a line or the file.",
            ] },
            BuiltinDocumentationSection { heading: "Supported inputs", paragraphs: &[
                "The analyzer reads `.m` files and uses RunMat's diagnostic rules. Both `CodeAnalyzerConfiguration='active'` and `'factory'` select the built-in rules. Custom configuration files, Live Scripts and MATLAB apps are not supported yet. The report cannot apply fixes or export itself with MATLAB's object methods yet.",
            ] },
        ],
        examples: &[BuiltinExample {
            id: "check-one-file", title: "Collect issues from one file",
            program: "report = codeIssues('sample.m');\nissues = report.Issues;",
            display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::NativeFilesystem,
            fixture: BuiltinExampleFixture::Filesystem(BuiltinFilesystemFixture {
                id: BuiltinExampleFixtureId { local_name: "issue-source" },
                root: BuiltinFilesystemRoot::IsolatedWorkspace,
                entries: &[BuiltinFilesystemEntry::File { relative_path: "sample.m", content: BuiltinFixtureContent::Utf8("answer = ;\n") }],
            }),
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(istable(issues));\nassert(height(issues) >= 1);" },
        }],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        effects: &[EffectKind::EnvironmentRead, EffectKind::FilesystemRead, EffectKind::Clock, EffectKind::HostCallback, EffectKind::MaySuspend, EffectKind::MayThrow],
        ..super::checkcode::CHECKCODE_CATALOG_ENTRY.contract
    },
    integer_capabilities: &[BuiltinIntegerCapabilityDescriptor {
        form: "report = codeIssues(paths, IncludeSubfolders=flag)",
        inputs: &[BuiltinIntegerInputCapability { name: "IncludeSubfolders", classes: &ALL_INTEGER_CLASSES, availability: BuiltinIntegerInputAvailability::Documented, scalar_double: BuiltinIntegerScalarDoubleRule::Allowed, notes: "Accepts only exact zero or one." }],
        computation_domain: BuiltinIntegerComputationDomain::Structural,
        output_class: BuiltinIntegerOutputClassRule::NotApplicable,
        overflow: BuiltinIntegerOverflowRule::Error,
        backend: BuiltinIntegerBackendRule::HostOnly,
        overload: BuiltinIntegerOverloadKind::ScalarOnly,
        notes: "Integer zero or one controls traversal. It does not affect diagnostics or report metadata types.",
    }],
    integer_audit: None,
    suppress_auto_output: false,
    ..super::checkcode::CHECKCODE_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&CODE_ISSUES_CATALOG_ENTRY];

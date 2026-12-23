use crate::catalog::inference::finish_fixed;
use crate::*;
use runmat_types::{CallInference, CallRequest, EffectKind, ObjectFact, ValueFact, ValueKindFact};

mod export;
mod fix;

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

pub const CODE_ISSUES_FIX_DESCRIPTOR: &BuiltinDescriptor = fix::ENTRY.descriptor;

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
            BuiltinDocumentationSection { heading: "Choose analyzer rules", paragraphs: &[
                "The default `CodeAnalyzerConfiguration='active'` looks for `resources/codeAnalyzerConfiguration.json` beside each source or in an enclosing folder. Use `'factory'` to skip folder settings, or pass a configuration filename to use the same rules for every selected file. A `.txt` filename selects RunMat's line format (`CHECKID = on`, `off` or a positive limit), described on the checkcode page. If the file cannot be read, codeIssues raises `RunMat:CodeAnalyzer:Configuration`. A configured `messageText` with several lines appears in `Description` with its line breaks.",
                "The factory rules report assignments that display their result because they end without a semicolon. `NOPTS` applies in scripts and `NOPRT` applies in functions. Set `enabled` to false for either rule if you want to keep that output.",
                "`GVMIS` warns about `global` declarations by default. Set `enabled` to false to turn it off. Set `enabled` to true for `DAFPV` to report `persistent` declarations. Changing a rule's `severity` changes the report, not whether the code can run.",
                "`AGROW` warns when a variable grows inside a `for`, `while` or `parfor` loop: an assignment past the end (`x(end+1) = v`), a concatenation with the variable itself (`x = [x v]`), or an indexed assignment to a variable that was not assigned before the loop (an empty `[]` or `{}` does not count). Preallocate the variable, for example with `zeros`, to remove the warning. In a `parfor` loop, an indexed assignment such as `z(i) = v` is a sliced output and is not reported; appending past the end and concatenation are.",
                "Use `LLMNC` to limit characters per line, `FCNIL` and `FCNOL` to limit declared function inputs and outputs, `FCNLL` to limit source lines in a function, and `MNCSN` to limit nested control statements. An outermost control statement has nesting level one. Set `enabled` to true and supply a `limit` for each check. Line length takes a positive limit; the other checks also accept zero. Set `severity` and `messageText` to customize the report. A nested configuration inherits unspecified settings from the closest parent unless `baseConfiguration` is `factory`. Unsupported rule definitions produce a configuration error.",
                "To report specific names, add a check ID and set `enabled` to true. For a call such as `abs(x)`, set `rule` to `{\"template\":\"functionCall\",\"functionNames\":\"abs\"}`. For variable declarations, use `variableName` with `variableNames`. Either name list can be a string or an array of strings. The call check uses resolved source calls; strings, comments, array indexing, and dynamically selected functions do not trigger it.",
            ] },
            BuiltinDocumentationSection { heading: "Apply automatic fixes", paragraphs: &[
                "Use `[updated, results] = fix(report, 'NOPTS')` to apply the available fixes for a check. Pass a third argument to limit the fixes to files in `report.Files`, or pass selected rows from `report.Issues` instead of a check ID.",
                "`updated` is a new report. `results` has one row per selected issue, including failures for findings without automatic fixes. Fixes require the report's original session and selected filesystem, with conditional workspace publication. Run `codeIssues` again if the file or provider changed.",
                "Fixes commit one file at a time. If RunMat reports an interrupted fix, an unconfirmed write, or an unavailable updated report, run `codeIssues` again to see which edits are present before retrying.",
                "`NOPTS` and `NOPRT` add missing semicolons. `STRQUOT` replaces a call such as `string('label')` with a double-quoted string literal when the call resolves to the builtin.",
                "Other checks, such as `AGROW`, have no automatic fix: their `Fixability` is `manual`, and `fix` returns a failed result row with the identifier `MATLAB:codeanalyzer:CheckIDHasNoFix`.",
            ] },
            BuiltinDocumentationSection { heading: "Supported inputs", paragraphs: &[
                "Analyze `.m` files, Live Scripts (`.mlx`) and apps (`.mlapp`). A folder selects every such file in it. In a Live Script, text lines are read as comments, so line numbers match the Live Editor's numbering. `fix` changes only `.m` files: it ignores `.mlx` and `.mlapp` files.",
                "In `report.Issues`, `Location`, `Description` and `FullFilename` are string columns. `Severity` (`info`, `warning` or `error`), `Fixability` (`auto` or `manual`) and `CheckID` are categorical columns, so compare them with `==`, for example `report.Issues(report.Issues.CheckID == \"NOPTS\", :)`. `LineStart`, `LineEnd`, `ColumnStart` and `ColumnEnd` are double. `SuppressedIssues` adds a `Suppression` string column after `Description`.",
                "Use `export(report, 'issues.sarif')` to write a report. The SARIF file lists all analyzed files, even ones with no issues.",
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
        links: &[BuiltinDocumentationLink { label: "R2026a analyzer configuration", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/matlab/matlab_env/configure-code-analyzer.html") }],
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
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] =
    &[&CODE_ISSUES_CATALOG_ENTRY, &export::ENTRY, &fix::ENTRY];

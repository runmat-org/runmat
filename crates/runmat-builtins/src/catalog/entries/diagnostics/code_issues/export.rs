use crate::*;
use runmat_types::{infer_call, CallInference, CallRequest, CapabilityRequirement, EffectKind};

const INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "report",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "An existing codeIssues report.",
    },
    BuiltinParamDescriptor {
        name: "filename",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Optional,
        default: None,
        description: "A destination in the selected filesystem.",
    },
    BuiltinParamDescriptor {
        name: "Name, Value",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "FileFormat and SARIF SourceRoot.",
    },
];

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut contract = runmat_types::CallContract::fixed(vec![]);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    if request.arguments.is_empty() {
        result
            .diagnostics
            .push(crate::catalog::inference::argument_error(
                "RM-REPORT-EXPORT-INPUT",
                "export requires a codeIssues report",
                0,
            ));
    }
    result
}

pub(super) const ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "export" },
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "export(report, filename, Name=Value)",
            inputs: INPUTS,
            outputs: &[],
        }],
        completion_policy: BuiltinCompletionPolicy::MethodOnly,
        output_mode: BuiltinOutputMode::Fixed,
        errors: &[BuiltinErrorDescriptor {
            code: "RM-REPORT-EXPORT-INPUT",
            identifier: Some("RunMat:CodeAnalyzer:InvalidReportExport"),
            when: "The report, path, output count or format options are invalid.",
            message: "invalid analyzer report export",
        }],
    },
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("export (codeIssues)"),
        slug: Some("export"),
        summary: "Write an analyzer report as JSON, SARIF, or SonarQube external issues.",
        description: "Use `export(report, 'issues.sarif')` to write the findings from an existing `codeIssues` report. Export doesn't run the analysis again.",
        keywords: &["source analysis", "diagnostic report", "SARIF", "SonarQube"],
        related: &["codeIssues", "checkcode", "jsonencode"],
        sections: &[BuiltinDocumentationSection { heading: "Choose a file format", paragraphs: &[
            "A filename ending in `.json` uses the same encoding as `jsonencode(report)`. A filename ending in `.sarif` uses SARIF 2.1. A named destination with no extension gets `.sarif`; omit the name to write `codeIssues.json`. Set `FileFormat` to `'json'` or `'sarif'` to choose the format explicitly.",
            "For SARIF, set `SourceRoot` to record files under that folder with relative URIs. Other paths remain absolute. The selected filesystem must support staged file replacement.",
            "Use `export(report, 'issues.json', FileFormat='sonarqube')` for the SonarQube generic external-issue format. The file contains active findings with file and line locations. Findings suppressed in the source stay out of the SonarQube report.",
        ] }],
        examples: &[BuiltinExample {
            id: "write-json-report",
            title: "Export a checked file to JSON",
            program: "report = codeIssues('sample.m');\nexport(report, 'issues.json');",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::NativeFilesystem,
            fixture: BuiltinExampleFixture::Filesystem(BuiltinFilesystemFixture {
                id: BuiltinExampleFixtureId { local_name: "export-source" },
                root: BuiltinFilesystemRoot::IsolatedWorkspace,
                entries: &[BuiltinFilesystemEntry::File {
                    relative_path: "sample.m",
                    content: BuiltinFixtureContent::Utf8("answer = 42;\n"),
                }],
            }),
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(exist('issues.json', 'file') == 2);",
            },
        }],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        semantic_kind: BuiltinSemanticKind::Filesystem,
        effects: &[EffectKind::EnvironmentRead, EffectKind::FilesystemWrite, EffectKind::MaySuspend, EffectKind::MayThrow],
        capabilities: &[CapabilityRequirement::Filesystem],
        ..super::super::checkcode::CHECKCODE_CATALOG_ENTRY.contract
    },
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: true,
    ..super::super::checkcode::CHECKCODE_CATALOG_ENTRY
};

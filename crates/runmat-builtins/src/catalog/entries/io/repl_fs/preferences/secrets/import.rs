//! importSecrets.

use super::*;

pub const IMPORTSECRETS_ERROR_ALREADYEXISTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.IMPORTSECRETS.ALREADYEXISTS",
    identifier: Some("RunMat:importSecrets:AlreadyExists"),
    when: "A name exists and Overwrite is false.",
    message: "importSecrets: secret '<name>' already exists",
};
pub const IMPORTSECRETS_ERROR_INVALIDFILE: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.IMPORTSECRETS.INVALIDFILE",
    identifier: Some("RunMat:importSecrets:InvalidFile"),
    when: "A line is not KEY=value.",
    message: "importSecrets: line <n> is not KEY=value",
};
pub const IMPORTSECRETS_ERROR_UNSUPPORTEDFILETYPE: BuiltinErrorDescriptor =
    BuiltinErrorDescriptor {
        code: "RM.IMPORTSECRETS.UNSUPPORTEDFILETYPE",
        identifier: Some("RunMat:importSecrets:UnsupportedFileType"),
        when: "The file is not a .env file.",
        message: "importSecrets: only .env files are supported",
    };
pub const IMPORTSECRETS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "importSecrets(filename)",
            inputs: &[FILE],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "importSecrets(filename, Name=Value)",
            inputs: &[FILE, OPTIONS],
            outputs: &[],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        IMPORTSECRETS_ERROR_ALREADYEXISTS,
        IMPORTSECRETS_ERROR_INVALIDFILE,
        IMPORTSECRETS_ERROR_UNSUPPORTEDFILETYPE,
    ],
};
const IMPORTSECRETS_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("importSecrets"),
    slug: Some("importsecrets"),
    summary: "Store secrets from a .env file.",
    description: "`importSecrets(filename)` reads `KEY=value` lines and stores each value under its key. Blank lines and `#` comments are skipped, values may be quoted, and a later duplicate key wins. `${VAR}` and `${VAR:-default}` expand from earlier keys and then environment variables unless `ExpandVariables=false`; single-quoted values are not expanded. `Overwrite=true` replaces existing secrets; otherwise an existing name is an error raised before anything is stored. `FileType=\"env\"` reads a file with another extension, and `Encoding` accepts UTF-8.",
    keywords: &["importSecrets", "secret", "vault", "credentials"],
    related: RELATED,
    sections: &[BuiltinDocumentationSection { heading: "Sources", paragraphs: &["RunMat reads local files. Remote locations (http, https, s3, wasb, hdfs) are not yet supported."] }, SHARED_SECTION],
    examples: &[],
    example_exemption: EXEMPTION,
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "Keep sensitive information out of code", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/import_export/keep-sensitive-information-out-of-code.html") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: IMPLEMENTATION, verification: &[], notes: &["Behavior follows the R2026a importsecrets reference page."] },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
pub const IMPORTSECRETS_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "importSecrets",
    },
    category: "io/repl_fs",
    documentation: IMPORTSECRETS_DOCUMENTATION,
    descriptor: &IMPORTSECRETS_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_none)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: IMPORT_EFFECTS,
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
        execution_stack: ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &[],
    integer_capabilities: &[],
    integer_audit: None,
    suppress_auto_output: false,
};

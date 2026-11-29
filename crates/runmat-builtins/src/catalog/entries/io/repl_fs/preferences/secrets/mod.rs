//! Catalog entries for the getSecret family (R2026a reference pages).

use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, EffectKind, ExecutionStackRequirement, ValueFact,
    ValueKindFact,
};

const NAME: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "secretname",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Case-sensitive secret name as a string scalar or character vector.",
};
const OLDNAME: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "oldname",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Existing secret name.",
};
const NEWNAME: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "newname",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "New secret name; must not exist.",
};
const VALUE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "value",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Secret value as a string scalar.",
};
const TF: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "tf",
    ty: BuiltinParamType::LogicalArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Logical scalar.",
};
const TABLE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "t",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Table with SecretName and SecretMetadata variables.",
};
const METADATA: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "metadata",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Dictionary from string to cell.",
};
const DICT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "metadata",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Dictionary from string to cell.",
};
const OVERWRITE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Overwrite",
    ty: BuiltinParamType::PropertyValue,
    arity: BuiltinParamArity::Optional,
    default: None,
    description: "Overwrite=tf replaces an existing secret (default false).",
};
const WRITEMODE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "WriteMode",
    ty: BuiltinParamType::PropertyValue,
    arity: BuiltinParamArity::Optional,
    default: None,
    description: "\"add\" (default), \"merge\" or \"replace\".",
};
const KEYS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Keys",
    ty: BuiltinParamType::PropertyValue,
    arity: BuiltinParamArity::Optional,
    default: None,
    description: "Metadata keys to remove.",
};
const FILE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "filename",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Path of a .env file.",
};
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Name=Value",
    ty: BuiltinParamType::PropertyValue,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Overwrite, FileType, Encoding or ExpandVariables.",
};

fn finish(
    entry: &BuiltinCatalogEntry,
    request: &CallRequest,
    outputs: Vec<ValueFact>,
) -> CallInference {
    crate::catalog::inference::finish_fixed_outputs(entry, request, outputs, Vec::new())
}
fn infer_string(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish(
        entry,
        request,
        vec![ValueFact::scalar(ValueKindFact::String)],
    )
}
fn infer_logical(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish(
        entry,
        request,
        vec![ValueFact::scalar(ValueKindFact::Logical)],
    )
}
fn infer_any(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish(
        entry,
        request,
        vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
    )
}
fn infer_none(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish(entry, request, Vec::new())
}

const READ_EFFECTS: &[EffectKind] = &[
    EffectKind::EnvironmentRead,
    EffectKind::MaySuspend,
    EffectKind::MayThrow,
];
const WRITE_EFFECTS: &[EffectKind] = &[
    EffectKind::EnvironmentRead,
    EffectKind::EnvironmentWrite,
    EffectKind::MaySuspend,
    EffectKind::MayThrow,
];
const PROMPT_EFFECTS: &[EffectKind] = &[
    EffectKind::EnvironmentRead,
    EffectKind::EnvironmentWrite,
    EffectKind::UserInterface,
    EffectKind::MaySuspend,
    EffectKind::MayThrow,
];
const IMPORT_EFFECTS: &[EffectKind] = &[
    EffectKind::EnvironmentRead,
    EffectKind::EnvironmentWrite,
    EffectKind::FilesystemRead,
    EffectKind::MaySuspend,
    EffectKind::MayThrow,
];
const RELATED: &[&str] = &[
    "getSecret",
    "setSecret",
    "isSecret",
    "listSecrets",
    "removeSecret",
    "renameSecret",
    "getSecretMetadata",
    "setSecretMetadata",
    "removeSecretMetadata",
    "importSecrets",
];
const EXEMPTION: Option<&str> = Some("Secrets live in the host vault (the operating system credential store natively). The runtime suite drives every documented form against a session-memory vault.");
const IMPLEMENTATION: &[BuiltinDocumentationLink] = &[BuiltinDocumentationLink { label: "Secret builtins", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/repl_fs/preferences/secrets.rs") }, BuiltinDocumentationLink { label: "Session secret vault", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/context/host_secret_vault.rs") }];
const SHARED_SECTION: BuiltinDocumentationSection = BuiltinDocumentationSection { heading: "Vault", paragraphs: &["The CLI and Desktop keep values in the operating system credential store under the service `runmat`, and names and metadata in `secrets-v1.json` next to the application settings, so both see the same secrets. Values never appear in error messages, traces or command output."] };

pub const GETSECRET_ERROR_NOTFOUND: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.GETSECRET.NOTFOUND",
    identifier: Some("RunMat:getSecret:NotFound"),
    when: "No secret has this name.",
    message: "getSecret: secret '<name>' does not exist",
};
pub const GETSECRET_ERROR_UNAVAILABLE: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.GETSECRET.UNAVAILABLE",
    identifier: Some("RunMat:getSecret:Unavailable"),
    when: "The session has no secret vault.",
    message: "getSecret: no secret vault is available in this session",
};
pub const GETSECRET_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "value = getSecret(secretname)",
        inputs: &[NAME],
        outputs: &[VALUE],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[GETSECRET_ERROR_NOTFOUND, GETSECRET_ERROR_UNAVAILABLE],
};
const GETSECRET_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("getSecret"),
    slug: Some("getsecret"),
    summary: "Read a secret value from the vault as a string scalar.",
    description: "`value = getSecret(secretname)` returns the value stored under `secretname`. A bare `getSecret(secretname)` statement without a semicolon displays a masked value; RunMat never prints the stored text for that statement.",
    keywords: &["getSecret", "secret", "vault", "credentials"],
    related: RELATED,
    sections: &[BuiltinDocumentationSection { heading: "Names and values", paragraphs: &["Secret names are case-sensitive string scalars or character vectors. The value is always a string scalar.", "Assigning the result to a variable gives an ordinary string; displaying that variable later shows its text, as in MATLAB."] }, SHARED_SECTION],
    examples: &[],
    example_exemption: EXEMPTION,
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "Keep sensitive information out of code", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/import_export/keep-sensitive-information-out-of-code.html") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: IMPLEMENTATION, verification: &[], notes: &["Behavior follows the R2026a getsecret reference page."] },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
pub const GETSECRET_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "getSecret" },
    category: "io/repl_fs",
    documentation: GETSECRET_DOCUMENTATION,
    descriptor: &GETSECRET_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_string)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::DeterministicReadOnly,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: READ_EFFECTS,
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
pub const SETSECRET_ERROR_ALREADYEXISTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.SETSECRET.ALREADYEXISTS",
    identifier: Some("RunMat:setSecret:AlreadyExists"),
    when: "The name exists and Overwrite is false.",
    message: "setSecret: secret '<name>' already exists; use Overwrite=true to replace it",
};
pub const SETSECRET_ERROR_CANCELED: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.SETSECRET.CANCELED",
    identifier: Some("RunMat:setSecret:Canceled"),
    when: "The user closed the prompt.",
    message: "setSecret: the secret prompt was canceled",
};
pub const SETSECRET_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "setSecret(secretname)",
            inputs: &[NAME],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "setSecret(secretname, Overwrite=tf)",
            inputs: &[NAME, OVERWRITE],
            outputs: &[],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[SETSECRET_ERROR_ALREADYEXISTS, SETSECRET_ERROR_CANCELED],
};
const SETSECRET_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("setSecret"),
    slug: Some("setsecret"),
    summary: "Store a secret entered in a masked prompt.",
    description: "`setSecret(secretname)` opens the Secret Prompt dialog, hides typed characters and stores the entered value. `Overwrite=true` replaces an existing secret and keeps its metadata.",
    keywords: &["setSecret", "secret", "vault", "credentials"],
    related: RELATED,
    sections: &[BuiltinDocumentationSection { heading: "Prompt", paragraphs: &["Desktop and the browser show a masked input dialog. A terminal session reads the value from standard input without echo. Without `Overwrite=true`, an existing name is an error raised before the prompt opens."] }, SHARED_SECTION],
    examples: &[],
    example_exemption: EXEMPTION,
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "Keep sensitive information out of code", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/import_export/keep-sensitive-information-out-of-code.html") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: IMPLEMENTATION, verification: &[], notes: &["Behavior follows the R2026a setsecret reference page."] },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
pub const SETSECRET_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "setSecret" },
    category: "io/repl_fs",
    documentation: SETSECRET_DOCUMENTATION,
    descriptor: &SETSECRET_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_none)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: PROMPT_EFFECTS,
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
pub const ISSECRET_ERROR_UNAVAILABLE: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.ISSECRET.UNAVAILABLE",
    identifier: Some("RunMat:isSecret:Unavailable"),
    when: "The session has no secret vault.",
    message: "isSecret: no secret vault is available in this session",
};
pub const ISSECRET_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "tf = isSecret(secretname)",
        inputs: &[NAME],
        outputs: &[TF],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[ISSECRET_ERROR_UNAVAILABLE],
};
const ISSECRET_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("isSecret"),
    slug: Some("issecret"),
    summary: "Test whether a secret exists.",
    description: "`tf = isSecret(secretname)` returns logical true when the vault has a secret with exactly this name. The value is not read.",
    keywords: &["isSecret", "secret", "vault", "credentials"],
    related: RELATED,
    sections: &[BuiltinDocumentationSection { heading: "Matching", paragraphs: &["Names match exactly, including case."] }, SHARED_SECTION],
    examples: &[],
    example_exemption: EXEMPTION,
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "Keep sensitive information out of code", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/import_export/keep-sensitive-information-out-of-code.html") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: IMPLEMENTATION, verification: &[], notes: &["Behavior follows the R2026a issecret reference page."] },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
pub const ISSECRET_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "isSecret" },
    category: "io/repl_fs",
    documentation: ISSECRET_DOCUMENTATION,
    descriptor: &ISSECRET_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_logical)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::DeterministicReadOnly,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: READ_EFFECTS,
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
pub const LISTSECRETS_ERROR_UNAVAILABLE: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.LISTSECRETS.UNAVAILABLE",
    identifier: Some("RunMat:listSecrets:Unavailable"),
    when: "The session has no secret vault.",
    message: "listSecrets: no secret vault is available in this session",
};
pub const LISTSECRETS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "listSecrets",
            inputs: &[],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "t = listSecrets",
            inputs: &[],
            outputs: &[TABLE],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[LISTSECRETS_ERROR_UNAVAILABLE],
};
const LISTSECRETS_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("listSecrets"),
    slug: Some("listsecrets"),
    summary: "List secret names and metadata.",
    description: "`t = listSecrets` returns a table with variables `SecretName` (string) and `SecretMetadata` (cell array of dictionaries from string to cell), one row per secret in name order. Without an output it displays the table. Values are never listed.",
    keywords: &["listSecrets", "secret", "vault", "credentials"],
    related: RELATED,
    sections: &[BuiltinDocumentationSection { heading: "Table", paragraphs: &["`SecretName` is a string column. Each `SecretMetadata` cell holds the dictionary that `getSecretMetadata` returns for that secret."] }, SHARED_SECTION],
    examples: &[],
    example_exemption: EXEMPTION,
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "Keep sensitive information out of code", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/import_export/keep-sensitive-information-out-of-code.html") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: IMPLEMENTATION, verification: &[], notes: &["Behavior follows the R2026a listsecrets reference page."] },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
pub const LISTSECRETS_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "listSecrets",
    },
    category: "io/repl_fs",
    documentation: LISTSECRETS_DOCUMENTATION,
    descriptor: &LISTSECRETS_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_any)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::DeterministicReadOnly,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: READ_EFFECTS,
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
pub const REMOVESECRET_ERROR_NOTFOUND: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.REMOVESECRET.NOTFOUND",
    identifier: Some("RunMat:removeSecret:NotFound"),
    when: "No secret has this name.",
    message: "removeSecret: secret '<name>' does not exist",
};
pub const REMOVESECRET_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "removeSecret(secretname)",
        inputs: &[NAME],
        outputs: &[],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[REMOVESECRET_ERROR_NOTFOUND],
};
const REMOVESECRET_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("removeSecret"),
    slug: Some("removesecret"),
    summary: "Delete a secret and its metadata.",
    description: "`removeSecret(secretname)` deletes the value and the metadata stored under `secretname`.",
    keywords: &["removeSecret", "secret", "vault", "credentials"],
    related: RELATED,
    sections: &[BuiltinDocumentationSection { heading: "Missing names", paragraphs: &["Removing a name that does not exist is an error."] }, SHARED_SECTION],
    examples: &[],
    example_exemption: EXEMPTION,
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "Keep sensitive information out of code", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/import_export/keep-sensitive-information-out-of-code.html") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: IMPLEMENTATION, verification: &[], notes: &["Behavior follows the R2026a removesecret reference page."] },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
pub const REMOVESECRET_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "removeSecret",
    },
    category: "io/repl_fs",
    documentation: REMOVESECRET_DOCUMENTATION,
    descriptor: &REMOVESECRET_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_none)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: WRITE_EFFECTS,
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
pub const RENAMESECRET_ERROR_NOTFOUND: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.RENAMESECRET.NOTFOUND",
    identifier: Some("RunMat:renameSecret:NotFound"),
    when: "The old name does not exist.",
    message: "renameSecret: secret '<name>' does not exist",
};
pub const RENAMESECRET_ERROR_ALREADYEXISTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.RENAMESECRET.ALREADYEXISTS",
    identifier: Some("RunMat:renameSecret:AlreadyExists"),
    when: "The new name exists.",
    message: "renameSecret: secret '<name>' already exists",
};
pub const RENAMESECRET_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "renameSecret(oldname, newname)",
        inputs: &[OLDNAME, NEWNAME],
        outputs: &[],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        RENAMESECRET_ERROR_NOTFOUND,
        RENAMESECRET_ERROR_ALREADYEXISTS,
    ],
};
const RENAMESECRET_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("renameSecret"),
    slug: Some("renamesecret"),
    summary: "Rename a secret, keeping its value and metadata.",
    description: "`renameSecret(oldname, newname)` moves the value and metadata of `oldname` to `newname`.",
    keywords: &["renameSecret", "secret", "vault", "credentials"],
    related: RELATED,
    sections: &[BuiltinDocumentationSection { heading: "Conflicts", paragraphs: &["The old name must exist and the new name must not."] }, SHARED_SECTION],
    examples: &[],
    example_exemption: EXEMPTION,
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "Keep sensitive information out of code", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/import_export/keep-sensitive-information-out-of-code.html") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: IMPLEMENTATION, verification: &[], notes: &["Behavior follows the R2026a renamesecret reference page."] },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
pub const RENAMESECRET_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "renameSecret",
    },
    category: "io/repl_fs",
    documentation: RENAMESECRET_DOCUMENTATION,
    descriptor: &RENAMESECRET_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_none)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: WRITE_EFFECTS,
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
pub const GETSECRETMETADATA_ERROR_NOTFOUND: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.GETSECRETMETADATA.NOTFOUND",
    identifier: Some("RunMat:getSecretMetadata:NotFound"),
    when: "No secret has this name.",
    message: "getSecretMetadata: secret '<name>' does not exist",
};
pub const GETSECRETMETADATA_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "m = getSecretMetadata(secretname)",
        inputs: &[NAME],
        outputs: &[METADATA],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[GETSECRETMETADATA_ERROR_NOTFOUND],
};
const GETSECRETMETADATA_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("getSecretMetadata"),
    slug: Some("getsecretmetadata"),
    summary: "Read the metadata of a secret.",
    description: "`m = getSecretMetadata(secretname)` returns a dictionary from string to cell holding the metadata keys and values of the secret, in the order they were added.",
    keywords: &["getSecretMetadata", "secret", "vault", "credentials"],
    related: RELATED,
    sections: &[BuiltinDocumentationSection { heading: "Values", paragraphs: &["Metadata values are text, double or logical arrays, each in a 1x1 cell."] }, SHARED_SECTION],
    examples: &[],
    example_exemption: EXEMPTION,
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "Keep sensitive information out of code", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/import_export/keep-sensitive-information-out-of-code.html") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: IMPLEMENTATION, verification: &[], notes: &["Behavior follows the R2026a getsecretmetadata reference page."] },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
pub const GETSECRETMETADATA_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "getSecretMetadata",
    },
    category: "io/repl_fs",
    documentation: GETSECRETMETADATA_DOCUMENTATION,
    descriptor: &GETSECRETMETADATA_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_any)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::DeterministicReadOnly,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: READ_EFFECTS,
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
pub const SETSECRETMETADATA_ERROR_KEYEXISTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.SETSECRETMETADATA.KEYEXISTS",
    identifier: Some("RunMat:setSecretMetadata:KeyExists"),
    when: "WriteMode is add and a key already exists.",
    message: "setSecretMetadata: metadata key '<key>' already exists",
};
pub const SETSECRETMETADATA_ERROR_UNSUPPORTEDVALUE: BuiltinErrorDescriptor =
    BuiltinErrorDescriptor {
        code: "RM.SETSECRETMETADATA.UNSUPPORTEDVALUE",
        identifier: Some("RunMat:setSecretMetadata:UnsupportedValue"),
        when: "A value is not text, double or logical.",
        message: "setSecretMetadata: metadata values must be text, double or logical arrays",
    };
pub const SETSECRETMETADATA_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "setSecretMetadata(secretname, metadata)",
            inputs: &[NAME, DICT],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "setSecretMetadata(secretname, metadata, WriteMode=mode)",
            inputs: &[NAME, DICT, WRITEMODE],
            outputs: &[],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        SETSECRETMETADATA_ERROR_KEYEXISTS,
        SETSECRETMETADATA_ERROR_UNSUPPORTEDVALUE,
    ],
};
const SETSECRETMETADATA_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("setSecretMetadata"),
    slug: Some("setsecretmetadata"),
    summary: "Add, merge or replace secret metadata.",
    description: "`setSecretMetadata(secretname, metadata)` adds the keys of a dictionary from string to cell. `WriteMode=\"add\"` (default) errors when a key already exists, `\"merge\"` adds new keys and updates existing ones, and `\"replace\"` replaces all metadata; replacing with an empty dictionary clears it.",
    keywords: &["setSecretMetadata", "secret", "vault", "credentials"],
    related: RELATED,
    sections: &[BuiltinDocumentationSection { heading: "Values", paragraphs: &["Metadata values may be text, double or logical arrays. Other classes are rejected."] }, SHARED_SECTION],
    examples: &[],
    example_exemption: EXEMPTION,
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "Keep sensitive information out of code", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/import_export/keep-sensitive-information-out-of-code.html") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: IMPLEMENTATION, verification: &[], notes: &["Behavior follows the R2026a setsecretmetadata reference page."] },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
pub const SETSECRETMETADATA_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "setSecretMetadata",
    },
    category: "io/repl_fs",
    documentation: SETSECRETMETADATA_DOCUMENTATION,
    descriptor: &SETSECRETMETADATA_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_none)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: WRITE_EFFECTS,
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
pub const REMOVESECRETMETADATA_ERROR_KEYNOTFOUND: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.REMOVESECRETMETADATA.KEYNOTFOUND",
    identifier: Some("RunMat:removeSecretMetadata:KeyNotFound"),
    when: "A key in Keys does not exist.",
    message: "removeSecretMetadata: metadata key '<key>' does not exist",
};
pub const REMOVESECRETMETADATA_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "removeSecretMetadata(secretname)",
            inputs: &[NAME],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "removeSecretMetadata(secretname, Keys=keys)",
            inputs: &[NAME, KEYS],
            outputs: &[],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[REMOVESECRETMETADATA_ERROR_KEYNOTFOUND],
};
const REMOVESECRETMETADATA_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("removeSecretMetadata"),
    slug: Some("removesecretmetadata"),
    summary: "Remove all or selected metadata of a secret.",
    description: "`removeSecretMetadata(secretname)` removes every metadata entry. `Keys=keys` removes only the named keys; a key that does not exist is an error and nothing is removed.",
    keywords: &["removeSecretMetadata", "secret", "vault", "credentials"],
    related: RELATED,
    sections: &[BuiltinDocumentationSection { heading: "Keys", paragraphs: &["`keys` is a string array or a cell array of character vectors."] }, SHARED_SECTION],
    examples: &[],
    example_exemption: EXEMPTION,
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "Keep sensitive information out of code", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/import_export/keep-sensitive-information-out-of-code.html") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: IMPLEMENTATION, verification: &[], notes: &["Behavior follows the R2026a removesecretmetadata reference page."] },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
pub const REMOVESECRETMETADATA_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "removeSecretMetadata",
    },
    category: "io/repl_fs",
    documentation: REMOVESECRETMETADATA_DOCUMENTATION,
    descriptor: &REMOVESECRETMETADATA_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_none)),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: WRITE_EFFECTS,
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

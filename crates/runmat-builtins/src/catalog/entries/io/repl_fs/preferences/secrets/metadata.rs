//! Metadata entries: getSecretMetadata, setSecretMetadata, removeSecretMetadata.

use super::*;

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

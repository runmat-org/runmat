use crate::*;
use runmat_types::{EffectKind, ExecutionStackRequirement};

const EFFECTS: &[EffectKind] = &[
    EffectKind::EnvironmentRead,
    EffectKind::EnvironmentWrite,
    EffectKind::MaySuspend,
    EffectKind::MayThrow,
];

pub const PREFDIR_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "prefdir" },
    category: "io/repl_fs",
    documentation: DOCUMENTATION,
    descriptor: &PREFDIR_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Io(IoInferenceRule::ReplFs(
            IoReplFsInferenceRule::Preference(PreferenceInferenceRule::Directory),
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: EFFECTS,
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
    integer_audit: Some(&PREFDIR_INTEGER_AUDIT),
    suppress_auto_output: false,
};

pub const PREFDIR_ERROR_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PREFDIR.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:prefdir:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "prefdir: too many output arguments",
};

const OUTPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "folder",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Application settings directory as a character row.",
};
const SIGNATURES: &[BuiltinSignatureDescriptor] = &[BuiltinSignatureDescriptor {
    label: "folder = prefdir(create)",
    inputs: &[BuiltinParamDescriptor {
        name: "create",
        ty: BuiltinParamType::NumericScalar,
        arity: BuiltinParamArity::Optional,
        default: None,
        description: "Supply 1 to create the folder if missing.",
    }],
    outputs: &[OUTPUT],
}];

pub const PREFDIR_ERROR_TOO_MANY_INPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PREFDIR.TOO_MANY_INPUTS",
    identifier: Some("RunMat:prefdir:TooManyInputs"),
    when: "More than one input is supplied.",
    message: "prefdir: too many input arguments",
};
pub const PREFDIR_ERROR_UNAVAILABLE: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.PREFDIR.UNAVAILABLE",
    identifier: Some("RunMat:prefdir:Unavailable"),
    when: "The session cannot determine a settings directory.",
    message: "prefdir: unable to determine settings directory",
};

pub const PREFDIR_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        PREFDIR_ERROR_TOO_MANY_INPUTS,
        PREFDIR_ERROR_UNAVAILABLE,
        PREFDIR_ERROR_TOO_MANY_OUTPUTS,
    ],
};

pub const PREFDIR_INTEGER_AUDIT: BuiltinIntegerAuditDescriptor = BuiltinIntegerAuditDescriptor {
    kind: BuiltinIntegerAuditKind::NotApplicable,
    canonical_builtin: None,
    notes: "prefdir uses a scalar creation flag and returns text.",
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("prefdir"),
    slug: Some("prefdir"),
    summary: "Locate the application settings folder.",
    description: "On native hosts, `prefdir()` returns the path without creating the folder. Use `prefdir(1)` to create it if needed. In-memory and browser settings have no native folder.",
    keywords: &["prefdir", "preferences"],
    related: &["getpref", "setpref"],
    sections: &[],
    examples: &[],
    example_exemption: Some("The native preference service test uses an isolated directory because portable hosts do not expose settings paths."),
    faqs: &[],
    links: &[],
    media: &[],
    evidence: BuiltinDocumentationEvidence { implementation: &[BuiltinDocumentationLink { label: "prefdir runtime", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/io/repl_fs/preferences/prefdir.rs") }], verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Explicit directory creation", location: "context::preferences::native::tests::missing_without_default_does_not_create_a_settings_file" }], notes: &[] },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

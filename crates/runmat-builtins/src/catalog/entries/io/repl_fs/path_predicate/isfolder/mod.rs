mod contract;
mod documentation;
pub(super) mod inference;

use crate::*;
use runmat_types::{EffectKind, ExecutionStackRequirement};

pub use contract::*;

const EFFECTS: &[EffectKind] = &[
    EffectKind::EnvironmentRead,
    EffectKind::FilesystemRead,
    EffectKind::MaySuspend,
    EffectKind::MayThrow,
];

pub const ISFOLDER_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: crate::BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "isfolder" },
    category: "io/repl_fs",
    documentation: documentation::DOCUMENTATION,
    descriptor: &ISFOLDER_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Complete,
        inference_rule: BuiltinInferenceRule::Io(IoInferenceRule::ReplFs(
            IoReplFsInferenceRule::path(PathInferenceRule::Predicate(
                PathPredicateInferenceRule::Folder,
            )),
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::DeterministicReadOnly,
        semantic_kind: BuiltinSemanticKind::Filesystem,
        workspace_effect: None,
        environment_effect: None,
        effects: EFFECTS,
        capabilities: &[runmat_types::CapabilityRequirement::Filesystem],
    },
    placement: BuiltinPlacementContract {
        preparation: crate::BuiltinOperandPreparation::RuntimeOwned,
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
    integer_audit: Some(&ISFOLDER_INTEGER_AUDIT),
    suppress_auto_output: false,
};

pub const ISDIR_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "isdir" },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "tf = isdir(folderName)",
            ..ISFOLDER_DESCRIPTOR.signatures[0]
        }],
        ..ISFOLDER_DESCRIPTOR
    },
    documentation: BuiltinDocumentation {
        title: Some("isdir"),
        slug: Some("isdir"),
        summary: "Check whether a directory exists.",
        description: "Older code uses `isdir(folderName)` to test for a directory. Use `isfolder` in new code.",
        keywords: &["isdir","directory","folder"],
        related: &["isfolder","isfile","exist","dir"],
        examples: &[BuiltinExample {
            program: "tf = isdir(pwd);",
            title: "Check the current directory",
            ..documentation::DOCUMENTATION.examples[0]
        }],
        faqs: &[],
        introduced: None,
        ..documentation::DOCUMENTATION
    },
    ..ISFOLDER_CATALOG_ENTRY
};

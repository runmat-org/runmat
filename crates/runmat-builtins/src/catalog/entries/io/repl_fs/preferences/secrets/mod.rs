//! Catalog entries for the getSecret family (R2026a reference pages).

use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, EffectKind, ExecutionStackRequirement, ValueFact,
    ValueKindFact,
};

mod values;
mod listing;
mod metadata;
mod import;
pub use import::*;
pub use listing::*;
pub use metadata::*;
pub use values::*;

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

/// getSecret reads one value through the session's secret store. The narrow
/// effect lets parfor run it on browser workers, whose host relays the read to
/// the page's store; other pools keep the region on the client.
const SECRET_VALUE_READ_EFFECTS: &[EffectKind] = &[
    EffectKind::SecretRead,
    EffectKind::MaySuspend,
    EffectKind::MayThrow,
];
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

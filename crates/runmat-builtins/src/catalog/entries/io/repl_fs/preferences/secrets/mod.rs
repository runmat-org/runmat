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
    ty: BuiltinParamType::NameValuePairs,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Overwrite=tf replaces an existing secret (default false).",
};
const WRITEMODE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "WriteMode",
    ty: BuiltinParamType::NameValuePairs,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "\"add\" (default), \"merge\" or \"replace\".",
};
const KEYS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Keys",
    ty: BuiltinParamType::NameValuePairs,
    arity: BuiltinParamArity::Variadic,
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
    ty: BuiltinParamType::NameValuePairs,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Overwrite, FileType, Encoding or ExpandVariables.",
};

fn infer_string(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_positional(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::String),
    )
}
fn infer_logical(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_positional(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::Logical),
    )
}
fn infer_any(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_positional(
        entry,
        request,
        ValueFact::unknown(DynamicReason::RuntimeValue),
    )
}
pub struct SecretOptionForm {
    pub prefix: usize,
    pub names: &'static [&'static str],
}

impl SecretOptionForm {
    pub fn resolve(&self, name: &str) -> Option<&'static str> {
        self.names
            .iter()
            .copied()
            .find(|candidate| candidate.eq_ignore_ascii_case(name))
    }
}

pub fn secret_option_form(entry: &BuiltinCatalogEntry) -> Option<SecretOptionForm> {
    let (prefix, names): (usize, &'static [&'static str]) = match entry.identity.name {
        "setSecret" => (1, &["Overwrite"]),
        "setSecretMetadata" => (2, &["WriteMode"]),
        "removeSecretMetadata" => (1, &["Keys"]),
        "importSecrets" => (1, &["Overwrite", "FileType", "Encoding", "ExpandVariables"]),
        _ => return None,
    };
    Some(SecretOptionForm { prefix, names })
}

fn infer_none(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut result = infer_any(request, entry);
    if let Some(form) = secret_option_form(entry) {
        if let Some(indices) = entry
            .descriptor
            .option_names(form.prefix, request.arguments.len())
        {
            for index in indices {
                if let Some(name) = request.literals.literal_string_at(index) {
                    if form.resolve(&name).is_none() {
                        result
                            .diagnostics
                            .push(crate::catalog::inference::argument_error(
                                "RM-CATALOG-SECRET-OPTION",
                                format!(
                                    "{}: expected one of {}",
                                    entry.identity.name,
                                    form.names.join(", ")
                                ),
                                index,
                            ));
                    }
                }
            }
        }
    }
    result
}

/// getSecret, isSecret, listSecrets and getSecretMetadata read the session's
/// secret store and nothing else. The narrow effect lets parfor run them on
/// workers whose host relays the read to the same store (browser workers,
/// local worker processes with a relayable store, remote pools whose driver
/// relays); other pools keep the region on the client.
const READ_EFFECTS: &[EffectKind] = &[
    EffectKind::SecretRead,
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

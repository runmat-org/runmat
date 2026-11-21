use crate::*;
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, EffectKind, StaticClassIdentity,
    ValueKindFact,
};

pub const FILE_SET_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("matlab.io.datastore.FileSet");

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "fs = matlab.io.datastore.FileSet(location)",
        inputs: &[BuiltinParamDescriptor {
            name: "location",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "One explicit pinned file path or an ordered list of file paths.",
        }],
        outputs: &[BuiltinParamDescriptor {
            name: "fs",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "A fresh scalar FileSet handle in the selected session.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.io.datastore.FileSet"),
    slug: Some("matlab.io.datastore.fileset"),
    summary: "Select explicit immutable files for a Parquet datastore.",
    description: "Create a fresh FileSet in a native session with an unrestricted, pinned input workspace.",
    keywords: &["FileSet", "datastore", "Parquet"],
    related: &["parquetDatastore"],
    sections: &[BuiltinDocumentationSection {
        heading: "Use a FileSet with Parquet",
        paragraphs: &[
            "Pass an explicit file path, string array of paths, or cell array of character vectors. Relative paths use the original selected working directory. RunMat resolves file metadata without reading data rows.",
            "Pass the fresh handle to `parquetDatastore(fs)`. The datastore uses the ordered original paths, extents, and revisions without advancing the FileSet. Later reads fail if the original immutable input is unavailable.",
            "Folder and wildcard locations, FileSet name-value options, and FileSet iteration and FileInfo projections are not available through this constructor path.",
        ],
    }],
    examples: &[],
    example_exemption: Some("The selected native Parquet fixture supplies a pinned input snapshot."),
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB FileSet reference",
        target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.io.datastore.fileset.html"),
    }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::IntegrationTest,
            label: "Fresh selected FileSet handoff",
            location: "crates/runmat-runtime/src/builtins/table/builtins/tall/parquet_datastore/tests.rs",
        }],
        ..BuiltinDocumentationEvidence::EMPTY
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub const FILE_SET_ENTRY: BuiltinCatalogEntry = {
    let mut entry = super::contract::entry(super::contract::Definition {
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        name: "matlab.io.datastore.FileSet",
        category: "io/tabular",
        documentation: DOCUMENTATION,
        descriptor: &DESCRIPTOR,
        inference: infer,
        extensions: &[],
        integer_capabilities: &[],
        integer_audit: Some(&BuiltinIntegerAuditDescriptor {
            kind: BuiltinIntegerAuditKind::NotApplicable,
            canonical_builtin: None,
            notes: "The constructor resolves text paths only.",
        }),
    });
    entry.contract.maturity = BuiltinContractMaturity::Incomplete;
    entry.contract.purity = BuiltinPurity::Impure;
    entry.contract.semantic_kind = BuiltinSemanticKind::Filesystem;
    entry.contract.effects = &[
        EffectKind::FilesystemRead,
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
    ];
    entry.contract.capabilities = &[CapabilityRequirement::Filesystem];
    entry.placement.portability = BuiltinPortability::NativeOnly;
    entry.placement.residency = BuiltinResidencyPolicy::Host;
    entry.bindings = &[BuiltinBindingDeclaration {
        availability: BuiltinBindingAvailability::TargetConditional,
        ..REQUIRED_DEFAULT_BINDING[0]
    }];
    entry
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    super::facts::arity(request, 1, Some(1), &mut diagnostics);
    let mut result = super::facts::object(FILE_SET_CLASS, &[]);
    if let ValueKindFact::Object(object) = &mut result.kind {
        object.handle_semantics = Some(true);
        object.properties_complete = false;
    }
    crate::catalog::inference::finish_fixed(entry, request, result, diagnostics)
}

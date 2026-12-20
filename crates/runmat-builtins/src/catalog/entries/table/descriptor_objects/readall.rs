use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, EffectKind, ValueFact};

pub const READALL_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.READALL.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:readall:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "readall: too many output arguments",
};

const DATASTORE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "ds",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Array, file or Parquet datastore.",
};
const OUTPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "data",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "All selected rows as a table or timetable.",
};

pub const READALL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "data = readall(ds)",
            inputs: &[DATASTORE],
            outputs: &[OUTPUT],
        },
        BuiltinSignatureDescriptor {
            label: "data = readall(ds, 'UseParallel', useParallel)",
            inputs: &[
                DATASTORE,
                BuiltinParamDescriptor {
                    name: "name,value",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Variadic,
                    default: None,
                    description: "Logical scalar: false for serial or true for an admitted local process pool.",
                },
            ],
            outputs: &[OUTPUT],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[READALL_TOO_MANY_OUTPUTS],
};

const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("readall"),
    slug: Some("readall"),
    summary: "Read all observations from an array, file or Parquet datastore.",
    description: "`readall(ds)` reads an array as a column of cells or in its original row-wise layout with OutputType set to same. File datastores return a cell per read or concatenate uniform results vertically. Parquet sources return a table or timetable in dataset order. Parallel reads require a Parquet source.",
    keywords: &["datastore", "parquet", "read"],
    related: &["parquetDatastore", "tall", "gather"],
    sections: &[BuiltinDocumentationSection {
        heading: "Reading selected Parquet files",
        paragraphs: &[
            "`ds.readall()` and `ds.readall('UseParallel', flag)` use the same selected reader. Neither form advances the datastore's read position.",
            "Use a native, unrestricted workspace with a range-capable pinned filesystem provider. The returned data must fit in memory.",
            "Omit `UseParallel` or set it to `false` to use the same serial row-group decoder as `gather(tall(ds))`.",
            "In a selected Linux or Windows CLI session, open a local process pool before setting `UseParallel=true`. Workers decode immutable pinned ranges within the pool's process memory limits. The parent applies the selected variables, row filters, and timetable projection, then assembles the results in file and row-group order.",
            "Each parallel read uses the pool selected at the start of the call. If that pool changes or a pinned input is no longer available, the read stops and returns no partial table. Hosts without bounded local process workers return an error.",
        ],
    }],
    examples: &[],
    example_exemption: Some("This operation requires an immutable, range-capable filesystem selection. The Runtime fixture supplies pinned Parquet files."),
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB readall reference",
        target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.io.datastore.readall.html"),
    }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::IntegrationTest,
            label: "Serial selected readall and ranged tall suffix",
            location: "crates/runmat-runtime/src/builtins/table/builtins/tall/parquet_datastore/tests.rs",
        }, BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::IntegrationTest,
            label: "Pinned table and timetable order, concurrent workers, and stale pool and file rejection",
            location: "crates/runmat-execution-runner-native/tests/output_process_conformance/parquet.rs",
        }],
        ..BuiltinDocumentationEvidence::EMPTY
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const READALL_EFFECTS: &[EffectKind] = &[
    EffectKind::FilesystemRead,
    EffectKind::MaySuspend,
    EffectKind::MayThrow,
];

pub const READALL_ENTRY: BuiltinCatalogEntry = {
    let mut entry = super::contract::entry(super::contract::Definition {
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        name: "readall",
        category: "io/tabular",
        documentation: DOCUMENTATION,
        descriptor: &READALL_DESCRIPTOR,
        inference: infer,
        extensions: &[],
        integer_capabilities: &[],
        integer_audit: Some(&BuiltinIntegerAuditDescriptor {
            kind: BuiltinIntegerAuditKind::NotApplicable,
            canonical_builtin: None,
            notes: "The input is an immutable datastore descriptor. Integer columns retain the exact physical class selected by the Parquet decoder.",
        }),
    });
    entry.contract.maturity = BuiltinContractMaturity::Incomplete;
    entry.contract.purity = BuiltinPurity::Impure;
    entry.contract.effects = READALL_EFFECTS;
    entry.placement.portability = BuiltinPortability::NativeOnly;
    entry
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    crate::catalog::inference::finish_fixed(
        entry,
        request,
        ValueFact::unknown(DynamicReason::RuntimeValue),
        Vec::new(),
    )
}

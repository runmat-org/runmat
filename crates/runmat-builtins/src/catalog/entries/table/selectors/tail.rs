use crate::*;
use runmat_types::EffectKind;

const COUNT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "k",
    ty: BuiltinParamType::IntegerScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Positive number of trailing rows; the default is eight.",
};
const INPUT_COUNT: &[BuiltinParamDescriptor] = &[super::DATA, COUNT];
pub const TAIL_TOO_MANY_OUTPUTS: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TAIL.TOO_MANY_OUTPUTS",
    identifier: Some("RunMat:tail:TooManyOutputs"),
    when: "More than one output is requested.",
    message: "tail: too many output arguments",
};
const INVALID: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TAIL.INVALID_ARGUMENT",
    identifier: Some("RunMat:tail:InvalidArgument"),
    when: "The arguments do not specify an indexable array or a positive integer row count.",
    message: "tail: invalid argument",
};
const DISTRIBUTED_PLACEMENT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TAIL.DISTRIBUTED_PLACEMENT_UNAVAILABLE",
    identifier: Some("RunMat:tail:DistributedPlacementUnavailable"),
    when: "The distributed layout, value class, or execution owner cannot select global rows.",
    message: "tail: distributed row selection is unavailable",
};
const DISTRIBUTED_DISPLAY: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.TAIL.DISTRIBUTED_DISPLAY_UNAVAILABLE",
    identifier: Some("RunMat:tail:DistributedDisplayUnavailable"),
    when: "The distributed owner cannot prepare a console preview, the value cannot be materialized, or the selected rows exceed the preview budget.",
    message: "tail: distributed console preview is unavailable",
};
pub const TAIL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "B = tail(A)",
            inputs: &super::INPUT,
            outputs: &super::OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "B = tail(A, k)",
            inputs: INPUT_COUNT,
            outputs: &super::OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "tail(A)",
            inputs: &super::INPUT,
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "tail(A, k)",
            inputs: INPUT_COUNT,
            outputs: &[],
        },
    ],
    errors: &[
        INVALID,
        TAIL_TOO_MANY_OUTPUTS,
        DISTRIBUTED_PLACEMENT,
        DISTRIBUTED_DISPLAY,
    ],
    ..super::HEAD_DESCRIPTOR
};

pub const TAIL_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "tail" },
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("tail"),
        slug: Some("tail"),
        summary: "Get the last rows of an array, table, or timetable.",
        description: "`B = tail(A)` returns the last eight rows of `A`. Use `B = tail(A, k)` to select a different number of rows. When `A` has fewer rows than requested, RunMat returns all rows.",
        keywords: &["tail", "table", "timetable", "preview", "rows"],
        related: &["head", "table", "timetable"],
        sections: &[BuiltinDocumentationSection {
            heading: "Display or return rows",
            paragraphs: &[
                "For local and GPU inputs, call `tail(A)` or `tail(A, k)` without an output to display the selected rows in the console. The call leaves `ans` unchanged.",
                "The result retains the input class, row order, and trailing dimensions. Tables retain variable metadata and selected row names or times. A GPU array uses its owning provider's indexed read.",
                "Sparse variables stay sparse. For datetime, duration, and calendar duration values, the same row selection applies to every component and keeps the original metadata.",
                "With finite host memory, table and timetable subsets retain their original properties through admitted column and row-axis owners. Named rows are selected by ordinal, and datetime or duration row times are selected without extrapolation. Empty-width tables retain their row count. Dense numeric, logical, text and cell columns use the admitted indexing path; sparse columns stay sparse.",
                "For categorical arrays, the selected rows retain the category dictionary and its ordering. With finite host memory, RunMat selects the codes through the same indexed path for standalone categorical arrays and categorical table variables.",
                "Display still requires an unrestricted workspace. The finite tabular route requires canonical property storage and datetime or duration timetable axes. Nested table variables and variables without an indexing or temporal row owner remain unsupported.",
                "For a tall array backed by an in-memory source or a row-wise `arrayDatastore`, `B = tail(A, k)` creates a deferred suffix. Call `gather(B)` to read those rows, or call `tail(A, k)` without an output to display them.",
                "For a pinned `fileDatastore` in file mode, the default nonuniform output yields one cell per file. Explicit folder paths use the same pinned inventory and honor extension filters and subfolder selection. Uniform results can use compatible host arrays, built-in temporal and categorical arrays, unnamed tables, and timetables with compatible civil datetime or duration row times. These uniform batches also work with `ReadMode='partialfile'`. See `tall` for batch compatibility rules.",
                "An assigned `tail` defers reading. When you gather or display the result, the selected reader processes every batch in source order. RunMat retains the requested suffix and the table metadata needed for that result; the reader controls how much data each batch uses. This route requires an unrestricted session and the original pinned input selection. Nonuniform partial-file output is unavailable.",
                "For a native `parquetDatastore` over selected immutable files, RunMat decodes one physical row group at a time through bounded range requests, without a full-file download fallback. The provider must support immutable ranges. The Parquet decoder can allocate memory for a row group, so this path requires an unrestricted workspace.",
                "From the client, use `B = tail(D, k)` to select the last global rows of a distributed numeric or logical array whose native owner retains every partition. The result stays distributed. This form requires an unrestricted workspace and supports replicated arrays and one-dimensional block and cyclic distributions. Two-dimensional block-cyclic and custom distributions do not support this form.",
                "Call `tail(D, k)` without an output to display just the selected rows if the owner permits materialization and they fit the console preview budget. The call leaves `ans` unchanged and creates no distributed value.",
            ],
        }],
        examples: &[BuiltinExample {
            id: "last-measurements",
            title: "Return the last two measurements",
            program: "measurements = [15; 18; 19; 23]; B = tail(measurements, 2);",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(B, [19; 23]));" },
        }],
        example_exemption: None,
        faqs: &[],
        links: &[BuiltinDocumentationLink {
            label: "MATLAB reference",
            target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/double.tail.html"),
        }],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "Compiled array, tabular, and display forms",
                location: "crates/runmat-vm/tests/functions.rs",
            }, BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Finite table columns, row names, times, properties and ledger reclamation",
                location: "crates/runmat-runtime/src/builtins/table/builtins/constructors/allocation.rs",
            }, BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "Client distributed row suffix and partition geometry",
                location: "crates/runmat-core/src/tests.rs",
            }, BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "Selected file datastore callback batches and tabular row-axis preservation",
                location: "crates/runmat-runtime/src/builtins/table/builtins/tall/file_datastore/tests.rs",
            }, BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "Pinned Parquet files, row groups and exact integer suffix",
                location: "crates/runmat-runtime/src/builtins/table/builtins/tall/parquet_datastore/tests.rs",
            }],
            ..BuiltinDocumentationEvidence::EMPTY
        },
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
    },
    descriptor: &TAIL_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        purity: BuiltinPurity::Impure,
        effects: &[EffectKind::UserInterface, EffectKind::FilesystemRead, EffectKind::HostCallback, EffectKind::MaySuspend, EffectKind::MayThrow],
        ..super::HEAD_ENTRY.contract
    },
    placement: BuiltinPlacementContract {
        accelerator: BuiltinAcceleratorPolicy::Optional,
        distributed: crate::BuiltinDistributedPolicy::OwnerRowSuffix,
        ..super::HEAD_ENTRY.placement
    },
    extensions: &[],
    integer_capabilities: &[
        BuiltinIntegerCapabilityDescriptor {
            form: "B = tail(integer_A, ...)",
            notes: "Selected rows retain exact host or resident integer storage.",
            ..super::HEAD_INTEGER_CAPABILITIES[0]
        },
        BuiltinIntegerCapabilityDescriptor {
            form: "B = tail(A, integer_k)",
            notes: "A positive count above the available rows selects every row.",
            ..super::HEAD_INTEGER_CAPABILITIES[1]
        },
    ],
    suppress_auto_output: true,
    ..super::HEAD_ENTRY
};

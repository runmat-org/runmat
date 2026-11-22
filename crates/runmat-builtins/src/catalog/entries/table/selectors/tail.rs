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
        description: "Use `tail(A)` to display the last eight rows in the console, or `B = tail(A)` to keep them in a variable. Pass a positive integer as the second argument to choose how many rows to select. If `A` has fewer rows, RunMat selects every row.",
        keywords: &["tail", "table", "timetable", "preview", "rows"],
        related: &["head", "table", "timetable"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "What the result keeps",
                paragraphs: &[
                    "RunMat selects along the first dimension and keeps the input class, the original row order, and the other dimensions. Tables and timetables keep their variable metadata and the selected row names or row times. Sparse data stays sparse, and categorical data keeps its category levels and their order.",
                    "A call without an output leaves `ans` unchanged. For GPU arrays, RunMat selects rows through the GPU provider and reads back the selected rows for display.",
                    "With a finite workspace budget, local previews use the same budget for indexing, formatting, and console output. A finite table or timetable needs supported variable types and standard table properties. Timetables need datetime or duration row times. Nested table variables are unavailable in this mode.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Tall and distributed arrays",
                paragraphs: &[
                    "For a tall array backed by memory or a row-wise `arrayDatastore`, `B = tail(A, k)` records a deferred row selection. Use `gather(B)` to read the rows. Calling `tail(A, k)` without an output reads and displays them. These tall forms require an unrestricted workspace.",
                    "For a supported pinned `fileDatastore`, assigned `tail` defers reading. Gathering or displaying the result processes every reader batch in source order and retains the requested suffix. The reader controls the size of each batch. This path requires the original pinned input selection and an unrestricted session; see `tall` for the supported reader modes and output types.",
                    "For a native `parquetDatastore`, gathering or displaying `tail` decodes the original immutable inputs in order and retains the requested suffix. This route needs a range-capable provider and an unrestricted workspace. The reader requests bounded byte ranges without a whole-file download fallback; decoding can still allocate memory for a row group.",
                    "From the client, `B = tail(D, k)` selects the last global rows of a native distributed numeric or logical array and returns another distributed array. Use an unrestricted workspace and a replicated, one-dimensional block or cyclic, or two-dimensional block-cyclic distribution. The execution owner must have every partition. For a two-dimensional block-cyclic array, the result keeps the worker grid, block size, and orientation. Custom distributions are unavailable.",
                    "For a distributed input, calling `tail(D, k)` without an output displays the selected rows when the execution owner can read them and they fit the console budget. This form creates no distributed result.",
                ],
            },
        ],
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
        effects: &[
            EffectKind::FilesystemRead,
            EffectKind::UserInterface,
            EffectKind::HostCallback,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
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

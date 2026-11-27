use crate::*;

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("uitable"),
    slug: Some("uitable"),
    summary: "Describe table data or display it in an app figure.",
    description: "`uitable('Data', A)` creates a descriptor with `Data`, `ColumnName`, and `RowName`. Pass a live app figure to display a bounded preview when the graphics host supports that figure.",
    keywords: &[
        "uitable",
        "ui",
        "table",
        "Data",
    ],
    related: &[
        "table",
    ],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Behavior",
            paragraphs: &[
                "The first positional argument is used as data when no `\"Data\"` option is supplied.",
                "The `Data` property accepts every numeric type. All eight integer classes retain their exact class, shape, and values in the returned descriptor object.",
                "Automatically resident data may gather transparently for this host UI boundary. Explicit `gpuArray` data is a compatibility-gated RunMat extension.",
                "uitable() creates empty cell Data and empty 0-by-1 string ColumnName and RowName arrays. The first matching Data option at even-position name/value pairs wins. Otherwise the first argument becomes Data.",
                "Without an app figure, only Data affects the descriptor. ColumnName and RowName start empty.",
                "`uitable(fig, 'Data', A)` or `uitable('Parent', fig, 'Data', A)` attaches a read-only table preview to an existing `uifigure` with an available selected graphics host. The optional Position is a four-element pixel row. This path displays up to 8 columns and up to 4096 rows of supported host matrices and tables with scalar variable entries; the table shows as many rows as fit its height, at most 16 at a time, and the mouse wheel over the table scrolls through the rest. The footer shows which rows are visible, such as `Rows 5–20 of 40`. The Data property retains the original value.",
                "The table has no cell editing, callbacks or style application yet. Unsupported live properties and inputs report an error.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Data handling and outputs",
            paragraphs: &[
                "UI descriptors are host metadata. Automatically resident data gathers through its owning provider; explicitly GPU-resident Data is available only as a RunMat extension.",
                "The descriptor path gathers accepted resident payloads without changing their numeric class, shape, complexity, or exact integer values. The selected app preview uses supported host data.",
                "Each call returns one scalar object. Calls with no retained output still validate their inputs; requesting more than one output is an error.",
            ],
        },
    ],
    examples: &[
        BuiltinExample {
            id: "standalone-descriptor-contract",
            title: "Create UI table descriptor",
            program: "u = uitable('Data', [1 2])",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isa(u, 'uitable'));\nassert(isequal(u.Data, [1 2]));\nassert(isempty(u.ColumnName));\nassert(isempty(u.RowName));",
            },
        },
    ],
    example_exemption: None,
    faqs: &[
    ],
    links: &[
        BuiltinDocumentationLink {
            label: "table",
            target: BuiltinDocumentationLinkTarget::Builtin("table"),
        },
    ],
    media: &[
    ],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[
            BuiltinDocumentationLink {
                label: "`crates/runmat-runtime/src/builtins/table/mod.rs`",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/mod.rs"),
            },
            BuiltinDocumentationLink {
                label: "Descriptor constructor and admission",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/builtins/constructors.rs"),
            },
            BuiltinDocumentationLink {
                label: "Table selector consumers",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/object/selectors.rs"),
            },
        ],
        verification: &[
            BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Descriptor semantics, integers and validation",
                location: "crates/runmat-runtime/src/builtins/table/tests.rs",
            },
            BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Typed descriptor inference",
                location: "crates/runmat-builtins/src/catalog/entries/table/descriptor_objects/tests.rs",
            },
            BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "Tabular indexing integration",
                location: "crates/runmat-vm/tests/tables_timetables.rs",
            },
        ],
        notes: &[
        ],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Stable),
};

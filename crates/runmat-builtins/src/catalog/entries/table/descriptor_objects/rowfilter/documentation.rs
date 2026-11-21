use crate::*;

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("rowfilter"),
    slug: Some("rowfilter"),
    summary: "Create a row-filter selector for tabular and Parquet workflows.",
    description: "Use `rowfilter(source)` to name the variables in a row predicate. Compare a variable with a scalar, then combine those comparisons with `&`, `|`, or `~`.",
    keywords: &[
        "rowfilter",
        "table",
        "rows",
        "filter",
    ],
    related: &[
        "vartype",
    ],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Behavior",
            paragraphs: &[
                "Pass variable names, Parquet metadata, a table, a timetable, or a selected native Parquet datastore. A datastore supplies names from its first pinned file without decoding data rows.",
                "Write `rf = rowfilter([\"Score\", \"Flag\"])`, then build a condition such as `rf.Score >= 10 & rf.Flag == true`. The result is a scalar `matlab.io.RowFilter` predicate. The Parquet evaluator supports real numeric, logical, text, datetime, and duration scalars. It compares wide integers exactly and compares zoned datetimes by instant.",
                "Pass the condition to `parquetread` or set it as the `RowFilter` property of a Parquet datastore. A predicate may reference columns excluded from the output. Missing source values remain missing during evaluation; only a true result keeps a row.",
                "RunMat also supports the legacy table-indexing form `rowfilter(source, predicate)` with its existing named predicates and logical masks. That form does not create a Parquet predicate.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Data handling and outputs",
            paragraphs: &[
                "Use a typed predicate as a row subscript on a table or timetable. For a timetable, the first dimension name also identifies its row times. Predicate evaluation requires an unrestricted host workspace. Predicates do not invoke callbacks or execute text.",
            ],
        },
    ],
    examples: &[
        BuiltinExample {
            id: "standalone-descriptor-contract",
            title: "Filter rows",
            program: "T = table([-1; 2; 3], 'VariableNames', {'A'});\nF = rowfilter({'A'}, '@gt0');\nR = T(F, :)",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::RunMat,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isa(F, 'rowfilter'));\nassert(strcmp(F.Predicate, '@gt0'));\nassert(isequal(R.A, [2; 3]));",
            },
        },
    ],
    example_exemption: None,
    faqs: &[
    ],
    links: &[
        BuiltinDocumentationLink {
            label: "vartype",
            target: BuiltinDocumentationLinkTarget::Builtin("vartype"),
        },
    ],
    media: &[
    ],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[
            BuiltinDocumentationLink {
                label: "`crates/runmat-runtime/src/builtins/table/builtins/constructors.rs`",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/builtins/constructors.rs"),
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

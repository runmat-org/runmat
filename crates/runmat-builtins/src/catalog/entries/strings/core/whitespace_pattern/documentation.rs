use crate::*;
const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection {
        heading: "Unicode whitespace",
        paragraphs: &[
            "`whitespacePattern` greedily matches one or more Unicode whitespace characters by default. One count selects an exact length and two counts select an inclusive range. Positive infinity removes the upper bound.",
            "Host integer-valued single/double and all eight native integer classes are accepted as exact controls. Use nonnegative integer scalars and supply the smaller bound first. Automatically resident counts can gather and suspend. RunMat rejects explicit `gpuArray` counts before accessing the GPU."
        ]
    },
    BuiltinDocumentationSection {
        heading: "Placement",
        paragraphs: &[
            "The pattern object is host metadata. No GPU pattern kernel or fusion form exists. In native and browser runtimes, automatic count gathering is the only possible suspension. No callback or ambient service is involved. At most one output is available."
        ]
    },
];
const EXAMPLES: &[BuiltinExample] = &[
    BuiltinExample {
        id: "leading-whitespace",
        title: "Match leading whitespace",
        program: "p = whitespacePattern; tf = startsWith(\"   abc\", p)",
        display_output: Some("tf = logical 1"),
        compatibility: BuiltinExampleCompatibility::RunMat,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(tf, true));",
        },
    },
    BuiltinExample {
        id: "bounded-whitespace",
        title: "Set an inclusive count range",
        program: "p = whitespacePattern(uint8(2), uint16(4)); tf = contains(\"   abc\", p)",
        display_output: Some("tf = logical 1"),
        compatibility: BuiltinExampleCompatibility::RunMat,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(tf, true));",
        },
    },
];
pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("whitespacePattern"),
    slug: Some("whitespacePattern"),
    summary: "Create a pattern matching whitespace characters.",
    description: "Create a greedy Unicode whitespace pattern with optional exact or inclusive bounded counts.",
    keywords: &[
        "whitespacePattern",
        "whitespace",
        "strings",
        "pattern",
        "matlab",
        "compatibility"
    ],
    related: &[
        "string",
        "char",
        "pattern"
    ],
    sections: SECTIONS,
    examples: EXAMPLES,
    example_exemption: None,
    faqs: &[
    ],
    links: &[
        BuiltinDocumentationLink {
            label: "string",
            target: BuiltinDocumentationLinkTarget::Builtin("string")
        },
        BuiltinDocumentationLink {
            label: "char",
            target: BuiltinDocumentationLinkTarget::Builtin("char")
        },
        BuiltinDocumentationLink {
            label: "Implementation",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/core/whitespace_pattern.rs")
        }
    ],
    media: &[
    ],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[
            BuiltinDocumentationLink {
                label: "Implementation",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/strings/core/whitespace_pattern.rs")
            }
        ],
        verification: &[
            BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "bounded counts and residency",
                location: "builtins::strings::core::patterns::tests"
            }
        ],
        notes: &[
            "The count applies to the entire whitespace run."
        ]
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Stable),
};

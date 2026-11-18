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
    errors: &[INVALID, TAIL_TOO_MANY_OUTPUTS],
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
                "Call `tail(A)` or `tail(A, k)` without an output to display the selected rows in the console. The call leaves `ans` unchanged.",
                "The result retains the input class, row order, and trailing dimensions. Tables retain variable metadata and selected row names or times. A GPU array uses its owning provider's indexed read.",
                "Sparse variables stay sparse. For datetime, duration, and calendar duration values, the same row selection applies to every component and keeps the original metadata.",
                "With finite host memory, table and timetable subsets retain their original properties through admitted column and row-axis owners. Named rows are selected by ordinal, and datetime or duration row times are selected without extrapolation. Empty-width tables retain their row count. Dense numeric, logical, text and cell columns use the admitted indexing path; sparse columns stay sparse.",
                "Display and top-level categorical selection still require an unrestricted workspace. The finite tabular route requires canonical property storage and datetime or duration timetable axes. Nested table variables and variables without an indexing or temporal row owner remain unsupported. Ordinary workspace selection keeps its existing behavior. Tall and distributed inputs are outside this implementation.",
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
        effects: &[EffectKind::UserInterface, EffectKind::MaySuspend, EffectKind::MayThrow],
        ..super::HEAD_ENTRY.contract
    },
    placement: BuiltinPlacementContract {
        accelerator: BuiltinAcceleratorPolicy::Optional,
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

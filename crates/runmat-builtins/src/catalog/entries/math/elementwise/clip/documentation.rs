use crate::*;

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("clip"),
    slug: Some("clip"),
    summary: "Clip values to inclusive lower and upper bounds.",
    description: "`clip(X,lower,upper)` replaces values below the lower bound or above the upper bound and preserves the size and class of X. Missing input values stay unchanged. Bounds broadcast into the existing input geometry; they cannot expand the result.",
    keywords: &["clip", "bounds", "range", "clipping"],
    related: &["min", "max", "isbetween", "rescale"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Clip numeric and logical arrays",
            paragraphs: &[
                "Real dense double, single, logical and all eight integer classes use borrowed native storage. Comparisons preserve wide integer ordering. Only selected bound values are converted to the input class, using the ordinary integer rounding and saturation rules. Negative and positive infinity remove lower and upper clipping respectively.",
                "For dense X, either bound can use real or logical sparse storage. A sparse scalar, row, column or matrix broadcasts into X, including across pages. Implicit sparse entries are zero. RunMat also accepts its native sparse integer bounds and compares them exactly. The result stays dense and preserves the size and class of X.",
                "Every lower bound must compare less than or equal to its upper bound; missing bounds report an error. NaN input elements are preserved.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Clip datetime and duration arrays",
            paragraphs: &[
                "Unzoned datetime and duration inputs clip their real floating components using bounds of the same temporal class. Use a double scalar `-Inf` or `Inf`, including a one-element double array, to leave the lower or upper side unchanged. The result keeps the input shape, Format, class and retained object metadata. Missing NaT and duration components stay missing.",
                "Zoned datetime arrays and table or timetable variables can come from POSIX time in UTC, a fixed offset, or a bundled IANA zone such as `America/New_York`. To create a scalar bound without POSIX arithmetic, use `datetime(2024,1,1,'TimeZone','UTC')` or a fixed offset. RunMat compares the instants and keeps the input TimeZone and Format. Named-zone civil constructors and zoned component arrays remain unavailable. Finite numeric bounds and calendarDuration inputs report an error.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Clip ordinal categories",
            paragraphs: &[
                "Categorical input must be ordinal. Categorical bounds must have the same categories in the same order. Text scalar, string-array and cell-array bounds identify existing input categories. Bounds outside the category dictionary report an error. The result retains its categories, order and protection metadata; undefined observations remain undefined.",
                "Use a double scalar `-Inf` or `Inf` to leave the lower or upper side unchanged. Categorical clipping admits text-bound code storage before conversion and checks cancellation during dictionary lookup. Nonordinal categorical arrays do not define the ordering needed for clipping.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Choose table variables and keep original values",
            paragraphs: &[
                "Table and timetable inputs accept DataVariables as a character vector or string scalar, a string array or cell array of names, a numeric index vector, a logical vector with optional trailing false values omitted, a pattern object, a logical-scalar predicate function, or a vartype selector. Row and column character vectors name a single variable; the shape of an array of names does not restrict the selection. Variables outside the selection pass through unchanged. Each selected variable uses the same clipping rules as an independent array.",
                "Use `DataVariables=vartype(\"integer\")` to select integer-class variables without clipping floating-point or logical variables. This tests the class, not whether the values happen to be whole numbers.",
                "Use `clip(T,0,5,DataVariables=\"Var\"+digitsPattern(1))` to clip columns whose full names are `Var` followed by one Unicode decimal digit. Names such as `Var12` are unchanged. This selector works in finite-memory sessions.",
                "Use one-row tables with matching variable names for mixed-type bounds. With DataVariables, the bound tables may include other input variables; each bound variable must still have one row. Without DataVariables, the bound tables select the variables to clip. If you supply two bound tables, they must select the same set in this case. Use tables for bounds, even when the input is a timetable.",
                "ReplaceValues defaults to true. Specify false or 0 to retain the original variables and append clipped variables named with the _clipped suffix. Name collisions receive numeric suffixes. Row names, timetable row times, Format and other retained table metadata are preserved; appended variables receive empty unit and description metadata.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Run within allocation limits",
            paragraphs: &[
                "Numeric, temporal and categorical host execution admits broadcast metadata and exact final output storage before selection. Tabular replacement borrows variable names and bound dictionaries and uses exact field replacement, including mixed-type one-row table bounds. Name, index, logical and vartype selections use an admitted bitmap. Predicate selections use exact argument slots and the existing selected-callable admission path. The scan checks cancellation and resource authority at bounded work intervals. An empty selection preserves the original table record and metadata without allocating a replacement record.",
                "ReplaceValues=false also supports finite managed host execution. Only operated columns occupy its admitted append batch while the table owner constructs exact appended names, variable storage and metadata. Original columns, row names and timetable row times remain unchanged.",
                "Pattern selectors match whole variable names in every session. Literal patterns, patterns with one contiguous decimal run and regex patterns made only of literal alternatives match without compiling a regular expression. Other patterns, such as regexpPattern(\"(Height|Width)_\\d+\") or \"Var\"+lettersPattern, compile once per call. In a finite-memory session the compiled expression's memory is charged to the session for the duration of the call; a pattern whose automata exceed the session's remaining memory reports RunMat:DataVariables:AllocationFailed.",
                "X can be a GPU-resident array. RunMat clips the values on the host and returns the result to the same device with the class of X. If only a bound is resident, the result stays on the host. Sparse and complex X are not supported: the MathWorks reference lists only full real numeric, logical, categorical, datetime, duration, table and timetable inputs.",
            ],
        },
    ],
    examples: &[BuiltinExample {
        id: "native-bounds",
        title: "Clip matrix columns",
        program: "X = [1 1; 3 3; 7 7]; C = clip(X,[2 4],6);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(C, [2 4;3 4;6 6])); assert(isequal(size(C),size(X)));",
        },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MathWorks R2026a clip reference",
        target: BuiltinDocumentationLinkTarget::Source(
            "https://jp.mathworks.com/help/matlab/ref/clip.html",
        ),
    }],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Runtime host selection",
            target: BuiltinDocumentationLinkTarget::Source(
                "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/elementwise/clip/numeric.rs",
            ),
        }],
        verification: &[
            BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Native clipping and managed ownership",
                location: "crates/runmat-runtime/src/builtins/math/elementwise/clip/tests.rs",
            },
            BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Tabular bound selection, callbacks and metadata",
                location: "crates/runmat-runtime/src/builtins/table/object/clip.rs",
            },
        ],
        notes: &["Reviewed against the MathWorks R2026a clip reference (jp.mathworks.com/help/matlab/ref/clip.html, labeled R2026a): syntaxes, input classes, array and one-row table bound forms, DataVariables forms (names, pattern, indices, logical vector, predicate, vartype) and ReplaceValues are implemented. The reference documents one-row table bounds for tabular input; the later English page's same-size table bounds are not part of R2026a. The reference does not list sparse or complex X, NaN bounds, or GPU arrays; RunMat rejects sparse and complex X and NaN (missing) bounds, and clips resident arrays on the host."],
    },
    ..crate::TIMES_CATALOG_ENTRY.documentation
};

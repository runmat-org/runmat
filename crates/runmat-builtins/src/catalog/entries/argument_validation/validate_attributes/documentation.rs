use crate::*;
pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("validateattributes"),
    slug: Some("validateattributes"),
    summary: "Check that an input has one of a set of classes and every listed size, range and type attribute.",
    description: "`validateattributes(A, classes, attributes)` returns nothing when `A` passes and throws an error when it does not. `classes` lists accepted class names ('numeric' accepts any numeric class; an empty value accepts any class). `attributes` lists checks such as 'scalar', 'vector', 'size', [3 NaN], 'positive', '>', 0, 'integer' or 'increasing'. The optional `funcName`, `varName` and `argIndex` inputs name the caller and the input in the error identifier and message.",
    keywords: &["validateattributes", "input validation", "argument checking", "attributes", "MATLAB compatibility"],
    related: &["mustBeA", "mustBePositive", "validatestring", "inputParser", "isa"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Call forms",
            paragraphs: &[
                "`validateattributes(A,classes,attributes)`, `validateattributes(A,classes,attributes,argIndex)`, `validateattributes(A,classes,attributes,funcName)`, `validateattributes(A,classes,attributes,funcName,varName)` and `validateattributes(A,classes,attributes,funcName,varName,argIndex)`.",
                "`classes` is a character vector, a cell array of character vectors or a string array. Each element names a class: 'half', 'single', 'double', the eight integer classes, 'logical', 'char', 'string', 'struct', 'cell', 'table', 'timetable', 'function_handle', 'numeric' (any numeric class) or any other class name, which matches through `isa`. Class checks use the underlying type of the value.",
                "`attributes` is a cell array or a string array. Attributes that take a value ('size', 'numel', 'ncols', 'nrows', 'ndims', '>', '>=', '<', '<=') take it as the next cell element, so they need a cell array.",
                "`funcName` and `varName` are character vectors or string scalars; '' and a missing string are ignored. `argIndex` is a positive integer.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Attributes",
            paragraphs: &[
                "Size and shape: '2d' (two dimensions), '3d' (three or fewer dimensions), 'column' (N-by-1), 'row' (1-by-N), 'scalar' (1-by-1), 'scalartext' (a string scalar or character vector, including ''), 'vector' (row, column or scalar), 'size', [d1,...,dN] (NaN skips a dimension), 'numel', N, 'ncols', N, 'nrows', N, 'ndims', N, 'square', 'diag', 'nonempty' (no dimension is zero) and 'nonsparse'.",
                "Range: '>', N, '>=', N, '<', N, '<=', N, 'finite' and 'nonnan'.",
                "Type and order: 'binary' (only 0 and 1), 'even', 'odd', 'integer', 'real', 'nonnegative', 'nonzero', 'positive', 'decreasing', 'increasing', 'nondecreasing' and 'nonincreasing'. The order attributes compare consecutive elements of a vector, or of each column of a matrix, and fail on NaN. Sign, range and integer attributes fail for complex values.",
            ],
        },
        BuiltinDocumentationSection {
            heading: "Errors",
            paragraphs: &[
                "A class failure reads `Expected input to be one of these types:` followed by a blank line, the accepted classes ('numeric' is listed as its ten classes), another blank line and `Instead its type was <class>.` Its identifier is `MATLAB:invalidType`.",
                "An attribute failure reads, for example, `Expected input to be positive.`, `Expected input to be of size 4x6x2 when it is actually size 3x5x2.` or `Expected input to be an array with all of the values < 10.` The identifier names the attribute, for example `MATLAB:expectedPositive`, `MATLAB:incorrectSize` or `MATLAB:notLess`.",
                "`argIndex` and `varName` change the subject of the message: `Expected input number 2 to be ...`, `Expected X to be ...` or `Expected input number 2, X, to be ...`. `funcName` becomes part of the identifier: `MATLAB:findVolume:invalidType`.",
                "Malformed classes, attributes or trailing inputs raise `MATLAB:validateattributes:invalidArgument` before A is checked.",
            ],
        },
    ],
    examples: &[
        BuiltinExample {
            id: "range",
            title: "Checking values against a range",
            program: "A = int8(magic(4));\ntry\n    validateattributes(A, {'uint8','int8'}, {'>',0,'<',10}, 'Rankings');\n    msg = '';\ncatch err\n    msg = err.message;\n    id = err.identifier;\nend",
            display_output: Some("msg = 'Expected input to be an array with all of the values < 10.'\nid = 'MATLAB:Rankings:notLess'"),
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(strcmp(msg, 'Expected input to be an array with all of the values < 10.'));\nassert(strcmp(id, 'MATLAB:Rankings:notLess'));",
            },
        },
        BuiltinExample {
            id: "size",
            title: "Checking the size of an array",
            program: "A = rand(3,5,2);\ntry\n    validateattributes(A, {'numeric'}, {'size',[4,6,2]});\ncatch err\n    msg = err.message;\nend",
            display_output: Some("msg = 'Expected input to be of size 4x6x2 when it is actually size 3x5x2.'"),
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(strcmp(msg, 'Expected input to be of size 4x6x2 when it is actually size 3x5x2.'));",
            },
        },
    ],
    example_exemption: None,
    faqs: &[BuiltinDocumentationFaq {
        question: "Should new code use validateattributes or an arguments block?",
        answer: "An `arguments` block validates inputs declaratively and is the recommended form for new functions. `validateattributes` remains available for code that checks inputs in the function body or through inputParser.",
    }],
    links: &[BuiltinDocumentationLink {
        label: "`arguments` blocks",
        target: BuiltinDocumentationLinkTarget::Documentation("../language/arguments"),
    }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Implementation",
            target: BuiltinDocumentationLinkTarget::Source(
                "crates/runmat-runtime/src/builtins/common/validation/validate_attributes.rs",
            ),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "validateattributes tests",
            location: "builtins::common::validation::validate_attributes::tests",
        }],
        notes: &["Reference: www.mathworks.com/help/matlab/ref/validateattributes.html"],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Stable),
};

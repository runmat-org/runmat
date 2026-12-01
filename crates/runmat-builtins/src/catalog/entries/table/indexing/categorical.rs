//! Categorical and nominal parenthesis indexing and assignment, and `categories`.
use crate::*;

const IMPLEMENTATION: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Runtime categorical indexing",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/containers/categorical/assign.rs"),
};
const EVIDENCE: BuiltinDocumentationEvidence = BuiltinDocumentationEvidence {
    implementation: &[IMPLEMENTATION],
    verification: &[BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::UnitTest,
        label: "Categorical and nominal indexing, assignment, deletion and categories",
        location: "crates/runmat-core/src/tests/data_family_programs.rs",
    }],
    notes: &[],
};
const CATEGORICAL_PAGE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks categorical reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/matlab/ref/categorical.html",
    ),
};
const CATEGORIES_PAGE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks add and remove categories",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/matlab/matlab_prog/add-and-remove-categories.html",
    ),
};
const NOMINAL_PAGE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks nominal reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/stats/nominal.html",
    ),
};

const ASSIGNMENT_RULES: &[&str] = &[
    "The assigned value can be an array of the same class, a character vector, a string array or a cell array of character vectors. A scalar value fills every selected element; otherwise the value must have as many elements as the selection.",
    "A value that is not yet a category of an unprotected array becomes a new category, added after the existing ones. A protected array, which includes every ordinal array, admits only its existing categories and errors otherwise. Assigning an ordinal array into an ordinal array requires the same categories in the same order.",
    "`''`, `'<undefined>'` and missing strings assign undefined elements. Assigning beyond the end grows the array and fills the gap with undefined elements.",
    "`A(indices) = []` deletes the selected elements. The categories stay, including ones no element uses any more.",
];

const A: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A categorical array.",
};
const S: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "S",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Standard subscript structure with one parenthesis step.",
};
const RHS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "B",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Categorical array, text, or [] to delete.",
};
const OUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "out",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Array of the receiver class with the selected or updated elements.",
};
const CATEGORY_NAMES: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "C",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Column cell array of character vectors, one per category.",
};
const ERRORS: &[BuiltinErrorDescriptor] = &[
    super::super::shared::TABLE_ERROR_INVALID_ARGUMENT,
    super::super::shared::TABLE_ERROR_INVALID_INDEX,
    super::super::shared::TABLE_ERROR_INVALID_VARIABLE,
];

const fn method_descriptor(signatures: &'static [BuiltinSignatureDescriptor]) -> BuiltinDescriptor {
    BuiltinDescriptor {
        signatures,
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::MethodOnly,
        errors: ERRORS,
    }
}

const CATEGORICAL_SUBSREF_DESCRIPTOR: BuiltinDescriptor =
    method_descriptor(&[BuiltinSignatureDescriptor {
        label: "out = categorical.subsref(A, S)",
        inputs: &[A, S],
        outputs: &[OUT],
    }]);
const CATEGORICAL_SUBSASGN_DESCRIPTOR: BuiltinDescriptor =
    method_descriptor(&[BuiltinSignatureDescriptor {
        label: "out = categorical.subsasgn(A, S, B)",
        inputs: &[A, S, RHS],
        outputs: &[OUT],
    }]);
const NOMINAL_SUBSASGN_DESCRIPTOR: BuiltinDescriptor =
    method_descriptor(&[BuiltinSignatureDescriptor {
        label: "out = nominal.subsasgn(A, S, B)",
        inputs: &[
            BuiltinParamDescriptor {
                description: "A legacy nominal array.",
                ..A
            },
            S,
            RHS,
        ],
        outputs: &[OUT],
    }]);
const CATEGORIES_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "C = categories(A)",
        inputs: &[A],
        outputs: &[CATEGORY_NAMES],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: ERRORS,
};

const CATEGORICAL_SUBSREF_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("categorical.subsref"),
    slug: Some("categorical.subsref"),
    summary: "Select elements of a categorical array.",
    description: "`A(indices)` selects elements of a categorical array with the ordinary array index rules. The result is categorical and keeps every category of `A`, including unused ones.",
    keywords: &["categorical", "subsref", "indexing"],
    related: &["categorical", "categorical.subsasgn", "categories"],
    sections: &[BuiltinDocumentationSection {
        heading: "Select elements",
        paragraphs: &[
            "Numeric, logical, colon, `end` and multidimensional selectors follow numeric arrays. Undefined elements stay undefined, and the `Ordinal` and `Protected` settings carry over.",
            "Categorical arrays have no public properties, so dotted and brace indexing error.",
        ],
    }],
    examples: &[BuiltinExample {
        id: "select-categorical",
        title: "Select elements and keep the categories",
        program: "A = categorical([\"r\" \"g\" \"b\" \"g\"]); B = A([2 4]);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(size(B),[1 2])); assert(isequal(cellstr(B),{'g' 'g'})); assert(isequal(categories(B),{'b';'g';'r'}));",
        },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[CATEGORICAL_PAGE, IMPLEMENTATION],
    media: &[],
    evidence: EVIDENCE,
    introduced: None,
    status: None,
};

const CATEGORICAL_SUBSASGN_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("categorical.subsasgn"),
    slug: Some("categorical.subsasgn"),
    summary: "Assign or delete elements of a categorical array.",
    description: "`A(indices) = B` assigns categories to elements of a categorical array, adding new categories to an unprotected array. `A(indices) = []` deletes elements.",
    keywords: &["categorical", "subsasgn", "assignment", "add categories", "delete"],
    related: &["categorical", "categorical.subsref", "categories"],
    sections: &[BuiltinDocumentationSection {
        heading: "Assignment rules",
        paragraphs: ASSIGNMENT_RULES,
    }],
    examples: &[BuiltinExample {
        id: "assign-categorical",
        title: "Assign a new category, then delete an element",
        program: "A = categorical({'red' 'blue' 'red'}); A(2) = 'green'; A(4) = \"blue\"; A(1) = [];",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(cellstr(A),{'green' 'red' 'blue'})); assert(isequal(categories(A),{'blue';'red';'green'}));",
        },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[CATEGORICAL_PAGE, CATEGORIES_PAGE, IMPLEMENTATION],
    media: &[],
    evidence: EVIDENCE,
    introduced: None,
    status: None,
};

const NOMINAL_SUBSASGN_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("nominal.subsasgn"),
    slug: Some("nominal.subsasgn"),
    summary: "Assign or delete elements of a nominal array.",
    description: "`A(indices) = B` assigns levels to elements of a nominal array, adding a level for a new label. `A(indices) = []` deletes elements. Nominal arrays follow the categorical assignment rules.",
    keywords: &["nominal", "subsasgn", "assignment", "levels"],
    related: &["nominal", "nominal.subsref", "nominal.addlevels"],
    sections: &[BuiltinDocumentationSection {
        heading: "Assignment rules",
        paragraphs: ASSIGNMENT_RULES,
    }],
    examples: &[BuiltinExample {
        id: "assign-nominal",
        title: "Assign labels to a nominal array",
        program: "A = nominal({'r' 'b'; 'g' 'r'}); A(1,1) = 'g'; A(2,:) = {'y'};",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(cellstr(A),{'g' 'b'; 'y' 'y'})); assert(isequal(getlabels(A),{'b' 'g' 'r' 'y'}));",
        },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[NOMINAL_PAGE, CATEGORICAL_PAGE, IMPLEMENTATION],
    media: &[],
    evidence: EVIDENCE,
    introduced: None,
    status: None,
};

const CATEGORIES_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("categories"),
    slug: Some("categories"),
    summary: "List the categories of a categorical array.",
    description: "`C = categories(A)` returns the categories of `A` as a column cell array of character vectors, in category order. The list includes categories that no element uses.",
    keywords: &["categories", "categorical", "category names"],
    related: &["categorical", "cellstr", "categorical.subsasgn"],
    sections: &[BuiltinDocumentationSection {
        heading: "Category order",
        paragraphs: &[
            "The order is the category order of `A`: the order given to `categorical`, or sorted unique values by default, followed by categories added by assignment or concatenation. An array with no categories returns a 0-by-1 cell array.",
        ],
    }],
    examples: &[BuiltinExample {
        id: "list-categories",
        title: "List categories, including unused ones",
        program: "A = categorical({'b' 'a'}, {'a' 'b' 'c'}); C = categories(A);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(C,{'a';'b';'c'}));",
        },
    }],
    example_exemption: None,
    faqs: &[],
    links: &[
        BuiltinDocumentationLink {
            label: "MathWorks categories reference",
            target: BuiltinDocumentationLinkTarget::External(
                "https://www.mathworks.com/help/matlab/ref/categorical.categories.html",
            ),
        },
        IMPLEMENTATION,
    ],
    media: &[],
    evidence: EVIDENCE,
    introduced: None,
    status: None,
};

pub(super) const CATEGORICAL_SUBSREF_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "categorical.subsref",
    CATEGORICAL_SUBSREF_DOCUMENTATION,
    &CATEGORICAL_SUBSREF_DESCRIPTOR,
    super::inference::categorical_subsref,
    false,
    &[],
);
pub(super) const CATEGORICAL_SUBSASGN_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "categorical.subsasgn",
    CATEGORICAL_SUBSASGN_DOCUMENTATION,
    &CATEGORICAL_SUBSASGN_DESCRIPTOR,
    super::inference::categorical_subsasgn,
    true,
    &[],
);
pub(super) const NOMINAL_SUBSASGN_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "nominal.subsasgn",
    NOMINAL_SUBSASGN_DOCUMENTATION,
    &NOMINAL_SUBSASGN_DESCRIPTOR,
    super::inference::nominal_subsasgn,
    true,
    &[],
);
pub(super) const CATEGORIES_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "categories",
    CATEGORIES_DOCUMENTATION,
    &CATEGORIES_DESCRIPTOR,
    super::inference::categories,
    false,
    &[],
);

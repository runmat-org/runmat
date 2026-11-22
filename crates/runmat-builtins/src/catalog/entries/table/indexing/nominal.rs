//! Legacy nominal read methods; these identities do not create global aliases.
use crate::*;

const A: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A legacy nominal array.",
};
const QUERY: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "levels",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Character, string or cell array of character-vector level labels.",
};
const MEMBERSHIP: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "tf",
    ty: BuiltinParamType::LogicalArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "True for each label in the dictionary, including unused levels.",
};
const UPDATED: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "B",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Nominal array with the original observation shape and the updated dictionary.",
};
const S: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "S",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Standard subscript structure or structure array.",
};
const LABELS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "labels",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Row cell array of character-vector level labels.",
};
const LEVELS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "L",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Row nominal array with one observation per declared level.",
};
const DIMENSION: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "dim",
    ty: BuiltinParamType::NumericScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Positive single or double integer selecting a dimension.",
};
const COUNTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "C",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Double array with one count for each declared level along the selected dimension.",
};
const UNDEFINED: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "tf",
    ty: BuiltinParamType::LogicalArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Logical array with the same size as A, true for undefined observations.",
};
const OUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "out",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Selected nominal array or the result of a declared method path.",
};
const ERRORS: &[BuiltinErrorDescriptor] = &[
    super::super::shared::TABLE_ERROR_INVALID_ARGUMENT,
    super::super::shared::TABLE_ERROR_INVALID_INDEX,
    super::super::shared::TABLE_ERROR_INVALID_VARIABLE,
];
const GETLABELS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "labels = nominal.getlabels(A)",
        inputs: &[A],
        outputs: &[LABELS],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const ISLEVEL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "tf = islevel(levels, A)", inputs: &[QUERY, A], outputs: &[MEMBERSHIP],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: ERRORS,
};
const DROPLEVELS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor { label: "B = nominal.droplevels(A)", inputs: &[A], outputs: &[UPDATED] },
        BuiltinSignatureDescriptor { label: "B = nominal.droplevels(A, oldlevels)", inputs: &[A, BuiltinParamDescriptor { name: "oldlevels", ..QUERY }], outputs: &[UPDATED] },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const ADDLEVELS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "B = nominal.addlevels(A, newlevels)",
        inputs: &[A, BuiltinParamDescriptor { name: "newlevels", ..QUERY }], outputs: &[UPDATED],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const SETLABELS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "B = nominal.setlabels(A, labels)",
            inputs: &[A, BuiltinParamDescriptor { name: "labels", ..QUERY }], outputs: &[UPDATED],
        },
        BuiltinSignatureDescriptor {
            label: "B = nominal.setlabels(A, labels, levels)",
            inputs: &[A, BuiltinParamDescriptor { name: "labels", ..QUERY }, QUERY], outputs: &[UPDATED],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const GETLEVELS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "L = nominal.getlevels(A)",
        inputs: &[A],
        outputs: &[LEVELS],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const LEVELCOUNTS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor { label: "C = nominal.levelcounts(A)", inputs: &[A], outputs: &[COUNTS] },
        BuiltinSignatureDescriptor { label: "C = nominal.levelcounts(A, dim)", inputs: &[A, DIMENSION], outputs: &[COUNTS] },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const ISUNDEFINED_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "tf = nominal.isundefined(A)",
        inputs: &[A],
        outputs: &[UNDEFINED],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};
const SUBSREF_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "out = nominal.subsref(A, S)",
        inputs: &[A, S],
        outputs: &[OUT],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::MethodOnly,
    errors: ERRORS,
};

const IMPLEMENTATION: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Runtime nominal read methods",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/builtins/indexing.rs"),
};
const EVIDENCE: BuiltinDocumentationEvidence = BuiltinDocumentationEvidence {
    implementation: &[IMPLEMENTATION],
    verification: &[BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::UnitTest, label: "Nominal read indexing, finite labels, and undefined observations",
        location: "crates/runmat-runtime/src/builtins/table/tests/indexing_methods.rs",
    }],
    notes: &["Current primary references describe legacy operations. Exact R2026a archive pages and an independent pinned runtime receipt remain unavailable; see docs/development/nominal-compatibility.md."],
};

const GETLABELS_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("nominal.getlabels"), slug: Some("nominal.getlabels"),
    summary: "Read the declared level labels of a nominal array.",
    description: "`A.getlabels()` returns a row cell array of character vectors in dictionary order, including unused levels. This method belongs to nominal arrays, not categorical arrays.",
    keywords: &["nominal", "getlabels", "labels", "levels"],
    related: &["nominal", "nominal.subsref"],
    sections: &[BuiltinDocumentationSection { heading: "Allocate the label result", paragraphs: &[
        "Direct selected-method invocation supports finite managed host outputs through exact rooted slots, character storage and Cell shape admission. It copies labels without replacing the dictionary.",
        "Dotted method resolution currently requires unrestricted host workspace. Ordinal receivers and other legacy methods are not admitted by this nominal method.",
    ]}],
    examples: &[BuiltinExample {
        id: "read-level-labels", title: "Read unused and observed levels",
        program: "A = nominal([3 1], {'low','high','unused'}, [1 3 5]); labels = A.getlabels();",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(labels, {'low','high','unused'}));" },
    }],
    example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MathWorks getlabels reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/stats/nominal.getlabels.html") }, IMPLEMENTATION],
    media: &[], evidence: EVIDENCE, introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
const GETLEVELS_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("nominal.getlevels"), slug: Some("nominal.getlevels"),
    summary: "List the declared levels of a nominal array.",
    description: "`getlevels(A)` returns a row nominal array with one observation per level, in dictionary order. Unused levels appear in the result.",
    keywords: &["nominal", "getlevels", "dictionary"],
    related: &["nominal", "nominal.getlabels", "nominal.levelcounts"],
    sections: &[BuiltinDocumentationSection { heading: "Read the level dictionary", paragraphs: &[
        "The result shares the original level dictionary. RunMat returns a 1-by-0 nominal array when the dictionary is empty; this shape awaits a pinned R2026a comparison.",
        "The directly selected method admits its result under finite host memory. Dotted lookup currently requires unrestricted host workspace.",
    ]}],
    examples: &[BuiltinExample {
        id: "list-declared-levels", title: "Include a level with no observations",
        program: "A = nominal([3 1], {'low','high','unused'}, [1 3 5]); L = getlevels(A);",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(strcmp(class(L),'nominal')); assert(isequal(size(L),[1 3])); assert(isequal(levelcounts(L),[1 1 1]));" },
    }],
    example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MathWorks getlevels reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/stats/nominal.getlevels.html") }, IMPLEMENTATION],
    media: &[], evidence: EVIDENCE, introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
const ISLEVEL_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("islevel"), slug: Some("islevel"),
    summary: "Check whether labels name levels of a nominal array.",
    description: "`islevel(levels,A)` returns true for every label present in the nominal dictionary, even if no observation uses that level.",
    keywords: &["nominal", "islevel", "membership"],
    related: &["nominal", "nominal.getlevels", "nominal.droplevels"],
    sections: &[BuiltinDocumentationSection { heading: "Supply labels", paragraphs: &[
        "A string or cell array keeps its input shape. A character vector supplies one label; a character matrix supplies one label per row. RunMat removes trailing character padding before comparing labels.",
        "The array in the second argument must have class nominal. The logical result supports finite managed host allocation.",
    ]}],
    examples: &[BuiltinExample {
        id: "check-level-membership", title: "Check unused and absent levels",
        program: "A = nominal([3 1], {'low','high','unused'}, [1 3 5]); tf = islevel({'unused','absent'},A);",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(tf,logical([1 0])));" },
    }],
    example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MathWorks islevel reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/stats/nominal.islevel.html") }, IMPLEMENTATION],
    media: &[], evidence: EVIDENCE, introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
const DROPLEVELS_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("nominal.droplevels"), slug: Some("nominal.droplevels"),
    summary: "Remove unused or named levels from a nominal array.",
    description: "`droplevels(A)` removes levels with no observations. Pass labels as the second argument to remove named levels and mark their observations undefined.",
    keywords: &["nominal", "droplevels", "dictionary", "undefined"],
    related: &["nominal", "nominal.getlabels", "islevel"],
    sections: &[BuiltinDocumentationSection { heading: "Remove levels", paragraphs: &[
        "The result keeps the same array shape and the original order of the remaining levels. The input array is unchanged.",
        "A direct call admits the level remap, code and dictionary storage, and new object metadata under finite host memory. Dotted lookup requires unrestricted host workspace.",
        "RunMat rejects unknown labels in an explicit removal list.",
    ]}],
    examples: &[BuiltinExample {
        id: "remove-nominal-levels", title: "Remove an observed level",
        program: "A = nominal([3 1], {'low','high','unused'}, [1 3 5]); B = droplevels(A,{'high'});",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(getlabels(B),{'low','unused'})); assert(isequal(isundefined(B),logical([1 0])));" },
    }],
    example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MathWorks droplevels reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/stats/nominal.droplevels.html") }, IMPLEMENTATION],
    media: &[], evidence: EVIDENCE, introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
const ADDLEVELS_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("nominal.addlevels"), slug: Some("nominal.addlevels"),
    summary: "Append levels to a nominal array.",
    description: "`addlevels(A,newlevels)` appends declared levels in the supplied order. No existing observation changes, and the new levels start unused.",
    keywords: &["nominal", "addlevels", "dictionary"],
    related: &["nominal", "nominal.droplevels", "nominal.levelcounts"],
    sections: &[BuiltinDocumentationSection { heading: "Add labels", paragraphs: &[
        "Use a string array, a cell array of character vectors, or character rows. Each label must be nonempty and distinct from the existing and other new labels.",
        "Direct calls support finite host memory through measured output and dictionary remapping. Dotted lookup currently requires unrestricted host workspace.",
    ]}],
    examples: &[BuiltinExample {
        id: "add-unused-nominal-level", title: "Append an unused level",
        program: "A = nominal([3 1], {'low','high'}, [1 3]); B = addlevels(A,{'new'});",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(getlabels(B),{'low','high','new'})); assert(isequal(levelcounts(B),[1 1 0]));" },
    }],
    example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MathWorks addlevels reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/stats/nominal.addlevels.html") }, IMPLEMENTATION],
    media: &[], evidence: EVIDENCE, introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
const SETLABELS_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("nominal.setlabels"), slug: Some("nominal.setlabels"),
    summary: "Rename levels of a nominal array.",
    description: "`setlabels(A,labels)` renames all levels in dictionary order. Pass the old labels as the third argument to rename only those levels.",
    keywords: &["nominal", "setlabels", "rename"],
    related: &["nominal", "nominal.addlevels", "nominal.getlabels"],
    sections: &[BuiltinDocumentationSection { heading: "Rename together", paragraphs: &[
        "Supply one new label for each level being renamed. RunMat resolves all selected levels against the input dictionary before renaming, so two selected levels can swap names. The result keeps the input shape, level order and undefined observations.",
        "RunMat requires distinct, nonempty final labels. Direct calls support finite host memory; dotted lookup requires unrestricted workspace.",
    ]}],
    examples: &[BuiltinExample {
        id: "rename-selected-nominal-level", title: "Rename one level",
        program: "A = nominal([3 1], {'low','high'}, [1 3]); B = setlabels(A,{'upper'},{'high'});",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(getlabels(B),{'low','upper'})); assert(isequal(size(B),size(A)));" },
    }],
    example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MathWorks setlabels reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/stats/nominal.setlabels.html") }, IMPLEMENTATION],
    media: &[], evidence: EVIDENCE, introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
const LEVELCOUNTS_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("nominal.levelcounts"), slug: Some("nominal.levelcounts"),
    summary: "Count observations at each nominal level.",
    description: "`levelcounts(A)` counts each declared level along the first nonsingleton dimension. Use `levelcounts(A, dim)` to choose a dimension. Counts follow dictionary order, and unused levels receive zero.",
    keywords: &["nominal", "levelcounts", "count", "dimension"],
    related: &["nominal", "nominal.getlevels", "nominal.isundefined"],
    sections: &[BuiltinDocumentationSection { heading: "Choose the count dimension", paragraphs: &[
        "For a matrix, `dim = 1` counts down columns and `dim = 2` counts across rows. RunMat replaces that axis with the level axis, keeps the other dimensions, and skips undefined observations.",
        "The directly selected method admits its result under finite host memory. Dotted lookup currently requires unrestricted host workspace.",
    ]}],
    examples: &[BuiltinExample {
        id: "count-by-row", title: "Count each level across rows",
        program: "A = nominal([1 1 2;2 2 NaN], {'low','high','unused'}, [1 2 3]); C = levelcounts(A,2);",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(C,[2 1 0;0 2 0]));" },
    }],
    example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MathWorks levelcounts reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/stats/nominal.levelcounts.html") }, IMPLEMENTATION],
    media: &[], evidence: EVIDENCE, introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
const ISUNDEFINED_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("nominal.isundefined"), slug: Some("nominal.isundefined"),
    summary: "Find undefined observations in a nominal array.",
    description: "`isundefined(A)` returns a logical array the same size as the nominal array `A`. Each true entry identifies an undefined observation.",
    keywords: &["nominal", "isundefined", "missing", "logical mask"],
    related: &["nominal", "nominal.getlabels"],
    sections: &[BuiltinDocumentationSection { heading: "Select undefined observations", paragraphs: &[
        "An unused level remains part of the dictionary and does not set any entry in the mask. An explicitly labeled level is defined even if its input value was missing.",
        "The mask keeps the observation order and shape, including empty arrays. Finite managed sessions admit the mask's own logical storage. Dotted method resolution still requires unrestricted host workspace.",
    ]}],
    examples: &[BuiltinExample {
        id: "find-undefined", title: "Find the undefined observation",
        program: "A = nominal([3 NaN 1]); tf = isundefined(A);",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(tf, logical([0 1 0])));" },
    }],
    example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MathWorks nominal reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/stats/nominal.html") }, IMPLEMENTATION],
    media: &[], evidence: EVIDENCE, introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
const SUBSREF_DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("nominal.subsref"), slug: Some("nominal.subsref"),
    summary: "Read a nominal array subset or invoke a declared read method.",
    description: "`A(indices)` selects nominal observations using the ordinary typed array index planner. The selected array retains its nominal class and complete level dictionary, including unused levels.",
    keywords: &["nominal", "subsref", "indexing"],
    related: &["nominal", "nominal.getlabels", "subsref"],
    sections: &[BuiltinDocumentationSection { heading: "Select observations", paragraphs: &[
        "Numeric, logical, colon and multidimensional selectors use the existing array indexing rules. Undefined observations remain undefined. Scalar and empty selections retain the original dictionary.",
        "Declared dotted method paths can return another type, including the cell label result. General path inference therefore leaves the output unknown.",
        "Single-step parenthesis selection admits path, selector, tensor and object replacement storage under finite managed authority. Dotted and chained method resolution still require unrestricted host workspace. Brace indexing, private storage property access and assignment are not implemented by this method.",
    ]}],
    examples: &[BuiltinExample {
        id: "select-nominal", title: "Keep levels when selecting observations",
        program: "A = nominal([3 1 3], {'low','high','unused'}, [1 3 5]); B = A([3 1]);",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(strcmp(class(B),'nominal')); assert(isequal(B.getlabels(),A.getlabels()));" },
    }],
    example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MathWorks nominal reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/stats/nominal.html") }, IMPLEMENTATION],
    media: &[], evidence: EVIDENCE, introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const GETLABELS_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "nominal.getlabels",
    GETLABELS_DOCUMENTATION,
    &GETLABELS_DESCRIPTOR,
    super::inference::nominal_getlabels,
    false,
    &[],
);
pub(super) const GETLEVELS_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()), "nominal.getlevels",
    GETLEVELS_DOCUMENTATION, &GETLEVELS_DESCRIPTOR, super::inference::nominal_getlevels, false, &[],
);
pub(super) const ISLEVEL_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()), "islevel",
    ISLEVEL_DOCUMENTATION, &ISLEVEL_DESCRIPTOR, super::inference::nominal_islevel, false, &[],
);
pub(super) const DROPLEVELS_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()), "nominal.droplevels",
    DROPLEVELS_DOCUMENTATION, &DROPLEVELS_DESCRIPTOR, super::inference::nominal_droplevels, false, &[],
);
pub(super) const ADDLEVELS_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()), "nominal.addlevels",
    ADDLEVELS_DOCUMENTATION, &ADDLEVELS_DESCRIPTOR, super::inference::nominal_addlevels, false, &[],
);
pub(super) const SETLABELS_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()), "nominal.setlabels",
    SETLABELS_DOCUMENTATION, &SETLABELS_DESCRIPTOR, super::inference::nominal_setlabels, false, &[],
);
pub(super) const LEVELCOUNTS_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()), "nominal.levelcounts",
    LEVELCOUNTS_DOCUMENTATION, &LEVELCOUNTS_DESCRIPTOR, super::inference::nominal_levelcounts, false, &[],
);
pub(super) const ISUNDEFINED_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "nominal.isundefined",
    ISUNDEFINED_DOCUMENTATION,
    &ISUNDEFINED_DESCRIPTOR,
    super::inference::nominal_isundefined,
    false,
    &[],
);
pub(super) const SUBSREF_ENTRY: BuiltinCatalogEntry = super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "nominal.subsref",
    SUBSREF_DOCUMENTATION,
    &SUBSREF_DESCRIPTOR,
    super::inference::nominal_subsref,
    false,
    &[],
);

use crate::*;

const EVIDENCE: BuiltinDocumentationEvidence = BuiltinDocumentationEvidence {
    implementation: &[BuiltinDocumentationLink {
        label: "Constraint constructors and test qualification",
        target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/testing/constraints.rs"),
    }],
    verification: &[BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::UnitTest,
        label: "Constraint class, expected-value retention, and argument validation",
        location: "crates/runmat-runtime/src/builtins/testing/constraints.rs tests",
    }],
    notes: &[],
};

const IS_EQUAL_TO_EXAMPLES: &[BuiltinExample] = &[
    BuiltinExample {
        id: "expected-value",
        title: "Retain an expected value in an equality constraint",
        program: "constraint = matlab.unittest.constraints.IsEqualTo(uint64(42));",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isa(constraint, 'matlab.unittest.constraints.IsEqualTo'));\nassert(isa(constraint, 'matlab.unittest.constraints.Constraint'));\nassert(strcmp(class(constraint.Expected), 'uint64'));\nassert(isequal(constraint.Expected, uint64(42)));",
        },
    },
    BuiltinExample {
        id: "unsupported-options",
        title: "Unsupported comparison options fail during construction",
        program: "matlab.unittest.constraints.IsEqualTo('A', 'IgnoringCase', true);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::RunMat,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::ExpectedError {
            identifier: "RunMat:Testing:InvalidConstraint",
        },
    },
];

const IS_TRUE_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "logical-true",
    title: "Create a logical-true constraint",
    program: "constraint = matlab.unittest.constraints.IsTrue();",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isa(constraint, 'matlab.unittest.constraints.IsTrue'));\nassert(isa(constraint, 'matlab.unittest.constraints.Constraint'));",
    },
}];

const IS_FALSE_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "logical-false",
    title: "Create a logical-false constraint",
    program: "constraint = matlab.unittest.constraints.IsFalse();",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isa(constraint, 'matlab.unittest.constraints.IsFalse'));\nassert(isa(constraint, 'matlab.unittest.constraints.Constraint'));",
    },
}];

pub(super) const IS_EQUAL_TO: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.constraints.IsEqualTo"),
    slug: Some("matlab.unittest.constraints.IsEqualTo"),
    summary: "Construct an equality constraint for a test qualification.",
    description: "`IsEqualTo(expected)` retains `expected` in the constraint's public `Expected` property. RunMat currently supports this single positional form.",
    keywords: &["test", "constraint", "IsEqualTo", "equality"],
    related: &["matlab.unittest.constraints.IsTrue", "matlab.unittest.constraints.IsFalse"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Supported form",
            paragraphs: &["Pass exactly one expected value. The constructor retains its class and storage rather than converting it to double. The returned constraint object is host-resident; an expected value nested inside it can still hold a device or other non-transferable resource. RunMat does not promise worker transferability for that object."],
        },
        BuiltinDocumentationSection {
            heading: "Current comparison limits",
            paragraphs: &["MATLAB supports `IgnoringCase`, `IgnoringWhitespace`, `Using`, and `Within` options; these constructor forms are not implemented in RunMat and return `RunMat:Testing:InvalidConstraint`. RunMat's current `verifyThat`/`assertThat` equality path compares real numeric values with their class, shape, and exact integer payload intact, including NaNs. It remains a subset of MATLAB's comparator behavior for other value kinds: it does not invoke user-defined comparators or tolerance objects. Use `verifyEqual` for the separate qualification contract. The constraint is currently value-backed; no shared handle identity is promised."],
        },
    ],
    examples: IS_EQUAL_TO_EXAMPLES,
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB IsEqualTo class",
        target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.constraints.isequalto-class.html"),
    }],
    media: &[],
    evidence: EVIDENCE,
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const IS_TRUE: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.constraints.IsTrue"),
    slug: Some("matlab.unittest.constraints.IsTrue"),
    summary: "Construct a constraint satisfied by logical true.",
    description: "`IsTrue()` creates a constraint for a scalar logical `true` value. Numeric `1` and nonscalar logical arrays do not satisfy it.",
    keywords: &["test", "constraint", "IsTrue", "logical"],
    related: &["matlab.unittest.constraints.IsFalse", "matlab.unittest.constraints.IsEqualTo"],
    sections: &[BuiltinDocumentationSection {
        heading: "Value and placement",
        paragraphs: &["The constructor takes no arguments and returns a host scalar object. Satisfaction is checked by `verifyThat` or `assertThat`; constructing the object alone does not record a test result. The object is currently value-backed, so shared handle identity is not promised."],
    }],
    examples: IS_TRUE_EXAMPLES,
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB IsTrue class",
        target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.constraints.istrue-class.html"),
    }],
    media: &[],
    evidence: EVIDENCE,
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const IS_FALSE: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.constraints.IsFalse"),
    slug: Some("matlab.unittest.constraints.IsFalse"),
    summary: "Construct a constraint satisfied by logical false.",
    description: "`IsFalse()` creates a constraint for a scalar logical `false` value. Numeric `0` and nonscalar logical arrays do not satisfy it.",
    keywords: &["test", "constraint", "IsFalse", "logical"],
    related: &["matlab.unittest.constraints.IsTrue", "matlab.unittest.constraints.IsEqualTo"],
    sections: &[BuiltinDocumentationSection {
        heading: "Value and placement",
        paragraphs: &["The constructor takes no arguments and returns a host scalar object. Satisfaction is checked by `verifyThat` or `assertThat`; constructing the object alone does not record a test result. The object is currently value-backed, so shared handle identity is not promised."],
    }],
    examples: IS_FALSE_EXAMPLES,
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB IsFalse class",
        target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.constraints.isfalse-class.html"),
    }],
    media: &[],
    evidence: EVIDENCE,
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const IS_FINITE: BuiltinDocumentation = BuiltinDocumentation {
 title:Some("matlab.unittest.constraints.IsFinite"),slug:Some("matlab.unittest.constraints.IsFinite"),
 summary:"Require every element of a numeric array to be finite.",
 description:"An array containing NaN or either infinity fails this constraint.",
 keywords:&["test","constraint","IsFinite"],
 sections:&[BuiltinDocumentationSection{heading:"Comparison",paragraphs:&["Require every element of a numeric array to be finite."]}],
 examples:&[BuiltinExample{
 id:"is-finite",title:"Create a IsFinite constraint",
 program:"constraint = matlab.unittest.constraints.IsFinite();",
 verification:BuiltinExampleVerification::Assertions{source:"assert(isa(constraint, 'matlab.unittest.constraints.IsFinite'));"},
 display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Portable,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,
 }],
 links:&[BuiltinDocumentationLink{label:"MATLAB IsFinite class",target:BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.constraints.isfinite-class.html")}],
 ..IS_TRUE
};

pub(super) const IS_OF_CLASS: BuiltinDocumentation = BuiltinDocumentation {
 title:Some("matlab.unittest.constraints.IsOfClass"),slug:Some("matlab.unittest.constraints.IsOfClass"),
 summary:"Match the exact class of a value. Instances of subclasses fail this comparison.",
 description:"Supply a character vector, string scalar or class reference. The Class property stores the name.",
 keywords:&["test","constraint","IsOfClass"],
 sections:&[BuiltinDocumentationSection{heading:"Comparison",paragraphs:&["Match the exact class of a value. Instances of subclasses fail this comparison."]}],
 examples:&[BuiltinExample{
 id:"is-of-class",title:"Create a IsOfClass constraint",
 program:"constraint = matlab.unittest.constraints.IsOfClass('double');",
 verification:BuiltinExampleVerification::Assertions{source:"assert(isa(constraint, 'matlab.unittest.constraints.IsOfClass'));"},
 display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Portable,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,
 }],
 links:&[BuiltinDocumentationLink{label:"MATLAB IsOfClass class",target:BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.constraints.isofclass-class.html")}],
 ..IS_TRUE
};

pub(super) const HAS_FIELD: BuiltinDocumentation = BuiltinDocumentation {
 title:Some("matlab.unittest.constraints.HasField"),slug:Some("matlab.unittest.constraints.HasField"),
 summary:"Check whether a structure array declares a field with the specified name.",
 description:"Supply a string scalar or character vector. The Field property stores the name.",
 keywords:&["test","constraint","HasField"],
 sections:&[BuiltinDocumentationSection{heading:"Comparison",paragraphs:&["Check whether a structure array declares a field with the specified name."]}],
 examples:&[BuiltinExample{
 id:"has-field",title:"Create a HasField constraint",
 program:"constraint = matlab.unittest.constraints.HasField('name');",
 verification:BuiltinExampleVerification::Assertions{source:"assert(isa(constraint, 'matlab.unittest.constraints.HasField'));"},
 display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Portable,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,
 }],
 links:&[BuiltinDocumentationLink{label:"MATLAB HasField class",target:BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.constraints.hasfield-class.html")}],
 ..IS_TRUE
};

pub(super) const EVENTUALLY:BuiltinDocumentation=BuiltinDocumentation{
 title:Some("matlab.unittest.constraints.Eventually"),slug:Some("matlab.unittest.constraints.Eventually"),
 summary:"Poll a function handle until its result satisfies a constraint or the timeout expires.",
 description:"Pass a zero-argument function handle as the actual value to `verifyThat`. The constraint stores the last result in `FinalReturnValue`.",
 keywords:&["test","constraint","Eventually"],
 sections:&[BuiltinDocumentationSection{heading:"Timeout",paragraphs:&["The default timeout is 20 seconds. Set WithTimeoutOf to zero to evaluate the function once."]}],
 examples:&[BuiltinExample{id:"poll",title:"Set a one-second timeout",program:"c = matlab.unittest.constraints.Eventually(matlab.unittest.constraints.IsTrue(), 'WithTimeoutOf', 1);", verification:BuiltinExampleVerification::Assertions{source:"assert(c.Timeout == 1);"},display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Portable,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE}],
 links:&[BuiltinDocumentationLink{label:"MATLAB Eventually class",target:BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.constraints.eventually-class.html")}],
 ..IS_TRUE
};

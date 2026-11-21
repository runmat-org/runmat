use crate::*;

pub(super) const fn record_selection(
    name: &'static str, description: &'static str, links: &'static [BuiltinDocumentationLink],
) -> BuiltinDocumentation {
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some(name), slug: Some(name), summary: description,
        description,
        keywords: &["test", "diagnostics", "filter", "records"],
        related: &["testrunner"],
        sections: &[BuiltinDocumentationSection {
            heading: "Select recorded events",
            paragraphs: &["Read the array from `results(k).Details.DiagnosticRecord`. The selector keeps the original records and their order. It does not run tests or change the records. The default runner does not record passing qualifications."],
        }],
        examples: &[],
        example_exemption: Some("The existing native TestRunner fixture selects records published by a real test suite."),
        faqs: &[],
        links,
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink { label: "DiagnosticRecord selection", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/testing/records/filter.rs") }],
            verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Selected native test results", location: "crates/runmat-core/src/tests.rs:testsuite_and_testrunner_share_semantic_core_discovery_and_selection" }],
            notes: &[],
        },
        introduced: None,
        status: None,
    }
}

pub(super) const FIGURE_DIAGNOSTIC: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.diagnostics.FigureDiagnostic"),
    slug: Some("matlab.unittest.diagnostics.FigureDiagnostic"),
    summary: "Save a figure with a test diagnostic.",
    description: "Create a diagnostic from a live figure or app figure, then pass it to a test qualification, log, or onFailure. Construction does not create a file. The test runner saves the retained figure when it evaluates the diagnostic.",
    keywords: &["testing", "artifact", "figure", "diagnostic"],
    related: &["testrunner", "matlab.unittest.TestCase.onFailure", "matlab.unittest.TestCase.log"],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Choose formats and filename prefix",
            paragraphs: &["By default, the runner saves one RunMat FIG archive and one PNG image. Pass Formats=\"fig\" or Formats=\"png\" to save one format. Formats accepts a character vector, string vector, or cell vector of character vectors. Prefix accepts a string scalar or character vector and defaults to Figure_. A unique filename is assigned when the diagnostic runs."],
        },
        BuiltinDocumentationSection {
            heading: "Read saved files",
            paragraphs: &["Set runner.ArtifactsRootFolder to a writable folder before running a suite. Files for that run share one subfolder, created when the runner first saves an artifact. Read Artifacts on the recorded DiagnosticResult to see the paths for the formats that were saved. After evaluation, the original diagnostic handle also exposes its latest Artifacts and DiagnosticText. To evaluate it directly, call diagnose(diagnostic). PNG output requires a working graphics export backend. FIG output uses the RunMat archive format."],
        },
    ],
    examples: &[],
    example_exemption: Some("The integration fixture runs an actual failing suite and verifies the resulting artifact bytes and path."),
    faqs: &[],
    links: &[BuiltinDocumentationLink {
        label: "MATLAB FigureDiagnostic class",
        target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.diagnostics.figurediagnostic-class.html"),
    }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "Selected Figure diagnostic",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/testing/figure_diagnostic.rs"),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::IntegrationTest,
            label: "Selected Figure diagnostics before teardown",
            location: "crates/runmat-core/src/tests.rs:testrunner_captures_selected_figure_diagnostics_before_teardown",
        }],
        notes: &["Interactive TestCase diagnostics and FileArtifact.copyTo have separate contracts and are not covered by this runner workflow."],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const DIAGNOSE_FIGURE: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("matlab.unittest.diagnostics.FigureDiagnostic.diagnose"),
    slug: Some("matlab.unittest.diagnostics.FigureDiagnostic.diagnose"),
    summary: "Evaluate a figure diagnostic and update the same handle.",
    description: "Call diagnose(diagnostic) to write the selected figure formats to the runner's artifact directory or to the selected temporary folder outside a test run. Read diagnostic.Artifacts and diagnostic.DiagnosticText for the latest evaluation. The method has no output arguments.",
    ..FIGURE_DIAGNOSTIC
};

pub(super) const ON_FAILURE: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.TestCase.onFailure"),
    slug: Some("matlab.unittest.TestCase.onFailure"),
    summary: "Add a diagnostic to later failures in the selected test.",
    description: "Register a character vector, string array, function handle, StringDiagnostic, or array of FigureDiagnostic handles before the test fails.",
    keywords: &["test", "failure", "diagnostics", "onFailure"],
    related: &["testrunner", "matlab.unittest.TestCase.log"],
    sections: &[
        BuiltinDocumentationSection { heading: "Select which failures receive the diagnostic", paragraphs: &["The registration applies to later verification, assertion, and fatal assertion failures and to uncaught exceptions in that test. Add `IncludingAssumptionFailures=true` to include failed assumptions. It has no effect on failures that already occurred or on a different test."] },
        BuiltinDocumentationSection { heading: "Read the diagnostic", paragraphs: &["The default runner keeps the extra diagnostics in AdditionalDiagnosticResults on the failure record. A reporting runner prints their messages. A function handle receives no inputs, has no requested outputs, and contributes its console text. A FigureDiagnostic saves the retained Figure in the runner's artifact folder, and the additional result lists the files that were saved. A diagnostic failure leaves the original test failure intact. Diagnostic callbacks cannot register new lifecycle actions. RunMat does not yet execute arbitrary custom Diagnostic subclasses."] },
    ],
    examples: &[],
    example_exemption: Some("The TestRunner native and browser fixtures exercise selected test registration and additional diagnostic projection."),
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB onFailure", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.testcase.onfailure.html") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Selected test diagnostic registration", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/testing/qualifications/diagnostics.rs") }],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Selected failure and assumption diagnostics", location: "crates/runmat-core/src/tests.rs:testsuite_and_testrunner_share_semantic_core_discovery_and_selection" }],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

const EVIDENCE: BuiltinDocumentationEvidence = BuiltinDocumentationEvidence {
    implementation: &[BuiltinDocumentationLink {
        label: "Testing diagnostic builtins",
        target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/testing/qualifications/diagnostics.rs"),
    }],
    verification: &[BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::UnitTest,
        label: "Diagnostic constructors and test-context recording",
        location: "crates/runmat-runtime/src/builtins/testing/qualifications/diagnostics.rs tests",
    }],
    notes: &["No editable legacy JSON sidecar exists for these three identities."],
};

const TEST_CASE_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "construct-test-case",
    title: "Create a test case for RunMat testing utilities",
    program: "testCase = matlab.unittest.TestCase();",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isa(testCase, 'matlab.unittest.TestCase'));",
    },
}];

const STRING_DIAGNOSTIC_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "diagnostic-text",
    title: "Create a diagnostic and inspect its message",
    program: "diagnostic = matlab.unittest.diagnostics.StringDiagnostic('ready');",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isa(diagnostic, 'matlab.unittest.diagnostics.StringDiagnostic'));\nassert(strcmp(diagnostic.DiagnosticText, 'ready'));",
    },
}];

const LOG_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "requires-active-test",
    title: "Logging outside a test reports the missing lifecycle context",
    program: "testCase = matlab.unittest.TestCase();\nlog(testCase, 'starting');",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::ExpectedError {
        identifier: "RunMat:Testing:InvalidDiagnostic",
    },
}];

pub(super) const TEST_CASE: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.TestCase"), slug: Some("matlab.unittest.TestCase"),
    summary: "Create a RunMat test-case object.",
    description: "`matlab.unittest.TestCase()` creates a lightweight test-case object in RunMat. Function-based tests receive their own case object from the test runner.",
    keywords: &["test", "TestCase", "testing", "constructor"],
    related: &["matlab.unittest.TestCase.log"],
    sections: &[BuiltinDocumentationSection {
        heading: "Usage",
        paragraphs: &["The direct zero-argument constructor is a RunMat convenience form. It creates an object with an empty `Name`; it does not start a test lifecycle. Qualification and logging methods that record results require an active test run.", "RunMat currently stores this object by value. Its registered class inherits from `handle` for class and method lookup, but the object does not yet preserve handle identity or shared mutation across copies. MATLAB test classes normally derive from `matlab.unittest.TestCase`, or obtain a case object through its test framework; the direct constructor is not a substitute for a test runner."],
    }],
    examples: TEST_CASE_EXAMPLES, example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB TestCase class", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.testcase-class.html") }],
    media: &[], evidence: EVIDENCE, introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const STRING_DIAGNOSTIC: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.diagnostics.StringDiagnostic"), slug: Some("matlab.unittest.diagnostics.StringDiagnostic"),
    summary: "Wrap scalar text as a test diagnostic.",
    description: "`StringDiagnostic(text)` creates a diagnostic object with `DiagnosticText` and `Message` set to the supplied text.",
    keywords: &["test", "diagnostic", "StringDiagnostic", "message"],
    related: &["matlab.unittest.TestCase.log", "matlab.unittest.TestCase"],
    sections: &[BuiltinDocumentationSection {
        heading: "Input and class",
        paragraphs: &["RunMat currently accepts one host string scalar or character row. Numeric values, text arrays and GPU-resident text are rejected.", "The result retains the concrete `matlab.unittest.diagnostics.StringDiagnostic` class and is a subclass of RunMat's `Diagnostic` class. It is currently stored as a value-backed object; handle identity and shared mutation are not provided. MATLAB has also exposed this class under `matlab.automation.diagnostics` since R2023a; that newer constructor name is not yet registered in RunMat."],
    }],
    examples: STRING_DIAGNOSTIC_EXAMPLES, example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB StringDiagnostic class", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.automation.diagnostics.stringdiagnostic-class.html") }],
    media: &[], evidence: EVIDENCE, introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const LOG: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.TestCase.log"), slug: Some("matlab.unittest.TestCase.log"),
    summary: "Record a diagnostic in the active test result.",
    description: "`log(testCase, diagnostic)` records at default verbosity 2; `log(testCase, verbosity, diagnostic)` selects verbosity 1 through 4 or a named level.",
    keywords: &["test", "log", "diagnostic", "verbosity"],
    related: &["matlab.unittest.TestCase", "matlab.unittest.diagnostics.StringDiagnostic"],
    sections: &[
        BuiltinDocumentationSection { heading: "Test context", paragraphs: &["The call records a structured diagnostic in the current test lifecycle. Calling it outside an active test returns `RunMat:Testing:InvalidDiagnostic`; it does not silently discard the message.", "A successful call returns an empty double matrix. It does not itself fail the test. RunMat stores the selected verbosity in the diagnostic details; the test-result renderer determines whether and where to display it."] },
        BuiltinDocumentationSection { heading: "Accepted values", paragraphs: &["Verbosity defaults to `Concise` (2). Use a numeric scalar from 1 through 4, the matching `matlab.automation.Verbosity` member, or the name `Terse`, `Concise`, `Detailed`, or `Verbose`. Diagnostics may be scalar text or a `Diagnostic` object. Function handles and diagnostic arrays are not yet supported."] },
    ],
    examples: LOG_EXAMPLES,
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB TestCase.log method", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.testcase.log.html") }],
    media: &[], evidence: EVIDENCE, introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

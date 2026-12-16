use crate::*;

const EVIDENCE: BuiltinDocumentationEvidence = BuiltinDocumentationEvidence {
    implementation: &[
        BuiltinDocumentationLink { label: "Fixture constructors and application", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/testing/fixtures/fixture.rs") },
        BuiltinDocumentationLink { label: "Teardown registration", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/testing/fixtures/teardown.rs") },
    ],
    verification: &[BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::UnitTest,
        label: "Fixture lifecycle and teardown context tests",
        location: "crates/runmat-runtime/src/builtins/testing/fixtures/teardown.rs tests; crates/runmat-runtime/src/testing/context.rs tests",
    }],
    notes: &["No editable legacy JSON sidecar exists for these four identities. Class-declared shared fixture execution still needs coverage."],
};

const PATH_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "construct-path-fixture", title: "Create a path fixture without applying it",
    program: "fixture = matlab.unittest.fixtures.PathFixture(pwd(), Position='end');",
    display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isa(fixture, 'matlab.unittest.fixtures.PathFixture'));\nassert(numel(fixture.Folders) == 1 && strcmp(fixture.Position, 'end'));",
    },
}];
const TEMP_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "construct-temporary-folder-fixture", title: "Create a temporary-folder fixture before setup",
    program: "fixture = matlab.unittest.fixtures.TemporaryFolderFixture();",
    display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isa(fixture, 'matlab.unittest.fixtures.TemporaryFolderFixture'));\nassert(strcmp(fixture.Folder, ''));",
    },
}];
const WORKING_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "construct-working-folder-fixture", title: "Create a working-folder fixture before setup",
    program: "fixture = matlab.unittest.fixtures.WorkingFolderFixture();",
    display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isa(fixture, 'matlab.unittest.fixtures.WorkingFolderFixture'));\nassert(strcmp(fixture.Folder, ''));",
    },
}];
const WARNING_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "construct-suppressed-warnings-fixture", title: "Create a suppressed-warnings fixture before setup",
    program: "fixture = matlab.unittest.fixtures.SuppressedWarningsFixture('sample:notice');",
    display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isa(fixture, 'matlab.unittest.fixtures.SuppressedWarningsFixture'));\nassert(strcmp(fixture.Warnings, 'sample:notice'));",
    },
}];
const CURRENT_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "construct-current-folder-fixture", title: "Create a current-folder fixture before setup",
    program: "fixture = matlab.unittest.fixtures.CurrentFolderFixture('.');",
    display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isa(fixture, 'matlab.unittest.fixtures.CurrentFolderFixture'));\nassert(strcmp(fixture.Folder, '.'));",
    },
}];

const APPLY_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "requires-active-test-for-fixture", title: "Reject fixture application outside a test",
    program: "testCase = matlab.unittest.TestCase();\nfixture = matlab.unittest.fixtures.TemporaryFolderFixture();\napplyFixture(testCase, fixture);",
    display_output: None, compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::ExpectedError { identifier: "RunMat:Testing:InvalidFixture" },
}];
const TEARDOWN_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "requires-active-test-for-teardown",
    title: "Reject teardown registration outside a test",
    program: "testCase = matlab.unittest.TestCase();\naddTeardown(testCase, @disp, 'done');",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::ExpectedError {
        identifier: "RunMat:Testing:AddTeardown",
    },
}];

pub(super) const PATH_FIXTURE: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.fixtures.PathFixture"), slug: Some("matlab.unittest.fixtures.PathFixture"),
    summary: "Create a fixture for search-path folders.",
    description: "`PathFixture(folders)` records the full paths of existing folders in `Folders`. Constructing the fixture leaves the search path unchanged.",
    keywords: &["test", "fixture", "path", "search path"],
    related: &["addpath", "rmpath", "matlab.unittest.TestCase.applyFixture"],
    sections: &[BuiltinDocumentationSection { heading: "Choose folders and placement", paragraphs: &[
        "Supply a character vector, string array, or cell array of character vectors. Resolve relative folders from the current folder. Use `IncludingSubfolders=true` to add descendants; private, resources, class, and package directories are skipped. Set `Position='end'` to append the folder block. The default is `'begin'`.",
        "Apply the fixture to a test case in an active test. The fixture adds the folder to that test session's search path. Teardown restores the previous path and ordering, including a copy of the same folder that was already on the path. A newer durable user-path setting takes precedence.",
    ] }],
    examples: PATH_EXAMPLES, example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB R2026a PathFixture", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.unittest.fixtures.pathfixture-class.html") }],
    media: &[], evidence: EVIDENCE, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const TEMPORARY_FOLDER_FIXTURE: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.fixtures.TemporaryFolderFixture"), slug: Some("matlab.unittest.fixtures.TemporaryFolderFixture"),
    summary: "Create a fixture for a test-scoped temporary folder.",
    description: "`TemporaryFolderFixture()` creates a handle fixture. When applied in a test, RunMat creates its folder, sets `Folder`, and registers recursive removal at teardown.",
    keywords: &["test", "fixture", "temporary folder", "filesystem"],
    related: &["matlab.unittest.TestCase.applyFixture", "matlab.unittest.TestCase.addTeardown"],
    sections: &[BuiltinDocumentationSection { heading: "Current support", paragraphs: &[
        "RunMat currently accepts the zero-argument constructor only. MATLAB's `WithSuffix` and `PreservingOnFailure` options are not implemented.",
        "Setup sets `Folder` to the new directory under `.runmat/test-tmp`. Teardown removes it even when the test fails.",
    ] }],
    examples: TEMP_EXAMPLES, example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB TemporaryFolderFixture", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.fixtures.temporaryfolderfixture-class.html") }],
    media: &[], evidence: EVIDENCE, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const SHARED_FIXTURES: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.TestCase.getSharedTestFixtures"),
    slug: Some("matlab.unittest.TestCase.getSharedTestFixtures"),
    summary: "Read the shared fixture handles selected for a test.",
    description: "Inside a class-based test, call `testCase.getSharedTestFixtures()` to read its active shared fixtures. Pass a fully qualified class name to select fixtures of that class.",
    keywords: &["test", "shared fixtures", "prebuilt fixtures"],
    related: &["matlab.unittest.fixtures.PathFixture", "testrunner"],
    sections: &[BuiltinDocumentationSection { heading: "Selected fixtures", paragraphs: &[
        "The result retains the active handles, including a compatible prebuilt instance when the runner uses one. No match returns an empty fixture array. A fixture added by `applyFixture` does not appear in this result.",
        "RunMat currently supports shared and prebuilt PathFixture instances in the local selected runner.",
    ] }],
    examples: &[],
    example_exemption: Some("The Core shared PathFixture integration fixture exercises both accessor forms."),
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB getSharedTestFixtures", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.testcase.getsharedtestfixtures.html") }],
    media: &[], evidence: EVIDENCE, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const WORKING_FOLDER_FIXTURE: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.fixtures.WorkingFolderFixture"), slug: Some("matlab.unittest.fixtures.WorkingFolderFixture"),
    summary: "Create a temporary working folder for a test.",
    description: "Applying the fixture creates a folder and makes it current. Teardown restores the previous folder and removes the temporary folder. The constructor accepts no options.",
    keywords: &["test", "fixture", "folder"],
    related: &["matlab.unittest.TestCase.applyFixture"],
    sections: &[],
    examples: WORKING_EXAMPLES, example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB WorkingFolderFixture", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.fixtures.workingfolderfixture-class.html") }],
    media: &[], evidence: EVIDENCE, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const SUPPRESSED_WARNINGS_FIXTURE: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.fixtures.SuppressedWarningsFixture"), slug: Some("matlab.unittest.fixtures.SuppressedWarningsFixture"),
    summary: "Suppress selected warnings during a test.",
    description: "Pass a warning identifier, a string array or a cell array of character vectors. Applying the fixture disables those warnings. Teardown restores each previous warning mode.",
    keywords: &["test", "fixture", "warning"],
    related: &["matlab.unittest.TestCase.applyFixture"],
    sections: &[],
    examples: WARNING_EXAMPLES, example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB SuppressedWarningsFixture", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.fixtures.suppressedwarningsfixture-class.html") }],
    media: &[], evidence: EVIDENCE, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};
pub(super) const CURRENT_FOLDER_FIXTURE: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.fixtures.CurrentFolderFixture"), slug: Some("matlab.unittest.fixtures.CurrentFolderFixture"),
    summary: "Run a test in an existing folder.",
    description: "Applying the fixture changes the current folder. Teardown restores the previous folder and leaves the selected folder intact.",
    keywords: &["test", "fixture", "folder"],
    related: &["matlab.unittest.TestCase.applyFixture"],
    sections: &[],
    examples: CURRENT_EXAMPLES, example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB CurrentFolderFixture", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.fixtures.currentfolderfixture-class.html") }],
    media: &[], evidence: EVIDENCE, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const APPLY_FIXTURE: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.TestCase.applyFixture"), slug: Some("matlab.unittest.TestCase.applyFixture"),
    summary: "Apply a fixture within an active test lifecycle.",
    description: "`applyFixture(testCase, fixture)` sets up a supported fixture and returns the same handle after setup. A teardown command is registered for the active test scope.",
    keywords: &["test", "fixture", "setup", "teardown"],
    related: &["matlab.unittest.fixtures.PathFixture", "matlab.unittest.fixtures.TemporaryFolderFixture"],
    sections: &[BuiltinDocumentationSection { heading: "Lifecycle and limits", paragraphs: &[
        "An active test lifecycle is required and checked before path or filesystem mutation. PathFixture, TemporaryFolderFixture, WorkingFolderFixture, CurrentFolderFixture and SuppressedWarningsFixture have concrete setup behavior. Arbitrary Fixture subclasses are not yet given user-defined setup and teardown dispatch.",
        "Fixture teardown is recorded in the current test context. Complete exception-safe rollback after setup/registration failure, custom fixture hooks, and full MATLAB fixture-scope parity still require work.",
    ] }],
    examples: APPLY_EXAMPLES, example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB applyFixture", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.testcase.applyfixture.html") }],
    media: &[], evidence: EVIDENCE, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const ADD_TEARDOWN: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.TestCase.addTeardown"), slug: Some("matlab.unittest.TestCase.addTeardown"),
    summary: "Register a callback for test teardown.",
    description: "`addTeardown(testCase, callback, args...)` records a function handle and its arguments in the active test context. The test executor invokes it during teardown.",
    keywords: &["test", "teardown", "callback", "cleanup"],
    related: &["matlab.unittest.TestCase.applyFixture"],
    sections: &[BuiltinDocumentationSection { heading: "Lifecycle and callback", paragraphs: &[
        "Registration requires an active non-teardown test phase. The callback and arguments are retained for later execution; their effects cannot be statically bounded when the handle is unknown.",
        "RunMat records a structured teardown command and a runtime invocation. User-function closures and method handles have not yet been fully qualified for capture and invocation parity across all execution targets; this contract remains partial.",
    ] }],
    examples: TEARDOWN_EXAMPLES, example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB addTeardown", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.testcase.addteardown.html") }],
    media: &[], evidence: EVIDENCE, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};

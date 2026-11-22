use crate::*;

const TEST_FILE: BuiltinExampleFixture = BuiltinExampleFixture::Filesystem(BuiltinFilesystemFixture {
    id: BuiltinExampleFixtureId { local_name: "function-test-outcomes" },
    root: BuiltinFilesystemRoot::IsolatedWorkspace,
    entries: &[BuiltinFilesystemEntry::File {
        relative_path: "sampleTest.m",
        content: BuiltinFixtureContent::Utf8("function tests = sampleTest()\n    tests = functiontests(localfunctions);\nend\n\nfunction testPass(testCase)\n    testCase.verifyEqual(2 + 2, 4);\nend\n\nfunction testFail(testCase)\n    testCase.verifyEqual(2 + 2, 5);\nend\n"),
    }],
});

const SUITE_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "discover-local-tests", title: "Build a suite from local function handles",
    program: "suite = sampleTest();",
    display_output: None, compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::NativeFilesystem, fixture: TEST_FILE,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions { source: "assert(numel(suite) == 2);\nassert(strcmp(suite(1).ProcedureName, 'testPass'));\nassert(strcmp(suite(2).ProcedureName, 'testFail'));" },
}];

const RUNNER_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "create-runner",
    title: "Construct a test runner",
    program: "runner = matlab.unittest.TestRunner.withTextOutput();",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source:
            "assert(isa(runner, 'matlab.unittest.TestRunner'));\nassert(isempty(runner.Plugins));",
    },
}];

const MINIMAL_RUNNER_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "create-minimal-runner",
    title: "Create a runner that starts with no plugins",
    program: "runner = matlab.unittest.TestRunner.withNoPlugins;",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isa(runner, 'matlab.unittest.TestRunner'));",
    },
}];

const TESTRUNNER_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "run-with-default-diagnostics",
    title: "Inspect a failing test's diagnostic",
    program: "suite = sampleTest();\nrunner = testrunner;\nresults = runner.run(suite);\nrecord = results(2).Details.DiagnosticRecord;",
    display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::NativeFilesystem, fixture: TEST_FILE,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(results(2).Failed);\nassert(strcmp(record.Event, 'VerificationFailed'));",
    },
}];

const PLUGIN_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "attach-plugin", title: "Attach a JUnit reporter to a silent runner",
    program: "runner = testrunner(\"minimal\");\nplugin = matlab.unittest.plugins.XMLPlugin.producingJUnitFormat(\"results.xml\");\nrunner.addPlugin(plugin);",
    display_output: None, compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions { source: "assert(isa(runner, 'matlab.unittest.TestRunner'));\nassert(numel(runner.Plugins) == 1);" },
}];

const RUN_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "inspect-pass-and-fail", title: "Inspect both successful and failed test outcomes",
    program: "suite = sampleTest();\nrunner = matlab.unittest.TestRunner.withTextOutput();\nresults = runner.run(suite);",
    display_output: None, compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::NativeFilesystem, fixture: TEST_FILE,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions { source: "assert(numel(results) == 2);\nassert(results(1).Passed);\nassert(~results(1).Failed);\nassert(results(2).Failed);\nassert(~results(2).Passed);\nassert(~results(2).Incomplete);" },
}];

const EVIDENCE: BuiltinDocumentationEvidence = BuiltinDocumentationEvidence {
    implementation: &[
        BuiltinDocumentationLink { label: "Function-based suite construction", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/testing/functiontests.rs") },
        BuiltinDocumentationLink { label: "Runner construction and plugin storage", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/testing/testrunner.rs") },
        BuiltinDocumentationLink { label: "Core test execution and TestResult projection", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-core/src/testing/runtime_adapter.rs") },
    ],
    verification: &[
        BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Function handle filtering and fixture attachment", location: "crates/runmat-runtime/src/builtins/testing/functiontests.rs tests" },
        BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Function-test execution and structured results", location: "crates/runmat-core/src/testing/run.rs tests" },
    ],
    notes: &["The sample suite includes a deliberate failure. Its TestResult should report Failed. The runner uses RunMat's text format. Custom plugin hooks are not yet executed."],
};

pub(super) const FUNCTIONTESTS: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog, title: Some("functiontests"), slug: Some("functiontests"),
    summary: "Create a TestSuite from local function handles.",
    description: "`functiontests(localfunctions)` selects named local functions whose names begin with `test` and creates TestSuite objects; conventional setup and teardown handles are attached to each test.",
    keywords: &["test", "localfunctions", "function test", "suite"], related: &["matlab.unittest.TestRunner.run"],
    sections: &[BuiltinDocumentationSection { heading: "Current selection and fixtures", paragraphs: &["Pass a cell array of named function handles. The current implementation recognizes names beginning with `test`, case-insensitively, and `setupOnce`, `teardownOnce`, `setup`, and `teardown` fixtures. It does not yet select test names ending in `test`, which MATLAB also accepts.", "The returned suite records the source file, procedure names and fixture handles. Constructing the suite does not execute the tests; a Core-backed runner resolves the source and records structured outcomes."] }],
    examples: SUITE_EXAMPLES, example_exemption: None, faqs: &[], links: &[BuiltinDocumentationLink { label: "MATLAB functiontests", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/functiontests.html") }], media: &[], evidence: EVIDENCE, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const WITH_TEXT_OUTPUT: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog, title: Some("matlab.unittest.TestRunner.withTextOutput"), slug: Some("matlab.unittest.TestRunner.withTextOutput"),
    summary: "Construct a TestRunner handle for Core-backed tests.",
    description: "`withTextOutput()` creates a TestRunner that prints each selected test's outcome and diagnostics to the current console as it finishes. Run a suite with `runner.run(suite)`.",
    keywords: &["test", "runner", "text output"], related: &["matlab.unittest.TestRunner.run", "matlab.unittest.TestRunner.addPlugin"],
    sections: &[BuiltinDocumentationSection { heading: "Choose what to print", paragraphs: &["Set `OutputDetail` or `LoggingLevel` to a number from 0 through 4, a `matlab.automation.Verbosity` member, or one of the names `None`, `Terse`, `Concise`, `Detailed`, and `Verbose`. `OutputDetail` controls case outcomes and the amount of diagnostic text. `LoggingLevel` sets the highest level of logged messages to print. Set `OutputDetail` to `None` to suppress the report.", "RunMat prints the totals after the last case completes. The handle retains any plugins you add later."] }],
    examples: RUNNER_EXAMPLES, example_exemption: None, faqs: &[], links: &[BuiltinDocumentationLink { label: "MATLAB withTextOutput", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.testrunner.withtextoutput.html") }], media: &[], evidence: EVIDENCE, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const ADD_PLUGIN: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog, title: Some("matlab.unittest.TestRunner.addPlugin"), slug: Some("matlab.unittest.TestRunner.addPlugin"),
    summary: "Attach a TestRunnerPlugin to a runner handle.",
    description: "Attach a configured plugin with `runner.addPlugin(plugin)` or `addPlugin(runner, plugin)`. Both forms modify the existing runner and return no value.",
    keywords: &["test", "runner", "plugin"], related: &["matlab.unittest.plugins.TestRunnerPlugin", "matlab.unittest.plugins.CodeCoveragePlugin.forFolder", "matlab.unittest.TestRunner.run"],
    sections: &[BuiltinDocumentationSection { heading: "Plugin execution", paragraphs: &[
        "Attach XMLPlugin to produce a JUnit report, DiagnosticsRecordingPlugin to configure recorded events, or CodeCoveragePlugin.forFolder to select folders for coverage. The runner supports one explicit recording plugin and one folder coverage plugin. Each XML plugin writes to its own selected destination.",
        "The runner validates the plugin before changing its plugin list. It rejects custom TestRunnerPlugin subclasses until their lifecycle hooks are supported.",
    ] }],
    examples: PLUGIN_EXAMPLES, example_exemption: None, faqs: &[], links: &[BuiltinDocumentationLink { label: "MATLAB addPlugin", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.testrunner.addplugin.html") }], media: &[], evidence: EVIDENCE, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const WITH_NO_PLUGINS: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog, title: Some("matlab.unittest.TestRunner.withNoPlugins"), slug: Some("matlab.unittest.TestRunner.withNoPlugins"),
    summary: "Create a silent TestRunner without plugins.",
    description: "Create a runner with `matlab.unittest.TestRunner.withNoPlugins`, then call `runner.run(suite)` to collect TestResult values without the runner printing progress or recording test diagnostics in `Details`.",
    keywords: &["test", "runner", "silent"], related: &["matlab.unittest.TestRunner.run", "matlab.unittest.TestRunner.withTextOutput", "matlab.unittest.TestRunner.addPlugin"],
    sections: &[], examples: MINIMAL_RUNNER_EXAMPLES, example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB withNoPlugins", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/matlab/ref/matlab.unittest.testrunner.withnoplugins.html") }],
    media: &[], evidence: EVIDENCE, introduced: None, status: None,
};

pub(super) const TESTRUNNER: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog, title: Some("testrunner"), slug: Some("testrunner"),
    summary: "Create a runner for your test suite.",
    description: "Create a `matlab.unittest.TestRunner` handle, then pass a selected suite to `results = run(runner,suite)`. Choose the default runner to keep diagnostic records on the results.",
    keywords: &["test", "runner", "diagnostics", "suite"], related: &["testsuite", "matlab.unittest.TestRunner.run"],
    sections: &[
        BuiltinDocumentationSection { heading: "Choose a runner", paragraphs: &[
            "`runner = testrunner` uses the same reporting and recording settings as `runtests`. After the run, read `results(k).Details.DiagnosticRecord` for recorded events.",
            "`runner = testrunner(\"minimal\")` starts without plugins. Add `matlab.unittest.plugins.XMLPlugin.producingJUnitFormat('results.xml')` to write a JUnit report without turning on console reporting.",
            "`runner = testrunner(\"textoutput\")` prints progress and diagnostics. Without a recording plugin, this runner leaves `Details` empty.",
        ] },
        BuiltinDocumentationSection { heading: "Share a path fixture across a test class", paragraphs: &[
            "Declare a PathFixture with the class's `SharedTestFixtures` attribute. RunMat sets up the selected fixture while it runs the class and restores that path when the class finishes. Tests read the live fixture with `testCase.getSharedTestFixtures()` or select it by class name.",
            "When you prepare the same fixture yourself, assign the live handle to `runner.PrebuiltFixtures`. The runner uses a compatible prebuilt handle without setting it up or tearing it down. Restore the path yourself after the run. A fixture passed to `applyFixture` inside a test keeps its own lifecycle.",
        ] },
        BuiltinDocumentationSection { heading: "Run a selected suite", paragraphs: &["Pass a `TestSuite` to `run(runner,suite)` or `runner.run(suite)`. The runner executes the selected tests in suite order. A repeated entry runs again and gets its own result. An empty suite runs no tests."] },
        BuiltinDocumentationSection { heading: "Control verbosity", paragraphs: &[
            "Pass `OutputDetail` or `LoggingLevel` after the preset or directly to the default runner, for example `testrunner(\"textoutput\", OutputDetail=\"Verbose\", LoggingLevel=\"Detailed\")`. Both accept 0 through 4, a `matlab.automation.Verbosity` member, or its name: `None`, `Terse`, `Concise`, `Detailed`, or `Verbose`.",
            "Set `OutputDetail=0` to turn off the console report without turning off diagnostic recording on the default runner. Set `LoggingLevel=0` to omit logged messages. The minimal runner stays silent without a reporting plugin.",
        ] },
        BuiltinDocumentationSection { heading: "Record contents", paragraphs: &["RunMat records qualification failures, logged messages, and uncaught exceptions from selected tests. Qualification records keep the framework explanation and supplied diagnostic separately. Exception records expose the original error in Exception. Read diagnostics registered through onFailure in AdditionalDiagnosticResults. Logged timestamps use UTC and are NaT when the session has no physical clock. The Stack property uses source locations captured during the run. Add DiagnosticsRecordingPlugin to configure record detail, logged messages, or passing qualifications."] },
        BuiltinDocumentationSection { heading: "Find saved figure artifacts", paragraphs: &["Use FigureDiagnostic with a qualification, log, or onFailure to save the selected Figure. Set ArtifactsRootFolder to a writable folder or use the selected temporary folder. The runner creates a unique subfolder when it first saves a file. Read Artifacts on the corresponding DiagnosticResult to get the original saved file paths. The runner does not execute arbitrary custom Diagnostic subclasses."] },
    ],
    examples: TESTRUNNER_EXAMPLES, example_exemption: None, faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB testrunner", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/testrunner.html") }],
    media: &[], evidence: EVIDENCE, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const WITH_DEFAULT_PLUGINS: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("matlab.unittest.TestRunner.withDefaultPlugins"),
    slug: Some("matlab.unittest.TestRunner.withDefaultPlugins"),
    description: "`matlab.unittest.TestRunner.withDefaultPlugins` creates the same default runner as `testrunner`. Pass `OutputDetail` and `LoggingLevel` as optional name-value pairs.",
    sections: &[BuiltinDocumentationSection { heading: "Run and read diagnostics", paragraphs: &[
        "Run the selected suite with `results = run(runner,suite)`. Inspect `results(k).Details.DiagnosticRecord` for saved diagnostics. Setting `OutputDetail=0` silences the console without disabling recording.",
    ] }],
    related: &["testrunner", "matlab.unittest.TestRunner.run"],
    example_exemption: Some("The testrunner example exercises the shared default runner."),
    examples: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB withDefaultPlugins", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.testrunner.withdefaultplugins.html") }],
    ..TESTRUNNER
};

pub(super) const RUN: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog, title: Some("matlab.unittest.TestRunner.run"), slug: Some("matlab.unittest.TestRunner.run"),
    summary: "Run selected tests and return structured TestResult objects.",
    description: "`runner.run(suite)` runs the selected TestSuite cases in the supplied order and returns one TestResult per executed test.",
    keywords: &["test", "runner", "results", "failure"], related: &["functiontests", "matlab.unittest.TestRunner.withTextOutput", "runtests"],
    sections: &[BuiltinDocumentationSection { heading: "Execution and outcomes", paragraphs: &[
        "The runner resolves the selected source files and executes the suite in a dedicated test session. For consecutive selections from one test class, it keeps one instance for class setup and teardown. Each test receives its own copy of the class state after setup, then runs its method setup, test body, and method teardown. Class teardown settles before the runner returns the affected results.",
        "Check `Passed`, `Failed`, and `Incomplete` on each result. `Duration` measures the test lifecycle in seconds when the session has a physical clock. It is `NaN` otherwise.",
        "The runner needs a Core testing service and access to the selected source files. Without the executor, RunMat returns `RunMat:Testing:RequiresExecutor`. Runners created with `withTextOutput` report to the calling console and leave `Details` empty unless you attach a recording plugin.",
        "Opening a worker pool does not change `run`: it executes the suite serially. RunMat does not expose `runInParallel` or custom plugin hooks.",
    ] }],
    examples: RUN_EXAMPLES, example_exemption: None, faqs: &[], links: &[BuiltinDocumentationLink { label: "MATLAB TestRunner.run", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.testrunner.run.html") }], media: &[], evidence: EVIDENCE, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const SUITE_RUN: BuiltinDocumentation = BuiltinDocumentation {
    title: Some("matlab.unittest.TestSuite.run"),
    slug: Some("matlab.unittest.TestSuite.run"),
    summary: "Run the selected tests with the default runner.",
    description: "Call `results = run(suite)` or `results = suite.run()` to run a selected TestSuite with the same reporter and diagnostic recorder as the default `testrunner`. Results retain suite order, including repeated cases. An empty selection runs no tests.",
    examples: &[],
    example_exemption: Some("The testsuite reference shows the selected suite used by the runner."),
    related: &["testsuite", "testrunner", "matlab.unittest.TestRunner.run"],
    links: &[BuiltinDocumentationLink { label: "MATLAB TestSuite.run", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.testsuite.run.html") }],
    ..RUN
};

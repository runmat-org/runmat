use crate::*;

const EVIDENCE: BuiltinDocumentationEvidence = BuiltinDocumentationEvidence {
    implementation: &[
        BuiltinDocumentationLink { label: "TestRunnerPlugin constructor", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/testing/plugins/test_runner_plugin.rs") },
        BuiltinDocumentationLink { label: "CodeCoveragePlugin.forFolder constructor", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/testing/plugins/code_coverage_plugin.rs") },
        BuiltinDocumentationLink { label: "Core coverage selection and test-result projection", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-core/src/testing/runtime_adapter.rs") },
    ],
    verification: &[
        BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Base plugin construction and invalid arity", location: "crates/runmat-runtime/src/builtins/testing/plugins/test_runner_plugin.rs tests" },
        BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Coverage plugin option and folder retention", location: "crates/runmat-runtime/src/builtins/testing/plugins/code_coverage_plugin.rs tests" },
        BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Coverage selection and filtering", location: "crates/runmat-core/src/testing/runtime_adapter.rs tests" },
    ],
    notes: &["No editable legacy JSON sidecar exists for these identities. MATLAB's plugin classes have handle semantics, while these current RunMat constructors return value-backed objects; complete custom plugin hooks and MATLAB report formats remain outside the implemented subset."],
};

const BASE_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "construct-runner-plugin",
    title: "Construct a base plugin object",
    program: "plugin = matlab.unittest.plugins.TestRunnerPlugin();",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(isa(plugin, 'matlab.unittest.plugins.TestRunnerPlugin'));",
    },
}];

const COVERAGE_EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "configure-coverage-folders",
    title: "Configure coverage collection for a folder tree",
    program: "plugin = matlab.unittest.plugins.CodeCoveragePlugin.forFolder('src', 'IncludingSubfolders', true);",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::RunMat,
    harness: BuiltinExampleHarness::Portable,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions { source: "assert(isa(plugin, 'matlab.unittest.plugins.CodeCoveragePlugin'));\nassert(numel(plugin.Folders) == 1);\nassert(strcmp(plugin.Folders(1), 'src'));\nassert(plugin.IncludingSubfolders);" },
}];

pub(super) const TEST_RUNNER_PLUGIN: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.plugins.TestRunnerPlugin"),
    slug: Some("matlab.unittest.plugins.TestRunnerPlugin"),
    summary: "Construct a base test-runner plugin object.",
    description: "`TestRunnerPlugin()` creates a scalar object of the base plugin class. To configure a RunMat test runner, create a supported concrete plugin instead.",
    keywords: &["test", "runner", "plugin", "extension"],
    related: &["matlab.unittest.TestRunner.addPlugin", "matlab.unittest.plugins.CodeCoveragePlugin.forFolder"],
    sections: &[
        BuiltinDocumentationSection { heading: "Choose a plugin", paragraphs: &["Use XMLPlugin.producingJUnitFormat for a JUnit report, DiagnosticsRecordingPlugin for recorded diagnostics, or CodeCoveragePlugin.forFolder for folder coverage. Attach the configured plugin with TestRunner.addPlugin.", "RunMat rejects the base object and custom subclasses during registration. It does not yet execute custom TestRunnerPlugin hooks or provide MATLAB handle semantics for the base object."] },
    ],
    examples: BASE_EXAMPLES,
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB TestRunnerPlugin class", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.plugins.testrunnerplugin-class.html") }],
    media: &[], evidence: EVIDENCE, introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const CODE_COVERAGE_FOR_FILE: BuiltinDocumentation = BuiltinDocumentation {
    title:Some("matlab.unittest.plugins.CodeCoveragePlugin.forFile"),
    slug:Some("matlab.unittest.plugins.CodeCoveragePlugin.forFile"),
    summary:"Collect test coverage for selected source files.",
    description:"Pass a file name, string array or cell array of character vectors. Add the plugin to the runner and read Coverage on the results. Report options and HTML generation are unavailable.",
    keywords:&["test","coverage","files"],sections:&[],examples:&[],
    example_exemption:Some("Coverage collection requires a test suite and source files."),
    links:&[BuiltinDocumentationLink{label:"MATLAB CodeCoveragePlugin.forFile",target:BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.plugins.codecoverageplugin.forfile.html")}],
    ..CODE_COVERAGE_FOR_FOLDER
};
pub(super) const CODE_COVERAGE_FOR_FOLDER: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.plugins.CodeCoveragePlugin.forFolder"),
    slug: Some("matlab.unittest.plugins.CodeCoveragePlugin.forFolder"),
    summary: "Select source folders for test-run coverage collection.",
    description: "`CodeCoveragePlugin.forFolder(folder, ...)` creates a plugin that retains the selected folders and `IncludingSubfolders` flag for a RunMat TestRunner.",
    keywords: &["test", "coverage", "plugin", "folder"],
    related: &["matlab.unittest.TestRunner.addPlugin", "matlab.unittest.TestRunner.run"],
    sections: &[
        BuiltinDocumentationSection { heading: "Accepted constructor forms", paragraphs: &["Pass one or more nonempty host string scalars, character rows, or string arrays as folders. The first argument is always a folder. The supported name-value option after it is `IncludingSubfolders` as a string scalar or character row, with scalar logical true/false or numeric double 0/1. The constructor records paths without checking that the folders exist; empty entries in a string array are currently skipped.", "`Producing`, `MetricLevel`, and `Filter` are recognized as unsupported option names after the first folder and return UnsupportedPluginOption rather than silently becoming folders. Cell arrays of character vectors and coverage-report format objects are not implemented. Other unrecognized text arguments are treated as folders, so explicit option-like text that is not one of these names is not interpreted as an option."] },
        BuiltinDocumentationSection { heading: "Coverage during a test run", paragraphs: &["Construction alone does not run tests or instrument code. When the plugin is attached to a runner, the Core test executor uses its folder selection to filter collected coverage sites and projects a RunMat coverage summary onto test results. It does not emit MATLAB's HTML report or guarantee MATLAB coverage metrics and report formats."] },
    ],
    examples: COVERAGE_EXAMPLES,
    example_exemption: None,
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB CodeCoveragePlugin.forFolder", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.plugins.codecoverageplugin.forfolder.html") }],
    media: &[], evidence: EVIDENCE, introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const STOP_PLUGIN: BuiltinDocumentation = BuiltinDocumentation {
    authority:BuiltinDocumentationAuthority::Catalog,
    title:Some("matlab.unittest.plugins.StopOnFailuresPlugin"),slug:Some("matlab.unittest.plugins.StopOnFailuresPlugin"),
    summary:"Pause a serial test run on a failed verification or uncaught error.",
    description:"Attach the plugin with runner.addPlugin(plugin) on an interactive host. Enter dbcont to continue or dbquit to cancel. Parallel workers cannot pause for input.",
    keywords:&["test","runner","debugging"],related:&["testrunner","matlab.unittest.TestRunner.addPlugin"],
    sections:&[],examples:&[],example_exemption:Some("The runner integration test checks plugin registration."),faqs:&[],
    links:&[BuiltinDocumentationLink{label:"MATLAB StopOnFailuresPlugin",target:BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.plugins.stoponfailuresplugin-class.html")}],
    media:&[],evidence:BuiltinDocumentationEvidence{
     implementation:&[BuiltinDocumentationLink{label:"Test runner",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/testing/testrunner.rs")}],
     verification:&[BuiltinEvidenceReference{kind:BuiltinEvidenceKind::IntegrationTest,label:"Selected test runner output",location:"crates/runmat-core/src/tests.rs:testsuite_and_testrunner_share_semantic_core_discovery_and_selection"}],notes:&[],
    },introduced:None,status:Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const TAP_PLUGIN_12: BuiltinDocumentation = BuiltinDocumentation {
    authority:BuiltinDocumentationAuthority::Catalog,
    title:Some("matlab.unittest.plugins.TAPPlugin.producingOriginalFormat"),slug:Some("matlab.unittest.plugins.TAPPlugin.producingOriginalFormat"),
    summary:"Report test results in TAP version 12.",
    description:"Attach the plugin to a minimal test runner with runner.addPlugin(plugin). The runner prints the test count and each outcome in execution order. This form writes to the console and accepts no stream options.",
    keywords:&["test","runner","TAP"],related:&["testrunner","matlab.unittest.TestRunner.addPlugin"],
    sections:&[],examples:&[],example_exemption:Some("The runner integration test checks the console output for a selected failing method."),faqs:&[],
    links:&[BuiltinDocumentationLink{label:"MATLAB TAPPlugin",target:BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.plugins.tapplugin-class.html")}],
    media:&[],evidence:BuiltinDocumentationEvidence{
     implementation:&[BuiltinDocumentationLink{label:"TAP reporter",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-test-runner/src/reporter/tap.rs")}],
     verification:&[BuiltinEvidenceReference{kind:BuiltinEvidenceKind::IntegrationTest,label:"Selected test runner output",location:"crates/runmat-core/src/tests.rs:testsuite_and_testrunner_share_semantic_core_discovery_and_selection"}],notes:&[],
    },introduced:None,status:Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const TAP_PLUGIN_13: BuiltinDocumentation = BuiltinDocumentation {
    authority:BuiltinDocumentationAuthority::Catalog,
    title:Some("matlab.unittest.plugins.TAPPlugin.producingVersion13"),slug:Some("matlab.unittest.plugins.TAPPlugin.producingVersion13"),
    summary:"Report test results in TAP version 13.",
    description:"Attach the plugin to a minimal test runner with runner.addPlugin(plugin). The runner prints the test count and each outcome in execution order. This form writes to the console and accepts no stream options.",
    keywords:&["test","runner","TAP"],related:&["testrunner","matlab.unittest.TestRunner.addPlugin"],
    sections:&[],examples:&[],example_exemption:Some("The runner integration test checks the console output for a selected failing method."),faqs:&[],
    links:&[BuiltinDocumentationLink{label:"MATLAB TAPPlugin",target:BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.plugins.tapplugin-class.html")}],
    media:&[],evidence:BuiltinDocumentationEvidence{
     implementation:&[BuiltinDocumentationLink{label:"TAP reporter",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-test-runner/src/reporter/tap.rs")}],
     verification:&[BuiltinEvidenceReference{kind:BuiltinEvidenceKind::IntegrationTest,label:"Selected test runner output",location:"crates/runmat-core/src/tests.rs:testsuite_and_testrunner_share_semantic_core_discovery_and_selection"}],notes:&[],
    },introduced:None,status:Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const XML_PLUGIN_FOR_JUNIT: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.plugins.XMLPlugin.producingJUnitFormat"),
    slug: Some("matlab.unittest.plugins.XMLPlugin.producingJUnitFormat"),
    summary: "Create a plugin that writes a JUnit XML report.",
    description: "`XMLPlugin.producingJUnitFormat(filename)` creates a plugin for `runner.addPlugin(plugin)`. The runner writes the report after executing its suite.",
    keywords: &["test", "runner", "JUnit", "XML"],
    related: &["testrunner", "matlab.unittest.TestRunner.addPlugin"],
    sections: &[
        BuiltinDocumentationSection { heading: "Choose an output file", paragraphs: &["Pass a character vector or string scalar ending in .xml. The runner resolves a relative filename in the caller's current folder when it runs the suite. It uses the caller's selected filesystem and overwrites an existing report if that filesystem permits it. The constructor does not open or create the file."] },
        BuiltinDocumentationSection { heading: "Choose failure details", paragraphs: &["Pass `'OutputDetail', level` to select the amount of failure information. The default is `Detailed` (3). Levels range from `None` (0) through `Verbose` (4). A test failure still appears in the report when its details are omitted. The plugin does not add console output or diagnostic records to a minimal runner."] },
    ],
    examples: &[],
    example_exemption: Some("The testrunner native and browser fixtures run a minimal suite with the XML plugin and read its report."),
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB XMLPlugin.producingJUnitFormat", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.plugins.xmlplugin.producingjunitformat.html") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Selected JUnit report publication", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-core/src/testing/runtime_adapter/junit.rs") }],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Native selected runner and JUnit artifact", location: "crates/runmat-core/src/tests.rs:testsuite_and_testrunner_share_semantic_core_discovery_and_selection" }],
        notes: &[],
    },
    introduced: None,
    status: None,
};

pub(super) const DIAGNOSTICS_RECORDING_PLUGIN: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("matlab.unittest.plugins.DiagnosticsRecordingPlugin"),
    slug: Some("matlab.unittest.plugins.DiagnosticsRecordingPlugin"),
    summary: "Record diagnostics on test results.",
    description: "Add `DiagnosticsRecordingPlugin` to a test runner to retain diagnostic records in `results(k).Details.DiagnosticRecord`. The plugin does not print output.",
    keywords: &["test", "runner", "diagnostics", "recording"],
    related: &["testrunner", "matlab.unittest.TestRunner.addPlugin"],
    sections: &[
        BuiltinDocumentationSection { heading: "Select events", paragraphs: &["The plugin records failing events and logs at level Terse or below by default. Set `IncludingPassingDiagnostics=true` to include successful qualifications or change `LoggingLevel` to include messages through that verbosity. Use `LoggingLevel=0` to omit logged events. Add only one explicit recording plugin; it supplies the runner's recording settings."] },
        BuiltinDocumentationSection { heading: "Choose report detail", paragraphs: &["Set `OutputDetail` to change the amount of information in `Report`, from None (0) to Verbose (4). The underlying record still retains its typed diagnostic fields. The three properties expose the selected options."] },
    ],
    examples: &[],
    example_exemption: Some("The existing Core TestRunner fixture exercises the selected recording plugin and passing-event selection."),
    faqs: &[],
    links: &[BuiltinDocumentationLink { label: "MATLAB DiagnosticsRecordingPlugin", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.unittest.plugins.diagnosticsrecordingplugin-class.html") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Typed record projection", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/testing/records.rs") }],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Passing and logged diagnostic selection", location: "crates/runmat-core/src/tests.rs:testsuite_and_testrunner_share_semantic_core_discovery_and_selection" }],
        notes: &[],
    },
    introduced: None,
    status: None,
};

use super::{QualifiedName, SymbolName};
use serde::{Deserialize, Serialize};
use std::fmt;

#[path = "class/graphics.rs"]
mod graphics;
#[path = "class/layers.rs"]
mod layers;

/// Canonical, portable identity of a runtime class.
///
/// Class spellings enter the system through parsers, registries, or foreign
/// interfaces. Semantic code carries this type and compares identities; it
/// does not reinterpret source strings at each use site.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ClassIdentity(String);

/// A canonical class identity known at compile time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct StaticClassIdentity(&'static str);

/// A canonical namespace used to classify related runtime classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StaticClassNamespace(&'static str);

impl ClassIdentity {
    pub fn new(name: impl Into<String>) -> Result<Self, InvalidClassIdentity> {
        let name = name.into();
        validate(&name)?;
        Ok(Self(name))
    }

    pub fn from_qualified_name(name: &QualifiedName) -> Result<Self, InvalidClassIdentity> {
        Self::new(
            name.display_name()
                .ok_or(InvalidClassIdentity::EmptySegment)?,
        )
    }

    /// Compare the existing qualified-name spelling projection without allocating
    /// its joined display buffer. This mirrors from_qualified_name exactly.
    pub fn matches_qualified_name(&self, name: &QualifiedName) -> bool {
        if name.0.is_empty() {
            return false;
        }
        let mut remaining = self.0.as_str();
        for (index, part) in name.0.iter().enumerate() {
            if part.0.is_empty() {
                return false;
            }
            if index > 0 {
                let Some(tail) = remaining.strip_prefix('.') else {
                    return false;
                };
                remaining = tail;
            }
            let Some(tail) = remaining.strip_prefix(part.0.as_str()) else {
                return false;
            };
            remaining = tail;
        }
        remaining.is_empty()
    }

    pub fn qualified_name(&self) -> QualifiedName {
        QualifiedName(
            self.0
                .split('.')
                .map(|part| SymbolName(part.to_owned()))
                .collect(),
        )
    }

    /// Source/display spelling for diagnostics and external interfaces.
    pub fn display_name(&self) -> &str {
        &self.0
    }

    /// Physical UTF-8 allocation capacity. Value-domain retained owners use
    /// this only to quote the original backing they share; semantic code
    /// should continue to use [`Self::display_name`].
    pub fn allocation_capacity(&self) -> usize {
        self.0.capacity()
    }

    pub fn is(&self, expected: StaticClassIdentity) -> bool {
        self == &expected
    }

    /// Standard framework classes whose ordinary methods the host implements
    /// as builtins (`matlab.unittest.TestCase` and
    /// `matlab.unittest.plugins.Parallelizable`'s `storeIn`/`retrieveFrom`).
    /// The runtime registry and selected receiver declarations both use this.
    pub fn is_selected_framework_method_base(&self) -> bool {
        self.is(standard::UNIT_TEST_CASE) || self.is(standard::UNIT_TEST_PARALLELIZABLE)
    }

    /// Compatibility comparison for public class-query designators. Registry
    /// identities themselves retain their original case and source spelling.
    pub fn eq_ignore_ascii_case(&self, other: &ClassIdentity) -> bool {
        self.0.eq_ignore_ascii_case(&other.0)
    }

    pub fn is_in_namespace(&self, namespace: StaticClassNamespace) -> bool {
        self.0
            .strip_prefix(namespace.0)
            .is_some_and(|suffix| suffix.starts_with('.'))
    }
}

impl StaticClassIdentity {
    pub const fn new(name: &'static str) -> Self {
        assert_valid_static(name);
        Self(name)
    }

    pub const fn display_name(self) -> &'static str {
        self.0
    }

    pub fn owned(self) -> ClassIdentity {
        ClassIdentity(self.0.to_owned())
    }
}

impl StaticClassNamespace {
    pub const fn new(name: &'static str) -> Self {
        assert_valid_static(name);
        Self(name)
    }

    pub const fn display_name(self) -> &'static str {
        self.0
    }
}

impl PartialEq<StaticClassIdentity> for ClassIdentity {
    fn eq(&self, other: &StaticClassIdentity) -> bool {
        self.0 == other.0
    }
}

impl PartialEq<ClassIdentity> for StaticClassIdentity {
    fn eq(&self, other: &ClassIdentity) -> bool {
        other == self
    }
}

impl fmt::Display for ClassIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

// Borrow the canonical identity spelling for allocation-free registry queries.
impl std::borrow::Borrow<str> for ClassIdentity {
    fn borrow(&self) -> &str {
        self.display_name()
    }
}

impl AsRef<str> for ClassIdentity {
    fn as_ref(&self) -> &str {
        self.display_name()
    }
}

impl fmt::Display for StaticClassIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl AsRef<str> for StaticClassIdentity {
    fn as_ref(&self) -> &str {
        self.0
    }
}

impl From<String> for ClassIdentity {
    fn from(value: String) -> Self {
        Self::new(value).expect("class identity must be canonical")
    }
}

impl From<&str> for ClassIdentity {
    fn from(value: &str) -> Self {
        Self::new(value).expect("class identity must be canonical")
    }
}

impl From<StaticClassIdentity> for ClassIdentity {
    fn from(value: StaticClassIdentity) -> Self {
        value.owned()
    }
}

impl From<StaticClassIdentity> for String {
    fn from(value: StaticClassIdentity) -> Self {
        value.display_name().to_owned()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidClassIdentity {
    Empty,
    EmptySegment,
}

impl fmt::Display for InvalidClassIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("class identity must not be empty"),
            Self::EmptySegment => f.write_str("class identity contains an empty name segment"),
        }
    }
}

impl std::error::Error for InvalidClassIdentity {}

fn validate(name: &str) -> Result<(), InvalidClassIdentity> {
    if name.is_empty() {
        return Err(InvalidClassIdentity::Empty);
    }
    if name.split('.').any(str::is_empty) {
        return Err(InvalidClassIdentity::EmptySegment);
    }
    Ok(())
}

const fn assert_valid_static(name: &str) {
    let bytes = name.as_bytes();
    assert!(!bytes.is_empty(), "class identity must not be empty");
    assert!(bytes[0] != b'.', "class identity must not start with a dot");
    assert!(
        bytes[bytes.len() - 1] != b'.',
        "class identity must not end with a dot"
    );
    let mut index = 1;
    while index < bytes.len() {
        assert!(
            !(bytes[index - 1] == b'.' && bytes[index] == b'.'),
            "class identity must not contain an empty segment"
        );
        index += 1;
    }
}

pub mod standard {
    pub const DATETIME_SERIAL_PROPERTY: &str = "__serial";
    pub const DATETIME_INSTANT_SECONDS_PROPERTY: &str = "__instantSeconds";
    pub const DATETIME_INSTANT_NANOS_PROPERTY: &str = "__instantNanos";
    pub const DATETIME_TIME_ZONE_PROPERTY: &str = "TimeZone";
    pub const DATETIME_DEFAULT_FORMAT: &str = "dd-MMM-yyyy HH:mm:ss";
    pub use super::graphics::*;
    pub use super::layers::*;
    use super::{ClassIdentity, StaticClassIdentity, StaticClassNamespace};

    pub const LANGUAGE_CORRECTION_NAMESPACE: StaticClassNamespace =
        StaticClassNamespace::new("matlab.lang.correction");

    pub const DOUBLE: StaticClassIdentity = StaticClassIdentity::new("double");
    pub const SINGLE: StaticClassIdentity = StaticClassIdentity::new("single");
    pub const HALF: StaticClassIdentity = StaticClassIdentity::new("half");
    pub const LOGICAL: StaticClassIdentity = StaticClassIdentity::new("logical");
    pub const CHAR: StaticClassIdentity = StaticClassIdentity::new("char");
    pub const MISSING: StaticClassIdentity = StaticClassIdentity::new("missing");
    pub const STRING: StaticClassIdentity = StaticClassIdentity::new("string");
    pub const PATTERN: StaticClassIdentity = StaticClassIdentity::new("pattern");
    pub const CELL: StaticClassIdentity = StaticClassIdentity::new("cell");
    pub const STRUCT: StaticClassIdentity = StaticClassIdentity::new("struct");
    pub const FUNCTION_HANDLE: StaticClassIdentity = StaticClassIdentity::new("function_handle");
    pub const META_CLASS: StaticClassIdentity = StaticClassIdentity::new("meta.class");
    pub const SPARSE: StaticClassIdentity = StaticClassIdentity::new("sparse");
    pub const SYMBOLIC: StaticClassIdentity = StaticClassIdentity::new("sym");
    pub const INT8: StaticClassIdentity = StaticClassIdentity::new("int8");
    pub const UINT8: StaticClassIdentity = StaticClassIdentity::new("uint8");
    pub const INT16: StaticClassIdentity = StaticClassIdentity::new("int16");
    pub const UINT16: StaticClassIdentity = StaticClassIdentity::new("uint16");
    pub const INT32: StaticClassIdentity = StaticClassIdentity::new("int32");
    pub const UINT32: StaticClassIdentity = StaticClassIdentity::new("uint32");
    pub const INT64: StaticClassIdentity = StaticClassIdentity::new("int64");
    pub const UINT64: StaticClassIdentity = StaticClassIdentity::new("uint64");
    pub const TABLE: StaticClassIdentity = StaticClassIdentity::new("table");
    pub const TIMETABLE: StaticClassIdentity = StaticClassIdentity::new("timetable");
    pub const TABULAR: StaticClassIdentity = StaticClassIdentity::new("tabular");
    pub const TALL: StaticClassIdentity = StaticClassIdentity::new("tall");
    pub const CATEGORICAL: StaticClassIdentity = StaticClassIdentity::new("categorical");
    pub const NOMINAL: StaticClassIdentity = StaticClassIdentity::new("nominal");
    pub const DICTIONARY: StaticClassIdentity = StaticClassIdentity::new("dictionary");
    pub const DECOMPOSITION: StaticClassIdentity = StaticClassIdentity::new("decomposition");
    pub const DATETIME: StaticClassIdentity = StaticClassIdentity::new("datetime");
    pub const MATLAB_RELEASE: StaticClassIdentity = StaticClassIdentity::new("matlabRelease");
    pub const MATLAB_RELEASE_MEMBERS: [&str; 4] = ["Release", "Stage", "Update", "Date"];
    pub const DURATION: StaticClassIdentity = StaticClassIdentity::new("duration");
    pub const DL_ARRAY: StaticClassIdentity = StaticClassIdentity::new("dlarray");
    pub const DL_NETWORK: StaticClassIdentity = StaticClassIdentity::new("dlnetwork");
    pub const LAYER_GRAPH: StaticClassIdentity = StaticClassIdentity::new("nnet.cnn.LayerGraph");
    pub const SERIES_NETWORK: StaticClassIdentity = StaticClassIdentity::new("SeriesNetwork");
    pub const DAG_NETWORK: StaticClassIdentity = StaticClassIdentity::new("DAGNetwork");
    pub const LINEAR_MODEL: StaticClassIdentity = StaticClassIdentity::new("LinearModel");
    pub const PORTFOLIO: StaticClassIdentity = StaticClassIdentity::new("Portfolio");
    pub const OPTIMIZABLE_VARIABLE: StaticClassIdentity =
        StaticClassIdentity::new("optimizableVariable");
    pub const OPTIMIZATION_EXPRESSION: StaticClassIdentity =
        StaticClassIdentity::new("optim.problemdef.OptimizationExpression");
    pub const OPTIMIZATION_CONSTRAINT: StaticClassIdentity =
        StaticClassIdentity::new("optim.problemdef.OptimizationConstraint");
    pub const OPTIMIZATION_EQUALITY: StaticClassIdentity =
        StaticClassIdentity::new("optim.problemdef.OptimizationEquality");
    pub const OPTIMIZATION_INEQUALITY: StaticClassIdentity =
        StaticClassIdentity::new("optim.problemdef.OptimizationInequality");
    pub const OPTIMIZATION_EXITFLAG: StaticClassIdentity =
        StaticClassIdentity::new("optim.problemdef.OptimizationExitflag");
    pub const OPTIMIZATION_PROBLEM: StaticClassIdentity =
        StaticClassIdentity::new("optim.problemdef.OptimizationProblem");
    pub const OPTIMIZATION_VARIABLE: StaticClassIdentity =
        StaticClassIdentity::new("optim.problemdef.OptimizationVariable");
    pub const POOL_VALUE_STORE: StaticClassIdentity =
        StaticClassIdentity::new("parallel.ValueStore");
    pub const DATA_QUEUE: StaticClassIdentity = StaticClassIdentity::new("parallel.pool.DataQueue");
    pub const POLLABLE_QUEUE: StaticClassIdentity =
        StaticClassIdentity::new("parallel.pool.PollableDataQueue");
    pub const POOL_CONSTANT: StaticClassIdentity =
        StaticClassIdentity::new("parallel.pool.Constant");
    pub const INTEGER_CONSTRAINT: StaticClassIdentity =
        StaticClassIdentity::new("IntegerConstraint");
    pub const BAYESIAN_OPTIMIZATION: StaticClassIdentity =
        StaticClassIdentity::new("BayesianOptimization");
    pub const CLASSIFICATION_TREE: StaticClassIdentity =
        StaticClassIdentity::new("ClassificationTree");
    pub const CLASSIFICATION_LINEAR: StaticClassIdentity =
        StaticClassIdentity::new("ClassificationLinear");
    pub const CVPARTITION: StaticClassIdentity = StaticClassIdentity::new("cvpartition");
    pub const LIME: StaticClassIdentity = StaticClassIdentity::new("lime");
    pub const REGRESSION_LINEAR: StaticClassIdentity = StaticClassIdentity::new("RegressionLinear");
    pub const REGRESSION_TREE: StaticClassIdentity = StaticClassIdentity::new("RegressionTree");
    pub const PROBABILITY_DISTRIBUTION: StaticClassIdentity =
        StaticClassIdentity::new("ProbabilityDistribution");
    pub const CALENDAR_DURATION: StaticClassIdentity = StaticClassIdentity::new("calendarDuration");
    pub const TRANSFER_FUNCTION: StaticClassIdentity = StaticClassIdentity::new("tf");
    pub const STATE_SPACE: StaticClassIdentity = StaticClassIdentity::new("ss");
    pub const HANDLE: StaticClassIdentity = StaticClassIdentity::new("handle");
    pub const MATLAB_PROJECT: StaticClassIdentity =
        StaticClassIdentity::new("matlab.project.Project");
    pub const BUILD_PLAN: StaticClassIdentity = StaticClassIdentity::new("matlab.buildtool.Plan");
    pub const BUILD_TASK: StaticClassIdentity = StaticClassIdentity::new("matlab.buildtool.Task");
    pub const BUILD_CLEAN_TASK: StaticClassIdentity =
        StaticClassIdentity::new("matlab.buildtool.tasks.CleanTask");
    pub const BUILD_CODE_ISSUES_TASK: StaticClassIdentity =
        StaticClassIdentity::new("matlab.buildtool.tasks.CodeIssuesTask");
    pub const BUILD_TEST_TASK: StaticClassIdentity =
        StaticClassIdentity::new("matlab.buildtool.tasks.TestTask");
    pub const BUILD_PCODE_TASK: StaticClassIdentity =
        StaticClassIdentity::new("matlab.buildtool.tasks.PcodeTask");
    pub const BUILD_MEX_TASK: StaticClassIdentity =
        StaticClassIdentity::new("matlab.buildtool.tasks.MexTask");
    pub const BUILD_TASK_GROUP: StaticClassIdentity =
        StaticClassIdentity::new("matlab.buildtool.TaskGroup");
    pub const BUILD_FILE_COLLECTION: StaticClassIdentity =
        StaticClassIdentity::new("matlab.buildtool.io.FileCollection");
    /// One file or folder path of a FileCollection array.
    pub const BUILD_FILE: StaticClassIdentity =
        StaticClassIdentity::new("matlab.buildtool.io.File");
    /// One `*` or `**` pattern of a FileCollection array.
    pub const BUILD_GLOB: StaticClassIdentity =
        StaticClassIdentity::new("matlab.buildtool.io.Glob");
    pub const BUILD_RESULT: StaticClassIdentity =
        StaticClassIdentity::new("matlab.buildtool.BuildResult");
    pub const BUILD_TASK_RESULT: StaticClassIdentity =
        StaticClassIdentity::new("matlab.buildtool.TaskResult");
    pub const BUILD_TASK_SKIP_REASON: StaticClassIdentity =
        StaticClassIdentity::new("matlab.buildtool.diagnostics.TaskSkipReason");
    pub const BUILD_TASK_SKIP_REASON_MEMBERS: [&str; 3] =
        ["UpToDate", "DependencyFailed", "UserRequested"];

    pub fn is_runner_issued_build_result(class: &ClassIdentity) -> bool {
        [BUILD_RESULT, BUILD_TASK_RESULT, BUILD_TASK_SKIP_REASON]
            .into_iter()
            .any(|kind| class.is(kind))
    }
    pub const DYNAMIC_PROPERTIES: StaticClassIdentity = StaticClassIdentity::new("dynamicprops");
    pub const EVENT_DATA: StaticClassIdentity = StaticClassIdentity::new("event.EventData");
    pub const FIGURE: StaticClassIdentity = StaticClassIdentity::new("matlab.ui.Figure");
    pub const HTML_VIEWER: StaticClassIdentity =
        StaticClassIdentity::new("matlab.htmlviewer.HTMLViewer");
    pub const AXES: StaticClassIdentity = StaticClassIdentity::new("matlab.graphics.axis.Axes");
    pub const UI_AXES: StaticClassIdentity = StaticClassIdentity::new("matlab.ui.control.UIAxes");
    pub const UI_TABLE: StaticClassIdentity = StaticClassIdentity::new("matlab.ui.control.Table");
    pub const UI_STYLE: StaticClassIdentity = StaticClassIdentity::new("matlab.ui.style.Style");
    pub const UI_MENU: StaticClassIdentity = StaticClassIdentity::new("matlab.ui.container.Menu");
    pub const UI_CONTEXT_MENU: StaticClassIdentity =
        StaticClassIdentity::new("matlab.ui.container.ContextMenu");
    pub const UI_LABEL: StaticClassIdentity = StaticClassIdentity::new("matlab.ui.control.Label");
    pub const UI_CONTROL: StaticClassIdentity =
        StaticClassIdentity::new("matlab.ui.control.UIControl");
    pub const UI_PANEL: StaticClassIdentity = StaticClassIdentity::new("matlab.ui.container.Panel");
    pub const UI_BUTTON_GROUP: StaticClassIdentity =
        StaticClassIdentity::new("matlab.ui.container.ButtonGroup");
    pub const UI_TAB_GROUP: StaticClassIdentity =
        StaticClassIdentity::new("matlab.ui.container.TabGroup");
    pub const UI_TAB: StaticClassIdentity = StaticClassIdentity::new("matlab.ui.container.Tab");
    pub const UI_GRID_LAYOUT: StaticClassIdentity =
        StaticClassIdentity::new("matlab.ui.container.GridLayout");
    pub const UI_LAYOUT_OPTIONS: StaticClassIdentity =
        StaticClassIdentity::new("matlab.ui.layout.LayoutOptions");
    pub const UI_GRID_LAYOUT_OPTIONS: StaticClassIdentity =
        StaticClassIdentity::new("matlab.ui.layout.GridLayoutOptions");
    pub const UI_PUSH_BUTTON: StaticClassIdentity =
        StaticClassIdentity::new("matlab.ui.control.Button");
    pub const UI_STATE_BUTTON: StaticClassIdentity =
        StaticClassIdentity::new("matlab.ui.control.StateButton");
    pub const UI_CHECK_BOX: StaticClassIdentity =
        StaticClassIdentity::new("matlab.ui.control.CheckBox");
    pub const UI_EDIT_FIELD: StaticClassIdentity =
        StaticClassIdentity::new("matlab.ui.control.EditField");
    pub const UI_NUMERIC_EDIT_FIELD: StaticClassIdentity =
        StaticClassIdentity::new("matlab.ui.control.NumericEditField");
    pub const ZOOM_CONTROL: StaticClassIdentity =
        StaticClassIdentity::new("matlab.graphics.interaction.internal.zoom");
    pub const PAN_CONTROL: StaticClassIdentity =
        StaticClassIdentity::new("matlab.graphics.interaction.internal.pan");
    pub const DATA_CURSOR_CONTROL: StaticClassIdentity =
        StaticClassIdentity::new("matlab.graphics.shape.internal.DataCursorManager");

    pub fn is_graphics_property_control(identity: &ClassIdentity) -> bool {
        identity.is(ZOOM_CONTROL) || identity.is(PAN_CONTROL) || identity.is(DATA_CURSOR_CONTROL)
    }
    pub const METADATA_PROPERTY: StaticClassIdentity =
        StaticClassIdentity::new("matlab.metadata.Property");
    pub const METADATA_DYNAMIC_PROPERTY: StaticClassIdentity =
        StaticClassIdentity::new("matlab.metadata.DynamicProperty");
    pub const UNIT_TEST_CASE: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.TestCase");
    pub const MOCK_TEST_CASE: StaticClassIdentity =
        StaticClassIdentity::new("matlab.mock.TestCase");
    pub const PERF_TEST_CASE: StaticClassIdentity =
        StaticClassIdentity::new("matlab.perftest.TestCase");
    pub const TEST_CASE_BASES: [StaticClassIdentity; 3] =
        [UNIT_TEST_CASE, MOCK_TEST_CASE, PERF_TEST_CASE];
    pub fn is_test_case_base(name: &str) -> bool {
        TEST_CASE_BASES
            .iter()
            .any(|base| base.display_name() == name)
    }
    pub const ON_OFF_SWITCH: StaticClassIdentity =
        StaticClassIdentity::new("matlab.lang.OnOffSwitchState");
    pub const ON_OFF_MEMBERS: [&str; 2] = ["off", "on"];
    pub const UNIT_TEST_VERBOSITY: StaticClassIdentity =
        StaticClassIdentity::new("matlab.automation.Verbosity");
    pub const UNIT_TEST_VERBOSITY_MEMBERS: [&str; 5] =
        ["None", "Terse", "Concise", "Detailed", "Verbose"];
    pub const GPU_ARRAY: StaticClassIdentity = StaticClassIdentity::new("gpuArray");
    pub const EVENT_LISTENER: StaticClassIdentity = StaticClassIdentity::new("event.listener");
    pub const MEXCEPTION: StaticClassIdentity = StaticClassIdentity::new("MException");
    pub const TOKENIZED_DOCUMENT: StaticClassIdentity =
        StaticClassIdentity::new("tokenizedDocument");
    pub const BAG_OF_WORDS: StaticClassIdentity = StaticClassIdentity::new("bagOfWords");
    pub const BAG_OF_NGRAMS: StaticClassIdentity = StaticClassIdentity::new("bagOfNgrams");
    pub const LDA_MODEL: StaticClassIdentity = StaticClassIdentity::new("ldaModel");
    pub const PYTHON_ARGUMENTS: StaticClassIdentity =
        StaticClassIdentity::new("RunMat.PythonArguments");
    pub const UNIT_TEST_DIAGNOSTIC: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.diagnostics.Diagnostic");
    pub const UNIT_TEST_STRING_DIAGNOSTIC: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.diagnostics.StringDiagnostic");
    pub const AUTOMATION_DIAGNOSTIC: StaticClassIdentity =
        StaticClassIdentity::new("matlab.automation.diagnostics.Diagnostic");
    pub const UNIT_TEST_FIGURE_DIAGNOSTIC: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.diagnostics.FigureDiagnostic");
    pub const UNIT_TEST_DIAGNOSTIC_RECORD: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.plugins.diagnosticrecord.DiagnosticRecord");
    pub const UNIT_TEST_QUALIFICATION_RECORD: StaticClassIdentity = StaticClassIdentity::new(
        "matlab.unittest.plugins.diagnosticrecord.QualificationDiagnosticRecord",
    );
    pub const UNIT_TEST_LOGGED_RECORD: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.plugins.diagnosticrecord.LoggedDiagnosticRecord");
    pub const UNIT_TEST_EXCEPTION_RECORD: StaticClassIdentity = StaticClassIdentity::new(
        "matlab.unittest.plugins.diagnosticrecord.ExceptionDiagnosticRecord",
    );
    pub const UNIT_TEST_DIAGNOSTIC_RESULT: StaticClassIdentity =
        StaticClassIdentity::new("matlab.automation.diagnostics.DiagnosticResult");
    pub const UNIT_TEST_FILE_ARTIFACT: StaticClassIdentity =
        StaticClassIdentity::new("matlab.automation.diagnostics.FileArtifact");
    pub const UNIT_TEST_SCOPE: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.Scope");
    pub const UNIT_TEST_SCOPE_MEMBERS: [&str; 3] = ["TestMethod", "TestClass", "SharedTestFixture"];
    pub const UNIT_TEST_CONSTRAINT: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.constraints.Constraint");
    pub const UNIT_TEST_RUNNER: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.TestRunner");
    pub const UNIT_TEST_SUITE: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.TestSuite");
    pub const UNIT_TEST_RUNNER_PLUGIN: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.plugins.TestRunnerPlugin");
    pub const UNIT_TEST_PARALLELIZABLE: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.plugins.Parallelizable");
    pub const NUMERIC_AND_LOGICAL_CLASSES: [StaticClassIdentity; 11] = [
        DOUBLE, SINGLE, LOGICAL, INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64,
    ];

    pub const MIXIN_COPYABLE: StaticClassIdentity =
        StaticClassIdentity::new("matlab.mixin.Copyable");
    pub const MIXIN_SET_GET: StaticClassIdentity = StaticClassIdentity::new("matlab.mixin.SetGet");
    pub const MIXIN_HETEROGENEOUS: StaticClassIdentity =
        StaticClassIdentity::new("matlab.mixin.Heterogeneous");
    pub const MIXIN_CUSTOM_DISPLAY: StaticClassIdentity =
        StaticClassIdentity::new("matlab.mixin.CustomDisplay");
    pub const MIXIN_SCALAR: StaticClassIdentity = StaticClassIdentity::new("matlab.mixin.Scalar");
    pub const MIXIN_CUSTOM_COMPACT_DISPLAY_PROVIDER: StaticClassIdentity =
        StaticClassIdentity::new("matlab.mixin.CustomCompactDisplayProvider");
    pub const MIXIN_REDEFINES_PAREN: StaticClassIdentity =
        StaticClassIdentity::new("matlab.mixin.indexing.RedefinesParen");
    pub const MIXIN_REDEFINES_DOT: StaticClassIdentity =
        StaticClassIdentity::new("matlab.mixin.indexing.RedefinesDot");
    pub const MIXIN_REDEFINES_BRACE: StaticClassIdentity =
        StaticClassIdentity::new("matlab.mixin.indexing.RedefinesBrace");
    pub const CLASS_MIXINS: [StaticClassIdentity; 9] = [
        MIXIN_COPYABLE,
        MIXIN_SET_GET,
        MIXIN_HETEROGENEOUS,
        MIXIN_CUSTOM_DISPLAY,
        MIXIN_SCALAR,
        MIXIN_CUSTOM_COMPACT_DISPLAY_PROVIDER,
        MIXIN_REDEFINES_PAREN,
        MIXIN_REDEFINES_DOT,
        MIXIN_REDEFINES_BRACE,
    ];
    pub fn mixin_is_handle(identity: &ClassIdentity) -> bool {
        identity.is(MIXIN_COPYABLE) || identity.is(MIXIN_SET_GET)
    }

    /// The base class of custom datastores.
    pub const IO_DATASTORE: StaticClassIdentity = StaticClassIdentity::new("matlab.io.Datastore");
    /// The mixin that gives a custom datastore subset, partition and shuffle.
    pub const IO_DATASTORE_SUBSETTABLE: StaticClassIdentity =
        StaticClassIdentity::new("matlab.io.datastore.Subsettable");
    /// Standard base classes whose concrete methods run as host builtins on
    /// an authored subclass's receiver (matlab.unittest.TestCase verifiers,
    /// and readall, preview, subset, partition, numpartitions and shuffle of
    /// a custom datastore). A receiver needs no source body for them.
    pub fn hosts_receiver_methods(identity: &ClassIdentity) -> bool {
        identity.is(UNIT_TEST_CASE)
            || mixin_is_handle(identity)
            || identity.is(IO_DATASTORE)
            || identity.is(IO_DATASTORE_SUBSETTABLE)
    }
    /// The base class of custom deep learning layers.
    pub const NNET_LAYER: StaticClassIdentity = StaticClassIdentity::new("nnet.layer.Layer");
    /// The mixin of custom layers that receive formatted dlarray inputs.
    pub const NNET_FORMATTABLE: StaticClassIdentity =
        StaticClassIdentity::new("nnet.layer.Formattable");
    pub const UNIT_TEST_STOP_PLUGIN: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.plugins.StopOnFailuresPlugin");
    pub const UNIT_TEST_TAP_PLUGIN: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.plugins.TAPPlugin");
    pub const UNIT_TEST_XML_PLUGIN: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.plugins.XMLPlugin");
    pub const UNIT_TEST_RECORDING_PLUGIN: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.plugins.DiagnosticsRecordingPlugin");
    pub const UNIT_TEST_CODE_COVERAGE_PLUGIN: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.plugins.CodeCoveragePlugin");
    pub const UNIT_TEST_IS_EQUAL_TO: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.constraints.IsEqualTo");
    pub const UNIT_TEST_IS_FINITE: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.constraints.IsFinite");
    pub const UNIT_TEST_IS_OF_CLASS: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.constraints.IsOfClass");
    pub const UNIT_TEST_HAS_FIELD: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.constraints.HasField");
    pub const UNIT_TEST_EVENTUALLY: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.constraints.Eventually");
    pub const UNIT_TEST_IS_TRUE: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.constraints.IsTrue");
    pub const UNIT_TEST_IS_FALSE: StaticClassIdentity =
        StaticClassIdentity::new("matlab.unittest.constraints.IsFalse");

    /// Returns whether an identity belongs to the standard tabular family.
    ///
    /// Semantic consumers use this predicate instead of reconstructing the
    /// family from display spellings or repeating its member list.
    pub fn is_tabular(identity: &ClassIdentity) -> bool {
        identity.is(TABLE) || identity.is(TIMETABLE)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_identity_round_trips_qualified_names() {
        let qualified = QualifiedName(vec![
            SymbolName("package".into()),
            SymbolName("Widget".into()),
        ]);
        let identity = ClassIdentity::from_qualified_name(&qualified).unwrap();
        assert_eq!(identity.display_name(), "package.Widget");
        assert_eq!(identity.qualified_name(), qualified);
        assert!(identity.matches_qualified_name(&qualified));
        assert!(identity
            .matches_qualified_name(&QualifiedName(vec![SymbolName("package.Widget".into())])));
        assert!(!identity.matches_qualified_name(&QualifiedName(vec![SymbolName(String::new())])));
        assert!(!identity.matches_qualified_name(&QualifiedName(vec![
            SymbolName("other".into()),
            SymbolName("Widget".into())
        ])));
    }

    #[test]
    fn class_identity_rejects_noncanonical_names() {
        assert_eq!(ClassIdentity::new(""), Err(InvalidClassIdentity::Empty));
        assert_eq!(
            ClassIdentity::new("package..Widget"),
            Err(InvalidClassIdentity::EmptySegment)
        );
    }

    #[test]
    fn standard_identities_compare_without_source_string_matching() {
        let table = ClassIdentity::new("table").unwrap();
        assert!(table.is(standard::TABLE));
        assert!(!table.is(standard::TIMETABLE));
        assert!(standard::is_tabular(&table));
    }
}

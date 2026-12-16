//! Text reporting controls shared by TestRunner construction and execution.

use runmat_types::standard::UNIT_TEST_VERBOSITY as TEST_VERBOSITY_CLASS;
use runmat_types::standard::UNIT_TEST_VERBOSITY_MEMBERS;

pub(crate) fn ensure_verbosity_class() {
    static REGISTRATION: crate::class_registry::ClassRegistration =
        crate::class_registry::ClassRegistration::new(TEST_VERBOSITY_CLASS);
    REGISTRATION.ensure(|| register_enumeration(TEST_VERBOSITY_CLASS, UNIT_TEST_VERBOSITY_MEMBERS));
}

pub(crate) fn ensure_scope_class() {
    use runmat_types::standard::{UNIT_TEST_SCOPE, UNIT_TEST_SCOPE_MEMBERS};
    static REGISTRATION: crate::class_registry::ClassRegistration =
        crate::class_registry::ClassRegistration::new(UNIT_TEST_SCOPE);
    REGISTRATION.ensure(|| register_enumeration(UNIT_TEST_SCOPE, UNIT_TEST_SCOPE_MEMBERS));
}

fn register_enumeration<const N: usize>(
    class: runmat_types::StaticClassIdentity,
    members: [&str; N],
) {
    crate::class_registry::register_builtin_class(
        class,
        crate::class_registry::RuntimeClass {
            display: None,
            events: Default::default(),
            name: class.into(),
            parent: None,
            properties: Default::default(),
            methods: Default::default(),
        },
    );
    crate::class_registry::register_class_enumerations(&class.owned(), members.map(str::to_owned));
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[repr(u8)]
pub enum TestVerbosity {
    None = 0,
    Terse = 1,
    Concise = 2,
    Detailed = 3,
    Verbose = 4,
}

impl TestVerbosity {
    pub fn logged_level(diagnostic: &runmat_test::result::Diagnostic) -> Option<Self> {
        if diagnostic.identifier != "RunMat:Test:Log" {
            return None;
        }
        diagnostic
            .details
            .iter()
            .find(|detail| detail.label == "Verbosity")
            .and_then(|detail| detail.value.parse().ok())
            .and_then(Self::from_level)
            .filter(|level| *level != Self::None)
    }

    pub(crate) fn member(self) -> &'static str {
        UNIT_TEST_VERBOSITY_MEMBERS[self as usize]
    }
    pub fn from_level(level: u8) -> Option<Self> {
        match level {
            0 => Some(Self::None),
            1 => Some(Self::Terse),
            2 => Some(Self::Concise),
            3 => Some(Self::Detailed),
            4 => Some(Self::Verbose),
            _ => None,
        }
    }

    pub(crate) fn from_name(name: &str) -> Option<Self> {
        let index = UNIT_TEST_VERBOSITY_MEMBERS
            .iter()
            .position(|label| label.eq_ignore_ascii_case(name))?;
        Self::from_level(index.try_into().ok()?)
    }

    pub(crate) fn from_enum(object: &runmat_value::ObjectInstance) -> Option<Self> {
        if !object.class_name().is(TEST_VERBOSITY_CLASS) || object.selected_class().is_some() {
            return None;
        }
        let member = crate::object::resolve::enumeration_member_name(object)?;
        let index = UNIT_TEST_VERBOSITY_MEMBERS
            .iter()
            .position(|label| *label == member)?;
        Self::from_level(index.try_into().ok()?)
    }

    /// Parse the presentation control shared by the TestRunner and runtests APIs.
    pub(crate) fn from_option_value(
        runtime: Option<&crate::context::RuntimeContext>,
        value: &runmat_value::Value,
    ) -> crate::BuiltinResult<Option<Self>> {
        use runmat_value::Value;
        Ok(match value {
            Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => {
                let text = crate::call::argument_text::convert(value, runtime)?;
                Self::from_name(text.as_str())
            }
            Value::Object(object) => Self::from_enum(object),
            _ => Self::from_numeric_scalar(value),
        })
    }

    pub(crate) fn from_numeric_scalar(value: &runmat_value::Value) -> Option<Self> {
        use runmat_value::Value;

        let number = match value {
            Value::Num(value) => *value,
            Value::Int(value) => return Self::from_level(value.to_i128().try_into().ok()?),
            Value::Tensor(tensor) if tensor.len() == 1 => {
                let value = tensor.numeric_value_at(0)?;
                if let Some(integer) = value.into_int_value() {
                    return Self::from_level(integer.to_i128().try_into().ok()?);
                }
                value.materialize_f64()
            }
            _ => return None,
        };
        if (0.0..=4.0).contains(&number) && number.fract() == 0.0 {
            Self::from_level(number as u8)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RunnerTextOutput {
    pub progress: TestVerbosity,
    pub diagnostics: TestVerbosity,
    pub logging: TestVerbosity,
}

#[derive(Clone, Debug, Default)]
pub struct TestRunnerOutput {
    pub stop_on_failure: bool,
    pub execution: TestRunnerExecution,
    pub text: Option<RunnerTextOutput>,
    pub recording: Option<DiagnosticRecordingSettings>,
    pub artifacts_root: Option<runmat_value::Utf8Text>,
    pub prebuilt_fixtures: Option<crate::execution::RootedValue>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum TestRunnerExecution {
    #[default]
    Serial,
    SelectedLocalProcessPool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DiagnosticRecordingSettings {
    pub include_passing: bool,
    pub detail: TestVerbosity,
    pub logging: TestVerbosity,
}

impl Default for DiagnosticRecordingSettings {
    fn default() -> Self {
        Self {
            include_passing: false,
            detail: TestVerbosity::Detailed,
            logging: TestVerbosity::Terse,
        }
    }
}

impl TestRunnerOutput {
    /// The default runner reports to the caller and retains diagnostic records,
    /// even when its console output is disabled.
    pub fn with_default_plugins(settings: RunnerTextOutput) -> Self {
        Self {
            stop_on_failure: false,
            execution: TestRunnerExecution::Serial,
            text: Some(settings),
            recording: Some(DiagnosticRecordingSettings {
                logging: settings.logging,
                ..DiagnosticRecordingSettings::default()
            }),
            artifacts_root: None,
            prebuilt_fixtures: None,
        }
    }
}

impl RunnerTextOutput {
    pub(crate) fn set_output_detail(&mut self, level: TestVerbosity) {
        self.progress = level;
        self.diagnostics = level;
    }
}

impl Default for RunnerTextOutput {
    fn default() -> Self {
        Self {
            progress: TestVerbosity::Concise,
            diagnostics: TestVerbosity::Detailed,
            logging: TestVerbosity::Terse,
        }
    }
}

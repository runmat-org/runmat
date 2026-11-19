//! Text reporting controls shared by TestRunner construction and execution.

use runmat_types::standard::UNIT_TEST_VERBOSITY as TEST_VERBOSITY_CLASS;
use runmat_types::standard::UNIT_TEST_VERBOSITY_MEMBERS;

pub(crate) fn ensure_verbosity_class() {
    static REGISTRATION: crate::class_registry::ClassRegistration =
        crate::class_registry::ClassRegistration::new(TEST_VERBOSITY_CLASS);
    REGISTRATION.ensure(|| {
        crate::class_registry::register_builtin_class(
            TEST_VERBOSITY_CLASS,
            crate::class_registry::RuntimeClass {
                display: None,
                events: Default::default(),
                name: TEST_VERBOSITY_CLASS.into(),
                parent: None,
                properties: Default::default(),
                methods: Default::default(),
            },
        );
        crate::class_registry::register_class_enumerations(
            &TEST_VERBOSITY_CLASS.owned(),
            UNIT_TEST_VERBOSITY_MEMBERS.map(str::to_owned),
        );
    });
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

impl Default for RunnerTextOutput {
    fn default() -> Self {
        Self {
            progress: TestVerbosity::Concise,
            diagnostics: TestVerbosity::Detailed,
            logging: TestVerbosity::Terse,
        }
    }
}

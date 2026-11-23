//! The summary input type decides default and applicable statistics.
use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Kind {
    /// Real single or double.
    Float,
    Integer,
    Logical,
    /// String, character and cell arrays of character vectors.
    Text,
    Categorical {
        ordinal: bool,
    },
    Datetime,
    Duration,
    CalendarDuration,
    Enumeration,
}

const NUMERIC_DEFAULT: &[Statistic] = DEFAULT;
const INTEGER_DEFAULT: &[Statistic] = &[
    Statistic::Missing,
    Statistic::Min,
    Statistic::Median,
    Statistic::Max,
    Statistic::Mean,
];
const COUNTS: &[Statistic] = &[Statistic::Counts];
const MISSING: &[Statistic] = &[Statistic::Missing];
const CATEGORICAL: &[Statistic] = &[Statistic::Counts, Statistic::Missing];
const ORDINAL: &[Statistic] = &[
    Statistic::Counts,
    Statistic::Missing,
    Statistic::Min,
    Statistic::Median,
    Statistic::Max,
];

impl Kind {
    pub(super) fn of(value: &Value) -> BuiltinResult<Self> {
        if categorical::is_categorical(value) {
            return Ok(Self::Categorical {
                ordinal: categorical::is_ordinal(value)?,
            });
        }
        if crate::builtins::duration::is_duration_object(value) {
            return Ok(Self::Duration);
        }
        if crate::builtins::datetime::is_datetime_object(value) {
            return Ok(Self::Datetime);
        }
        if crate::builtins::datetime::is_calendar_duration_object(value) {
            return Ok(Self::CalendarDuration);
        }
        if enumeration::is_enumeration(value) {
            return Ok(Self::Enumeration);
        }
        match value {
            Value::Num(_) => Ok(Self::Float),
            Value::Int(_) => Ok(Self::Integer),
            Value::Tensor(tensor) if tensor.integer_storage().is_some() => Ok(Self::Integer),
            Value::Tensor(_) => Ok(Self::Float),
            Value::Bool(_) | Value::LogicalArray(_) => Ok(Self::Logical),
            Value::String(_) | Value::StringArray(_) | Value::CharArray(_) => Ok(Self::Text),
            Value::Cell(cell) if cell.data().iter().all(|v| matches!(v, Value::CharArray(_))) => {
                Ok(Self::Text)
            }
            Value::Cell(_) => Err(invalid(
                "a cell array input must be a cell array of character vectors",
            )),
            other => Err(frontier(format!(
                "summary does not support input of class {}",
                crate::builtins::introspection::class_identity::class_name_view(other)
            ))),
        }
    }

    pub(super) fn shape(self, value: &Value) -> BuiltinResult<Vec<usize>> {
        match self {
            Self::Categorical { .. } => Ok(categorical::shape(value)?.to_vec()),
            Self::Duration => Ok(duration::shape(value)?.to_vec()),
            Self::Datetime => datetime::shape(value),
            _ => Ok(
                crate::builtins::common::shape::value_dimensions_borrowed(value)?
                    .as_slice()
                    .to_vec(),
            ),
        }
    }

    /// The `"default"` statistics of the R2026a Statistics table.
    pub(super) fn defaults(self) -> &'static [Statistic] {
        match self {
            Self::Float | Self::Datetime | Self::Duration => NUMERIC_DEFAULT,
            // Integer standard deviation is an R2026b addition.
            Self::Integer => INTEGER_DEFAULT,
            Self::Logical | Self::Enumeration => COUNTS,
            Self::Text | Self::CalendarDuration => MISSING,
            Self::Categorical { ordinal: false } => CATEGORICAL,
            Self::Categorical { ordinal: true } => ORDINAL,
        }
    }

    /// Whether a named statistic is defined for this type. Inapplicable
    /// statistics are omitted from the summary, including from `allstats`.
    pub(super) fn applies(self, statistic: Statistic) -> bool {
        use Statistic::*;
        match self {
            Self::Float => !matches!(statistic, Counts),
            // R2026a computes no integer standard deviation or variance, and
            // MATLAB quantile accepts only floating-point data.
            Self::Integer => !matches!(statistic, Counts | Std | Var | Q1 | Q3),
            Self::Logical => matches!(statistic, Counts | Missing | Unique | Nonzero),
            Self::Text => matches!(statistic, Missing | Unique),
            Self::CalendarDuration => matches!(statistic, Missing),
            Self::Categorical { ordinal } => {
                matches!(statistic, Counts | Missing | Unique)
                    || ordinal && matches!(statistic, Min | Median | Max)
            }
            // Datetimes have no sum, variance or zero.
            Self::Datetime => !matches!(statistic, Counts | Var | Sum | Nonzero),
            // A duration variance would have squared time units.
            Self::Duration => !matches!(statistic, Counts | Var),
            Self::Enumeration => matches!(statistic, Counts),
        }
    }
}

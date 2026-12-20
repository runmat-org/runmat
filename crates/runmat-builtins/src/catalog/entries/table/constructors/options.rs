//! Shared public spelling boundary, never a builtin-name semantic switch.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TableConstructorOption {
    VariableNames,
    RowNames,
    Size,
    VariableTypes,
}
impl TableConstructorOption {
    pub fn parse(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("VariableNames") {
            Some(Self::VariableNames)
        } else if name.eq_ignore_ascii_case("RowNames") {
            Some(Self::RowNames)
        } else if name.eq_ignore_ascii_case("Size") {
            Some(Self::Size)
        } else if name.eq_ignore_ascii_case("VariableTypes") {
            Some(Self::VariableTypes)
        } else {
            None
        }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CategoricalOption {
    Ordinal,
    Protected,
}
impl CategoricalOption {
    pub fn parse(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("Ordinal") {
            Some(Self::Ordinal)
        } else if name.eq_ignore_ascii_case("Protected") {
            Some(Self::Protected)
        } else {
            None
        }
    }
}

/// The same schema selects the fill value and the statically inferred column.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PreallocatedColumn {
    Numeric(runmat_types::NumericClass),
    DoubleNaN,
    SingleNaN,
    Logical,
    Text,
    Categorical,
    DateTime,
    Duration,
    CalendarDuration,
    Cell,
    CellStr,
    Struct,
    Table,
    Timetable,
}
impl PreallocatedColumn {
    pub fn parse(name: &str) -> Option<Self> {
        let kind = name.trim().to_ascii_lowercase();
        Some(match kind.as_str() {
            "doublenan" => Self::DoubleNaN,
            "singlenan" => Self::SingleNaN,
            "logical" => Self::Logical,
            "string" => Self::Text,
            "categorical" => Self::Categorical,
            "datetime" => Self::DateTime,
            "duration" => Self::Duration,
            "calendarduration" => Self::CalendarDuration,
            "cell" => Self::Cell,
            "cellstr" | "char" => Self::CellStr,
            "struct" => Self::Struct,
            "table" => Self::Table,
            "timetable" => Self::Timetable,
            _ => Self::Numeric(runmat_types::NumericClass::from_class_name(&kind)?),
        })
    }
}

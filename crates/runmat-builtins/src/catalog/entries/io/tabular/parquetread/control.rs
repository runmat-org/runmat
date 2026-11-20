/// Parsed public option spelling; shared by runtime adaptation and inference.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParquetReadControl {
    SelectedVariableNames,
    RowGroups,
    OutputType,
    RowTimes,
    StartTime,
    SampleRate,
    TimeStep,
    RowFilter,
    VariableNamingRule,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ParquetVariableNamingRule {
    #[default]
    Modify,
    Preserve,
}

impl ParquetVariableNamingRule {
    pub fn parse_label(label: &str) -> Option<Self> {
        if label.eq_ignore_ascii_case("modify") {
            Some(Self::Modify)
        } else if label.eq_ignore_ascii_case("preserve") {
            Some(Self::Preserve)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ParquetOutputType {
    #[default]
    Auto,
    Table,
    Timetable,
}

// table::scalar_text accepts every character page when its cached row count is one.
pub(in crate::catalog::entries::io::tabular) fn scalar_text_input(
    fact: &runmat_types::ValueFact,
) -> bool {
    if fact.kind == runmat_types::ValueKindFact::Character {
        return match fact.shape.known_dims() {
            Some(dims) if dims.len() == 1 => true,
            Some(dims) => dims
                .first()
                .is_some_and(|rows| rows.is_none_or(|rows| rows == 1)),
            None => true,
        };
    }
    super::super::super::repl_fs::text_input::scalar(fact)
}
impl ParquetOutputType {
    pub fn parse_label(label: &str) -> Option<Self> {
        match label.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "table" => Some(Self::Table),
            "timetable" => Some(Self::Timetable),
            _ => None,
        }
    }
}
impl ParquetReadControl {
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "selectedvariablenames" => Some(Self::SelectedVariableNames),
            "rowgroups" => Some(Self::RowGroups),
            "outputtype" => Some(Self::OutputType),
            "rowtimes" => Some(Self::RowTimes),
            "starttime" => Some(Self::StartTime),
            "samplerate" => Some(Self::SampleRate),
            "timestep" => Some(Self::TimeStep),
            "rowfilter" => Some(Self::RowFilter),
            "variablenamingrule" => Some(Self::VariableNamingRule),
            _ => None,
        }
    }
}

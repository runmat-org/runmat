//! Canonical writer identities and public option spelling boundary.
use crate::*;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TabularWriteKind {
    Table,
    Timetable,
}
impl TabularWriteKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Table => "writetable",
            Self::Timetable => "writetimetable",
        }
    }
    pub const fn class(self) -> runmat_types::StaticClassIdentity {
        match self {
            Self::Table => runmat_types::standard::TABLE,
            Self::Timetable => runmat_types::standard::TIMETABLE,
        }
    }
    pub const fn argument_error(self) -> &'static BuiltinErrorDescriptor {
        match self {
            Self::Table => &super::WRITETABLE_ERROR_ARGUMENT,
            Self::Timetable => &super::WRITETIMETABLE_ERROR_ARGUMENT,
        }
    }
    pub const fn io_error(self) -> &'static BuiltinErrorDescriptor {
        match self {
            Self::Table => &super::WRITETABLE_ERROR_IO,
            Self::Timetable => &super::WRITETIMETABLE_ERROR_IO,
        }
    }
    pub const fn bytes_extension(self) -> &'static BuiltinExtensionDescriptor {
        match self {
            Self::Table => &super::WRITETABLE_BYTES_OUTPUT_EXTENSION,
            Self::Timetable => &super::WRITETIMETABLE_BYTES_OUTPUT_EXTENSION,
        }
    }
    pub const fn gpu_extension(self) -> &'static BuiltinExtensionDescriptor {
        match self {
            Self::Table => &super::WRITETABLE_EXPLICIT_GPU_EXTENSION,
            Self::Timetable => &super::WRITETIMETABLE_EXPLICIT_GPU_EXTENSION,
        }
    }
    pub const fn integer_extension(self) -> &'static BuiltinExtensionDescriptor {
        match self {
            Self::Table => &super::WRITETABLE_INTEGER_LOGICAL_EXTENSION,
            Self::Timetable => &super::WRITETIMETABLE_INTEGER_LOGICAL_EXTENSION,
        }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TabularWriteOption {
    FileType,
    Delimiter,
    VariableNames,
}
impl TabularWriteOption {
    pub fn parse(value: &str) -> Option<Self> {
        if value.eq_ignore_ascii_case("FileType") {
            Some(Self::FileType)
        } else if value.eq_ignore_ascii_case("Delimiter") {
            Some(Self::Delimiter)
        } else if value.eq_ignore_ascii_case("WriteVariableNames") {
            Some(Self::VariableNames)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TabularWriteFormat {
    Text,
    Spreadsheet,
}

impl TabularWriteFormat {
    pub fn parse(value: &str) -> Option<Self> {
        if value.eq_ignore_ascii_case("text") || value.eq_ignore_ascii_case("delimitedtext") {
            Some(Self::Text)
        } else if value.eq_ignore_ascii_case("spreadsheet") {
            Some(Self::Spreadsheet)
        } else {
            None
        }
    }

    pub fn validate(
        format: Option<Self>,
        path: Option<&std::path::Path>,
        delimiter: bool,
    ) -> Result<(), &'static str> {
        let extension = path.and_then(std::path::Path::extension);
        let xlsx = extension.is_some_and(|ext| ext.eq_ignore_ascii_case("xlsx"));
        if format == Some(Self::Text) && xlsx {
            return Err("FileType text cannot write an XLSX workbook");
        }
        if format == Some(Self::Spreadsheet) && extension.is_some() && !xlsx {
            return Err("FileType spreadsheet requires an XLSX filename");
        }
        if delimiter && (xlsx || format == Some(Self::Spreadsheet)) {
            return Err("Delimiter applies only to text output");
        }
        Ok(())
    }
}

//! Borrow and validate selected columns from the report's canonical tables.
use runmat_value::{ObjectInstance, StringElement, StructValue, Value};

use super::{invalid as error, BuiltinResult};
use crate::builtins::table::{table_height, table_variables_ref, TABLE_CLASS};

pub(super) fn property<'a>(report: &'a ObjectInstance, name: &str) -> BuiltinResult<&'a Value> {
    report
        .property(name)
        .ok_or_else(|| error(format_args!("report is missing {name}")))
}

fn text_column<'a>(
    table: &'a StructValue,
    name: &str,
    height: usize,
) -> BuiltinResult<&'a [StringElement]> {
    match table.fields.get(name) {
        Some(Value::StringArray(array)) if array.shape() == [height, 1] => Ok(array.data()),
        _ => Err(error(format_args!("invalid report column {name}"))),
    }
}

fn extent_column<'a>(
    table: &'a StructValue,
    name: &str,
    height: usize,
) -> BuiltinResult<&'a [f64]> {
    match table.fields.get(name) {
        Some(Value::Tensor(array)) if array.shape() == [height, 1] => array
            .as_f64_slice()
            .ok_or_else(|| error(format_args!("invalid report column {name}"))),
        _ => Err(error(format_args!("invalid report column {name}"))),
    }
}

fn element(value: &StringElement) -> BuiltinResult<&str> {
    value
        .as_str()
        .ok_or_else(|| error("report contains missing text"))
}

#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) enum Severity {
    Information,
    Warning,
    Error,
}

impl Severity {
    fn parse(value: &str) -> BuiltinResult<Self> {
        match value {
            "info" => Ok(Self::Information),
            "warning" => Ok(Self::Warning),
            "error" => Ok(Self::Error),
            _ => Err(error("invalid issue severity")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Region {
    pub start_line: u64,
    pub end_line: u64,
    pub start_column: u64,
    pub inclusive_end_column: u64,
}

impl Region {
    fn parse(values: [f64; 4]) -> BuiltinResult<Option<Self>> {
        if values.iter().all(|value| value.is_nan()) {
            return Ok(None);
        }
        if !values.iter().all(|value| {
            value.is_finite()
                && value.fract() == 0.
                && *value >= 1.
                && *value < (1_u64 << 53) as f64
        }) {
            return Err(error("report contains invalid source coordinates"));
        }
        let [start_line, end_line, start_column, inclusive_end_column] =
            values.map(|value| value as u64);
        if (end_line, inclusive_end_column) < (start_line, start_column) {
            return Err(error("report source end precedes its start"));
        }
        Ok(Some(Self {
            start_line,
            end_line,
            start_column,
            inclusive_end_column,
        }))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Row<'a> {
    pub check: &'a str,
    pub severity: Severity,
    pub message: &'a str,
    pub path: &'a str,
    pub region: Option<Region>,
    pub automatic: bool,
}

pub(super) struct Rows<'a> {
    height: usize,
    check: &'a [StringElement],
    severity: &'a [StringElement],
    fixability: &'a [StringElement],
    message: &'a [StringElement],
    path: &'a [StringElement],
    extent: [&'a [f64]; 4],
}

impl<'a> Rows<'a> {
    pub(super) fn from_table(value: &'a Value) -> BuiltinResult<Self> {
        let Value::Object(table) = value else {
            return Err(error("invalid issue table"));
        };
        if !table.is_class(TABLE_CLASS) {
            return Err(error("expected an issue table"));
        }
        let height = table_height(table)?;
        let fields =
            table_variables_ref(table)?.ok_or_else(|| error("empty issue column inventory"))?;
        let [start_line, end_line, start_column, end_column] =
            ["LineStart", "LineEnd", "ColumnStart", "ColumnEnd"]
                .map(|name| extent_column(fields, name, height));
        Ok(Self {
            height,
            check: text_column(fields, "CheckID", height)?,
            severity: text_column(fields, "Severity", height)?,
            fixability: text_column(fields, "Fixability", height)?,
            message: text_column(fields, "Description", height)?,
            path: text_column(fields, "FullFilename", height)?,
            extent: [start_line?, end_line?, start_column?, end_column?],
        })
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = BuiltinResult<Row<'a>>> + '_ {
        (0..self.height).map(|index| {
            Ok(Row {
                check: element(&self.check[index])?,
                severity: Severity::parse(element(&self.severity[index])?)?,
                message: element(&self.message[index])?,
                path: element(&self.path[index])?,
                region: Region::parse(self.extent.map(|column| column[index]))?,
                automatic: match element(&self.fixability[index])? {
                    "auto" => true,
                    "manual" => false,
                    _ => return Err(error("invalid issue fixability")),
                },
            })
        })
    }
}

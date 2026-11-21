//! Typed Parquet datastore property projection, shared by descriptor
//! construction and selected evaluation.
use super::*;
use runmat_builtins::{
    ParquetDatastoreControl, ParquetOutputType, ParquetPartitionMethod, ParquetVariableNamingRule,
};

#[derive(Clone, Default)]
pub(in crate::builtins::table) struct DatastoreProjectionOptions {
    pub(super) variable_names: Option<Vec<String>>,
    pub(super) selected: Option<Vec<String>>,
    pub(super) naming: Option<ParquetVariableNamingRule>,
    pub(super) output: Option<ParquetOutputType>,
    pub(super) row_times: Option<DatastoreRowTimes>,
    pub(super) row_filter: Option<Value>,
    file_extensions: Option<Value>,
    include_subfolders: Option<bool>,
    partition_method: ParquetPartitionMethod,
}

#[derive(Clone)]
pub(super) enum DatastoreRowTimes {
    Name(String),
    Index(usize),
}

impl DatastoreProjectionOptions {
    pub(in crate::builtins::table) fn set(
        &mut self,
        control: ParquetDatastoreControl,
        value: &Value,
    ) -> BuiltinResult<()> {
        use ParquetDatastoreControl::*;
        match control {
            VariableNames => {
                self.variable_names = Some(valid_names(value, control.label(), false)?)
            }
            SelectedVariableNames => {
                self.selected = Some(valid_names(value, control.label(), true)?)
            }
            VariableNamingRule => {
                let label = scalar_text(value, control.label())?;
                self.naming = Some(ParquetVariableNamingRule::parse_label(&label).ok_or_else(
                    || {
                        invalid_argument(
                            "parquetDatastore: VariableNamingRule must be modify or preserve",
                        )
                    },
                )?);
            }
            OutputType => {
                let label = scalar_text(value, control.label())?;
                self.output = Some(ParquetOutputType::parse_label(&label).ok_or_else(|| {
                    invalid_argument(
                        "parquetDatastore: OutputType must be auto, table, or timetable",
                    )
                })?);
            }
            RowTimes => {
                self.row_times = Some(match value {
                    Value::Num(number) => {
                        DatastoreRowTimes::Index(one_based_index_from_number(*number, "RowTimes")?)
                    }
                    Value::Tensor(tensor)
                        if tensor.len() == 1 && tensor.integer_storage().is_none() =>
                    {
                        let index = one_based_indices(value, "RowTimes")?;
                        DatastoreRowTimes::Index(index[0])
                    }
                    _ => {
                        let name = scalar_text(value, control.label())?;
                        if name.is_empty() {
                            return Err(invalid_argument(
                                "parquetDatastore: RowTimes name must not be empty",
                            ));
                        }
                        DatastoreRowTimes::Name(name)
                    }
                });
            }
            RowFilter => {
                crate::builtins::table::builtins::row_filter::predicate(value)?;
                self.row_filter = Some(value.clone());
            }
            FileExtensions => {
                crate::builtins::table::builtins::tall::input::locations::validate_file_extensions(
                    value,
                    "parquetDatastore",
                )?;
                self.file_extensions = Some(value.clone());
            }
            IncludeSubfolders => {
                self.include_subfolders =
                    Some(crate::builtins::table::parsing::zero_one_bool_scalar(
                        value,
                        "IncludeSubfolders",
                    )?);
            }
            PartitionMethod => {
                self.partition_method = partition_method(value)?;
            }
            ReadSize | BlockSize => {
                return Err(invalid_argument(
                    "parquetDatastore: expected a projection option",
                ))
            }
        }
        Ok(())
    }

    pub(in crate::builtins::table) fn properties(
        self,
    ) -> BuiltinResult<Vec<(&'static str, Value)>> {
        self.validate()?;
        let mut properties = Vec::new();
        for (name, names) in [
            ("VariableNames", self.variable_names),
            ("SelectedVariableNames", self.selected),
        ] {
            if let Some(names) = names {
                let len = names.len();
                properties.push((
                    name,
                    Value::StringArray(
                        StringArray::new(names, vec![1, len]).map_err(invalid_variable)?,
                    ),
                ));
            }
        }
        if let Some(naming) = self.naming {
            properties.push((
                "VariableNamingRule",
                Value::string(match naming {
                    ParquetVariableNamingRule::Modify => "modify",
                    ParquetVariableNamingRule::Preserve => "preserve",
                }),
            ));
        }
        if let Some(output) = self.output {
            properties.push((
                "OutputType",
                Value::string(match output {
                    ParquetOutputType::Auto => "auto",
                    ParquetOutputType::Table => "table",
                    ParquetOutputType::Timetable => "timetable",
                }),
            ));
        }
        if let Some(axis) = self.row_times {
            properties.push((
                "RowTimes",
                match axis {
                    DatastoreRowTimes::Name(name) => Value::string(name),
                    DatastoreRowTimes::Index(index) => Value::Num((index + 1) as f64),
                },
            ));
        }
        if let Some(filter) = self.row_filter {
            properties.push(("RowFilter", filter));
        }
        if let Some(value) = self.file_extensions {
            properties.push(("FileExtensions", value));
        }
        if let Some(value) = self.include_subfolders {
            properties.push(("IncludeSubfolders", Value::Bool(value)));
        }
        properties.push((
            "PartitionMethod",
            Value::string(self.partition_method.label()),
        ));
        Ok(properties)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(in crate::builtins::table) fn from_descriptor(
        descriptor: &ObjectInstance,
    ) -> BuiltinResult<Self> {
        use ParquetDatastoreControl::*;
        let mut options = Self::default();
        for (name, value) in descriptor.properties().iter() {
            match ParquetDatastoreControl::parse(name) {
                Some(control) if name == control.label() => match control {
                    ReadSize | BlockSize => {}
                    control => options.set(control, value)?,
                },
                None if matches!(name, "Files" | "Folders") => {}
                _ => {
                    return Err(invalid_argument(
                        "parquetDatastore: unexpected descriptor property",
                    ))
                }
            }
        }
        options.validate()?;
        Ok(options)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(in crate::builtins::table) fn output_class(&self) -> runmat_types::StaticClassIdentity {
        match self.output.unwrap_or_default() {
            ParquetOutputType::Table => TABLE_CLASS,
            ParquetOutputType::Auto if self.row_times.is_none() => TABLE_CLASS,
            _ => TIMETABLE_CLASS,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(in crate::builtins::table) fn has_row_filter(&self) -> bool {
        self.row_filter.is_some()
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(in crate::builtins::table) fn naming_rule(&self) -> ParquetVariableNamingRule {
        self.naming.unwrap_or_default()
    }

    fn validate(&self) -> BuiltinResult<()> {
        if self.output == Some(ParquetOutputType::Table) && self.row_times.is_some() {
            return Err(invalid_argument(
                "parquetDatastore: RowTimes requires timetable output",
            ));
        }
        Ok(())
    }
}

pub(in crate::builtins::table) fn partition_method(
    value: &Value,
) -> BuiltinResult<ParquetPartitionMethod> {
    let label = scalar_text(value, "PartitionMethod")?;
    ParquetPartitionMethod::parse_label(&label).ok_or_else(|| {
        invalid_argument("parquetDatastore: PartitionMethod must be auto, file, bytes, or rowgroup")
    })
}

fn valid_names(value: &Value, label: &str, selection: bool) -> BuiltinResult<Vec<String>> {
    if selection
        && !matches!(
            value,
            Value::String(_) | Value::StringArray(_) | Value::Cell(_)
        )
    {
        return Err(invalid_argument(
            "parquetDatastore: SelectedVariableNames must be a string array or cellstr",
        ));
    }
    if let Value::Cell(cell) = value {
        if cell
            .data()
            .iter()
            .any(|entry| !matches!(entry, Value::CharArray(chars) if chars.rows == 1))
        {
            return Err(invalid_argument(format!(
                "parquetDatastore: {label} cells must contain character vectors"
            )));
        }
    }
    let names = string_list(value)?;
    if names.is_empty() {
        return Err(invalid_argument(format!(
            "parquetDatastore: {label} must contain a name"
        )));
    }
    let mut seen = HashSet::with_capacity(names.len());
    for name in &names {
        if name.is_empty() || !seen.insert(name) {
            return Err(invalid_argument(format!(
                "parquetDatastore: {label} contains an empty or repeated name"
            )));
        }
    }
    Ok(names)
}

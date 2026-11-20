use runmat_value::{CellArray, RetainedArrayValue, Value};

use super::{categorical, numeric, observations, temporal, text, VariableResult};
use crate::builtins::common::grouping_keys::KeyAtom;

#[derive(Clone)]
pub(crate) struct GroupColumn {
    pub(crate) name: String,
    value: ColumnValue,
    pub(crate) rows: usize,
    atoms: Vec<KeyAtom>,
}

#[derive(Clone)]
enum ColumnValue {
    Owned(Value),
    Retained(RetainedArrayValue),
}

impl GroupColumn {
    pub(crate) fn vector(name: impl Into<String>, value: Value) -> VariableResult<Self> {
        let rows = observations::validate_and_count(&value)?;
        let atoms = observations::atoms(&value, rows)?;
        Ok(Self {
            name: name.into(),
            value: ColumnValue::Owned(value),
            rows,
            atoms,
        })
    }

    pub(super) fn retained(name: &str, value: RetainedArrayValue) -> VariableResult<Self> {
        let rows = observations::validate_and_count(value.value())?;
        let atoms = observations::atoms(value.value(), rows)?;
        Ok(Self {
            name: name.into(),
            value: ColumnValue::Retained(value),
            rows,
            atoms,
        })
    }

    pub(crate) fn value(&self) -> &Value {
        match &self.value {
            ColumnValue::Owned(value) => value,
            ColumnValue::Retained(value) => value.value(),
        }
    }

    pub(crate) fn atom(&self, row: usize) -> VariableResult<&KeyAtom> {
        self.atoms
            .get(row)
            .ok_or_else(|| "grouping row is out of bounds".into())
    }

    pub(crate) fn atoms(&self) -> &[KeyAtom] {
        &self.atoms
    }

    pub(crate) fn replace_value(&mut self, value: Value) -> VariableResult<()> {
        let rows = observations::validate_and_count(&value)?;
        if rows != self.rows {
            return Err(format!(
                "replacement grouping variable has {rows} rows; expected {}",
                self.rows
            )
            .into());
        }
        self.atoms = observations::atoms(&value, rows)?;
        self.value = ColumnValue::Owned(value);
        Ok(())
    }
}

pub(crate) fn columns_from_arguments(
    values: Vec<Value>,
    split_matrices: bool,
) -> VariableResult<Vec<GroupColumn>> {
    let mut columns = Vec::new();
    for (index, value) in values.into_iter().enumerate() {
        columns.extend(columns_from_value(
            &format!("Var{}", index + 1),
            value,
            split_matrices,
        )?);
    }
    Ok(columns)
}

pub(crate) fn columns_from_value(
    base_name: &str,
    value: Value,
    split_matrices: bool,
) -> VariableResult<Vec<GroupColumn>> {
    columns_with_layout(base_name, value, ColumnLayout::from(split_matrices))
}

/// Grouping matrices have one observation per known input row and one
/// grouping vector per column, even when there is only one input row.
pub(crate) fn columns_for_observations(
    base_name: &str,
    value: Value,
    rows: usize,
) -> VariableResult<Vec<GroupColumn>> {
    columns_with_layout(base_name, value, ColumnLayout::Observations(rows))
}

#[derive(Clone, Copy)]
pub(super) enum ColumnLayout {
    Vector,
    InferredMatrix,
    Observations(usize),
}

impl From<bool> for ColumnLayout {
    fn from(split_matrices: bool) -> Self {
        if split_matrices {
            Self::InferredMatrix
        } else {
            Self::Vector
        }
    }
}

impl ColumnLayout {
    pub(super) fn split(self, shape: &[usize], elements: usize) -> VariableResult<bool> {
        let rows = shape.first().copied().unwrap_or(1);
        let columns = shape.get(1).copied().unwrap_or(1);
        match self {
            Self::Vector => Ok(false),
            Self::InferredMatrix => Ok(columns > 1 && rows != 1),
            Self::Observations(expected) => {
                if shape
                    .get(2..)
                    .unwrap_or_default()
                    .iter()
                    .any(|&size| size != 1)
                {
                    return Err("grouping matrices must be two-dimensional".into());
                }
                if rows != expected || columns == 0 {
                    return Err(format!(
                        "expected at least one grouping column with {expected} rows; got {rows} rows and {columns} columns"
                    ).into());
                }
                if rows.checked_mul(columns) != Some(elements) {
                    return Err("grouping matrix shape does not match its storage".into());
                }
                Ok(columns > 1)
            }
        }
    }
}

fn columns_with_layout(
    base_name: &str,
    value: Value,
    layout: ColumnLayout,
) -> VariableResult<Vec<GroupColumn>> {
    match value {
        Value::Tensor(value) => numeric::tensor_columns(base_name, value, layout),
        Value::LogicalArray(value) => numeric::logical_columns(base_name, value, layout),
        Value::StringArray(value) => text::string_columns(base_name, value, layout),
        Value::Cell(value) if is_group_vector_list(&value) => {
            let mut columns = Vec::with_capacity(value.data().len());
            match value.into_owned_data() {
                Ok(values) => {
                    for (index, value) in values.into_iter().enumerate() {
                        columns.extend(columns_from_value(
                            &format!("{base_name}{}", index + 1),
                            value,
                            false,
                        )?);
                    }
                }
                Err(cell) => {
                    for index in 0..cell.data().len() {
                        let value = cell.data_owner().retain_value_at(index).map_err(|error| {
                            super::VariableError::with_source(error.to_string(), error)
                        })?;
                        columns.extend(super::retained::columns(
                            &format!("{base_name}{}", index + 1),
                            value,
                            false,
                        )?);
                    }
                }
            }
            Ok(columns)
        }
        Value::Cell(value) => Ok(vec![GroupColumn::vector(base_name, Value::Cell(value))?]),
        Value::Object(value)
            if categorical::is_supported_object(&value)
                || temporal::is_supported_object(&value) =>
        {
            Ok(vec![GroupColumn::vector(base_name, Value::Object(value))?])
        }
        value => Ok(vec![GroupColumn::vector(base_name, value)?]),
    }
}

pub(super) fn is_group_vector_list(value: &CellArray) -> bool {
    !value.data().is_empty()
        && value.data().iter().all(|value| {
            matches!(
                value,
                Value::Tensor(_)
                    | Value::LogicalArray(_)
                    | Value::StringArray(_)
                    | Value::Object(_)
                    | Value::Cell(_)
            )
        })
}

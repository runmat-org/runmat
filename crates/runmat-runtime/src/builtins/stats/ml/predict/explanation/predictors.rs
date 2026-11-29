//! Admission for retained custom predictors; the callback receives the original value.

use super::{check, check_finite, invalid, CapturedHostAllocation, FloatingMatrix, RuntimeContext};
use crate::builtins::table::{
    categorical_label_view, table_height, table_variable_names_from_object, table_variables_ref,
    TABLE_CLASS,
};
use crate::RuntimeError;
use runmat_value::{NumericDType, Value};
use std::future::{poll_fn, Future};

pub(super) struct Predictors {
    pub(super) rows: usize,
    pub(super) schema: Schema,
}

#[derive(PartialEq, Eq)]
pub(super) enum Schema {
    Matrix { columns: usize, dtype: NumericDType },
    Table(Vec<Variable>),
}

impl Schema {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Matrix { columns, .. } => *columns,
            Self::Table(variables) => variables.len(),
        }
    }

    pub(super) fn name(&self, index: usize) -> Option<&str> {
        match self {
            Self::Matrix { .. } => None,
            Self::Table(variables) => variables.get(index).map(|variable| variable.name.as_str()),
        }
    }
}

#[derive(PartialEq, Eq)]
pub(super) struct Variable {
    pub(super) name: String,
    pub(super) class: VariableClass,
}

#[derive(PartialEq, Eq)]
pub(super) enum VariableClass {
    Numeric(NumericDType),
    Logical,
    Categorical,
    Character,
    String,
    CharacterCell,
}

impl Predictors {
    pub(super) async fn inspect(
        runtime: &RuntimeContext,
        allocation: &CapturedHostAllocation,
        value: &Value,
        matching: Option<&Schema>,
    ) -> Result<Self, RuntimeError> {
        let label = if matching.is_some() {
            "QueryPoint"
        } else {
            "CustomSyntheticData"
        };
        let check_rows = |rows| {
            if matching.is_some() && rows != 1 {
                Err(invalid("QueryPoint must contain exactly one observation"))
            } else {
                Ok(())
            }
        };
        let mismatch = || {
            invalid("QueryPoint must match the custom data's predictor classes, names, and order")
        };
        check(runtime, allocation)?;
        if let Some(matrix) = FloatingMatrix::inspect(value) {
            check_rows(matrix.rows)?;
            let schema = Schema::Matrix {
                columns: matrix.cols,
                dtype: matrix.dtype,
            };
            if matching.is_some_and(|expected| *expected != schema) {
                return Err(mismatch());
            }
            check_finite(runtime, allocation, value, label).await?;
            return Ok(Self {
                rows: matrix.rows,
                schema,
            });
        }
        let Value::Object(object) = value else {
            return Err(invalid(format!(
                "{label} must be a nonempty host single or double matrix or a table"
            )));
        };
        if !object.is_class(TABLE_CLASS)
            || object.selected_class().is_some()
            || object.has_native_payload()
        {
            return Err(invalid(format!("{label} must be an ordinary table")));
        }
        let table_error = |cause: RuntimeError| invalid(format!("{label}: {}", cause.message()));
        let rows = table_height(object).map_err(table_error)?;
        check_rows(rows)?;
        let names = table_variable_names_from_object(object).map_err(table_error)?;
        if rows == 0 || names.is_empty() {
            return Err(invalid(format!(
                "{label} must contain observations and predictor variables"
            )));
        }
        let expected = match matching {
            Some(Schema::Table(variables))
                if variables.iter().map(|variable| &variable.name).eq(&names) =>
            {
                Some(variables.as_slice())
            }
            Some(_) => return Err(mismatch()),
            None => None,
        };
        let columns = table_variables_ref(object)
            .map_err(table_error)?
            .ok_or_else(|| invalid(format!("{label} has no table variable storage")))?;
        // Properties.VariableNames, not the internal field map, owns predictor order.
        let mut schema = Vec::with_capacity(names.len());
        for (index, name) in names.into_iter().enumerate() {
            check(runtime, allocation)?;
            let column = columns
                .fields
                .get(&name)
                .ok_or_else(|| invalid(format!("{label} is missing predictor '{name}'")))?;
            let variable = format!("{label} predictor '{name}'");
            let class = variable_class(runtime, allocation, column, rows, &variable).await?;
            if expected.is_some_and(|variables| variables[index].class != class) {
                return Err(mismatch());
            }
            schema.push(Variable { name, class });
        }
        check(runtime, allocation)?;
        Ok(Self {
            rows,
            schema: Schema::Table(schema),
        })
    }
}

async fn variable_class(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    value: &Value,
    rows: usize,
    label: &str,
) -> Result<VariableClass, RuntimeError> {
    let scalar_column = [rows, 1];
    let bad_layout = || {
        invalid(format!(
            "{label} must have one supported value per observation"
        ))
    };
    let missing = || invalid(format!("{label} contains missing values"));
    Ok(match value {
        Value::Num(_) if rows == 1 => {
            check_finite(runtime, allocation, value, label).await?;
            VariableClass::Numeric(NumericDType::F64)
        }
        Value::Int(integer) if rows == 1 => VariableClass::Numeric(integer.numeric_dtype()),
        Value::Tensor(tensor)
            if tensor.shape() == scalar_column && tensor.validate_shape().is_ok() =>
        {
            let dtype = tensor.numeric_dtype();
            if dtype.integer_class().is_none() {
                check_finite(runtime, allocation, value, label).await?;
            }
            VariableClass::Numeric(dtype)
        }
        Value::Bool(_) if rows == 1 => VariableClass::Logical,
        Value::LogicalArray(array)
            if array.shape.as_slice() == scalar_column && array.len() == rows =>
        {
            VariableClass::Logical
        }
        Value::String(element) if rows == 1 => {
            if element.is_missing() {
                return Err(missing());
            }
            VariableClass::String
        }
        Value::StringArray(array) if array.shape() == scalar_column => {
            array.validate_layout().map_err(|_| bad_layout())?;
            scan(runtime, allocation, rows, |index| {
                if array.data()[index].is_missing() {
                    Err(missing())
                } else {
                    Ok(())
                }
            })
            .await?;
            VariableClass::String
        }
        Value::CharArray(array) if matches!(array.shape(), [height, _] if *height == rows) => {
            // One character-array row is one label. Its padding width does
            // not change the number or class of predictors.
            array.validate_layout().map_err(|_| bad_layout())?;
            VariableClass::Character
        }
        Value::Cell(cell) if cell.shape() == scalar_column => {
            cell.validate_layout().map_err(|_| bad_layout())?;
            scan(runtime, allocation, rows, |index| {
                let Value::CharArray(array) = &cell.data()[index] else {
                    return Err(bad_layout());
                };
                if !matches!(array.shape(), [1, _] | [0, 0]) {
                    return Err(bad_layout());
                }
                array.validate_layout().map_err(|_| bad_layout())?;
                if array.data().is_empty() {
                    return Err(missing());
                }
                Ok(())
            })
            .await?;
            VariableClass::CharacterCell
        }
        Value::Object(object)
            if object.is_class(runmat_types::standard::CATEGORICAL)
                && object.selected_class().is_none()
                && !object.has_native_payload() =>
        {
            let view = categorical_label_view(object).map_err(|_| bad_layout())?;
            if view.is_ordinal() || view.shape() != scalar_column || view.len() != rows {
                return Err(bad_layout());
            }
            let mut dictionary = std::pin::pin!(view.checked_dictionary(Some(runtime)));
            poll_fn(|cx| {
                check(runtime, allocation)?;
                let result = dictionary.as_mut().poll(cx);
                check(runtime, allocation)?;
                result
            })
            .await?;
            scan(runtime, allocation, rows, |index| {
                match view.observation_label_at(index)? {
                    Some(_) => Ok(()),
                    None => Err(missing()),
                }
            })
            .await?;
            VariableClass::Categorical
        }
        _ => return Err(bad_layout()),
    })
}

pub(super) async fn scan(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    count: usize,
    validate: impl FnMut(usize) -> Result<(), RuntimeError>,
) -> Result<(), RuntimeError> {
    let mut cooperation = runtime.cpu_cooperation();
    scan_with_budget(runtime, allocation, &mut cooperation, count, validate).await
}

pub(super) async fn scan_with_budget(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    cooperation: &mut crate::execution::CpuCooperationBudget,
    count: usize,
    mut validate: impl FnMut(usize) -> Result<(), RuntimeError>,
) -> Result<(), RuntimeError> {
    for start in (0..count).step_by(1024) {
        check(runtime, allocation)?;
        let batch = (count - start).min(1024);
        for index in start..start + batch {
            validate(index)?;
        }
        cooperation
            .checkpoint(batch as u64)
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
    }
    check(runtime, allocation)
}

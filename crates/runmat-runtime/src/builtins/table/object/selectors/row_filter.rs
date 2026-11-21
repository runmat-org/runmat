//! Bind typed predicates to the resident table or timetable's exact columns.
use super::*;
use crate::builtins::logical::rel::integer_comparison::compare_numeric_scalars_exact;
use runmat_value::{RowFilterComparison, RowFilterInstruction, RowFilterScalar, StringElement};
use std::cmp::Ordering;

type Comparison = Option<Option<Ordering>>;

pub(super) fn rows(
    runtime: Option<&RuntimeContext>,
    selector: &Value,
    object: &ObjectInstance,
    height: usize,
) -> BuiltinResult<Vec<usize>> {
    crate::context::host_allocation::require_unbounded_workspace(
        runtime,
        "table",
        "typed row-filter evaluation requires an unrestricted workspace",
    )?;
    let map_error = |source| {
        host_allocation_runtime_error(
            runtime,
            "RunMat:RowFilter:HostAllocation",
            "RowFilter: the selected workspace changed",
            source,
        )
    };
    let allocation = runtime
        .map(CapturedHostAllocation::capture)
        .transpose()
        .map_err(map_error)?;
    let check = || -> BuiltinResult<()> {
        if let Some((runtime, allocation)) = runtime.zip(allocation.as_ref()) {
            allocation.check(runtime).map_err(map_error)?;
        }
        Ok(())
    };
    check()?;
    let program = crate::builtins::table::builtins::row_filter::program(selector)?;
    let vars = table_variables_ref(object)?;
    let axis = if object.is_class(TIMETABLE_CLASS) {
        Some((
            timetable_row_dimension_name(object)?,
            timetable_row_times_ref(object)?,
        ))
    } else {
        None
    };
    let mut columns = Vec::with_capacity(program.instructions().len());
    for instruction in program.instructions() {
        check()?;
        columns.push(match instruction {
            RowFilterInstruction::Compare {
                column,
                operator,
                scalar,
            } => {
                let value = axis
                    .as_ref()
                    .filter(|(name, _)| name.as_str() == column.as_ref())
                    .and_then(|(_, value)| *value)
                    .or_else(|| vars.and_then(|vars| vars.fields.get(column.as_ref())))
                    .ok_or_else(|| {
                        invalid_variable(format!("RowFilter: unknown variable '{column}'"))
                    })?;
                Some(Column::bind(value, height, *operator, scalar).map_err(|_| {
                    invalid_variable(format!(
                        "RowFilter: '{column}' does not contain compatible scalar observations",
                    ))
                })?)
            }
            _ => None,
        });
    }
    let mut evaluation = program.start();
    let mut selected = Vec::new();
    for row in 0..height {
        for column in &columns {
            check()?;
            let result = evaluation.step(|scalar| {
                column
                    .as_ref()
                    .expect("bound comparison")
                    .order(row, scalar)
            })?;
            if result == Some(true) {
                selected.push(row);
            }
        }
    }
    check()?;
    Ok(selected)
}

enum Column<'a> {
    Real(Number<'a>),
    Logical(&'a Value),
    Text(&'a Value),
    Category(crate::builtins::table::containers::CategoricalLabelView<'a>),
    Civil(Number<'a>),
    Instant(runmat_value::zoned_datetime::ZonedArray<'a>),
    Duration(Number<'a>),
}

impl<'a> Column<'a> {
    fn bind(
        value: &'a Value,
        height: usize,
        op: RowFilterComparison,
        scalar: &RowFilterScalar,
    ) -> BuiltinResult<Self> {
        let expected = || invalid_variable("RowFilter: incompatible or nonscalar variable");
        Ok(match (value, scalar) {
            (value, RowFilterScalar::Real(_)) => Self::Real(Number::bind(value, height)?),
            (Value::Bool(_), RowFilterScalar::Logical(_)) if height == 1 => Self::Logical(value),
            (Value::LogicalArray(array), RowFilterScalar::Logical(_))
                if scalar_column(&array.shape, array.len(), height) =>
            {
                Self::Logical(value)
            }
            (Value::String(_), RowFilterScalar::Text(_)) if height == 1 => Self::Text(value),
            (Value::StringArray(array), RowFilterScalar::Text(_))
                if scalar_column(&array.shape, array.data().len(), height) =>
            {
                Self::Text(value)
            }
            (Value::CharArray(array), RowFilterScalar::Text(_))
                if array.rows == height && array.shape().len() == 2 =>
            {
                array.validate_layout().map_err(invalid_variable)?;
                Self::Text(value)
            }
            (Value::Object(object), RowFilterScalar::Text(_))
                if object.is_class(CATEGORICAL_CLASS)
                    && matches!(op, RowFilterComparison::Eq | RowFilterComparison::Ne) =>
            {
                let labels = categorical_label_view(object)?;
                if !scalar_column(labels.shape(), labels.len(), height) {
                    return Err(expected());
                }
                Self::Category(labels)
            }
            (Value::Object(object), RowFilterScalar::CivilDateTime(_))
                if object.is_class(runmat_types::standard::DATETIME) =>
            {
                let values = runmat_value::zoned_datetime::civil_serial(object)
                    .map_err(invalid_variable)?
                    .ok_or_else(expected)?;
                Self::Civil(Number::bind(values, height)?)
            }
            (Value::Object(object), RowFilterScalar::ZonedDateTime(_))
                if object.is_class(runmat_types::standard::DATETIME) =>
            {
                let zone = runmat_value::zoned_datetime::ZonedArray::from_object(object)
                    .map_err(invalid_variable)?
                    .ok_or_else(expected)?;
                if zone.shape() != [height, 1] {
                    return Err(expected());
                }
                Self::Instant(zone)
            }
            (Value::Object(object), RowFilterScalar::DurationDays(_))
                if object.is_class(runmat_types::standard::DURATION) =>
            {
                let values = object
                    .property(runmat_builtins::DURATION_DAYS_PROPERTY)
                    .ok_or_else(expected)?;
                Self::Duration(Number::bind(values, height)?)
            }
            _ => return Err(expected()),
        })
    }

    fn order(&self, row: usize, right: &RowFilterScalar) -> BuiltinResult<Comparison> {
        Ok(match (self, right) {
            (Self::Real(number), RowFilterScalar::Real(right)) => {
                Some(compare_numeric_scalars_exact(number.at(row)?, *right))
            }
            (Self::Civil(number), RowFilterScalar::CivilDateTime(right))
            | (Self::Duration(number), RowFilterScalar::DurationDays(right)) => {
                let NumericScalar::F64(value) = number.at(row)? else {
                    return Err(invalid_variable(
                        "RowFilter: expected typed temporal storage",
                    ));
                };
                (!value.is_nan()).then(|| value.partial_cmp(right))
            }
            (Self::Instant(instant), RowFilterScalar::ZonedDateTime(right)) => instant
                .at(row)
                .map_err(invalid_variable)?
                .map(|left| Some(left.cmp(right))),
            (Self::Logical(Value::Bool(left)), RowFilterScalar::Logical(right)) => {
                Some(Some(left.cmp(right)))
            }
            (Self::Logical(Value::LogicalArray(array)), RowFilterScalar::Logical(right)) => {
                Some(Some((array.data[row] != 0).cmp(right)))
            }
            (
                Self::Text(Value::String(StringElement::Text(left))),
                RowFilterScalar::Text(right),
            ) => Some(Some(left.as_str().cmp(right.as_ref()))),
            (Self::Text(Value::String(StringElement::Missing)), RowFilterScalar::Text(_)) => None,
            (Self::Text(Value::StringArray(array)), RowFilterScalar::Text(right)) => array.data()
                [row]
                .as_str()
                .map(|left| Some(left.cmp(right.as_ref()))),
            (Self::Text(Value::CharArray(array)), RowFilterScalar::Text(right)) => {
                let start = row * array.cols;
                let text =
                    runmat_value::decode_utf16_code_units(&array.data()[start..start + array.cols])
                        .map_err(|source| {
                            table_error_with_source(
                                &TABLE_ERROR_INVALID_VARIABLE,
                                format!(
                                    "RowFilter: table variable contains malformed UTF-16: {source}"
                                ),
                                source,
                            )
                        })?;
                Some(Some(text.as_str().cmp(right.as_ref())))
            }
            (Self::Category(labels), RowFilterScalar::Text(right)) => labels
                .observation_label_at(row)?
                .map(|left| Some(left.cmp(right.as_ref()))),
            _ => return Err(invalid_variable("RowFilter: bound input type changed")),
        })
    }
}

fn scalar_column(shape: &[usize], len: usize, height: usize) -> bool {
    shape.first() == Some(&height) && len == height
}

enum Number<'a> {
    Scalar(NumericScalar),
    Array(&'a Tensor),
}

impl<'a> Number<'a> {
    fn bind(value: &'a Value, height: usize) -> BuiltinResult<Self> {
        match value {
            Value::Num(value) if height == 1 => Ok(Self::Scalar(NumericScalar::F64(*value))),
            Value::Int(value) if height == 1 => Ok(Self::Scalar(value.clone().into())),
            Value::Tensor(tensor) if scalar_column(tensor.shape(), tensor.len(), height) => {
                Ok(Self::Array(tensor))
            }
            _ => Err(invalid_variable(
                "RowFilter: expected a real numeric scalar per row",
            )),
        }
    }

    fn at(&self, row: usize) -> BuiltinResult<NumericScalar> {
        match self {
            Self::Scalar(value) => Ok(*value),
            Self::Array(tensor) => tensor
                .numeric_value_at(row)
                .ok_or_else(|| invalid_variable("RowFilter: unavailable numeric observation")),
        }
    }
}

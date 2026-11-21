//! Build and admit immutable typed row predicates through real class methods.
use crate::builtins::table::{
    is_tabular_object,
    parsing::{scalar_text, string_list},
    table_variable_names_from_object,
};
use crate::context::{host_allocation::require_unbounded_workspace, RuntimeContext};
use crate::{BuiltinResult, RuntimeError};
use runmat_builtins::ROWFILTER_STANDARD_CLASS;
use runmat_macros::runtime_builtin;
use runmat_value::{
    NumericScalar, ObjectInstance, RowFilter, RowFilterComparison as Comparison,
    RowFilterInstruction as Instruction, RowFilterScalar as Scalar, Value,
};
use std::{collections::HashSet, sync::Arc};

fn error(message: impl Into<String>) -> RuntimeError {
    crate::build_runtime_error(message.into())
        .with_identifier("RunMat:RowFilter:InvalidPredicate")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn get(value: &Value) -> Option<&RowFilter> {
    match value {
        Value::Object(object) if object.is_class(ROWFILTER_STANDARD_CLASS) => object.row_filter(),
        _ => None,
    }
}

fn make(value: RowFilter) -> Value {
    Value::Object(
        ObjectInstance::new(ROWFILTER_STANDARD_CLASS.display_name()).with_row_filter(value),
    )
}

pub(in crate::builtins::table) fn predicate(value: &Value) -> BuiltinResult<&[Instruction]> {
    match get(value) {
        Some(RowFilter::Predicate(predicate)) => Ok(predicate),
        _ => Err(error(
            "RowFilter: expected a typed comparison or composed predicate",
        )),
    }
}

pub(in crate::builtins::table) fn program(
    value: &Value,
) -> BuiltinResult<runmat_value::RowFilterProgram> {
    match get(value) {
        Some(RowFilter::Predicate(predicate)) => {
            runmat_value::RowFilterProgram::new(predicate.clone())
                .ok_or_else(|| error("RowFilter: invalid predicate composition"))
        }
        _ => Err(error(
            "RowFilter: expected a typed comparison or composed predicate",
        )),
    }
}

pub(super) async fn variables(
    runtime: Option<&RuntimeContext>,
    source: &Value,
) -> BuiltinResult<Value> {
    require_unbounded_workspace(runtime, "rowfilter", "typed row predicates")?;
    let names = match source {
        Value::Object(object) if is_tabular_object(object) => {
            let mut names = table_variable_names_from_object(object)?;
            if object.is_class(runmat_types::standard::TIMETABLE) {
                names.insert(
                    0,
                    crate::builtins::table::object::timetable_row_dimension_name(object)?,
                );
            }
            names
        }
        Value::Struct(metadata) => string_list(
            metadata
                .fields
                .get("VariableNames")
                .ok_or_else(|| error("rowfilter: Parquet metadata must contain VariableNames"))?,
        )?,
        #[cfg(not(target_arch = "wasm32"))]
        Value::HandleObject(handle)
            if handle
                .class_name
                .is(runmat_builtins::PARQUET_DATASTORE_CLASS) =>
        {
            let runtime = runtime.ok_or_else(|| {
                error("rowfilter: datastore source requires a selected native session")
            })?;
            super::tall::parquet_datastore::variable_names(runtime, source).await?
        }
        _ => string_list(source)?,
    };
    from_names(names)
}

fn from_names(names: Vec<String>) -> BuiltinResult<Value> {
    let mut seen = HashSet::with_capacity(names.len());
    if names
        .iter()
        .any(|name| name.is_empty() || !seen.insert(name))
    {
        return Err(error(
            "rowfilter: variable names must be nonempty and unique",
        ));
    }
    Ok(make(RowFilter::Variables(
        names.into_iter().map(Arc::from).collect(),
    )))
}

#[runtime_builtin(
    name = "matlab.io.RowFilter.subsref",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::row_filter"
)]
pub(crate) fn rowfilter_subsref(
    runtime: Option<RuntimeContext>,
    receiver: Value,
    selector: Value,
) -> BuiltinResult<Value> {
    require_unbounded_workspace(runtime.as_ref(), "rowfilter", "typed row predicates")?;
    let path = crate::object::indexing::parse_standard_substruct(&selector)?;
    let [step] = path.steps() else {
        return Err(error("RowFilter: select one variable property"));
    };
    if step.kind() != crate::object::indexing::ObjectIndexKind::Member {
        return Err(error("RowFilter: select a variable property by name"));
    }
    let Some(RowFilter::Variables(names)) = get(&receiver) else {
        return Err(error("RowFilter: expected a filter variable namespace"));
    };
    let field = scalar_text(&step.selector_value()?, "RowFilter variable")?;
    let field = names
        .iter()
        .find(|name| name.as_ref() == field)
        .cloned()
        .ok_or_else(|| error(format!("RowFilter: unknown variable '{field}'")))?;
    Ok(make(RowFilter::Column(field)))
}

fn scalar(value: &Value) -> BuiltinResult<Scalar> {
    match value {
        Value::Num(value) => return Ok(Scalar::Real(NumericScalar::F64(*value))),
        Value::Int(value) => return Ok(Scalar::Real(value.clone().into())),
        Value::Tensor(value) if value.len() == 1 => {
            if let Some(value) = value.numeric_value_at(0) {
                return Ok(Scalar::Real(value));
            }
        }
        Value::Bool(value) => return Ok(Scalar::Logical(*value)),
        Value::LogicalArray(value) if value.len() == 1 => {
            return Ok(Scalar::Logical(value.data[0] != 0))
        }
        Value::String(_) | Value::CharArray(_) | Value::StringArray(_) => {
            return scalar_text(value, "RowFilter comparison").map(|text| Scalar::Text(text.into()))
        }
        Value::Object(object) if object.is_class(runmat_types::standard::DATETIME) => {
            use runmat_value::zoned_datetime::ZonedArray;
            if let Some(zoned) = ZonedArray::from_object(object).map_err(error)? {
                if zoned.shape() == [1, 1] {
                    if let Some(instant) = zoned.at(0).map_err(error)? {
                        return Ok(Scalar::ZonedDateTime(instant));
                    }
                }
                return Err(error(
                    "RowFilter: expected a scalar, nonmissing zoned datetime",
                ));
            }
            if let Some(value) = object
                .property(runmat_builtins::DATETIME_SERIAL_PROPERTY)
                .and_then(temporal_scalar)
                .filter(|value| value.is_finite())
            {
                return Ok(Scalar::CivilDateTime(value));
            }
            return Err(error("RowFilter: expected a scalar, nonmissing datetime"));
        }
        Value::Object(object) if object.is_class(runmat_types::standard::DURATION) => {
            if let Some(value) = object
                .property(runmat_builtins::DURATION_DAYS_PROPERTY)
                .and_then(temporal_scalar)
                .filter(|value| value.is_finite())
            {
                return Ok(Scalar::DurationDays(value));
            }
            return Err(error("RowFilter: expected a scalar, finite duration"));
        }
        _ => {}
    }
    Err(error(
        "RowFilter: expected a real numeric, logical, text, datetime, or duration scalar",
    ))
}

fn temporal_scalar(value: &Value) -> Option<f64> {
    match value {
        Value::Num(value) => Some(*value),
        Value::Tensor(values) if values.shape() == [1, 1] => match values.numeric_value_at(0)? {
            NumericScalar::F64(value) => Some(value),
            _ => None,
        },
        _ => None,
    }
}

fn compare(
    runtime: Option<&RuntimeContext>,
    left: &Value,
    right: &Value,
    operator: Comparison,
) -> BuiltinResult<Value> {
    require_unbounded_workspace(runtime, "rowfilter", "typed row predicates")?;
    let (column, scalar, operator) = match (get(left), get(right)) {
        (Some(RowFilter::Column(column)), None) => (column, scalar(right)?, operator),
        (None, Some(RowFilter::Column(column))) => (column, scalar(left)?, operator.reversed()),
        _ => return Err(error("RowFilter: compare one filter variable to a scalar")),
    };
    Ok(make(RowFilter::Predicate(Arc::new([
        Instruction::Compare {
            column: column.clone(),
            operator,
            scalar,
        },
    ]))))
}

macro_rules! comparison {
    ($function:ident, $name:literal, $operator:ident) => {
        #[runtime_builtin(
                                    name = $name, context = true, binding_variant = "default",
                                    builtin_path = "crate::builtins::table::builtins::row_filter"
                                )]
        pub(crate) fn $function(
            runtime: Option<RuntimeContext>,
            lhs: Value,
            rhs: Value,
        ) -> BuiltinResult<Value> {
            compare(runtime.as_ref(), &lhs, &rhs, Comparison::$operator)
        }
    };
}
comparison!(rowfilter_eq, "matlab.io.RowFilter.eq", Eq);
comparison!(rowfilter_ne, "matlab.io.RowFilter.ne", Ne);
comparison!(rowfilter_lt, "matlab.io.RowFilter.lt", Lt);
comparison!(rowfilter_le, "matlab.io.RowFilter.le", Le);
comparison!(rowfilter_gt, "matlab.io.RowFilter.gt", Gt);
comparison!(rowfilter_ge, "matlab.io.RowFilter.ge", Ge);

fn compose(
    runtime: Option<&RuntimeContext>,
    lhs: &Value,
    rhs: Option<&Value>,
    operator: Instruction,
) -> BuiltinResult<Value> {
    require_unbounded_workspace(runtime, "rowfilter", "typed row predicates")?;
    let lhs = predicate(lhs)?;
    let rhs = rhs.map(predicate).transpose()?.unwrap_or_default();
    let count = lhs
        .len()
        .checked_add(rhs.len())
        .and_then(|len| len.checked_add(1))
        .ok_or_else(|| error("RowFilter: expression size overflow"))?;
    let mut instructions = Vec::new();
    instructions
        .try_reserve_exact(count)
        .map_err(|_| error("RowFilter: expression allocation failed"))?;
    instructions.extend_from_slice(lhs);
    instructions.extend_from_slice(rhs);
    instructions.push(operator);
    Ok(make(RowFilter::Predicate(instructions.into())))
}

macro_rules! combine {
    ($function:ident, $name:literal, $operator:ident) => {
        #[runtime_builtin(
                                    name = $name, context = true, binding_variant = "default",
                                    builtin_path = "crate::builtins::table::builtins::row_filter"
                                )]
        pub(crate) fn $function(
            runtime: Option<RuntimeContext>,
            lhs: Value,
            rhs: Value,
        ) -> BuiltinResult<Value> {
            compose(runtime.as_ref(), &lhs, Some(&rhs), Instruction::$operator)
        }
    };
}
combine!(rowfilter_and, "matlab.io.RowFilter.and", And);
combine!(rowfilter_or, "matlab.io.RowFilter.or", Or);

#[runtime_builtin(
    name = "matlab.io.RowFilter.not",
    context = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::table::builtins::row_filter"
)]
pub(crate) fn rowfilter_not(runtime: Option<RuntimeContext>, value: Value) -> BuiltinResult<Value> {
    compose(runtime.as_ref(), &value, None, Instruction::Not)
}
